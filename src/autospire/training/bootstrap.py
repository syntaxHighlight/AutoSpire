"""Minimal V4 offline soft-label bootstrap pretraining over `autospire-bootstrap-v1` datasets."""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray

from autospire.bootstrap_data import (
    BOOTSTRAP_SIM_VERSION,
    BootstrapError,
    BootstrapReplayError,
    BootstrapShard,
    BootstrapShardMeta,
    download_bootstrap_dataset,
    read_bootstrap_manifest,
    read_bootstrap_shard,
    replay_bootstrap_shard,
)
from autospire.config import (
    DEFAULT_CHARACTER_EXPERT_CHARACTERS,
    DEFAULT_CRITIC_MAX_GRAD_NORM,
    DEFAULT_CRITIC_TRUNK_GRAD_SCALE,
    DEFAULT_MAX_GRAD_NORM,
    LearningRateSchedule,
    ModelConfig,
    OptimizerConfig,
    normalize_character_name,
    read_config,
)
from autospire.critic_inputs import CriticInputs
from autospire.engine import critic_move_vocabulary, load_catalog
from autospire.engine.training_vocabulary import checkpoint_vocabulary_metadata, numeric_symbol_ids, vocabulary_symbols
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject, JSONValue, write_json
from autospire.recipes import RecipeVocabulary
from autospire.representation.recipe_steps import RecipeStep
from autospire.rollouts.recipe_collection import recipe_vocabulary
from autospire.storage import S3Backend
from autospire.torch_model.action_head import _root_segment_log_softmax, score_packed_actions
from autospire.torch_model.recipe_policy import PreparedTrainingBatch, RecipePolicy
from autospire.torch_model.recipe_runtime import recipe_policy
from autospire.training._support import (
    Emit,
    _configure_memory,
    _cpu_snapshot,
    _training_optimizer_state,
    materialize,
)
from autospire.training.checkpoint import (
    CheckpointMetadata,
    ExperimentLock,
    load_checkpoint_weights,
    remap_checkpoint_vocabulary,
    save_checkpoint,
    verify_checkpoint_compatibility,
    verify_checkpoint_tensors,
)
from autospire.training.online_runtime import _write_model_graph_preview
from autospire.training.optimizing import MoonlightOptimizer, make_optimizer
from autospire.training.publication import CheckpointMirror
from autospire.training.rloo_update import GradientStepStats, _zero_all_grads, commit_gradient_step
from kernels.actor import use_scene_kernels
from kernels.torch_device import default_device, to_device

_CANONICAL_CHARACTERS = {normalize_character_name(n): n for n in DEFAULT_CHARACTER_EXPERT_CHARACTERS}


@dataclass(frozen=True, slots=True)
class BootstrapConfig:
    """Hyperparameters for offline soft-label policy + 4-head Critic pretraining."""

    epochs: int = 3
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    critic_learning_rate_multiplier: float = 1.0
    learning_rate_schedule: LearningRateSchedule = "cosine"
    warmup_ratio: float = 0.05
    warmup_updates: int | None = None
    min_learning_rate_ratio: float = 0.1
    combat_policy_share: float = 0.65
    critic_loss_weight: float = 1.0
    critic_trunk_grad_scale: float = DEFAULT_CRITIC_TRUNK_GRAD_SCALE
    max_grad_norm: float | None = DEFAULT_MAX_GRAD_NORM
    critic_max_grad_norm: float | None = DEFAULT_CRITIC_MAX_GRAD_NORM
    microbatch_decisions: int = 1024
    batch_decisions: int = 8192
    report_every_shards: int = 5
    training_seed: int = 1
    decision_budget: int = 1500
    timeout_seconds: float = 120.0
    replay_workers: int | None = None
    replay_concurrency: int | None = None
    fork: str = "vendor/spire-sim"

    def __post_init__(self) -> None:
        if type(self.epochs) is not int or self.epochs < 1:
            raise ValueError("BootstrapConfig.epochs must be a positive integer")
        if not math.isfinite(self.combat_policy_share) or not (0.0 < self.combat_policy_share < 1.0):
            raise ValueError("BootstrapConfig.combat_policy_share must be in (0, 1)")
        if not math.isfinite(self.critic_loss_weight) or self.critic_loss_weight < 0.0:
            raise ValueError("BootstrapConfig.critic_loss_weight must be nonnegative")
        if type(self.microbatch_decisions) is not int or self.microbatch_decisions < 1:
            raise ValueError("BootstrapConfig.microbatch_decisions must be a positive integer")
        if type(self.batch_decisions) is not int or self.batch_decisions < 1:
            raise ValueError("BootstrapConfig.batch_decisions must be a positive integer")
        if type(self.report_every_shards) is not int or self.report_every_shards < 0:
            raise ValueError("BootstrapConfig.report_every_shards must be a nonnegative integer")
        if not math.isfinite(self.warmup_ratio) or not (0.0 <= self.warmup_ratio <= 1.0):
            raise ValueError("BootstrapConfig.warmup_ratio must be in [0, 1]")

    def optimizer_config(self, total_updates: int) -> OptimizerConfig:
        total = max(1, int(total_updates))
        if self.warmup_updates is not None:
            warmup = max(0, min(self.warmup_updates, max(0, total - 1)))
        elif total > 1 and self.warmup_ratio > 0.0:
            warmup = max(1, min(total - 1, round(total * self.warmup_ratio)))
        else:
            warmup = 0
        if self.learning_rate_schedule == "constant":
            return OptimizerConfig(
                learning_rate=self.learning_rate, weight_decay=self.weight_decay,
                critic_learning_rate_multiplier=self.critic_learning_rate_multiplier,
                learning_rate_schedule="constant", warmup_updates=warmup,
            )
        return OptimizerConfig(
            learning_rate=self.learning_rate, weight_decay=self.weight_decay,
            critic_learning_rate_multiplier=self.critic_learning_rate_multiplier,
            learning_rate_schedule=self.learning_rate_schedule, warmup_updates=warmup,
            decay_updates=max(1, total - warmup), min_learning_rate_ratio=self.min_learning_rate_ratio,
        )

    def to_json(self) -> JSONObject:
        return {
            "epochs": self.epochs, "learningRate": self.learning_rate, "weightDecay": self.weight_decay,
            "criticLearningRateMultiplier": self.critic_learning_rate_multiplier,
            "learningRateSchedule": self.learning_rate_schedule, "warmupRatio": self.warmup_ratio,
            **({"warmupUpdates": self.warmup_updates} if self.warmup_updates is not None else {}),
            "minLearningRateRatio": self.min_learning_rate_ratio, "combatPolicyShare": self.combat_policy_share,
            "criticLossWeight": self.critic_loss_weight, "criticTrunkGradScale": self.critic_trunk_grad_scale,
            "maxGradNorm": self.max_grad_norm, "criticMaxGradNorm": self.critic_max_grad_norm,
            "microbatchDecisions": self.microbatch_decisions, "batchDecisions": self.batch_decisions,
            "reportEveryShards": self.report_every_shards,
            "trainingSeed": self.training_seed, "decisionBudget": self.decision_budget,
        }


@dataclass(frozen=True, slots=True)
class BootstrapEpochMetrics:
    epoch: int
    optimizer_updates: int
    decisions: int
    policy_kl: float
    combat_policy_kl: float | None
    between_combat_policy_kl: float | None
    critic_bce: float
    learning_rate: float
    replay_seconds: float
    update_seconds: float
    epoch_seconds: float


@dataclass(frozen=True, slots=True)
class BootstrapResult:
    experiment: Path
    checkpoint: CheckpointMetadata
    epochs: tuple[BootstrapEpochMetrics, ...]
    total_episodes: int
    total_decisions: int
    optimizer_updates: int


@dataclass(frozen=True, slots=True)
class _PreparedMicrobatch:
    batch: PreparedTrainingBatch
    teacher_logp: NDArray[np.float32]
    policy_weights: NDArray[np.float32]
    in_combat: NDArray[np.float32]
    is_choice: NDArray[np.float32]
    q_targets: NDArray[np.float32]
    critic_weights: NDArray[np.float32]
    size: int


def initial_curriculum_state(ascensions: Mapping[str, int]) -> JSONObject:
    """Build a checkpoint curriculum_state payload so `autospire train --init-from` inherits ascensions."""
    progress: JSONObject = {
        _CANONICAL_CHARACTERS.get(normalize_character_name(ch), ch.strip()): {"ascension": int(asc), "evalHistory": []}
        for ch, asc in ascensions.items()
    }
    return {"progress": progress, "observations": {}}


def _resolve_datasets(
    datasets: Path | str | Sequence[Path | str], *, s3_store: S3Backend | None, cache_dir: Path,
) -> tuple[list[tuple[Path, BootstrapShardMeta]], int, int, tuple[str, ...]]:
    raw_items = (datasets,) if isinstance(datasets, (Path, str)) else tuple(datasets)
    if not raw_items:
        raise BootstrapError("At least one bootstrap dataset must be specified")
    entries: list[tuple[Path, BootstrapShardMeta]] = []
    total_episodes = total_decisions = 0
    labels: list[str] = []
    for item in raw_items:
        label = str(item)
        labels.append(label)
        local_dir = Path(item)
        if local_dir.is_dir():
            manifest = read_bootstrap_manifest(local_dir, expected_sim_version=BOOTSTRAP_SIM_VERSION)
            shard_root = local_dir
        elif s3_store is not None:
            name = label.strip().removeprefix("bootstrap/").strip("/")
            shard_root = cache_dir / name.replace("/", "__")
            manifest = download_bootstrap_dataset(
                s3_store, name, shard_root, expected_sim_version=BOOTSTRAP_SIM_VERSION,
            )
        else:
            raise BootstrapError(f"Bootstrap dataset directory not found and no S3 backend configured: {label}")
        entries.extend((shard_root / meta.file, meta) for meta in manifest.shards)
        total_episodes += manifest.episodes
        total_decisions += manifest.decisions
    if not entries or total_decisions <= 0:
        raise BootstrapError("Bootstrap datasets contain no trainable decisions")
    return entries, total_episodes, total_decisions, tuple(labels)


def _replay_shard_frames(
    shard: BootstrapShard, vocabulary: RecipeVocabulary, *, scene_depth: int, config: BootstrapConfig,
) -> tuple[list[RecipeStep], list[CriticInputs], NDArray[np.bool_]]:
    replayed = replay_bootstrap_shard(
        shard, vocabulary, scene_depth=scene_depth, privileged=True, record_steps=True,
        timeout_seconds=config.timeout_seconds, max_steps=config.decision_budget,
        workers=config.replay_workers, concurrency=config.replay_concurrency,
    )
    if len(replayed) != shard.episode_count:
        raise BootstrapReplayError(f"Replayed {len(replayed)} episodes, expected {shard.episode_count}")
    steps: list[RecipeStep] = []
    critic_inputs: list[CriticInputs] = []
    dual_boss = np.empty(shard.decision_count, dtype=np.bool_)
    for ep_idx, ep in enumerate(replayed):
        start, stop = int(shard.step_starts[ep_idx]), int(shard.step_starts[ep_idx + 1])
        expected = stop - start
        if ep is None or len(ep.steps) != expected:
            raise BootstrapReplayError(f"Episode {ep_idx} replay produced invalid step count")
        if ep.critic_inputs is None or len(ep.critic_inputs) != expected or any(ci is None for ci in ep.critic_inputs):
            raise BootstrapReplayError(f"Episode {ep_idx} replay is missing privileged critic inputs")
        steps.extend(ep.steps)
        critic_inputs.extend(ci for ci in ep.critic_inputs if ci is not None)
        dual_boss[start:stop] = int(shard.ascensions[ep_idx]) >= 10
    if len(steps) != shard.decision_count:
        raise BootstrapReplayError(f"Flattened replay steps {len(steps)} != shard decisions {shard.decision_count}")
    return steps, critic_inputs, dual_boss


def _forward_packed_batch(
    model: RecipePolicy, batch: PreparedTrainingBatch, *, critic_trunk_grad_scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = model.device
    assert (
        batch.scene is not None and batch.plan is not None and batch.entities is not None
        and batch.actions is not None and batch.critic is not None
        and batch.policy_scene_kinds is not None
    )
    uploaded = (
        batch.uploaded if batch.uploaded is not None else (None if batch.transfer is None else batch.transfer.bind(device))
    )
    if device.type == "cuda" and torch.is_grad_enabled():
        if model.entities.compute_dtype != torch.bfloat16:
            raise RuntimeError(
                f"CUDA training requires bfloat16 compute precision, got {model.entities.compute_dtype}",
            )
        if not use_scene_kernels(device):
            raise RuntimeError("CUDA training requires fused Triton scene kernels")
        if uploaded is None:
            raise RuntimeError("CUDA training requires a bound ColumnTransfer Pinned Slab")
    entities = model.entities.encode_prepared(batch.entities, uploaded)
    encoded_entities, cold_tokens, _ = model.scene_encoder.encode_scene_prepared(batch.scene, entities, uploaded)
    pack = model._gather_scene(
        batch.plan, encoded_entities, cold_tokens, uploaded, batch.attention, pad=False, scene_slices=batch.scene_slices,
    )
    packed_output = model._scene_forward_packed(pack, count=len(batch.actor), online=False)
    scores = score_packed_actions(
        model.action_head,
        batch.actions,
        device=device,
        compute_dtype=model.entities.compute_dtype,
        final_norm=model.scene.final_norm,
        operation_embeddings=model.operation_embeddings,
        role_embeddings=model.role_embeddings,
        scalar_weight=model.scalar_weight,
        position_weight=model.position_weight,
        packed_keys=encoded_entities,
        packed_output=packed_output,
        compute_entropy=False,
        uploaded=uploaded,
        scene_kinds=batch.policy_scene_kinds,
    )
    owners = (
        uploaded[batch.actions.root_owners] if uploaded is not None
        else to_device(batch.actions.root_owners, device, dtype=torch.long)
    )
    critic_inputs = model._bind_critic_inputs(
        batch.critic,
        scores.context,
        trunk_grad_scale=critic_trunk_grad_scale,
        pre_normalized=True,
        uploaded=uploaded if batch.critic.transfer is None else None,
    )
    return scores.log_probs, owners, model._critic_from_prepared(critic_inputs)


def _phase_weights(combat_count: int, between_count: int, combat_share: float) -> tuple[float, float]:
    if combat_count > 0 and between_count > 0:
        return combat_share / combat_count, (1.0 - combat_share) / between_count
    if combat_count > 0:
        return 1.0 / combat_count, 0.0
    return (0.0, 1.0 / between_count) if between_count > 0 else (0.0, 0.0)


def _critic_head_masks(
    acts: NDArray[np.uint8], dual_boss: NDArray[np.bool_], q_probs_f32: NDArray[np.float32],
) -> NDArray[np.bool_]:
    finite = np.isfinite(q_probs_f32)
    masks = np.empty((len(acts), 4), dtype=np.bool_)
    masks[:, 0] = (acts == 0) & finite[:, 0]
    masks[:, 1] = (acts <= 1) & finite[:, 1]
    masks[:, 2] = (acts <= 2) & finite[:, 2]
    masks[:, 3] = dual_boss & finite[:, 3]
    return masks


def _prepare_microbatch(
    model: RecipePolicy, shard: BootstrapShard, steps: Sequence[RecipeStep],
    critic_inputs: Sequence[CriticInputs], dual_boss: NDArray[np.bool_], mb_indices: NDArray[np.int64], *,
    policy_scales: tuple[float, float], head_scales: tuple[tuple[float, float], ...],
) -> _PreparedMicrobatch:
    idx_list = mb_indices.tolist()
    m = len(idx_list)
    prepared = model.prepare_training_batch(
        (([steps[i] for i in idx_list], tuple(range(m)), (True,) * m),),
        critic_inputs=[critic_inputs[i] for i in idx_list],
    )
    if prepared.actions is None:
        raise BootstrapReplayError("Prepared bootstrap microbatch has no action routes")
    packed_counts = np.diff(np.asarray(prepared.actions.root_starts, dtype=np.int64))
    if not np.array_equal(packed_counts, shard.action_counts[mb_indices].astype(np.int64)):
        raise BootstrapReplayError("Packed legal action counts diverged from bootstrap shard action_counts")
    teacher_logp = np.concatenate([
        shard.log_probs[int(shard.logp_starts[i]):int(shard.logp_starts[i + 1])] for i in idx_list
    ]).astype(np.float32, copy=False)
    in_combat = shard.in_combat[mb_indices]
    is_choice = shard.action_counts[mb_indices] > 1
    p_w = np.where(is_choice, np.where(in_combat, policy_scales[0], policy_scales[1]), 0.0).astype(np.float32)

    q_raw = shard.q_probs[mb_indices].astype(np.float32)
    masks = _critic_head_masks(shard.acts[mb_indices], dual_boss[mb_indices], q_raw)
    q_targets = np.clip(np.nan_to_num(q_raw, nan=0.0), 0.0, 1.0).astype(np.float32)
    c_weights = np.zeros((m, 4), dtype=np.float32)
    for h, (sc, sb) in enumerate(head_scales):
        if sc > 0.0 or sb > 0.0:
            c_weights[:, h] = np.where(masks[:, h], np.where(in_combat, sc, sb), 0.0)
    return _PreparedMicrobatch(
        prepared, teacher_logp, p_w, in_combat.astype(np.float32), is_choice.astype(np.float32), q_targets, c_weights, m,
    )


def _train_update_batch(
    model: RecipePolicy, optimizer: MoonlightOptimizer, shard: BootstrapShard,
    steps: Sequence[RecipeStep], critic_inputs: Sequence[CriticInputs], dual_boss: NDArray[np.bool_],
    update_indices: NDArray[np.int64], *, config: BootstrapConfig, pool: ThreadPoolExecutor, debug_validation: bool,
) -> tuple[float, float, int, int, float, bool, GradientStepStats | None]:
    device = model.device
    in_combat_u = shard.in_combat[update_indices]
    choice_u = shard.action_counts[update_indices] > 1
    n_c = int(np.count_nonzero(in_combat_u & choice_u))
    n_b = int(np.count_nonzero((~in_combat_u) & choice_u))
    policy_scales = _phase_weights(n_c, n_b, config.combat_policy_share)

    masks_u = _critic_head_masks(
        shard.acts[update_indices], dual_boss[update_indices], shard.q_probs[update_indices].astype(np.float32),
    )
    raw_heads = [
        _phase_weights(
            int(np.count_nonzero(masks_u[:, h] & in_combat_u)),
            int(np.count_nonzero(masks_u[:, h] & (~in_combat_u))),
            config.combat_policy_share,
        )
        for h in range(4)
    ]
    active_heads = sum(1 for sc, sb in raw_heads if sc > 0.0 or sb > 0.0)
    head_scales = tuple((sc / active_heads, sb / active_heads) if active_heads else (0.0, 0.0) for sc, sb in raw_heads)

    mb_slices = [update_indices[s:s + config.microbatch_decisions] for s in range(0, len(update_indices), config.microbatch_decisions)]
    pending: deque[Future[_PreparedMicrobatch]] = deque()
    next_mb = 0
    for _ in range(min(2, len(mb_slices))):
        pending.append(pool.submit(
            _prepare_microbatch, model, shard, steps, critic_inputs, dual_boss, mb_slices[next_mb],
            policy_scales=policy_scales, head_scales=head_scales,
        ))
        next_mb += 1

    _zero_all_grads(model, optimizer)
    zero = torch.zeros((), dtype=torch.float32, device=device)
    combat_kl_acc = between_kl_acc = critic_bce_acc = zero
    did_backward = False
    try:
        while pending:
            mb = pending.popleft().result()
            if next_mb < len(mb_slices):
                pending.append(pool.submit(
                    _prepare_microbatch, model, shard, steps, critic_inputs, dual_boss, mb_slices[next_mb],
                    policy_scales=policy_scales, head_scales=head_scales,
                ))
                next_mb += 1
            student_logp, owners, critic_logits = _forward_packed_batch(
                model, mb.batch, critic_trunk_grad_scale=config.critic_trunk_grad_scale,
            )
            t_logp = _root_segment_log_softmax(to_device(mb.teacher_logp, device), owners, mb.size)
            t_prob = torch.exp(t_logp)
            kl_step = torch.zeros((mb.size,), dtype=torch.float32, device=device)
            kl_step.index_add_(0, owners, torch.where(t_prob > 0, t_prob * (t_logp - student_logp.float()), zero))

            policy_loss = (kl_step * to_device(mb.policy_weights, device)).sum()
            bce = F.binary_cross_entropy_with_logits(critic_logits.float(), to_device(mb.q_targets, device), reduction="none")
            critic_loss = (bce * to_device(mb.critic_weights, device)).sum()
            total_loss = policy_loss + config.critic_loss_weight * critic_loss
            if debug_validation and not bool(torch.isfinite(total_loss).item()):
                raise BootstrapError("Non-finite bootstrap loss encountered")
            if total_loss.requires_grad:
                total_loss.backward()
                did_backward = True

            with torch.no_grad():
                in_c = to_device(mb.in_combat, device)
                is_ch = to_device(mb.is_choice, device)
                combat_kl_acc = combat_kl_acc + (kl_step.detach() * in_c * is_ch).sum()
                between_kl_acc = between_kl_acc + (kl_step.detach() * (1.0 - in_c) * is_ch).sum()
                critic_bce_acc = critic_bce_acc + critic_loss.detach()

        grad_stats = (
            commit_gradient_step(
                model, optimizer, max_grad_norm=config.max_grad_norm,
                critic_max_grad_norm=config.critic_max_grad_norm, debug_validation=debug_validation,
            )
            if did_backward else None
        )
    finally:
        while pending:
            pending.popleft().cancel()
        _zero_all_grads(model, optimizer)

    c_kl, b_kl, c_bce = (float(v) for v in torch.stack((combat_kl_acc, between_kl_acc, critic_bce_acc)).cpu().tolist())
    return c_kl, b_kl, n_c, n_b, c_bce, active_heads > 0, grad_stats


def _init_student_model(
    model_config: ModelConfig, vocabulary: RecipeVocabulary, *,
    move_id: str, critic_move_count: int, checkpoint_vocabulary: JSONObject,
    device: torch.device, training_seed: int, init_from: CheckpointMetadata | None,
) -> RecipePolicy:
    torch.manual_seed(training_seed)
    model = recipe_policy(
        vocabulary.table_size, model_config, critic_move_count=critic_move_count,
        device=device, numeric_symbol_ids=numeric_symbol_ids(vocabulary.message),
    )
    if init_from is not None:
        verify_checkpoint_compatibility(init_from, model_configuration=model_config.to_json(), vocabulary=checkpoint_vocabulary)
        weights = load_checkpoint_weights(init_from)
        if (
            init_from.vocabulary.get("recipeVocabularyID") != vocabulary.message.vocabulary_id
            or init_from.vocabulary.get("tableSize") != vocabulary.table_size
            or init_from.vocabulary.get("criticMoveVocabularyID") != move_id
            or init_from.vocabulary.get("criticMoveCount") != critic_move_count
        ):
            weights, _, _ = remap_checkpoint_vocabulary(
                weights, None, old_vocabulary=init_from.vocabulary, new_symbols=vocabulary_symbols(vocabulary.message),
                new_moves=vocabulary.message.moves, new_move_id=move_id, expected_weights=model.state_dict(),
            )
        verify_checkpoint_tensors(weights, model.state_dict())
        model.load_weights(weights)
    model.train()
    model.refresh_training_weights()
    return model


def bootstrap_online(
    model_source: Path | ModelConfig,
    datasets: Path | str | Sequence[Path | str],
    experiment: Path,
    *,
    config: BootstrapConfig | None = None,
    emit: Emit | None = None,
    s3_store: S3Backend | None = None,
    cache_dir: Path | None = None,
    checkpoint_mirror: CheckpointMirror | None = None,
    curriculum_state: JSONObject | None = None,
    init_from: CheckpointMetadata | None = None,
    debug_validation: bool = False,
    device: torch.device | None = None,
) -> BootstrapResult:
    """Run offline soft-label Forward-KL + 4-head Critic BCE pretraining and publish a v6 checkpoint."""
    cfg = BootstrapConfig() if config is None else config
    model_config = model_source if isinstance(model_source, ModelConfig) else ModelConfig.from_json(read_config(model_source))
    model_configuration = model_config.to_json()
    resolved_device = default_device() if device is None else device
    shard_entries, total_episodes, total_decisions, dataset_labels = _resolve_datasets(
        datasets, s3_store=s3_store, cache_dir=(experiment / "bootstrap-cache") if cache_dir is None else cache_dir,
    )
    updates_per_epoch = sum(math.ceil(m.decisions / cfg.batch_decisions) for _, m in shard_entries if m.decisions > 0)
    optimizer_config = cfg.optimizer_config(max(1, cfg.epochs * updates_per_epoch))

    _configure_memory()
    experiment.mkdir(parents=True, exist_ok=True)
    checkpoints = experiment / "checkpoints"
    started = perf_counter()

    with (
        ExperimentLock(experiment),
        (experiment / "events.jsonl").open("ab", buffering=0) as events_file,
        ThreadPoolExecutor(max_workers=host_workers().host, thread_name_prefix="autospire-bs") as pool,
    ):
        def _emit(event: JSONValue) -> None:
            if isinstance(event, dict):
                stamped: JSONObject = {**event, "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds")}
                events_file.write(json.dumps(stamped, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8") + b"\n")
                if emit is not None:
                    emit(stamped)
            elif emit is not None:
                emit(event)

        vocabulary = recipe_vocabulary(load_catalog(Path(cfg.fork)))
        move_id, critic_move_count = critic_move_vocabulary(vocabulary)
        checkpoint_vocabulary = checkpoint_vocabulary_metadata(vocabulary.message, move_id, critic_move_count)
        model = _init_student_model(
            model_config, vocabulary, move_id=move_id, critic_move_count=critic_move_count,
            checkpoint_vocabulary=checkpoint_vocabulary, device=resolved_device,
            training_seed=cfg.training_seed, init_from=init_from,
        )
        optimizer = make_optimizer(model, optimizer_config)
        materialize()
        _write_model_graph_preview(experiment, model, model_config)

        num_shards = len(shard_entries)
        reports_per_epoch = (
            math.ceil(num_shards / cfg.report_every_shards)
            if cfg.report_every_shards > 0 and num_shards > 0
            else 1
        )
        total_reports = cfg.epochs * reports_per_epoch

        _emit({
            "type": "bootstrap_started", "mode": "bootstrap", "experiment_dir": str(experiment.resolve()),
            "epochs": cfg.epochs, "rounds": total_reports, "completed_rounds": 0, "datasets": list(dataset_labels),
            "shards": num_shards, "report_every_shards": cfg.report_every_shards,
            "episodes": total_episodes, "decisions": total_decisions,
            "learning_rate": cfg.learning_rate, "weight_decay": cfg.weight_decay,
            "learning_rate_schedule": cfg.learning_rate_schedule, "warmup_updates": optimizer_config.warmup_updates,
            "combat_policy_share": cfg.combat_policy_share, "critic_loss_weight": cfg.critic_loss_weight,
            "critic_trunk_grad_scale": cfg.critic_trunk_grad_scale, "max_grad_norm": cfg.max_grad_norm,
            "critic_max_grad_norm": cfg.critic_max_grad_norm, "microbatch_decisions": cfg.microbatch_decisions,
            "batch_decisions": cfg.batch_decisions, "precision": model_config.precision,
            "model_configuration": model_configuration, "parameter_count": sum(p.numel() for p in model.parameters()),
            "active_parameter_count": model.active_parameter_count(), "critic_move_vocabulary_id": move_id,
            "critic_move_count": critic_move_count, "elapsed_seconds": perf_counter() - started,
        })

        def _combine_kl(c_sum: float, c_cnt: int, b_sum: float, b_cnt: int) -> tuple[float, float | None, float | None]:
            c_kl = c_sum / c_cnt if c_cnt > 0 else None
            b_kl = b_sum / b_cnt if b_cnt > 0 else None
            if c_kl is not None and b_kl is not None:
                return cfg.combat_policy_share * c_kl + (1.0 - cfg.combat_policy_share) * b_kl, c_kl, b_kl
            return (c_kl if c_kl is not None else (b_kl if b_kl is not None else 0.0)), c_kl, b_kl

        epoch_reports: list[BootstrapEpochMetrics] = []
        report_step = 0
        for epoch in range(1, cfg.epochs + 1):
            epoch_started = perf_counter()
            rng = np.random.default_rng(cfg.training_seed + epoch * 1009)
            replay_seconds = update_seconds = combat_kl_sum = between_kl_sum = critic_bce_sum = 0.0
            epoch_decisions = combat_choices = between_choices = critic_updates = 0
            last_grads: GradientStepStats | None = None

            win_started = epoch_started
            win_replay_s = win_update_s = win_c_kl = win_b_kl = win_c_bce = 0.0
            win_decisions = win_c_cnt = win_b_cnt = win_c_upd = 0
            shard_order = rng.permutation(num_shards).tolist()

            for shard_done, shard_pos in enumerate(shard_order, 1):
                shard_path, shard_meta = shard_entries[shard_pos]
                shard = read_bootstrap_shard(shard_path, expected_sha256=shard_meta.sha256)
                if shard.decision_count > 0:
                    t0 = perf_counter()
                    steps, critic_inputs, dual_boss = _replay_shard_frames(
                        shard, vocabulary, scene_depth=model_config.noncombat_map_depth, config=cfg,
                    )
                    dt_replay = perf_counter() - t0
                    replay_seconds += dt_replay
                    win_replay_s += dt_replay
                    t1 = perf_counter()
                    perm = rng.permutation(shard.decision_count).astype(np.int64, copy=False)
                    for offset in range(0, shard.decision_count, cfg.batch_decisions):
                        c_kl, b_kl, n_c, n_b, c_bce, has_critic, grad_stats = _train_update_batch(
                            model, optimizer, shard, steps, critic_inputs, dual_boss,
                            perm[offset:offset + cfg.batch_decisions],
                            config=cfg, pool=pool, debug_validation=debug_validation,
                        )
                        combat_kl_sum += c_kl
                        between_kl_sum += b_kl
                        combat_choices += n_c
                        between_choices += n_b
                        win_c_kl += c_kl
                        win_b_kl += b_kl
                        win_c_cnt += n_c
                        win_b_cnt += n_b
                        if has_critic:
                            critic_bce_sum += c_bce
                            critic_updates += 1
                            win_c_bce += c_bce
                            win_c_upd += 1
                        if grad_stats is not None:
                            last_grads = grad_stats
                    dt_update = perf_counter() - t1
                    update_seconds += dt_update
                    win_update_s += dt_update
                    epoch_decisions += shard.decision_count
                    win_decisions += shard.decision_count

                is_last_shard = shard_done == num_shards
                should_report = is_last_shard or (
                    cfg.report_every_shards > 0 and shard_done % cfg.report_every_shards == 0
                )
                if should_report:
                    report_step += 1
                    win_seconds = perf_counter() - win_started
                    w_kl, w_c_kl, w_b_kl = _combine_kl(win_c_kl, win_c_cnt, win_b_kl, win_b_cnt)
                    w_bce = win_c_bce / win_c_upd if win_c_upd > 0 else 0.0
                    lr = optimizer.learning_rate
                    summary: JSONObject = {
                        "bootstrap_policy_kl": w_kl, "bootstrap_combat_policy_kl": w_c_kl,
                        "bootstrap_between_combat_policy_kl": w_b_kl, "bootstrap_critic_bce": w_bce,
                        "actor_gradient_norm": None if last_grads is None else last_grads.actor_gradient_norm,
                        "actor_gradient_clip_scale": None if last_grads is None else last_grads.actor_gradient_clip_scale,
                        "critic_gradient_norm": None if last_grads is None else last_grads.critic_gradient_norm,
                        "critic_gradient_clip_scale": None if last_grads is None else last_grads.critic_gradient_clip_scale,
                        "learning_rate": lr, "adamw_learning_rate": lr,
                        **({"critic_learning_rate": optimizer.critic_learning_rate} if optimizer.critic_learning_rate != lr else {}),
                        "replay_seconds": win_replay_s, "update_seconds": win_update_s, "epoch_seconds": win_seconds,
                    }
                    _emit({
                        "type": "bootstrap_epoch_committed",
                        "epoch": epoch, "epochs": cfg.epochs,
                        "round": report_step, "rounds": total_reports,
                        "shards_completed": shard_done, "shards_total": num_shards,
                        "optimizer_updates": optimizer.step_count, "committed_policy_decisions": win_decisions,
                        "committed_policy_decisions_per_second": win_decisions / max(win_seconds, 1e-6),
                        "commit_interval_seconds": win_seconds, "elapsed_seconds": perf_counter() - started,
                        "bootstrap_policy_kl": w_kl, "bootstrap_combat_policy_kl": w_c_kl,
                        "bootstrap_between_combat_policy_kl": w_b_kl, "bootstrap_critic_bce": w_bce,
                        "learning_rate": lr, "summary": summary,
                    })
                    win_started = perf_counter()
                    win_replay_s = win_update_s = win_c_kl = win_b_kl = win_c_bce = 0.0
                    win_decisions = win_c_cnt = win_b_cnt = win_c_upd = 0

            epoch_seconds = perf_counter() - epoch_started
            policy_kl, combat_kl, between_kl = _combine_kl(
                combat_kl_sum, combat_choices, between_kl_sum, between_choices,
            )
            critic_bce = critic_bce_sum / critic_updates if critic_updates > 0 else 0.0
            lr = optimizer.learning_rate

            report = BootstrapEpochMetrics(
                epoch, optimizer.step_count, epoch_decisions, policy_kl, combat_kl, between_kl,
                critic_bce, lr, replay_seconds, update_seconds, epoch_seconds,
            )
            epoch_reports.append(report)

        checkpoints.mkdir(parents=True, exist_ok=True)
        weights = _cpu_snapshot(model.state_dict())
        optimizer_state = _training_optimizer_state(model, optimizer)
        for group_name, tensors in (("model weights", weights), ("optimizer state", optimizer_state)):
            for key, tensor in tensors.items():
                if (
                    tensor.numel()
                    and (tensor.is_floating_point() or tensor.is_complex())
                    and not bool(torch.isfinite(tensor).all().item())
                ):
                    raise BootstrapError(f"Refusing to publish checkpoint with non-finite {group_name} ({key})")
        write_json(checkpoints / "model.json", model_configuration, durable=True, overwrite=True, sort_keys=True)
        metadata = save_checkpoint(
            checkpoints, cfg.epochs, model_configuration=model_configuration, vocabulary=checkpoint_vocabulary,
            optimizer_configuration=optimizer_config.to_json(), weights=weights,
            optimizer_state=optimizer_state, optimizer_updates=optimizer.step_count,
            curriculum_state=curriculum_state, online_policy_id=f"bootstrap:{cfg.epochs}:{optimizer.step_count}",
            experiment_kind="bootstrap", archived=True, training_configuration=cfg.to_json(),
        )
        if checkpoint_mirror is not None:
            checkpoint_mirror.sync(metadata, reason="final")

        final = epoch_reports[-1]
        _emit({
            "type": "bootstrap_completed", "epoch": cfg.epochs, "round": report_step, "epochs": cfg.epochs,
            "rounds": total_reports,
            "optimizer_updates": optimizer.step_count, "checkpoint": str(metadata.directory),
            "bootstrap_policy_kl": final.policy_kl, "bootstrap_combat_policy_kl": final.combat_policy_kl,
            "bootstrap_between_combat_policy_kl": final.between_combat_policy_kl,
            "bootstrap_critic_bce": final.critic_bce, "learning_rate": final.learning_rate,
            "elapsed_seconds": perf_counter() - started,
        })

    return BootstrapResult(
        experiment, metadata, tuple(epoch_reports), total_episodes, total_decisions, optimizer.step_count,
    )
