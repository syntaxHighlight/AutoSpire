"""Offline Actor distillation over `autospire-bootstrap-v2` joint action distributions."""

from __future__ import annotations

import json
import math
from collections import deque
from collections.abc import Sequence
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
    DEFAULT_CRITIC_MAX_GRAD_NORM,
    DEFAULT_MAX_GRAD_NORM,
    LearningRateSchedule,
    ModelConfig,
    OptimizerConfig,
    read_config,
)
from autospire.engine import critic_move_vocabulary, load_catalog
from autospire.engine.training_vocabulary import checkpoint_vocabulary_metadata, numeric_symbol_ids, vocabulary_symbols
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject, JSONValue, write_json
from autospire.recipes import RecipeVocabulary
from autospire.representation.critic_inputs import CriticInputs
from autospire.representation.recipe_steps import RecipeStep
from autospire.rollouts.recipe_collection import recipe_vocabulary
from autospire.storage import S3Backend
from autospire.torch_model.recipe_policy import PreparedTrainingBatch, RecipePolicy
from autospire.torch_model.recipe_runtime import recipe_policy
from autospire.training._support import (
    Emit,
    _configure_memory,
    _cpu_snapshot,
    _training_optimizer_state,
    forward_packed_batch,
    materialize,
    require_finite_tensors,
)
from autospire.training.checkpoint import (
    CheckpointMetadata,
    ExperimentLock,
    load_model_weights_with_vocab_migration,
    save_checkpoint,
    verify_checkpoint_compatibility,
)
from autospire.training.online_runtime import _write_model_graph_preview
from autospire.training.optimizing import MoonlightOptimizer, make_optimizer, optimizer_learning_rates
from autospire.training.publication import CheckpointMirror
from autospire.training.rloo_math import explained_variance_from_moments
from autospire.training.rloo_update import GradientStepStats, _zero_all_grads, commit_gradient_step
from kernels.torch_device import default_device, to_device


@dataclass(frozen=True, slots=True)
class BootstrapConfig:
    """Hyperparameters for offline Actor distillation."""

    epochs: int = 3
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    learning_rate_schedule: LearningRateSchedule = "cosine"
    warmup_ratio: float = 0.05
    warmup_updates: int | None = None
    min_learning_rate_ratio: float = 0.1
    combat_policy_share: float = 0.65
    max_grad_norm: float | None = DEFAULT_MAX_GRAD_NORM
    train_critic: bool = True
    critic_max_grad_norm: float | None = DEFAULT_CRITIC_MAX_GRAD_NORM
    critic_learning_rate_multiplier: float = 1.0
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
        if not isinstance(self.train_critic, bool):
            raise ValueError("BootstrapConfig.train_critic must be a boolean")
        if self.max_grad_norm is not None and (
            isinstance(self.max_grad_norm, bool)
            or not math.isfinite(self.max_grad_norm)
            or self.max_grad_norm <= 0.0
        ):
            raise ValueError("BootstrapConfig.max_grad_norm must be None or a positive finite number")
        if self.critic_max_grad_norm is not None and (
            isinstance(self.critic_max_grad_norm, bool)
            or not math.isfinite(self.critic_max_grad_norm)
            or self.critic_max_grad_norm <= 0.0
        ):
            raise ValueError("BootstrapConfig.critic_max_grad_norm must be None or a positive finite number")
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
            "learningRateSchedule": self.learning_rate_schedule, "warmupRatio": self.warmup_ratio,
            **({"warmupUpdates": self.warmup_updates} if self.warmup_updates is not None else {}),
            "minLearningRateRatio": self.min_learning_rate_ratio, "combatPolicyShare": self.combat_policy_share,
            "maxGradNorm": self.max_grad_norm, "trainCritic": self.train_critic,
            "criticMaxGradNorm": self.critic_max_grad_norm,
            **(
                {"criticLearningRateMultiplier": self.critic_learning_rate_multiplier}
                if self.critic_learning_rate_multiplier != 1.0 else {}
            ),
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
    learning_rate: float
    replay_seconds: float
    update_seconds: float
    epoch_seconds: float
    critic_bce: float | None = None
    critic_brier: float | None = None
    critic_ev: float | None = None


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
    size: int
    terminal_y: NDArray[np.float32] | None = None
    critic_weights: NDArray[np.float32] | None = None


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
) -> tuple[
    list[RecipeStep], NDArray[np.bool_], list[CriticInputs] | None,
    NDArray[np.float32] | None, NDArray[np.float32] | None,
]:
    replayed = replay_bootstrap_shard(
        shard, vocabulary, scene_depth=scene_depth, record_steps=True, privileged=config.train_critic,
        timeout_seconds=config.timeout_seconds, max_steps=config.decision_budget,
        workers=config.replay_workers, concurrency=config.replay_concurrency,
    )
    if len(replayed) != shard.episode_count:
        raise BootstrapReplayError(f"Replayed {len(replayed)} episodes, expected {shard.episode_count}")
    steps: list[RecipeStep] = []
    in_combat = np.empty(shard.decision_count, dtype=np.bool_)
    critic_inputs: list[CriticInputs] | None = [] if config.train_critic else None
    terminal_y = np.empty(shard.decision_count, dtype=np.float32) if config.train_critic else None
    critic_weights = np.empty(shard.decision_count, dtype=np.float32) if config.train_critic else None
    for ep_idx, ep in enumerate(replayed):
        start, stop = int(shard.step_starts[ep_idx]), int(shard.step_starts[ep_idx + 1])
        expected = stop - start
        if ep is None or len(ep.steps) != expected:
            raise BootstrapReplayError(f"Episode {ep_idx} replay produced invalid step count")
        steps.extend(ep.steps)
        if critic_inputs is not None and terminal_y is not None and critic_weights is not None:
            raw_critic = ep.critic_inputs
            if raw_critic is None or len(raw_critic) != expected or any(item is None for item in raw_critic):
                raise BootstrapReplayError(f"Episode {ep_idx} replay missing privileged critic inputs")
            critic_inputs.extend(item for item in raw_critic if item is not None)
            terminal_y[start:stop] = 1.0 if shard.outcomes[ep_idx] == "victory" else 0.0
            critic_weights[start:stop] = 1.0
        for idx, step in enumerate(ep.steps, start):
            frame = step.decision.native_frame
            assert frame is not None
            in_combat[idx] = bool(frame.view.in_combat)
    if len(steps) != shard.decision_count:
        raise BootstrapReplayError(f"Flattened replay steps {len(steps)} != shard decisions {shard.decision_count}")
    return steps, in_combat, critic_inputs, terminal_y, critic_weights


def _phase_weights(combat_count: int, between_count: int, combat_share: float) -> tuple[float, float]:
    if combat_count > 0 and between_count > 0:
        return combat_share / combat_count, (1.0 - combat_share) / between_count
    if combat_count > 0:
        return 1.0 / combat_count, 0.0
    return (0.0, 1.0 / between_count) if between_count > 0 else (0.0, 0.0)


def _summarize_critic_moments(moments: Sequence[float]) -> tuple[float | None, float | None, float | None]:
    count, wins, bce_sum, residual_sum, sq_err_sum = moments
    if not count:
        return None, None, None
    ev = explained_variance_from_moments(
        wins * (count - wins) / count,
        max(0.0, sq_err_sum - residual_sum * residual_sum / count),
        int(count),
    )
    return bce_sum / count, sq_err_sum / count, ev


def _prepare_microbatch(
    model: RecipePolicy, shard: BootstrapShard, steps: Sequence[RecipeStep],
    combat_mask: NDArray[np.bool_], mb_indices: NDArray[np.int64], *,
    policy_scales: tuple[float, float],
    critic_inputs: Sequence[CriticInputs] | None = None,
    terminal_y: NDArray[np.float32] | None = None,
    critic_weights: NDArray[np.float32] | None = None,
) -> _PreparedMicrobatch:
    idx_list = mb_indices.tolist()
    m = len(idx_list)
    mb_critic = [critic_inputs[i] for i in idx_list] if critic_inputs is not None else None
    prepared = model.prepare_training_batch(
        (([steps[i] for i in idx_list], tuple(range(m)), (True,) * m),),
        critic_inputs=mb_critic,
    )
    if prepared.packed is None or prepared.packed.policy_count != m:
        raise BootstrapReplayError("Prepared bootstrap microbatch has no action routes")
    packed_counts = (prepared.packed.action_groups >= 0).sum(axis=1, dtype=np.int64)
    if prepared.policy_inv_order is not None:
        packed_counts = packed_counts[np.asarray(prepared.policy_inv_order, dtype=np.int64)]
    expected_counts = shard.action_counts[mb_indices].astype(np.int64)
    if not np.array_equal(packed_counts, expected_counts):
        raise BootstrapReplayError("Packed legal action counts diverged from bootstrap shard action_counts")
    k_max = prepared.packed.k_max
    teacher_logp = np.full((m, k_max), -np.inf, dtype=np.float32)
    for row, idx in enumerate(idx_list):
        s0, s1 = int(shard.logp_starts[idx]), int(shard.logp_starts[idx + 1])
        teacher_logp[row, : s1 - s0] = shard.log_probs[s0:s1].astype(np.float32, copy=False)
    in_combat = combat_mask[mb_indices]
    is_choice = shard.action_counts[mb_indices] > 1
    p_w = np.where(is_choice, np.where(in_combat, policy_scales[0], policy_scales[1]), 0.0).astype(np.float32)

    return _PreparedMicrobatch(
        prepared, teacher_logp, p_w, in_combat.astype(np.float32), is_choice.astype(np.float32), m,
        terminal_y=None if terminal_y is None else terminal_y[mb_indices],
        critic_weights=None if critic_weights is None else critic_weights[mb_indices],
    )


def _train_update_batch(
    model: RecipePolicy, optimizer: MoonlightOptimizer, shard: BootstrapShard,
    steps: Sequence[RecipeStep], combat_mask: NDArray[np.bool_],
    update_indices: NDArray[np.int64], *, config: BootstrapConfig, pool: ThreadPoolExecutor, debug_validation: bool,
    critic_inputs: Sequence[CriticInputs] | None = None,
    terminal_y: NDArray[np.float32] | None = None,
    critic_weights: NDArray[np.float32] | None = None,
) -> tuple[float, float, int, int, tuple[float, float, float, float, float], GradientStepStats | None]:
    device = model.device
    in_combat_u = combat_mask[update_indices]
    choice_u = shard.action_counts[update_indices] > 1
    n_c = int(np.count_nonzero(in_combat_u & choice_u))
    n_b = int(np.count_nonzero((~in_combat_u) & choice_u))
    has_critic = config.train_critic and critic_inputs is not None and critic_weights is not None and len(update_indices) > 0
    if n_c == 0 and n_b == 0 and not has_critic:
        return 0.0, 0.0, 0, 0, (0.0, 0.0, 0.0, 0.0, 0.0), None
    policy_scales = _phase_weights(n_c, n_b, config.combat_policy_share)
    critic_weight_sum = float(critic_weights[update_indices].sum()) if has_critic and critic_weights is not None else 1.0

    mb_slices = [update_indices[s:s + config.microbatch_decisions] for s in range(0, len(update_indices), config.microbatch_decisions)]
    pending: deque[Future[_PreparedMicrobatch]] = deque()
    next_mb = 0
    for _ in range(min(2, len(mb_slices))):
        pending.append(pool.submit(
            _prepare_microbatch, model, shard, steps, combat_mask, mb_slices[next_mb],
            policy_scales=policy_scales,
            critic_inputs=critic_inputs, terminal_y=terminal_y, critic_weights=critic_weights,
        ))
        next_mb += 1

    _zero_all_grads(model, optimizer)
    zero = torch.zeros((), dtype=torch.float32, device=device)
    combat_kl_acc = between_kl_acc = zero
    critic_acc = torch.zeros(5, dtype=torch.float32, device=device)
    did_backward = False
    try:
        while pending:
            mb = pending.popleft().result()
            if next_mb < len(mb_slices):
                pending.append(pool.submit(
                    _prepare_microbatch, model, shard, steps, combat_mask, mb_slices[next_mb],
                    policy_scales=policy_scales,
                    critic_inputs=critic_inputs, terminal_y=terminal_y, critic_weights=critic_weights,
                ))
                next_mb += 1
            forwarded = forward_packed_batch(model, mb.batch)
            student_logp, valid_mask = forwarded.log_probs.float(), forwarded.valid_mask
            # Undo float16 rounding per decision, preserving the joint mass of every legal leaf.
            t_raw = to_device(mb.teacher_logp, device).masked_fill(~valid_mask, -float("inf"))
            t_logp = F.log_softmax(t_raw, dim=-1)
            t_prob = torch.where(valid_mask, torch.exp(t_logp), zero)
            kl_terms = torch.where(valid_mask & (t_prob > 0), t_prob * (t_logp - student_logp), zero)
            kl_step = kl_terms.sum(dim=-1)

            total_loss = (kl_step * to_device(mb.policy_weights, device)).sum() if (n_c > 0 or n_b > 0) else zero
            if has_critic and forwarded.critic_output is not None and mb.terminal_y is not None and mb.critic_weights is not None:
                c_logits = forwarded.critic_output.win_logit.float()
                c_targets = to_device(mb.terminal_y, device)
                c_weights = to_device(mb.critic_weights, device)
                c_losses = F.binary_cross_entropy_with_logits(c_logits, c_targets, reduction="none")
                total_loss = total_loss + (c_losses * c_weights).sum() / critic_weight_sum
                with torch.no_grad():
                    residual = c_logits.detach().sigmoid() - c_targets
                    critic_acc = critic_acc + torch.stack((
                        torch.ones_like(c_targets).sum(),
                        c_targets.sum(),
                        c_losses.detach().sum(),
                        residual.sum(),
                        residual.square().sum(),
                    ))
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

        grad_stats = (
            commit_gradient_step(
                model, optimizer, max_grad_norm=config.max_grad_norm,
                critic_max_grad_norm=config.critic_max_grad_norm if has_critic else None,
                debug_validation=debug_validation,
                critic_only=(n_c == 0 and n_b == 0),
            )
            if did_backward else None
        )
    finally:
        while pending:
            pending.popleft().cancel()
        _zero_all_grads(model, optimizer)

    packed = torch.cat((torch.stack((combat_kl_acc, between_kl_acc)), critic_acc)).cpu().tolist()
    c_kl, b_kl = float(packed[0]), float(packed[1])
    critic_moments = (float(packed[2]), float(packed[3]), float(packed[4]), float(packed[5]), float(packed[6]))
    return c_kl, b_kl, n_c, n_b, critic_moments, grad_stats


def _init_student_model(
    model_config: ModelConfig, vocabulary: RecipeVocabulary, *,
    move_id: str, critic_move_count: int, checkpoint_vocabulary: JSONObject,
    device: torch.device, training_seed: int, init_from: CheckpointMetadata | None,
    train_critic: bool = True,
) -> RecipePolicy:
    torch.manual_seed(training_seed)
    model = recipe_policy(
        vocabulary.table_size, model_config, critic_move_count=critic_move_count,
        device=device, numeric_symbol_ids=numeric_symbol_ids(vocabulary.message),
    )
    if init_from is not None:
        verify_checkpoint_compatibility(init_from, model_configuration=model_config.to_json(), vocabulary=checkpoint_vocabulary)
        weights, _, _ = load_model_weights_with_vocab_migration(
            init_from,
            model.state_dict(),
            vocabulary_id=vocabulary.message.vocabulary_id,
            table_size=vocabulary.table_size,
            new_symbols=lambda: vocabulary_symbols(vocabulary.message),
            move_id=move_id,
            critic_move_count=critic_move_count,
            new_moves=vocabulary.message.moves,
        )
        model.load_weights(weights)
    if not train_critic:
        # Exclude the Critic entirely when actor-only bootstrap is requested so
        # decoupled weight decay cannot update it either.
        model.critic.requires_grad_(False)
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
    init_from: CheckpointMetadata | None = None,
    debug_validation: bool = False,
    device: torch.device | None = None,
) -> BootstrapResult:
    """Minimize forward KL over legal actions and publish the student for online calibration."""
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
            training_seed=cfg.training_seed, init_from=init_from, train_critic=cfg.train_critic,
        )
        optimizer = make_optimizer(model, optimizer_config)
        materialize()
        _write_model_graph_preview(experiment, model)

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
            "combat_policy_share": cfg.combat_policy_share, "max_grad_norm": cfg.max_grad_norm,
            "train_critic": cfg.train_critic, "critic_max_grad_norm": cfg.critic_max_grad_norm,
            "microbatch_decisions": cfg.microbatch_decisions,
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
            replay_seconds = update_seconds = combat_kl_sum = between_kl_sum = 0.0
            epoch_decisions = combat_choices = between_choices = 0
            epoch_critic_moments = [0.0, 0.0, 0.0, 0.0, 0.0]
            last_grads: GradientStepStats | None = None

            win_started = epoch_started
            win_replay_s = win_update_s = win_c_kl = win_b_kl = 0.0
            win_decisions = win_c_cnt = win_b_cnt = 0
            win_critic_moments = [0.0, 0.0, 0.0, 0.0, 0.0]
            shard_order = rng.permutation(num_shards).tolist()

            for shard_done, shard_pos in enumerate(shard_order, 1):
                shard_path, shard_meta = shard_entries[shard_pos]
                shard = read_bootstrap_shard(shard_path, expected_sha256=shard_meta.sha256)
                if shard.decision_count > 0:
                    t0 = perf_counter()
                    steps, combat_mask, critic_inputs, terminal_y, critic_weights = _replay_shard_frames(
                        shard, vocabulary, scene_depth=model_config.noncombat_map_depth, config=cfg,
                    )
                    dt_replay = perf_counter() - t0
                    replay_seconds += dt_replay
                    win_replay_s += dt_replay
                    t1 = perf_counter()
                    perm = rng.permutation(shard.decision_count).astype(np.int64, copy=False)
                    for offset in range(0, shard.decision_count, cfg.batch_decisions):
                        c_kl, b_kl, n_c, n_b, c_moments, grad_stats = _train_update_batch(
                            model, optimizer, shard, steps, combat_mask,
                            perm[offset:offset + cfg.batch_decisions],
                            config=cfg, pool=pool, debug_validation=debug_validation,
                            critic_inputs=critic_inputs, terminal_y=terminal_y, critic_weights=critic_weights,
                        )
                        combat_kl_sum += c_kl
                        between_kl_sum += b_kl
                        combat_choices += n_c
                        between_choices += n_b
                        win_c_kl += c_kl
                        win_b_kl += b_kl
                        win_c_cnt += n_c
                        win_b_cnt += n_b
                        for i, val in enumerate(c_moments):
                            epoch_critic_moments[i] += val
                            win_critic_moments[i] += val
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
                    w_c_bce, w_c_brier, w_c_ev = _summarize_critic_moments(win_critic_moments)
                    lr = optimizer.learning_rate
                    critic_summary: JSONObject = (
                        {
                            "bootstrap_critic_bce": w_c_bce,
                            "bootstrap_critic_brier": w_c_brier,
                            "bootstrap_critic_ev": w_c_ev,
                            "critic_gradient_norm": None if last_grads is None else last_grads.critic_gradient_norm,
                            "critic_gradient_clip_scale": (
                                None if last_grads is None else last_grads.critic_gradient_clip_scale
                            ),
                        }
                        if cfg.train_critic
                        else {}
                    )
                    summary: JSONObject = {
                        "bootstrap_policy_kl": w_kl, "bootstrap_combat_policy_kl": w_c_kl,
                        "bootstrap_between_combat_policy_kl": w_b_kl,
                        **critic_summary,
                        "actor_gradient_norm": None if last_grads is None else last_grads.actor_gradient_norm,
                        "actor_gradient_clip_scale": None if last_grads is None else last_grads.actor_gradient_clip_scale,
                        **optimizer_learning_rates(optimizer),
                        "replay_seconds": win_replay_s, "update_seconds": win_update_s, "epoch_seconds": win_seconds,
                    }
                    critic_top: JSONObject = (
                        {
                            "bootstrap_critic_bce": w_c_bce,
                            "bootstrap_critic_brier": w_c_brier,
                            "bootstrap_critic_ev": w_c_ev,
                        }
                        if cfg.train_critic
                        else {}
                    )
                    _emit({
                        "type": "bootstrap_epoch_committed",
                        "epoch": epoch, "epochs": cfg.epochs,
                        "round": report_step, "rounds": total_reports,
                        "shards_completed": shard_done, "shards_total": num_shards,
                        "optimizer_updates": optimizer.step_count, "committed_policy_decisions": win_decisions,
                        "committed_policy_decisions_per_second": win_decisions / max(win_seconds, 1e-6),
                        "commit_interval_seconds": win_seconds, "elapsed_seconds": perf_counter() - started,
                        "bootstrap_policy_kl": w_kl, "bootstrap_combat_policy_kl": w_c_kl,
                        "bootstrap_between_combat_policy_kl": w_b_kl,
                        **critic_top,
                        "learning_rate": lr, "summary": summary,
                    })
                    win_started = perf_counter()
                    win_replay_s = win_update_s = win_c_kl = win_b_kl = 0.0
                    win_decisions = win_c_cnt = win_b_cnt = 0
                    win_critic_moments = [0.0, 0.0, 0.0, 0.0, 0.0]

            epoch_seconds = perf_counter() - epoch_started
            policy_kl, combat_kl, between_kl = _combine_kl(
                combat_kl_sum, combat_choices, between_kl_sum, between_choices,
            )
            critic_bce, critic_brier, critic_ev = _summarize_critic_moments(epoch_critic_moments)
            lr = optimizer.learning_rate

            report = BootstrapEpochMetrics(
                epoch, optimizer.step_count, epoch_decisions, policy_kl, combat_kl, between_kl,
                lr, replay_seconds, update_seconds, epoch_seconds,
                critic_bce=critic_bce, critic_brier=critic_brier, critic_ev=critic_ev,
            )
            epoch_reports.append(report)

        checkpoints.mkdir(parents=True, exist_ok=True)
        weights = _cpu_snapshot(model.state_dict())
        optimizer_state = _training_optimizer_state(model, optimizer)
        require_finite_tensors(
            (("model weights", weights), ("optimizer state", optimizer_state)),
            error_type=BootstrapError,
            context="before checkpoint publication",
        )
        write_json(checkpoints / "model.json", model_configuration, durable=True, overwrite=True, sort_keys=True)
        metadata = save_checkpoint(
            checkpoints, cfg.epochs, model_configuration=model_configuration, vocabulary=checkpoint_vocabulary,
            optimizer_configuration=optimizer_config.to_json(), weights=weights,
            optimizer_state=optimizer_state, optimizer_updates=optimizer.step_count,
            online_policy_id=f"bootstrap:{cfg.epochs}:{optimizer.step_count}",
            experiment_kind="bootstrap", archived=True, training_configuration=cfg.to_json(),
        )
        if checkpoint_mirror is not None:
            checkpoint_mirror.sync(metadata, reason="final")

        final = epoch_reports[-1]
        final_critic: JSONObject = (
            {
                "bootstrap_critic_bce": final.critic_bce,
                "bootstrap_critic_brier": final.critic_brier,
                "bootstrap_critic_ev": final.critic_ev,
            }
            if cfg.train_critic
            else {}
        )
        _emit({
            "type": "bootstrap_completed", "epoch": cfg.epochs, "round": report_step, "epochs": cfg.epochs,
            "rounds": total_reports,
            "optimizer_updates": optimizer.step_count, "checkpoint": str(metadata.directory),
            "bootstrap_policy_kl": final.policy_kl, "bootstrap_combat_policy_kl": final.combat_policy_kl,
            "bootstrap_between_combat_policy_kl": final.between_combat_policy_kl,
            **final_critic,
            "learning_rate": final.learning_rate,
            "elapsed_seconds": perf_counter() - started,
        })

    return BootstrapResult(
        experiment, metadata, tuple(epoch_reports), total_episodes, total_decisions, optimizer.step_count,
    )
