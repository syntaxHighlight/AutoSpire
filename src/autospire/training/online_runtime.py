"""Online training runtime helpers, batch containers, and learner initialization."""

import asyncio
import gc
from collections import Counter, deque
from collections.abc import AsyncGenerator, Callable, Generator, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass
from functools import partial
from itertools import count
from math import isfinite
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING

import torch

from autospire.config import ModelConfig, TrainingConfig
from autospire.engine.training_vocabulary import vocabulary_symbols
from autospire.json_types import JSONObject, write_json
from autospire.recipes import RecipeVocabulary
from autospire.representation.recipe_steps import RecipeStep
from autospire.rollouts.qualification import GroupPlan
from autospire.rollouts.recipe_collection import RecipeGroupResult
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.sampling_policy import SamplingPolicy
from autospire.training._support import Emit, PolicyVersion, _optimizer, materialize
from autospire.training.batching import MemoryCalibrator
from autospire.training.checkpoint import (
    CheckpointError,
    CheckpointMetadata,
    LoadedCheckpoint,
    load_checkpoint_tensors,
    load_latest_checkpoint,
    load_model_weights_with_vocab_migration,
    verify_checkpoint_compatibility,
)
from autospire.training.curriculum import CurriculumState
from autospire.training.ema import EMAWeights
from autospire.training.online_outcomes import _round_options
from autospire.training.optimizing import (
    LEARNING_RATE_SCHEDULE_FIELDS,
    make_optimizer,
    optimizer_learning_rates,
)
from autospire.training.publication import TrainingState
from autospire.training.rloo import (
    RLOOBehaviorAuditError,
    RLOOMetrics,
    RLOOOptions,
    Rollout,
    train_rloo,
)
from kernels.torch_device import DeviceExecutor

if TYPE_CHECKING:
    from autospire.training.optimizing import MoonlightOptimizer as Optimizer

_GC_OWNER = Lock()


def _derive_owner_tag_perm(training_seed: int, perm_round: int, size: int = 128) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    gen.manual_seed((training_seed ^ (perm_round * 0x9E3779B1)) & 0x7FFFFFFF)
    return torch.randperm(size, generator=gen, dtype=torch.long)


@asynccontextmanager
async def _round_gc() -> AsyncGenerator[bool]:
    """Move full scans to round boundaries after both models are resident."""
    # GC policy is interpreter-wide. Never thaw a caller's permanent generation.
    if not gc.isenabled() or gc.get_freeze_count() or not _GC_OWNER.acquire(blocking=False):
        yield False
        return
    try:
        gc.disable()
        try:
            gc.collect()
            gc.freeze()
            try:
                yield True
            finally:
                gc.unfreeze()
        finally:
            gc.enable()
            gc.collect()
    finally:
        _GC_OWNER.release()


@contextmanager
def _round_json_writer(
    executor: ThreadPoolExecutor,
) -> Generator[Callable[[Path, JSONObject], None]]:
    """Drain evidence before releasing the experiment lock, including on cancellation."""
    pending: deque[Future[None]] = deque()
    # One manifest and one metrics file for each of the current and lookahead rounds.
    capacity = 4

    def submit(path: Path, payload: JSONObject) -> None:
        while pending and (pending[0].done() or len(pending) >= capacity):
            pending.popleft().result()
        pending.append(executor.submit(write_json, path, payload))

    try:
        yield submit
    finally:
        # On an exceptional exit, drain submitted evidence writes before releasing the lock.
        for write in pending:
            write.result()


def _attempt_directories(parent: Path) -> Iterator[Path]:
    """The experiment lock makes one scan sufficient, including after an interrupted capture."""
    parent.mkdir(exist_ok=True)
    existing = (
        int(path.name[8:]) for path in parent.iterdir()
        if path.name.startswith("attempt-") and path.name[8:].isascii() and path.name[8:].isdigit()
    )
    for index in count(max(existing, default=0) + 1):
        result = parent / f"attempt-{index}"
        result.mkdir()
        yield result


@dataclass(frozen=True, slots=True)
class _CaptureOutput:
    round_index: int
    behavior: TrainingState
    attempt: Path
    started: float
    ready: float
    batching: JSONObject
    scene_compile: JSONObject
    groups: Sequence[RecipeGroupResult]
    round_plans: list[GroupPlan]
    plan_options: RLOOOptions
    sampled_critic_values: Mapping[int, float | tuple[float, float]]
    owner_tag_perm: torch.Tensor | None = None
    run_min_updates: Mapping[str, int] | None = None
    mean_step_updates: float | None = None
    per_step_owner_tag_perm: bool = False


@dataclass(slots=True)
class _OnlineBatch:
    behavior: PolicyVersion
    attempt: Path
    started: float
    ready: float
    summary: JSONObject
    batching: JSONObject
    scene_compile: JSONObject
    groups: list[list[Rollout[RecipeStep]]]
    sources: list[str]
    sampled_critic_values: Mapping[int, float | tuple[float, float]] | None = None
    precomputed: object | None = None
    owner_tag_perm: torch.Tensor | None = None
    run_min_updates: Mapping[str, int] | None = None
    mean_step_updates: float | None = None
    per_step_owner_tag_perm: bool = False

    @property
    def capture_seconds(self) -> float:
        return self.ready - self.started

    def record_update(
        self, metrics: RLOOMetrics, update_seconds: float, memory_calibrator: MemoryCalibrator | None,
        *, debug_validation: bool,
    ) -> None:
        summary = self.summary
        summary.update(metrics.to_json())
        summary.update({
            "capture_seconds": self.capture_seconds,
            "update_seconds": update_seconds,
            **({"memory_calibrator": memory_calibrator.summary()} if memory_calibrator is not None else {}),
        })
        if debug_validation:
            operations = Counter(
                step.action.operation
                for group in self.groups for run in group for step in run.steps if step.has_choice
            )
            summary["selection_action_counts"] = {
                name: operations[name] for name in ("select_one", "finish_selection", "cancel")
            }

    def prepare_commit(
        self,
        round_index: int,
        state: TrainingState,
        options: RLOOOptions,
        *,
        max_round_lag: int = 1,
    ) -> tuple[bool, RLOOOptions]:
        current = state.version
        if not self.groups:
            raise ValueError("No eligible RLOO group")
        steps_per_round = options.ppo_epochs * options.update_minibatches
        if max_round_lag <= 1:
            update_lag = current.optimizer_updates - self.behavior.optimizer_updates
            round_lag = current.completed_rounds - self.behavior.completed_rounds
            max_update_lag = steps_per_round
            if not (0 <= update_lag <= max_update_lag and 0 <= round_lag <= 1):
                raise ValueError(
                    f"Training batch exceeded lag-1 pipeline bounds "
                    f"(round_lag={round_lag}, update_lag={update_lag}, max_update_lag={max_update_lag})"
                )
            return update_lag > 0, _round_options(round_index, options)

        max_update_lag = max_round_lag * steps_per_round
        if self.run_min_updates is not None:
            kept_groups: list[list[Rollout[RecipeStep]]] = []
            kept_sources: list[str] = []
            kept_lags: list[int] = []
            dropped = 0
            for group, source in zip(self.groups, self.sources, strict=True):
                min_upd = self.run_min_updates.get(source, self.behavior.optimizer_updates)
                ep_lag = max(0, current.optimizer_updates - min_upd)
                if ep_lag <= max_update_lag:
                    kept_groups.append(group)
                    kept_sources.append(source)
                    kept_lags.append(ep_lag)
                else:
                    dropped += 1
            if kept_groups:
                if dropped > 0:
                    self.groups = kept_groups
                    self.sources = kept_sources
                    # Precomputed layout referenced the dropped episodes; recompute cleanly.
                    self.precomputed = None
                max_ep_lag = max(kept_lags)
            else:
                # Never drop an entire round if every episode was slow; keep batch and report lag.
                dropped = 0
                max_ep_lag = max(
                    max(0, current.optimizer_updates - self.run_min_updates.get(s, self.behavior.optimizer_updates))
                    for s in self.sources
                )
            mean_step_lag = (
                max(0.0, current.optimizer_updates - self.mean_step_updates)
                if self.mean_step_updates is not None
                else float(max_ep_lag)
            )
            self.summary["stale_dropped_runs"] = dropped
            self.summary["max_policy_lag_updates"] = max_ep_lag
            self.summary["mean_policy_lag_updates"] = mean_step_lag
            return max_ep_lag > 0, _round_options(round_index, options)

        update_lag = current.optimizer_updates - self.behavior.optimizer_updates
        if not (0 <= update_lag <= max_update_lag):
            raise ValueError(
                f"Training batch exceeded streaming pipeline bounds "
                f"(update_lag={update_lag}, max_update_lag={max_update_lag})"
            )
        return update_lag > 0, _round_options(round_index, options)

    def metrics_payload(
        self, round_index: int, *, learner_updates_before: int, update_seconds: float,
        memory_budget_mib: int, learner_scene_compile: JSONObject,
    ) -> JSONObject:
        return {
            "round": round_index,
            "behaviorPolicyID": self.behavior.policy_id,
            "eligibleGroups": self.summary["eligible_groups"],
            "behaviorOptimizerUpdates": self.behavior.optimizer_updates,
            "learnerOptimizerUpdatesBefore": learner_updates_before,
            "captureAndQualificationWallSeconds": self.capture_seconds,
            "updateWallSeconds": update_seconds,
            "onlineRecipeBatching": self.batching,
            "trainingMemoryBudgetMiB": memory_budget_mib,
            "sceneCompile": self.scene_compile,
            "learnerSceneCompile": learner_scene_compile,
            "summary": self.summary,
        }

    def release(self) -> None:
        # Drop the trajectory owners explicitly. The capture task may still
        # retain the batch, and free-threaded Python can defer its finalizer.
        self.groups.clear()
        self.precomputed = None
        self.sampled_critic_values = None


@dataclass(frozen=True, slots=True)
class _RoundUpdate:
    metrics: RLOOMetrics
    seconds: float
    scene_compile: JSONObject
    rates: JSONObject


@dataclass(frozen=True, slots=True, kw_only=True)
class _RoundExecutor:
    """Run one qualified batch on the Learner thread. Publication stays on the training loop."""

    model: RecipePolicy
    optimizer: Optimizer
    debug_validation: bool
    memory_budget_bytes: int
    calibrator: MemoryCalibrator | None
    host_executor: ThreadPoolExecutor | None = None
    train_step: Callable[..., RLOOMetrics] = train_rloo
    collect_curriculum: bool = False
    ema: EMAWeights | None = None
    training_seed: int = 0
    proximal_snapshot: SamplingPolicy | None = None

    def update(
        self,
        round_index: int,
        batch: _OnlineBatch,
        *,
        off_policy: bool,
        round_options: RLOOOptions,
    ) -> _RoundUpdate:
        started = perf_counter()
        shuffle_seed = (self.training_seed ^ (round_index * 0x9E3779B1)) & 0xFFFFFFFF
        ema = self.ema
        on_actor_step = (lambda: ema.update(self.model)) if ema is not None else None
        extra_kwargs = (
            {"proximal_snapshot": self.proximal_snapshot}
            if self.proximal_snapshot is not None
            else {}
        )
        try:
            metrics = self.train_step(
                self.model, self.optimizer, batch.groups, options=round_options,
                debug_validation=self.debug_validation, training_memory_budget_bytes=self.memory_budget_bytes,
                sampled_critic_values=batch.sampled_critic_values, calibrator=self.calibrator, off_policy=off_policy,
                precomputed=batch.precomputed, collect_curriculum=self.collect_curriculum,
                host_executor=self.host_executor,
                shuffle_seed=shuffle_seed,
                on_actor_step=on_actor_step,
                **extra_kwargs,
            )
        except RLOOBehaviorAuditError as error:
            write_json(batch.attempt / "behavior-audit.json", {
                "round": round_index, "policy_id": batch.behavior.policy_id, "episode_index": error.episode_index,
                "run_id": batch.sources[error.episode_index], "settled_step": error.position,
                "choice_index": error.choice_index,
                "absolute_logp_error": error.error if isfinite(error.error) else None,
                "tolerance": error.tolerance, "batch_context": error.batch_context,
            })
            raise
        seconds = perf_counter() - started
        rates = optimizer_learning_rates(self.optimizer) if metrics.did_update else {}
        if (
            metrics.did_update
            and (metrics.actor_steps_performed > 0 or metrics.kl_early_stop)
            and hasattr(self.optimizer, "observe_kl")
        ):
            # Feed decoupled intra-round update_kl (excluding D_lag and rejected stop peaks).
            observed_kl = metrics.update_kl if metrics.update_kl is not None else metrics.approx_kl
            self.optimizer.observe_kl(observed_kl, kl_early_stop=metrics.kl_early_stop)
        return _RoundUpdate(metrics, seconds, self.model.scene_compile_metrics(), rates)


def _started_event(
    *,
    experiment: Path,
    model: RecipePolicy,
    model_config: ModelConfig,
    model_configuration: JSONObject,
    configuration: TrainingConfig,
    optimizer_config: JSONObject,
    version: PolicyVersion,
    move_id: str,
    critic_move_count: int,
    checkpoint_every_rounds: int | None,
    checkpoint_archive_every_rounds: int | None,
    elapsed_seconds: float,
    run_id: str | None,
    mode: str | None,
    commit: str | None,
    adjustment_note: str | None,
    init_from: str | None = None,
) -> JSONObject:
    options = configuration.rloo_options
    optimizer_settings: JSONObject = {
        event: optimizer_config[key] for key, event in LEARNING_RATE_SCHEDULE_FIELDS if key in optimizer_config
    }
    return {
        "type": "rloo_started",
        "policy_id": version.policy_id,
        **({"mode": mode} if mode is not None else {}),
        **({"run_id": run_id} if run_id is not None else {}),
        **({"commit": commit} if commit is not None else {}),
        **({"adjustment_note": adjustment_note} if adjustment_note else {}),
        **({"init_from": init_from} if init_from is not None else {}),
        "experiment_dir": str(experiment.resolve()),
        "rounds": configuration.rounds,
        "groups_per_round": configuration.groups_per_round,
        "group_size": configuration.group_size,
        "training_seed": str(configuration.training_seed),
        "learning_rate": configuration.optimizer.learning_rate,
        "character": configuration.engine.character,
        "ascension": configuration.engine.ascension,
        "completed_rounds": version.completed_rounds,
        "precision": model_config.precision,
        "rollout_characters": list(configuration.rollout_characters),
        "rollout_ascensions": dict(configuration.rollout_ascensions),
        "curriculum": configuration.curriculum.to_json() if configuration.curriculum is not None else None,
        "rewards": configuration.rewards.to_json(),
        "model_configuration": model_configuration,
        "rollout_concurrency": configuration.rollout.concurrency,
        "restart_fraction": configuration.restart_fraction,
        "async_pipeline_lag": configuration.async_pipeline_lag,
        "training_memory_budget_mib": configuration.training_memory_budget_mib,
        "optimizer_updates": version.optimizer_updates,
        "checkpoint_every_rounds": checkpoint_every_rounds,
        "checkpoint_archive_every_rounds": checkpoint_archive_every_rounds,
        "parameter_count": sum(value.numel() for value in model.parameters()),
        "active_parameter_count": model.active_parameter_count(),
        "elapsed_seconds": elapsed_seconds,
        **({"logit_softcap": model_config.logit_softcap} if model_config.logit_softcap is not None else {}),
        **optimizer_settings,
        "weight_decay": configuration.optimizer.weight_decay,
        "critic_learning_rate_multiplier": configuration.optimizer.critic_learning_rate_multiplier,
        **({"critic_learning_rate": configuration.optimizer.critic_learning_rate} if configuration.optimizer.critic_learning_rate is not None else {}),
        "max_grad_norm": options.max_grad_norm,
        "critic_max_grad_norm": options.critic_max_grad_norm,
        "critic_move_vocabulary_id": move_id,
        "critic_move_count": critic_move_count,
        "gamma": options.gamma,
        "gae_lambda": options.gae_lambda,
        "macro_gae_lambda": options.macro_gae_lambda,
        "monte_carlo_mix": options.monte_carlo_mix,
        "strategic_monte_carlo_mix": options.strategic_monte_carlo_mix,
        "advantage_std_floor": options.advantage_std_floor,
        "combat_entropy_weight": options.combat_entropy_weight,
        "between_combat_entropy_weight": options.between_combat_entropy_weight,
        "tail_barrier_weight": options.tail_barrier_weight,
        "tail_uniform_mass": options.tail_uniform_mass,
        "proximal_weight_clip": options.proximal_weight_clip,
        "ema_decay": options.ema_decay,
        "ppo_clip_eps": options.ppo_clip_eps,
        **({"critic_warmup_rounds": options.critic_warmup_rounds} if options.critic_warmup_rounds > 0 else {}),
        "ppo_epochs": options.ppo_epochs,
        "update_minibatches": options.update_minibatches,
        **({"target_kl": options.target_kl} if options.target_kl is not None else {}),
    }


async def _load_restored_checkpoint(
    checkpoints: Path,
    evidence: Path,
    experiment: Path,
    *,
    model_configuration: JSONObject,
    restored: CheckpointMetadata | None,
    learner: DeviceExecutor,
) -> LoadedCheckpoint | None:
    loop = asyncio.get_running_loop()
    if restored is None:
        checkpoint = await loop.run_in_executor(
            learner,
            partial(load_latest_checkpoint, checkpoints, model_configuration=model_configuration),
        )
    else:
        if restored.directory.parent.resolve() != checkpoints.resolve():
            raise ValueError("Restored checkpoint must belong to the locked experiment")
        verify_checkpoint_compatibility(restored, model_configuration=model_configuration)
        checkpoint = await loop.run_in_executor(learner, partial(load_checkpoint_tensors, restored))
    if checkpoint is None and any(evidence.glob("attempt-*")):
        raise ValueError(f"Rollout attempts exist without a published checkpoint in {experiment}")
    return checkpoint


def _initialize_learner_state(
    make_model: Callable[[], RecipePolicy],
    checkpoint: LoadedCheckpoint | None,
    *,
    vocabulary: RecipeVocabulary,
    move_id: str,
    critic_move_count: int,
    checkpoint_vocabulary: JSONObject,
    optimizer_config: JSONObject,
    policy_id: Callable[[int], str],
    emit: Emit,
    ema_decay: float = 0.0,
    init_from: CheckpointMetadata | None = None,
) -> tuple[RecipePolicy, Optimizer, PolicyVersion, EMAWeights | None]:
    model = make_model()
    allow_migration = "symbols" in checkpoint_vocabulary
    if checkpoint is None:
        if init_from is not None:
            weights, _, _ = load_model_weights_with_vocab_migration(
                init_from,
                model.state_dict(),
                vocabulary_id=vocabulary.message.vocabulary_id,
                table_size=vocabulary.table_size,
                new_symbols=lambda: vocabulary_symbols(vocabulary.message),
                move_id=move_id,
                critic_move_count=critic_move_count,
                new_moves=vocabulary.message.moves,
                allow_migration=allow_migration,
                emit=emit,
                migration_round=0,
            )
            model.load_weights(weights)
        optimizer = make_optimizer(model, optimizer_config)
        ema = EMAWeights(model, decay=ema_decay) if ema_decay > 0.0 else None
        materialize()
        return model, optimizer, PolicyVersion(0, 0, policy_id(0)), ema
    metadata = checkpoint.metadata
    weights, opt_state, _ = load_model_weights_with_vocab_migration(
        metadata,
        model.state_dict(),
        vocabulary_id=vocabulary.message.vocabulary_id,
        table_size=vocabulary.table_size,
        new_symbols=lambda: vocabulary_symbols(vocabulary.message),
        weights=checkpoint.weights,
        optimizer_state=checkpoint.optimizer_state,
        move_id=move_id,
        critic_move_count=critic_move_count,
        new_moves=vocabulary.message.moves,
        allow_migration=allow_migration,
        emit=emit,
        migration_round=metadata.completed_rounds,
    )
    assert opt_state is not None
    optimizer = _optimizer(
        model, optimizer_config, opt_state, expected_updates=metadata.optimizer_updates,
    )
    model.load_weights(weights)
    ema = EMAWeights(model, decay=ema_decay) if ema_decay > 0.0 else None
    if ema is not None and checkpoint.ema_weights is not None:
        ema_weights, _, _ = load_model_weights_with_vocab_migration(
            metadata,
            model.state_dict(),
            vocabulary_id=vocabulary.message.vocabulary_id,
            table_size=vocabulary.table_size,
            new_symbols=lambda: vocabulary_symbols(vocabulary.message),
            weights=checkpoint.ema_weights,
            move_id=move_id,
            critic_move_count=critic_move_count,
            new_moves=vocabulary.message.moves,
            allow_migration=allow_migration,
        )
        ema.load_state_dict(ema_weights, step=metadata.ema_step)
    materialize()
    version = PolicyVersion(
        metadata.completed_rounds,
        metadata.optimizer_updates,
        metadata.online_policy_id or policy_id(metadata.optimizer_updates),
    )
    return model, optimizer, version, ema


def _initial_training_state(
    version: PolicyVersion,
    metadata: CheckpointMetadata | None,
    ready: torch.cuda.Event | None,
    configuration: TrainingConfig,
) -> TrainingState:
    curriculum = None
    if configuration.curriculum is not None:
        saved = None if metadata is None else metadata.curriculum_state
        if saved is not None:
            curriculum = CurriculumState.from_json(configuration, saved)
        else:
            previous = metadata.training_configuration if metadata is not None else None
            if previous is not None and previous.get("curriculum") is not None:
                raise CheckpointError("Missing curriculum progress on resume")
            curriculum = CurriculumState.initial(configuration)
    return TrainingState(
        version=version,
        curriculum=curriculum,
        ready=ready,
        evaluated_round=0 if metadata is None else metadata.evaluated_round,
        evaluation_receipts=None if metadata is None else metadata.evaluation_receipts,
        evaluated_openings=None if metadata is None else metadata.evaluated_openings,
    )


def _write_model_graph_preview(experiment: Path, model: RecipePolicy) -> None:
    try:
        from autospire.representation.preview import reflect_model_graph

        extra_meta = {"Active parameters": f"{model.active_parameter_count():,}"}
        (experiment / "model-graph.json").write_text(
            reflect_model_graph(model, experiment.name, extra_metadata=extra_meta),
            encoding="utf-8",
        )
    except OSError:
        pass
