"""Online training runtime helpers, batch containers, and learner initialization."""

import asyncio
import gc
from collections import Counter, deque
from collections.abc import AsyncGenerator, Callable, Generator, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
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
from autospire.torch_model.visible_round import VisibleRound
from autospire.training._support import Emit, PolicyVersion, _optimizer, materialize
from autospire.training.adaptive_entropy import AdaptiveEntropyState
from autospire.training.adaptive_lr import AdaptiveLrState
from autospire.training.adaptive_schedules import AdaptiveScheduleState, EpisodeStepScaleObservation
from autospire.training.batching import MemoryCalibrator
from autospire.training.checkpoint import (
    CheckpointMetadata,
    LoadedCheckpoint,
    load_checkpoint_tensors,
    load_checkpoint_weights,
    load_latest_checkpoint,
    remap_checkpoint_vocabulary,
    verify_checkpoint_compatibility,
    verify_checkpoint_tensors,
)
from autospire.training.critic_credit import ActClearRates
from autospire.training.curriculum import CurriculumObservation, CurriculumState
from autospire.training.online_outcomes import _resume_curriculum, _round_options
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
    visible_round: VisibleRound
    owner_tag_perm: torch.Tensor | None = None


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
    auxiliary: list[Sequence[RecipeStep]]
    sources: list[str]
    curriculum_observations: list[CurriculumObservation]
    act_clear_observations: list[tuple[str, int, bool, bool, bool]]
    visible_round: VisibleRound
    precomputed: object | None = None
    planned_difference_enabled: bool | None = None
    owner_tag_perm: torch.Tensor | None = None
    step_scale_observations: list[EpisodeStepScaleObservation] = field(default_factory=list)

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
        self, round_index: int, state: TrainingState, options: RLOOOptions,
    ) -> tuple[bool, RLOOOptions]:
        current = state.version
        update_lag = current.optimizer_updates - self.behavior.optimizer_updates
        round_lag = current.completed_rounds - self.behavior.completed_rounds
        if not (0 <= update_lag <= options.ppo_epochs and 0 <= round_lag <= 1):
            raise ValueError("Training batch exceeded configured asyncPipelineLag")
        off_policy = current.optimizer_updates != self.behavior.optimizer_updates
        round_opts = _round_options(round_index, options, state.adaptive_entropy, state.adaptive_schedules)
        if (
            self.precomputed is not None
            and self.planned_difference_enabled is not None
            and self.planned_difference_enabled != round_opts.difference_enabled
        ):
            self.precomputed = None
        if not self.groups and (not round_opts.difference_enabled or not any(
            any(step.has_visible_targets for step in steps)
            for steps in self.auxiliary
        )):
            raise ValueError("No eligible RLOO group or usable successor targets")
        return off_policy, round_opts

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
        self.auxiliary.clear()
        self.step_scale_observations.clear()
        self.precomputed = None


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
    options: RLOOOptions
    scheduled: bool
    debug_validation: bool
    memory_budget_bytes: int
    calibrator: MemoryCalibrator | None
    host_executor: ThreadPoolExecutor | None = None
    train_step: Callable[..., RLOOMetrics] = train_rloo

    def update(
        self, round_index: int, batch: _OnlineBatch, *, off_policy: bool = False,
        round_options: RLOOOptions | None = None,
    ) -> _RoundUpdate:
        started = perf_counter()
        active_options = self.options if round_options is None else round_options
        try:
            metrics = self.train_step(
                self.model, self.optimizer, batch.groups, options=active_options, auxiliary=batch.auxiliary,
                debug_validation=self.debug_validation, training_memory_budget_bytes=self.memory_budget_bytes,
                visible_round=batch.visible_round, calibrator=self.calibrator, off_policy=off_policy,
                precomputed=batch.precomputed,
                host_executor=self.host_executor,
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
        batch.summary["critic_visible"] = batch.visible_round.metrics()
        seconds = perf_counter() - started
        rates = optimizer_learning_rates(self.optimizer) if self.scheduled and metrics.did_update else {}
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
    scheduled_openings: bool,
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
    has_active_subset = (
        model_config.character_experts is not None
        or model_config.scene_experts is not None
        or model_config.scene_action_heads
        or model_config.critic.domain_readouts
    )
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
        **({"rollout_characters": list(configuration.rollout_characters)} if scheduled_openings else {}),
        "model_configuration": model_configuration,
        "rollout_concurrency": configuration.rollout.concurrency,
        "training_memory_budget_mib": configuration.training_memory_budget_mib,
        "optimizer_updates": version.optimizer_updates,
        "difference_grad_cap": options.difference_grad_cap,
        "checkpoint_every_rounds": checkpoint_every_rounds,
        "checkpoint_archive_every_rounds": checkpoint_archive_every_rounds,
        "parameter_count": sum(value.numel() for value in model.parameters()),
        **({"active_parameter_count": model.active_parameter_count()} if has_active_subset else {}),
        "elapsed_seconds": elapsed_seconds,
        **({"logit_softcap": model_config.logit_softcap} if model_config.logit_softcap is not None else {}),
        **({"scene_experts": model_config.scene_experts.to_json()} if model_config.scene_experts is not None else {}),
        "scene_action_heads": model_config.scene_action_heads,
        "critic_act_boss_heads": model_config.critic.act_boss_heads,
        "critic_domain_readouts": model_config.critic.domain_readouts,
        **optimizer_settings,
        "weight_decay": configuration.optimizer.weight_decay,
        "critic_learning_rate_multiplier": configuration.optimizer.critic_learning_rate_multiplier,
        "max_grad_norm": options.max_grad_norm,
        "critic_max_grad_norm": options.critic_max_grad_norm,
        "critic_move_vocabulary_id": move_id,
        "critic_move_count": critic_move_count,
        "critic_lambda": options.critic_lambda,
        "combat_lambda": options.combat_lambda,
        "combat_terminal_mix": options.combat_terminal_mix,
        "combat_policy_share": options.combat_policy_share,
        "critic_trunk_grad_scale": options.critic_trunk_grad_scale,
        "ppo_epochs": options.ppo_epochs,
        "pure_victory": options.pure_victory,
        **({"target_kl": options.target_kl} if options.target_kl is not None else {}),
        **(
            {"difference_min_cold_start_rounds": options.difference_min_cold_start_rounds}
            if options.difference_min_cold_start_rounds is not None else {}
        ),
        "difference_anneal_rounds": options.difference_anneal_rounds,
        **(
            {"adaptive_entropy": options.adaptive_entropy.to_json()}
            if options.adaptive_entropy is not None else {}
        ),
        **(
            {"adaptive_lr": options.adaptive_lr.to_json()}
            if options.adaptive_lr is not None else {}
        ),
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
    init_from: CheckpointMetadata | None = None,
) -> tuple[RecipePolicy, Optimizer, PolicyVersion]:
    model = make_model()
    if checkpoint is None:
        if init_from is not None:
            weights = load_checkpoint_weights(init_from)
            if "symbols" in checkpoint_vocabulary and (
                init_from.vocabulary.get("recipeVocabularyID") != vocabulary.message.vocabulary_id
                or init_from.vocabulary.get("tableSize") != vocabulary.table_size
                or init_from.vocabulary.get("criticMoveVocabularyID") != move_id
                or init_from.vocabulary.get("criticMoveCount") != critic_move_count
            ):
                weights, _, report = remap_checkpoint_vocabulary(
                    weights,
                    None,
                    old_vocabulary=init_from.vocabulary,
                    new_symbols=vocabulary_symbols(vocabulary.message),
                    new_moves=vocabulary.message.moves,
                    new_move_id=move_id,
                    expected_weights=model.state_dict(),
                )
                if report.migrated:
                    emit({
                        "type": "vocabulary_migrated",
                        "round": 0,
                        "old_table_size": report.old_table_size,
                        "new_table_size": report.new_table_size,
                        "preserved": report.preserved,
                        "added": list(report.added),
                        "dropped": list(report.dropped),
                    })
            verify_checkpoint_tensors(weights, model.state_dict())
            model.load_weights(weights)
        optimizer = make_optimizer(model, optimizer_config)
        materialize()
        return model, optimizer, PolicyVersion(0, 0, policy_id(0))
    metadata = checkpoint.metadata
    weights = checkpoint.weights
    opt_state = checkpoint.optimizer_state
    if "symbols" in checkpoint_vocabulary and (
        metadata.vocabulary.get("recipeVocabularyID") != vocabulary.message.vocabulary_id
        or metadata.vocabulary.get("tableSize") != vocabulary.table_size
        or metadata.vocabulary.get("criticMoveVocabularyID") != move_id
        or metadata.vocabulary.get("criticMoveCount") != critic_move_count
    ):
        weights, remapped_opt, report = remap_checkpoint_vocabulary(
            weights,
            opt_state,
            old_vocabulary=metadata.vocabulary,
            new_symbols=vocabulary_symbols(vocabulary.message),
            new_moves=vocabulary.message.moves,
            new_move_id=move_id,
            expected_weights=model.state_dict(),
        )
        assert remapped_opt is not None
        opt_state = remapped_opt
        if report.migrated:
            emit({
                "type": "vocabulary_migrated",
                "round": metadata.completed_rounds,
                "old_table_size": report.old_table_size,
                "new_table_size": report.new_table_size,
                "preserved": report.preserved,
                "added": list(report.added),
                "dropped": list(report.dropped),
            })
    verify_checkpoint_tensors(weights, model.state_dict())
    optimizer = _optimizer(
        model, optimizer_config, opt_state, expected_updates=metadata.optimizer_updates,
    )
    model.load_weights(weights)
    materialize()
    version = PolicyVersion(
        metadata.completed_rounds,
        metadata.optimizer_updates,
        metadata.online_policy_id or policy_id(metadata.optimizer_updates),
    )
    return model, optimizer, version


def _inherit_curriculum(
    source: CheckpointMetadata,
    configuration: TrainingConfig,
) -> CurriculumState:
    """Inherit curriculum ascensions (and compatible observations) from a source checkpoint."""
    settings = configuration.curriculum
    raw_state = source.curriculum_state
    if settings is None or raw_state is None:
        return CurriculumState.initial(configuration)
    try:
        return CurriculumState.from_json(configuration, raw_state)
    except ValueError:
        pass
    raw_progress = raw_state.get("progress")
    if not isinstance(raw_progress, dict):
        return CurriculumState.initial(configuration)
    initial_asc = configuration.engine_ascension or 0
    max_asc = settings.max_ascension
    raw_observations = raw_state.get("observations")
    progress_out: JSONObject = {}
    observations_out: JSONObject = {}
    role_sampling_out: JSONObject = {}
    preview_out: JSONObject = {}
    for character in configuration.rollout_characters:
        entry = raw_progress.get(character)
        asc = initial_asc
        if isinstance(entry, dict):
            raw_asc = entry.get("ascension")
            if type(raw_asc) is int:
                asc = min(max(raw_asc, initial_asc), max_asc)
        progress_out[character] = {"ascension": asc, "evalHistory": []}
        char_obs: JSONObject = {}
        if isinstance(raw_observations, dict) and isinstance(raw_observations.get(character), dict):
            valid_levels = {str(level) for level in range(initial_asc, asc + 1)}
            raw_char_obs = raw_observations[character]
            assert isinstance(raw_char_obs, dict)
            for lvl, items in raw_char_obs.items():
                if lvl in valid_levels and isinstance(items, list):
                    char_obs[lvl] = items
        observations_out[character] = char_obs
        role_sampling_out[character] = {"assignedGroups": 0, "lastGroup": 0, "decisionHistory": {}}
        preview_out[character] = 0
    normalized: JSONObject = {
        "progress": progress_out,
        "observations": observations_out,
    }
    if settings.role_exploration_fraction is not None:
        normalized["roleSampling"] = role_sampling_out
    if settings.frontier_preview_fraction > 0:
        normalized["previewVisits"] = preview_out
    return CurriculumState.from_json(configuration, normalized)


def _initial_training_state(
    version: PolicyVersion,
    metadata: CheckpointMetadata | None,
    configuration: TrainingConfig,
    ready: torch.cuda.Event | None,
    *,
    init_from: CheckpointMetadata | None = None,
) -> TrainingState:
    options = configuration.rloo_options
    initial_clear_rates = (
        ActClearRates.from_json(metadata.act_clear_rates)
        if metadata is not None and metadata.act_clear_rates is not None
        else ActClearRates.initial()
    )
    initial_adaptive_entropy: AdaptiveEntropyState | None = None
    if options.adaptive_entropy is not None:
        if metadata is not None and metadata.adaptive_entropy_state is not None:
            initial_adaptive_entropy = AdaptiveEntropyState.from_json(
                options.adaptive_entropy, metadata.adaptive_entropy_state,
            )
        else:
            initial_adaptive_entropy = AdaptiveEntropyState.initial(options.adaptive_entropy)
    initial_adaptive_schedules = (
        AdaptiveScheduleState.from_json(metadata.adaptive_schedule_state)
        if metadata is not None and metadata.adaptive_schedule_state is not None
        else AdaptiveScheduleState.initial()
    )
    initial_adaptive_lr: AdaptiveLrState | None = None
    if options.adaptive_lr is not None and options.adaptive_lr.enabled:
        if metadata is not None and metadata.adaptive_lr_state is not None:
            initial_adaptive_lr = AdaptiveLrState.from_json(
                options.adaptive_lr, metadata.adaptive_lr_state,
            )
        else:
            initial_adaptive_lr = AdaptiveLrState.initial(options.adaptive_lr)
    if metadata is not None:
        curriculum = _resume_curriculum(metadata, configuration)
    elif init_from is not None:
        curriculum = _inherit_curriculum(init_from, configuration)
    else:
        curriculum = CurriculumState.initial(configuration)
    return TrainingState(
        version,
        curriculum,
        ready,
        0 if metadata is None else metadata.evaluated_round,
        None if metadata is None else metadata.evaluation_receipts,
        act_clear_rates=initial_clear_rates,
        adaptive_entropy=initial_adaptive_entropy,
        adaptive_schedules=initial_adaptive_schedules,
        adaptive_lr=initial_adaptive_lr,
    )


def _write_model_graph_preview(experiment: Path, model: RecipePolicy, model_config: ModelConfig) -> None:
    try:
        from autospire.representation.preview import reflect_model_graph

        extra_meta: dict[str, str] = {}
        if model_config.character_experts is not None:
            extra_meta["Active parameters per character"] = f"{model.active_parameter_count():,}"
        (experiment / "model-graph.json").write_text(
            reflect_model_graph(model, experiment.name, extra_metadata=extra_meta),
            encoding="utf-8",
        )
    except OSError:
        pass
