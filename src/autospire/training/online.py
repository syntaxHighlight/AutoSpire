"""Synchronous whole-run training with between-combat RLOO and combat GAE."""

import asyncio
import gc
import json
import os
from collections import Counter, defaultdict, deque
from collections.abc import AsyncGenerator, Callable, Generator, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from itertools import count
from math import isfinite
from pathlib import Path
from statistics import pstdev
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING, Any, cast
from uuid import uuid4

import torch

from autospire.config import (
    ModelConfig,
    TrainingConfig,
    flag,
    integer,
    normalize_character_name,
    normalize_seed,
    read_config,
    real,
    string,
)
from autospire.engine import RunTarget
from autospire.engine.session import EffectiveStart, EngineOptions
from autospire.json_types import JSONObject, JSONValue, json_object, load_json
from autospire.recipes import RecipeVocabulary
from autospire.representation.recipe_steps import RecipeStep
from autospire.rng import EXACT_RNG_MODE, NATIVE_RNG_IMPLEMENTATION
from autospire.rollouts.qualification import GrpoGroupPlan
from autospire.rollouts.recipe_collection import RecipeEvaluation, RecipeGroupResult, recipe_vocabulary
from autospire.torch_model.actor_graph import install_actor_weights
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy
from autospire.torch_model.visible_round import VisibleRound
from autospire.training import TRANSIENT_TRAINING_EVENT_TYPES
from autospire.training._support import (
    _MIB,
    Emit,
    _configure_memory,
    _optimizer,
    _training_optimizer_state,
    _write_json,
    materialize,
    memory_active,
    memory_cache,
    memory_peak,
    reset_memory_peak,
)
from autospire.training.batching import MemoryCalibrator
from autospire.training.checkpoint import (
    CheckpointMetadata,
    ExperimentLock,
    _sync_directory,
    load_checkpoint_tensors,
    load_latest_checkpoint,
    prune_checkpoints,
    save_checkpoint,
    update_checkpoint_progress,
    verify_checkpoint_compatibility,
)
from autospire.training.checkpoint_store import CheckpointStore, save_configuration
from autospire.training.curriculum import CurriculumObservation, CurriculumState
from autospire.training.optimizing import (
    LEARNING_RATE_SCHEDULE_FIELDS,
    make_optimizer,
    optimizer_learning_rates,
)
from autospire.training.rloo import (
    RLOOBehaviorAuditError,
    RLOOMetrics,
    RLOOOptions,
    Rollout,
    train_rloo,
)
from kernels.torch_device import DeviceExecutor, default_device

if TYPE_CHECKING:
    from autospire.rollouts.recipe_collection import RecipeCollector
    from autospire.training.optimizing import MoonlightOptimizer as Optimizer

_CHECKPOINT_INTERVAL_SECONDS = 600
_GC_INTERVAL = 16
_GC_OWNER = Lock()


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
def _round_json_writer(groups_per_round: int) -> Generator[Callable[[Path, JSONObject], None]]:
    """Drain evidence before releasing the experiment lock, including on cancellation."""
    pending: deque[Future[None]] = deque()
    # Bound retained metadata to the current round and one lookahead round.
    capacity = 2 * (groups_per_round + 1)
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="autospire-evidence") as executor:
        def submit(path: Path, payload: JSONObject) -> None:
            while pending and (pending[0].done() or len(pending) >= capacity):
                pending.popleft().result()
            pending.append(executor.submit(_write_json, path, payload))

        yield submit
    # On an exceptional exit the executor still drains, preserving the training error.
    for write in pending:
        write.result()


def _new_directory(parent: Path, name: str) -> Path:
    candidate = parent / name
    serial = 2
    while candidate.exists():
        candidate = parent / f"{name}-capture-{serial}"
        serial += 1
    return candidate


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
class _PolicyVersion:
    completed_rounds: int
    optimizer_updates: int
    policy_id: str


@dataclass(frozen=True, slots=True)
class _TrainingState:
    version: _PolicyVersion
    curriculum: CurriculumState
    ready: torch.cuda.Event | None


@dataclass(slots=True)
class _OnlineBatch:
    behavior: _PolicyVersion
    attempt: Path
    started: float
    ready: float
    summary: JSONObject
    batching: JSONObject
    scene_compile: JSONObject
    groups: list[list[Rollout[RecipeStep]]]
    auxiliary: list[tuple[RecipeStep, ...]]
    sources: list[str]
    curriculum_observations: list[CurriculumObservation]
    visible_round: VisibleRound

    @property
    def capture_seconds(self) -> float:
        return self.ready - self.started

    def release(self) -> None:
        # Drop the trajectory owners explicitly. The capture task may still
        # retain the batch, and free-threaded Python can defer its finalizer.
        self.groups.clear()
        self.auxiliary.clear()


async def train_online(
    model_path: Path, training_path: Path, experiment: Path, *, emit: Emit, debug_validation: bool = False,
    checkpoint_store: Any = None, restored: CheckpointMetadata | None = None,
) -> None:
    await train_configured_online(
        ModelConfig.from_json(read_config(model_path)), TrainingConfig.from_json(read_config(training_path)),
        experiment, emit=emit, debug_validation=debug_validation, checkpoint_store=checkpoint_store, restored=restored,
    )


async def train_configured_online(
    model_config: ModelConfig, configuration: TrainingConfig, experiment: Path,
    *, emit: Emit, debug_validation: bool = False, checkpoint_store: Any = None,
    restored: CheckpointMetadata | None = None,
) -> None:
    from autospire.rollouts.recipe_collection import RecipeCollector

    fields = configuration.fields
    options = RLOOOptions.from_config(fields)
    memory_budget_mib = configuration.training_memory_budget_mib
    optimizer_config = configuration.optimizer_configuration()
    optimizer_kind = string(optimizer_config, "kind")
    scheduled = "learningRateSchedule" in optimizer_config
    optimizer_settings: JSONObject = {
        event: optimizer_config[key] for key, event in LEARNING_RATE_SCHEDULE_FIELDS if key in optimizer_config
    }
    optimizer_settings["max_grad_norm"] = options.max_grad_norm
    optimizer_settings["critic_max_grad_norm"] = options.critic_max_grad_norm
    model_configuration = model_config.to_json()
    learner_session = uuid4().hex
    checkpoints = experiment / "checkpoints"
    evidence = experiment / "rollouts"
    started = perf_counter()
    concurrency = integer(fields, "rolloutConcurrency")
    rounds = integer(fields, "rounds")
    training_seed = integer(fields, "trainingSeed", minimum=0)
    groups_per_round = integer(fields, "groupsPerRound")
    group_size = integer(fields, "groupSize", minimum=2)
    planned_runs = groups_per_round * group_size
    engine_character = string(configuration.engine, "character")
    if model_config.character_experts is not None:
        expert_characters = {normalize_character_name(name) for name in model_config.character_experts.characters}
        missing_characters = [
            name for name in configuration.rollout_characters
            if normalize_character_name(name) not in expert_characters
        ]
        if missing_characters:
            raise ValueError(
                f"model.characterExperts.characters is missing rollout characters: {', '.join(missing_characters)}"
            )
    curriculum_enabled = configuration.curriculum is not None
    scheduled_openings = curriculum_enabled or configuration.rollout_characters != (engine_character,)
    store = (
        CheckpointStore(checkpoint_store, experiment, fields)
        if isinstance(checkpoint_store, Path)
        else checkpoint_store
    )
    _configure_memory()

    telemetry = nullcontext()
    if os.getenv("AUTOSPIRE_GPU_TELEMETRY") == "1":
        from autospire.bench_gpu import training_gpu

        telemetry = training_gpu(experiment)
    notify = emit
    with (
        ExperimentLock(experiment),
        telemetry as gpu_snapshot,
        _round_json_writer(groups_per_round) as write_evidence,
        (experiment / "events.jsonl").open("ab", buffering=0) as events,
        DeviceExecutor("autospire-learner", default_device()) as learner,
    ):
        def emit(event: JSONValue) -> None:
            if isinstance(event, dict) and event.get("type") not in TRANSIENT_TRAINING_EVENT_TYPES:
                event = {**event, "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds")}
                line = json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
                events.write(line + b"\n")
            notify(event)

        async def run_learner[Result](work: Callable[[], Result]) -> Result:
            return await asyncio.get_running_loop().run_in_executor(learner, work)

        if restored is None:
            checkpoint = await run_learner(partial(
                load_latest_checkpoint,
                checkpoints, model_configuration=model_configuration, optimizer_kind=optimizer_kind,
            ))
        else:
            if restored.directory.parent != checkpoints:
                raise ValueError("Restored checkpoint must belong to the locked experiment")
            verify_checkpoint_compatibility(
                restored, model_configuration=model_configuration, optimizer_kind=optimizer_kind,
            )
            checkpoint = await run_learner(partial(load_checkpoint_tensors, restored))
        if checkpoint is None and any(evidence.glob("attempt-*")):
            raise ValueError(f"Rollout attempts exist without a published checkpoint in {experiment}")
        attempts = _attempt_directories(evidence)

        engine = EngineOptions.from_config(configuration.engine, command_timing=debug_validation)
        async with RecipeCollector(engine, concurrency=concurrency, critic_inputs=True) as collector:
            catalog = await collector.load_catalog()
            vocabulary = recipe_vocabulary(catalog)
            move_id, critic_move_count = await collector.bind_critic_vocabulary(vocabulary)
            checkpoint_vocabulary: JSONObject = {
                "recipeVocabularyID": vocabulary.message.vocabulary_id,
                "tableSize": vocabulary.table_size,
                "criticMoveVocabularyID": move_id,
                "criticMoveCount": critic_move_count,
            }
            critic_settings: JSONObject = {
                "critic_move_vocabulary_id": move_id, "critic_move_count": critic_move_count,
                "critic_bins": model_config.critic.bins,
                "critic_value_weight": options.critic_value_weight,
                "combat_lambda": options.combat_lambda,
                "critic_trunk_grad_scale": options.critic_trunk_grad_scale,
                "critic_hl_gauss_sigma_ratio": model_config.critic.hl_gauss_sigma_ratio,
                "critic_value_reduction": options.critic_value_reduction,
            }
            if checkpoint is not None:
                verify_checkpoint_compatibility(checkpoint.metadata, vocabulary=checkpoint_vocabulary)

            def make_model() -> RecipePolicy:
                # Each owner starts construction with a local key graph. Sampling has per-slot keys.
                torch.manual_seed(training_seed)
                return recipe_policy(vocabulary.table_size, model_config, critic_move_count=critic_move_count)

            def policy_id(optimizer_updates: int) -> str:
                return f"{learner_session}:{optimizer_updates}"

            def initialize() -> _PolicyVersion:
                nonlocal model, optimizer
                model = make_model()
                if checkpoint is None:
                    optimizer = make_optimizer(model, optimizer_config)
                    materialize()
                    return _PolicyVersion(0, 0, policy_id(0))
                metadata = checkpoint.metadata
                model.load_weights(checkpoint.weights)
                optimizer = _optimizer(
                    model, optimizer_config, checkpoint.optimizer_state, expected_updates=metadata.optimizer_updates,
                )
                materialize()
                return _PolicyVersion(
                    metadata.completed_rounds, metadata.optimizer_updates,
                    metadata.online_policy_id or policy_id(metadata.optimizer_updates),
                )

            model: RecipePolicy
            optimizer: Optimizer
            version = await run_learner(initialize)
            curriculum = (
                CurriculumState.initial(configuration) if checkpoint is None
                else _resume_curriculum(checkpoint.metadata, configuration)
            )
            evaluated_round = 0 if checkpoint is None else checkpoint.metadata.evaluated_round
            training_state = _TrainingState(version, curriculum, learner.ready())
            last_saved_round = -1 if checkpoint is None else version.completed_rounds
            last_saved_evaluated_round = 0 if checkpoint is None else evaluated_round
            last_saved_at = perf_counter()
            if checkpoint is not None:
                await run_learner(partial(prune_checkpoints, checkpoint.metadata))
            checkpoint = None

            def save(current: _TrainingState, current_evaluated_round: int, same_round: bool) -> CheckpointMetadata:
                progress = current.curriculum.to_json() if curriculum_enabled else None
                if same_round:
                    return update_checkpoint_progress(
                        checkpoints, current.version.completed_rounds, online_policy_id=current.version.policy_id,
                        optimizer_updates=current.version.optimizer_updates, curriculum_state=progress,
                        evaluated_round=current_evaluated_round,
                    )
                state = _training_optimizer_state(model, optimizer)
                if store is None and current.version.completed_rounds == 0:
                    save_configuration(checkpoints, model_configuration, fields)
                saved = save_checkpoint(
                    checkpoints, current.version.completed_rounds,
                    model_configuration=model_configuration,
                    vocabulary=checkpoint_vocabulary, optimizer_configuration=optimizer_config,
                    weights=model.state_dict(), optimizer_state=state, optimizer_updates=current.version.optimizer_updates,
                    curriculum_state=progress,
                    online_policy_id=current.version.policy_id,
                    evaluated_round=current_evaluated_round,
                )
                prune_checkpoints(saved)
                return saved

            async def publish(current: _TrainingState, reason: str) -> tuple[Path | None, float]:
                nonlocal last_saved_round, last_saved_evaluated_round, last_saved_at
                if (current.version.completed_rounds == last_saved_round
                        and evaluated_round == last_saved_evaluated_round):
                    return None, 0.0
                saving = perf_counter()
                same_round = current.version.completed_rounds == last_saved_round
                saved = await run_learner(partial(save, current, evaluated_round, same_round))
                last_saved_round = saved.completed_rounds
                last_saved_evaluated_round = saved.evaluated_round
                last_saved_at = perf_counter()
                seconds = last_saved_at - saving
                emit({
                    "type": "rloo_checkpoint_saved", "round": saved.completed_rounds, "reason": reason,
                    "checkpoint": str(saved.directory), "policy_id": current.version.policy_id,
                    "checkpoint_wall_seconds": seconds,
                })
                if store is not None:
                    syncing = perf_counter()
                    if await run_learner(partial(store.sync, saved, reason=reason)):
                        emit({
                            "type": "rloo_checkpoint_synced", "round": saved.completed_rounds,
                            "checkpoint_store": str(store.directory),
                            "checkpoint_store_wall_seconds": perf_counter() - syncing,
                        })
                return saved.directory, seconds

            if last_saved_round < 0:
                await publish(training_state, "initial")

            target_width = _target_batch_width(fields, concurrency)
            def make_actor() -> RecipeActor:
                return RecipeActor(
                    make_model, width=min(target_width, concurrency), concurrency=concurrency,
                    wait_seconds=integer(fields, "rolloutBatchWaitMilliseconds", 2, minimum=0) / 1000,
                    work_limit=integer(fields, "rolloutBatchWorkLimit", 65_536),
                )

            async with make_actor() as actor, _round_gc() as collect_between_rounds:
                visible = await actor.run(lambda: VisibleRound(
                    model.device, model.entities.width, model.history.slots, planned_runs * 4096,
                ))
                memory_calibrator: MemoryCalibrator | None = None
                if model.device.type == "cuda":
                    grad_bytes = 4 * sum(p.numel() for p in model.parameters() if p.requires_grad)
                    memory_calibrator = model.training_memory(0, grad_bytes).make_calibrator()
                emit({
                    "type": "rloo_started", "policy_id": version.policy_id,
                    "experiment_dir": str(experiment.resolve()), "rounds": rounds,
                    "groups_per_round": groups_per_round, "group_size": group_size, "training_seed": str(training_seed),
                    "learning_rate": real(fields, "learningRate"), "character": engine_character,
                    "ascension": configuration.engine.get("ascension"),
                    "rng_mode": string(configuration.engine, "rngMode"), "rng_implementation": NATIVE_RNG_IMPLEMENTATION,
                    "completed_rounds": version.completed_rounds,
                    "precision": model_config.precision,
                    **({"rollout_characters": list(configuration.rollout_characters)} if scheduled_openings else {}),
                    "model_configuration": model_configuration,
                    "optimizer": optimizer_kind, "rollout_concurrency": concurrency,
                    "training_memory_budget_mib": memory_budget_mib,
                    "optimizer_updates": version.optimizer_updates,
                    "difference_weight": options.difference_weight,
                    "difference_grad_cap": options.difference_grad_cap,
                    "scene_encoder_ema_decay": options.scene_encoder_ema_decay,
                    "parameter_count": sum(value.numel() for value in model.parameters()),
                    **(
                        {"active_parameter_count": model.active_parameter_count()}
                        if model_config.character_experts is not None else {}
                    ),
                    "elapsed_seconds": perf_counter() - started,
                    "policy_reduction": options.policy_reduction,
                    "combat_entropy_weight": options.combat_entropy_weight,
                    "between_combat_entropy_weight": options.between_combat_entropy_weight,
                    **({"advantage_norm_floor": options.advantage_norm_floor}
                       if options.advantage_norm_floor is not None else {}),
                    **({"logit_softcap": model_config.logit_softcap} if model_config.logit_softcap is not None else {}),
                    **optimizer_settings,
                    **critic_settings,
                })
                installed: str | None = None

                async def install(behavior: _TrainingState) -> None:
                    nonlocal installed
                    if installed != behavior.version.policy_id:
                        def load() -> None:
                            # No optimizer step can run during collection. Copy directly from the
                            # idle Learner into the Actor's stable CUDA graph buffers.
                            if behavior.ready is not None:
                                torch.cuda.current_stream().wait_event(behavior.ready)
                            install_actor_weights(actor.model, model)

                        await actor.run(load)
                        installed = behavior.version.policy_id

                async def evaluate(current: _TrainingState) -> _TrainingState:
                    nonlocal curriculum, evaluated_round
                    completed = current.version.completed_rounds
                    if not _evaluation_due(configuration, completed) or completed == evaluated_round:
                        return current
                    await install(current)
                    if not scheduled_openings:
                        await _evaluate_recipes(
                            experiment, current.version, actor, vocabulary, configuration, emit,
                            collector=collector, concurrency=concurrency,
                        )
                        evaluated_round = completed
                        return current

                    targets = curriculum.evaluation_targets()
                    reports = await _evaluate_recipes(
                        experiment, current.version, actor, vocabulary, configuration, emit,
                        targets=targets, collector=collector, concurrency=concurrency,
                    )
                    if not curriculum_enabled:
                        evaluated_round = completed
                        return current
                    results: dict[str, tuple[int, int, int]] = {}
                    for target, report in zip(targets, reports, strict=True):
                        results[target.character] = (
                            integer(report, "wins", minimum=0), integer(report, "verified_terminal_runs", minimum=0),
                            integer(report, "attempts"),
                        )
                    curriculum = curriculum.advance(results)
                    evaluated_round = completed
                    promoted = False
                    for before, after in zip(targets, curriculum.evaluation_targets(), strict=True):
                        if before.ascension != after.ascension:
                            promoted = True
                            wins, _, attempts = results[before.character]
                            emit({
                                "type": "rloo_curriculum_promoted", "round": completed, "character": before.character,
                                "policy_id": current.version.policy_id,
                                "previous_ascension": before.ascension, "ascension": after.ascension,
                                "wins": wins, "attempts": attempts,
                            })
                    updated = replace(current, curriculum=curriculum)
                    if promoted or completed == rounds or perf_counter() - last_saved_at >= _CHECKPOINT_INTERVAL_SECONDS:
                        reason = "final" if completed == rounds else "curriculum" if promoted else "periodic"
                        await publish(updated, reason)
                    return updated

                process_peak = memory_peak()

                async def capture(round_index: int, behavior: _TrainingState) -> _OnlineBatch:
                    capture_start = perf_counter()
                    await install(behavior)
                    actor.reset_metrics()
                    actor.set_width(min(target_width, concurrency))
                    behavior_id = behavior.version.policy_id
                    attempt = next(attempts)
                    _write_json(attempt / "attempt.json", {
                        "round": round_index, "behavior_policy_id": behavior_id,
                        "behavior_optimizer_updates": behavior.version.optimizer_updates,
                    })
                    emit({"type": "rloo_round_started", "round": round_index, "planned_runs": planned_runs})
                    await actor.run(visible.begin)
                    actor.visible_round = visible
                    targets = (curriculum.targets(round_index, groups_per_round)
                               if scheduled_openings else (None,) * groups_per_round)
                    openings = [
                        (f"GRP-{training_seed:X}-{round_index}-{index}", target)
                        for index, target in enumerate(targets, 1)
                    ]
                    plans = await collector.prepare_grpo_round(
                        openings, group_size, policy_id=behavior_id, policy_seed=training_seed,
                    )
                    round_plans = [(attempt / f"group-{index}", plan) for index, plan in enumerate(plans, 1)]
                    collections = await collector.collect_recipe_round(
                        round_plans, vocabulary=vocabulary, write_summary=write_evidence,
                        decision_budget=integer(configuration.engine, "decisionBudget"), policy_id=behavior_id,
                        choose=actor, finish=actor.finish, rollout_concurrency=concurrency,
                        on_producer_count=actor.set_producers, debug_validation=debug_validation,
                        on_slot_finished=lambda completed, round_index=round_index: emit({
                            "type": "rloo_rollout_progress", "round": round_index,
                            "completed_runs": completed, "planned_runs": planned_runs,
                        }),
                    )
                    await actor.run(visible.seal)
                    actor.visible_round = None
                    batch_stats = actor.metrics()
                    batch_stats["native_pool_cumulative"] = collector.native_stats()
                    capture_compile = await actor.run(actor.model.scene_compile_metrics)
                    # Keep rollout creation and release on the same thread. With
                    # free-threaded Python, cross-thread decrefs can otherwise
                    # defer the expensive cleanup to the event loop.
                    events: list[JSONValue] = []
                    groups, auxiliary, sources, summary, observations = await run_learner(partial(
                        _round_objectives, collections, round_plans,
                        round_index=round_index, batching=batch_stats, emit=events.append, track_curriculum=curriculum_enabled,
                    ))
                    for event in events:
                        emit(event)
                    return _OnlineBatch(
                        behavior.version, attempt, capture_start, perf_counter(),
                        summary, batch_stats, capture_compile, groups, auxiliary, sources, observations, visible,
                    )

                last_commit = perf_counter()

                async def record_update(
                    round_index: int, batch: _OnlineBatch, metrics: RLOOMetrics, update_seconds: float,
                    update_compile: JSONObject, rates: JSONObject,
                ) -> _TrainingState:
                    nonlocal last_commit, process_peak
                    current = training_state.version
                    summary = batch.summary
                    summary.update({
                        "capture_seconds": batch.capture_seconds, "update_seconds": update_seconds,
                        "did_update": metrics.did_update, "tied_groups": metrics.tied_group_count,
                        "mean_abs_advantage": metrics.mean_abs_advantage,
                        "nonzero_advantage_fraction": metrics.nonzero_advantage_fraction,
                        "policy_active_decision_fraction": (
                            metrics.policy_objective_decision_count / metrics.policy_decision_count
                            if metrics.policy_decision_count else None
                        ),
                        "policy_loss": metrics.policy_loss, "difference_loss": metrics.difference_loss,
                        "difference_grad_cos": metrics.difference_grad_cos,
                        "difference_grad_conflict_fraction": metrics.difference_grad_conflict_fraction,
                        "difference_grad_raw_ratio": metrics.difference_grad_raw_ratio,
                        "difference_grad_effective_ratio": metrics.difference_grad_effective_ratio,
                        "combat_entropy": metrics.combat_entropy,
                        "between_combat_entropy": metrics.between_combat_entropy,
                        "combat_mean_prob": metrics.combat_mean_prob,
                        "between_combat_mean_prob": metrics.between_combat_mean_prob,
                        "credit_diagnostics": metrics.credit_diagnostics,
                        "actor_gradient_norm": metrics.actor_gradient_norm,
                        "actor_gradient_clip_scale": metrics.actor_gradient_clip_scale,
                        "critic_gradient_norm": metrics.critic_gradient_norm,
                        "critic_gradient_clip_scale": metrics.critic_gradient_clip_scale,
                        "critic_trunk_grad_cos": metrics.critic_trunk_grad_cos,
                        "critic_trunk_grad_ratio": metrics.critic_trunk_grad_ratio,
                        "critic_value_loss": metrics.critic_value_loss,
                        "critic_explained_variance": metrics.critic_explained_variance,
                        "critic_decisions": metrics.critic_decisions,
                        "critic_combat_value_loss": metrics.critic_combat_value_loss,
                        "critic_combat_explained_variance": metrics.critic_combat_explained_variance,
                        "critic_combat_decisions": metrics.critic_combat_decisions,
                        "critic_between_combat_value_loss": metrics.critic_between_combat_value_loss,
                        "critic_between_combat_explained_variance": metrics.critic_between_combat_explained_variance,
                        "critic_between_combat_decisions": metrics.critic_between_combat_decisions,
                        **({"memory_calibrator": memory_calibrator.summary()} if memory_calibrator is not None else {}),
                    })
                    if debug_validation:
                        operations = Counter(
                            step.action.operation
                            for group in batch.groups for run in group for step in run.steps if step.has_choice
                        )
                        summary["selection_action_counts"] = {
                            name: operations[name] for name in ("select_one", "finish_selection", "cancel")
                        }
                        summary["max_behavior_log_probability_error"] = metrics.max_behavior_log_probability_error
                    if gpu_snapshot is not None:
                        summary["gpu"] = gpu_snapshot()
                    summary.update(rates)
                    metrics_path = batch.attempt / "metrics.json"
                    write_evidence(metrics_path, {
                        "round": round_index, "behaviorPolicyID": batch.behavior.policy_id, "eligibleGroups": summary["eligible_groups"],
                        "behaviorOptimizerUpdates": batch.behavior.optimizer_updates,
                        "learnerOptimizerUpdatesBefore": current.optimizer_updates,
                        "captureAndQualificationWallSeconds": batch.capture_seconds, "updateWallSeconds": update_seconds,
                        "onlineRecipeBatching": batch.batching, "trainingMemoryBudgetMiB": memory_budget_mib,
                        "sceneCompile": batch.scene_compile,
                        "learnerSceneCompile": update_compile,
                        "metrics": [metrics.to_json()],
                        "summary": summary,
                    })
                    updates = current.optimizer_updates + int(metrics.did_update)
                    updated = _TrainingState(
                        _PolicyVersion(round_index, updates, policy_id(updates) if metrics.did_update else current.policy_id),
                        curriculum, learner.ready(),
                    )
                    saved, checkpoint_seconds = None, 0.0
                    if not (curriculum_enabled and _evaluation_due(configuration, round_index)):
                        if round_index == rounds:
                            saved, checkpoint_seconds = await publish(updated, "final")
                        elif perf_counter() - last_saved_at >= _CHECKPOINT_INTERVAL_SECONDS:
                            saved, checkpoint_seconds = await publish(updated, "periodic")
                    decisions = metrics.policy_objective_decision_count if metrics.did_update else 0
                    committed = perf_counter()
                    elapsed = committed - batch.started
                    interval = committed - last_commit
                    last_commit = committed
                    round_peak = memory_peak()
                    process_peak = max(process_peak, round_peak)
                    reset_memory_peak()
                    emit({
                        "type": "rloo_round_committed", "round": round_index, "checkpoint": str(saved) if saved else None,
                        "policy_id": updated.version.policy_id, "eligible_groups": summary["eligible_groups"],
                        "behavior_policy_id": batch.behavior.policy_id, "behavior_optimizer_updates": batch.behavior.optimizer_updates,
                        "optimizer_updates": updates,
                        "commit_interval_seconds": interval,
                        "committed_policy_decisions": decisions,
                        "committed_policy_decisions_per_second": decisions / interval,
                        "round_wall_seconds": elapsed, "checkpoint_wall_seconds": checkpoint_seconds,
                        "elapsed_seconds": committed - started, "round_peak_device_active_bytes": round_peak,
                        "peak_device_active_bytes": process_peak,
                        "device_active_bytes": memory_active(), "device_cache_bytes": memory_cache(),
                        "metrics": str(metrics_path), "summary": summary,
                    })
                    return updated

                releasing: asyncio.Future[None] | None = None

                async def commit(round_index: int, batch: _OnlineBatch) -> _TrainingState:
                    nonlocal curriculum, releasing
                    current = training_state.version
                    if current != batch.behavior:
                        raise ValueError("Training batch was captured by a different policy")
                    groups, auxiliary, sources, summary = batch.groups, batch.auxiliary, batch.sources, batch.summary

                    if not groups and (not options.difference_enabled or not any(
                        step.has_visible_targets for steps in auxiliary for step in steps
                    )):
                        raise ValueError("No eligible RLOO group or usable successor targets")

                    emit({"type": "rloo_update_started", "round": round_index,
                          "valid_runs": summary["valid_runs"], "mean_progress": summary["mean_progress"]})

                    if curriculum_enabled:
                        curriculum = curriculum.observe(batch.curriculum_observations)

                    def learn() -> tuple[RLOOMetrics, float, float, JSONObject, JSONObject]:
                        update_start = perf_counter()
                        metrics = train_rloo(
                            model, optimizer, groups, options=options, auxiliary=auxiliary,
                            debug_validation=debug_validation, training_memory_budget_bytes=memory_budget_mib * _MIB,
                            visible_round=batch.visible_round,
                            calibrator=memory_calibrator,
                        )
                        summary["critic_visible"] = batch.visible_round.metrics()
                        update_end = perf_counter()
                        rates = optimizer_learning_rates(optimizer) if scheduled and metrics.did_update else {}
                        return metrics, update_start, update_end, model.scene_compile_metrics(), rates

                    try:
                        metrics, update_start, update_end, update_compile, rates = await run_learner(learn)
                    except RLOOBehaviorAuditError as error:
                        _write_json(batch.attempt / "behavior-audit.json", {
                            "round": round_index, "policy_id": current.policy_id, "episode_index": error.episode_index,
                            "run_id": sources[error.episode_index], "settled_step": error.position,
                            "choice_index": error.choice_index,
                            "absolute_logp_error": error.error if isfinite(error.error) else None,
                            "tolerance": error.tolerance, "batch_context": error.batch_context,
                        })
                        raise
                    updated = await record_update(
                        round_index, batch, metrics, update_end - update_start, update_compile, rates,
                    )
                    # Only the CPU trajectories remain. Their owners can be dropped
                    # on the idle Learner while the Actor collects the next round.
                    releasing = asyncio.get_running_loop().run_in_executor(learner, batch.release)
                    return updated

                async def seal_graphs() -> None:
                    def seal() -> torch.cuda.Event | None:
                        actor.model.scene.seal_cuda_graphs()
                        return torch.cuda.current_stream().record_event() if learner.stream is not None else None

                    sealed = await actor.run(seal)
                    if sealed is not None:
                        assert learner.stream is not None
                        learner.stream.wait_event(sealed)

                committing: asyncio.Task[_TrainingState] | None = None
                try:
                    training_state = await evaluate(training_state)
                    last_commit = perf_counter()
                    for round_index in range(version.completed_rounds + 1, rounds + 1):
                        reset_memory_peak()
                        batch = await capture(round_index, training_state)
                        if releasing is not None:
                            await releasing
                            releasing = None
                        committing = asyncio.create_task(commit(round_index, batch))
                        del batch
                        training_state = await asyncio.shield(committing)
                        committing = None
                        if collect_between_rounds and round_index < rounds and round_index % _GC_INTERVAL == 0:
                            assert releasing is not None
                            await releasing
                            releasing = None
                            gc.collect()
                        training_state = await evaluate(training_state)
                except asyncio.CancelledError:
                    emit({"type": "rloo_stopping"})
                    if committing is not None:
                        # A learner thread can still mutate the optimizer after cancellation.
                        training_state = await committing
                    # Cancellation can leave a serial capture executing on the device thread.
                    await seal_graphs()
                    await publish(training_state, "interrupt")
                    raise
                finally:
                    if releasing is not None:
                        await releasing


@dataclass(slots=True)
class _FloorStats:
    count: int = 0
    total: int = 0
    maximum: int = 0

    def add(self, floors: int) -> None:
        self.count += 1
        self.total += floors
        self.maximum = max(self.maximum, floors)

    def merge(self, group: _FloorStats) -> None:
        self.count += group.count
        self.total += group.total
        self.maximum = max(self.maximum, group.maximum)

    @property
    def mean(self) -> float | None:
        return self.total / self.count if self.count else None

    def to_json(self) -> JSONObject:
        return {
            "mean_floors_reached": self.mean,
            "max_floors_reached": self.maximum if self.count else None,
        }


@dataclass(slots=True)
class _OpeningOutcomes:
    planned_runs: int = 0
    valid_runs: int = 0
    wins: int = 0
    act1_boss_wins: int = 0
    floors: _FloorStats = field(default_factory=_FloorStats)


@dataclass(slots=True)
class _GroupOutcome:
    """Per-group results for reporting and curriculum updates."""

    directory: Path
    start: EffectiveStart
    planned_runs: int
    eligible: bool
    scores: list[float]
    wins: int
    act1_boss_wins: int
    floors: _FloorStats


def _round_objectives(
    collections: Sequence[RecipeGroupResult], plans: Sequence[tuple[Path, GrpoGroupPlan]], *,
    round_index: int, batching: JSONObject, emit: Emit, track_curriculum: bool,
) -> tuple[list[list[Rollout[RecipeStep]]], list[tuple[RecipeStep, ...]], list[str], JSONObject, list[CurriculumObservation]]:
    groups: list[list[Rollout[RecipeStep]]] = []
    auxiliary: list[tuple[RecipeStep, ...]] = []
    sources: list[str] = []
    outcomes: list[_GroupOutcome] = []
    for (directory, plan), collection in zip(plans, collections, strict=True):
        group = _group_objectives(directory, plan, collection, outcomes, auxiliary, sources)
        if collection.scores is not None:
            groups.append(group)
    summary, observations = _round_summary(
        outcomes, round_index=round_index, batching=batching, emit=emit, track_curriculum=track_curriculum,
    )
    summary.update({
        "terminal_runs": sum(report.stop == "terminal" for group in collections for report in group.reports),
        "budget_exhausted": sum(report.stop == "budget" for group in collections for report in group.reports),
    })
    return groups, auxiliary, sources, summary, observations


def _group_objectives(
    directory: Path, plan: GrpoGroupPlan, collection: RecipeGroupResult, outcomes: list[_GroupOutcome],
    auxiliary: list[tuple[RecipeStep, ...]], sources: list[str] | None = None,
) -> list[Rollout[RecipeStep]]:
    scores = []
    group_floors = _FloorStats()
    group_wins = group_act1_boss_wins = 0
    group = []
    eligible = collection.scores is not None
    for report, episode in zip(collection.reports, collection.episodes, strict=True):
        if report.failure_code is not None or report.score is None:
            if episode is not None:
                auxiliary.append(episode.steps)
            continue
        assert episode is not None and episode.progress is not None
        scores.append(report.score)
        group_wins += episode.outcome.victory_score
        group_act1_boss_wins += int(episode.progress.bosses_by_act[0] > 0)
        group_floors.add(sum(episode.progress.floors_by_act))
        if eligible:
            group.append(Rollout(
                episode.steps, report.score, episode.behavior_logps,
                critic_inputs=episode.critic_inputs, critic_credit=episode.critic_credit,
            ))
            if sources is not None:
                sources.append(episode.run_id)
        else:
            auxiliary.append(episode.steps)
    outcomes.append(_GroupOutcome(
        directory, plan.start, len(collection.reports), eligible, scores, group_wins, group_act1_boss_wins, group_floors,
    ))
    return group


def _round_summary(
    outcomes: Sequence[_GroupOutcome], *, round_index: int, batching: JSONObject, emit: Emit, track_curriculum: bool,
) -> tuple[JSONObject, list[CurriculumObservation]]:
    eligible_sizes: list[int] = []
    all_scores: list[float] = []
    eligible_sds: list[float] = []
    observations: list[CurriculumObservation] = []
    floors = _FloorStats()
    by_opening: defaultdict[tuple[str, int], _OpeningOutcomes] = defaultdict(_OpeningOutcomes)
    planned_runs = wins = act1_boss_wins = 0
    for index, result in enumerate(outcomes, 1):
        directory, start, eligible = result.directory, result.start, result.eligible
        scores, group_floors = result.scores, result.floors
        group_wins, group_act1_boss_wins = result.wins, result.act1_boss_wins
        opening = by_opening[start.character, start.ascension]
        group_sd = pstdev(scores) if len(scores) > 1 else None
        planned_runs += result.planned_runs
        wins += group_wins
        act1_boss_wins += group_act1_boss_wins
        opening.planned_runs += result.planned_runs
        opening.valid_runs += len(scores)
        opening.wins += group_wins
        opening.act1_boss_wins += group_act1_boss_wins
        floors.merge(group_floors)
        opening.floors.merge(group_floors)
        all_scores.extend(scores)
        emit({
            "type": "rloo_group", "round": round_index, "group": index, "eligible": eligible,
            "path": str(directory), "game_seed": start.seed, "batching": batching,
            "character": start.character, "ascension": start.ascension,
            "planned_runs": result.planned_runs, "valid_runs": len(scores), "wins": group_wins,
            "act1_boss_wins": group_act1_boss_wins, "mean_progress": sum(scores) / len(scores) if scores else None,
            "score_sd": group_sd, **group_floors.to_json(),
        })
        if eligible:
            assert group_sd is not None
            eligible_sizes.append(len(scores))
            eligible_sds.append(group_sd)
        if track_curriculum:
            observations.append(CurriculumObservation(
                RunTarget(start.character, start.ascension), group_wins, len(scores), group_floors.mean,
            ))
    summary: JSONObject = {
        "planned_runs": planned_runs, "valid_runs": len(all_scores), "wins": wins, "act1_boss_wins": act1_boss_wins,
        **floors.to_json(),
        "by_opening": [
            {"character": character, "ascension": ascension, "planned_runs": opening.planned_runs,
             "valid_runs": opening.valid_runs, "wins": opening.wins, "act1_boss_wins": opening.act1_boss_wins,
             **opening.floors.to_json()}
            for (character, ascension), opening in by_opening.items()
        ],
        "mean_progress": sum(all_scores) / len(all_scores) if all_scores else None,
        "eligible_groups": len(eligible_sizes), "min_valid_group_size": min(eligible_sizes, default=None),
        "mean_within_group_score_sd": sum(eligible_sds) / len(eligible_sds) if eligible_sds else None,
    }
    return summary, observations


def _resume_curriculum(metadata: CheckpointMetadata, configuration: TrainingConfig) -> CurriculumState:
    state = metadata.curriculum_state
    if configuration.curriculum is None and state is None:
        return CurriculumState.initial(configuration)
    if state is None:
        raise ValueError(f"Checkpoint is missing curriculum sampling state: {metadata.directory}")
    return CurriculumState.from_json(configuration, state)


def _target_batch_width(fields: JSONObject, concurrency: int) -> int:
    return min(integer(fields, "rolloutBatchSize", concurrency), integer(fields, "onlineMaximumInFlight", concurrency))


def _evaluation_panel_target(completed: int, target: RunTarget | None) -> tuple[str, JSONObject]:
    name = f"round-{completed}" if target is None else f"round-{completed}-{target.character}"
    target_fields: JSONObject = {} if target is None else {
        "character": target.character, "target_ascension": target.ascension,
    }
    return name, target_fields


def _find_completed_evaluation(
    parent: Path, version: _PolicyVersion, name: str, target_fields: JSONObject,
) -> JSONObject | None:
    completed = version.completed_rounds
    for path in (*parent.glob(f"{name}/metrics.json"), *parent.glob(f"{name}-capture-*/metrics.json")):
        saved = json_object(load_json(path.read_bytes()), str(path))
        if (saved.get("policy_id") != version.policy_id
                or any(saved.get(key) != value for key, value in target_fields.items())):
            continue
        if (saved.get("round") != completed or saved.get("rng_mode") != EXACT_RNG_MODE
                or saved.get("rng_implementation") != NATIVE_RNG_IMPLEMENTATION):
            raise ValueError(f"Evaluation report disagrees with the policy: {path}")
        if saved.get("status") == "completed":
            return saved
    return None


def _verify_evaluation_seeds(evaluation: RecipeEvaluation, seeds: Sequence[str]) -> None:
    manifest_seeds = evaluation.manifest.get("seeds")
    if manifest_seeds is not None and manifest_seeds != list(seeds):
        raise ValueError("Evaluation used different seeds from the configured held-out seeds")
    lanes = evaluation.manifest.get("lanes")
    if not isinstance(lanes, list) or not lanes:
        raise ValueError("Evaluation used different seeds from the configured held-out seeds")
    observed: list[str] = []
    for lane in lanes:
        episodes = json_object(lane, "evaluation lane").get("episodes")
        if not isinstance(episodes, list) or not episodes:
            raise ValueError("Evaluation used different seeds from the configured held-out seeds")
        for row in episodes:
            observed.append(string(json_object(row, "evaluation episode"), "seed"))
    if Counter(observed) != Counter(seeds) or len(evaluation.episodes) != len(seeds):
        raise ValueError("Evaluation used different seeds from the configured held-out seeds")


async def _evaluate_recipes(
    experiment: Path, version: _PolicyVersion, actor: RecipeActor, vocabulary: RecipeVocabulary,
    configuration: TrainingConfig, emit: Emit, *, targets: Sequence[RunTarget | None] = (None,),
    collector: RecipeCollector, concurrency: int | None = None, greedy: bool | None = None,
) -> list[JSONObject]:
    settings = configuration.evaluation
    assert settings is not None
    use_greedy = flag(settings, "greedy", True) if greedy is None else greedy
    completed = version.completed_rounds
    parent = experiment / "evaluation"
    durable = configuration.curriculum is not None
    if not parent.exists():
        parent.mkdir()
        if durable:
            _sync_directory(experiment)

    reports: list[JSONObject | None] = [None] * len(targets)
    pending: list[tuple[int, RunTarget | None]] = []
    for index, target in enumerate(targets):
        name, target_fields = _evaluation_panel_target(completed, target)
        saved = _find_completed_evaluation(parent, version, name, target_fields)
        if saved is not None:
            emit({**saved, "type": "rloo_evaluation_restored"})
            reports[index] = saved
        else:
            pending.append((index, target))
    if not pending:
        return [report for report in reports if report is not None]

    rollout_concurrency = integer(configuration.fields, "rolloutConcurrency")
    eval_concurrency = min(rollout_concurrency if concurrency is None else concurrency, collector.concurrency)
    seeds = [normalize_seed(seed) for seed in cast(list[str], settings["seeds"])]
    remaining = len(pending) * len(seeds)
    producers = min(eval_concurrency, remaining)
    previous_width = actor.batch_width
    previous_producers = actor.producers
    previous_greedy = actor.greedy
    actor.set_width(min(_target_batch_width(configuration.fields, rollout_concurrency), eval_concurrency))
    actor.set_producers(producers)
    actor.set_greedy(use_greedy)
    credits = asyncio.Semaphore(eval_concurrency)

    def on_run_completed() -> None:
        nonlocal remaining, producers
        remaining -= 1
        if remaining < producers:
            producers = remaining
            actor.set_producers(producers)

    try:
        async with asyncio.TaskGroup() as tasks:
            running = [
                (index, tasks.create_task(_evaluate_panel(
                    experiment, version, actor, vocabulary, configuration, emit, target, collector,
                    rollout_concurrency=eval_concurrency, credits=credits, on_run_completed=on_run_completed,
                    greedy=use_greedy,
                )))
                for index, target in pending
            ]
    finally:
        actor.set_greedy(previous_greedy)
        actor.set_width(previous_width)
        actor.set_producers(previous_producers)
    for index, task in running:
        reports[index] = task.result()
    return [report for report in reports if report is not None]


async def _evaluate_panel(
    experiment: Path, version: _PolicyVersion, actor: RecipeActor, vocabulary: RecipeVocabulary,
    configuration: TrainingConfig, emit: Emit, target: RunTarget | None,
    collector: RecipeCollector, *,
    rollout_concurrency: int | None = None, credits: asyncio.Semaphore | None = None,
    on_run_completed: Callable[[], None] | None = None, greedy: bool | None = None,
) -> JSONObject:
    settings = configuration.evaluation
    completed = version.completed_rounds
    assert settings is not None
    use_greedy = flag(settings, "greedy", True) if greedy is None else greedy
    parent = experiment / "evaluation"
    durable = configuration.curriculum is not None
    if not parent.exists():
        parent.mkdir()
        if durable:
            _sync_directory(experiment)
    name, target_fields = _evaluation_panel_target(completed, target)
    saved = _find_completed_evaluation(parent, version, name, target_fields)
    if saved is not None:
        emit({**saved, "type": "rloo_evaluation_restored"})
        return saved
    directory = _new_directory(parent, name)
    seeds = [normalize_seed(seed) for seed in cast(list[str], settings["seeds"])]
    attempts = len(seeds)
    emit({"type": "rloo_evaluation_started", "round": completed, "attempts": attempts, **target_fields})

    previous_producers: int | None = None
    previous_greedy: bool | None = None
    if on_run_completed is None:
        previous_producers = actor.producers
        previous_greedy = actor.greedy
        panel_concurrency = (
            integer(configuration.fields, "rolloutConcurrency")
            if rollout_concurrency is None else rollout_concurrency
        )
        remaining = attempts
        producers = min(panel_concurrency, remaining)
        actor.set_producers(producers)
        actor.set_greedy(use_greedy)

        def advance_producers() -> None:
            nonlocal remaining, producers
            remaining -= 1
            if remaining < producers:
                producers = remaining
                actor.set_producers(producers)
    else:
        advance_producers = on_run_completed

    def report_progress(count: int) -> None:
        emit({"type": "rloo_evaluation_progress", "round": completed, "completed_runs": count,
              "attempts": attempts, **target_fields})
        advance_producers()

    try:
        evaluation = await collector.collect_recipes(
            directory, seeds, vocabulary=vocabulary, decision_budget=integer(configuration.engine, "decisionBudget"),
            policy_id=version.policy_id, choose=actor, finish=actor.finish,
            policy_seed=integer(configuration.fields, "trainingSeed", minimum=0), on_run_finished=report_progress,
            target=target, rollout_concurrency=rollout_concurrency, credits=credits,
        )
    finally:
        if previous_greedy is not None:
            actor.set_greedy(previous_greedy)
        if previous_producers is not None:
            actor.set_producers(previous_producers)
    _verify_evaluation_seeds(evaluation, seeds)
    completed_runs = [episode for episode in evaluation.episodes if episode is not None]
    floors = _FloorStats()
    scores: list[float] = []
    wins = act1_boss_wins = 0
    for episode in completed_runs:
        wins += episode.outcome.victory_score
        if episode.progress is not None:
            act1_boss_wins += int(episode.progress.bosses_by_act[0] > 0)
            floors.add(sum(episode.progress.floors_by_act))
        if (score := episode.score()) is not None:
            scores.append(score)
    report: JSONObject = {
        "type": "rloo_evaluation", "round": completed, "policy_id": version.policy_id,
        "status": "completed", "attempts": attempts, "directory": str(directory),
        "rng_mode": EXACT_RNG_MODE, "rng_implementation": NATIVE_RNG_IMPLEMENTATION,
        "greedy": use_greedy,
        "wins": wins, "act1_boss_wins": act1_boss_wins,
        "verified_terminal_runs": len(completed_runs), "known_scores": len(scores),
        "mean_remaining_progress": sum(scores) / len(scores) if scores else None,
        **floors.to_json(),
        **target_fields,
    }
    if target is not None:
        report["ascension"] = completed_runs[0].ascension if completed_runs else None
    _write_json(directory / "metrics.json", report, durable=durable)
    if durable:
        _sync_directory(parent)
    emit(report)
    return report


def _evaluation_due(configuration: TrainingConfig, completed_rounds: int) -> bool:
    settings = configuration.evaluation
    return settings is not None and completed_rounds > 0 and completed_rounds % integer(settings, "everyRounds") == 0
