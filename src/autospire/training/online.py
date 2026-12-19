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
from typing import TYPE_CHECKING
from uuid import uuid4

import torch

from autospire.config import (
    ModelConfig,
    TrainingConfig,
    integer,
    normalize_character_name,
    read_config,
    real,
    string,
)
from autospire.engine import RunTarget
from autospire.engine.session import EffectiveStart, EngineOptions
from autospire.json_types import JSONObject, JSONValue
from autospire.representation.recipe_steps import RecipeStep
from autospire.rng import NATIVE_RNG_IMPLEMENTATION
from autospire.rollouts.qualification import GrpoGroupPlan
from autospire.rollouts.recipe_collection import RecipeGroupResult, recipe_vocabulary
from autospire.torch_model.actor_graph import install_actor_weights
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy
from autospire.torch_model.visible_round import VisibleRound
from autospire.training import TRANSIENT_TRAINING_EVENT_TYPES
from autospire.training._support import (
    _MIB,
    Emit,
    FloorStats,
    PolicyVersion,
    _configure_memory,
    _optimizer,
    _write_json,
    materialize,
    memory_active,
    memory_cache,
    memory_peak,
    reset_memory_peak,
    target_batch_width,
)
from autospire.training.batching import MemoryCalibrator
from autospire.training.checkpoint import (
    CheckpointMetadata,
    ExperimentLock,
    load_checkpoint_tensors,
    load_latest_checkpoint,
    prune_checkpoints,
    verify_checkpoint_compatibility,
    verify_checkpoint_tensors,
)
from autospire.training.checkpoint_store import CheckpointStore
from autospire.training.curriculum import CurriculumObservation, CurriculumState
from autospire.training.evaluate import evaluate_recipes
from autospire.training.optimizing import (
    LEARNING_RATE_SCHEDULE_FIELDS,
    make_optimizer,
    optimizer_learning_rates,
)
from autospire.training.publication import CheckpointMirror, CheckpointPublisher, TrainingState
from autospire.training.rloo import (
    RLOOBehaviorAuditError,
    RLOOMetrics,
    RLOOOptions,
    Rollout,
    train_rloo,
)
from kernels.torch_device import DeviceExecutor, default_device

if TYPE_CHECKING:
    from autospire.training.optimizing import MoonlightOptimizer as Optimizer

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
    auxiliary: list[tuple[RecipeStep, ...]]
    sources: list[str]
    curriculum_observations: list[CurriculumObservation]
    visible_round: VisibleRound

    @property
    def capture_seconds(self) -> float:
        return self.ready - self.started

    def record_update(
        self, metrics: RLOOMetrics, update_seconds: float, memory_calibrator: MemoryCalibrator | None,
        *, debug_validation: bool,
    ) -> None:
        summary = self.summary
        summary.update({
            "capture_seconds": self.capture_seconds, "update_seconds": update_seconds,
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
                for group in self.groups for run in group for step in run.steps if step.has_choice
            )
            summary["selection_action_counts"] = {
                name: operations[name] for name in ("select_one", "finish_selection", "cancel")
            }
            summary["max_behavior_log_probability_error"] = metrics.max_behavior_log_probability_error

    def release(self) -> None:
        # Drop the trajectory owners explicitly. The capture task may still
        # retain the batch, and free-threaded Python can defer its finalizer.
        self.groups.clear()
        self.auxiliary.clear()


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

    def update(self, round_index: int, batch: _OnlineBatch) -> _RoundUpdate:
        started = perf_counter()
        try:
            metrics = train_rloo(
                self.model, self.optimizer, batch.groups, options=self.options, auxiliary=batch.auxiliary,
                debug_validation=self.debug_validation, training_memory_budget_bytes=self.memory_budget_bytes,
                visible_round=batch.visible_round, calibrator=self.calibrator,
            )
        except RLOOBehaviorAuditError as error:
            _write_json(batch.attempt / "behavior-audit.json", {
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


async def train_online(
    model_path: Path, training_path: Path, experiment: Path, *, emit: Emit, debug_validation: bool = False,
    checkpoint_store: Path | CheckpointMirror | None = None, restored: CheckpointMetadata | None = None,
) -> None:
    await train_configured_online(
        ModelConfig.from_json(read_config(model_path)), TrainingConfig.from_json(read_config(training_path)),
        experiment, emit=emit, debug_validation=debug_validation, checkpoint_store=checkpoint_store, restored=restored,
    )


async def train_configured_online(
    model_config: ModelConfig, configuration: TrainingConfig, experiment: Path,
    *, emit: Emit, debug_validation: bool = False, checkpoint_store: Path | CheckpointMirror | None = None,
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

            def initialize() -> PolicyVersion:
                nonlocal model, optimizer
                model = make_model()
                if checkpoint is None:
                    optimizer = make_optimizer(model, optimizer_config)
                    materialize()
                    return PolicyVersion(0, 0, policy_id(0))
                metadata = checkpoint.metadata
                verify_checkpoint_tensors(checkpoint.weights, model.state_dict())
                optimizer = _optimizer(
                    model, optimizer_config, checkpoint.optimizer_state, expected_updates=metadata.optimizer_updates,
                )
                model.load_weights(checkpoint.weights)
                materialize()
                return PolicyVersion(
                    metadata.completed_rounds, metadata.optimizer_updates,
                    metadata.online_policy_id or policy_id(metadata.optimizer_updates),
                )

            model: RecipePolicy
            optimizer: Optimizer
            version = await run_learner(initialize)
            metadata = None if checkpoint is None else checkpoint.metadata
            checkpoint = None
            training_state = TrainingState(
                version, CurriculumState.initial(configuration) if metadata is None else _resume_curriculum(metadata, configuration),
                learner.ready(), 0 if metadata is None else metadata.evaluated_round,
                None if metadata is None else metadata.evaluation_receipts,
            )
            publisher = CheckpointPublisher(
                directory=checkpoints, mirror=store, learner=learner, emit=emit, model=model, optimizer=optimizer,
                model_configuration=model_configuration, vocabulary=checkpoint_vocabulary,
                optimizer_configuration=optimizer_config, configuration=configuration, local=metadata, confirmed=restored,
            )
            if metadata is None:
                await publisher.publish(training_state, "initial")
            else:
                await run_learner(partial(prune_checkpoints, metadata))

            target_width = target_batch_width(fields, concurrency)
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

                async def install(behavior: TrainingState) -> None:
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

                async def evaluate() -> None:
                    nonlocal training_state
                    current = training_state
                    completed = current.version.completed_rounds
                    if not _evaluation_due(configuration, completed) or completed == current.evaluated_round:
                        return
                    receipts = dict(current.evaluation_receipts or {})
                    try:
                        await install(current)
                        reports = await evaluate_recipes(
                            experiment, current.version, actor, vocabulary, configuration, emit,
                            targets=current.curriculum.evaluation_targets() if scheduled_openings else (None,),
                            collector=collector, concurrency=concurrency, receipts=receipts,
                        )
                        training_state, promoted = _evaluated_state(current, reports, emit, curriculum_enabled)
                    except (Exception, asyncio.CancelledError) as error:
                        training_state = replace(current, evaluation_receipts=receipts or None)
                        # Cancellation is published after sealing the Actor in the outer handler.
                        if not isinstance(error, asyncio.CancelledError):
                            await publisher.publish(training_state, "evaluation_error")
                        raise
                    await publisher.publish_if_due(training_state, final=completed == rounds, promoted=promoted)

                process_peak = memory_peak()

                async def capture(round_index: int, behavior: TrainingState) -> _OnlineBatch:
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
                    targets = (behavior.curriculum.targets(round_index, groups_per_round)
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

                executor = _RoundExecutor(
                    model=model, optimizer=optimizer, options=options, scheduled=scheduled,
                    debug_validation=debug_validation, memory_budget_bytes=memory_budget_mib * _MIB,
                    calibrator=memory_calibrator,
                )
                releasing: asyncio.Future[None] | None = None

                async def commit(round_index: int, state: TrainingState, batch: _OnlineBatch) -> TrainingState:
                    nonlocal last_commit, process_peak, releasing
                    current = state.version
                    if current != batch.behavior:
                        raise ValueError("Training batch was captured by a different policy")
                    summary = batch.summary

                    if not batch.groups and (not options.difference_enabled or not any(
                        step.has_visible_targets for steps in batch.auxiliary for step in steps
                    )):
                        raise ValueError("No eligible RLOO group or usable successor targets")

                    emit({"type": "rloo_update_started", "round": round_index,
                          "valid_runs": summary["valid_runs"], "mean_progress": summary["mean_progress"]})

                    result = await run_learner(partial(executor.update, round_index, batch))
                    metrics, update_seconds = result.metrics, result.seconds
                    batch.record_update(metrics, update_seconds, memory_calibrator, debug_validation=debug_validation)
                    if gpu_snapshot is not None:
                        summary["gpu"] = gpu_snapshot()
                    summary.update(result.rates)
                    metrics_path = batch.attempt / "metrics.json"
                    write_evidence(metrics_path, {
                        "round": round_index, "behaviorPolicyID": batch.behavior.policy_id, "eligibleGroups": summary["eligible_groups"],
                        "behaviorOptimizerUpdates": batch.behavior.optimizer_updates,
                        "learnerOptimizerUpdatesBefore": current.optimizer_updates,
                        "captureAndQualificationWallSeconds": batch.capture_seconds, "updateWallSeconds": update_seconds,
                        "onlineRecipeBatching": batch.batching, "trainingMemoryBudgetMiB": memory_budget_mib,
                        "sceneCompile": batch.scene_compile,
                        "learnerSceneCompile": result.scene_compile,
                        "metrics": [metrics.to_json()],
                        "summary": summary,
                    })
                    updates = current.optimizer_updates + int(metrics.did_update)
                    updated = replace(
                        state,
                        version=PolicyVersion(round_index, updates, policy_id(updates) if metrics.did_update else current.policy_id),
                        curriculum=training_state.curriculum.observe(batch.curriculum_observations),
                        ready=learner.ready(),
                        evaluation_receipts=None,
                    )
                    saved, checkpoint_seconds = None, 0.0
                    if not _evaluation_due(configuration, round_index):
                        saved, checkpoint_seconds = await publisher.publish_if_due(updated, final=round_index == rounds)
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

                committing: asyncio.Task[TrainingState] | None = None
                try:
                    await evaluate()
                    last_commit = perf_counter()
                    for round_index in range(version.completed_rounds + 1, rounds + 1):
                        reset_memory_peak()
                        batch = await capture(round_index, training_state)
                        if releasing is not None:
                            await releasing
                            releasing = None
                        committing = asyncio.create_task(commit(round_index, training_state, batch))
                        del batch
                        training_state = await asyncio.shield(committing)
                        committing = None
                        if collect_between_rounds and round_index < rounds and round_index % _GC_INTERVAL == 0:
                            assert releasing is not None
                            await releasing
                            releasing = None
                            gc.collect()
                        await evaluate()
                except asyncio.CancelledError:
                    emit({"type": "rloo_stopping"})
                    if committing is not None:
                        # A learner thread can still mutate the optimizer after cancellation.
                        training_state = await committing
                    # Cancellation can leave a serial capture executing on the device thread.
                    await seal_graphs()
                    await publisher.publish(training_state, "interrupt")
                    raise
                finally:
                    if releasing is not None:
                        await releasing


@dataclass(slots=True)
class _OpeningOutcomes:
    planned_runs: int = 0
    valid_runs: int = 0
    wins: int = 0
    act1_boss_wins: int = 0
    floors: FloorStats = field(default_factory=FloorStats)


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
    floors: FloorStats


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
    group_floors = FloorStats()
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
    floors = FloorStats()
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


def _evaluation_due(configuration: TrainingConfig, completed_rounds: int) -> bool:
    settings = configuration.evaluation
    return settings is not None and completed_rounds > 0 and completed_rounds % integer(settings, "everyRounds") == 0


def _evaluated_state(
    state: TrainingState, reports: Sequence[JSONObject], emit: Emit, curriculum_enabled: bool,
) -> tuple[TrainingState, bool]:
    completed = state.version.completed_rounds
    if not curriculum_enabled:
        return replace(state, evaluated_round=completed, evaluation_receipts=None), False

    targets = state.curriculum.evaluation_targets()
    results = {
        target.character: (
            integer(report, "wins", minimum=0), integer(report, "verified_terminal_runs", minimum=0),
            integer(report, "attempts"),
        )
        for target, report in zip(targets, reports, strict=True)
    }
    curriculum = state.curriculum.advance(results)
    promoted = False
    for before, after in zip(targets, curriculum.evaluation_targets(), strict=True):
        if before.ascension != after.ascension:
            promoted = True
            wins, _, attempts = results[before.character]
            emit({
                "type": "rloo_curriculum_promoted", "round": completed, "character": before.character,
                "policy_id": state.version.policy_id,
                "previous_ascension": before.ascension, "ascension": after.ascension,
                "wins": wins, "attempts": attempts,
            })
    return replace(state, curriculum=curriculum, evaluated_round=completed, evaluation_receipts=None), promoted
