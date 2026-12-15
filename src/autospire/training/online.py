"""Run online whole-run RLOO training and held-out evaluation."""

import asyncio
import gc
import json
from collections import Counter, defaultdict, deque
from collections.abc import AsyncGenerator, Callable, Generator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from math import isfinite
from pathlib import Path
from statistics import pstdev
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING, cast
from uuid import uuid4

import torch

from autospire.config import (
    ModelConfig,
    TrainingConfig,
    integer,
    normalize_character_name,
    normalize_seed,
    read_config,
    real,
    string,
)
from autospire.engine import RunTarget
from autospire.engine.session import EngineOptions
from autospire.json_types import JSONObject, JSONValue, json_object, load_json
from autospire.recipes import RecipeVocabulary
from autospire.representation.recipe_steps import RecipeStep
from autospire.rng import EXACT_RNG_MODE, NATIVE_RNG_IMPLEMENTATION
from autospire.rollouts.qualification import GrpoGroupPlan
from autospire.rollouts.recipe_collection import RecipeEvaluation, RecipeGroupResult, recipe_vocabulary
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy
from autospire.torch_model.visible_round import VisibleRound
from autospire.training import TRANSIENT_TRAINING_EVENT_TYPES
from autospire.training._support import (
    _MIB,
    Emit,
    WeightSnapshot,
    _configure_memory,
    _optimizer,
    _training_optimizer_state,
    _write_json,
    flatten_parameters,
    materialize,
    memory_active,
    memory_cache,
    memory_peak,
    reset_memory_peak,
    seed_device,
)
from autospire.training.checkpoint import (
    CheckpointMetadata,
    ExperimentLock,
    _sync_directory,
    load_latest_checkpoint,
    prune_checkpoints,
    save_checkpoint,
    verify_checkpoint_compatibility,
)
from autospire.training.checkpoint_store import CheckpointStore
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
    RunningNormalization,
    StreamingRLOOAccumulator,
    train_rloo,
)
from autospire.training.streaming import GroupPool, StreamGroup
from kernels.torch_device import DeviceExecutor, default_device

if TYPE_CHECKING:
    from autospire.rollouts.recipe_collection import RecipeCollector
    from autospire.training.optimizing import MoonlightOptimizer as Optimizer

_CHECKPOINT_INTERVAL_SECONDS = 600
_PIPELINED_GC_INTERVAL = 16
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


def _attempt_directory(parent: Path, round_index: int, behavior: _PolicyVersion) -> Path:
    parent.mkdir(exist_ok=True)
    existing = [
        int(path.name[8:]) for path in parent.iterdir()
        if path.name.startswith("attempt-") and path.name[8:].isascii() and path.name[8:].isdigit()
    ]
    result = parent / f"attempt-{max(existing, default=0) + 1}"
    result.mkdir()
    _write_json(result / "attempt.json", {
        "round": round_index, "behavior_policy_id": behavior.policy_id,
        "behavior_optimizer_updates": behavior.optimizer_updates,
    })
    return result


@dataclass(frozen=True, slots=True)
class _PolicyVersion:
    completed_rounds: int
    optimizer_updates: int
    policy_id: str


@dataclass(frozen=True, slots=True)
class _PolicySnapshot:
    version: _PolicyVersion
    weights: WeightSnapshot
    curriculum: CurriculumState
    ready: torch.cuda.Event | None


@dataclass(slots=True)
class _OnlineBatch:
    behavior: _PolicyVersion
    group_versions: tuple[_PolicyVersion, ...]
    attempt: Path
    started: float
    ready: float
    peak: int
    groups: list[list[Rollout[RecipeStep]]]
    auxiliary: list[tuple[RecipeStep, ...]]
    sources: list[str]
    summary: JSONObject
    batching: JSONObject
    scene_compile: JSONObject
    curriculum_observations: list[CurriculumObservation]
    visible_round: VisibleRound | None = None

    @property
    def capture_seconds(self) -> float:
        return self.ready - self.started

    def release(self) -> None:
        # Drop the trajectory owners explicitly. The capture task may still
        # retain the batch, and free-threaded Python can defer its finalizer.
        if self.visible_round is not None:
            self.visible_round.release()
        self.groups.clear()
        self.auxiliary.clear()


def _stream_metrics(actors: Sequence[RecipeActor]) -> JSONObject:
    """Count dispatches once, even when their groups span several commits."""
    widths: Counter[str] = Counter()
    triggers: Counter[str] = Counter()
    totals: JSONObject = {}
    for actor in actors:
        stats = actor.take_metrics()
        widths.update(cast(dict[str, int], stats.pop("batch_widths")))
        triggers.update(cast(dict[str, int], stats.pop("batch_triggers")))
        for key, value in stats.items():
            assert isinstance(value, (float, int))
            previous = cast(float, totals.get(key, 0))
            if key in ("peak_ready_requests", "maximum_batch_width"):
                totals[key] = max(previous, value)
            elif key == "mean_queue_wait_ms":
                totals[key] = previous + value * cast(int, stats["requests"])
            else:
                totals[key] = previous + value
    totals["mean_queue_wait_ms"] = cast(float, totals["mean_queue_wait_ms"]) / max(1, cast(int, totals["requests"]))
    return {**totals, "batch_widths": dict(widths), "batch_triggers": dict(triggers)}


async def train_online(
    model_path: Path, training_path: Path, experiment: Path, *, emit: Emit, debug_validation: bool = False,
    checkpoint_store: Path | None = None,
) -> None:
    await train_configured_online(
        ModelConfig.from_json(read_config(model_path)), TrainingConfig.from_json(read_config(training_path)),
        experiment, emit=emit, debug_validation=debug_validation, checkpoint_store=checkpoint_store,
    )


async def train_configured_online(
    model_config: ModelConfig, configuration: TrainingConfig, experiment: Path,
    *, emit: Emit, debug_validation: bool = False, checkpoint_store: Path | None = None,
) -> None:
    from autospire.rollouts.recipe_collection import RecipeCollector

    fields = configuration.fields
    options = RLOOOptions.from_config(fields)
    memory_budget_mib = configuration.training_memory_budget_mib
    max_policy_lag = configuration.max_policy_lag
    streaming = configuration.rollout_schedule == "streaming"
    optimizer_config = configuration.optimizer_configuration()
    optimizer_kind = string(optimizer_config, "kind")
    scheduled = "learningRateSchedule" in optimizer_config
    optimizer_settings: JSONObject = {
        event: optimizer_config[key] for key, event in LEARNING_RATE_SCHEDULE_FIELDS if key in optimizer_config
    }
    if options.max_grad_norm is not None:
        optimizer_settings["max_grad_norm"] = options.max_grad_norm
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
    store = CheckpointStore(checkpoint_store, experiment, fields) if checkpoint_store is not None else None
    _configure_memory(configuration)

    notify = emit
    with (
        ExperimentLock(experiment),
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

        checkpoint = await run_learner(partial(
            load_latest_checkpoint,
            checkpoints, model_configuration=model_configuration, optimizer_kind=optimizer_kind,
        ))
        if checkpoint is None and any(evidence.glob("attempt-*")):
            raise ValueError(f"Rollout attempts exist without a published checkpoint in {experiment}")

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
                "critic_value_weight": options.critic_value_weight, "critic_credit_weight": options.critic_credit_weight,
                "combat_lambda": options.combat_lambda, "between_combat_lambda": options.between_combat_lambda,
                "critic_warmup_rounds": options.critic_warmup_rounds,
                "critic_value_reduction": options.critic_value_reduction,
                "combat_credit_weight": options.critic_credit_weights[0],
                "between_combat_credit_weight": options.critic_credit_weights[1],
            }
            if checkpoint is not None:
                verify_checkpoint_compatibility(checkpoint.metadata, vocabulary=checkpoint_vocabulary)

            def make_model() -> RecipePolicy:
                # Each owner starts construction with a local key graph. Sampling has per-slot keys.
                seed_device(training_seed)
                return recipe_policy(vocabulary.table_size, model_config, critic_move_count=critic_move_count)

            def freeze_weights() -> WeightSnapshot:
                # Immutable snapshot so the next optimizer step can overlap inference.
                return flatten_parameters(model)

            def policy_id(optimizer_updates: int) -> str:
                return f"{learner_session}:{optimizer_updates}"

            def initialize() -> tuple[_PolicyVersion, WeightSnapshot]:
                nonlocal model, optimizer
                model = make_model()
                if checkpoint is None:
                    optimizer = make_optimizer(model, optimizer_config)
                    materialize(model.parameters())
                    return _PolicyVersion(0, 0, policy_id(0)), freeze_weights()
                metadata = checkpoint.metadata
                model.load_weights(list(checkpoint.weights.items()), strict=True)
                optimizer = _optimizer(model, optimizer_config, checkpoint.optimizer_state)
                materialize()
                return _PolicyVersion(
                    metadata.completed_rounds, metadata.optimizer_updates,
                    metadata.online_policy_id or policy_id(metadata.optimizer_updates),
                ), tuple(checkpoint.weights.items())

            model: RecipePolicy
            optimizer: Optimizer
            version, weights = await run_learner(initialize)
            curriculum = (
                CurriculumState.initial(configuration) if checkpoint is None
                else _resume_curriculum(checkpoint.metadata, configuration)
            )
            evaluated_round = 0 if checkpoint is None else checkpoint.metadata.evaluated_round
            snapshot = _PolicySnapshot(version, weights, curriculum, learner.ready())
            last_saved_round = -1 if checkpoint is None else version.completed_rounds
            last_saved_evaluated_round = 0 if checkpoint is None else evaluated_round
            last_saved_at = perf_counter()
            del weights
            if checkpoint is not None:
                await run_learner(partial(prune_checkpoints, checkpoint.metadata))
            checkpoint = None

            def save(current: _PolicySnapshot, current_evaluated_round: int, overwrite: bool) -> CheckpointMetadata:
                state = _training_optimizer_state(model, optimizer)
                saved = save_checkpoint(
                    checkpoints, current.version.completed_rounds,
                    model_configuration=model_configuration,
                    vocabulary=checkpoint_vocabulary, optimizer_configuration=optimizer_config,
                    weights=dict(current.weights), optimizer_state=state, optimizer_updates=current.version.optimizer_updates,
                    curriculum_state=current.curriculum.to_json() if curriculum_enabled else None,
                    online_policy_id=current.version.policy_id,
                    evaluated_round=current_evaluated_round,
                    overwrite=overwrite,
                )
                prune_checkpoints(saved)
                return saved

            async def publish(current: _PolicySnapshot, reason: str) -> tuple[Path | None, float]:
                nonlocal last_saved_round, last_saved_evaluated_round, last_saved_at
                if (current.version.completed_rounds == last_saved_round
                        and evaluated_round == last_saved_evaluated_round):
                    return None, 0.0
                saving = perf_counter()
                overwrite = current.version.completed_rounds == last_saved_round
                saved = await run_learner(partial(save, current, evaluated_round, overwrite))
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
                    if await run_learner(partial(store.sync, saved)):
                        emit({
                            "type": "rloo_checkpoint_synced", "round": saved.completed_rounds,
                            "checkpoint_store": str(store.directory),
                            "checkpoint_store_wall_seconds": perf_counter() - syncing,
                        })
                return saved.directory, seconds

            if last_saved_round < 0:
                await publish(snapshot, "initial")

            target_width = _target_batch_width(fields, concurrency)
            def make_actor() -> RecipeActor:
                return RecipeActor(
                    make_model, width=min(target_width, concurrency), concurrency=concurrency,
                    wait_seconds=integer(fields, "rolloutBatchWaitMilliseconds", 2, minimum=0) / 1000,
                    work_limit=integer(fields, "rolloutBatchWorkLimit", 65_536),
                )

            async with make_actor() as actor, AsyncExitStack() as stack, _round_gc() as collect_between_rounds:
                pool = None
                if streaming:
                    pool = GroupPool(
                        collector, vocabulary, configuration, debug_validation, groups_per_round,
                        group_size, concurrency, training_seed, version.completed_rounds * groups_per_round,
                    )
                    stack.push_async_callback(pool.close)
                # Reserve every version slot before any planning so the memory
                # budget includes the full lookahead allocation from round one.
                visible_ring: list[VisibleRound] = []
                if learner.stream is not None and options.critic_value_weight:
                    ring_size = 4 if streaming else (1 + max_policy_lag)
                    for _ in range(ring_size):
                        visible_ring.append(await actor.run(lambda: VisibleRound(
                            model.device, model.entities.width, model.history.slots, planned_runs * 4096,
                            dtype=model.entities.compute_dtype,
                        )))
                microbatch_groups = (
                    (configuration.stream_microbatch_groups or min(groups_per_round, max(4, groups_per_round // 4)))
                    if streaming and options.update_epochs == 1 else groups_per_round
                )
                running_norm = RunningNormalization()
                accumulator = (
                    StreamingRLOOAccumulator(model, optimizer, training_memory_budget_bytes=memory_budget_mib * _MIB)
                    if streaming and microbatch_groups < groups_per_round else None
                )
                if max_policy_lag:
                    await actor.run(actor.model.scene.begin_graph_warmup)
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
                    "rollout_schedule": configuration.rollout_schedule,
                    "max_policy_lag": max_policy_lag, "optimizer_updates": version.optimizer_updates,
                    "parameter_count": sum(value.numel() for _, value in snapshot.weights),
                    **(
                        {"active_parameter_count": model.active_parameter_count()}
                        if model_config.character_experts is not None else {}
                    ),
                    "elapsed_seconds": perf_counter() - started,
                    "policy_reduction": options.policy_reduction,
                    "policy_objective": options.policy_objective,
                    "update_epochs": options.update_epochs,
                    "combat_entropy_weight": options.combat_entropy_weight,
                    "between_combat_entropy_weight": options.between_combat_entropy_weight,
                    **({"ppo_clip_epsilon": options.ppo_clip_epsilon} if options.ppo_clip_epsilon is not None else {}),
                    **({"cispo_clip_high": options.effective_cispo_clip_high}
                       if options.policy_objective == "cispo" and options.effective_cispo_clip_high is not None else {}),
                    **({"vtrace_rho_bar": options.vtrace_rho_bar, "vtrace_c_bar": options.effective_vtrace_c_bar,
                        "vtrace_min_lag": options.vtrace_min_lag} if options.vtrace_rho_bar is not None else {}),
                    **({"stream_microbatch_groups": microbatch_groups} if streaming else {}),
                    **({"advantage_norm_floor": options.advantage_norm_floor}
                       if options.advantage_norm_floor is not None else {}),
                    **({"logit_softcap": model_config.logit_softcap} if model_config.logit_softcap is not None else {}),
                    **optimizer_settings,
                    **critic_settings,
                })
                installed: dict[RecipeActor, str] = {}

                async def install(behavior: _PolicySnapshot, owner: RecipeActor = actor) -> None:
                    if installed.get(owner) != behavior.version.policy_id:
                        def load() -> None:
                            if behavior.ready is not None:
                                stream = torch.cuda.current_stream()
                                stream.wait_event(behavior.ready)
                                # The learner may retire this snapshot before the copies finish.
                                for _, tensor in behavior.weights:
                                    if tensor.is_cuda:
                                        tensor.record_stream(stream)
                            owner.model.load_weights(list(behavior.weights), strict=False)

                        await owner.run(load)
                        installed[owner] = behavior.version.policy_id

                async def evaluate(current: _PolicySnapshot) -> _PolicySnapshot:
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
                capture_peak_before_commit = 0

                async def capture(round_index: int, behavior: _PolicySnapshot) -> _OnlineBatch:
                    nonlocal capture_peak_before_commit
                    capture_peak_before_commit = 0
                    capture_start = perf_counter()
                    await install(behavior)
                    actor.reset_metrics()
                    actor.set_width(min(target_width, concurrency))
                    behavior_id = behavior.version.policy_id
                    attempt = _attempt_directory(evidence, round_index, behavior.version)
                    emit({"type": "rloo_round_started", "round": round_index, "planned_runs": planned_runs})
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
                    visible = visible_ring[round_index % len(visible_ring)] if visible_ring else None
                    if visible is not None:
                        await actor.run(visible.begin)
                        actor.visible_round = visible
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
                    if visible is not None:
                        await actor.run(visible.seal)
                        actor.visible_round = None
                    batch_stats = actor.metrics()
                    batch_stats["native_pool_cumulative"] = collector.native_stats()
                    capture_compile = await actor.run(actor.model.scene_compile_metrics)
                    capture_peak = max(capture_peak_before_commit, memory_peak())
                    groups, auxiliary, sources, summary, observations = _round_objectives(
                        collections, round_plans,
                        round_index=round_index, batching=batch_stats, emit=emit, track_curriculum=curriculum_enabled,
                    )
                    return _OnlineBatch(
                        behavior.version, (behavior.version,) * len(groups), attempt, capture_start, perf_counter(), capture_peak,
                        groups, auxiliary, sources, summary, batch_stats, capture_compile, observations, visible,
                    )

                async def stream_batch(round_index: int, since: float) -> _OnlineBatch:
                    assert pool is not None
                    current = snapshot.version
                    await install(snapshot, actor)
                    through = rounds
                    if configuration.evaluation is not None:
                        every = integer(configuration.evaluation, "everyRounds")
                        through = min(rounds, ((round_index - 1) // every + 1) * every)
                    emit({"type": "rloo_round_started", "round": round_index, "planned_runs": planned_runs})
                    await pool.start(
                        current, actor, visible_ring or None,
                        lambda: curriculum if scheduled_openings else None, through,
                    )
                    selected = await pool.take(current.optimizer_updates)
                    versions = tuple(g.version for g in selected)
                    attempt = _attempt_directory(evidence, round_index, versions[0])
                    plans = []
                    results = []
                    for index, group in enumerate(selected, 1):
                        directory = attempt / f"group-{index}"
                        directory.mkdir()
                        plans.append((directory, group.plan))
                        result = group.result
                        assert result is not None
                        write_evidence(directory / "summary.json", result.manifest)
                        results.append(result)
                    visible = await pool.snapshot(selected)
                    stats = _stream_metrics((actor,))
                    groups, auxiliary, sources, summary, observations = _round_objectives(
                        results, plans, round_index=round_index, batching=stats, emit=emit, track_curriculum=curriculum_enabled,
                    )
                    compiled = await actor.run(actor.model.scene_compile_metrics)
                    return _OnlineBatch(
                        versions[0], versions, attempt, since, perf_counter(), memory_peak(),
                        groups, auxiliary, sources, summary, stats, compiled, observations, visible,
                    )

                pending: asyncio.Task[_OnlineBatch] | None = None
                last_commit = perf_counter()
                previous_update = (last_commit, last_commit)
                reset_memory_peak()

                async def commit(round_index: int, batch: _OnlineBatch) -> _PolicySnapshot:
                    nonlocal pending, last_commit, previous_update, process_peak, capture_peak_before_commit
                    nonlocal curriculum
                    current = snapshot.version
                    lags = tuple(current.optimizer_updates - v.optimizer_updates for v in batch.group_versions)
                    policy_lag = current.optimizer_updates - batch.behavior.optimizer_updates
                    if not streaming and (
                        not 0 <= policy_lag <= max_policy_lag or any(not 0 <= lag <= max_policy_lag for lag in lags)
                    ):
                        raise ValueError(f"Round {round_index} behavior lag {policy_lag} exceeds the configured bound")
                    if policy_lag < 0 or any(lag < 0 for lag in lags):
                        raise ValueError(f"Round {round_index} behavior lag {policy_lag} is negative")
                    groups, auxiliary, sources, summary = batch.groups, batch.auxiliary, batch.sources, batch.summary

                    round_options = options.for_round(round_index)
                    if not groups and (not round_options.difference_enabled or not any(
                        step.has_visible_targets for steps in auxiliary for step in steps
                    )):
                        raise ValueError("No eligible RLOO group or usable successor targets")

                    emit({"type": "rloo_update_started", "round": round_index,
                          "valid_runs": summary["valid_runs"], "mean_progress": summary["mean_progress"]})

                    if curriculum_enabled:
                        curriculum = curriculum.observe(batch.curriculum_observations)
                    # The current update can advance exactly once before the next batch is admitted.
                    if (not streaming and max_policy_lag > 0 and round_index < rounds
                            and not _evaluation_due(configuration, round_index)):
                        pending = asyncio.create_task(capture(round_index + 1, snapshot))

                    def learn() -> tuple[RLOOMetrics, float, float, JSONObject, JSONObject, WeightSnapshot]:
                        update_start = perf_counter()
                        metrics = train_rloo(
                            model, optimizer, groups, options=round_options, auxiliary=auxiliary,
                            debug_validation=debug_validation, training_memory_budget_bytes=memory_budget_mib * _MIB,
                            group_lags=lags, visible_round=batch.visible_round,
                        )
                        if batch.visible_round is not None:
                            summary["critic_visible"] = batch.visible_round.metrics()
                        update_end = perf_counter()
                        rates = optimizer_learning_rates(optimizer) if scheduled and metrics.did_update else {}
                        weights = freeze_weights() if metrics.did_update else snapshot.weights
                        return metrics, update_start, update_end, model.scene_compile_metrics(), rates, weights

                    try:
                        metrics, update_start, update_end, update_compile, rates, weights = await run_learner(learn)
                    except RLOOBehaviorAuditError as error:
                        _write_json(batch.attempt / "behavior-audit.json", {
                            # Only fresh groups can trigger a strict audit, including in a mixed update.
                            "round": round_index, "policy_id": current.policy_id, "episode_index": error.episode_index,
                            "run_id": sources[error.episode_index], "settled_step": error.position,
                            "choice_index": error.choice_index,
                            "absolute_logp_error": error.error if isfinite(error.error) else None,
                            "tolerance": error.tolerance, "batch_context": error.batch_context,
                        })
                        raise
                    overlap = max(0.0, min(batch.ready, previous_update[1]) - max(batch.started, previous_update[0]))
                    previous_update = update_start, update_end
                    update_seconds = update_end - update_start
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
                        "ppo_clip_fraction": metrics.ppo_clip_fraction,
                        "approx_kl": metrics.approx_kl,
                        "max_group_lag": metrics.max_group_lag,
                        "mean_group_lag": metrics.mean_group_lag,
                        "vtrace_episodes": metrics.vtrace_episodes,
                        "microbatch_count": metrics.microbatch_count,
                        "length_buckets": _length_buckets(groups, lags),
                        "gradient_norm": metrics.gradient_norm, "clip_scale": metrics.gradient_clip_scale,
                        "critic_value_loss": metrics.critic_value_loss,
                        "critic_explained_variance": metrics.critic_explained_variance,
                        "critic_decisions": metrics.critic_decisions,
                        "critic_combat_value_loss": metrics.critic_combat_value_loss,
                        "critic_combat_explained_variance": metrics.critic_combat_explained_variance,
                        "critic_combat_decisions": metrics.critic_combat_decisions,
                        "critic_between_combat_value_loss": metrics.critic_between_combat_value_loss,
                        "critic_between_combat_explained_variance": metrics.critic_between_combat_explained_variance,
                        "critic_between_combat_decisions": metrics.critic_between_combat_decisions,
                    })
                    summary.update(rates)
                    metrics_path = batch.attempt / "metrics.json"
                    write_evidence(metrics_path, {
                        "round": round_index, "behaviorPolicyID": batch.behavior.policy_id, "eligibleGroups": len(groups),
                        "behaviorOptimizerUpdates": batch.behavior.optimizer_updates,
                        "groupBehaviorOptimizerUpdates": [v.optimizer_updates for v in batch.group_versions],
                        "learnerOptimizerUpdatesBefore": current.optimizer_updates, "policyLag": policy_lag,
                        "captureAndQualificationWallSeconds": batch.capture_seconds, "updateWallSeconds": update_seconds,
                        "captureUpdateOverlapSeconds": overlap,
                        "onlineRecipeBatching": batch.batching, "trainingMemoryBudgetMiB": memory_budget_mib,
                        "sceneCompile": batch.scene_compile,
                        "learnerSceneCompile": update_compile,
                        "metrics": [metrics.to_json()],
                        "summary": summary,
                    })
                    updates = current.optimizer_updates + int(metrics.did_update)
                    updated = _PolicySnapshot(
                        _PolicyVersion(round_index, updates, policy_id(updates) if metrics.did_update else current.policy_id),
                        weights, curriculum, learner.ready(),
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
                    if max_policy_lag == 0:
                        round_peak = max(batch.peak, round_peak)
                    process_peak = max(process_peak, round_peak)
                    # Keep the process-wide peak visible to a capture spanning this reset.
                    if pending is not None and not pending.done():
                        capture_peak_before_commit = round_peak
                    reset_memory_peak()
                    emit({
                        "type": "rloo_round_committed", "round": round_index, "checkpoint": str(saved) if saved else None,
                        "policy_id": updated.version.policy_id, "eligible_groups": len(groups),
                        "behavior_policy_id": batch.behavior.policy_id, "behavior_optimizer_updates": batch.behavior.optimizer_updates,
                        "optimizer_updates": updates, "policy_lag": policy_lag,
                        "capture_update_overlap_seconds": overlap, "commit_interval_seconds": interval,
                        "committed_policy_decisions": decisions,
                        "committed_policy_decisions_per_second": decisions / interval,
                        "round_wall_seconds": elapsed, "checkpoint_wall_seconds": checkpoint_seconds,
                        "elapsed_seconds": committed - started, "round_peak_mlx_active_bytes": round_peak,
                        "peak_mlx_active_bytes": process_peak,
                        "mlx_active_bytes": memory_active(), "mlx_cache_bytes": memory_cache(),
                        "metrics": str(metrics_path), "summary": summary,
                    })
                    # Keep retirement inside the shielded commit, including on cancellation.
                    await run_learner(batch.release)
                    return updated

                async def commit_streaming_round(round_index: int, since: float) -> _PolicySnapshot:
                    """Pipeline microbatch rollout collection with concurrent Learner gradient accumulation."""
                    nonlocal last_commit, previous_update, process_peak, curriculum
                    assert pool is not None and accumulator is not None
                    current = snapshot.version
                    await install(snapshot, actor)
                    through = rounds
                    if configuration.evaluation is not None:
                        every = integer(configuration.evaluation, "everyRounds")
                        through = min(rounds, ((round_index - 1) // every + 1) * every)
                    emit({"type": "rloo_round_started", "round": round_index, "planned_runs": planned_runs})
                    await pool.start(
                        current, actor, visible_ring or None,
                        lambda: curriculum if scheduled_openings else None, through,
                    )
                    round_options = options.for_round(round_index)
                    attempt = _attempt_directory(evidence, round_index, current)
                    await run_learner(partial(
                        accumulator.begin_round, round_options, target_groups=groups_per_round,
                        running_norm=running_norm, debug_validation=debug_validation,
                    ))

                    all_selected: list[StreamGroup] = []
                    all_plans: list[tuple[Path, GrpoGroupPlan]] = []
                    all_results: list[RecipeGroupResult] = []
                    all_groups: list[list[Rollout[RecipeStep]]] = []
                    all_lags: list[int] = []
                    update_start = perf_counter()
                    learner_task: asyncio.Task[None] | None = None
                    prev_selected: list[StreamGroup] = []
                    consumed = 0
                    group_ordinal = 0

                    async def prepare_microbatch(selected: list[StreamGroup]) -> tuple[
                        list[list[Rollout[RecipeStep]]], list[tuple[RecipeStep, ...]], tuple[int, ...], VisibleRound | None,
                    ]:
                        nonlocal group_ordinal
                        mb_plans: list[tuple[Path, GrpoGroupPlan]] = []
                        mb_results: list[RecipeGroupResult] = []
                        mb_lags = tuple(current.optimizer_updates - g.version.optimizer_updates for g in selected)
                        if any(lag < 0 for lag in mb_lags):
                            raise ValueError(f"Round {round_index} behavior lag is negative")
                        for group in selected:
                            group_ordinal += 1
                            directory = attempt / f"group-{group_ordinal}"
                            directory.mkdir()
                            mb_plans.append((directory, group.plan))
                            result = group.result
                            assert result is not None
                            write_evidence(directory / "summary.json", result.manifest)
                            mb_results.append(result)
                        visible = await pool.snapshot(selected)
                        all_selected.extend(selected)
                        all_plans.extend(mb_plans)
                        all_results.extend(mb_results)
                        mb_groups, mb_aux, _, _, _ = _round_objectives(
                            mb_results, mb_plans, round_index=round_index, batching={}, emit=lambda _: None,
                            track_curriculum=False,
                        )
                        all_groups.extend(mb_groups)
                        all_lags.extend(mb_lags[:len(mb_groups)])
                        return mb_groups, mb_aux, mb_lags[:len(mb_groups)], visible

                    try:
                        while consumed < groups_per_round:
                            want = min(microbatch_groups, groups_per_round - consumed)
                            selected = await pool.take_microbatch(want)
                            mb_groups, mb_aux, mb_lags, mb_visible = await prepare_microbatch(selected)
                            if learner_task is not None:
                                await learner_task
                                pool.release_groups(prev_selected)
                                prev_selected = []
                            learner_task = asyncio.create_task(run_learner(partial(
                                accumulator.accumulate_microbatch,
                                mb_groups, auxiliary=mb_aux, group_lags=mb_lags, visible_round=mb_visible,
                            )))
                            prev_selected = selected
                            consumed += len(selected)
                        capture_ready = perf_counter()
                        if learner_task is not None:
                            await learner_task
                            pool.release_groups(prev_selected)
                            prev_selected = []
                            learner_task = None
                    except BaseException:
                        if learner_task is not None:
                            await asyncio.gather(learner_task, return_exceptions=True)
                        if prev_selected:
                            pool.release_groups(prev_selected)
                        await run_learner(accumulator.abort_round)
                        raise

                    stats = _stream_metrics((actor,))
                    compiled = await actor.run(actor.model.scene_compile_metrics)
                    _, _, _, summary, observations = _round_objectives(
                        all_results, all_plans, round_index=round_index, batching=stats, emit=emit,
                        track_curriculum=curriculum_enabled,
                    )
                    emit({"type": "rloo_update_started", "round": round_index,
                          "valid_runs": summary["valid_runs"], "mean_progress": summary["mean_progress"]})
                    if curriculum_enabled:
                        curriculum = curriculum.observe(observations)

                    def finish() -> tuple[RLOOMetrics, float, JSONObject, JSONObject, WeightSnapshot]:
                        metrics = accumulator.finalize_round()
                        update_end = perf_counter()
                        rates = optimizer_learning_rates(optimizer) if scheduled and metrics.did_update else {}
                        weights = freeze_weights() if metrics.did_update else snapshot.weights
                        return metrics, update_end, model.scene_compile_metrics(), rates, weights

                    metrics, update_end, update_compile, rates, weights = await run_learner(finish)
                    capture_seconds = capture_ready - since
                    update_seconds = update_end - update_start
                    overlap = max(0.0, capture_ready - update_start)
                    previous_update = update_start, update_end
                    versions = tuple(g.version for g in all_selected)
                    policy_lag = current.optimizer_updates - versions[0].optimizer_updates
                    summary.update({
                        "capture_seconds": capture_seconds, "update_seconds": update_seconds,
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
                        "ppo_clip_fraction": metrics.ppo_clip_fraction,
                        "approx_kl": metrics.approx_kl,
                        "max_group_lag": metrics.max_group_lag,
                        "mean_group_lag": metrics.mean_group_lag,
                        "vtrace_episodes": metrics.vtrace_episodes,
                        "microbatch_count": metrics.microbatch_count,
                        "length_buckets": _length_buckets(all_groups, all_lags),
                        "gradient_norm": metrics.gradient_norm, "clip_scale": metrics.gradient_clip_scale,
                        "critic_value_loss": metrics.critic_value_loss,
                        "critic_explained_variance": metrics.critic_explained_variance,
                        "critic_decisions": metrics.critic_decisions,
                        "critic_combat_value_loss": metrics.critic_combat_value_loss,
                        "critic_combat_explained_variance": metrics.critic_combat_explained_variance,
                        "critic_combat_decisions": metrics.critic_combat_decisions,
                        "critic_between_combat_value_loss": metrics.critic_between_combat_value_loss,
                        "critic_between_combat_explained_variance": metrics.critic_between_combat_explained_variance,
                        "critic_between_combat_decisions": metrics.critic_between_combat_decisions,
                    })
                    summary.update(rates)
                    metrics_path = attempt / "metrics.json"
                    write_evidence(metrics_path, {
                        "round": round_index, "behaviorPolicyID": versions[0].policy_id, "eligibleGroups": len(all_groups),
                        "behaviorOptimizerUpdates": versions[0].optimizer_updates,
                        "groupBehaviorOptimizerUpdates": [v.optimizer_updates for v in versions],
                        "learnerOptimizerUpdatesBefore": current.optimizer_updates, "policyLag": policy_lag,
                        "captureAndQualificationWallSeconds": capture_seconds, "updateWallSeconds": update_seconds,
                        "captureUpdateOverlapSeconds": overlap,
                        "onlineRecipeBatching": stats, "trainingMemoryBudgetMiB": memory_budget_mib,
                        "sceneCompile": compiled,
                        "learnerSceneCompile": update_compile,
                        "metrics": [metrics.to_json()],
                        "summary": summary,
                    })
                    updates = current.optimizer_updates + int(metrics.did_update)
                    updated = _PolicySnapshot(
                        _PolicyVersion(round_index, updates, policy_id(updates) if metrics.did_update else current.policy_id),
                        weights, curriculum, learner.ready(),
                    )
                    saved, checkpoint_seconds = None, 0.0
                    if not (curriculum_enabled and _evaluation_due(configuration, round_index)):
                        if round_index == rounds:
                            saved, checkpoint_seconds = await publish(updated, "final")
                        elif perf_counter() - last_saved_at >= _CHECKPOINT_INTERVAL_SECONDS:
                            saved, checkpoint_seconds = await publish(updated, "periodic")
                    decisions = metrics.policy_objective_decision_count if metrics.did_update else 0
                    committed = perf_counter()
                    elapsed = committed - since
                    interval = committed - last_commit
                    last_commit = committed
                    round_peak = memory_peak()
                    process_peak = max(process_peak, round_peak)
                    reset_memory_peak()
                    emit({
                        "type": "rloo_round_committed", "round": round_index, "checkpoint": str(saved) if saved else None,
                        "policy_id": updated.version.policy_id, "eligible_groups": len(all_groups),
                        "behavior_policy_id": versions[0].policy_id, "behavior_optimizer_updates": versions[0].optimizer_updates,
                        "optimizer_updates": updates, "policy_lag": policy_lag,
                        "capture_update_overlap_seconds": overlap, "commit_interval_seconds": interval,
                        "committed_policy_decisions": decisions,
                        "committed_policy_decisions_per_second": decisions / interval,
                        "round_wall_seconds": elapsed, "checkpoint_wall_seconds": checkpoint_seconds,
                        "elapsed_seconds": committed - started, "round_peak_mlx_active_bytes": round_peak,
                        "peak_mlx_active_bytes": process_peak,
                        "mlx_active_bytes": memory_active(), "mlx_cache_bytes": memory_cache(),
                        "metrics": str(metrics_path), "summary": summary,
                    })
                    return updated

                async def seal_graphs() -> None:
                    def seal() -> torch.cuda.Event | None:
                        actor.model.scene.seal_cuda_graphs()
                        return torch.cuda.current_stream().record_event() if learner.stream is not None else None

                    sealed = await actor.run(seal)
                    if sealed is not None:
                        assert learner.stream is not None
                        learner.stream.wait_event(sealed)

                committing: asyncio.Task[_PolicySnapshot] | None = None
                try:
                    snapshot = await evaluate(snapshot)
                    last_commit = perf_counter()
                    previous_update = (last_commit, last_commit)
                    warming = bool(max_policy_lag)
                    if pool is not None:
                        actor.reset_metrics()
                    capture_since = last_commit
                    for round_index in range(version.completed_rounds + 1, rounds + 1):
                        if pool is not None and accumulator is not None and not warming:
                            committing = asyncio.create_task(commit_streaming_round(round_index, capture_since))
                            snapshot = await asyncio.shield(committing)
                            committing = None
                            capture_since = perf_counter()
                            await pool.advance(run_learner)
                        else:
                            if pool is not None:
                                batch = await stream_batch(round_index, capture_since)
                                capture_since = batch.ready
                            elif pending is None:
                                if not max_policy_lag:
                                    reset_memory_peak()
                                batch = await capture(round_index, snapshot)
                            else:
                                batch = await pending
                                pending = None
                                # Defer the periodic scan until lookahead has drained.
                                if collect_between_rounds and (round_index - 1) % _PIPELINED_GC_INTERVAL == 0:
                                    gc.collect()
                            if warming:
                                # Drain prior Actor work before starting ANY concurrent learner work.
                                # A later cancellation, evaluation or refresh cannot reopen capture.
                                await seal_graphs()
                                warming = False
                            committing = asyncio.create_task(commit(round_index, batch))
                            del batch
                            snapshot = await asyncio.shield(committing)
                            committing = None
                            if pool is not None:
                                await pool.advance(run_learner)
                        if (collect_between_rounds and pending is None and round_index < rounds
                                and (pool is None or round_index % _PIPELINED_GC_INTERVAL == 0)):
                            gc.collect()
                        snapshot = await evaluate(snapshot)
                        if pool is not None and _evaluation_due(configuration, round_index):
                            actor.reset_metrics()
                            capture_since = perf_counter()
                except asyncio.CancelledError:
                    emit({"type": "rloo_stopping"})
                    if pending is not None:
                        pending.cancel()
                    if committing is not None:
                        # A learner thread can still mutate the optimizer after cancellation.
                        snapshot = await committing
                    # Cancellation can leave a serial capture executing on the device thread.
                    await seal_graphs()
                    await publish(snapshot, "interrupt")
                    raise
                finally:
                    if pending is not None:
                        pending.cancel()
                        await asyncio.gather(pending, return_exceptions=True)


def _length_buckets(
    groups: Sequence[Sequence[Rollout[RecipeStep]]], group_lags: Sequence[int],
) -> JSONObject:
    buckets: dict[str, list[tuple[int, int]]] = {"short": [], "medium": [], "long": []}
    for group, lag in zip(groups, group_lags, strict=False):
        for rollout in group:
            decs = len(rollout.steps)
            name = "short" if decs < 100 else "medium" if decs < 300 else "long"
            buckets[name].append((decs, lag))
    result: JSONObject = {}
    for name, entries in buckets.items():
        if entries:
            result[name] = {
                "count": len(entries),
                "mean_decisions": sum(d for d, _ in entries) / len(entries),
                "mean_lag": sum(lag for _, lag in entries) / len(entries),
                "max_lag": max(lag for _, lag in entries),
            }
    return result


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


def _round_objectives(
    collections: Sequence[RecipeGroupResult], plans: Sequence[tuple[Path, GrpoGroupPlan]], *,
    round_index: int, batching: JSONObject, emit: Emit, track_curriculum: bool,
) -> tuple[list[list[Rollout[RecipeStep]]], list[tuple[RecipeStep, ...]], list[str], JSONObject, list[CurriculumObservation]]:
    groups: list[list[Rollout[RecipeStep]]] = []
    auxiliary: list[tuple[RecipeStep, ...]] = []
    sources: list[str] = []
    all_scores: list[float] = []
    eligible_sds: list[float] = []
    observations: list[CurriculumObservation] = []
    floors = _FloorStats()
    by_opening: defaultdict[tuple[str, int], _OpeningOutcomes] = defaultdict(_OpeningOutcomes)
    planned_runs = wins = act1_boss_wins = 0
    for index, ((directory, plan), collection) in enumerate(zip(plans, collections, strict=True), 1):
        opening = by_opening[plan.start.character, plan.start.ascension]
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
                sources.append(episode.run_id)
            else:
                auxiliary.append(episode.steps)
        group_sd = pstdev(scores) if len(scores) > 1 else None
        planned_runs += len(collection.reports)
        wins += group_wins
        act1_boss_wins += group_act1_boss_wins
        opening.planned_runs += len(collection.reports)
        opening.valid_runs += len(scores)
        opening.wins += group_wins
        opening.act1_boss_wins += group_act1_boss_wins
        floors.merge(group_floors)
        opening.floors.merge(group_floors)
        all_scores.extend(scores)
        emit({
            "type": "rloo_group", "round": round_index, "group": index, "eligible": eligible,
            "path": str(directory), "game_seed": plan.start.seed, "batching": batching,
            "character": plan.start.character, "ascension": plan.start.ascension,
            "planned_runs": len(collection.reports), "valid_runs": len(scores), "wins": group_wins,
            "act1_boss_wins": group_act1_boss_wins, "mean_progress": sum(scores) / len(scores) if scores else None,
            "score_sd": group_sd, **group_floors.to_json(),
        })
        if eligible:
            assert group_sd is not None
            groups.append(group)
            eligible_sds.append(group_sd)
        if track_curriculum:
            observations.append(CurriculumObservation(
                RunTarget(plan.start.character, plan.start.ascension), group_wins, len(scores), group_floors.mean,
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
        "eligible_groups": len(groups), "min_valid_group_size": min(map(len, groups), default=None),
        "mean_within_group_score_sd": sum(eligible_sds) / len(eligible_sds) if eligible_sds else None,
    }
    return groups, auxiliary, sources, summary, observations


def _resume_curriculum(metadata: CheckpointMetadata, configuration: TrainingConfig) -> CurriculumState:
    if configuration.curriculum is None:
        return CurriculumState.initial(configuration)
    state = metadata.curriculum_state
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
    collector: RecipeCollector, concurrency: int | None = None,
) -> list[JSONObject]:
    settings = configuration.evaluation
    assert settings is not None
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
    actor.set_width(min(_target_batch_width(configuration.fields, rollout_concurrency), eval_concurrency))
    actor.set_producers(producers)
    credits = asyncio.Semaphore(eval_concurrency)

    def on_run_completed() -> None:
        nonlocal remaining, producers
        remaining -= 1
        if remaining < producers:
            producers = remaining
            actor.set_producers(producers)

    async with asyncio.TaskGroup() as tasks:
        running = [
            (index, tasks.create_task(_evaluate_panel(
                experiment, version, actor, vocabulary, configuration, emit, target, collector,
                rollout_concurrency=eval_concurrency, credits=credits, on_run_completed=on_run_completed,
            )))
            for index, target in pending
        ]
    for index, task in running:
        reports[index] = task.result()
    return [report for report in reports if report is not None]


async def _evaluate_panel(
    experiment: Path, version: _PolicyVersion, actor: RecipeActor, vocabulary: RecipeVocabulary,
    configuration: TrainingConfig, emit: Emit, target: RunTarget | None,
    collector: RecipeCollector, *,
    rollout_concurrency: int | None = None, credits: asyncio.Semaphore | None = None,
    on_run_completed: Callable[[], None] | None = None,
) -> JSONObject:
    settings = configuration.evaluation
    completed = version.completed_rounds
    assert settings is not None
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

    if on_run_completed is None:
        panel_concurrency = (
            integer(configuration.fields, "rolloutConcurrency")
            if rollout_concurrency is None else rollout_concurrency
        )
        remaining = attempts
        producers = min(panel_concurrency, remaining)
        actor.set_producers(producers)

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

    evaluation = await collector.collect_recipes(
        directory, seeds, vocabulary=vocabulary, decision_budget=integer(configuration.engine, "decisionBudget"),
        policy_id=version.policy_id, choose=actor, finish=actor.finish,
        policy_seed=integer(configuration.fields, "trainingSeed", minimum=0), on_run_finished=report_progress,
        target=target, rollout_concurrency=rollout_concurrency, credits=credits,
    )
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
