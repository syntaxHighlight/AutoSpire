"""Run online whole-run RLOO training and held-out evaluation."""

import asyncio
from collections import Counter, defaultdict
from collections.abc import Awaitable, Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AsyncExitStack
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from functools import partial
from math import isfinite
from pathlib import Path
from statistics import pstdev
from time import perf_counter
from typing import TYPE_CHECKING, cast
from uuid import uuid4

import mlx.core as mx
from mlx.optimizers import Optimizer
from mlx.utils import tree_flatten

from autospire.config import (
    ModelConfig,
    TrainingConfig,
    flag,
    integer,
    normalize_seed,
    read_config,
    real,
    string,
)
from autospire.engine import RunTarget
from autospire.engine.session import EngineOptions
from autospire.identity import canonical_json, content_id
from autospire.json_types import JSONObject, JSONValue, json_object, load_json
from autospire.mlx_model.inputs import EntityVocabulary
from autospire.mlx_model.recipe_policy import RecipePolicy
from autospire.mlx_model.recipe_runtime import RecipeActor, recipe_policy
from autospire.mlx_model.recipe_steps import RecipeStep
from autospire.recipes import RecipeVocabulary
from autospire.rng import EXACT_RNG_MODE, NATIVE_RNG_IMPLEMENTATION
from autospire.rollouts.qualification import GrpoGroupPlan
from autospire.rollouts.recipe_collection import RecipeEvaluation, RecipeGroupResult
from autospire.training import TRANSIENT_TRAINING_EVENT_TYPES
from autospire.training._support import (
    _MIB,
    Emit,
    _configure_memory,
    _optimizer,
    _training_optimizer_state,
    _write_json,
)
from autospire.training.checkpoint import (
    CheckpointMetadata,
    ExperimentLock,
    _sync_directory,
    load_latest_checkpoint,
    prune_checkpoints,
    save_checkpoint,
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
    train_rloo,
)

if TYPE_CHECKING:
    from autospire.rollouts.recipe_collection import RecipeCollector

_CHECKPOINT_INTERVAL_SECONDS = 600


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
    catalog_id: str


@dataclass(frozen=True, slots=True)
class _PolicySnapshot:
    version: _PolicyVersion
    weights: tuple[tuple[str, mx.array], ...]
    curriculum: CurriculumState


@dataclass(slots=True)
class _OnlineBatch:
    behavior: _PolicyVersion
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

    @property
    def capture_seconds(self) -> float:
        return self.ready - self.started


class _RolloutTuner:
    def __init__(self, maximum: int, fields: JSONObject) -> None:
        adaptive = fields.get("adaptiveRollout")
        self.candidates = [level for level in (2, 4, 8) if level < maximum] + [maximum] if adaptive else [maximum]
        self.index = 0
        self.highest = len(self.candidates) - 1
        self.rates: list[float] = []
        self.reference: float | None = None
        settings = json_object(adaptive, "adaptiveRollout") if adaptive else {}
        self.peak_budget = integer(settings, "peakMLXBudgetMiB") * _MIB if adaptive else 0
        self.wait_budget = real(settings, "queueWaitBudgetMilliseconds") if adaptive else 0

    @property
    def active(self) -> int:
        return self.candidates[self.index]

    def observe(self, manifest: JSONObject, batching: JSONObject, peak: int, *, qualified: bool) -> str | None:
        if not self.peak_budget:
            return None
        wait = real(batching, "mean_queue_wait_ms")
        over = "mlx_memory_budget" if peak > self.peak_budget else "policy_wait_budget" if wait > self.wait_budget else None
        if over:
            return self._reduce(over)
        if not qualified or manifest.get("cold_processes_ready") != 0:
            return None
        decisions = integer(manifest, "verified_training_eligible_decisions", minimum=0)
        wall = real(manifest, "wall_ms")
        if not decisions or not wall:
            return None
        self.rates.append(decisions * 1_000 / wall)
        if len(self.rates) < 2:
            return None
        rate = sum(self.rates) / len(self.rates)
        self.rates.clear()
        if self.reference is not None and rate <= self.reference:
            return self._reduce("no_sampling_throughput_gain")
        if self.index < self.highest:
            self.reference = rate
            self.index += 1
            return "try_higher_concurrency"
        return None

    def _reduce(self, reason: str) -> str | None:
        if self.index == 0:
            return None
        self.index -= 1
        self.highest = self.index
        self.rates.clear()
        self.reference = None
        return reason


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
    critic_enabled = model_config.critic is not None
    options = RLOOOptions.from_config(fields, critic_enabled=critic_enabled)
    memory_budget_mib = configuration.training_memory_budget_mib
    max_policy_lag = configuration.max_policy_lag
    optimizer_config = configuration.optimizer_configuration()
    scheduled = "learningRateSchedule" in optimizer_config
    optimizer_settings: JSONObject = {
        event: optimizer_config[key] for key, event in LEARNING_RATE_SCHEDULE_FIELDS if key in optimizer_config
    }
    if options.max_grad_norm is not None:
        optimizer_settings["max_grad_norm"] = options.max_grad_norm
    experiment_id = configuration.experiment_id(model_config)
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
    curriculum_enabled = configuration.curriculum is not None
    scheduled_openings = curriculum_enabled or configuration.rollout_characters != (engine_character,)
    tuner = _RolloutTuner(concurrency, fields)
    store = CheckpointStore(checkpoint_store, experiment, fields) if checkpoint_store is not None else None
    _configure_memory(configuration)

    notify = emit
    with (
        ExperimentLock(experiment),
        (experiment / "events.jsonl").open("ab", buffering=0) as events,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="autospire-learner") as learner,
    ):
        def emit(event: JSONValue) -> None:
            if isinstance(event, dict) and event.get("type") not in TRANSIENT_TRAINING_EVENT_TYPES:
                event = {**event, "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds")}
                events.write(canonical_json(event) + b"\n")
            notify(event)

        async def run_learner[Result](work: Callable[[], Result]) -> Result:
            return await asyncio.get_running_loop().run_in_executor(learner, work)

        checkpoint = await run_learner(partial(
            load_latest_checkpoint,
            checkpoints, experiment_id=experiment_id, model_configuration=model_configuration,
            optimizer_configuration=optimizer_config,
        ))
        if checkpoint is None and any(evidence.glob("attempt-*")):
            raise ValueError(f"Rollout attempts exist without a published checkpoint in {experiment}")
        pending_checkpoint = checkpoint.metadata if checkpoint is not None else None
        if store is not None:
            await run_learner(partial(store.check_local, pending_checkpoint, experiment_id))

        engine = EngineOptions.from_config(configuration.engine, command_timing=debug_validation)
        async with RecipeCollector(engine, concurrency=concurrency, critic_inputs=critic_enabled) as collector:
            catalog = await collector.load_catalog()
            entities = EntityVocabulary.from_catalog(catalog.record, catalog.id)
            vocabulary = RecipeVocabulary.from_entities(entities, catalog.canonical_card_parameters)
            checkpoint_vocabulary = {**entities.to_json(), "recipeVocabularyID": vocabulary.message.vocabulary_id}
            critic_move_count = 0
            critic_settings: JSONObject = {}
            if critic_enabled:
                move_id, critic_move_count = await collector.bind_critic_vocabulary(vocabulary)
                checkpoint_vocabulary.update({"criticMoveVocabularyID": move_id, "criticMoveCount": critic_move_count})
                critic_settings = {
                    "critic_move_vocabulary_id": move_id, "critic_move_count": critic_move_count,
                    "critic_bins": model_config.critic.bins,
                    "critic_value_weight": options.critic_value_weight, "critic_credit_weight": options.critic_credit_weight,
                    "combat_lambda": options.combat_lambda, "between_combat_lambda": options.between_combat_lambda,
                    "critic_warmup_rounds": options.critic_warmup_rounds,
                    "critic_value_reduction": options.critic_value_reduction,
                    "combat_credit_weight": options.critic_credit_weights[0],
                    "between_combat_credit_weight": options.critic_credit_weights[1],
                }
            if checkpoint is not None and (
                checkpoint.metadata.catalog_id != catalog.id or checkpoint.metadata.vocabulary != checkpoint_vocabulary
            ):
                raise ValueError("Restored checkpoint disagrees with the bound recipe or critic vocabulary")

            def make_model() -> RecipePolicy:
                # Each owner starts construction with a local key graph. Sampling has per-slot keys.
                mx.random.seed(training_seed)
                return recipe_policy(vocabulary.table_size, model_config, critic_move_count=critic_move_count)

            def freeze_weights() -> tuple[tuple[str, mx.array], ...]:
                # Optimizer publication replaces leaves. The actor only reads these materialized arrays.
                return tuple(tree_flatten(model.parameters()))

            def policy_id(optimizer_updates: int) -> str:
                return content_id("online-policy-v1", {"session": learner_session, "optimizer_updates": optimizer_updates})

            def initialize() -> tuple[_PolicyVersion, tuple[tuple[str, mx.array], ...]]:
                nonlocal model, optimizer
                model = make_model()
                if checkpoint is None:
                    optimizer = make_optimizer(model, optimizer_config)
                    mx.eval(model.parameters())
                    return _PolicyVersion(0, 0, policy_id(0), catalog.id), freeze_weights()
                metadata = checkpoint.metadata
                model.load_weights(list(checkpoint.weights.items()), strict=True)
                optimizer = _optimizer(model, metadata, checkpoint.optimizer_state)
                mx.eval(model.parameters(), optimizer.state)
                return _PolicyVersion(
                    metadata.completed_rounds, metadata.optimizer_updates, metadata.online_policy_id or metadata.policy_id,
                    catalog.id,
                ), tuple(checkpoint.weights.items())

            model: RecipePolicy
            optimizer: Optimizer
            version, weights = await run_learner(initialize)
            curriculum, evaluated_round = (
                (CurriculumState.initial(configuration), 0) if checkpoint is None
                else _resume_curriculum(experiment, checkpoint.metadata, configuration)
            )
            snapshot = _PolicySnapshot(version, weights, curriculum)
            last_saved_round = -1 if checkpoint is None else version.completed_rounds
            last_saved_at = perf_counter()
            del weights
            if checkpoint is not None:
                await run_learner(partial(prune_checkpoints, checkpoint.metadata))
            checkpoint = None

            def save(current: _PolicySnapshot) -> CheckpointMetadata:
                state = _training_optimizer_state(model, optimizer)
                saved = save_checkpoint(
                    checkpoints, current.version.completed_rounds,
                    experiment_id=experiment_id, model_configuration=model_configuration,
                    vocabulary=checkpoint_vocabulary, catalog_id=catalog.id, optimizer_configuration=optimizer_config,
                    weights=dict(current.weights), optimizer_state=state, optimizer_updates=current.version.optimizer_updates,
                    curriculum_state=current.curriculum.to_json() if curriculum_enabled else None,
                    online_policy_id=current.version.policy_id,
                )
                prune_checkpoints(saved)
                return saved

            async def publish(current: _PolicySnapshot, reason: str) -> tuple[Path | None, float]:
                nonlocal last_saved_round, last_saved_at, pending_checkpoint
                if current.version.completed_rounds == last_saved_round:
                    return None, 0.0
                saving = perf_counter()
                saved = await run_learner(partial(save, current))
                pending_checkpoint = saved
                last_saved_round = saved.completed_rounds
                last_saved_at = perf_counter()
                seconds = last_saved_at - saving
                emit({
                    "type": "rloo_checkpoint_saved", "round": saved.completed_rounds, "reason": reason,
                    "checkpoint": str(saved.directory), "policy_id": current.version.policy_id,
                    "checkpoint_wall_seconds": seconds,
                })
                return saved.directory, seconds

            async def sync_checkpoint() -> None:
                nonlocal pending_checkpoint
                if store is None or pending_checkpoint is None:
                    return
                saved = pending_checkpoint
                syncing = perf_counter()
                if await run_learner(partial(store.sync, saved)):
                    emit({
                        "type": "rloo_checkpoint_synced", "round": saved.completed_rounds,
                        "checkpoint_store": str(store.directory),
                        "checkpoint_store_wall_seconds": perf_counter() - syncing,
                    })
                pending_checkpoint = None

            if last_saved_round < 0:
                await publish(snapshot, "initial")
                await sync_checkpoint()

            target_width = _target_batch_width(fields, concurrency)
            async with RecipeActor(
                make_model, width=min(target_width, tuner.active),
                wait_seconds=integer(fields, "rolloutBatchWaitMilliseconds", 2, minimum=0) / 1000,
                work_limit=integer(fields, "rolloutBatchWorkLimit", 65_536),
            ) as actor:
                emit({
                    "type": "rloo_started", "experiment_id": experiment_id, "policy_id": version.policy_id,
                    "experiment_dir": str(experiment.resolve()), "rounds": rounds,
                    "groups_per_round": groups_per_round, "group_size": group_size, "training_seed": str(training_seed),
                    "learning_rate": real(fields, "learningRate"), "character": engine_character,
                    "ascension": configuration.engine.get("ascension"),
                    "rng_mode": string(configuration.engine, "rngMode"), "rng_implementation": NATIVE_RNG_IMPLEMENTATION,
                    "catalog_id": catalog.id, "completed_rounds": version.completed_rounds,
                    "precision": model_config.precision, "history_architecture": "mingru",
                    **({"rollout_characters": list(configuration.rollout_characters)} if scheduled_openings else {}),
                    "model_configuration": model_configuration,
                    "optimizer": optimizer_config["kind"], "rollout_concurrency": tuner.active,
                    "scene_execution": "compiled", "training_scene_execution": "joint_autodiff",
                    "host_preparation_backend": "recipe",
                    "training_memory_budget_mib": memory_budget_mib,
                    "max_policy_lag": max_policy_lag, "optimizer_updates": version.optimizer_updates,
                    "parameter_count": sum(value.size for _, value in snapshot.weights),
                    "elapsed_seconds": perf_counter() - started,
                    "policy_reduction": options.policy_reduction,
                    "update_epochs": options.update_epochs,
                    "combat_entropy_weight": options.combat_entropy_weight,
                    "between_combat_entropy_weight": options.between_combat_entropy_weight,
                    **({"ppo_clip_epsilon": options.ppo_clip_epsilon} if options.ppo_clip_epsilon is not None else {}),
                    **({"advantage_norm_floor": options.advantage_norm_floor}
                       if options.advantage_norm_floor is not None else {}),
                    **({"logit_softcap": model_config.logit_softcap} if model_config.logit_softcap is not None else {}),
                    **optimizer_settings,
                    **critic_settings,
                })
                actor_policy_id: str | None = None

                async def install(behavior: _PolicySnapshot) -> None:
                    nonlocal actor_policy_id
                    if actor_policy_id != behavior.version.policy_id:
                        await actor.run(partial(actor.model.load_weights, list(behavior.weights), strict=False))
                        actor_policy_id = behavior.version.policy_id

                async def evaluate(current: _PolicySnapshot) -> None:
                    nonlocal curriculum, evaluated_round
                    completed = current.version.completed_rounds
                    if not _evaluation_due(configuration, completed) or completed == evaluated_round:
                        return
                    await install(current)
                    eval_concurrency = tuner.active
                    if not scheduled_openings:
                        await _evaluate_recipes(
                            experiment, current.version, actor, vocabulary, configuration, emit,
                            collector=collector, concurrency=eval_concurrency,
                        )
                        return

                    targets = curriculum.evaluation_targets()
                    reports = await _evaluate_recipes(
                        experiment, current.version, actor, vocabulary, configuration, emit,
                        targets=targets, collector=collector, concurrency=eval_concurrency,
                    )
                    if not curriculum_enabled:
                        return
                    results: dict[str, tuple[int, int, int]] = {}
                    for target, report in zip(targets, reports, strict=True):
                        results[target.character] = (
                            integer(report, "wins", minimum=0), integer(report, "verified_terminal_runs", minimum=0),
                            integer(report, "attempts"),
                        )
                    curriculum = curriculum.advance(results)
                    evaluated_round = completed
                    for before, after in zip(targets, curriculum.evaluation_targets(), strict=True):
                        if before.ascension != after.ascension:
                            wins, _, attempts = results[before.character]
                            emit({
                                "type": "rloo_curriculum_promoted", "round": completed, "character": before.character,
                                "policy_id": current.version.policy_id,
                                "previous_ascension": before.ascension, "ascension": after.ascension,
                                "wins": wins, "attempts": attempts,
                            })

                process_peak = mx.get_peak_memory()
                capture_peak_before_commit = 0

                async def capture(round_index: int, behavior: _PolicySnapshot) -> _OnlineBatch:
                    nonlocal capture_peak_before_commit
                    capture_peak_before_commit = 0
                    capture_start = perf_counter()
                    await install(behavior)
                    actor.reset_metrics()
                    actor.set_width(min(target_width, tuner.active))
                    behavior_id = behavior.version.policy_id
                    attempt = _attempt_directory(evidence, round_index, behavior.version)
                    emit({"type": "rloo_round_started", "round": round_index, "planned_runs": planned_runs})
                    round_plans = []
                    targets = (curriculum.targets(round_index, groups_per_round)
                               if scheduled_openings else (None,) * groups_per_round)
                    for group_index, target in enumerate(targets, 1):
                        plan = await collector.prepare_grpo(
                            f"GRP-{training_seed:X}-{round_index}-{group_index}", group_size,
                            policy_id=behavior_id, policy_seed=training_seed,
                            **({"target": target} if target is not None else {}),
                        )
                        round_plans.append((attempt / f"group-{group_index}", plan))
                    collections = await collector.collect_recipe_round(
                        round_plans, vocabulary=vocabulary,
                        decision_budget=integer(configuration.engine, "decisionBudget"), policy_id=behavior_id,
                        choose=actor, finish=actor.finish, rollout_concurrency=tuner.active,
                        on_producer_count=actor.set_producers, debug_validation=debug_validation,
                        on_slot_finished=lambda completed, round_index=round_index: emit({
                            "type": "rloo_rollout_progress", "round": round_index,
                            "completed_runs": completed, "planned_runs": planned_runs,
                        }),
                    )
                    batch_stats = actor.metrics()
                    capture_compile = await actor.run(actor.model.scene_compile_metrics)
                    capture_peak = max(capture_peak_before_commit, mx.get_peak_memory())
                    groups, auxiliary, sources, summary, observations = _round_objectives(
                        collections, round_plans,
                        round_index=round_index, batching=batch_stats, emit=emit, track_curriculum=curriculum_enabled,
                    )

                    previous = tuner.active
                    tuning = tuner.observe({
                        "cold_processes_ready": sum(integer(collection.manifest, "cold_processes_ready", 0, minimum=0)
                                                    for collection in collections),
                        "verified_training_eligible_decisions": sum(len(rollout.steps) for group in groups for rollout in group),
                        "wall_ms": (perf_counter() - capture_start) * 1000,
                    }, batch_stats, capture_peak, qualified=bool(groups))
                    if tuning:
                        emit({
                            "type": "rloo_rollout_concurrency_changed", "round": round_index,
                            "previous": previous, "next": tuner.active, "reason": tuning,
                        })
                    return _OnlineBatch(
                        behavior.version, attempt, capture_start, perf_counter(), capture_peak,
                        groups, auxiliary, sources, summary, batch_stats, capture_compile, observations,
                    )

                pending: asyncio.Task[_OnlineBatch] | None = None
                last_commit = perf_counter()
                previous_update = (last_commit, last_commit)
                mx.reset_peak_memory()

                async def commit(round_index: int, batch: _OnlineBatch) -> _PolicySnapshot:
                    nonlocal pending, last_commit, previous_update, process_peak, capture_peak_before_commit
                    nonlocal curriculum
                    current = snapshot.version
                    policy_lag = current.optimizer_updates - batch.behavior.optimizer_updates
                    if not 0 <= policy_lag <= max_policy_lag:
                        raise ValueError(f"Round {round_index} behavior lag {policy_lag} exceeds the configured bound")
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
                    if max_policy_lag > 0 and round_index < rounds and not _evaluation_due(configuration, round_index):
                        pending = asyncio.create_task(capture(round_index + 1, snapshot))

                    def learn() -> tuple[RLOOMetrics, float, float, JSONObject, JSONObject, tuple[tuple[str, mx.array], ...]]:
                        update_start = perf_counter()
                        metrics = train_rloo(
                            model, optimizer, groups, options=round_options, auxiliary=auxiliary,
                            debug_validation=debug_validation, training_memory_budget_bytes=memory_budget_mib * _MIB,
                            profile_device_memory=flag(fields, "profileDeviceMemory"), stale_behavior=policy_lag > 0,
                            shared_peak_window=max_policy_lag > 0,
                        )
                        update_end = perf_counter()
                        rates = optimizer_learning_rates(optimizer) if scheduled and metrics.did_update else {}
                        weights = freeze_weights() if metrics.did_update else snapshot.weights
                        return metrics, update_start, update_end, model.scene_compile_metrics(), rates, weights

                    try:
                        metrics, update_start, update_end, update_compile, rates, weights = await run_learner(learn)
                    except RLOOBehaviorAuditError as error:
                        _write_json(batch.attempt / "behavior-audit.json", {
                            "round": round_index, "policy_id": batch.behavior.policy_id, "episode_index": error.episode_index,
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
                        "gradient_norm": metrics.gradient_norm, "clip_scale": metrics.gradient_clip_scale,
                    })
                    summary.update(rates)
                    if critic_enabled:
                        summary.update({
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
                    profile = metrics.device_profile
                    metrics_path = batch.attempt / "metrics.json"
                    _write_json(metrics_path, {
                        "round": round_index, "behaviorPolicyID": batch.behavior.policy_id, "eligibleGroups": len(groups),
                        "behaviorOptimizerUpdates": batch.behavior.optimizer_updates,
                        "learnerOptimizerUpdatesBefore": current.optimizer_updates, "policyLag": policy_lag,
                        "captureAndQualificationWallSeconds": batch.capture_seconds, "updateWallSeconds": update_seconds,
                        "captureUpdateOverlapSeconds": overlap,
                        "onlineRecipeBatching": batch.batching, "trainingMemoryBudgetMiB": memory_budget_mib,
                        "sceneCompileAfterCapture": batch.scene_compile, "sceneCompile": batch.scene_compile,
                        "learnerSceneCompile": update_compile,
                        "metrics": [metrics.to_json()],
                        "deviceProfiles": [profile.to_json()] if profile is not None else [],
                        "summary": summary,
                    })
                    updates = current.optimizer_updates + int(metrics.did_update)
                    updated = _PolicySnapshot(
                        _PolicyVersion(round_index, updates, policy_id(updates) if metrics.did_update else current.policy_id,
                                       catalog.id),
                        weights, curriculum,
                    )
                    saved, checkpoint_seconds = None, 0.0
                    if round_index == rounds:
                        saved, checkpoint_seconds = await publish(updated, "final")
                    elif perf_counter() - last_saved_at >= _CHECKPOINT_INTERVAL_SECONDS:
                        saved, checkpoint_seconds = await publish(updated, "periodic")
                    decisions = metrics.policy_objective_decision_count if metrics.did_update else 0
                    committed = perf_counter()
                    elapsed = committed - batch.started
                    interval = committed - last_commit
                    last_commit = committed
                    update_peak = profile.peak_active_bytes if profile is not None else 0
                    round_peak = max(update_peak, mx.get_peak_memory())
                    if max_policy_lag == 0:
                        round_peak = max(batch.peak, round_peak)
                    process_peak = max(process_peak, round_peak)
                    # Keep the process-wide peak visible to a capture spanning this reset.
                    if pending is not None and not pending.done():
                        capture_peak_before_commit = round_peak
                    mx.reset_peak_memory()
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
                        "mlx_active_bytes": mx.get_active_memory(), "mlx_cache_bytes": mx.get_cache_memory(),
                        "metrics": str(metrics_path), "summary": summary,
                        **({"device_phase_seconds": {**profile.phases}} if profile is not None else {}),
                    })
                    return updated

                committing: asyncio.Task[_PolicySnapshot] | None = None
                try:
                    await evaluate(snapshot)
                    await sync_checkpoint()
                    last_commit = perf_counter()
                    previous_update = (last_commit, last_commit)
                    for round_index in range(version.completed_rounds + 1, rounds + 1):
                        if pending is None:
                            if not max_policy_lag:
                                mx.reset_peak_memory()
                            batch = await capture(round_index, snapshot)
                        else:
                            batch = await pending
                            pending = None
                        committing = asyncio.create_task(commit(round_index, batch))
                        snapshot = await asyncio.shield(committing)
                        committing = None
                        del batch
                        await evaluate(snapshot)
                        await sync_checkpoint()
                except asyncio.CancelledError:
                    emit({"type": "rloo_stopping"})
                    if pending is not None:
                        pending.cancel()
                    if committing is not None:
                        # A learner thread can still mutate the optimizer after cancellation.
                        snapshot = await committing
                    await publish(snapshot, "interrupt")
                    await sync_checkpoint()
                    raise
                finally:
                    if pending is not None:
                        pending.cancel()
                        await asyncio.gather(pending, return_exceptions=True)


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


def _curriculum_record(experiment: Path, completed_rounds: int) -> Path:
    return experiment / "evaluation" / f"curriculum-round-{completed_rounds}.json"


def _curriculum_checkpoint(metadata: CheckpointMetadata) -> JSONObject:
    return {
        "round": metadata.completed_rounds, "experiment_id": metadata.experiment_id,
        "policy_id": metadata.policy_id, "optimizer_id": metadata.optimizer_id,
    }


def _resume_curriculum(
    experiment: Path, metadata: CheckpointMetadata, configuration: TrainingConfig,
) -> tuple[CurriculumState, int]:
    if configuration.curriculum is None:
        return CurriculumState.initial(configuration), 0
    state = metadata.curriculum_state
    if state is None:
        raise ValueError(f"Checkpoint is missing curriculum sampling state: {metadata.directory}")
    completed = metadata.completed_rounds
    path = _curriculum_record(experiment, completed)
    if metadata.online_policy_id is not None or not _evaluation_due(configuration, completed) or not path.exists():
        return CurriculumState.from_json(configuration, state), 0

    saved = json_object(load_json(path.read_bytes()), str(path))
    if any(saved.get(key) != value for key, value in _curriculum_checkpoint(metadata).items()):
        raise ValueError(f"Curriculum record disagrees with the evaluated checkpoint: {path}")
    progress = json_object(saved.get("progress"), f"{path} progress")
    return CurriculumState.from_json(configuration, {**state, "progress": progress}), completed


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
    collector: RecipeCollector | None = None, concurrency: int | None = None,
) -> list[JSONObject]:
    from autospire.rollouts.recipe_collection import RecipeCollector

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
    eval_concurrency = rollout_concurrency if concurrency is None else concurrency
    reuse_collector = collector is not None and collector.options.rng_mode == EXACT_RNG_MODE
    if reuse_collector:
        assert collector is not None
        eval_concurrency = min(eval_concurrency, collector.concurrency)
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

    async with AsyncExitStack() as stack:
        active_collector: RecipeCollector | None = collector if reuse_collector else None
        collector_lock = asyncio.Lock()
        catalog_checked = False

        async def open_collector() -> RecipeCollector:
            nonlocal active_collector, catalog_checked
            async with collector_lock:
                if active_collector is None:
                    engine = replace(EngineOptions.from_config(configuration.engine), rng_mode=EXACT_RNG_MODE)
                    active_collector = await stack.enter_async_context(
                        RecipeCollector(engine, concurrency=eval_concurrency),
                    )
                if not catalog_checked:
                    if (await active_collector.load_catalog()).id != version.catalog_id:
                        raise ValueError("Evaluation catalog disagrees with the checkpoint")
                    catalog_checked = True
                return active_collector

        async with asyncio.TaskGroup() as tasks:
            running = [
                (index, tasks.create_task(_evaluate_panel(
                    experiment, version, actor, vocabulary, configuration, emit, target, open_collector,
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
    open_collector: Callable[[], Awaitable[RecipeCollector]], *,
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

    collector = await open_collector()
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
