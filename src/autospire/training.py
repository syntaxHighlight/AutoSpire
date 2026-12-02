"""Fixed trajectory diagnostics and online whole-run RLOO."""

import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from math import isfinite
from pathlib import Path
from statistics import pstdev
from time import perf_counter
from typing import cast

import mlx.core as mx
from mlx import nn
from mlx.optimizers import Optimizer
from mlx.utils import tree_flatten, tree_unflatten

from autospire.checkpoint import (
    CheckpointMetadata,
    ExperimentLock,
    LoadedCheckpoint,
    load_checkpoint,
    load_latest_checkpoint,
    save_checkpoint,
)
from autospire.config import (
    DEFAULT_TRAINING_MEMORY_BUDGET_MIB,
    ModelConfig,
    TrainingConfig,
    flag,
    integer,
    normalize_seed,
    read_config,
    real,
    string,
)
from autospire.engine import EngineOptions
from autospire.identity import canonical_json, is_content_id
from autospire.json_types import JSONObject, JSONValue, json_object, load_json
from autospire.mlx_model.inputs import EntityVocabulary
from autospire.mlx_model.recipe_runtime import RecipeActor, recipe_policy
from autospire.mlx_model.recipe_steps import RecipeStep
from autospire.optimizing import (
    LEARNING_RATE_SCHEDULE_FIELDS,
    adam_comparison_configuration,
    make_optimizer,
    muon_parameter_names,
    optimizer_learning_rates,
)
from autospire.qualification import GrpoGroupPlan
from autospire.recipe_collection import RecipeGroupResult
from autospire.recipes import RecipeVocabulary
from autospire.rloo import (
    RLOOBehaviorAuditError,
    RLOOOptions,
    Rollout,
    train_rloo,
)
from autospire.rng import EXACT_RNG_MODE, NATIVE_RNG_IMPLEMENTATION

_MIB = 1024 * 1024
type Emit = Callable[[JSONValue], None]


def _write_json(path: Path, value: JSONValue) -> None:
    data = canonical_json(value) + b"\n"
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.") as stream:
        stream.write(data)
        stream.flush()
        os.link(stream.name, path)


def _new_directory(parent: Path, name: str) -> Path:
    candidate = parent / name
    serial = 2
    while candidate.exists():
        candidate = parent / f"{name}-capture-{serial}"
        serial += 1
    return candidate


def _attempt_directory(parent: Path, round_index: int, policy_id: str) -> Path:
    parent.mkdir(exist_ok=True)
    existing = [
        int(path.name[8:]) for path in parent.iterdir()
        if path.name.startswith("attempt-") and path.name[8:].isascii() and path.name[8:].isdigit()
    ]
    result = parent / f"attempt-{max(existing, default=0) + 1}"
    result.mkdir()
    _write_json(result / "attempt.json", {"round": round_index, "behavior_policy_id": policy_id})
    return result


def _engine(configuration: TrainingConfig, *, command_timing: bool = False) -> EngineOptions:
    engine = configuration.engine
    return EngineOptions(
        fork=Path(string(engine, "fork")), dotnet=Path(string(engine, "dotnet")),
        character=string(engine, "character"), act_pool=string(engine, "actPool"), locale=string(engine, "locale"),
        ascension=integer(engine, "ascension", minimum=0) if engine.get("ascension") is not None else None,
        timeout=real(engine, "timeoutSeconds"),
        rng_mode=string(engine, "rngMode"),
        command_timing=command_timing,
    )


def _optimizer(model: nn.Module, metadata: CheckpointMetadata, state: dict[str, mx.array]) -> Optimizer:
    optimizer = make_optimizer(model, metadata.optimizer_configuration)
    optimizer.state = tree_unflatten(list(state.items()))
    return optimizer


def _configure_memory(configuration: TrainingConfig) -> None:
    fields = configuration.fields
    if fields.get("mlxCacheLimitMiB") is not None:
        mx.set_cache_limit(integer(fields, "mlxCacheLimitMiB", minimum=0) * _MIB)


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
) -> None:
    from autospire.recipe_collection import RecipeCollector

    model_config = ModelConfig.from_json(read_config(model_path))
    configuration = TrainingConfig.from_json(read_config(training_path))
    fields = configuration.fields
    critic_enabled = model_config.critic is not None
    options = RLOOOptions.from_config(fields, critic_enabled=critic_enabled)
    memory_budget_mib = configuration.training_memory_budget_mib
    optimizer_config = configuration.optimizer_configuration()
    scheduled = "learningRateSchedule" in optimizer_config
    optimizer_settings: JSONObject = {
        event: optimizer_config[key] for key, event in LEARNING_RATE_SCHEDULE_FIELDS if key in optimizer_config
    }
    if options.max_grad_norm is not None:
        optimizer_settings["max_grad_norm"] = options.max_grad_norm
    if scheduled and optimizer_config["kind"] == "muon":
        optimizer_settings["muon_learning_rate"] = optimizer_config["learningRate"]
    experiment_id = configuration.experiment_id(model_config)
    checkpoints = experiment / "checkpoints"
    evidence = experiment / "rollouts"
    started = perf_counter()
    concurrency = integer(fields, "rolloutConcurrency")
    rounds = integer(fields, "rounds")
    training_seed = integer(fields, "trainingSeed", minimum=0)
    groups_per_round = integer(fields, "groupsPerRound")
    group_size = integer(fields, "groupSize", minimum=2)
    planned_runs = groups_per_round * group_size
    tuner = _RolloutTuner(concurrency, fields)
    _configure_memory(configuration)

    notify = emit
    with ExperimentLock(experiment), (experiment / "events.jsonl").open("ab", buffering=0) as events:
        def emit(event: JSONValue) -> None:
            if isinstance(event, dict) and event.get("type") != "rloo_rollout_progress":
                event = {**event, "timestamp": datetime.now(UTC).isoformat(timespec="milliseconds")}
                events.write(canonical_json(event) + b"\n")
            notify(event)

        checkpoint = load_latest_checkpoint(
            checkpoints, experiment_id=experiment_id, model_configuration=model_config.to_json(),
            optimizer_configuration=optimizer_config,
        )
        if checkpoint is None and any(evidence.glob("attempt-*")):
            raise ValueError(f"Rollout attempts exist without a published checkpoint in {experiment}")

        async with RecipeCollector(_engine(configuration, command_timing=debug_validation),
                                   concurrency=concurrency, critic_inputs=critic_enabled) as collector:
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

            def save(completed_rounds: int) -> CheckpointMetadata:
                mx.eval(model.parameters(), optimizer.state)
                return save_checkpoint(
                    checkpoints, completed_rounds, experiment_id=experiment_id, model_configuration=model_config.to_json(),
                    vocabulary=checkpoint_vocabulary, catalog_id=catalog.id, optimizer_configuration=optimizer_config,
                    weights=dict(tree_flatten(model.parameters())), optimizer_state=dict(tree_flatten(optimizer.state)),
                )

            mx.random.seed(training_seed)
            model = recipe_policy(vocabulary.table_size, model_config, critic_move_count=critic_move_count)
            if checkpoint is None:
                optimizer = make_optimizer(model, optimizer_config)
                metadata = save(0)
            else:
                metadata = checkpoint.metadata
                model.load_weights(list(checkpoint.weights.items()), strict=True)
                optimizer = _optimizer(model, metadata, checkpoint.optimizer_state)
                mx.eval(model.parameters(), optimizer.state)

            target_width = min(integer(fields, "rolloutBatchSize", concurrency),
                               integer(fields, "onlineMaximumInFlight", concurrency))
            async with RecipeActor(
                model, width=min(target_width, tuner.active),
                wait_seconds=integer(fields, "rolloutBatchWaitMilliseconds", 2, minimum=0) / 1000,
                work_limit=integer(fields, "rolloutBatchWorkLimit", 65_536),
            ) as actor:
                emit({
                    "type": "rloo_started", "experiment_id": experiment_id, "policy_id": metadata.policy_id,
                    "experiment_dir": str(experiment.resolve()), "rounds": rounds,
                    "groups_per_round": groups_per_round, "group_size": group_size, "training_seed": str(training_seed),
                    "learning_rate": real(fields, "learningRate"), "character": string(configuration.engine, "character"),
                    "ascension": configuration.engine.get("ascension"),
                    "rng_mode": string(configuration.engine, "rngMode"), "rng_implementation": NATIVE_RNG_IMPLEMENTATION,
                    "catalog_id": catalog.id, "completed_rounds": metadata.completed_rounds,
                    "precision": model_config.precision, "history_architecture": "mingru",
                    "optimizer": optimizer_config["kind"], "rollout_concurrency": tuner.active,
                    "scene_execution": "compiled", "training_scene_execution": "joint_autodiff",
                    "host_preparation_backend": "recipe",
                    "training_memory_budget_mib": memory_budget_mib,
                    "parameter_count": sum(value.size for _, value in tree_flatten(model.parameters())),
                    "elapsed_seconds": perf_counter() - started,
                    **optimizer_settings,
                    **critic_settings,
                })
                await _evaluate_recipes(experiment, metadata, actor, vocabulary, configuration, emit)
                process_peak = mx.get_peak_memory()
                for round_index in range(metadata.completed_rounds + 1, rounds + 1):
                    round_start = perf_counter()
                    mx.reset_peak_memory()
                    actor.reset_metrics()
                    actor.set_width(min(target_width, tuner.active))
                    behavior_id = metadata.policy_id
                    attempt = _attempt_directory(evidence, round_index, behavior_id)
                    emit({"type": "rloo_round_started", "round": round_index, "planned_runs": planned_runs})
                    round_plans = []
                    for group_index in range(1, groups_per_round + 1):
                        plan = await collector.prepare_grpo(
                            f"GRP-{training_seed:X}-{round_index}-{group_index}", group_size,
                            policy_id=behavior_id, policy_seed=training_seed,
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
                    capture_seconds = perf_counter() - round_start
                    batch_stats = actor.metrics()
                    capture_compile = model.scene_compile_metrics()
                    capture_peak = mx.get_peak_memory()
                    update_start = perf_counter()
                    groups, auxiliary, sources, summary = _round_objectives(
                        collections, round_plans,
                        round_index=round_index, batching=batch_stats, emit=emit,
                    )

                    previous = tuner.active
                    tuning = tuner.observe({
                        "cold_processes_ready": sum(integer(collection.manifest, "cold_processes_ready", 0, minimum=0)
                                                    for collection in collections),
                        "verified_training_eligible_decisions": sum(len(rollout.steps) for group in groups for rollout in group),
                        "wall_ms": capture_seconds * 1000,
                    }, batch_stats, capture_peak, qualified=bool(groups))
                    if tuning:
                        emit({
                            "type": "rloo_rollout_concurrency_changed", "round": round_index,
                            "previous": previous, "next": tuner.active, "reason": tuning,
                        })

                    round_options = options.for_round(round_index)
                    if not groups and (not round_options.difference_weight or not any(
                        step.targets for steps in auxiliary for step in steps
                    )):
                        raise ValueError("No eligible RLOO group or usable successor targets")

                    emit({"type": "rloo_update_started", "round": round_index,
                          "valid_runs": summary["valid_runs"], "mean_progress": summary["mean_progress"]})
                    try:
                        metrics = await actor.run(partial(
                            train_rloo, model, optimizer, groups, options=round_options, auxiliary=auxiliary,
                            debug_validation=debug_validation, training_memory_budget_bytes=memory_budget_mib * _MIB,
                            profile_device_memory=flag(fields, "profileDeviceMemory"),
                        ))
                    except RLOOBehaviorAuditError as error:
                        _write_json(attempt / "behavior-audit.json", {
                            "round": round_index, "policy_id": behavior_id, "episode_index": error.episode_index,
                            "run_id": sources[error.episode_index], "settled_step": error.position,
                            "choice_index": error.choice_index,
                            "absolute_logp_error": error.error if isfinite(error.error) else None,
                            "tolerance": error.tolerance, "batch_context": error.batch_context,
                        })
                        raise
                    update_seconds = perf_counter() - update_start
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
                        "gradient_norm": metrics.gradient_norm, "clip_scale": metrics.gradient_clip_scale,
                    })
                    if scheduled and metrics.did_update:
                        summary.update(optimizer_learning_rates(optimizer))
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
                    _write_json(attempt / "metrics.json", {
                        "round": round_index, "behaviorPolicyID": behavior_id, "eligibleGroups": len(groups),
                        "captureAndQualificationWallSeconds": capture_seconds, "updateWallSeconds": update_seconds,
                        "onlineRecipeBatching": batch_stats, "trainingMemoryBudgetMiB": memory_budget_mib,
                        "sceneCompileAfterCapture": capture_compile, "sceneCompile": model.scene_compile_metrics(),
                        "metrics": [metrics.to_json()],
                        "deviceProfiles": [profile.to_json()] if profile is not None else [],
                        "summary": summary,
                    })
                    saving = perf_counter()
                    metadata = await actor.run(partial(save, round_index))
                    decisions = metrics.policy_objective_decision_count if metrics.did_update else 0
                    elapsed = perf_counter() - round_start
                    update_peak = profile.peak_active_bytes if profile is not None else 0
                    round_peak = max(capture_peak, update_peak, mx.get_peak_memory())
                    process_peak = max(process_peak, round_peak)
                    emit({
                        "type": "rloo_round_committed", "round": round_index, "checkpoint": str(metadata.directory),
                        "policy_id": metadata.policy_id, "eligible_groups": len(groups),
                        "committed_policy_decisions": decisions, "committed_policy_decisions_per_second": decisions / elapsed,
                        "round_wall_seconds": elapsed, "checkpoint_wall_seconds": perf_counter() - saving,
                        "elapsed_seconds": perf_counter() - started, "round_peak_mlx_active_bytes": round_peak,
                        "peak_mlx_active_bytes": process_peak,
                        "mlx_active_bytes": mx.get_active_memory(), "mlx_cache_bytes": mx.get_cache_memory(),
                        "metrics": str(attempt / "metrics.json"), "summary": summary,
                    })
                    groups.clear()
                    auxiliary.clear()
                    del collections
                    await _evaluate_recipes(experiment, metadata, actor, vocabulary, configuration, emit)


def _round_objectives(
    collections: Sequence[RecipeGroupResult], plans: Sequence[tuple[Path, GrpoGroupPlan]], *,
    round_index: int, batching: JSONObject, emit: Emit,
) -> tuple[list[list[Rollout[RecipeStep]]], list[tuple[RecipeStep, ...]], list[str], JSONObject]:
    groups: list[list[Rollout[RecipeStep]]] = []
    auxiliary: list[tuple[RecipeStep, ...]] = []
    sources: list[str] = []
    all_scores: list[float] = []
    eligible_sds: list[float] = []
    planned_runs = wins = act1_boss_wins = 0
    for index, ((directory, plan), collection) in enumerate(zip(plans, collections, strict=True), 1):
        scores = []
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
        all_scores.extend(scores)
        emit({
            "type": "rloo_group", "round": round_index, "group": index, "eligible": eligible,
            "path": str(directory), "game_seed": plan.start.seed, "batching": batching,
            "planned_runs": len(collection.reports), "valid_runs": len(scores), "wins": group_wins,
            "act1_boss_wins": group_act1_boss_wins, "mean_progress": sum(scores) / len(scores) if scores else None,
            "score_sd": group_sd,
        })
        if eligible:
            assert group_sd is not None
            groups.append(group)
            eligible_sds.append(group_sd)
    summary: JSONObject = {
        "planned_runs": planned_runs, "valid_runs": len(all_scores), "wins": wins, "act1_boss_wins": act1_boss_wins,
        "mean_progress": sum(all_scores) / len(all_scores) if all_scores else None,
        "eligible_groups": len(groups), "min_valid_group_size": min(map(len, groups), default=None),
        "mean_within_group_score_sd": sum(eligible_sds) / len(eligible_sds) if eligible_sds else None,
    }
    return groups, auxiliary, sources, summary


async def collect_checkpoint_recipes(
    checkpoint_path: Path, options: EngineOptions, output: Path, seeds: Sequence[str], lanes: int, budget: int,
    *, debug_validation: bool = False,
) -> JSONObject:
    from autospire.recipe_collection import RecipeCollector

    checkpoint = _read_recipe_checkpoint(checkpoint_path)
    metadata = checkpoint.metadata
    model_config = ModelConfig.from_json(metadata.model_configuration)
    critic_move_count = 0
    if model_config.critic is not None:
        move_id = metadata.vocabulary.get("criticMoveVocabularyID")
        if not is_content_id(move_id):
            raise ValueError("Critic checkpoint requires a valid critic move vocabulary ID")
        critic_move_count = integer(metadata.vocabulary, "criticMoveCount")
    async with RecipeCollector(options, concurrency=lanes) as collector:
        catalog = await collector.load_catalog()
        vocabulary = RecipeVocabulary.from_entities(
            EntityVocabulary.from_catalog(catalog.record, catalog.id), catalog.canonical_card_parameters,
        )
        if metadata.catalog_id != catalog.id or metadata.vocabulary["recipeVocabularyID"] != vocabulary.message.vocabulary_id:
            raise ValueError("Checkpoint and collected recipe vocabulary disagree")
        model = recipe_policy(vocabulary.table_size, model_config, critic_move_count=critic_move_count)
        model.load_weights(list(checkpoint.weights.items()), strict=True)
        mx.eval(model.parameters())
        async with RecipeActor(model, width=lanes, wait_seconds=0.002, work_limit=65_536) as actor:
            capture = await collector.collect_recipes(
                output, seeds, vocabulary=vocabulary, decision_budget=budget, policy_id=metadata.policy_id,
                choose=actor, finish=actor.finish, native_archive=True, debug_validation=debug_validation,
            )
        return capture.manifest


async def _evaluate_recipes(
    experiment: Path, metadata: CheckpointMetadata, actor: RecipeActor, vocabulary: RecipeVocabulary,
    configuration: TrainingConfig, emit: Emit,
) -> None:
    from autospire.recipe_collection import RecipeCollector

    settings = configuration.evaluation
    completed = metadata.completed_rounds
    if settings is None or not completed or completed % integer(settings, "everyRounds"):
        return
    parent = experiment / "evaluation"
    parent.mkdir(exist_ok=True)
    name = f"round-{completed}"
    for path in (*parent.glob(f"{name}/metrics.json"), *parent.glob(f"{name}-capture-*/metrics.json")):
        saved = json_object(load_json(path.read_bytes()), str(path))
        if (saved.get("policy_id") != metadata.policy_id or saved.get("round") != completed
                or saved.get("rng_mode") != EXACT_RNG_MODE or saved.get("rng_implementation") != NATIVE_RNG_IMPLEMENTATION):
            raise ValueError(f"Evaluation report disagrees with the checkpoint: {path}")
        if saved.get("status") == "completed":
            return
    directory = _new_directory(parent, name)
    seeds = [normalize_seed(seed) for seed in cast(list[str], settings["seeds"])]
    emit({"type": "rloo_evaluation_started", "round": completed, "attempts": len(seeds)})
    actor.set_producers(1)
    async with RecipeCollector(replace(_engine(configuration), rng_mode=EXACT_RNG_MODE), concurrency=1) as collector:
        if (await collector.load_catalog()).id != metadata.catalog_id:
            raise ValueError("Evaluation catalog disagrees with the checkpoint")
        evaluation = await collector.collect_recipes(
            directory, seeds, vocabulary=vocabulary, decision_budget=integer(configuration.engine, "decisionBudget"),
            policy_id=metadata.policy_id, choose=actor, finish=actor.finish,
            policy_seed=integer(configuration.fields, "trainingSeed", minimum=0),
        )
    lane, = cast(list[JSONObject], evaluation.manifest["lanes"])
    if [row["seed"] for row in cast(list[JSONObject], lane["episodes"])] != seeds:
        raise ValueError("Evaluation used different seeds from the configured held-out seeds")
    completed_runs = [episode for episode in evaluation.episodes if episode is not None]
    scores = [value for episode in completed_runs if (value := episode.score()) is not None]
    report: JSONObject = {
        "type": "rloo_evaluation", "round": completed, "policy_id": metadata.policy_id,
        "status": "completed", "attempts": len(seeds), "directory": str(directory),
        "rng_mode": EXACT_RNG_MODE, "rng_implementation": NATIVE_RNG_IMPLEMENTATION,
        "wins": sum(episode.outcome.victory_score for episode in completed_runs),
        "act1_boss_wins": sum(episode.progress is not None and episode.progress.bosses_by_act[0] > 0
                              for episode in completed_runs),
        "verified_terminal_runs": len(completed_runs), "known_scores": len(scores),
        "mean_remaining_progress": sum(scores) / len(scores) if scores else None,
    }
    _write_json(directory / "metrics.json", report)
    emit(report)


def _read_recipe_checkpoint(path: Path) -> LoadedCheckpoint:
    prefix, separator, suffix = path.name.partition("-")
    if prefix != "round" or not separator or not suffix.isascii() or not suffix.isdigit() or str(int(suffix)) != suffix:
        raise ValueError("Expected a Python checkpoint directory named round-N")
    return load_checkpoint(path.parent, int(suffix))


def profile_rloo(
    checkpoint_path: Path, group: Path, manifest_digest: str, run_ids: Sequence[str], *, emit: Emit,
    optimizer_comparison: Path | None = None, device_memory: Path | None = None,
) -> None:
    from autospire.recipe_replay import (
        load_recipe_archive_vocabulary,
        load_recipe_group,
    )

    checkpoint = _read_recipe_checkpoint(checkpoint_path)
    metadata = checkpoint.metadata
    model_config = ModelConfig.from_json(metadata.model_configuration)
    if model_config.critic is not None:
        raise ValueError("Profiling a critic-enabled RLOO update requires private decision inputs unavailable in public archives")
    config_path = optimizer_comparison or device_memory
    configuration = TrainingConfig.from_json(read_config(config_path)) if config_path else None
    fields = configuration.fields if configuration else {}
    options = RLOOOptions.from_config(fields).for_round(metadata.completed_rounds + 1) if configuration else RLOOOptions(
        behavior_log_probability_tolerance=0.005 if model_config.precision == "bfloat16" else 1e-4,
    )
    if configuration:
        _configure_memory(configuration)
    if device_memory and configuration and configuration.optimizer_configuration() != metadata.optimizer_configuration:
        raise ValueError("Device memory profiling requires the checkpoint's optimizer configuration")

    read_started = perf_counter()
    vocabulary = load_recipe_archive_vocabulary(group, manifest_digest)
    if metadata.vocabulary["recipeVocabularyID"] != vocabulary.message.vocabulary_id:
        raise ValueError("Fixed profiling requires the checkpoint's recipe vocabulary")
    runs = load_recipe_group(group, manifest_digest, run_ids, vocabulary)
    if any(run.catalog_id != metadata.catalog_id for run in runs):
        raise ValueError("Fixed profiling requires the checkpoint's native catalog")
    if any(run.policy_id != metadata.policy_id for run in runs):
        raise ValueError("Fixed profiling requires rollouts from the selected frozen policy")
    read_seconds = perf_counter() - read_started
    preparing = perf_counter()
    model = recipe_policy(vocabulary.table_size, model_config)
    rollouts = []
    for run in runs:
        score = run.score()
        if score is None:
            raise ValueError("Fixed profiling requires known remaining-progress scores")
        steps = tuple(replace(step, prepared=model.prepare_decision(step.decision)) for step in run.steps)
        rollouts.append(Rollout(steps, score, run.behavior_logps))
    emit({
        "type": "rloo_profile_input", "policy_id": metadata.policy_id, "manifest_sha256": manifest_digest,
        "history_architecture": "mingru",
        "archive_read_seconds": read_seconds, "preparation_seconds": perf_counter() - preparing,
        "episode_steps": [len(row.steps) for row in rollouts],
        "scene_row_lengths": [step.decision.entities.row_count for row in rollouts for step in row.steps],
        "history_row_lengths": [step.history_before.row_count for row in rollouts for step in row.steps],
    })
    memory_budget_mib = configuration.training_memory_budget_mib if configuration else DEFAULT_TRAINING_MEMORY_BUDGET_MIB
    optimizer_configs: tuple[JSONObject, ...] = (metadata.optimizer_configuration,)
    phase = "synchronized_update" if device_memory else "update"
    if optimizer_comparison and configuration:
        phase = "optimizer"
        optimizer_config = configuration.optimizer_configuration()
        if optimizer_config["kind"] != "muon":
            raise ValueError("Optimizer comparison requires a configured Muon learning rate")
        adam_config = adam_comparison_configuration(optimizer_config)
        optimizer_configs = (adam_config, optimizer_config, optimizer_config, adam_config)

    muon_names = muon_parameter_names(model) if optimizer_comparison else frozenset()
    for iteration, optimizer_config in enumerate(optimizer_configs):
        model.load_weights(list(checkpoint.weights.items()), strict=True)
        optimizer = (make_optimizer(model, optimizer_config) if optimizer_comparison
                     else _optimizer(model, metadata, checkpoint.optimizer_state))
        mx.eval(model.parameters(), optimizer.state)
        mx.reset_peak_memory()
        started = perf_counter()
        metrics = train_rloo(
            model, optimizer, [rollouts], options=options, debug_validation=True,
            profile_device_memory=device_memory is not None, training_memory_budget_bytes=memory_budget_mib * _MIB,
        )
        mx.eval(model.parameters(), optimizer.state)
        device_profile = metrics.device_profile
        report: JSONObject = {
            "type": "rloo_update_profile", "phase": phase, "optimizer": optimizer_config["kind"],
            "iteration": iteration,
            "trainingMemoryBudgetMiB": memory_budget_mib,
            "wall_seconds": perf_counter() - started,
            "mlx_peak_active_bytes": max(mx.get_peak_memory(), device_profile.peak_active_bytes if device_profile else 0),
            "mlx_active_bytes": mx.get_active_memory(), "mlx_cache_bytes": mx.get_cache_memory(),
            "metrics": metrics.to_json(),
        }
        if device_profile is not None:
            report["device_profile"] = device_profile.to_json()
        if "learningRateSchedule" in optimizer_config and metrics.did_update:
            report.update(optimizer_learning_rates(optimizer))
        if optimizer_comparison:
            report["weight_update_rms"] = _weight_update_rms(model, checkpoint.weights, muon_names)
        emit(report)


def _weight_update_rms(
    model: nn.Module, original: dict[str, mx.array], muon_names: frozenset[str],
) -> JSONObject:
    partitions: dict[str, list[mx.array]] = {"routed_to_muon": [], "remaining": []}
    counts: dict[str, int] = dict.fromkeys(partitions, 0)
    for name, updated in tree_flatten(model.parameters()):
        key = "routed_to_muon" if name in muon_names else "remaining"
        delta = updated.astype(mx.float32) - original[name].astype(mx.float32)
        partitions[key].append(mx.sum(mx.square(delta)))
        counts[key] += delta.size
    return {key: mx.sqrt(mx.sum(mx.stack(terms)) / counts[key]).item() if terms else 0.0
            for key, terms in partitions.items()}
