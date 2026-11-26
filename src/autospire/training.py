"""Fixed trajectory diagnostics and online whole-run GRPO."""

import asyncio
import os
import tempfile
from collections.abc import Callable, Generator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from dataclasses import dataclass, replace
from functools import partial
from math import isfinite
from pathlib import Path
from time import perf_counter
from typing import cast

import mlx.core as mx
from mlx import nn
from mlx.optimizers import Adam, Optimizer
from mlx.utils import tree_flatten, tree_unflatten

from autospire.archive import ArchiveReader
from autospire.checkpoint import (
    CheckpointMetadata,
    ExperimentLock,
    load_checkpoint,
    load_checkpoint_policy,
    load_latest_checkpoint,
    save_checkpoint,
)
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
from autospire.engine import EngineOptions
from autospire.grpo import (
    GRPOBehaviorAuditError,
    GRPOOptions,
    Rollout,
    make_optimizer,
    muon_parameter_names,
    train_grpo,
)
from autospire.identity import canonical_json
from autospire.json_types import JSONObject, JSONValue, json_object
from autospire.mlx_model.inputs import EntityVocabulary
from autospire.mlx_model.online import (
    EpisodePreparation,
    OnlinePolicy,
    prepare_episode,
)
from autospire.mlx_model.policy import (
    HostPreparer,
    ScenePolicy,
    TrainingBatchPlan,
)
from autospire.mlx_model.row_dedup import numba_metrics
from autospire.mlx_model.transitions import PolicyTrainingStep
from autospire.qualification import GrpoSlotReport
from autospire.rng import EXACT_RNG_MODE, NATIVE_RNG_IMPLEMENTATION
from autospire.trajectory import ArchiveBehavior, VerifiedLiveRun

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


def _model(metadata: CheckpointMetadata, weights: dict[str, mx.array]) -> ScenePolicy:
    model = ScenePolicy(EntityVocabulary.from_json(metadata.vocabulary), ModelConfig.from_json(metadata.model_configuration))
    parameters: dict[str, mx.array] = dict(tree_flatten(model.parameters()))
    if weights.keys() != parameters.keys() or any(
        value.shape != parameters[key].shape or value.dtype != parameters[key].dtype
        for key, value in weights.items()
    ):
        raise ValueError("Checkpoint weights disagree with the bound model layout")
    model.load_weights(list(weights.items()), strict=True)
    mx.eval(model.parameters())
    return model


def _save(
    model: ScenePolicy, optimizer: Optimizer, directory: Path, completed_rounds: int, experiment_id: str,
    model_config: ModelConfig, vocabulary: EntityVocabulary, catalog_id: str, optimizer_config: JSONObject,
) -> CheckpointMetadata:
    mx.eval(model.parameters(), optimizer.state)
    return save_checkpoint(
        directory, completed_rounds, experiment_id=experiment_id, model_configuration=model_config.to_json(),
        vocabulary=vocabulary.to_json(), catalog_id=catalog_id, optimizer_configuration=optimizer_config,
        weights=dict(tree_flatten(model.parameters())), optimizer_state=dict(tree_flatten(optimizer.state)),
    )


def _engine(configuration: TrainingConfig) -> EngineOptions:
    engine = configuration.engine
    return EngineOptions(
        fork=Path(string(engine, "fork")), dotnet=Path(string(engine, "dotnet")),
        character=string(engine, "character"), act_pool=string(engine, "actPool"), locale=string(engine, "locale"),
        ascension=integer(engine, "ascension", minimum=0) if engine.get("ascension") is not None else None,
        timeout=real(engine, "timeoutSeconds"),
        rng_mode=string(engine, "rngMode"),
    )


def _optimizer(model: ScenePolicy, metadata: CheckpointMetadata, state: dict[str, mx.array]) -> Optimizer:
    optimizer = make_optimizer(model, metadata.optimizer_configuration)
    optimizer.state = tree_unflatten(list(state.items()))
    return optimizer


@contextmanager
def _preparation_round(host: HostPreparer, capacity: int) -> Generator[None]:
    host.reset_training_cache(capacity)
    try:
        yield
    finally:
        host.reset_training_cache(0)


def _configure_memory(configuration: TrainingConfig) -> None:
    fields = configuration.fields
    if fields.get("mlxCacheLimitMiB") is not None:
        mx.set_cache_limit(integer(fields, "mlxCacheLimitMiB", minimum=0) * _MIB)
    if fields.get("mlxMemoryLimitMiB") is not None:
        mx.set_memory_limit(integer(fields, "mlxMemoryLimitMiB") * _MIB)


def _configure_execution(model: ScenePolicy, fields: JSONObject) -> None:
    from autospire.mlx_model.geometry import ScenePackLimits

    execution = string(fields, "sceneExecution", "eager")
    if execution not in ("eager", "compiled"):
        raise ValueError("sceneExecution must be eager or compiled")
    model.scene_execution = execution
    backend = string(fields, "hostPreparationBackend", "numpy")
    model.encoder.preparation.set_backend(backend)
    model.host.encoder.set_backend(backend)
    raw_limits = fields.get("scenePhysicalBudget")
    limits = {} if raw_limits is None else json_object(raw_limits, "scenePhysicalBudget")
    model.scene_pack_limits = ScenePackLimits(
        integer(limits, "maximumTokens", 2_048), integer(limits, "maximumAttentionPairs", 262_144),
        integer(limits, "maximumSegments", 256), integer(limits, "maximumEdges", 32_768),
    )
    model.backbone.configure_execution(
        cache_entries=integer(fields, "numericCompileCacheEntries", 16),
        compact_relation_bias=flag(fields, "compactSceneRelationBias"),
    )


def _execution_report(model: ScenePolicy) -> JSONObject:
    limits = model.scene_pack_limits
    numeric = model.backbone.numeric_metrics
    return {
        "hostPreparationBackend": model.encoder.preparation.backend,
        "sceneExecution": model.scene_execution,
        "compactSceneRelationBias": model.backbone.compact_relation_bias,
        "scenePhysicalBudget": {"maximumTokens": limits.tokens, "maximumAttentionPairs": limits.pairs,
                                "maximumSegments": limits.segments, "maximumEdges": limits.edges},
        "numeric": {"entries": numeric.entries, "evictions": numeric.evictions,
                    "forwardCalls": numeric.forward_calls, "forwardTraces": numeric.forward_traces,
                    "trainingForwardCalls": numeric.training_forward_calls,
                    "adjointCalls": numeric.adjoint_calls, "adjointTraces": numeric.adjoint_traces,
                    "effectiveTokens": numeric.effective.tokens, "allocatedTokens": numeric.allocated.tokens,
                    "effectivePairs": numeric.effective.pairs, "allocatedPairs": numeric.allocated.pairs,
                    "eagerFallbacks": {key: value for key, value in numeric.eager_fallbacks}},
    }


def _policy(
    model: ScenePolicy, fields: JSONObject, *, episode_cache_entries: int = 0, debug_validation: bool = False,
) -> OnlinePolicy:
    return OnlinePolicy(
        model,
        wait_seconds=integer(fields, "rolloutBatchWaitMilliseconds", 2, minimum=0) / 1000,
        work_limit=integer(fields, "rolloutBatchWorkLimit", 65_536),
        maximum_in_flight=integer(fields, "onlineMaximumInFlight", 16),
        preparation_workers=integer(fields, "onlinePreparationConcurrency", 2, minimum=0),
        history_cache_bytes=integer(fields, "onlineHistoryCacheMiB", 64) * _MIB,
        episode_preparation_cache_entries=episode_cache_entries, debug_validation=debug_validation,
    )


def _probabilities(
    model: ScenePolicy, steps: Sequence[PolicyTrainingStep], *, block: int, debug_validation: bool = True,
) -> list[float]:
    batches: list[mx.array] = []
    for start in range(0, len(steps), block):
        indices = tuple(range(start, min(start + block, len(steps))))
        flags = tuple(steps[index].space.has_choice for index in indices)
        policy, _ = model.training_losses(steps, positions=indices, include_policy=flags, include_difference=False,
                                          debug_validation=debug_validation)
        values = mx.stack([value if value is not None else mx.array(0.0) for value in policy])
        mx.eval(values)
        batches.append(values)
    return mx.concatenate(batches).tolist() if batches else []


def _rollout(
    run: VerifiedLiveRun, score: float, steps: Sequence[PolicyTrainingStep], *,
    policy_id: str, reference: ScenePolicy | None, block: int,
) -> Rollout[PolicyTrainingStep]:
    by_revision = {row.input.decision.ref.revision: row for row in run.policy_decisions}
    logs = []
    for entry, step in zip(run.settled_history, steps, strict=True):
        if not step.space.has_choice:
            logs.append(0.0)
            continue
        row = by_revision.get(entry.before.revision)
        if row is None or row.action != entry.action or row.behavior is None or row.behavior.policy_id != policy_id:
            raise ValueError("Complete trajectory lacks frozen behavior proof for a policy choice")
        logs.append(row.behavior.log_probability)
    refs = _probabilities(reference, steps, block=block) if reference is not None else None
    return Rollout(steps, score, logs, refs)


async def _evaluate(
    experiment: Path, metadata: CheckpointMetadata, model: ScenePolicy, configuration: TrainingConfig, emit: Emit,
    *, debug_validation: bool = False,
) -> None:
    settings = configuration.evaluation
    completed = metadata.completed_rounds
    if settings is None or not completed or completed % integer(settings, "everyRounds"):
        return
    from autospire.collector import LiveCollector

    parent = experiment / "evaluation"
    parent.mkdir(exist_ok=True)
    name = f"round-{completed}"
    finished = list(parent.glob(f"{name}/metrics.json")) + list(parent.glob(f"{name}-capture-*/metrics.json"))
    for path in finished:
        saved = read_config(path)
        if (saved.get("policy_id") != metadata.policy_id or saved.get("round") != completed
                or saved.get("rng_mode") != EXACT_RNG_MODE
                or saved.get("rng_implementation") != NATIVE_RNG_IMPLEMENTATION):
            raise ValueError(f"Evaluation report disagrees with the checkpoint: {path}")
        if saved.get("status") == "completed":
            return
    directory = _new_directory(parent, name)
    seeds = [normalize_seed(seed) for seed in cast(list[str], settings["seeds"])]
    async with (
        LiveCollector(replace(_engine(configuration), rng_mode=EXACT_RNG_MODE), concurrency=1) as collection,
        _policy(model, configuration.fields, debug_validation=debug_validation) as policy,
    ):
        if flag(configuration.fields, "nativeModelColumns", False):
            await collection.prepare_model_columns(model.vocabulary)
        evaluation = await collection.collect(
            directory, seeds, decision_budget=integer(configuration.engine, "decisionBudget"),
            policy_id=metadata.policy_id, choose=policy,
            policy_seed=integer(configuration.fields, "trainingSeed", minimum=0),
            in_memory=True, debug_validation=debug_validation,
        )
    model_identity = json_object(evaluation.manifest["model"], "evaluation policy")
    catalog_identity = json_object(evaluation.manifest["catalog"], "evaluation catalog")
    lanes = evaluation.manifest["lanes"]
    if not isinstance(lanes, list) or len(lanes) != 1:
        raise ValueError("Evaluation disagrees with the configured lane count")
    lane = json_object(lanes[0], "evaluation lane")
    rows = [json_object(row, "evaluation episode") for row in cast(list[JSONValue], lane.get("episodes", [lane]))]
    if (model_identity["policy_id"] != metadata.policy_id or catalog_identity["id"] != metadata.catalog_id
            or evaluation.manifest.get("rng_mode") != EXACT_RNG_MODE
            or evaluation.manifest.get("rng_implementation") != NATIVE_RNG_IMPLEMENTATION
            or [row.get("seed") for row in rows] != seeds):
        raise ValueError("Evaluation disagrees with the checkpoint or held-out seeds")
    scores = [score for member in evaluation.runs if (score := member.score()) is not None]
    report: JSONObject = {
        "type": "grpo_evaluation", "round": completed, "policy_id": metadata.policy_id,
        "status": "completed", "attempts": len(seeds), "directory": str(directory),
        "rng_mode": EXACT_RNG_MODE, "rng_implementation": NATIVE_RNG_IMPLEMENTATION,
        "wins": sum(run.outcome.victory_score for run in evaluation.runs),
        "run_stops": [row.get("stop") for row in rows],
        "verified_terminal_runs": len(evaluation.runs), "known_scores": len(scores),
        "mean_remaining_progress": sum(scores) / len(scores) if scores else None,
    }
    _write_json(directory / "metrics.json", report)
    emit(report)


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
        wait = real(batching, "queue_wait_total_ms") / max(1, integer(batching, "count", minimum=0))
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


def _run_source(run: VerifiedLiveRun, directory: Path) -> JSONObject:
    identity = run.identity
    return {
        "run_id": identity.run_id, "seed": identity.seed, "path": str(directory),
        "group_slot": identity.grpo_slot.group_slot if identity.grpo_slot is not None else None,
    }


@dataclass(frozen=True, slots=True)
class _PreparedRun:
    source: JSONObject | None
    steps: tuple[PolicyTrainingStep, ...]
    behavior: tuple[float, ...]


def _prepare_run(
    run: VerifiedLiveRun, slot: GrpoSlotReport, directory: Path, *, debug_validation: bool,
    reuse: EpisodePreparation | None = None, host: HostPreparer | None = None,
    include_difference: bool = True,
) -> _PreparedRun:
    steps = prepare_episode(run, debug_validation=debug_validation, reuse=reuse)
    logs: tuple[float, ...] = ()
    if slot.score is not None:
        if debug_validation:
            if len(steps) != len(run.policy_decisions):
                raise ValueError("Settled steps disagree with the number of qualified policy choices")
            for entry, decision in zip(run.settled_history, run.policy_decisions, strict=True):
                if not entry.action_space.has_choice or decision.behavior is None:
                    raise ValueError("Settled steps disagree with the qualified policy choices")
                if decision.input.decision.ref != entry.before or decision.action != entry.action:
                    raise ValueError("Settled step identity disagrees with the qualified policy choice")
        # Both views come from the ordered substantive receipts. A scored
        # slot has already proved behavior for every policy decision.
        logs = tuple(cast(ArchiveBehavior, decision.behavior).log_probability for decision in run.policy_decisions)
    if host is not None:
        for step in steps:
            host.prepare_work(step, include_policy=False, include_difference=include_difference)
    source = _run_source(run, directory) if debug_validation else None
    return _PreparedRun(source, steps, logs)


async def train_online(
    model_path: Path, training_path: Path, experiment: Path, *, emit: Emit, debug_validation: bool = False,
) -> None:
    from autospire.collector import LiveCollector

    model_config = ModelConfig.from_json(read_config(model_path))
    configuration = TrainingConfig.from_json(read_config(training_path))
    fields = configuration.fields
    options = GRPOOptions.from_config(fields)
    compile_history = flag(fields, "compileHistoryAdjoint")
    update_profiles = flag(fields, "profileDeviceMemory")
    prefetch_training = flag(fields, "prefetchTrainingBatches") and not (debug_validation or update_profiles)
    device_budget = _configured_device_budget(fields, model_config)
    episode_cache_entries = integer(fields, "episodePreparationCacheEntries", 256, minimum=0)
    if compile_history and model_config.history_architecture != "gru":
        raise ValueError("compileHistoryAdjoint requires a GRU scene policy")
    if flag(fields, "compactSceneRelationBias") and model_config.precision != "bfloat16":
        raise ValueError("compactSceneRelationBias requires a bfloat16 scene policy")
    optimizer_config = configuration.optimizer_configuration()
    experiment_id = configuration.experiment_id(model_config)
    checkpoints = experiment / "checkpoints"
    evidence = experiment / "rollouts"
    started = perf_counter()
    concurrency = integer(fields, "rolloutConcurrency")
    tuner = _RolloutTuner(concurrency, fields)
    _configure_memory(configuration)
    with ExperimentLock(experiment):
        checkpoint = load_latest_checkpoint(
            checkpoints, experiment_id=experiment_id, model_configuration=model_config.to_json(),
            optimizer_configuration=optimizer_config,
        )
        if checkpoint is None and any(evidence.glob("attempt-*")):
            raise ValueError(f"Rollout attempts exist without a published checkpoint in {experiment}")
        async with LiveCollector(_engine(configuration), concurrency=concurrency) as collector:
            catalog = await collector.load_catalog()
            if checkpoint is None:
                mx.random.seed(integer(fields, "trainingSeed", minimum=0))
                vocabulary = EntityVocabulary.from_catalog(catalog.record, catalog.id)
                model = ScenePolicy(vocabulary, model_config)
                optimizer = make_optimizer(model, optimizer_config)
                metadata = _save(model, optimizer, checkpoints, 0, experiment_id, model_config, vocabulary,
                                 catalog.id, optimizer_config)
            else:
                metadata = checkpoint.metadata
                if metadata.catalog_id != catalog.id:
                    raise ValueError("Restored checkpoint disagrees with the current definition catalog")
                vocabulary = EntityVocabulary.from_json(metadata.vocabulary)
                model = _model(metadata, checkpoint.weights)
                optimizer = _optimizer(model, metadata, checkpoint.optimizer_state)
            _configure_execution(model, fields)
            if flag(fields, "nativeModelColumns", False):
                await collector.prepare_model_columns(model.vocabulary)
            emit({
                "type": "grpo_started", "experiment_id": experiment_id, "policy_id": metadata.policy_id,
                "rng_mode": string(configuration.engine, "rngMode"), "rng_implementation": NATIVE_RNG_IMPLEMENTATION,
                "catalog_id": catalog.id, "completed_rounds": metadata.completed_rounds,
                "precision": model_config.precision, "history_architecture": model_config.history_architecture,
                "optimizer": optimizer_config["kind"], "rollout_concurrency": integer(fields, "rolloutConcurrency"),
                "host_preparation_backend": model.encoder.preparation.backend,
                "scene_execution": model.scene_execution,
                "native_model_columns": flag(fields, "nativeModelColumns", False),
                "prefetch_training_batches": prefetch_training,
                "compact_scene_relation_bias": model.backbone.compact_relation_bias,
                "parameter_count": sum(value.size for _, value in tree_flatten(model.parameters())),
                "elapsed_seconds": perf_counter() - started,
            })
            await _evaluate(experiment, metadata, model, configuration, emit, debug_validation=debug_validation)
            reference = None
            if options.kl_weight > 0 and metadata.completed_rounds < integer(fields, "rounds"):
                initial = load_checkpoint_policy(checkpoints, 0)
                reference_metadata = initial.metadata
                if (reference_metadata.experiment_id != metadata.experiment_id
                        or reference_metadata.catalog_id != metadata.catalog_id
                        or reference_metadata.vocabulary != metadata.vocabulary
                        or reference_metadata.model_configuration != metadata.model_configuration):
                    raise ValueError("The initial KL reference disagrees with the current experiment")
                reference = _model(reference_metadata, initial.weights)
                # The frozen policy shares vocabulary-bound host columns.
                reference.host = model.host
            if reference is not None:
                _configure_execution(reference, fields)
            process_peak = mx.get_peak_memory()
            for round_index in range(metadata.completed_rounds + 1, integer(fields, "rounds") + 1):
                round_start = perf_counter()
                mx.reset_peak_memory()
                round_peak = 0
                with (
                    _preparation_round(model.host, integer(fields, "hostColumnCacheMiB", 0, minimum=0) * _MIB),
                    ExitStack() as retained_owners,
                ):
                    attempt = _attempt_directory(evidence, round_index, metadata.policy_id)
                    groups: list[list[Rollout[PolicyTrainingStep]]] = []
                    auxiliary: list[tuple[PolicyTrainingStep, ...]] = []
                    retained_owners.callback(groups.clear)
                    retained_owners.callback(auxiliary.clear)
                    qualified_sources: list[JSONObject] = []
                    auxiliary_sources: list[JSONObject] = []
                    capture_seconds = 0.0
                    preparation_seconds = 0.0
                    training_seed = integer(fields, "trainingSeed", minimum=0)
                    for group_index in range(1, integer(fields, "groupsPerRound") + 1):
                        seed = f"GRP-{training_seed:X}-{round_index}-{group_index}"
                        directory = _new_directory(attempt, f"group-{group_index}")
                        capture_start = perf_counter()
                        mx.reset_peak_memory()
                        plan = await collector.prepare_grpo(
                            seed, integer(fields, "groupSize", minimum=2),
                            policy_id=metadata.policy_id, policy_seed=training_seed,
                        )
                        workers = integer(fields, "trajectoryPreparationConcurrency", 2, minimum=0)
                        prepared_by_run: dict[str, _PreparedRun] = {}
                        retained_owners.callback(prepared_by_run.clear)
                        with ThreadPoolExecutor(max_workers=workers) if workers else nullcontext() as executor:
                            async with _policy(model, fields, episode_cache_entries=episode_cache_entries,
                                               debug_validation=debug_validation) as online:
                                async def consume(
                                    slot: GrpoSlotReport, run: VerifiedLiveRun,
                                    prepared: dict[str, _PreparedRun] = prepared_by_run,
                                    pool: ThreadPoolExecutor | None = executor,
                                    directory: Path = directory,
                                ) -> None:
                                    nonlocal preparation_seconds
                                    if slot.score is None and options.difference_weight == 0:
                                        with online.episode_preparation(run.identity.run_id):
                                            pass
                                        return
                                    with online.episode_preparation(run.identity.run_id) as reuse:
                                        work = partial(
                                            _prepare_run, run, slot, directory,
                                            debug_validation=debug_validation, reuse=reuse, host=model.host,
                                            include_difference=options.difference_weight > 0,
                                        )
                                        started_preparation = perf_counter()
                                        if pool is None:
                                            result = work()
                                        else:
                                            pending = asyncio.get_running_loop().run_in_executor(pool, work)
                                            try:
                                                result = await asyncio.shield(pending)
                                            except asyncio.CancelledError:
                                                await asyncio.gather(pending, return_exceptions=True)
                                                raise
                                        prepared[run.identity.run_id] = result
                                        preparation_seconds += perf_counter() - started_preparation

                                collection = await collector.collect(
                                    directory, [seed], group_plan=plan,
                                    decision_budget=integer(configuration.engine, "decisionBudget"),
                                    policy_id=metadata.policy_id, choose=online, policy_seed=training_seed,
                                    in_memory=True, debug_validation=debug_validation,
                                    consume_grpo_run=consume if workers else None, preparation_concurrency=max(1, workers),
                                    rollout_concurrency=tuner.active,
                                    projection_concurrency=integer(fields, "rolloutProjectionConcurrency", 0, minimum=0),
                                )
                                capture_seconds += perf_counter() - capture_start
                                if not workers and (collection.group is not None or options.difference_weight > 0):
                                    reports = {report.slot.run_id: report for report in collection.slot_reports}
                                    for run in collection.runs:
                                        await consume(reports[run.identity.run_id], run)
                                        del run
                                batch_stats = online.metrics()
                        group = collection.streamed_group or collection.group
                        qualified = group is not None
                        emit({
                            "type": "grpo_group", "round": round_index, "eligible": qualified,
                            "path": str(directory), "batching": batch_stats,
                        })
                        previous = tuner.active
                        group_peak = mx.get_peak_memory()
                        round_peak = max(round_peak, group_peak)
                        tuning = tuner.observe(collection.manifest, batch_stats, group_peak,
                                               qualified=qualified)
                        if tuning:
                            emit({
                                "type": "grpo_rollout_concurrency_changed", "round": round_index, "previous": previous,
                                "next": tuner.active, "reason": tuning,
                            })
                        preparation_start = perf_counter()
                        if group is not None:
                            retained_ids = tuple(slot.slot.run_id for slot in collection.slot_reports)
                            retained_prepared = [prepared_by_run[run_id] for run_id in retained_ids]
                            if debug_validation:
                                qualified_sources.extend(item.source for item in retained_prepared if item.source is not None)
                            groups.append([
                                Rollout(item.steps, score, item.behavior, _probabilities(
                                    reference, item.steps, block=options.decisions_per_gradient_block,
                                    debug_validation=debug_validation,
                                ) if reference is not None else None)
                                for item, score in zip(retained_prepared, group.scores, strict=True)
                            ])
                        else:
                            retained_ids = tuple(
                                slot.slot.run_id for slot in collection.slot_reports
                                if options.difference_weight > 0 and slot.slot.run_id in prepared_by_run
                                and any(step.targets for step in prepared_by_run[slot.slot.run_id].steps)
                            )
                            retained_prepared = [prepared_by_run[run_id] for run_id in retained_ids]
                            auxiliary.extend(item.steps for item in retained_prepared)
                            if debug_validation:
                                auxiliary_sources.extend(item.source for item in retained_prepared if item.source is not None)
                        prepared_by_run.clear()
                        del retained_prepared
                        preparation_seconds += perf_counter() - preparation_start
                        del collection, group
                    if not groups and not any(step.targets for episode in auxiliary for step in episode):
                        raise ValueError("No eligible GRPO group or usable difference labels")
                    update_start = perf_counter()
                    mx.reset_peak_memory()
                    eligible_groups = len(groups)
                    try:
                        metrics = [
                            train_grpo(
                                model, optimizer, groups, options=options, auxiliary=auxiliary,
                                debug_validation=debug_validation, verify_behavior=epoch == 0,
                                device_batch_budget=device_budget,
                                profile_device_memory=update_profiles, compile_history_adjoint=compile_history,
                                prefetch_training_batches=prefetch_training,
                            )
                            for epoch in range(integer(fields, "updateEpochs"))
                        ]
                    except GRPOBehaviorAuditError as error:
                        sources = qualified_sources + auxiliary_sources
                        source = sources[error.episode_index]
                        _write_json(attempt / "behavior-audit.json", {
                            "round": round_index, "policy_id": metadata.policy_id, "episode": source,
                            "settled_step": error.position, "policy_choice": error.choice_index,
                            "absolute_logp_error": error.error, "tolerance": error.tolerance,
                            "batch_context": error.batch_context, "episode_sources": sources,
                        })
                        raise
                    finally:
                        host_metrics = model.host.metrics()
                        model.host.reset_training_cache(0)
                        groups.clear()
                        auxiliary.clear()
                    update_seconds = perf_counter() - update_start
                    _write_json(attempt / "metrics.json", {
                        "round": round_index, "behaviorPolicyID": metadata.policy_id, "eligibleGroups": eligible_groups,
                        "captureAndQualificationWallSeconds": capture_seconds,
                        "preparationServiceSeconds": preparation_seconds, "updateWallSeconds": update_seconds,
                        "hostPreparation": {key: value for key, value in host_metrics.items()},
                        "hostPreparationAfterRelease": {key: value for key, value in model.host.metrics().items()},
                        "hostPreparationBackend": model.encoder.preparation.backend,
                        "prefetchTrainingBatches": prefetch_training,
                        "hostJit": {key: value for key, value in numba_metrics().items()},
                        "execution": _execution_report(model),
                        "deviceBatchBudget": device_budget,
                        "metrics": [row.to_json() for row in metrics],
                        "deviceProfiles": [row.device_profile.to_json() for row in metrics if row.device_profile is not None],
                    })
                    saving = perf_counter()
                    metadata = _save(model, optimizer, checkpoints, round_index, experiment_id, model_config,
                                     vocabulary, catalog.id, optimizer_config)
                    decisions = metrics[0].policy_objective_decision_count if metrics[0].did_update else 0
                    elapsed = perf_counter() - round_start
                    round_peak = max(round_peak, mx.get_peak_memory(), *(row.device_profile.peak_active_bytes
                                     for row in metrics if row.device_profile is not None))
                    process_peak = max(process_peak, round_peak)
                    emit({
                        "type": "grpo_round_committed", "round": round_index, "checkpoint": str(metadata.directory),
                        "policy_id": metadata.policy_id, "eligible_groups": eligible_groups,
                        "committed_policy_decisions": decisions, "committed_policy_decisions_per_second": decisions / elapsed,
                        "round_wall_seconds": elapsed, "checkpoint_wall_seconds": perf_counter() - saving,
                        "elapsed_seconds": perf_counter() - started, "round_peak_mlx_active_bytes": round_peak,
                        "peak_mlx_active_bytes": process_peak,
                        "mlx_active_bytes": mx.get_active_memory(), "mlx_cache_bytes": mx.get_cache_memory(),
                        "metrics": str(attempt / "metrics.json"),
                    })
                    await _evaluate(experiment, metadata, model, configuration, emit, debug_validation=debug_validation)


def _supervised_loss(model: ScenePolicy, plans: Sequence[TrainingBatchPlan]) -> mx.array:
    policy_terms: list[mx.array] = []
    difference_terms: list[mx.array] = []
    for plan in plans:
        policy, difference = model.training_batch_losses(plan.requests, plan=plan)[0]
        policy_terms.extend(-value for value in policy if value is not None)
        difference_terms.extend(value for value in difference if value is not None)
    loss = mx.stack(policy_terms).mean() if policy_terms else mx.array(0.0)
    if difference_terms:
        loss = loss + 0.5 * mx.stack(difference_terms).mean()
    return loss


def train_replay_step(group: Path, manifest_digest: str, run_ids: Sequence[str]) -> JSONObject:
    runs, reader = ArchiveReader.load(group, manifest_digest, run_ids)
    episodes = tuple(prepare_episode(run, debug_validation=True) for run in runs)
    model = ScenePolicy(EntityVocabulary.from_catalog(reader.catalog, reader.catalog_id), ModelConfig(32, 4, 4, 1, 2, 1))
    optimizer = Adam(learning_rate=0.001)
    plans = []
    for steps in episodes:
        for start in range(0, len(steps), 16):
            positions = tuple(range(start, min(start + 16, len(steps))))
            flags = tuple(steps[index].space.has_choice for index in positions)
            plans.append(model.prepare_training_batch(((steps, positions, flags, True),)))
    loss, gradients = nn.value_and_grad(model, _supervised_loss)(model, plans)
    if not mx.isfinite(loss).item():
        raise ValueError("Nonfinite replay loss")
    optimizer.update(model, gradients)
    mx.eval(model.parameters(), optimizer.state)

    maximum = 0.0
    for run, steps in zip(runs, episodes, strict=True):
        packed = _probabilities(model, steps, block=16)
        cache = None
        readout = model.history.empty_history(model.compute_dtype)
        records = iter(run.policy_decisions)
        final = None
        for step, score, entry in zip(steps, packed, run.settled_history, strict=True):
            if step.space.has_choice:
                recorded = next(records, None)
                if recorded is None or recorded.input.decision.ref != entry.before or recorded.action != step.action:
                    raise ValueError("Packed training and online replay decisions disagree")
                prepared = model.host.action(step.scene, step.space)
                decision = model.decisions([prepared], [readout])[0]
                scored = model.log_probability(recorded.action, decision).item()
                maximum = max(maximum, abs(scored - score))
                if not all(map(isfinite, (scored, score))):
                    raise ValueError("Nonfinite replayed complete-action probability")
                final = decision
            encoded = model.encoder.encode_prepared(model.host.encoder.prepare(step.history_tokens))
            vector = model.history.encode_step(encoded)
            cache = model.history.extend_cache(cache, [vector])
            readout = cache.latest
            mx.eval(readout)
        if next(records, None) is not None:
            raise ValueError("Packed training and online replay decision counts disagree")
        if final is not None:
            sampled = model.sample_batch([final], [0])[0]
            score = model.log_probability(sampled.action, final).item()
            if not isfinite(score) or abs(score - sampled.log_probability) >= 1e-4:
                raise ValueError("Online sampling and complete-action scoring disagree")
    if maximum >= 1e-4:
        raise ValueError(f"Packed training and incremental scoring disagree by {maximum}")
    return {"run_ids": list(run_ids), "steps": sum(map(len, episodes)), "loss": loss.item(),
            "max_replay_log_probability_error": maximum}


def _configured_device_budget(fields: JSONObject, model: ModelConfig) -> JSONObject | None:
    if fields.get("deviceBatchBudget") is not None:
        return json_object(fields["deviceBatchBudget"], "deviceBatchBudget")
    if model.history_architecture == "gru":
        return {"maximumEpisodes": 4 if flag(fields, "multiEpisodeDeviceBatches", default=True) else 1}
    return {} if flag(fields, "multiEpisodeDeviceBatches") else None


def profile_grpo(
    checkpoint_path: Path, group: Path, manifest_digest: str, run_ids: Sequence[str], *, emit: Emit,
    history_only: bool = False, device_batches: bool = False,
    optimizer_comparison: Path | None = None, device_memory: Path | None = None,
) -> None:
    prefix, separator, suffix = checkpoint_path.name.partition("-")
    if prefix != "round" or not separator or not suffix.isascii() or not suffix.isdigit() or str(int(suffix)) != suffix:
        raise ValueError("Expected a Python checkpoint directory named round-N")
    checkpoint = load_checkpoint(checkpoint_path.parent, int(suffix))
    metadata = checkpoint.metadata
    model = _model(metadata, checkpoint.weights)
    config_path = optimizer_comparison or device_memory
    configuration = TrainingConfig.from_json(read_config(config_path)) if config_path else None
    fields = configuration.fields if configuration else {}
    if flag(fields, "compactSceneRelationBias") and model.configuration.precision != "bfloat16":
        raise ValueError("compactSceneRelationBias requires a bfloat16 scene policy")
    compile_history = flag(fields, "compileHistoryAdjoint")
    options = GRPOOptions.from_config(fields) if configuration else GRPOOptions(
        behavior_log_probability_tolerance=0.005 if model.configuration.precision == "bfloat16" else 1e-4,
    )
    if options.kl_weight:
        raise ValueError("Fixed profiling requires klWeight zero")
    if configuration:
        _configure_memory(configuration)
    _configure_execution(model, fields)
    model.host.reset_training_cache(integer(fields, "hostColumnCacheMiB", 64, minimum=0) * _MIB)
    if device_memory and configuration and configuration.optimizer_configuration() != metadata.optimizer_configuration:
        raise ValueError("Device memory profiling requires the checkpoint's optimizer configuration")
    read_started = perf_counter()
    runs, reader = ArchiveReader.load(group, manifest_digest, run_ids)
    if len(runs) < 2 or reader.catalog_id != metadata.catalog_id:
        raise ValueError("Fixed profiling requires at least two selected runs and the checkpoint's catalog")
    read_seconds = perf_counter() - read_started
    preparing = perf_counter()
    rollouts = []
    for run in runs:
        score = run.score()
        if score is None:
            raise ValueError("Fixed profiling requires known remaining-progress scores")
        rollouts.append(_rollout(
            run, score, prepare_episode(run, debug_validation=True), policy_id=metadata.policy_id, reference=None,
            block=options.decisions_per_gradient_block,
        ))
    emit({
        "type": "grpo_profile_input", "policy_id": metadata.policy_id, "manifest_sha256": manifest_digest,
        "history_architecture": model.configuration.history_architecture,
        "execution": _execution_report(model),
        "archive_read_seconds": read_seconds, "preparation_seconds": perf_counter() - preparing,
        "episode_steps": [len(row.steps) for row in rollouts],
        "scene_record_lengths": [len(step.scene.entities) for row in rollouts for step in row.steps],
        "history_record_lengths": [len(step.history_tokens) for row in rollouts for step in row.steps],
    })
    candidates: list[tuple[str, GRPOOptions, JSONObject | None, JSONObject, bool]] = []
    device_budget = _configured_device_budget(fields, model.configuration)
    if optimizer_comparison and configuration:
        optimizer_config = configuration.optimizer_configuration()
        if optimizer_config["kind"] != "muon":
            raise ValueError("Optimizer comparison requires a configured Muon learning rate")
        names = (
            ("adam", {"kind": "adam", "learningRate": optimizer_config["adamWLearningRate"]}),
            ("muon", optimizer_config),
        )
        for name, settings in (*names, *reversed(names)):
            candidates.append((name, options, device_budget, settings, False))
    elif device_batches:
        for budget in (None, {}, {}, None):
            candidates.append(("device_batches", replace(options, decisions_per_gradient_block=32), budget,
                               metadata.optimizer_configuration, False))
    elif device_memory:
        candidates.append(("synchronized_update", options, device_budget, metadata.optimizer_configuration, False))
    elif history_only:
        for adjoint in (False, True, True, False):
            candidates.append(("history", options, device_budget, metadata.optimizer_configuration, adjoint))
    else:
        for block_size in (16, 32, 64):
            candidates.append(("update", replace(options, decisions_per_gradient_block=block_size), device_budget,
                               metadata.optimizer_configuration, False))

    muon_names = muon_parameter_names(model) if optimizer_comparison else frozenset()
    for iteration, (label, candidate, budget, optimizer_config, adjoint) in enumerate(candidates):
        model.load_weights(list(checkpoint.weights.items()), strict=True)
        optimizer = (
            _optimizer(model, metadata, checkpoint.optimizer_state) if device_memory
            else make_optimizer(model, optimizer_config)
        )
        model.host.reset_training_cache(integer(fields, "hostColumnCacheMiB", 64, minimum=0) * _MIB)
        mx.eval(model.parameters(), optimizer.state)
        mx.reset_peak_memory()
        started = perf_counter()
        metrics = train_grpo(
            model, optimizer, [rollouts], options=candidate, device_batch_budget=budget,
            debug_validation=True, history_episode_adjoint=adjoint, profile_device_memory=device_memory is not None,
            compile_history_adjoint=compile_history,
        )
        mx.eval(model.parameters(), optimizer.state)
        device_profile = metrics.device_profile
        report: JSONObject = {
            "type": "grpo_update_profile", "phase": label, "optimizer": optimizer_config["kind"],
            "iteration": iteration, "decisions_per_gradient_block": candidate.decisions_per_gradient_block,
            "history_episode_adjoint": adjoint or compile_history, "configured_multi_episode_device_batches": (
                budget is not None and integer(budget, "maximumEpisodes", 4) > 1
            ),
            "compile_history_adjoint": compile_history,
            "prefetch_training_batches": False,
            "wall_seconds": perf_counter() - started,
            "mlx_peak_active_bytes": max(mx.get_peak_memory(), device_profile.peak_active_bytes if device_profile else 0),
            "mlx_active_bytes": mx.get_active_memory(), "mlx_cache_bytes": mx.get_cache_memory(),
            "metrics": metrics.to_json(), "execution": _execution_report(model), "deviceBatchBudget": budget,
            "hostPreparation": {key: value for key, value in model.host.metrics().items()},
            "hostJit": {key: value for key, value in numba_metrics().items()},
        }
        if device_profile is not None:
            report["device_profile"] = device_profile.to_json()
        if optimizer_comparison:
            report["weight_update_rms"] = _weight_update_rms(model, checkpoint.weights, muon_names)
        emit(report)


def _weight_update_rms(
    model: ScenePolicy, original: dict[str, mx.array], muon_names: frozenset[str],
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
