"""Pipelined lag-1 whole-run training with between-combat RLOO and combat GAE."""

import asyncio
import gc
import json
from collections import Counter, defaultdict, deque
from collections.abc import AsyncGenerator, Callable, Generator, Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, asynccontextmanager, contextmanager, nullcontext, suppress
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
)
from autospire.engine import EffectiveStart, EngineOptions, RunTarget
from autospire.engine.training_vocabulary import (
    checkpoint_vocabulary_metadata,
    numeric_symbol_ids,
    vocabulary_symbols,
)
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject, JSONValue, write_json
from autospire.representation.recipe_steps import RecipeStep
from autospire.rollouts.qualification import GroupPlan
from autospire.rollouts.recipe_collection import NativeEpisodeSteps, RecipeGroupResult, recipe_vocabulary
from autospire.rollouts.trajectory import act_floor_fractions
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
    materialize,
    memory_active,
    memory_cache,
    memory_peak,
    reset_memory_peak,
)
from autospire.training.adaptive_entropy import AdaptiveEntropyState
from autospire.training.adaptive_schedules import AdaptiveScheduleState
from autospire.training.batching import MemoryCalibrator
from autospire.training.checkpoint import (
    CheckpointMetadata,
    ExperimentLock,
    load_checkpoint_tensors,
    load_latest_checkpoint,
    prune_checkpoints,
    remap_checkpoint_vocabulary,
    verify_checkpoint_compatibility,
    verify_checkpoint_tensors,
)
from autospire.training.checkpoint_store import CheckpointStore
from autospire.training.critic_credit import ActClearRates, adaptive_value_weights, terminal_return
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
    prepare_round_work,
    train_rloo,
)
from kernels.torch_device import DeviceExecutor, default_device

if TYPE_CHECKING:
    from autospire.training.optimizing import MoonlightOptimizer as Optimizer

_GC_INTERVAL = 64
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
def _round_json_writer(
    groups_per_round: int, executor: ThreadPoolExecutor,
) -> Generator[Callable[[Path, JSONObject], None]]:
    """Drain evidence before releasing the experiment lock, including on cancellation."""
    pending: deque[Future[None]] = deque()
    # Bound retained metadata to the current round and one lookahead round.
    capacity = 2 * (groups_per_round + 1)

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
    round_plans: list[tuple[Path, GroupPlan]]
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
    act_clear_observations: list[tuple[str, bool, bool, bool]]
    visible_round: VisibleRound
    precomputed: object | None = None
    owner_tag_perm: torch.Tensor | None = None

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

    def release(self) -> None:
        # Drop the trajectory owners explicitly. The capture task may still
        # retain the batch, and free-threaded Python can defer its finalizer.
        for group in self.groups:
            for run in group:
                if isinstance(run.steps, NativeEpisodeSteps):
                    run.steps.release()
        for steps in self.auxiliary:
            if isinstance(steps, NativeEpisodeSteps):
                steps.release()
        self.groups.clear()
        self.auxiliary.clear()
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

    def update(
        self, round_index: int, batch: _OnlineBatch, *, off_policy: bool = False,
        round_options: RLOOOptions | None = None,
    ) -> _RoundUpdate:
        started = perf_counter()
        active_options = self.options if round_options is None else round_options
        try:
            metrics = train_rloo(
                self.model, self.optimizer, batch.groups, options=active_options, auxiliary=batch.auxiliary,
                debug_validation=self.debug_validation, training_memory_budget_bytes=self.memory_budget_bytes,
                visible_round=batch.visible_round, calibrator=self.calibrator, off_policy=off_policy,
                precomputed=batch.precomputed,  # ty: ignore[invalid-argument-type]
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


def _validate_character_experts(model_config: ModelConfig, configuration: TrainingConfig) -> None:
    if model_config.character_experts is None:
        return
    expert_characters = {normalize_character_name(name) for name in model_config.character_experts.characters}
    missing_characters = [
        name for name in configuration.rollout_characters
        if normalize_character_name(name) not in expert_characters
    ]
    if missing_characters:
        raise ValueError(
            f"model.characterExperts.characters is missing rollout characters: {', '.join(missing_characters)}"
        )


def _update_opening_length_ema(
    opening_length_ema: dict[tuple[str, int], float],
    groups: Sequence[RecipeGroupResult],
    round_plans: Sequence[tuple[Path, GroupPlan]],
    decision_budget: int,
) -> None:
    by_opening: dict[tuple[str, int], list[int]] = {}
    for group, (_, plan) in zip(groups, round_plans, strict=True):
        key = (plan.start.character, plan.start.ascension)
        for report in group.reports:
            if report.stop == "budget":
                by_opening.setdefault(key, []).append(decision_budget)
            elif report.policy_decisions is not None:
                by_opening.setdefault(key, []).append(report.policy_decisions)
    for key, counts in by_opening.items():
        mean_dec = sum(counts) / len(counts)
        prev = opening_length_ema.get(key)
        opening_length_ema[key] = mean_dec if prev is None else 0.8 * prev + 0.2 * mean_dec


async def train_online(
    model_path: Path, training_path: Path, experiment: Path, *, emit: Emit, debug_validation: bool = False,
    checkpoint_store: Path | CheckpointMirror | None = None, restored: CheckpointMetadata | None = None,
    checkpoint_every_rounds: int | None = None,
    checkpoint_archive_every_rounds: int | None = None,
    run_id: str | None = None,
    mode: str | None = None,
    commit: str | None = None,
    adjustment_note: str | None = None,
) -> None:
    from autospire.gpu_telemetry import training_gpu

    await train_configured_online(
        ModelConfig.from_json(read_config(model_path)), TrainingConfig.from_json(read_config(training_path)),
        experiment, emit=emit, debug_validation=debug_validation, checkpoint_store=checkpoint_store, restored=restored,
        telemetry=training_gpu(experiment), checkpoint_every_rounds=checkpoint_every_rounds,
        checkpoint_archive_every_rounds=checkpoint_archive_every_rounds,
        run_id=run_id, mode=mode, commit=commit, adjustment_note=adjustment_note,
    )


async def train_configured_online(
    model_config: ModelConfig, configuration: TrainingConfig, experiment: Path,
    *, emit: Emit, debug_validation: bool = False, checkpoint_store: Path | CheckpointMirror | None = None,
    restored: CheckpointMetadata | None = None,
    telemetry: AbstractContextManager[Callable[[], JSONObject] | None] | None = None,
    checkpoint_every_rounds: int | None = None,
    checkpoint_archive_every_rounds: int | None = None,
    run_id: str | None = None,
    mode: str | None = None,
    commit: str | None = None,
    adjustment_note: str | None = None,
) -> None:
    from autospire.rollouts.recipe_collection import RecipeCollector

    fields = configuration.fields
    options = configuration.rloo_options
    memory_budget_mib = configuration.training_memory_budget_mib
    optimizer_config = configuration.optimizer_configuration()
    scheduled = "learningRateSchedule" in optimizer_config
    optimizer_settings: JSONObject = {
        event: optimizer_config[key] for key, event in LEARNING_RATE_SCHEDULE_FIELDS if key in optimizer_config
    }
    optimizer_settings["weight_decay"] = configuration.optimizer.weight_decay
    optimizer_settings["critic_learning_rate_multiplier"] = configuration.optimizer.critic_learning_rate_multiplier
    optimizer_settings["max_grad_norm"] = options.max_grad_norm
    optimizer_settings["critic_max_grad_norm"] = options.critic_max_grad_norm
    model_configuration = model_config.to_json()
    learner_session = uuid4().hex
    checkpoints = experiment / "checkpoints"
    evidence = experiment / "rollouts"
    started = perf_counter()
    concurrency = configuration.rollout.concurrency
    rounds = configuration.rounds
    training_seed = configuration.training_seed
    groups_per_round = configuration.groups_per_round
    group_size = configuration.group_size
    planned_runs = groups_per_round * group_size
    engine_character = configuration.engine.character
    decision_budget = configuration.engine.decision_budget
    _validate_character_experts(model_config, configuration)
    curriculum_enabled = configuration.curriculum is not None
    scheduled_openings = curriculum_enabled or configuration.rollout_characters != (engine_character,)
    store = (
        CheckpointStore(checkpoint_store, experiment, fields)
        if isinstance(checkpoint_store, Path)
        else checkpoint_store
    )
    _configure_memory()

    notify = emit
    with (
        ExperimentLock(experiment),
        telemetry if telemetry is not None else nullcontext() as gpu_snapshot,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="autospire-housekeeper") as housekeeper,
        _round_json_writer(groups_per_round, housekeeper) as write_evidence,
        ThreadPoolExecutor(max_workers=host_workers().host, thread_name_prefix="autospire-host") as host_pool,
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
                checkpoints, model_configuration=model_configuration,
            ))
        else:
            if restored.directory.parent != checkpoints:
                raise ValueError("Restored checkpoint must belong to the locked experiment")
            verify_checkpoint_compatibility(
                restored, model_configuration=model_configuration,
            )
            checkpoint = await run_learner(partial(load_checkpoint_tensors, restored))
        if checkpoint is None and any(evidence.glob("attempt-*")):
            raise ValueError(f"Rollout attempts exist without a published checkpoint in {experiment}")
        attempts = _attempt_directories(evidence)

        engine = EngineOptions.from_config(configuration.engine, command_timing=debug_validation)
        scene_override = (
            model_config.scene_visibility.to_vocab_override()
            if model_config.scene_visibility is not None
            else None
        )
        vocab_overrides = {"scene_policy": scene_override} if scene_override is not None else None
        async with RecipeCollector(
            engine, concurrency=concurrency, critic_inputs=True, host_executor=host_pool,
            vocab_overrides=vocab_overrides,
        ) as collector:
            catalog = await collector.load_catalog()
            vocabulary = recipe_vocabulary(catalog)
            move_id, critic_move_count = await collector.bind_critic_vocabulary(vocabulary)
            checkpoint_vocabulary = checkpoint_vocabulary_metadata(
                vocabulary.message, move_id, critic_move_count,
            )
            critic_settings: JSONObject = {
                "critic_move_vocabulary_id": move_id, "critic_move_count": critic_move_count,
                "critic_value_weight": options.critic_value_weight,
                "critic_lambda": options.critic_lambda,
                "critic_relative_loss_weight": options.critic_relative_loss_weight,
                "combat_lambda": options.combat_lambda,
                "beta_target_ev": options.beta_target_ev,
                "floor_anneal_threshold": options.floor_anneal_threshold,
                "combat_policy_weight": options.combat_policy_weight,
                "between_combat_policy_weight": options.between_combat_policy_weight,
                "critic_trunk_grad_scale": options.critic_trunk_grad_scale,
                "efficiency_penalty": options.efficiency_penalty,
                "ppo_clip_eps": options.ppo_clip_eps,
                "ppo_epochs": options.ppo_epochs,
                **({"target_kl": options.target_kl} if options.target_kl is not None else {}),
                **(
                    {"difference_min_cold_start_rounds": options.difference_min_cold_start_rounds}
                    if options.difference_min_cold_start_rounds is not None
                    else {}
                ),
                "difference_anneal_rounds": options.difference_anneal_rounds,
                "difference_conflict_threshold": options.difference_conflict_threshold,
                **(
                    {"adaptive_entropy": options.adaptive_entropy.to_json()}
                    if options.adaptive_entropy is not None
                    else {}
                ),
            }
            if checkpoint is not None:
                verify_checkpoint_compatibility(checkpoint.metadata, vocabulary=checkpoint_vocabulary)

            vocab_numeric_ids = numeric_symbol_ids(vocabulary.message)

            def make_model() -> RecipePolicy:
                # Each owner starts construction with a local key graph. Sampling has per-slot keys.
                torch.manual_seed(training_seed)
                return recipe_policy(
                    vocabulary.table_size, model_config, critic_move_count=critic_move_count,
                    numeric_symbol_ids=vocab_numeric_ids,
                )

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
                return PolicyVersion(
                    metadata.completed_rounds, metadata.optimizer_updates,
                    metadata.online_policy_id or policy_id(metadata.optimizer_updates),
                )

            model: RecipePolicy
            optimizer: Optimizer
            version = await run_learner(initialize)
            metadata = None if checkpoint is None else checkpoint.metadata
            checkpoint = None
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
                    initial_adaptive_entropy = AdaptiveEntropyState.initial(
                        options.adaptive_entropy,
                        combat_alpha=(
                            options.combat_entropy_weight
                            if options.combat_entropy_weight > 0.0
                            else options.adaptive_entropy.combat_min
                        ),
                        between_combat_alpha=(
                            options.between_combat_entropy_weight
                            if options.between_combat_entropy_weight > 0.0
                            else options.adaptive_entropy.between_combat_min
                        ),
                    )
            initial_adaptive_schedules = (
                AdaptiveScheduleState.from_json(metadata.adaptive_schedule_state)
                if metadata is not None and metadata.adaptive_schedule_state is not None
                else AdaptiveScheduleState.initial()
            )
            training_state = TrainingState(
                version, CurriculumState.initial(configuration) if metadata is None else _resume_curriculum(metadata, configuration),
                learner.ready(), 0 if metadata is None else metadata.evaluated_round,
                None if metadata is None else metadata.evaluation_receipts,
                act_clear_rates=initial_clear_rates,
                adaptive_entropy=initial_adaptive_entropy,
                adaptive_schedules=initial_adaptive_schedules,
            )
            resolved_checkpoint_archive_every_rounds = (
                checkpoint_archive_every_rounds
                if checkpoint_archive_every_rounds is not None
                else configuration.checkpoint_archive_every_rounds
            )
            publisher = CheckpointPublisher(
                directory=checkpoints, mirror=store, learner=learner, emit=emit, model=model, optimizer=optimizer,
                model_configuration=model_configuration, vocabulary=checkpoint_vocabulary,
                optimizer_configuration=optimizer_config, configuration=configuration, local=metadata, confirmed=restored,
                checkpoint_every_rounds=(
                    checkpoint_every_rounds
                    if checkpoint_every_rounds is not None
                    else configuration.checkpoint_every_rounds
                ),
                checkpoint_archive_every_rounds=resolved_checkpoint_archive_every_rounds,
            )
            if metadata is None:
                await publisher.publish(training_state, "initial")
            else:
                await run_learner(partial(prune_checkpoints, metadata))

            target_width = configuration.rollout.target_batch_width
            def make_actor() -> RecipeActor:
                return RecipeActor(
                    make_model, width=min(target_width, concurrency), concurrency=concurrency,
                    wait_seconds=configuration.rollout.wait_seconds,
                    work_limit=configuration.rollout.work_limit,
                )

            async with make_actor() as actor, _round_gc() as collect_between_rounds:
                if model.device.type == "cuda":
                    from autospire.runtime import require_free_threaded_runtime

                    require_free_threaded_runtime()
                visible_slots = tuple([
                    await actor.run(lambda: VisibleRound(
                        model.device, model.entities.width, planned_runs * 4096,
                    ))
                    for _ in range(2)
                ])
                memory_calibrator: MemoryCalibrator | None = None
                plan_grad_bytes = 4 * sum(p.numel() for p in model.parameters() if p.requires_grad)
                if model.device.type == "cuda":
                    memory_calibrator = model.training_memory(0, plan_grad_bytes).make_calibrator()
                plan_memory = replace(
                    model.training_memory(0, plan_grad_bytes), calibrator=memory_calibrator,
                )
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
                resolved_checkpoint_every_rounds = (
                    checkpoint_every_rounds
                    if checkpoint_every_rounds is not None
                    else configuration.checkpoint_every_rounds
                )
                emit({
                    "type": "rloo_started", "policy_id": version.policy_id,
                    **({"mode": mode} if mode is not None else {}),
                    **({"run_id": run_id} if run_id is not None else {}),
                    **({"commit": commit} if commit is not None else {}),
                    **({"adjustment_note": adjustment_note} if adjustment_note else {}),
                    "experiment_dir": str(experiment.resolve()), "rounds": rounds,
                    "groups_per_round": groups_per_round, "group_size": group_size, "training_seed": str(training_seed),
                    "learning_rate": configuration.optimizer.learning_rate, "character": engine_character,
                    "ascension": configuration.engine.ascension,
                    "completed_rounds": version.completed_rounds,
                    "precision": model_config.precision,
                    **({"rollout_characters": list(configuration.rollout_characters)} if scheduled_openings else {}),
                    "model_configuration": model_configuration,
                    "rollout_concurrency": concurrency,
                    "training_memory_budget_mib": memory_budget_mib,
                    "optimizer_updates": version.optimizer_updates,
                    "difference_weight": options.difference_weight,
                    "difference_grad_cap": options.difference_grad_cap,
                    "scene_encoder_ema_decay": options.scene_encoder_ema_decay,
                    "checkpoint_every_rounds": resolved_checkpoint_every_rounds,
                    "checkpoint_archive_every_rounds": resolved_checkpoint_archive_every_rounds,
                    "parameter_count": sum(value.numel() for value in model.parameters()),
                    **(
                        {"active_parameter_count": model.active_parameter_count()}
                        if model_config.character_experts is not None else {}
                    ),
                    "elapsed_seconds": perf_counter() - started,
                    "combat_entropy_weight": options.combat_entropy_weight,
                    "between_combat_entropy_weight": options.between_combat_entropy_weight,
                    **({"advantage_norm_floor": options.advantage_norm_floor}
                       if options.advantage_norm_floor is not None else {}),
                    **({"logit_softcap": model_config.logit_softcap} if model_config.logit_softcap is not None else {}),
                    **optimizer_settings,
                    **critic_settings,
                })
                installed: str | None = None
                installed_event: torch.cuda.Event | None = None

                owner_tag_gen = torch.Generator(device="cpu")
                owner_tag_gen.manual_seed((training_seed + 1) & 0x7FFFFFFF)

                async def install(behavior: TrainingState, *, shuffle_owner_tags: bool = False) -> None:
                    nonlocal installed, installed_event
                    if shuffle_owner_tags:
                        model.scene_encoder.shuffle_owner_tag_perm(owner_tag_gen)
                    if installed != behavior.version.policy_id or shuffle_owner_tags:
                        def load() -> torch.cuda.Event | None:
                            # No optimizer step can run during collection. Copy directly from the
                            # idle Learner into the Actor's stable CUDA graph buffers.
                            if behavior.ready is not None:
                                torch.cuda.current_stream().wait_event(behavior.ready)
                            install_actor_weights(actor.model, model)
                            return torch.cuda.current_stream().record_event() if learner.stream is not None else None

                        installed_event = await actor.run(load)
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
                        saved_perm = await actor.run(lambda: actor.model.scene_encoder.owner_tag_perm.detach().cpu().clone())
                        await actor.run(
                            lambda: actor.model.scene_encoder.set_owner_tag_perm(
                                torch.arange(actor.model.scene_encoder.owner_tag_perm.numel(), dtype=torch.long)
                            )
                        )
                        try:
                            reports = await evaluate_recipes(
                                experiment, current.version, actor, vocabulary, configuration, emit,
                                targets=current.curriculum.evaluation_targets() if scheduled_openings else (None,),
                                collector=collector, concurrency=concurrency, receipts=receipts,
                            )
                        finally:
                            await actor.run(lambda: actor.model.scene_encoder.set_owner_tag_perm(saved_perm))
                        training_state, promoted = _evaluated_state(current, reports, emit, curriculum_enabled)
                    except (Exception, asyncio.CancelledError) as error:
                        training_state = replace(current, evaluation_receipts=receipts or None)
                        # Cancellation is published after sealing the Actor in the outer handler.
                        if not isinstance(error, asyncio.CancelledError):
                            await publisher.publish(training_state, "evaluation_error")
                        raise
                    await publisher.publish_if_due(training_state, final=completed == rounds, promoted=promoted)

                process_peak = memory_peak()
                opening_length_ema: dict[tuple[str, int], float] = {}

                async def capture_rollouts(
                    round_index: int, behavior: TrainingState, slot_visible: VisibleRound,
                ) -> _CaptureOutput:
                    capture_start = perf_counter()
                    actor.reset_metrics()
                    actor.set_width(min(target_width, concurrency))
                    behavior_id = behavior.version.policy_id
                    attempt = next(attempts)
                    write_json(attempt / "attempt.json", {
                        "round": round_index, "behavior_policy_id": behavior_id,
                        "behavior_optimizer_updates": behavior.version.optimizer_updates,
                    })
                    emit({"type": "rloo_round_started", "round": round_index, "planned_runs": planned_runs})
                    await actor.run(slot_visible.begin)
                    actor.visible_round = slot_visible
                    targets = (behavior.curriculum.targets(round_index, groups_per_round)
                               if scheduled_openings else (None,) * groups_per_round)
                    openings = [
                        (f"GRP-{training_seed:X}-{round_index}-{index}", target)
                        for index, target in enumerate(targets, 1)
                    ]
                    plans = await collector.prepare_round(
                        openings, group_size, policy_id=behavior_id, policy_seed=training_seed,
                    )
                    round_plans = [(attempt / f"group-{index}", plan) for index, plan in enumerate(plans, 1)]
                    opening_priority = (
                        behavior.curriculum.frontier_mean_decisions() if curriculum_enabled else opening_length_ema
                    )
                    collection = await collector.collect_recipe_round(
                        round_plans, vocabulary=vocabulary, write_summary=write_evidence,
                        decision_budget=decision_budget, policy_id=behavior_id,
                        actor=actor, rollout_concurrency=concurrency, debug_validation=debug_validation,
                        on_slot_finished=lambda completed, round_index=round_index: emit({
                            "type": "rloo_rollout_progress", "round": round_index,
                            "completed_runs": completed, "planned_runs": planned_runs,
                        }),
                        opening_priority=opening_priority,
                    )
                    if not curriculum_enabled:
                        _update_opening_length_ema(opening_length_ema, collection.groups, round_plans, decision_budget)
                    def _seal_and_metrics() -> tuple[JSONObject, torch.Tensor]:
                        slot_visible.seal()
                        perm = actor.model.scene_encoder.owner_tag_perm.detach().cpu().clone()
                        return actor.model.scene_compile_metrics(), perm

                    capture_compile, captured_perm = await actor.run(_seal_and_metrics)
                    actor.visible_round = None
                    batch_stats = actor.metrics()
                    batch_stats["native_pool_cumulative"] = collection.native_stats
                    return _CaptureOutput(
                        round_index, behavior, attempt, capture_start, perf_counter(),
                        batch_stats, capture_compile, collection.groups, round_plans, slot_visible,
                        owner_tag_perm=captured_perm,
                    )

                async def finalize_capture(raw: _CaptureOutput) -> _OnlineBatch:
                    # Run pure-CPU round aggregation and RLOO episode/shape planning
                    # on the host executor so they overlap with the prior round's Learner update.
                    events: list[JSONValue] = []

                    def _finalize_and_plan() -> tuple[
                        list[list[Rollout[RecipeStep]]],
                        list[Sequence[RecipeStep]],
                        list[str],
                        JSONObject,
                        list[CurriculumObservation],
                        list[tuple[str, bool, bool, bool]],
                        object | None,
                    ]:
                        groups, auxiliary, sources, summary, observations, act_clear_obs = _round_objectives(
                            raw.groups, raw.round_plans,
                            round_index=raw.round_index, emit=events.append, track_curriculum=curriculum_enabled,
                            decision_budget=decision_budget,
                            act_clear_rates=raw.behavior.act_clear_rates,
                            floor_anneal_threshold=options.floor_anneal_threshold,
                            efficiency_penalty=options.efficiency_penalty,
                        )
                        plan_opts = _round_options(
                            raw.round_index, options, raw.behavior.adaptive_entropy, raw.behavior.adaptive_schedules,
                        )
                        precomputed: object | None = None
                        if groups or (plan_opts.difference_enabled and auxiliary):
                            precomputed = prepare_round_work(
                                model, groups, auxiliary, plan_opts,
                                debug_validation=debug_validation, memory=plan_memory,
                            )
                        return groups, auxiliary, sources, summary, observations, act_clear_obs, precomputed

                    groups, auxiliary, sources, summary, observations, act_clear_obs, precomputed = (
                        await asyncio.get_running_loop().run_in_executor(
                            collector._host_executor, _finalize_and_plan,
                        )
                    )
                    for event in events:
                        emit(event)
                    return _OnlineBatch(
                        raw.behavior.version, raw.attempt, raw.started, raw.ready,
                        summary, raw.batching, raw.scene_compile, groups, auxiliary, sources,
                        observations, act_clear_obs,
                        raw.visible_round, precomputed=precomputed, owner_tag_perm=raw.owner_tag_perm,
                    )

                executor = _RoundExecutor(
                    model=model, optimizer=optimizer, options=options, scheduled=scheduled,
                    debug_validation=debug_validation, memory_budget_bytes=memory_budget_mib * _MIB,
                    calibrator=memory_calibrator, host_executor=host_pool,
                )
                releasing: asyncio.Future[None] | None = None

                async def commit(round_index: int, state: TrainingState, batch: _OnlineBatch) -> TrainingState:
                    nonlocal installed_event, last_commit, process_peak, releasing
                    current = state.version
                    update_lag = current.optimizer_updates - batch.behavior.optimizer_updates
                    round_lag = current.completed_rounds - batch.behavior.completed_rounds
                    if not (0 <= update_lag <= options.ppo_epochs and 0 <= round_lag <= 1):
                        raise ValueError("Training batch exceeded configured asyncPipelineLag")
                    off_policy = current.optimizer_updates != batch.behavior.optimizer_updates
                    summary = batch.summary

                    round_opts = _round_options(
                        round_index, options, state.adaptive_entropy, state.adaptive_schedules,
                    )
                    if not batch.groups and (not round_opts.difference_enabled or not any(
                        steps.has_any_visible_targets if isinstance(steps, NativeEpisodeSteps)
                        else any(step.has_visible_targets for step in steps)
                        for steps in batch.auxiliary
                    )):
                        raise ValueError("No eligible RLOO group or usable successor targets")

                    emit({"type": "rloo_update_started", "round": round_index,
                          "valid_runs": summary["valid_runs"], "mean_progress": summary["mean_progress"]})

                    wait_event = installed_event
                    installed_event = None

                    def _run_update() -> _RoundUpdate:
                        if wait_event is not None:
                            torch.cuda.current_stream().wait_event(wait_event)
                        if batch.owner_tag_perm is not None:
                            model.scene_encoder.set_owner_tag_perm(batch.owner_tag_perm)
                        return executor.update(
                            round_index, batch, off_policy=off_policy, round_options=round_opts,
                        )

                    result = await run_learner(_run_update)
                    metrics, update_seconds = result.metrics, result.seconds
                    batch.record_update(metrics, update_seconds, memory_calibrator, debug_validation=debug_validation)
                    if gpu_snapshot is not None:
                        summary["gpu"] = gpu_snapshot()
                    cpu_util = cpu_sampler.sample()
                    if cpu_util is not None:
                        summary["cpu_utilization"] = cpu_util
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
                        "summary": summary,
                    })
                    step_delta = metrics.optimizer_steps_performed if metrics.optimizer_steps_performed else int(metrics.did_update)
                    updates = current.optimizer_updates + step_delta
                    next_clear_rates = state.act_clear_rates or ActClearRates.initial()
                    for char, a1, a2, vic in batch.act_clear_observations:
                        next_clear_rates = next_clear_rates.observe(
                            char, cleared_act1=a1, cleared_act2=a2, victory=vic,
                        )
                    next_adaptive_entropy = (
                        state.adaptive_entropy.update(
                            combat_normalized_entropy=metrics.combat_normalized_entropy,
                            between_combat_normalized_entropy=metrics.between_combat_normalized_entropy,
                        )
                        if state.adaptive_entropy is not None
                        else None
                    )
                    next_adaptive_schedules = state.adaptive_schedules.update(
                        round_index,
                        diff_grad_cos=metrics.difference_grad_cos,
                        diff_grad_conflict=metrics.difference_grad_conflict_fraction,
                        critic_ev=metrics.critic_explained_variance,
                        progress_evs=_extract_progress_evs(metrics.credit_diagnostics),
                        min_cold_start_rounds=options.difference_min_cold_start_rounds,
                        conflict_threshold=options.difference_conflict_threshold,
                    )
                    updated = replace(
                        state,
                        version=PolicyVersion(round_index, updates, policy_id(updates) if metrics.did_update else current.policy_id),
                        curriculum=state.curriculum.observe(batch.curriculum_observations),
                        ready=learner.ready(),
                        evaluation_receipts=None,
                        act_clear_rates=next_clear_rates,
                        adaptive_entropy=next_adaptive_entropy,
                        adaptive_schedules=next_adaptive_schedules,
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
                    # Clear the double-buffered VisibleRound synchronously before
                    # releasing CPU trajectories asynchronously so round N+2's
                    # capture cannot race with clear() on the same slot.
                    batch.visible_round.clear()
                    # Only the CPU trajectories remain. Drop them on a dedicated
                    # reclaim thread so the Learner and next round never wait.
                    if releasing is not None:
                        await releasing
                        releasing = None
                    releasing = asyncio.get_running_loop().run_in_executor(housekeeper, batch.release)
                    return updated

                async def seal_graphs() -> None:
                    def seal() -> torch.cuda.Event | None:
                        actor.model.scene.seal_cuda_graphs()
                        return torch.cuda.current_stream().record_event() if learner.stream is not None else None

                    sealed = await actor.run(seal)
                    if sealed is not None:
                        assert learner.stream is not None
                        learner.stream.wait_event(sealed)

                from autospire.gpu_telemetry import CpuUtilizationSampler

                cpu_sampler = CpuUtilizationSampler()
                committing: asyncio.Task[TrainingState] | None = None
                async def drain_commit() -> None:
                    nonlocal committing, training_state
                    if committing is not None:
                        training_state = await asyncio.shield(committing)
                        committing = None

                async def drain_releasing() -> None:
                    nonlocal releasing
                    if releasing is not None:
                        await releasing
                        releasing = None

                try:
                    await evaluate()
                    last_commit = perf_counter()
                    cpu_sampler.sample()
                    await install(training_state, shuffle_owner_tags=True)
                    actor_behavior = training_state
                    for round_index in range(version.completed_rounds + 1, rounds + 1):
                        if committing is not None and _evaluation_due(configuration, round_index - 1):
                            await drain_commit()
                            await drain_releasing()
                            await evaluate()
                            cpu_sampler.sample()
                            await install(training_state, shuffle_owner_tags=True)
                            actor_behavior = training_state
                        slot_visible = visible_slots[round_index % 2]
                        raw = await capture_rollouts(round_index, actor_behavior, slot_visible)
                        batch = await finalize_capture(raw)
                        await drain_commit()
                        if collect_between_rounds and round_index < rounds and round_index % _GC_INTERVAL == 0:
                            await drain_releasing()
                            gc.collect()
                        await install(training_state, shuffle_owner_tags=True)
                        actor_behavior = training_state
                        committing = asyncio.create_task(commit(round_index, training_state, batch))
                        del batch
                    await drain_commit()
                    await drain_releasing()
                    await evaluate()
                except asyncio.CancelledError:
                    emit({"type": "rloo_stopping"})
                    if committing is not None:
                        # A learner thread can still mutate the optimizer after cancellation.
                        training_state = await committing
                    # Cancellation can leave a serial capture executing on the device thread.
                    await seal_graphs()
                    for slot_v in visible_slots:
                        slot_v.clear()
                    await publisher.publish(training_state, "interrupt")
                    raise
                finally:
                    if committing is not None:
                        with suppress(BaseException):
                            await committing
                    if releasing is not None:
                        await releasing
                    for slot_v in visible_slots:
                        slot_v.clear()
                    await publisher.close()


@dataclass(slots=True)
class _OpeningOutcomes:
    planned_runs: int = 0
    valid_runs: int = 0
    wins: int = 0
    act1_boss_wins: int = 0
    act2_boss_wins: int = 0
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
    mean_decisions: float | None = None
    act2_boss_wins: int = 0


def _extract_progress_evs(
    credit_diagnostics: JSONObject,
) -> tuple[float | None, float | None, float | None, float | None] | None:
    by_progress = credit_diagnostics.get("by_progress")
    if not isinstance(by_progress, dict):
        return None
    vals: list[float | None] = []
    for label in ("0-5%", "5-15%", "15-50%", "50%+"):
        bucket = by_progress.get(label)
        ev = bucket.get("critic_explained_variance") if isinstance(bucket, dict) else None
        vals.append(float(ev) if isinstance(ev, (int, float)) and not isinstance(ev, bool) else None)
    return (vals[0], vals[1], vals[2], vals[3])


def _round_options(
    round_index: int,
    options: RLOOOptions,
    adaptive_entropy: AdaptiveEntropyState | None,
    adaptive_schedules: AdaptiveScheduleState | None = None,
) -> RLOOOptions:
    schedules = adaptive_schedules if adaptive_schedules is not None else AdaptiveScheduleState.initial()
    eff_diff_w = schedules.effective_difference_weight(
        round_index,
        base_weight=options.difference_weight,
        min_cold_start_rounds=options.difference_min_cold_start_rounds,
        anneal_rounds=options.difference_anneal_rounds,
    )
    eff_critic_lambda = schedules.effective_critic_lambda(options.critic_lambda)
    progress_betas = schedules.progress_betas(target_ev=options.beta_target_ev)
    combat_ent = adaptive_entropy.combat_alpha if adaptive_entropy is not None else options.combat_entropy_weight
    between_ent = (
        adaptive_entropy.between_combat_alpha
        if adaptive_entropy is not None
        else options.between_combat_entropy_weight
    )
    if (
        eff_diff_w == options.difference_weight
        and eff_critic_lambda == options.critic_lambda
        and progress_betas == options.progress_betas
        and combat_ent == options.combat_entropy_weight
        and between_ent == options.between_combat_entropy_weight
    ):
        return options
    return replace(
        options,
        difference_weight=eff_diff_w,
        critic_lambda=eff_critic_lambda,
        progress_betas=progress_betas,
        combat_entropy_weight=combat_ent,
        between_combat_entropy_weight=between_ent,
    )


def _round_objectives(
    collections: Sequence[RecipeGroupResult], plans: Sequence[tuple[Path, GroupPlan]], *,
    round_index: int, emit: Emit, track_curriculum: bool,
    decision_budget: int = 1500,
    act_clear_rates: ActClearRates | None = None,
    floor_anneal_threshold: float = 0.45,
    efficiency_penalty: float = 0.03,
) -> tuple[
    list[list[Rollout[RecipeStep]]],
    list[Sequence[RecipeStep]],
    list[str],
    JSONObject,
    list[CurriculumObservation],
    list[tuple[str, bool, bool, bool]],
]:
    groups: list[list[Rollout[RecipeStep]]] = []
    auxiliary: list[Sequence[RecipeStep]] = []
    sources: list[str] = []
    outcomes: list[_GroupOutcome] = []
    act_clear_obs: list[tuple[str, bool, bool, bool]] = []
    for (directory, plan), collection in zip(plans, collections, strict=True):
        group = _group_objectives(
            directory, plan, collection, outcomes, auxiliary, sources,
            act_clear_obs=act_clear_obs,
            decision_budget=decision_budget,
            act_clear_rates=act_clear_rates,
            floor_anneal_threshold=floor_anneal_threshold,
            efficiency_penalty=efficiency_penalty,
        )
        if collection.scores is not None:
            groups.append(group)
    summary, observations = _round_summary(
        outcomes, round_index=round_index, emit=emit, track_curriculum=track_curriculum,
    )
    summary.update({
        "terminal_runs": sum(report.stop == "terminal" for group in collections for report in group.reports),
        "budget_exhausted": sum(report.stop == "budget" for group in collections for report in group.reports),
    })
    return groups, auxiliary, sources, summary, observations, act_clear_obs


def _group_objectives(
    directory: Path, plan: GroupPlan, collection: RecipeGroupResult, outcomes: list[_GroupOutcome],
    auxiliary: list[Sequence[RecipeStep]], sources: list[str] | None = None,
    *,
    act_clear_obs: list[tuple[str, bool, bool, bool]] | None = None,
    decision_budget: int = 1500,
    act_clear_rates: ActClearRates | None = None,
    floor_anneal_threshold: float = 0.45,
    efficiency_penalty: float = 0.03,
) -> list[Rollout[RecipeStep]]:
    scores = []
    group_floors = FloorStats()
    group_wins = group_act1_boss_wins = group_act2_boss_wins = group_decisions = 0
    group = []
    eligible = collection.scores is not None
    r1, r2, r3 = act_clear_rates.rates(plan.start.character) if act_clear_rates is not None else (0.0, 0.0, 0.0)
    value_weights = adaptive_value_weights(
        r1, r2, r3, floor_anneal_threshold=floor_anneal_threshold,
    )
    for report, episode in zip(collection.reports, collection.episodes, strict=True):
        if report.failure_code is not None or report.score is None:
            if episode is not None:
                auxiliary.append(episode.steps)
            continue
        assert episode is not None and episode.progress is not None
        victory = bool(episode.outcome.victory_score)
        boss_cleared = (
            episode.progress.bosses_by_act[0] > 0,
            episode.progress.bosses_by_act[1] > 0,
            victory,
        )
        final_floors = act_floor_fractions(episode.progress, victory=victory)
        reward = terminal_return(
            boss_cleared, final_floors, len(episode.steps), decision_budget, value_weights,
            efficiency_penalty=efficiency_penalty,
        )
        if act_clear_obs is not None:
            act_clear_obs.append((plan.start.character, boss_cleared[0], boss_cleared[1], victory))
        scores.append(reward)
        group_wins += int(victory)
        group_act1_boss_wins += int(boss_cleared[0])
        group_act2_boss_wins += int(boss_cleared[1])
        group_floors.add(sum(episode.progress.floors_by_act))
        group_decisions += len(episode.steps)
        if eligible:
            group.append(Rollout(
                episode.steps, reward, episode.behavior_logps,
                critic_inputs=episode.critic_inputs, critic_credit=episode.critic_credit,
                boss_cleared=boss_cleared,
                final_floor_fractions=final_floors,
                value_weights=value_weights,
                victory=victory, character=plan.start.character,
            ))
            if sources is not None:
                sources.append(episode.run_id)
        else:
            auxiliary.append(episode.steps)
    mean_dec = group_decisions / len(scores) if scores else None
    outcomes.append(_GroupOutcome(
        directory, plan.start, len(collection.reports), eligible, scores, group_wins, group_act1_boss_wins,
        group_floors, mean_dec, act2_boss_wins=group_act2_boss_wins,
    ))
    return group


def _round_summary(
    outcomes: Sequence[_GroupOutcome], *, round_index: int, emit: Emit, track_curriculum: bool,
) -> tuple[JSONObject, list[CurriculumObservation]]:
    eligible_sizes: list[int] = []
    all_scores: list[float] = []
    eligible_sds: list[float] = []
    observations: list[CurriculumObservation] = []
    floors = FloorStats()
    by_opening: defaultdict[tuple[str, int], _OpeningOutcomes] = defaultdict(_OpeningOutcomes)
    planned_runs = wins = act1_boss_wins = act2_boss_wins = 0
    for index, result in enumerate(outcomes, 1):
        directory, start, eligible = result.directory, result.start, result.eligible
        scores, group_floors = result.scores, result.floors
        group_wins, group_act1_boss_wins, group_act2_boss_wins = (
            result.wins, result.act1_boss_wins, result.act2_boss_wins,
        )
        opening = by_opening[start.character, start.ascension]
        group_sd = pstdev(scores) if len(scores) > 1 else None
        planned_runs += result.planned_runs
        wins += group_wins
        act1_boss_wins += group_act1_boss_wins
        act2_boss_wins += group_act2_boss_wins
        opening.planned_runs += result.planned_runs
        opening.valid_runs += len(scores)
        opening.wins += group_wins
        opening.act1_boss_wins += group_act1_boss_wins
        opening.act2_boss_wins += group_act2_boss_wins
        floors.merge(group_floors)
        opening.floors.merge(group_floors)
        all_scores.extend(scores)
        emit({
            "type": "rloo_group", "round": round_index, "group": index, "eligible": eligible,
            "path": str(directory), "game_seed": start.seed,
            "character": start.character, "ascension": start.ascension,
            "planned_runs": result.planned_runs, "valid_runs": len(scores), "wins": group_wins,
            "act1_boss_wins": group_act1_boss_wins, "act2_boss_wins": group_act2_boss_wins,
            "mean_progress": sum(scores) / len(scores) if scores else None,
            "score_sd": group_sd, **group_floors.to_json(),
        })
        if eligible:
            assert group_sd is not None
            eligible_sizes.append(len(scores))
            eligible_sds.append(group_sd)
        if track_curriculum:
            observations.append(CurriculumObservation(
                RunTarget(start.character, start.ascension), group_wins, len(scores), result.mean_decisions,
            ))
    summary: JSONObject = {
        "planned_runs": planned_runs, "valid_runs": len(all_scores), "wins": wins,
        "act1_boss_wins": act1_boss_wins, "act2_boss_wins": act2_boss_wins,
        **floors.to_json(),
        "by_opening": [
            {"character": character, "ascension": ascension, "planned_runs": opening.planned_runs,
             "valid_runs": opening.valid_runs, "wins": opening.wins, "act1_boss_wins": opening.act1_boss_wins,
             "act2_boss_wins": opening.act2_boss_wins,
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
    return settings is not None and completed_rounds > 0 and completed_rounds % settings.every_rounds == 0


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
    curriculum, blocked = state.curriculum.advance_with_report(results)
    for item in blocked:
        emit({
            "type": "rloo_curriculum_promotion_blocked",
            "round": completed,
            "character": item.character,
            "policy_id": state.version.policy_id,
            "ascension": item.ascension,
            "wins": item.wins,
            "verified": item.verified,
            "attempts": item.attempts,
        })
    promoted = False
    act_clear_rates = state.act_clear_rates
    for before, after in zip(targets, curriculum.evaluation_targets(), strict=True):
        if before.ascension != after.ascension:
            promoted = True
            if act_clear_rates is not None:
                act_clear_rates = act_clear_rates.reset_character(before.character)
            wins, _, attempts = results[before.character]
            emit({
                "type": "rloo_curriculum_promoted", "round": completed, "character": before.character,
                "policy_id": state.version.policy_id,
                "previous_ascension": before.ascension, "ascension": after.ascension,
                "wins": wins, "attempts": attempts,
            })
    return replace(
        state, curriculum=curriculum, evaluated_round=completed, evaluation_receipts=None,
        act_clear_rates=act_clear_rates,
    ), promoted
