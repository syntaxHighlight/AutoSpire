"""Pipelined lag-1 whole-run training with between-combat RLOO and combat GAE."""

import asyncio
import gc
import json
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, nullcontext, suppress
from dataclasses import replace
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from threading import Lock
from time import perf_counter
from uuid import uuid4

import numpy as np
import torch

from autospire.config import (
    ModelConfig,
    TrainingConfig,
    normalize_character_name,
    read_config,
    validate_rl_training_config,
)
from autospire.engine import EngineOptions, RunTarget, probe_start
from autospire.engine.training_vocabulary import checkpoint_vocabulary_metadata, numeric_symbol_ids
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject, JSONValue, write_json
from autospire.representation.recipe_steps import RecipeStep
from autospire.rollouts.qualification import GroupPlan, online_policy_seed
from autospire.rollouts.recipe_collection import recipe_vocabulary
from autospire.rollouts.streaming_pool import StreamingRolloutPool, WeightEpoch
from autospire.torch_model.actor_graph import install_actor_weights
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy
from autospire.training import TRANSIENT_TRAINING_EVENT_TYPES
from autospire.training._support import (
    _MIB,
    Emit,
    _configure_memory,
    memory_active,
    memory_cache,
    memory_peak,
    reset_memory_peak,
)
from autospire.training.batching import MemoryCalibrator
from autospire.training.checkpoint import (
    CheckpointMetadata,
    ExperimentLock,
    prune_checkpoints,
    verify_checkpoint_compatibility,
)
from autospire.training.checkpoint_store import CheckpointStore
from autospire.training.curriculum import merge_cascade_decision
from autospire.training.evaluate import evaluate_recipes, evaluation_summary, fixed_targets
from autospire.training.failure_bank import FailureBank
from autospire.training.online_outcomes import (
    _committed_state,
    _evaluated_state,
    _evaluation_already_completed,
    _evaluation_due,
    _round_objectives,
    _round_options,
    _update_opening_length_ema,
)
from autospire.training.online_runtime import (
    _attempt_directories,
    _CaptureOutput,
    _derive_owner_tag_perm,
    _initial_training_state,
    _initialize_learner_state,
    _load_restored_checkpoint,
    _OnlineBatch,
    _round_gc,
    _round_json_writer,
    _RoundExecutor,
    _RoundUpdate,
    _started_event,
    _write_model_graph_preview,
)
from autospire.training.publication import CheckpointMirror, CheckpointPublisher, TrainingState
from autospire.training.rloo import Rollout, _proximal_mode, prepare_round_work, train_rloo
from kernels.torch_device import DeviceExecutor, default_device

_GC_INTERVAL = 64


def _round_targets(
    targets: Sequence[RunTarget], round_index: int, groups_per_round: int,
) -> tuple[RunTarget, ...]:
    """Continue the same round-robin sequence after resume, even for partial rotations."""
    start = (round_index - 1) * groups_per_round
    return tuple(targets[index % len(targets)] for index in range(start, start + groups_per_round))


def _targets_slice(
    targets: Sequence[RunTarget], start_index: int, count: int,
) -> tuple[RunTarget, ...]:
    return tuple(targets[index % len(targets)] for index in range(start_index, start_index + count))


async def train_online(
    model_path: Path, training_path: Path, experiment: Path, *, emit: Emit, debug_validation: bool = False,
    checkpoint_store: Path | CheckpointMirror | None = None, restored: CheckpointMetadata | None = None,
    init_from: CheckpointMetadata | None = None,
    init_from_source: str | None = None,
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
        init_from=init_from, init_from_source=init_from_source,
        telemetry=training_gpu(experiment), checkpoint_every_rounds=checkpoint_every_rounds,
        checkpoint_archive_every_rounds=checkpoint_archive_every_rounds,
        run_id=run_id, mode=mode, commit=commit, adjustment_note=adjustment_note,
    )


async def train_configured_online(
    model_config: ModelConfig, configuration: TrainingConfig, experiment: Path,
    *, emit: Emit, debug_validation: bool = False, checkpoint_store: Path | CheckpointMirror | None = None,
    restored: CheckpointMetadata | None = None,
    init_from: CheckpointMetadata | None = None,
    init_from_source: str | None = None,
    telemetry: AbstractContextManager[Callable[[], JSONObject] | None] | None = None,
    checkpoint_every_rounds: int | None = None,
    checkpoint_archive_every_rounds: int | None = None,
    run_id: str | None = None,
    mode: str | None = None,
    commit: str | None = None,
    adjustment_note: str | None = None,
) -> None:
    from autospire.gpu_telemetry import CpuUtilizationSampler
    from autospire.rollouts.recipe_collection import RecipeCollector

    if restored is not None and init_from is not None:
        raise ValueError("Cannot combine a resumed checkpoint with --init-from")
    validate_rl_training_config(model_config, configuration)
    options = configuration.rloo_options
    memory_budget_mib = configuration.training_memory_budget_mib
    optimizer_config = configuration.optimizer_configuration()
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
    decision_budget = configuration.engine.decision_budget
    fixed_openings = fixed_targets(configuration)
    store = (
        CheckpointStore(checkpoint_store, experiment, configuration.fields)
        if isinstance(checkpoint_store, Path)
        else checkpoint_store
    )
    _configure_memory()

    notify = emit
    with (
        ExperimentLock(experiment),
        telemetry if telemetry is not None else nullcontext() as gpu_snapshot,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="autospire-housekeeper") as housekeeper,
        _round_json_writer(housekeeper) as write_evidence,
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

        checkpoint = await _load_restored_checkpoint(
            checkpoints, evidence, experiment,
            model_configuration=model_configuration, restored=restored, learner=learner,
        )
        if init_from is not None:
            if checkpoint is not None:
                raise ValueError(f"Cannot use --init-from on an experiment that already has checkpoints: {experiment}")
            verify_checkpoint_compatibility(init_from, model_configuration=model_configuration)
        attempts = _attempt_directories(evidence)

        engine = EngineOptions.from_config(configuration.engine)
        async with RecipeCollector(
            engine, concurrency=concurrency, critic_inputs=True, host_executor=host_pool,
        ) as collector:
            catalog = await collector.load_catalog()
            vocabulary = recipe_vocabulary(catalog)
            move_id, critic_move_count = await collector.bind_critic_vocabulary(vocabulary)
            checkpoint_vocabulary = checkpoint_vocabulary_metadata(
                vocabulary.message, move_id, critic_move_count,
            )
            if checkpoint is not None:
                verify_checkpoint_compatibility(checkpoint.metadata, vocabulary=checkpoint_vocabulary)
            if init_from is not None:
                verify_checkpoint_compatibility(init_from, vocabulary=checkpoint_vocabulary)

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

            model, optimizer, version, ema = await run_learner(partial(
                _initialize_learner_state, make_model, checkpoint,
                vocabulary=vocabulary, move_id=move_id, critic_move_count=critic_move_count,
                checkpoint_vocabulary=checkpoint_vocabulary, optimizer_config=optimizer_config,
                policy_id=policy_id, emit=emit, ema_decay=options.ema_decay, init_from=init_from,
            ))
            await run_learner(partial(model.enable_torch_compile, include_critic=True))
            metadata = None if checkpoint is None else checkpoint.metadata
            checkpoint = None
            training_state = _initial_training_state(version, metadata, learner.ready(), configuration)

            resolved_checkpoint_every = (
                checkpoint_every_rounds if checkpoint_every_rounds is not None else configuration.checkpoint_every_rounds
            )
            resolved_checkpoint_archive = (
                checkpoint_archive_every_rounds
                if checkpoint_archive_every_rounds is not None
                else configuration.checkpoint_archive_every_rounds
            )
            publisher = CheckpointPublisher(
                directory=checkpoints, mirror=store, learner=learner, emit=emit, model=model, optimizer=optimizer,
                ema=ema,
                model_configuration=model_configuration, vocabulary=checkpoint_vocabulary,
                optimizer_configuration=optimizer_config, configuration=configuration, local=metadata, confirmed=restored,
                checkpoint_every_rounds=resolved_checkpoint_every,
                checkpoint_archive_every_rounds=resolved_checkpoint_archive,
            )
            if metadata is None:
                await publisher.publish(training_state, "initial")
            else:
                await run_learner(partial(prune_checkpoints, metadata))

            def make_actor_model() -> RecipePolicy:
                actor_model = make_model()
                actor_model.enable_torch_compile(include_critic=False)
                return actor_model

            target_width = configuration.rollout.target_batch_width
            actor_context = RecipeActor(
                make_actor_model, width=min(target_width, concurrency), concurrency=concurrency,
                wait_seconds=configuration.rollout.wait_seconds, work_limit=configuration.rollout.work_limit,
            )

            async with actor_context as actor, _round_gc() as collect_between_rounds:
                if model.device.type == "cuda":
                    from autospire.runtime import require_free_threaded_runtime

                    require_free_threaded_runtime()
                memory_calibrator: MemoryCalibrator | None = None
                plan_grad_bytes = 4 * sum(p.numel() for p in model.parameters() if p.requires_grad)
                if model.device.type == "cuda":
                    memory_calibrator = model.training_memory(0, plan_grad_bytes).make_calibrator()
                plan_memory = replace(model.training_memory(0, plan_grad_bytes), calibrator=memory_calibrator)
                _write_model_graph_preview(experiment, model)
                resolved_init_from = (
                    init_from_source
                    if init_from_source is not None
                    else (str(init_from.directory) if init_from is not None else None)
                )
                emit(_started_event(
                    experiment=experiment, model=model, model_config=model_config,
                    model_configuration=model_configuration, configuration=configuration,
                    optimizer_config=optimizer_config, version=version, move_id=move_id,
                    critic_move_count=critic_move_count,
                    checkpoint_every_rounds=resolved_checkpoint_every,
                    checkpoint_archive_every_rounds=resolved_checkpoint_archive,
                    elapsed_seconds=perf_counter() - started,
                    run_id=run_id, mode=mode, commit=commit, adjustment_note=adjustment_note,
                    init_from=resolved_init_from,
                ))
                installed: str | None = None
                installed_event: torch.cuda.Event | None = None
                installed_perm: torch.Tensor | None = None
                owner_tag_size = model.entities.owner_tag_perm.numel()
                identity_perm = torch.arange(owner_tag_size, dtype=torch.long)

                async def install(behavior: TrainingState, *, perm_round: int | None = None) -> None:
                    nonlocal installed, installed_event, installed_perm
                    perm = (
                        _derive_owner_tag_perm(training_seed, perm_round, owner_tag_size)
                        if perm_round is not None else None
                    )
                    if installed != behavior.version.policy_id or perm is not None:
                        def load() -> torch.cuda.Event | None:
                            # No optimizer step can run during collection. Copy directly from the
                            # idle Learner into the Actor's stable CUDA graph buffers.
                            if behavior.ready is not None:
                                torch.cuda.current_stream().wait_event(behavior.ready)
                            install_actor_weights(actor.model, model, owner_tag_perm=perm)
                            return torch.cuda.current_stream().record_event() if learner.stream is not None else None

                        installed_event = await actor.run(load)
                        installed = behavior.version.policy_id
                        if perm is not None:
                            installed_perm = perm

                async def install_ema(behavior: TrainingState) -> None:
                    nonlocal installed, installed_event
                    assert ema is not None

                    def load_ema() -> torch.cuda.Event | None:
                        if behavior.ready is not None:
                            torch.cuda.current_stream().wait_event(behavior.ready)
                        actor.model.load_weights(ema.state_dict())
                        return torch.cuda.current_stream().record_event() if learner.stream is not None else None

                    installed = None
                    installed_event = await actor.run(load_ema)

                async def evaluate(*, preserve_streaming_state: bool = False) -> None:
                    nonlocal training_state
                    current = training_state
                    completed = current.version.completed_rounds
                    course = current.curriculum
                    targets = course.evaluation_targets() if course is not None else fixed_openings
                    if (
                        not _evaluation_due(configuration, completed)
                        or _evaluation_already_completed(current, targets)
                    ):
                        return
                    receipts = dict(current.evaluation_receipts or {})
                    saved_critic_recording = actor.record_critic_values
                    saved_epoch_tracking = actor._track_step_epochs
                    try:
                        if preserve_streaming_state:
                            await asyncio.to_thread(actor.drain_critic_inflight)
                            actor.record_critic_values = False
                            with actor._lock:
                                actor._track_step_epochs = False
                        else:
                            actor.stop_critic_recording()
                        if ema is not None and ema.step > 0:
                            await install_ema(current)
                        else:
                            await install(current)
                        saved_perm = installed_perm if installed_perm is not None else identity_perm
                        await actor.run(lambda: actor.model.entities.set_owner_tag_perm(identity_perm))
                        try:
                            if course is None:
                                pass_receipts = dict(receipts)
                                try:
                                    final_reports = await evaluate_recipes(
                                        experiment, current.version, actor, vocabulary, configuration, emit,
                                        targets=targets,
                                        collector=collector, concurrency=concurrency, receipts=pass_receipts,
                                        debug_validation=debug_validation,
                                    )
                                finally:
                                    receipts.update(pass_receipts)
                                final_targets = targets
                                advanced = None
                                decisions = None
                            else:
                                active_course = course
                                active_targets = list(targets)
                                landing_targets: dict[str, RunTarget] = {}
                                landing_reports: dict[str, JSONObject] = {}
                                steps_by_char: dict[str, list[JSONObject]] = {
                                    normalize_character_name(target.character): [] for target in targets
                                }
                                while active_targets:
                                    pass_receipts = dict(receipts)
                                    try:
                                        pass_reports = await evaluate_recipes(
                                            experiment, current.version, actor, vocabulary, configuration, emit,
                                            targets=active_targets,
                                            collector=collector, concurrency=concurrency, receipts=pass_receipts,
                                            debug_validation=debug_validation,
                                        )
                                    finally:
                                        receipts.update(pass_receipts)
                                    for target, report in zip(active_targets, pass_reports, strict=True):
                                        norm = normalize_character_name(target.character)
                                        landing_targets[norm] = target
                                        landing_reports[norm] = report
                                    active_course, pass_rows = active_course.advance(
                                        pass_reports,
                                        characters=[target.character for target in active_targets],
                                        round_index=completed,
                                    )
                                    next_targets: list[RunTarget] = []
                                    for row in pass_rows:
                                        char_name = str(row["character"])
                                        steps_by_char[normalize_character_name(char_name)].append(row)
                                        if row["forced_by_win_rate"]:
                                            next_level = row["next_ascension"]
                                            assert type(next_level) is int
                                            next_targets.append(RunTarget(char_name, next_level))
                                    active_targets = next_targets
                                ordered_norms = [normalize_character_name(target.character) for target in targets]
                                final_targets = tuple(landing_targets[norm] for norm in ordered_norms)
                                final_reports = [landing_reports[norm] for norm in ordered_norms]
                                advanced = active_course
                                decisions = [merge_cascade_decision(steps_by_char[norm]) for norm in ordered_norms]
                        finally:
                            await actor.run(lambda: actor.model.entities.set_owner_tag_perm(saved_perm))
                            if preserve_streaming_state:
                                actor.record_critic_values = saved_critic_recording
                                with actor._lock:
                                    actor._track_step_epochs = saved_epoch_tracking
                        assert configuration.evaluation is not None
                        summary = evaluation_summary(
                            current.version, final_targets, final_reports, greedy=configuration.evaluation.greedy,
                            expected_attempts=len(configuration.evaluation.seeds),
                        )
                        if course is not None:
                            summary["panel"] = "curriculum"
                        emit(summary)
                        evaluated = _evaluated_state(current, final_targets)
                        promoted = False
                        if advanced is not None and decisions is not None:
                            promoted = any(row["promoted"] for row in decisions)
                            evaluated = replace(evaluated, curriculum=advanced)
                            emit({
                                "type": "rloo_curriculum", "round": completed,
                                "characters": list[JSONValue](decisions),
                            })
                        training_state = evaluated
                    except (Exception, asyncio.CancelledError) as error:
                        training_state = replace(current, evaluation_receipts=receipts or None)
                        # Cancellation is published after sealing the Actor in the outer handler.
                        if not isinstance(error, asyncio.CancelledError):
                            await publisher.publish(training_state, "evaluation_error")
                        raise
                    await publisher.publish_if_due(
                        training_state, final=completed == rounds, promoted=promoted,
                    )

                process_peak = memory_peak()
                opening_length_ema: dict[tuple[str, int], float] = {}
                failure_bank = (
                    FailureBank(max_per_bucket=configuration.restart_bank_size, seed=training_seed ^ 0xF00D)
                    if configuration.restart_fraction > 0.0
                    else None
                )

                async def capture_rollouts(
                    round_index: int, behavior: TrainingState,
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
                    captured_perm = installed_perm if installed_perm is not None else identity_perm
                    actor.begin_critic_recording()
                    try:
                        targets = (
                            behavior.curriculum.targets(round_index, groups_per_round)
                            if behavior.curriculum is not None
                            else _round_targets(fixed_openings, round_index, groups_per_round)
                        )
                        openings: list[tuple[str, RunTarget | None]] = [
                            (f"GRP-{training_seed:X}-{round_index}-{index}", target)
                            for index, target in enumerate(targets, 1)
                        ]
                        restarts: dict[int, tuple[tuple[int, ...], int]] | None = None
                        if failure_bank is not None:
                            openings, assigned = failure_bank.apply_to_openings(
                                openings, restart_fraction=configuration.restart_fraction,
                            )
                            if assigned:
                                restarts = {
                                    idx: (
                                        bm.prefix,
                                        online_policy_seed(training_seed, round_index, idx + 1, bm.seed, 1),
                                    )
                                    for idx, bm in assigned.items()
                                }
                        plans = (
                            await collector.prepare_round(
                                openings, group_size, policy_id=behavior_id, policy_seed=training_seed,
                                restarts=restarts,
                            )
                            if restarts
                            else await collector.prepare_round(
                                openings, group_size, policy_id=behavior_id, policy_seed=training_seed,
                            )
                        )
                        plan_options = _round_options(round_index, options)
                        def _on_slot(completed: int, round_index: int = round_index) -> None:
                            emit({
                                "type": "rloo_rollout_progress", "round": round_index,
                                "completed_runs": completed, "planned_runs": planned_runs,
                            })

                        collection = await collector.collect_recipe_round(
                            attempt, plans, vocabulary=vocabulary, write_summary=write_evidence,
                            decision_budget=decision_budget, policy_id=behavior_id,
                            actor=actor, rollout_concurrency=concurrency, debug_validation=debug_validation,
                            on_slot_finished=_on_slot, opening_priority=opening_length_ema,
                        )
                        _update_opening_length_ema(opening_length_ema, collection.groups, plans, decision_budget)
                        if failure_bank is not None:
                            failure_bank.record_round(plans, collection.groups)

                        sampled_values = await asyncio.to_thread(actor.flush_critic_values)
                        capture_compile = await actor.run(actor.model.scene_compile_metrics)
                    except BaseException:
                        actor.stop_critic_recording()
                        raise
                    finally:
                        actor.record_critic_values = False
                    batch_stats = actor.metrics()
                    batch_stats["native_pool_cumulative"] = collection.native_stats
                    return _CaptureOutput(
                        round_index, behavior, attempt, capture_start, perf_counter(),
                        batch_stats, capture_compile, collection.groups, plans, plan_options,
                        sampled_critic_values=sampled_values,
                        owner_tag_perm=captured_perm,
                    )

                async def finalize_capture(raw: _CaptureOutput) -> _OnlineBatch:
                    # Run pure-CPU round aggregation and history-independent RLOO layout
                    # planning on the host executor so they overlap with the prior Learner update.
                    events_buffer: list[JSONValue] = []

                    def _finalize_and_plan() -> tuple[
                        list[list[Rollout[RecipeStep]]], list[str], JSONObject,
                        object | None,
                    ]:
                        groups, sources, summary = _round_objectives(
                            raw.groups, raw.round_plans, evidence=raw.attempt / "groups.json",
                            round_index=raw.round_index, emit=events_buffer.append,
                            rewards=configuration.rewards, gamma=options.gamma,
                        )
                        precomputed: object | None = None
                        if groups:
                            precomputed = prepare_round_work(
                                model, groups, raw.plan_options,
                                debug_validation=debug_validation, memory=plan_memory,
                            )
                        return groups, sources, summary, precomputed

                    groups, sources, summary, precomputed = (
                        await asyncio.get_running_loop().run_in_executor(
                            host_pool, _finalize_and_plan,
                        )
                    )
                    for event in events_buffer:
                        emit(event)
                    ready = perf_counter()
                    summary["qualification_seconds"] = ready - raw.ready
                    return _OnlineBatch(
                        raw.behavior.version, raw.attempt, raw.started, ready,
                        summary, raw.batching, raw.scene_compile, groups, sources,
                        sampled_critic_values=raw.sampled_critic_values,
                        precomputed=precomputed,
                        owner_tag_perm=raw.owner_tag_perm,
                        run_min_updates=raw.run_min_updates,
                        mean_step_updates=raw.mean_step_updates,
                        per_step_owner_tag_perm=raw.per_step_owner_tag_perm,
                    )

                proximal_snapshot = (
                    await run_learner(model.make_public_snapshot)
                    if _proximal_mode() == "jit"
                    else None
                )
                executor = _RoundExecutor(
                    model=model, optimizer=optimizer,
                    debug_validation=debug_validation, memory_budget_bytes=memory_budget_mib * _MIB,
                    calibrator=memory_calibrator, host_executor=host_pool,
                    train_step=lambda *args, **kwargs: train_rloo(*args, **kwargs),
                    collect_curriculum=configuration.curriculum is not None,
                    ema=ema,
                    training_seed=training_seed,
                    proximal_snapshot=proximal_snapshot,
                )
                releasing: asyncio.Future[None] | None = None

                async def commit(round_index: int, state: TrainingState, batch: _OnlineBatch) -> TrainingState:
                    nonlocal installed_event, last_commit, process_peak, releasing
                    off_policy, round_opts = batch.prepare_commit(
                        round_index, state, options, max_round_lag=configuration.async_pipeline_lag,
                    )
                    summary = batch.summary
                    emit({
                        "type": "rloo_update_started",
                        "round": round_index,
                        "valid_runs": summary["valid_runs"],
                        "mean_native_progress": summary["mean_native_progress"],
                        "mean_return": summary["mean_return"],
                    })

                    wait_event = installed_event
                    installed_event = None

                    def _run_update() -> _RoundUpdate:
                        if wait_event is not None:
                            torch.cuda.current_stream().wait_event(wait_event)
                        if batch.per_step_owner_tag_perm:
                            model.entities.set_owner_tag_perm(identity_perm)
                        elif batch.owner_tag_perm is not None:
                            model.entities.set_owner_tag_perm(batch.owner_tag_perm)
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
                    updated = _committed_state(
                        state, round_index=round_index, metrics=metrics, policy_id=policy_id, ready=learner.ready(),
                    )
                    metrics_path = batch.attempt / "metrics.json"
                    write_evidence(metrics_path, batch.metrics_payload(
                        round_index, learner_updates_before=state.version.optimizer_updates,
                        update_seconds=update_seconds, memory_budget_mib=memory_budget_mib,
                        learner_scene_compile=result.scene_compile,
                    ))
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
                        "behavior_policy_id": batch.behavior.policy_id,
                        "behavior_optimizer_updates": batch.behavior.optimizer_updates,
                        "optimizer_updates": updated.version.optimizer_updates,
                        "commit_interval_seconds": interval,
                        "committed_policy_decisions": decisions,
                        "committed_policy_decisions_per_second": decisions / interval,
                        "round_wall_seconds": elapsed, "checkpoint_wall_seconds": checkpoint_seconds,
                        "elapsed_seconds": committed - started, "round_peak_device_active_bytes": round_peak,
                        "peak_device_active_bytes": process_peak,
                        "device_active_bytes": memory_active(), "device_cache_bytes": memory_cache(),
                        "metrics": str(metrics_path), "summary": summary,
                    })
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

                async def _commit_after_finalize(
                    round_idx: int, state: TrainingState, finalized: asyncio.Task[_OnlineBatch],
                ) -> TrainingState:
                    batch = await finalized
                    return await commit(round_idx, state, batch)

                async_lag = configuration.async_pipeline_lag
                try:
                    await evaluate()
                    last_commit = perf_counter()
                    cpu_sampler.sample()
                    await install(training_state, perm_round=version.completed_rounds + 1)
                    actor_behavior = training_state
                    if async_lag >= 2 and version.completed_rounds < rounds:
                        stream_plan_lock = Lock()
                        stream_opening_cursor = version.completed_rounds * groups_per_round
                        stream_round_hint = version.completed_rounds + 1

                        def _make_streaming_plans(count: int) -> list[GroupPlan]:
                            nonlocal stream_opening_cursor
                            with stream_plan_lock:
                                start_idx = stream_opening_cursor
                                stream_opening_cursor += count
                                cur_state = training_state
                                cur_round = stream_round_hint
                                targets = (
                                    cur_state.curriculum.targets_slice(start_idx, count, cur_round)
                                    if cur_state.curriculum is not None
                                    else _targets_slice(fixed_openings, start_idx, count)
                                )
                                openings: list[tuple[str, RunTarget | None]] = [
                                    (f"GRP-{training_seed:X}-S-{start_idx + offset + 1}", target)
                                    for offset, target in enumerate(targets)
                                ]
                                restarts: dict[int, tuple[tuple[int, ...], int]] | None = None
                                if failure_bank is not None:
                                    assigned_map: dict[int, tuple[tuple[int, ...], int]] = {}
                                    for idx, (_, target) in enumerate(openings):
                                        if target is None or target.character is None or target.ascension is None:
                                            continue
                                        bm = failure_bank.maybe_sample_restart(
                                            target.character, target.ascension,
                                            restart_fraction=configuration.restart_fraction,
                                        )
                                        if bm is not None:
                                            openings[idx] = (bm.seed, RunTarget(target.character, bm.ascension))
                                            assigned_map[idx] = (
                                                bm.prefix,
                                                online_policy_seed(
                                                    training_seed, cur_round, start_idx + idx + 1, bm.seed, 1,
                                                ),
                                            )
                                    if assigned_map:
                                        restarts = assigned_map
                                policy_label = installed or cur_state.version.policy_id
                            plans_out: list[GroupPlan] = []
                            for idx, (seed, target) in enumerate(openings):
                                restart = None if restarts is None else restarts.get(idx)
                                if restart is not None:
                                    prefix, slot_seed = restart
                                    plans_out.append(GroupPlan.create(
                                        probe_start(collector.options, seed, target=target),
                                        policy_id=policy_label, group_size=1, policy_seed=slot_seed,
                                        restart_prefix=prefix,
                                    ))
                                else:
                                    plans_out.append(GroupPlan.create(
                                        probe_start(collector.options, seed, target=target),
                                        policy_id=policy_label, group_size=1, policy_seed=training_seed,
                                    ))
                            return plans_out

                        initial_perm_np = (
                            np.asarray(installed_perm.numpy(), dtype=np.int32)
                            if installed_perm is not None
                            else np.arange(owner_tag_size, dtype=np.int32)
                        )
                        initial_epoch = WeightEpoch(
                            epoch=0,
                            policy_id=training_state.version.policy_id,
                            optimizer_updates=training_state.version.optimizer_updates,
                            owner_tag_perm=initial_perm_np,
                        )
                        actor.set_width(min(target_width, concurrency))

                        async def _refresh_stream_weights(
                            pool: StreamingRolloutPool,
                            behavior: TrainingState,
                            *,
                            perm_round: int,
                        ) -> None:
                            nonlocal installed, installed_event, installed_perm
                            perm = _derive_owner_tag_perm(training_seed, perm_round, owner_tag_size)
                            perm_np = np.asarray(perm.numpy(), dtype=np.int32)

                            def _load() -> torch.cuda.Event | None:
                                if behavior.ready is not None:
                                    torch.cuda.current_stream().wait_event(behavior.ready)
                                install_actor_weights(actor.model, model, owner_tag_perm=perm)
                                return (
                                    torch.cuda.current_stream().record_event()
                                    if learner.stream is not None
                                    else None
                                )

                            installed_event = await pool.refresh_weights(
                                _load,
                                policy_id=behavior.version.policy_id,
                                optimizer_updates=behavior.version.optimizer_updates,
                                owner_tag_perm=perm_np,
                            )
                            installed = behavior.version.policy_id
                            installed_perm = perm

                        async with StreamingRolloutPool(
                            collector=collector,
                            vocabulary=vocabulary,
                            actor=actor,
                            plan_factory=_make_streaming_plans,
                            capacity=concurrency,
                            decision_budget=decision_budget,
                            privileged=True,
                            audit=debug_validation,
                            initial_epoch=initial_epoch,
                        ) as stream_pool:
                            for round_index in range(version.completed_rounds + 1, rounds + 1):
                                stream_round_hint = round_index
                                if committing is not None and _evaluation_due(configuration, round_index - 1):
                                    await drain_commit()
                                    await drain_releasing()
                                    await stream_pool.pause()
                                    await evaluate(preserve_streaming_state=True)
                                    cpu_sampler.sample()
                                    await _refresh_stream_weights(
                                        stream_pool, training_state, perm_round=round_index,
                                    )
                                    stream_pool.resume()
                                attempt = next(attempts)
                                emit({"type": "rloo_round_started", "round": round_index, "planned_runs": planned_runs})

                                def _on_stream_slot(completed_cnt: int, r_idx: int = round_index) -> None:
                                    emit({
                                        "type": "rloo_rollout_progress", "round": r_idx,
                                        "completed_runs": completed_cnt, "planned_runs": planned_runs,
                                    })

                                streamed = await stream_pool.take_round_batch(
                                    target_groups=groups_per_round,
                                    output=attempt,
                                    write_summary=write_evidence,
                                    on_slot_finished=_on_stream_slot,
                                    release_backpressure=round_index == rounds,
                                )
                                write_json(attempt / "attempt.json", {
                                    "round": round_index,
                                    "behavior_policy_id": streamed.behavior_policy_id,
                                    "behavior_optimizer_updates": streamed.behavior_optimizer_updates,
                                })
                                if failure_bank is not None:
                                    with stream_plan_lock:
                                        failure_bank.record_round(streamed.plans, streamed.groups)
                                _update_opening_length_ema(
                                    opening_length_ema, streamed.groups, streamed.plans, decision_budget,
                                )
                                run_min_updates = {
                                    plan.slots[0].run_id: min_upd
                                    for plan, min_upd in zip(
                                        streamed.plans, streamed.episode_min_updates, strict=True,
                                    )
                                }
                                behavior_state = replace(
                                    training_state,
                                    version=replace(
                                        training_state.version,
                                        policy_id=streamed.behavior_policy_id,
                                        optimizer_updates=streamed.behavior_optimizer_updates,
                                    ),
                                )
                                raw_stream = _CaptureOutput(
                                    round_index,
                                    behavior_state,
                                    attempt,
                                    streamed.started,
                                    streamed.ready,
                                    streamed.batch_stats,
                                    streamed.scene_compile,
                                    streamed.groups,
                                    streamed.plans,
                                    _round_options(round_index, options),
                                    sampled_critic_values=streamed.sampled_critic_values,
                                    owner_tag_perm=None,
                                    run_min_updates=run_min_updates,
                                    mean_step_updates=streamed.mean_step_updates,
                                    per_step_owner_tag_perm=True,
                                )
                                finalizing = asyncio.create_task(finalize_capture(raw_stream))
                                del raw_stream
                                try:
                                    await drain_commit()
                                    if (
                                        collect_between_rounds
                                        and round_index < rounds
                                        and round_index % _GC_INTERVAL == 0
                                    ):
                                        await finalizing
                                        await drain_releasing()
                                        gc.collect()
                                    if round_index < rounds:
                                        await _refresh_stream_weights(
                                            stream_pool, training_state, perm_round=round_index + 1,
                                        )
                                except BaseException:
                                    finalizing.cancel()
                                    with suppress(BaseException):
                                        await finalizing
                                    raise
                                committing = asyncio.create_task(
                                    _commit_after_finalize(round_index, training_state, finalizing),
                                )
                                del finalizing
                            await drain_commit()
                            await drain_releasing()
                    else:
                        for round_index in range(version.completed_rounds + 1, rounds + 1):
                            if committing is not None and _evaluation_due(configuration, round_index - 1):
                                await drain_commit()
                                await drain_releasing()
                                await evaluate()
                                cpu_sampler.sample()
                                await install(training_state, perm_round=round_index)
                                actor_behavior = training_state
                            # Launch pure-CPU qualification/planning immediately after capture so it overlaps with
                            # both an in-flight prior Learner update (lag=1) and commit preparation.
                            raw = await capture_rollouts(round_index, actor_behavior)
                            finalizing = asyncio.create_task(finalize_capture(raw))
                            del raw
                            if async_lag == 0:
                                committing = asyncio.create_task(
                                    _commit_after_finalize(round_index, training_state, finalizing),
                                )
                                del finalizing
                                await drain_commit()
                                if round_index < rounds:
                                    if _evaluation_due(configuration, round_index):
                                        await drain_releasing()
                                        await evaluate()
                                        cpu_sampler.sample()
                                    if collect_between_rounds and round_index % _GC_INTERVAL == 0:
                                        await drain_releasing()
                                        gc.collect()
                                    await install(training_state, perm_round=round_index + 1)
                                    actor_behavior = training_state
                                continue
                            try:
                                await drain_commit()
                                if collect_between_rounds and round_index < rounds and round_index % _GC_INTERVAL == 0:
                                    await finalizing
                                    await drain_releasing()
                                    gc.collect()
                                if round_index < rounds:
                                    await install(training_state, perm_round=round_index + 1)
                                    actor_behavior = training_state
                            except BaseException:
                                finalizing.cancel()
                                with suppress(BaseException):
                                    await finalizing
                                raise
                            committing = asyncio.create_task(
                                _commit_after_finalize(round_index, training_state, finalizing),
                            )
                            del finalizing
                        await drain_commit()
                        await drain_releasing()
                    await evaluate()
                    emit({
                        "type": "rloo_completed",
                        "round": training_state.version.completed_rounds,
                        "target_rounds": rounds,
                        "policy_id": training_state.version.policy_id,
                        "optimizer_updates": training_state.version.optimizer_updates,
                        **({"run_id": run_id} if run_id is not None else {}),
                    })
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
                    if committing is not None:
                        with suppress(BaseException):
                            await committing
                    if releasing is not None:
                        await releasing
                    await publisher.close()
