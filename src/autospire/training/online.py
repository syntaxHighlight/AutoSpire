"""Pipelined online whole-run training with unified batch/streaming round orchestration."""

from __future__ import annotations

import asyncio
import gc
from collections import deque
from collections.abc import AsyncGenerator, Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, asynccontextmanager, nullcontext, suppress
from dataclasses import replace
from functools import partial
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import TYPE_CHECKING, Any, Protocol
from uuid import uuid4

import numpy as np
import torch
from numpy.typing import NDArray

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
from autospire.recipes import RecipeVocabulary
from autospire.representation.recipe_steps import RecipeStep
from autospire.rollouts.qualification import GroupPlan, online_policy_seed
from autospire.rollouts.recipe_collection import RecipeGroupResult, recipe_vocabulary
from autospire.rollouts.streaming_pool import StreamingRolloutPool, WeightEpoch
from autospire.torch_model.actor_graph import install_actor_weights
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy
from autospire.training import TRANSIENT_TRAINING_EVENT_TYPES
from autospire.training._events import open_event_journal
from autospire.training._support import (
    _MIB,
    Emit,
    _configure_memory,
    memory_active,
    memory_cache,
    memory_peak,
    reset_memory_peak,
)
from autospire.training.batching import MemoryCalibrator, RecipeTrainingMemory
from autospire.training.checkpoint import (
    CheckpointMetadata,
    ExperimentLock,
    prune_checkpoints,
    verify_checkpoint_compatibility,
)
from autospire.training.checkpoint_store import CheckpointStore
from autospire.training.curriculum import CurriculumState, merge_cascade_decision
from autospire.training.ema import EMAWeights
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
from autospire.training.rloo import Rollout, prepare_round_work, train_rloo
from kernels.torch_device import DeviceExecutor, default_device

if TYPE_CHECKING:
    from autospire.gpu_telemetry import CpuUtilizationSampler
    from autospire.rollouts.recipe_collection import RecipeCollector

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


class _RecentWinRateTracker:
    """Thread-safe rolling window of recent root-only win rates per character for fork gating."""

    def __init__(self, *, window_rounds: int = 16) -> None:
        self._window_rounds = max(1, int(window_rounds))
        self._lock = Lock()
        self._history: dict[str, deque[tuple[int, int]]] = {}

    def record_summary(self, summary: JSONObject) -> None:
        openings = summary.get("by_opening")
        if not isinstance(openings, list):
            return
        per_char: dict[str, list[int]] = {}
        for row in openings:
            if not isinstance(row, dict):
                continue
            char_raw = row.get("character")
            valid = row.get("valid_runs")
            wins = row.get("wins")
            if not isinstance(char_raw, str) or type(valid) is not int or type(wins) is not int or valid <= 0:
                continue
            key = normalize_character_name(char_raw)
            bucket = per_char.setdefault(key, [0, 0])
            bucket[0] += wins
            bucket[1] += valid
        if not per_char:
            return
        with self._lock:
            for key, (wins_sum, valid_sum) in per_char.items():
                hist = self._history.get(key)
                if hist is None:
                    hist = deque(maxlen=self._window_rounds)
                    self._history[key] = hist
                hist.append((wins_sum, valid_sum))

    def recent_win_rate(self, character: str) -> float | None:
        key = normalize_character_name(character)
        with self._lock:
            hist = self._history.get(key)
            if not hist:
                return None
            total_wins = sum(w for w, _ in hist)
            total_valid = sum(v for _, v in hist)
        return (total_wins / total_valid) if total_valid > 0 else None


class ActorWeightBridge:
    """Coordinate Learner-to-Actor weight copies, owner_tag_perm, eval mode, and graph sealing."""

    def __init__(
        self,
        *,
        actor: RecipeActor,
        learner_model: RecipePolicy,
        learner: DeviceExecutor,
        ema: EMAWeights | None,
        training_seed: int,
    ) -> None:
        self._actor = actor
        self._model = learner_model
        self._learner = learner
        self._ema = ema
        self._training_seed = training_seed
        self.owner_tag_size: int = learner_model.entities.owner_tag_perm.numel()
        self.identity_perm: torch.Tensor = torch.arange(self.owner_tag_size, dtype=torch.long)
        self.installed: str | None = None
        self._installed_event: torch.cuda.Event | None = None
        self._installed_perm: torch.Tensor | None = None

    @property
    def current_perm(self) -> torch.Tensor:
        return self._installed_perm if self._installed_perm is not None else self.identity_perm

    def current_perm_numpy(self) -> NDArray[np.int32]:
        return np.asarray(self.current_perm.numpy(), dtype=np.int32)

    def take_sync_event(self) -> torch.cuda.Event | None:
        event = self._installed_event
        self._installed_event = None
        return event

    async def install(self, behavior: TrainingState, *, perm_round: int | None = None) -> None:
        perm = (
            _derive_owner_tag_perm(self._training_seed, perm_round, self.owner_tag_size)
            if perm_round is not None else None
        )
        if self.installed != behavior.version.policy_id or perm is not None:
            def _load() -> torch.cuda.Event | None:
                # No optimizer step can run during collection. Copy directly from the
                # idle Learner into the Actor's stable CUDA graph buffers.
                if behavior.ready is not None:
                    torch.cuda.current_stream().wait_event(behavior.ready)
                install_actor_weights(self._actor.model, self._model, owner_tag_perm=perm)
                return torch.cuda.current_stream().record_event() if self._learner.stream is not None else None

            self._installed_event = await self._actor.run(_load)
            self.installed = behavior.version.policy_id
            if perm is not None:
                self._installed_perm = perm

    async def install_ema(self, behavior: TrainingState) -> None:
        assert self._ema is not None
        ema = self._ema

        def _load_ema() -> torch.cuda.Event | None:
            if behavior.ready is not None:
                torch.cuda.current_stream().wait_event(behavior.ready)
            self._actor.model.load_weights(ema.state_dict())
            return torch.cuda.current_stream().record_event() if self._learner.stream is not None else None

        self.installed = None
        self._installed_event = await self._actor.run(_load_ema)

    async def refresh_streaming(
        self,
        pool: StreamingRolloutPool,
        behavior: TrainingState,
        *,
        perm_round: int,
    ) -> None:
        perm = _derive_owner_tag_perm(self._training_seed, perm_round, self.owner_tag_size)
        perm_np = np.asarray(perm.numpy(), dtype=np.int32)

        def _load() -> torch.cuda.Event | None:
            if behavior.ready is not None:
                torch.cuda.current_stream().wait_event(behavior.ready)
            install_actor_weights(self._actor.model, self._model, owner_tag_perm=perm)
            return torch.cuda.current_stream().record_event() if self._learner.stream is not None else None

        self._installed_event = await pool.refresh_weights(
            _load,
            policy_id=behavior.version.policy_id,
            optimizer_updates=behavior.version.optimizer_updates,
            owner_tag_perm=perm_np,
        )
        self.installed = behavior.version.policy_id
        self._installed_perm = perm

    @asynccontextmanager
    async def eval_mode(
        self,
        behavior: TrainingState,
        *,
        preserve_streaming_state: bool = False,
    ) -> AsyncGenerator[None]:
        """Pause recording, install eval weights (EMA when available) with identity_perm, and restore."""
        async with self._actor.pause_recording(preserve_streaming_state=preserve_streaming_state):
            if self._ema is not None and self._ema.step > 0:
                await self.install_ema(behavior)
            else:
                await self.install(behavior)
            saved_perm = self.current_perm
            await self._actor.run(lambda: self._actor.model.entities.set_owner_tag_perm(self.identity_perm))
            try:
                yield
            finally:
                await self._actor.run(lambda: self._actor.model.entities.set_owner_tag_perm(saved_perm))

    async def seal_graphs(self) -> None:
        def _seal() -> torch.cuda.Event | None:
            self._actor.model.scene.seal_cuda_graphs()
            return torch.cuda.current_stream().record_event() if self._learner.stream is not None else None

        sealed = await self._actor.run(_seal)
        if sealed is not None:
            assert self._learner.stream is not None
            self._learner.stream.wait_event(sealed)


class _OpeningPlanner:
    """Unified opening schedule + Failure-Driven Restart (FDR) plan builder for batch and streaming modes."""

    def __init__(
        self,
        *,
        fixed_openings: tuple[RunTarget, ...],
        training_seed: int,
        groups_per_round: int,
        restart_fraction: float,
        restart_bank_size: int,
        initial_completed_rounds: int,
    ) -> None:
        self._fixed_openings = fixed_openings
        self._training_seed = training_seed
        self._groups_per_round = groups_per_round
        self._restart_fraction = restart_fraction
        self._failure_bank = (
            FailureBank(max_per_bucket=restart_bank_size, seed=training_seed ^ 0xF00D)
            if restart_fraction > 0.0
            else None
        )
        self.opening_length_ema: dict[tuple[str, int], float] = {}
        self._lock = Lock()
        self._stream_cursor = initial_completed_rounds * groups_per_round
        self._stream_round_hint = initial_completed_rounds + 1

    def set_stream_round_hint(self, round_index: int) -> None:
        with self._lock:
            self._stream_round_hint = round_index

    def build_batch_openings(
        self,
        round_index: int,
        curriculum: CurriculumState | None,
    ) -> tuple[list[tuple[str, RunTarget | None]], dict[int, tuple[tuple[int, ...], int]] | None]:
        targets = (
            curriculum.targets(round_index, self._groups_per_round)
            if curriculum is not None
            else _round_targets(self._fixed_openings, round_index, self._groups_per_round)
        )
        openings: list[tuple[str, RunTarget | None]] = [
            (f"GRP-{self._training_seed:X}-{round_index}-{index}", target)
            for index, target in enumerate(targets, 1)
        ]
        restarts: dict[int, tuple[tuple[int, ...], int]] | None = None
        if self._failure_bank is not None:
            openings, assigned = self._failure_bank.apply_to_openings(
                openings, restart_fraction=self._restart_fraction,
            )
            if assigned:
                restarts = {
                    idx: (
                        bm.prefix,
                        online_policy_seed(self._training_seed, round_index, idx + 1, bm.seed, 1),
                    )
                    for idx, bm in assigned.items()
                }
        return openings, restarts

    def build_streaming_plans(
        self,
        count: int,
        *,
        state: TrainingState,
        policy_label: str,
        engine_options: EngineOptions,
    ) -> list[GroupPlan]:
        with self._lock:
            start_idx = self._stream_cursor
            self._stream_cursor += count
            cur_round = self._stream_round_hint
            targets = (
                state.curriculum.targets_slice(start_idx, count, cur_round)
                if state.curriculum is not None
                else _targets_slice(self._fixed_openings, start_idx, count)
            )
            openings: list[tuple[str, RunTarget | None]] = [
                (f"GRP-{self._training_seed:X}-S-{start_idx + offset + 1}", target)
                for offset, target in enumerate(targets)
            ]
            restarts: dict[int, tuple[tuple[int, ...], int]] | None = None
            if self._failure_bank is not None:
                assigned_map: dict[int, tuple[tuple[int, ...], int]] = {}
                for idx, (_, target) in enumerate(openings):
                    if target is None or target.character is None or target.ascension is None:
                        continue
                    bm = self._failure_bank.maybe_sample_restart(
                        target.character, target.ascension,
                        restart_fraction=self._restart_fraction,
                    )
                    if bm is not None:
                        openings[idx] = (bm.seed, RunTarget(target.character, bm.ascension))
                        assigned_map[idx] = (
                            bm.prefix,
                            online_policy_seed(
                                self._training_seed, cur_round, start_idx + idx + 1, bm.seed, 1,
                            ),
                        )
                if assigned_map:
                    restarts = assigned_map

        plans_out: list[GroupPlan] = []
        for idx, (seed, target) in enumerate(openings):
            restart = None if restarts is None else restarts.get(idx)
            if restart is not None:
                prefix, slot_seed = restart
                plans_out.append(GroupPlan.create(
                    probe_start(engine_options, seed, target=target),
                    policy_id=policy_label, group_size=1, policy_seed=slot_seed,
                    restart_prefix=prefix,
                ))
            else:
                plans_out.append(GroupPlan.create(
                    probe_start(engine_options, seed, target=target),
                    policy_id=policy_label, group_size=1, policy_seed=self._training_seed,
                ))
        return plans_out

    def record_completed_round(
        self,
        plans: Sequence[GroupPlan],
        groups: Sequence[RecipeGroupResult],
        decision_budget: int,
    ) -> None:
        with self._lock:
            if self._failure_bank is not None:
                self._failure_bank.record_round(plans, groups)
            _update_opening_length_ema(self.opening_length_ema, groups, plans, decision_budget)


class _RoundCaptureAdapter(Protocol):
    preserve_streaming_state_on_eval: bool

    def on_round_start(self, round_index: int) -> None: ...
    async def prepare_eval(self) -> None: ...
    def resume_after_eval(self) -> None: ...
    async def install_for_round(self, state: TrainingState, *, perm_round: int) -> None: ...
    async def capture_round(self, round_index: int, attempt: Path) -> _CaptureOutput: ...


class _BatchRoundAdapter:
    """Round capture adapter for synchronous (lag=0) and lag-1 batch collection."""

    preserve_streaming_state_on_eval = False

    def __init__(
        self,
        *,
        collector: RecipeCollector,
        vocabulary: RecipeVocabulary,
        actor: RecipeActor,
        bridge: ActorWeightBridge,
        planner: _OpeningPlanner,
        configuration: TrainingConfig,
        write_evidence: Callable[[Path, JSONObject], None],
        emit: Emit,
        debug_validation: bool,
        initial_behavior: TrainingState,
    ) -> None:
        self._collector = collector
        self._vocabulary = vocabulary
        self._actor = actor
        self._bridge = bridge
        self._planner = planner
        self._configuration = configuration
        if configuration.forking is not None and configuration.forking.enabled:
            raise ValueError(
                "Y-Tree K-way forking requires streaming rollout mode (asyncPipelineLag >= 2); "
                f"got asyncPipelineLag={configuration.async_pipeline_lag}",
            )
        self._write_evidence = write_evidence
        self._emit = emit
        self._debug_validation = debug_validation
        self._actor_behavior = initial_behavior

    def on_round_start(self, round_index: int) -> None:
        del round_index

    async def prepare_eval(self) -> None:
        return None

    def resume_after_eval(self) -> None:
        return None

    async def install_for_round(self, state: TrainingState, *, perm_round: int) -> None:
        await self._bridge.install(state, perm_round=perm_round)
        self._actor_behavior = state

    async def capture_round(self, round_index: int, attempt: Path) -> _CaptureOutput:
        cfg = self._configuration
        concurrency = cfg.rollout.concurrency
        planned_runs = cfg.groups_per_round * cfg.group_size
        behavior = self._actor_behavior
        behavior_id = behavior.version.policy_id
        capture_start = perf_counter()

        self._actor.reset_metrics()
        self._actor.set_width(min(cfg.rollout.target_batch_width, concurrency))
        write_json(attempt / "attempt.json", {
            "round": round_index,
            "behavior_policy_id": behavior_id,
            "behavior_optimizer_updates": behavior.version.optimizer_updates,
        })
        self._emit({"type": "rloo_round_started", "round": round_index, "planned_runs": planned_runs})
        captured_perm = self._bridge.current_perm
        self._actor.begin_critic_recording()
        try:
            openings, restarts = self._planner.build_batch_openings(round_index, behavior.curriculum)
            plans = (
                await self._collector.prepare_round(
                    openings, cfg.group_size, policy_id=behavior_id, policy_seed=cfg.training_seed,
                    restarts=restarts,
                )
                if restarts
                else await self._collector.prepare_round(
                    openings, cfg.group_size, policy_id=behavior_id, policy_seed=cfg.training_seed,
                )
            )
            plan_options = _round_options(round_index, cfg.rloo_options)

            def _on_slot(completed: int, r_idx: int = round_index) -> None:
                self._emit({
                    "type": "rloo_rollout_progress", "round": r_idx,
                    "completed_runs": completed, "planned_runs": planned_runs,
                })

            collection = await self._collector.collect_recipe_round(
                attempt, plans, vocabulary=self._vocabulary, write_summary=self._write_evidence,
                decision_budget=cfg.engine.decision_budget, policy_id=behavior_id,
                actor=self._actor, rollout_concurrency=concurrency, debug_validation=self._debug_validation,
                on_slot_finished=_on_slot, opening_priority=self._planner.opening_length_ema,
            )
            self._planner.record_completed_round(plans, collection.groups, cfg.engine.decision_budget)
            sampled_values = await asyncio.to_thread(self._actor.flush_critic_values)
            capture_compile = await self._actor.run(self._actor.model.scene_compile_metrics)
        except BaseException:
            self._actor.stop_critic_recording()
            raise
        finally:
            self._actor.record_critic_values = False

        batch_stats = self._actor.metrics()
        batch_stats["native_pool_cumulative"] = collection.native_stats
        return _CaptureOutput(
            round_index, behavior, attempt, capture_start, perf_counter(),
            batch_stats, capture_compile, collection.groups, plans, plan_options,
            sampled_critic_values=sampled_values,
            owner_tag_perm=captured_perm,
        )


class _StreamingRoundAdapter:
    """Round capture adapter backed by a live StreamingRolloutPool (async_lag >= 2)."""

    preserve_streaming_state_on_eval = True

    def __init__(
        self,
        *,
        pool: StreamingRolloutPool,
        bridge: ActorWeightBridge,
        planner: _OpeningPlanner,
        configuration: TrainingConfig,
        write_evidence: Callable[[Path, JSONObject], None],
        emit: Emit,
        get_training_state: Callable[[], TrainingState],
    ) -> None:
        self._pool = pool
        self._bridge = bridge
        self._planner = planner
        self._configuration = configuration
        self._write_evidence = write_evidence
        self._emit = emit
        self._get_training_state = get_training_state

    def on_round_start(self, round_index: int) -> None:
        self._planner.set_stream_round_hint(round_index)

    async def prepare_eval(self) -> None:
        await self._pool.pause()

    def resume_after_eval(self) -> None:
        self._pool.resume()

    async def install_for_round(self, state: TrainingState, *, perm_round: int) -> None:
        await self._bridge.refresh_streaming(self._pool, state, perm_round=perm_round)

    async def capture_round(self, round_index: int, attempt: Path) -> _CaptureOutput:
        cfg = self._configuration
        planned_runs = cfg.groups_per_round * cfg.group_size
        self._emit({"type": "rloo_round_started", "round": round_index, "planned_runs": planned_runs})

        def _on_slot(completed_cnt: int, r_idx: int = round_index) -> None:
            self._emit({
                "type": "rloo_rollout_progress", "round": r_idx,
                "completed_runs": completed_cnt, "planned_runs": planned_runs,
            })

        streamed = await self._pool.take_round_batch(
            target_groups=cfg.groups_per_round,
            output=attempt,
            write_summary=self._write_evidence,
            on_slot_finished=_on_slot,
        )
        write_json(attempt / "attempt.json", {
            "round": round_index,
            "behavior_policy_id": streamed.behavior_policy_id,
            "behavior_optimizer_updates": streamed.behavior_optimizer_updates,
        })
        self._planner.record_completed_round(streamed.plans, streamed.groups, cfg.engine.decision_budget)
        run_min_updates = {
            plan.slots[0].run_id: min_upd
            for plan, min_upd in zip(streamed.plans, streamed.episode_min_updates, strict=True)
        }
        cur_state = self._get_training_state()
        behavior_state = replace(
            cur_state,
            version=replace(
                cur_state.version,
                policy_id=streamed.behavior_policy_id,
                optimizer_updates=streamed.behavior_optimizer_updates,
            ),
        )
        return _CaptureOutput(
            round_index,
            behavior_state,
            attempt,
            streamed.started,
            streamed.ready,
            streamed.batch_stats,
            streamed.scene_compile,
            streamed.groups,
            streamed.plans,
            _round_options(round_index, cfg.rloo_options),
            sampled_critic_values=streamed.sampled_critic_values,
            owner_tag_perm=None,
            run_min_updates=run_min_updates,
            mean_step_updates=streamed.mean_step_updates,
            per_step_owner_tag_perm=True,
        )


class _OnlineTrainer:
    """Orchestrate evaluation, host qualification, Learner commits, GC, and graceful cancellation."""

    def __init__(
        self,
        *,
        experiment: Path,
        configuration: TrainingConfig,
        model: RecipePolicy,
        learner: DeviceExecutor,
        actor: RecipeActor,
        bridge: ActorWeightBridge,
        collector: RecipeCollector,
        vocabulary: RecipeVocabulary,
        publisher: CheckpointPublisher,
        executor: _RoundExecutor,
        plan_memory: RecipeTrainingMemory,
        memory_calibrator: MemoryCalibrator | None,
        planner: _OpeningPlanner,
        attempts: Iterator[Path],
        write_evidence: Callable[[Path, JSONObject], None],
        housekeeper: ThreadPoolExecutor,
        host_pool: ThreadPoolExecutor,
        emit: Emit,
        policy_id: Callable[[int], str],
        gpu_snapshot: Callable[[], JSONObject] | None,
        cpu_sampler: CpuUtilizationSampler,
        collect_between_rounds: bool,
        debug_validation: bool,
        started: float,
        run_id: str | None,
        initial_state: TrainingState,
    ) -> None:
        self._experiment = experiment
        self._configuration = configuration
        self._model = model
        self._learner = learner
        self._actor = actor
        self._bridge = bridge
        self._collector = collector
        self._vocabulary = vocabulary
        self._publisher = publisher
        self._executor = executor
        self._plan_memory = plan_memory
        self._memory_calibrator = memory_calibrator
        self._planner = planner
        self._attempts = attempts
        self._write_evidence = write_evidence
        self._housekeeper = housekeeper
        self._host_pool = host_pool
        self._emit = emit
        self._policy_id = policy_id
        self._gpu_snapshot = gpu_snapshot
        self._cpu_sampler = cpu_sampler
        self._collect_between_rounds = collect_between_rounds
        self._debug_validation = debug_validation
        self._started = started
        self._run_id = run_id
        self._fixed_openings = fixed_targets(configuration)
        self._recent_win_rates = _RecentWinRateTracker()
        self.training_state = initial_state
        self._process_peak = memory_peak()
        self._last_commit = perf_counter()
        self._committing: asyncio.Task[TrainingState] | None = None
        self._releasing: asyncio.Future[None] | None = None

    async def _run_learner[Result](self, work: Callable[[], Result]) -> Result:
        return await asyncio.get_running_loop().run_in_executor(self._learner, work)

    async def _drain_commit(self) -> None:
        if self._committing is not None:
            self.training_state = await asyncio.shield(self._committing)
            self._committing = None

    async def _drain_releasing(self) -> None:
        if self._releasing is not None:
            await self._releasing
            self._releasing = None

    async def evaluate(self, *, preserve_streaming_state: bool = False) -> None:
        cfg = self._configuration
        current = self.training_state
        completed = current.version.completed_rounds
        course = current.curriculum
        targets = course.evaluation_targets() if course is not None else self._fixed_openings
        if not _evaluation_due(cfg, completed) or _evaluation_already_completed(current, targets):
            return
        receipts = dict(current.evaluation_receipts or {})
        try:
            async with self._bridge.eval_mode(current, preserve_streaming_state=preserve_streaming_state):
                if course is None:
                    pass_receipts = dict(receipts)
                    try:
                        final_reports = await evaluate_recipes(
                            self._experiment, current.version, self._actor, self._vocabulary, cfg, self._emit,
                            targets=targets, collector=self._collector, concurrency=cfg.rollout.concurrency,
                            receipts=pass_receipts, debug_validation=self._debug_validation,
                        )
                    finally:
                        receipts.update(pass_receipts)
                    final_targets = targets
                    advanced = None
                    decisions = None
                else:
                    final_targets, final_reports, advanced, decisions = await self._evaluate_curriculum(
                        current, course, targets, receipts,
                    )
            assert cfg.evaluation is not None
            summary = evaluation_summary(
                current.version, final_targets, final_reports, greedy=cfg.evaluation.greedy,
                expected_attempts=len(cfg.evaluation.seeds),
            )
            if course is not None:
                summary["panel"] = "curriculum"
            self._emit(summary)
            evaluated = _evaluated_state(current, final_targets)
            promoted = False
            if advanced is not None and decisions is not None:
                promoted = any(row["promoted"] for row in decisions)
                evaluated = replace(evaluated, curriculum=advanced)
                self._emit({
                    "type": "rloo_curriculum", "round": completed,
                    "characters": list[JSONValue](decisions),
                })
            self.training_state = evaluated
        except (Exception, asyncio.CancelledError) as error:
            self.training_state = replace(current, evaluation_receipts=receipts or None)
            # Cancellation is published after sealing the Actor in the outer handler.
            if not isinstance(error, asyncio.CancelledError):
                await self._publisher.publish(self.training_state, "evaluation_error")
            raise
        await self._publisher.publish_if_due(
            self.training_state, final=completed == cfg.rounds, promoted=promoted,
        )

    async def _evaluate_curriculum(
        self,
        current: TrainingState,
        course: CurriculumState,
        targets: tuple[RunTarget, ...],
        receipts: JSONObject,
    ) -> tuple[tuple[RunTarget, ...], list[JSONObject], CurriculumState, list[JSONObject]]:
        cfg = self._configuration
        completed = current.version.completed_rounds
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
                    self._experiment, current.version, self._actor, self._vocabulary, cfg, self._emit,
                    targets=active_targets, collector=self._collector, concurrency=cfg.rollout.concurrency,
                    receipts=pass_receipts, debug_validation=self._debug_validation,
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
        decisions = [merge_cascade_decision(steps_by_char[norm]) for norm in ordered_norms]
        return final_targets, final_reports, active_course, decisions

    async def _finalize_capture(self, raw: _CaptureOutput) -> _OnlineBatch:
        # Run pure-CPU round aggregation and history-independent RLOO layout
        # planning on the host executor so they overlap with the prior Learner update.
        events_buffer: list[JSONValue] = []
        cfg = self._configuration

        def _finalize_and_plan() -> tuple[
            list[list[Rollout[RecipeStep]]], list[str], JSONObject, object | None,
        ]:
            groups, sources, summary = _round_objectives(
                raw.groups, raw.round_plans, evidence=raw.attempt / "groups.json",
                round_index=raw.round_index, emit=events_buffer.append,
                rewards=cfg.rewards, gamma=cfg.rloo_options.gamma,
                emit_groups=self._debug_validation,
            )
            precomputed: object | None = None
            if groups:
                precomputed = prepare_round_work(
                    self._model, groups, raw.plan_options,
                    debug_validation=self._debug_validation, memory=self._plan_memory,
                )
            return groups, sources, summary, precomputed

        groups, sources, summary, precomputed = await asyncio.get_running_loop().run_in_executor(
            self._host_pool, _finalize_and_plan,
        )
        self._recent_win_rates.record_summary(summary)
        fork_diag = raw.batching.get("fork_diagnostics")
        if isinstance(fork_diag, dict):
            summary.update(fork_diag)
        for event in events_buffer:
            self._emit(event)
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

    async def _commit(self, round_index: int, state: TrainingState, batch: _OnlineBatch) -> TrainingState:
        cfg = self._configuration
        off_policy, round_opts = batch.prepare_commit(
            round_index, state, cfg.rloo_options, max_round_lag=cfg.async_pipeline_lag,
        )
        summary = batch.summary
        self._emit({
            "type": "rloo_update_started",
            "round": round_index,
            "valid_runs": summary["valid_runs"],
            "mean_native_progress": summary["mean_native_progress"],
            "mean_return": summary["mean_return"],
        })

        wait_event = self._bridge.take_sync_event()

        def _run_update() -> _RoundUpdate:
            if wait_event is not None:
                torch.cuda.current_stream().wait_event(wait_event)
            if batch.per_step_owner_tag_perm:
                self._model.entities.set_owner_tag_perm(self._bridge.identity_perm)
            elif batch.owner_tag_perm is not None:
                self._model.entities.set_owner_tag_perm(batch.owner_tag_perm)
            return self._executor.update(
                round_index, batch, off_policy=off_policy, round_options=round_opts,
            )

        result = await self._run_learner(_run_update)
        metrics, update_seconds = result.metrics, result.seconds
        batch.record_update(metrics, update_seconds, self._memory_calibrator, debug_validation=self._debug_validation)
        if self._gpu_snapshot is not None:
            summary["gpu"] = self._gpu_snapshot()
        cpu_util = self._cpu_sampler.sample()
        if cpu_util is not None:
            summary["cpu_utilization"] = cpu_util
        summary.update(result.rates)
        updated = _committed_state(
            state, round_index=round_index, metrics=metrics, policy_id=self._policy_id, ready=self._learner.ready(),
        )
        metrics_path = batch.attempt / "metrics.json"
        self._write_evidence(metrics_path, batch.metrics_payload(
            round_index, learner_updates_before=state.version.optimizer_updates,
            update_seconds=update_seconds, memory_budget_mib=cfg.training_memory_budget_mib,
            learner_scene_compile=result.scene_compile,
        ))
        saved, checkpoint_seconds = None, 0.0
        if not _evaluation_due(cfg, round_index):
            saved, checkpoint_seconds = await self._publisher.publish_if_due(updated, final=round_index == cfg.rounds)
        decisions = metrics.policy_objective_decision_count if metrics.did_update else 0
        committed = perf_counter()
        elapsed = committed - batch.started
        interval = committed - self._last_commit
        self._last_commit = committed
        round_peak = memory_peak()
        self._process_peak = max(self._process_peak, round_peak)
        reset_memory_peak()
        self._emit({
            "type": "rloo_round_committed", "round": round_index, "checkpoint": str(saved) if saved else None,
            "policy_id": updated.version.policy_id, "eligible_groups": summary["eligible_groups"],
            "behavior_policy_id": batch.behavior.policy_id,
            "behavior_optimizer_updates": batch.behavior.optimizer_updates,
            "optimizer_updates": updated.version.optimizer_updates,
            "commit_interval_seconds": interval,
            "committed_policy_decisions": decisions,
            "committed_policy_decisions_per_second": decisions / interval,
            "round_wall_seconds": elapsed, "checkpoint_wall_seconds": checkpoint_seconds,
            "elapsed_seconds": committed - self._started, "round_peak_device_active_bytes": round_peak,
            "peak_device_active_bytes": self._process_peak,
            "device_active_bytes": memory_active(), "device_cache_bytes": memory_cache(),
            "metrics": str(metrics_path), "summary": summary,
        })
        # Only the CPU trajectories remain. Drop them on a dedicated
        # reclaim thread so the Learner and next round never wait.
        await self._drain_releasing()
        self._releasing = asyncio.get_running_loop().run_in_executor(self._housekeeper, batch.release)
        return updated

    async def _commit_after_finalize(
        self, round_idx: int, state: TrainingState, finalized: asyncio.Task[_OnlineBatch],
    ) -> TrainingState:
        batch = await finalized
        return await self._commit(round_idx, state, batch)

    async def _run_rounds(self, adapter: _RoundCaptureAdapter, *, start_round: int) -> None:
        cfg = self._configuration
        rounds = cfg.rounds
        async_lag = cfg.async_pipeline_lag
        for round_index in range(start_round, rounds + 1):
            adapter.on_round_start(round_index)
            if self._committing is not None and _evaluation_due(cfg, round_index - 1):
                await self._drain_commit()
                await self._drain_releasing()
                await adapter.prepare_eval()
                await self.evaluate(preserve_streaming_state=adapter.preserve_streaming_state_on_eval)
                self._cpu_sampler.sample()
                await adapter.install_for_round(self.training_state, perm_round=round_index)
                adapter.resume_after_eval()

            attempt = next(self._attempts)
            raw = await adapter.capture_round(round_index, attempt)
            finalizing = asyncio.create_task(self._finalize_capture(raw))
            del raw

            if async_lag == 0:
                self._committing = asyncio.create_task(
                    self._commit_after_finalize(round_index, self.training_state, finalizing),
                )
                del finalizing
                await self._drain_commit()
                if round_index < rounds:
                    if _evaluation_due(cfg, round_index):
                        await self._drain_releasing()
                        await self.evaluate()
                        self._cpu_sampler.sample()
                    if self._collect_between_rounds and round_index % _GC_INTERVAL == 0:
                        await self._drain_releasing()
                        gc.collect()
                    await adapter.install_for_round(self.training_state, perm_round=round_index + 1)
                continue

            try:
                await self._drain_commit()
                if self._collect_between_rounds and round_index < rounds and round_index % _GC_INTERVAL == 0:
                    await finalizing
                    await self._drain_releasing()
                    gc.collect()
                if round_index < rounds:
                    await adapter.install_for_round(self.training_state, perm_round=round_index + 1)
            except BaseException:
                finalizing.cancel()
                with suppress(BaseException):
                    await finalizing
                raise
            self._committing = asyncio.create_task(
                self._commit_after_finalize(round_index, self.training_state, finalizing),
            )
            del finalizing

        await self._drain_commit()
        await self._drain_releasing()

    async def run(self) -> None:
        cfg = self._configuration
        rounds = cfg.rounds
        initial_completed = self.training_state.version.completed_rounds
        try:
            await self.evaluate()
            self._last_commit = perf_counter()
            self._cpu_sampler.sample()
            await self._bridge.install(self.training_state, perm_round=initial_completed + 1)
            if cfg.async_pipeline_lag >= 2 and initial_completed < rounds:
                initial_epoch = WeightEpoch(
                    epoch=0,
                    policy_id=self.training_state.version.policy_id,
                    optimizer_updates=self.training_state.version.optimizer_updates,
                    owner_tag_perm=self._bridge.current_perm_numpy(),
                )
                concurrency = cfg.rollout.concurrency
                self._actor.set_width(min(cfg.rollout.target_batch_width, concurrency))

                def _plan_factory(count: int) -> list[GroupPlan]:
                    cur_state = self.training_state
                    policy_label = self._bridge.installed or cur_state.version.policy_id
                    return self._planner.build_streaming_plans(
                        count,
                        state=cur_state,
                        policy_label=policy_label,
                        engine_options=self._collector.options,
                    )

                async with StreamingRolloutPool(
                    collector=self._collector,
                    vocabulary=self._vocabulary,
                    actor=self._actor,
                    plan_factory=_plan_factory,
                    capacity=concurrency,
                    decision_budget=cfg.engine.decision_budget,
                    privileged=True,
                    audit=self._debug_validation,
                    initial_epoch=initial_epoch,
                    forking=cfg.forking,
                    reward_config=cfg.rewards,
                    gamma=cfg.rloo_options.gamma,
                    win_rate_provider=self._recent_win_rates.recent_win_rate,
                    training_seed=cfg.training_seed,
                ) as stream_pool:
                    streaming_adapter = _StreamingRoundAdapter(
                        pool=stream_pool,
                        bridge=self._bridge,
                        planner=self._planner,
                        configuration=cfg,
                        write_evidence=self._write_evidence,
                        emit=self._emit,
                        get_training_state=lambda: self.training_state,
                    )
                    await self._run_rounds(streaming_adapter, start_round=initial_completed + 1)
            elif initial_completed < rounds:
                batch_adapter = _BatchRoundAdapter(
                    collector=self._collector,
                    vocabulary=self._vocabulary,
                    actor=self._actor,
                    bridge=self._bridge,
                    planner=self._planner,
                    configuration=cfg,
                    write_evidence=self._write_evidence,
                    emit=self._emit,
                    debug_validation=self._debug_validation,
                    initial_behavior=self.training_state,
                )
                await self._run_rounds(batch_adapter, start_round=initial_completed + 1)

            await self.evaluate()
            self._emit({
                "type": "rloo_completed",
                "round": self.training_state.version.completed_rounds,
                "target_rounds": rounds,
                "policy_id": self.training_state.version.policy_id,
                "optimizer_updates": self.training_state.version.optimizer_updates,
                **({"run_id": self._run_id} if self._run_id is not None else {}),
            })
        except asyncio.CancelledError:
            self._emit({"type": "rloo_stopping"})
            if self._committing is not None:
                # A learner thread can still mutate the optimizer after cancellation.
                self.training_state = await self._committing
                self._committing = None
            # Cancellation can leave a serial capture executing on the device thread.
            await self._bridge.seal_graphs()
            await self._publisher.publish(self.training_state, "interrupt")
            raise
        finally:
            if self._committing is not None:
                with suppress(BaseException):
                    await self._committing
                self._committing = None
            await self._drain_releasing()
            await self._publisher.close()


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


class _UpdateHook(Protocol):
    def wrap_update(self, fn: Callable[..., Any]) -> Callable[..., Any]: ...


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
    profiler_hooks: _UpdateHook | None = None,
) -> None:
    from autospire.gpu_telemetry import CpuUtilizationSampler
    from autospire.rollouts.recipe_collection import RecipeCollector as CollectorCls

    if restored is not None and init_from is not None:
        raise ValueError("Cannot combine a resumed checkpoint with --init-from")
    validate_rl_training_config(model_config, configuration)
    if (
        configuration.forking is not None
        and configuration.forking.enabled
        and configuration.async_pipeline_lag < 2
    ):
        raise ValueError(
            "Y-Tree K-way forking requires streaming rollout mode (asyncPipelineLag >= 2); "
            f"got asyncPipelineLag={configuration.async_pipeline_lag}",
        )
    options = configuration.rloo_options
    memory_budget_mib = configuration.training_memory_budget_mib
    optimizer_config = configuration.optimizer_configuration()
    model_configuration = model_config.to_json()
    learner_session = uuid4().hex
    checkpoints = experiment / "checkpoints"
    evidence = experiment / "rollouts"
    started = perf_counter()
    concurrency = configuration.rollout.concurrency
    training_seed = configuration.training_seed
    store = (
        CheckpointStore(checkpoint_store, experiment, configuration.fields)
        if isinstance(checkpoint_store, Path)
        else checkpoint_store
    )
    _configure_memory()

    with (
        ExperimentLock(experiment),
        telemetry if telemetry is not None else nullcontext() as gpu_snapshot,
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="autospire-housekeeper") as housekeeper,
        _round_json_writer(housekeeper) as write_evidence,
        ThreadPoolExecutor(max_workers=host_workers().host, thread_name_prefix="autospire-host") as host_pool,
        open_event_journal(
            experiment / "events.jsonl",
            emit=emit,
            skip_types=TRANSIENT_TRAINING_EVENT_TYPES,
            forward_skipped=True,
        ) as record_event,
        DeviceExecutor("autospire-learner", default_device()) as learner,
    ):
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
        async with CollectorCls(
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
                policy_id=policy_id, emit=record_event, ema_decay=options.ema_decay, init_from=init_from,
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
                directory=checkpoints, mirror=store, learner=learner, emit=record_event, model=model,
                optimizer=optimizer, ema=ema,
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
                record_event(_started_event(
                    experiment=experiment, model=model, model_config=model_config,
                    model_configuration=model_configuration, configuration=configuration,
                    version=version, move_id=move_id, critic_move_count=critic_move_count,
                    checkpoint_every_rounds=resolved_checkpoint_every,
                    checkpoint_archive_every_rounds=resolved_checkpoint_archive,
                    elapsed_seconds=perf_counter() - started,
                    run_id=run_id, mode=mode, commit=commit, adjustment_note=adjustment_note,
                    init_from=resolved_init_from,
                ))
                proximal_snapshot = await run_learner(model.make_public_snapshot)

                def _base_train_step(*args: Any, **kwargs: Any) -> Any:
                    return train_rloo(*args, **kwargs)

                train_step = (
                    profiler_hooks.wrap_update(_base_train_step)
                    if profiler_hooks is not None
                    else _base_train_step
                )
                executor = _RoundExecutor(
                    model=model, optimizer=optimizer,
                    debug_validation=debug_validation, memory_budget_bytes=memory_budget_mib * _MIB,
                    calibrator=memory_calibrator, host_executor=host_pool,
                    train_step=train_step,
                    collect_curriculum=configuration.curriculum is not None,
                    ema=ema,
                    training_seed=training_seed,
                    proximal_snapshot=proximal_snapshot,
                )
                bridge = ActorWeightBridge(
                    actor=actor,
                    learner_model=model,
                    learner=learner,
                    ema=ema,
                    training_seed=training_seed,
                )
                planner = _OpeningPlanner(
                    fixed_openings=fixed_targets(configuration),
                    training_seed=training_seed,
                    groups_per_round=configuration.groups_per_round,
                    restart_fraction=configuration.restart_fraction,
                    restart_bank_size=configuration.restart_bank_size,
                    initial_completed_rounds=version.completed_rounds,
                )
                trainer = _OnlineTrainer(
                    experiment=experiment,
                    configuration=configuration,
                    model=model,
                    learner=learner,
                    actor=actor,
                    bridge=bridge,
                    collector=collector,
                    vocabulary=vocabulary,
                    publisher=publisher,
                    executor=executor,
                    plan_memory=plan_memory,
                    memory_calibrator=memory_calibrator,
                    planner=planner,
                    attempts=attempts,
                    write_evidence=write_evidence,
                    housekeeper=housekeeper,
                    host_pool=host_pool,
                    emit=record_event,
                    policy_id=policy_id,
                    gpu_snapshot=gpu_snapshot,
                    cpu_sampler=CpuUtilizationSampler(),
                    collect_between_rounds=collect_between_rounds,
                    debug_validation=debug_validation,
                    started=started,
                    run_id=run_id,
                    initial_state=training_state,
                )
                await trainer.run()
