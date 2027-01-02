"""Continuous streaming native rollout pool with per-step weight-epoch & owner-tag tracking."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass, replace
from pathlib import Path
from threading import Event, Lock, Thread
from time import perf_counter
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from numpy.typing import NDArray

from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH, ForkingConfig, RewardConfig
from autospire.engine import EngineError
from autospire.engine.rollout import NativeRollout
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject, write_json
from autospire.recipes import RecipeError, RecipeVocabulary
from autospire.rollouts.native_steps import RecipeEpisode, _Attempt, materialize_completed_slot
from autospire.rollouts.qualification import GroupPlan
from autospire.rollouts.recipe_collection import (
    RecipeCollector,
    RecipeGroupResult,
    _group_result,
)
from autospire.rollouts.ytree_families import (
    FamilyBuffer,
    ReleasedEpisode,
    compute_child_suffix_outcome,
)

if TYPE_CHECKING:
    from autospire.torch_model.actor_graph import KWaySampleResult
    from autospire.torch_model.recipe_runtime import RecipeActor


@dataclass(frozen=True, slots=True)
class WeightEpoch:
    """Actor weight & owner-tag identity active during one streaming weight generation."""

    epoch: int
    policy_id: str
    optimizer_updates: int
    owner_tag_perm: NDArray[np.int32] | None


@dataclass(frozen=True, slots=True)
class StreamingRoundResult:
    """One completed streaming batch of `groups_per_round` episodes ready for Learner commit."""

    plans: list[GroupPlan]
    groups: tuple[RecipeGroupResult, ...]
    native_stats: JSONObject
    sampled_critic_values: dict[int, tuple[float, float]]
    episode_min_updates: list[int]
    episode_max_updates: list[int]
    min_step_updates: int
    max_step_updates: int
    mean_step_updates: float
    behavior_policy_id: str
    behavior_optimizer_updates: int
    started: float
    ready: float
    batch_stats: JSONObject
    scene_compile: JSONObject
    fork_diagnostics: JSONObject | None = None


@dataclass(slots=True)
class _CompletedEpisode:
    plan: GroupPlan
    attempt: _Attempt
    retry_reason: str | None


def _plans_to_starts(
    plans: list[GroupPlan], *, record_steps: bool, audit: bool,
) -> tuple[list[tuple[str, str, int, str, int, int, bool, bool]], list[tuple[int, ...]] | None]:
    starts: list[tuple[str, str, int, str, int, int, bool, bool]] = []
    prefixes: list[tuple[int, ...]] = []
    for plan in plans:
        if len(plan.slots) != 1:
            raise RecipeError(f"Streaming rollout requires groupSize == 1, got {len(plan.slots)}")
        slot = plan.slots[0]
        starts.append((
            plan.start.character,
            plan.start.seed,
            plan.start.ascension,
            slot.run_id,
            slot.group_slot,
            slot.policy_seed,
            record_steps,
            audit,
        ))
        prefixes.append(plan.restart_prefix)
    return starts, (prefixes if any(prefixes) else None)


class StreamingRolloutPool:
    """Persistent Rust rollout pool that recycles completed slots immediately without round barriers."""

    def __init__(
        self,
        *,
        collector: RecipeCollector,
        vocabulary: RecipeVocabulary,
        actor: RecipeActor,
        plan_factory: Callable[[int], list[GroupPlan]],
        capacity: int,
        decision_budget: int,
        privileged: bool,
        audit: bool,
        initial_epoch: WeightEpoch,
        retries: int = 1,
        max_buffered_completed: int | None = None,
        forking: ForkingConfig | None = None,
        reward_config: RewardConfig | None = None,
        gamma: float = 1.0,
        win_rate_provider: Callable[[str], float | None] | None = None,
        training_seed: int = 0,
    ) -> None:
        if capacity <= 0:
            raise ValueError("Streaming rollout pool capacity must be positive")
        self._collector = collector
        self._vocabulary = vocabulary
        self._actor = actor
        self._plan_factory = plan_factory
        self._capacity = capacity
        self._max_buffered = max(capacity, max_buffered_completed or capacity)
        self._budget = decision_budget
        self._privileged = privileged
        self._audit = audit
        self._retries = retries
        self._executor: ThreadPoolExecutor = collector._host_executor
        raw_depth = getattr(getattr(actor, "model", None), "noncombat_map_depth", DEFAULT_NONCOMBAT_MAP_DEPTH)
        self._scene_depth = raw_depth if type(raw_depth) is int and raw_depth >= 0 else DEFAULT_NONCOMBAT_MAP_DEPTH

        self._forking_config = forking if (forking is not None and forking.enabled) else None
        self._reward_config = reward_config if reward_config is not None else RewardConfig()
        self._gamma = float(gamma)
        self._families: FamilyBuffer | None = (
            FamilyBuffer(
                root_capacity=capacity,
                config=self._forking_config,
                reward_config=self._reward_config,
                gamma=self._gamma,
                training_seed=training_seed,
                win_rate_provider=win_rate_provider,
            )
            if self._forking_config is not None
            else None
        )
        self._fork_reserve = self._families.fork_reserve if self._families is not None else 0
        self._native_capacity = self._capacity + self._fork_reserve
        self._shutdown_degraded_episodes: tuple[RecipeEpisode, ...] = ()

        self._lock = Lock()
        self._epochs: dict[int, WeightEpoch] = {initial_epoch.epoch: initial_epoch}
        self._current_epoch = initial_epoch
        self._completed_rounds = 0
        self._active_plans: dict[str, GroupPlan] = {}
        self._completed: deque[_CompletedEpisode] = deque()
        self._mat_futures: deque[Future[None]] = deque()
        self._error: BaseException | None = None
        self._waiter_target: int = 0
        self._waiter_future: asyncio.Future[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._on_slot_callback: Callable[[int], None] | None = None
        self._round_completed_emitted = 0
        self._last_timeout_scan_round: int = -1

        self._stop_requested = Event()
        self._pause_requested = Event()
        self._paused_ack = Event()
        self._resume_event = Event()
        self._resume_event.set()
        self._backpressure_event = Event()
        self._backpressure_event.set()
        self._paused = False

        self._engine: NativeRollout | None = None
        self._drive_thread: Thread | None = None

    @property
    def fork_reserve(self) -> int:
        return self._fork_reserve

    @property
    def native_capacity(self) -> int:
        return self._native_capacity

    @property
    def family_buffer(self) -> FamilyBuffer | None:
        return self._families

    @property
    def shutdown_degraded_episodes(self) -> tuple[RecipeEpisode, ...]:
        return self._shutdown_degraded_episodes

    def _logical_round_locked(self) -> int:
        return max(self._completed_rounds, self._current_epoch.epoch)

    def _enqueue_completed_locked(
        self, released: Sequence[ReleasedEpisode],
    ) -> asyncio.AbstractEventLoop | None:
        if not released:
            return None
        for plan, attempt, retry_reason in released:
            self._completed.append(_CompletedEpisode(plan=plan, attempt=attempt, retry_reason=retry_reason))
        if len(self._completed) >= self._max_buffered:
            self._backpressure_event.clear()
        return self._loop

    def _notify_loop(self, loop: asyncio.AbstractEventLoop | None) -> None:
        if loop is not None:
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(self._wake_waiter_on_loop)

    def _scan_family_timeouts(self, *, force: bool = False) -> None:
        families = self._families
        if families is None:
            return
        with self._lock:
            logical_round = self._logical_round_locked()
            if not force and logical_round == self._last_timeout_scan_round:
                return
            self._last_timeout_scan_round = logical_round
            if families.pending_family_count == 0:
                return
            released = families.scan_timeouts(logical_round)
            loop = self._enqueue_completed_locked(released)
        self._notify_loop(loop)

    def _is_fork_child_slot(self, slot_id: int) -> bool:
        families = self._families
        if families is None:
            return False
        with self._lock:
            return families.is_fork_child_slot(slot_id)

    def _fork_child_slots_snapshot(self) -> frozenset[int]:
        families = self._families
        if families is None:
            return frozenset()
        with self._lock:
            return families.fork_child_slots

    async def __aenter__(self) -> Self:
        await self._collector.load_catalog()
        if self._privileged:
            await self._collector.bind_critic_vocabulary(self._vocabulary)
        self._loop = asyncio.get_running_loop()
        self._actor.reset_metrics()
        self._actor.begin_streaming_tracking(self._current_epoch.epoch)
        if self._privileged:
            self._actor.begin_critic_recording()

        initial_plans = self._plan_factory(self._capacity)
        with self._lock:
            for plan in initial_plans:
                self._active_plans[plan.slots[0].run_id] = plan
            if self._families is not None:
                self._families.register_roots(initial_plans)
        starts, prefixes = _plans_to_starts(initial_plans, record_steps=True, audit=self._audit)
        workers = host_workers()
        self._engine = NativeRollout.new_batched(
            self._vocabulary.message,
            starts,
            workers=workers.rust,
            privileged=self._privileged,
            timeout_ms=max(1, int(self._collector.options.timeout * 1000)),
            max_steps=self._budget,
            retries=self._retries,
            capacity=self._native_capacity,
            scene_depth=self._scene_depth,
            prefixes=prefixes,
            streaming=True,
        )
        self._drive_thread = Thread(target=self._drive_loop, name="autospire-stream-drive", daemon=True)
        self._drive_thread.start()
        return self

    async def __aexit__(
        self,
        _exc_type: type[BaseException] | None,
        _error: BaseException | None,
        _traceback: TracebackType | None,
    ) -> None:
        await self.close()

    def _record_error(self, exc: BaseException) -> None:
        notify_loop: asyncio.AbstractEventLoop | None = None
        with self._lock:
            if self._error is None:
                self._error = exc
            notify_loop = self._loop
        self._stop_requested.set()
        self._resume_event.set()
        self._backpressure_event.set()
        if self._engine is not None:
            self._engine.stop()
        if notify_loop is not None:
            with suppress(RuntimeError):
                notify_loop.call_soon_threadsafe(self._wake_waiter_on_loop)

    def _wake_waiter_on_loop(self) -> None:
        with self._lock:
            fut = self._waiter_future
            err = self._error
            ready_count = len(self._completed)
            target = self._waiter_target
            on_slot = self._on_slot_callback
            if on_slot is not None and ready_count > self._round_completed_emitted and target > 0:
                self._round_completed_emitted = min(ready_count, target)
                emit_val = self._round_completed_emitted
            else:
                emit_val = None
            should_finish = fut is not None and not fut.done() and (err is not None or ready_count >= target)
            if should_finish:
                self._waiter_future = None
                self._waiter_target = 0
                self._on_slot_callback = None
        if on_slot is not None and emit_val is not None:
            with suppress(BaseException):
                on_slot(emit_val)
        if should_finish and fut is not None and not fut.done():
            if err is not None:
                fut.set_exception(err)
            else:
                fut.set_result(None)

    def _materialize_one(self, item: Any, plan: GroupPlan) -> None:
        try:
            engine = self._engine
            assert engine is not None
            retry_reason: str | None = item.retry_reason
            parent_attempt = int(getattr(item, "attempt", 0))
            attempt = materialize_completed_slot(
                item,
                engine=engine,
                policy_id=plan.policy_id,
                privileged=self._privileged,
                audit=self._audit,
                diagnostic=False,
                scene_depth=self._scene_depth,
                summary_only=False,
            )
            if attempt.run is not None and plan.is_restart:
                attempt.run = replace(attempt.run, episode_kind="restart")
            with self._lock:
                if self._families is not None:
                    released_item = self._families.on_parent_materialized(
                        plan,
                        attempt,
                        retry_reason,
                        parent_attempt=parent_attempt,
                        current_epoch=self._current_epoch.epoch,
                    )
                    released: tuple[ReleasedEpisode, ...] = () if released_item is None else (released_item,)
                else:
                    released = ((plan, attempt, retry_reason),)
                loop = self._enqueue_completed_locked(released)
            self._notify_loop(loop)
        except BaseException as exc:  # noqa: BLE001 - Propagate worker error to pool consumer.
            self._record_error(exc)

    def _on_sampled_batch(
        self,
        batch: Any,
        ordinals: list[int],
        _logps: list[float] | None,
        kway: KWaySampleResult | None,
    ) -> None:
        families = self._families
        if families is None or self._stop_requested.is_set():
            return
        engine = self._engine
        assert engine is not None
        now = perf_counter()

        slots = batch.slots
        timeout_loop = None
        with self._lock:
            if families.has_unrecorded_children:
                families.note_sampled_child_slots(slots, now)
            logical_round = self._logical_round_locked()
            if logical_round != self._last_timeout_scan_round:
                self._last_timeout_scan_round = logical_round
                if families.pending_family_count > 0:
                    timeout_released = families.scan_timeouts(logical_round)
                    timeout_loop = self._enqueue_completed_locked(timeout_released)
            child_slots_snap = families.fork_child_slots
        self._notify_loop(timeout_loop)

        if kway is None or not slots:
            return

        # Fast pre-filter before pulling the remaining 8 PyO3 Python lists:
        # skip combat (~75%) and fork_child (~35%) rows unless reset_flags is set.
        scene_kinds = batch.scene_kinds
        reset_flags = batch.reset_flags
        active_scenes = families.active_scene_ids
        candidate_indices: list[int] = []
        skipped_roots = 0
        for i, (slot_id, sc, is_reset) in enumerate(zip(slots, scene_kinds, reset_flags, strict=True)):
            if slot_id in child_slots_snap:
                continue
            if is_reset or sc in active_scenes:
                candidate_indices.append(i)
            else:
                skipped_roots += 1

        if not candidate_indices:
            if skipped_roots:
                with self._lock:
                    families.record_skipped_root_steps(skipped_roots)
            return

        fork_candidates_fn = getattr(batch, "fork_candidates", None)
        if callable(fork_candidates_fn):
            (
                run_ids,
                characters,
                acts,
                floors,
                positions,
                policy_seeds,
                visible_keys,
                action_counts,
            ) = fork_candidates_fn(candidate_indices)
            sparse_candidates = True
        else:
            run_ids = batch.run_ids
            characters = batch.characters
            acts = batch.acts
            floors = batch.floors
            positions = batch.positions
            policy_seeds = batch.policy_seeds
            visible_keys = batch.visible_keys
            action_counts = batch.action_counts
            sparse_candidates = False

        with self._lock:
            if skipped_roots:
                families.record_skipped_root_steps(skipped_roots)
            planned = families.plan_batch_forks(
                slots=slots,
                run_ids=run_ids,
                characters=characters,
                scene_kinds=scene_kinds,
                acts=acts,
                floors=floors,
                positions=positions,
                policy_seeds=policy_seeds,
                visible_keys=visible_keys,
                action_counts=action_counts,
                reset_flags=reset_flags,
                main_ordinals=ordinals,
                kway_ordinals=kway.ordinals,
                kway_base_logps=kway.base_logps,
                kway_top1_probs=kway.top1_probs,
                kway_entropies=kway.entropies,
                kway_eligible_counts=kway.eligible_counts,
                indices=candidate_indices,
                sparse_candidates=sparse_candidates,
            )
            epoch_now = self._current_epoch.epoch
            round_now = self._logical_round_locked()
        if not planned:
            return

        all_reqs = [req for pf in planned for req in pf.requests]
        dispatched_at = perf_counter()
        try:
            child_slot_ids = engine.fork_batch(batch, all_reqs, immediate_only=True)
        except EngineError as exc:
            with self._lock:
                families.rollback_batch_forks(planned)
            msg = str(exc)
            if "Insufficient native rollout capacity" in msg or "Stale" in msg:
                return
            raise
        except BaseException:
            with self._lock:
                families.rollback_batch_forks(planned)
            raise

        with self._lock:
            families.commit_batch_forks(
                planned,
                child_slot_ids,
                current_epoch=epoch_now,
                current_round=round_now,
                dispatched_at=dispatched_at,
            )

    def _on_ended(self, ended_slots: list[Any]) -> None:
        if self._stop_requested.is_set() or not ended_slots:
            return
        engine = self._engine
        assert engine is not None
        families = self._families
        ended_roots: list[tuple[Any, GroupPlan]] = []
        ended_children: list[tuple[Any, Any]] = []
        with self._lock:
            for item in ended_slots:
                run_id = str(item.run_id)
                if families is not None and families.is_fork_child_run_id(run_id):
                    child = families.pop_ended_child(run_id)
                    if child is not None:
                        ended_children.append((item, child))
                    continue
                plan = self._active_plans.pop(run_id, None)
                if plan is None:
                    raise RecipeError(f"Unknown streaming rollout run_id={run_id!r}")
                if families is not None:
                    families.on_root_ended(run_id)
                ended_roots.append((item, plan))
            # Prune already-finished materialization futures to keep deque bounded.
            while self._mat_futures and self._mat_futures[0].done():
                self._mat_futures.popleft()

        # Process return-only fork children directly from suffix_credit_deltas (never refill roots!).
        if ended_children and families is not None:
            now = perf_counter()
            child_outcomes = [
                (
                    child,
                    *compute_child_suffix_outcome(
                        item, reward_config=self._reward_config, gamma=self._gamma,
                    ),
                    float(getattr(item, "wall_ms", 0.0)),
                )
                for item, child in ended_children
            ]
            released_from_children: list[ReleasedEpisode] = []
            with self._lock:
                epoch_now = self._current_epoch.epoch
                for child, suffix_ret, failure_reason, child_win, child_len, wall_ms in child_outcomes:
                    rel = families.on_child_completed(
                        child,
                        suffix_return=suffix_ret,
                        failure_reason=failure_reason,
                        wall_ms=wall_ms,
                        now=now,
                        current_epoch=epoch_now,
                        child_victory=child_win,
                        child_suffix_len=child_len,
                    )
                    if rel is not None:
                        released_from_children.append(rel)
                logical_round = self._logical_round_locked()
                if logical_round != self._last_timeout_scan_round:
                    self._last_timeout_scan_round = logical_round
                    released_from_children.extend(families.scan_timeouts(logical_round))
                loop = self._enqueue_completed_locked(released_from_children)
            self._notify_loop(loop)

        # Refill Rust slots ONLY for ended roots so root concurrency stays conserved.
        if ended_roots and not self._stop_requested.is_set():
            replacement_plans = self._plan_factory(len(ended_roots))
            with self._lock:
                for new_plan in replacement_plans:
                    self._active_plans[new_plan.slots[0].run_id] = new_plan
                if families is not None:
                    families.register_roots(replacement_plans)
            starts, prefixes = _plans_to_starts(replacement_plans, record_steps=True, audit=self._audit)
            engine.enqueue_starts(starts, prefixes=prefixes)

        for item, plan in ended_roots:
            if self._stop_requested.is_set():
                return
            fut = self._executor.submit(self._materialize_one, item, plan)
            with self._lock:
                self._mat_futures.append(fut)

    def _drive_loop(self) -> None:
        engine = self._engine
        assert engine is not None
        fork_cfg = self._forking_config
        try:
            while not self._stop_requested.is_set():
                self._scan_family_timeouts()
                if self._pause_requested.is_set():
                    self._paused_ack.set()
                    self._resume_event.wait()
                    continue
                if not self._backpressure_event.is_set():
                    self._backpressure_event.wait(0.05)
                    continue

                def _should_pause() -> bool:
                    self._scan_family_timeouts()
                    return (
                        self._pause_requested.is_set()
                        or self._stop_requested.is_set()
                        or not self._backpressure_event.is_set()
                    )

                if fork_cfg is not None:
                    self._actor.drive_native_rollout(
                        engine,
                        on_ended=self._on_ended,
                        max_width=min(self._actor.batch_width, self._native_capacity),
                        scene_depth=self._scene_depth,
                        read_logps=True,
                        should_pause=_should_pause,
                        max_branches=fork_cfg.max_branches,
                        min_action_prob=fork_cfg.min_action_prob,
                        get_fork_child_slots=self._fork_child_slots_snapshot,
                        on_sampled_batch=self._on_sampled_batch,
                    )
                else:
                    self._actor.drive_native_rollout(
                        engine,
                        on_ended=self._on_ended,
                        max_width=min(self._actor.batch_width, self._capacity),
                        scene_depth=self._scene_depth,
                        read_logps=True,
                        should_pause=_should_pause,
                    )
                if self._pause_requested.is_set() and not self._stop_requested.is_set():
                    self._paused_ack.set()
                    self._resume_event.wait()
                elif not self._backpressure_event.is_set() and not self._stop_requested.is_set():
                    self._backpressure_event.wait(0.05)
                elif not self._stop_requested.is_set():
                    # Streaming pool yielded with no ready/running work; avoid hot spin.
                    self._stop_requested.wait(0.001)
        except BaseException as exc:  # noqa: BLE001 - Propagate drive loop error to consumer.
            if not self._stop_requested.is_set():
                self._record_error(exc)
        finally:
            self._paused_ack.set()
            with self._lock:
                pending = list(self._mat_futures)
                self._mat_futures.clear()
            for fut in pending:
                with suppress(BaseException):
                    fut.result()

    async def pause(self) -> None:
        """Pause Actor driving cleanly with zero leased Rust slots (in-flight episodes stay intact)."""
        if self._paused or self._stop_requested.is_set():
            return
        self._resume_event.clear()
        self._paused_ack.clear()
        self._pause_requested.set()
        self._backpressure_event.set()
        await asyncio.to_thread(self._paused_ack.wait)
        self._paused = True

    def resume(self) -> None:
        """Resume Actor driving on all in-flight episodes."""
        if not self._paused or self._stop_requested.is_set():
            return
        self._pause_requested.clear()
        self._paused_ack.clear()
        with self._lock:
            if len(self._completed) >= self._max_buffered:
                self._backpressure_event.clear()
            else:
                self._backpressure_event.set()
        self._paused = False
        self._resume_event.set()

    async def refresh_weights(
        self,
        load_weights: Callable[[], Any],
        *,
        policy_id: str,
        optimizer_updates: int,
        owner_tag_perm: NDArray[np.int32] | None,
    ) -> Any:
        """Atomically refresh Actor weights + owner_tag_perm between streaming batches (<5 ms pause)."""
        was_paused = self._paused
        if not was_paused:
            await self.pause()
        try:
            await asyncio.to_thread(self._actor.drain_critic_inflight)
            next_epoch_id = self._current_epoch.epoch + 1
            new_epoch = WeightEpoch(
                epoch=next_epoch_id,
                policy_id=policy_id,
                optimizer_updates=optimizer_updates,
                owner_tag_perm=owner_tag_perm,
            )

            def _apply_on_actor() -> Any:
                out = load_weights()
                self._actor.set_weight_epoch(next_epoch_id)
                return out

            result = await self._actor.run(_apply_on_actor)
            loop: asyncio.AbstractEventLoop | None = None
            with self._lock:
                self._epochs[next_epoch_id] = new_epoch
                self._current_epoch = new_epoch
                if self._families is not None:
                    self._families.refresh_round_budget()
                    released = self._families.scan_timeouts(self._logical_round_locked())
                    loop = self._enqueue_completed_locked(released)
                if len(self._completed) < self._max_buffered:
                    self._backpressure_event.set()
            self._notify_loop(loop)
            await asyncio.to_thread(self._actor.sync_critic_after_weight_update)
            return result
        finally:
            if not was_paused:
                self.resume()

    async def take_round_batch(
        self,
        *,
        target_groups: int,
        output: Path,
        write_summary: Callable[[Path, JSONObject], None] = write_json,
        on_slot_finished: Callable[[int], None] | None = None,
    ) -> StreamingRoundResult:
        """Wait for `target_groups` completed episodes, stamp per-step perms, and return a round batch."""
        started = perf_counter()
        loop = asyncio.get_running_loop()
        wait_fut: asyncio.Future[None] | None = None
        with self._lock:
            if self._error is not None:
                raise self._error
            if self._families is not None:
                timeout_released = self._families.scan_timeouts(self._logical_round_locked())
                self._enqueue_completed_locked(timeout_released)
            if len(self._completed) < target_groups:
                wait_fut = loop.create_future()
                self._waiter_future = wait_fut
                self._waiter_target = target_groups
                self._on_slot_callback = on_slot_finished
                self._round_completed_emitted = len(self._completed)
        if wait_fut is not None:
            await wait_fut
        elif on_slot_finished is not None:
            on_slot_finished(target_groups)

        taken: list[_CompletedEpisode] = []
        with self._lock:
            if self._error is not None:
                raise self._error
            for _ in range(target_groups):
                taken.append(self._completed.popleft())
            self._completed_rounds += 1
            if self._families is not None:
                self._families.refresh_round_budget(target_groups=target_groups)
                timeout_released = self._families.scan_timeouts(self._logical_round_locked())
                self._enqueue_completed_locked(timeout_released)
            if len(self._completed) < self._max_buffered:
                self._backpressure_event.set()
            epochs_snapshot = dict(self._epochs)
            fallback_epoch = self._current_epoch

        # Collect visible keys for ONLY the `target_groups` completed episodes.
        visible_keys: list[int] = []
        for entry in taken:
            run = entry.attempt.run
            if run is not None:
                for step in run.steps:
                    if step.visible_key is not None:
                        visible_keys.append(int(step.visible_key))

        sampled_values = (
            await asyncio.to_thread(self._actor.extract_critic_values, visible_keys)
            if self._privileged and visible_keys
            else {}
        )
        step_epochs = self._actor.extract_step_epochs(visible_keys) if visible_keys else {}

        episode_min_updates: list[int] = []
        episode_max_updates: list[int] = []
        all_step_updates: list[int] = []
        oldest_epoch = fallback_epoch

        for entry in taken:
            run = entry.attempt.run
            ep_min: int | None = None
            ep_max: int | None = None
            if run is not None:
                for step in run.steps:
                    ep_id = step_epochs.get(int(step.visible_key)) if step.visible_key is not None else None
                    epoch_info = epochs_snapshot.get(ep_id, fallback_epoch) if ep_id is not None else fallback_epoch
                    if epoch_info.owner_tag_perm is not None:
                        object.__setattr__(step, "owner_tag_perm", epoch_info.owner_tag_perm)
                    upd = epoch_info.optimizer_updates
                    all_step_updates.append(upd)
                    ep_min = upd if ep_min is None else min(ep_min, upd)
                    ep_max = upd if ep_max is None else max(ep_max, upd)
                    if upd < oldest_epoch.optimizer_updates:
                        oldest_epoch = epoch_info
            if ep_min is None or ep_max is None:
                ep_min = ep_max = fallback_epoch.optimizer_updates
            episode_min_updates.append(ep_min)
            episode_max_updates.append(ep_max)

        fork_diagnostics: JSONObject | None = None
        if self._families is not None:
            taken_episodes: list[RecipeEpisode | None] = [entry.attempt.run for entry in taken]
            with self._lock:
                fork_diagnostics = self._families.drain_round_diagnostics(
                    episodes=taken_episodes,
                    sampled_critic_values=sampled_values,
                )

        output.mkdir(parents=True, exist_ok=True)
        evidence = output / "groups.json"
        plans: list[GroupPlan] = []
        groups_list: list[RecipeGroupResult] = []
        for entry in taken:
            plans.append(entry.plan)
            slot_id = entry.plan.slots[0].run_id
            groups_list.append(
                _group_result(entry.plan, {slot_id: (entry.attempt, entry.retry_reason)}, self._vocabulary),
            )
        groups = tuple(groups_list)
        write_summary(evidence, {"groups": [group.manifest for group in groups]})

        engine = self._engine
        native_stats: JSONObject = dict(engine.stats()) if engine is not None else {}
        batch_stats = self._actor.metrics()
        self._actor.reset_metrics()
        batch_stats["native_pool_cumulative"] = native_stats
        if fork_diagnostics is not None:
            batch_stats["fork_diagnostics"] = fork_diagnostics
        scene_compile = await self._actor.run(self._actor.model.scene_compile_metrics)
        ready = perf_counter()

        min_step_upd = min(all_step_updates) if all_step_updates else fallback_epoch.optimizer_updates
        max_step_upd = max(all_step_updates) if all_step_updates else fallback_epoch.optimizer_updates
        mean_step_upd = (
            sum(all_step_updates) / len(all_step_updates)
            if all_step_updates
            else float(fallback_epoch.optimizer_updates)
        )
        return StreamingRoundResult(
            plans=plans,
            groups=groups,
            native_stats=native_stats,
            sampled_critic_values=sampled_values,
            episode_min_updates=episode_min_updates,
            episode_max_updates=episode_max_updates,
            min_step_updates=min_step_upd,
            max_step_updates=max_step_upd,
            mean_step_updates=mean_step_upd,
            behavior_policy_id=oldest_epoch.policy_id,
            behavior_optimizer_updates=oldest_epoch.optimizer_updates,
            started=started,
            ready=ready,
            batch_stats=batch_stats,
            scene_compile=scene_compile,
            fork_diagnostics=fork_diagnostics,
        )

    async def close(self) -> None:
        self._stop_requested.set()
        self._pause_requested.clear()
        self._resume_event.set()
        self._backpressure_event.set()
        engine = self._engine
        thread = self._drive_thread
        if engine is not None:
            engine.stop()
        if thread is not None:
            await asyncio.to_thread(thread.join)
            self._drive_thread = None
        if engine is not None:
            await asyncio.to_thread(engine.close)
            self._engine = None
        self._actor.stop_streaming_tracking()
        if self._privileged:
            await asyncio.to_thread(self._actor.stop_critic_recording)
        with self._lock:
            if self._families is not None:
                degraded = self._families.drain_on_shutdown()
                self._shutdown_degraded_episodes = tuple(
                    ep for _, attempt, _ in degraded if (ep := attempt.run) is not None
                )
            self._completed.clear()
            self._active_plans.clear()
