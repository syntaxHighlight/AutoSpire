"""Continuous streaming native rollout pool with per-step weight-epoch & owner-tag tracking."""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from threading import Event, Lock, Thread
from time import perf_counter
from types import TracebackType
from typing import TYPE_CHECKING, Any, Self

import numpy as np
from numpy.typing import NDArray

from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH
from autospire.engine.rollout import NativeRollout
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject, write_json
from autospire.recipes import RecipeError, RecipeVocabulary
from autospire.rollouts.native_steps import _Attempt, materialize_completed_slot
from autospire.rollouts.qualification import GroupPlan
from autospire.rollouts.recipe_collection import (
    RecipeCollector,
    RecipeGroupResult,
    _group_result,
)

if TYPE_CHECKING:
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

        self._lock = Lock()
        self._epochs: dict[int, WeightEpoch] = {initial_epoch.epoch: initial_epoch}
        self._current_epoch = initial_epoch
        self._active_plans: dict[str, GroupPlan] = {}
        self._completed: deque[_CompletedEpisode] = deque()
        self._mat_futures: deque[Future[None]] = deque()
        self._error: BaseException | None = None
        self._waiter_target: int = 0
        self._waiter_future: asyncio.Future[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._on_slot_callback: Callable[[int], None] | None = None
        self._round_completed_emitted = 0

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
            capacity=self._capacity,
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
            with self._lock:
                self._completed.append(_CompletedEpisode(plan=plan, attempt=attempt, retry_reason=retry_reason))
                if len(self._completed) >= self._max_buffered:
                    self._backpressure_event.clear()
                loop = self._loop
            if loop is not None:
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(self._wake_waiter_on_loop)
        except BaseException as exc:  # noqa: BLE001 - Propagate worker error to pool consumer.
            self._record_error(exc)

    def _on_ended(self, ended_slots: list[Any]) -> None:
        if self._stop_requested.is_set() or not ended_slots:
            return
        engine = self._engine
        assert engine is not None
        ended_pairs: list[tuple[Any, GroupPlan]] = []
        with self._lock:
            for item in ended_slots:
                run_id = str(item.run_id)
                plan = self._active_plans.pop(run_id, None)
                if plan is None:
                    raise RecipeError(f"Unknown streaming rollout run_id={run_id!r}")
                ended_pairs.append((item, plan))
            # Prune already-finished materialization futures to keep deque bounded.
            while self._mat_futures and self._mat_futures[0].done():
                self._mat_futures.popleft()

        # Refill Rust slots immediately so batch width stays saturated before materializing.
        if not self._stop_requested.is_set():
            replacement_plans = self._plan_factory(len(ended_pairs))
            with self._lock:
                for new_plan in replacement_plans:
                    self._active_plans[new_plan.slots[0].run_id] = new_plan
            starts, prefixes = _plans_to_starts(replacement_plans, record_steps=True, audit=self._audit)
            engine.enqueue_starts(starts, prefixes=prefixes)

        for item, plan in ended_pairs:
            if self._stop_requested.is_set():
                return
            fut = self._executor.submit(self._materialize_one, item, plan)
            with self._lock:
                self._mat_futures.append(fut)

    def _drive_loop(self) -> None:
        engine = self._engine
        assert engine is not None
        try:
            while not self._stop_requested.is_set():
                if self._pause_requested.is_set():
                    self._paused_ack.set()
                    self._resume_event.wait()
                    continue
                if not self._backpressure_event.is_set():
                    self._backpressure_event.wait(0.05)
                    continue
                self._actor.drive_native_rollout(
                    engine,
                    on_ended=self._on_ended,
                    max_width=min(self._actor.batch_width, self._capacity),
                    scene_depth=self._scene_depth,
                    read_logps=True,
                    should_pause=lambda: (
                        self._pause_requested.is_set()
                        or self._stop_requested.is_set()
                        or not self._backpressure_event.is_set()
                    ),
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
            with self._lock:
                self._epochs[next_epoch_id] = new_epoch
                self._current_epoch = new_epoch
                if len(self._completed) < self._max_buffered:
                    self._backpressure_event.set()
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
        release_backpressure: bool = True,
    ) -> StreamingRoundResult:
        """Wait for `target_groups` completed episodes, stamp per-step perms, and return a round batch."""
        started = perf_counter()
        loop = asyncio.get_running_loop()
        wait_fut: asyncio.Future[None] | None = None
        with self._lock:
            if self._error is not None:
                raise self._error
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
            if release_backpressure and len(self._completed) < self._max_buffered:
                self._backpressure_event.set()
            elif not release_backpressure:
                # Hold Actor until the next refresh_weights() installs fresh Learner weights,
                # avoiding queueing an extra stale round behind an in-flight Learner commit.
                self._backpressure_event.clear()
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
            self._completed.clear()
            self._active_plans.clear()
