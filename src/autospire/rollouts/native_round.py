"""Bridge Rust rollout batches to the actor and settle each complete action exactly once."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from math import log
from random import Random
from threading import Event, Lock, Thread
from typing import TYPE_CHECKING, Any

from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH
from autospire.engine.rollout import NativeRollout
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject
from autospire.recipes import RecipeError, RecipeVocabulary

from .native_steps import _Attempt, materialize_completed_slot
from .qualification import GroupPlan, GroupSlot, SinglePlan

if TYPE_CHECKING:
    from autospire.torch_model.recipe_runtime import RecipeActor


async def _drain(pending: asyncio.Future[Any]) -> None:
    # A second cancellation must not let cleanup race the running writer.
    while not pending.done():
        with suppress(asyncio.CancelledError):
            await asyncio.wait((pending,))
    if not pending.cancelled():
        pending.exception()


async def _run_recipe_work[T](
    executor: ThreadPoolExecutor | None, work: Callable[[], T],
) -> T:
    """Keep the rollout drained until its worker has actually stopped."""
    loop = asyncio.get_running_loop()
    accepted: Future[Callable[[], T]] = Future()
    try:
        pending = loop.run_in_executor(executor, lambda: accepted.result()())
    except BaseException:
        accepted.cancel()
        raise
    accepted.set_result(work)
    try:
        return await asyncio.shield(pending)
    except asyncio.CancelledError:
        await _drain(pending)
        raise


class _UniformActor:
    """Minimal actor implementing drive_native_rollout for uniform diagnostic rollouts."""

    def __init__(self, batch_width: int) -> None:
        self.batch_width = max(1, batch_width)

    def drive_native_rollout(
        self,
        engine: Any,
        *,
        on_ended: Callable[[list[Any]], None],
        max_width: int | None = None,
        min_batch: int | None = None,
        work_limit: int | None = None,
        wait_ms: int | None = None,
        scene_depth: int = 0,
        read_logps: bool = True,
        fork_controller: Any | None = None,
    ) -> None:
        del work_limit, scene_depth, fork_controller
        eff_max = self.batch_width if max_width is None else max_width
        eff_min = 1 if min_batch is None else min(min_batch, eff_max)
        eff_wait = 0 if wait_ms is None else wait_ms
        while True:
            batch, ended, done = engine.take_batch(eff_max, eff_min, 1 << 30, eff_wait)
            if ended:
                on_ended(ended)
            if batch is None:
                if done:
                    break
                continue
            slots = batch.slots
            counts = batch.action_counts
            seeds = batch.policy_seeds
            ordinals: list[int] = []
            logps: list[float] = []
            for count, seed in zip(counts, seeds, strict=True):
                if not count:
                    raise RecipeError("Recipe decision has no legal root")
                ordinals.append(Random(seed).randrange(count) if count > 1 else 0)
                if read_logps:
                    logps.append(-log(count))
            engine.submit_batch(slots, ordinals, logps if read_logps else None, None)


@dataclass(slots=True)
class _Lane:
    plan: GroupPlan | SinglePlan
    slot: GroupSlot
    finished: bool = False


def _batched_starts(
    lanes: Sequence[_Lane], *, record_steps: bool, audit: bool,
) -> list[tuple[str, str, int, str, int, int, bool, bool]]:
    return [
        (
            lane.plan.start.character,
            lane.plan.start.seed,
            lane.plan.start.ascension,
            lane.slot.run_id,
            lane.slot.group_slot,
            lane.slot.policy_seed,
            record_steps,
            audit,
        )
        for lane in lanes
    ]


async def capture(
    plans: Sequence[GroupPlan | SinglePlan], vocabulary: RecipeVocabulary, actor: RecipeActor | _UniformActor, *,
    capacity: int, timeout: float, budget: int, privileged: bool,
    audit: bool, executor: ThreadPoolExecutor, on_finished: Callable[[int], None] | None,
    retries: int = 1, diagnostic: bool = False,
    summary_only: bool = False,
    on_attempt: Callable[[_Attempt], None] | None = None,
    completed: dict[str, tuple[_Attempt, str | None]] | None = None,
    fork_controller: Any | None = None,
) -> tuple[dict[str, tuple[_Attempt, str | None]], JSONObject]:
    lanes = [_Lane(plan, slot) for plan in plans for slot in plan.slots]
    workers = host_workers()
    raw_depth = getattr(getattr(actor, "model", None), "noncombat_map_depth", DEFAULT_NONCOMBAT_MAP_DEPTH)
    scene_depth = raw_depth if type(raw_depth) is int and raw_depth >= 0 else DEFAULT_NONCOMBAT_MAP_DEPTH
    record_steps = audit or not (diagnostic or summary_only)
    engine = NativeRollout.new_batched(
        vocabulary.message,
        _batched_starts(lanes, record_steps=record_steps, audit=audit),
        workers=workers.rust,
        privileged=privileged,
        timeout_ms=max(1, int(timeout * 1000)),
        max_steps=budget,
        retries=retries,
        capacity=capacity,
        scene_depth=scene_depth,
    )
    loop = asyncio.get_running_loop()
    if completed is None:
        completed = {}
    stop_lock = Lock()
    error: BaseException | None = None
    stop_requested = Event()
    done_future: asyncio.Future[None] = loop.create_future()

    def _set_done() -> None:
        if not done_future.done():
            if error is not None:
                done_future.set_exception(error)
            else:
                done_future.set_result(None)

    def record_error(exc: BaseException) -> None:
        nonlocal error
        with stop_lock:
            if stop_requested.is_set():
                return
            error = exc
            stop_requested.set()
        engine.stop()

    root_completed_count = 0

    def handle_ended(slot_idx: int, run_id: str, result: _Attempt, retry_reason: str | None) -> None:
        nonlocal root_completed_count
        try:
            if slot_idx < len(lanes):
                lane = lanes[slot_idx]
                name = lane.slot.run_id
                if on_attempt is not None:
                    on_attempt(result)
                completed[name] = result, retry_reason
                lane.finished = True
                root_completed_count += 1
                if on_finished is not None:
                    on_finished(root_completed_count)
            else:
                if on_attempt is not None:
                    on_attempt(result)
                completed[run_id] = result, retry_reason
        except BaseException as exc:  # noqa: BLE001 - Propagate callback error to capture().
            record_error(exc)

    mat_futures: list[Future[None]] = []

    def _materialize_one(item: Any) -> None:
        try:
            slot_idx = int(item.slot)
            run_id: str = item.run_id
            retry_reason: str | None = item.retry_reason
            if slot_idx < len(lanes):
                policy_id = lanes[slot_idx].plan.policy_id
            else:
                child_pid = None if fork_controller is None else fork_controller.policy_id_for_child(run_id)
                if child_pid is None:
                    raise RecipeError(f"Unknown forked slot run_id={run_id!r}")
                policy_id = child_pid
            attempt = materialize_completed_slot(
                item,
                engine=engine,
                policy_id=policy_id,
                privileged=privileged,
                audit=audit,
                diagnostic=diagnostic,
                scene_depth=scene_depth,
                summary_only=summary_only,
            )
            # A stop blocks new slots. Already accepted slots must reach the
            # event loop before drive_loop queues completion, even on error.
            loop.call_soon_threadsafe(handle_ended, slot_idx, run_id, attempt, retry_reason)
        except BaseException as exc:  # noqa: BLE001 - Propagate worker error to capture().
            record_error(exc)

    def on_ended(ended_slots: list[Any]) -> None:
        if stop_requested.is_set():
            return
        for item in ended_slots:
            if stop_requested.is_set():
                return
            if executor is not None:
                mat_futures.append(executor.submit(_materialize_one, item))
            else:
                _materialize_one(item)

    def drive_loop() -> None:
        try:
            actor.drive_native_rollout(
                engine,
                on_ended=on_ended,
                max_width=min(actor.batch_width, capacity),
                scene_depth=scene_depth,
                read_logps=record_steps,
                fork_controller=fork_controller,
            )
        except BaseException as exc:  # noqa: BLE001 - Propagate drive thread error to capture().
            if not stop_requested.is_set():
                record_error(exc)
        finally:
            for fut in mat_futures:
                with suppress(BaseException):
                    fut.result()
            loop.call_soon_threadsafe(_set_done)

    def close_and_drain() -> None:
        try:
            engine.stop()
        finally:
            drive_thread.join()
            engine.close()

    drive_thread = Thread(target=drive_loop, name="autospire-drive", daemon=True)
    drive_thread.start()
    try:
        await done_future
        return completed, dict(engine.stats())
    finally:
        with stop_lock:
            stop_requested.set()
        await _run_recipe_work(None, close_and_drain)
