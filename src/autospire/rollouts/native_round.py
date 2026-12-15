"""Bridge Rust rollout batches to the actor and settle each complete action exactly once."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from math import ceil
from threading import Condition, Thread
from time import perf_counter
from typing import TYPE_CHECKING, Any

from autospire.engine.native_rollout import NativeRollout, Root
from autospire.engine.session import RecipeChoicePrefix
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.engine.transport import EngineError
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject
from autospire.recipes import RecipeError, RecipeVocabulary
from autospire.representation.recipe_steps import bind_choice_prefixes

from .qualification import GrpoGroupPlan, GrpoSlot
from .recipe_collection import RecipeEpisode, RecipeSample, _Attempt, _Ledger, _milliseconds

if TYPE_CHECKING:
    from autospire.torch_model.recipe_runtime import BatchItem, Choice, RecipeActor

    from .recipe_collection import PreparedRoot


@dataclass(slots=True)
class _Lane:
    plan: GrpoGroupPlan
    slot: GrpoSlot
    ledger: _Ledger | None = None
    sample: RecipeSample | None = None
    prefixes: list[RecipeChoicePrefix] = field(default_factory=list)
    started: float = 0
    finished: bool = False

    def settle(self, root: Root, vocab: RecipeVocabulary, privileged: bool, audit: bool) -> None:
        if root.failure is not None:
            return
        receipt = root.successor()
        if not root.position:
            self.started = perf_counter()
            decision, _ = receipt._bind(vocab, None)
            self.ledger = _Ledger(
                decision, audit=audit, collect_critic_inputs=privileged, character=self.plan.start.character,
                native_opening=receipt,
            )
            self.prefixes.clear()
        else:
            assert self.ledger is not None and self.sample is not None
            decision, continuity = receipt._bind(vocab, self.ledger.current)
            prefixes = bind_choice_prefixes(self.sample[1], [v.legal for v in self.prefixes]) if self.prefixes else ()
            self.ledger.commit(decision, receipt, continuity, self.sample, root.position, None, choice_prefixes=prefixes)
            self.prefixes.clear()
        self.sample = None
        if privileged:
            self.ledger.current_critic_inputs = root.critic()

    def request(self, root: Root) -> BatchItem:
        def publish(picks: tuple[int, ...], target: int | None) -> RecipeChoicePrefix:
            view = root.prefix(picks, target)
            self.prefixes.append(view)
            return view

        assert self.ledger is not None
        return (
            self.slot.run_id, self.ledger.current, self.ledger.steps, self.slot.seed(self.ledger.substantive),
            publish, self.plan.start.character,
        )

    def finish(self, root: Root, critic: tuple[str, int] | None) -> _Attempt:
        start = self.plan.start
        row: JSONObject = {
            "run_id": self.slot.run_id, "seed": start.seed, "character": start.character,
            "ascension": start.ascension, "wall_ms": _milliseconds(self.started) if self.started else 0,
            "failure": root.failure, "stop": "terminal" if root.failure is None else "interrupted",
        }
        if root.failure is not None:
            if root.failure == "budget":
                row["stop"] = "budget"
            return _Attempt(row)
        ledger = self.ledger
        assert ledger is not None and ledger.outcome is not None
        row["counts"] = {
            "substantive": ledger.substantive, "trusted_successors": ledger.count,
            "native_steps": ledger.native_steps, "native_forced_steps": ledger.native_forced_steps,
        }
        row["last_verified_native_step"] = {"revision": ledger.count, "native_revision": ledger.current.revision}
        trajectory = root.trajectory(ledger.steps)
        logps = trajectory.logps(ledger.steps)
        if ledger.evidence is not None:
            ledger.audit_behavior()
            if logps != tuple(ledger.logps):
                raise RecipeError("Native trajectory disagrees with sampled behavior")
        move_id, count = critic or (None, 0)
        return _Attempt(row, RecipeEpisode(
            self.slot.run_id, tuple(ledger.steps), logps, ledger.outcome, ledger.progress.total(),
            start.ascension, self.plan.policy_id, None if ledger.critic_inputs is None else tuple(ledger.critic_inputs),
            move_id, count, None if ledger.critic_credit is None else tuple(ledger.critic_credit), trajectory,
        ))


def _starts(lanes: Sequence[_Lane]) -> list[tuple[str, str, int]]:
    return [(lane.plan.start.character, lane.plan.start.seed, lane.plan.start.ascension) for lane in lanes]


@dataclass(slots=True)
class Stream:
    refills: AsyncIterator[Sequence[GrpoGroupPlan]]
    on_slot_finished: Callable[[], None]
    on_sealed: Callable[[GrpoGroupPlan, list[tuple[_Attempt, str | None]]], None]
    on_release_ready: Callable[[Callable[[Sequence[str]], None]], None] | None = None


async def capture(
    plans: Sequence[GrpoGroupPlan], vocabulary: RecipeVocabulary, actor: RecipeActor, *,
    capacity: int, timeout: float, budget: int, critic: tuple[str, int] | None,
    audit: bool, executor: ThreadPoolExecutor, on_finished: Callable[[int], None] | None,
    on_producers: Callable[[int], None] | None, finish: Callable[[str], None] | None,
    stream: Stream | None = None,
) -> tuple[dict[str, tuple[_Attempt, str | None]], JSONObject]:
    lanes = [_Lane(plan, slot) for plan in plans for slot in plan.slots]
    assert isinstance(vocabulary.message, InstalledVocabulary)
    workers = host_workers()
    engine = NativeRollout(
        vocabulary.message, _starts(lanes), workers=workers.rust, privileged=critic is not None,
        timeout_ms=max(1, int(timeout * 1000)), max_steps=budget, retries=1, capacity=capacity,
    )
    loop = asyncio.get_running_loop()
    completed: dict[str, tuple[_Attempt, str | None]] = {}
    slot_by_run_id: dict[str, int] = {}
    if stream is not None and stream.on_release_ready is not None:
        def release_runs(run_ids: Sequence[str]) -> None:
            slots = [slot_by_run_id.pop(rid) for rid in run_ids if rid in slot_by_run_id]
            if slots:
                engine.release_slots(slots)

        stream.on_release_ready(release_runs)

    # Only leased nonterminal slots need feedback. The hot decision loop runs on
    # direct OS threads (take -> settle -> actor -> engine.submit) and only wakes
    # asyncio when a slot/group completes, the round ends, or an error occurs.
    cond = Condition()
    leased = finished = in_flight = in_settle = 0
    max_rust_workers = workers.rust
    last_active_workers = max_rust_workers
    accepting = stream is not None
    error: BaseException | None = None
    stop_requested = False
    done_future: asyncio.Future[None] = loop.create_future()
    actor.set_producers(min(capacity, len(lanes)))

    def update_backpressure() -> None:
        nonlocal last_active_workers
        if max_rust_workers <= 1:
            return
        with cond:
            ready = int(getattr(actor, "ready_count", 0))
            width = max(1, actor.batch_width)
            # Keep 1-2 full batches in Actor as healthy GPU inventory; only throttle
            # on real settle backlog or excess Actor queue beyond 2*width.
            min_rust = min(max_rust_workers, max(3, max_rust_workers // 2))
            overload = in_settle + max(0, ready - 2 * width)
            if overload >= width:
                target = max(min_rust, last_active_workers - 1)
            elif in_settle == 0 and ready < width:
                target = min(max_rust_workers, last_active_workers + 1)
            else:
                return
            if target == last_active_workers:
                return
            last_active_workers = target
        engine.set_active_workers(target)

    def _set_done(exc: BaseException | None = None) -> None:
        if not done_future.done():
            if exc is not None:
                done_future.set_exception(exc)
            else:
                done_future.set_result(None)

    def record_error(exc: BaseException) -> None:
        nonlocal error
        with cond:
            if error is None:
                error = exc
            cond.notify_all()
        loop.call_soon_threadsafe(_set_done, exc)

    def release(count: int) -> None:
        nonlocal leased
        with cond:
            leased -= count
            cond.notify_all()

    def complete_in_flight() -> None:
        nonlocal in_flight
        with cond:
            in_flight -= 1
            cond.notify_all()

    async def refill(source: Stream) -> None:
        nonlocal accepting
        try:
            async for new_plans in source.refills:
                added = [_Lane(plan, slot) for plan in new_plans for slot in plan.slots]
                with cond:
                    engine.extend(_starts(added))
                    lanes.extend(added)
                    remaining = len(lanes) - finished
                    cond.notify_all()
                actor.set_producers(min(capacity, remaining))
        except BaseException as exc:
            record_error(exc)
            raise
        finally:
            with cond:
                accepting = False
                cond.notify_all()

    def handle_ended(ended: list[tuple[Root, _Attempt]]) -> None:
        try:
            for root, result in ended:
                lane = lanes[root.slot]
                name = lane.slot.run_id
                completed[name] = result, root.retry_reason
                if stream is not None:
                    slot_by_run_id[name] = root.slot
                if finish is not None:
                    finish(name)
                lane.finished = True
                if on_finished is not None:
                    on_finished(len(completed))
                if stream is not None:
                    lane.ledger = None
                    plan = lane.plan
                    if all(slot.run_id in completed for slot in plan.slots):
                        stream.on_sealed(plan, [completed.pop(slot.run_id) for slot in plan.slots])
        except BaseException as exc:  # noqa: BLE001 - Propagate callback error to capture().
            record_error(exc)

    def settle(
        batch: list[Root],
    ) -> tuple[list[Root], list[PreparedRoot], list[tuple[Root, _Attempt]], list[tuple[Root, str]]]:
        prepared = []
        active = []
        ended = []
        failed = []
        for root in batch:
            lane = lanes[root.slot]
            try:
                lane.settle(root, vocabulary, critic is not None, audit)
                if root.failure is None and not root.view.outcome:
                    assert lane.ledger is not None
                    steps = lane.ledger.steps
                    layout = steps[-1].after_scene if steps else None
                    prepared.append(actor.prepare_root(lane.ledger.current, layout, lane.plan.start.character))
            except (EngineError, RecipeError) as err:
                if root.view.outcome:
                    # A terminal trajectory is sealed. Audit errors must abort the update.
                    raise
                failed.append((root, str(err)))
                continue
            if root.failure is not None or root.view.outcome:
                ended.append((root, lane.finish(root, critic)))
            else:
                active.append(root)
        return active, prepared, ended, failed

    use_direct_submit = hasattr(actor, "submit_roots") and "sample_batch" not in getattr(actor, "__dict__", {})

    def process_sync(batch: list[Root]) -> None:
        nonlocal in_settle
        handed_off = False
        try:
            try:
                roots, prepared, ended, failures = settle(batch)
            finally:
                with cond:
                    in_settle -= len(batch)
                update_backpressure()
            if failures:
                engine.submit([r for r, _ in failures], [reason for _, reason in failures])
                release(len(failures))
            if ended:
                loop.call_soon_threadsafe(handle_ended, ended)
            if not roots:
                return
            for root in roots:
                if not root.position and root.attempt:
                    actor.finish(lanes[root.slot].slot.run_id)

            def submit(results: list[tuple[int, Choice | str]]) -> None:
                if not results:
                    return
                feedback: list[tuple[int, tuple[int, ...] | None, float] | str] = []
                selected = []
                for i, choice in results:
                    root = roots[i]
                    selected.append(root)
                    if isinstance(choice, str):
                        feedback.append(choice)
                    else:
                        lanes[root.slot].sample = choice
                        feedback.append(choice[:3])
                engine.submit(selected, feedback)
                release(len(selected))
                update_backpressure()

            items = [lanes[r.slot].request(r) for r in roots]
            if use_direct_submit:
                def on_roots(results: list[tuple[int, Choice | str]]) -> None:
                    try:
                        submit(results)
                    except BaseException as exc:  # noqa: BLE001 - Propagate worker error to capture().
                        record_error(exc)

                def on_prefixes_done(results: list[tuple[int, Choice | str]]) -> None:
                    try:
                        submit(results)
                    except BaseException as exc:  # noqa: BLE001 - Propagate worker error to capture().
                        record_error(exc)
                    finally:
                        complete_in_flight()

                def on_error(exc: Exception) -> None:
                    record_error(exc)
                    complete_in_flight()

                handed_off = True
                actor.submit_roots(
                    items, prepared, on_roots=on_roots, on_prefixes_done=on_prefixes_done, on_error=on_error,
                )
            else:
                def on_sample_done(fut: Future[Any]) -> None:
                    try:
                        exc = fut.exception()
                        if exc is not None:
                            record_error(exc)
                    except BaseException as exc:  # noqa: BLE001 - Propagate worker error to capture().
                        record_error(exc)
                    finally:
                        complete_in_flight()

                handed_off = True
                fut = asyncio.run_coroutine_threadsafe(actor.sample_batch(items, prepared, submit=submit), loop)
                fut.add_done_callback(on_sample_done)
        except BaseException as exc:  # noqa: BLE001 - Propagate worker error to capture().
            record_error(exc)
        finally:
            if not handed_off:
                complete_in_flight()

    def take_loop() -> None:
        nonlocal leased, finished, in_flight, in_settle
        try:
            while True:
                with cond:
                    if error is not None or stop_requested:
                        break
                    if not accepting and engine.done:
                        if in_flight == 0:
                            break
                        cond.wait()
                        continue
                    available = min(capacity, len(lanes) - finished) - leased
                    if available <= 0:
                        cond.wait()
                        continue
                    cur_leased = leased
                width = min(actor.batch_width, available)
                # Block only until the first completion with other work in flight.
                # Keep both settlement workers available while Rust is advancing.
                batch = engine.take(
                    width, 0 if cur_leased else actor.batch_wait_seconds * 1000, wait_for_first=True,
                )
                if not batch:
                    continue
                # Rust refills terminal lanes immediately. Reclaim Actor slots
                # before a replacement can overtake slow trajectory settlement.
                terminal = 0
                for root in batch:
                    if root.failure is not None or root.view.outcome:
                        actor.release_slot(lanes[root.slot].slot.run_id)
                        terminal += 1
                        if stream is not None:
                            loop.call_soon_threadsafe(stream.on_slot_finished)
                with cond:
                    leased += len(batch) - terminal
                    finished += terminal
                    remaining = len(lanes) - finished
                if terminal and remaining < capacity:
                    if use_direct_submit:
                        actor.set_producers(remaining)
                    else:
                        loop.call_soon_threadsafe(actor.set_producers, remaining)
                    if on_producers is not None:
                        loop.call_soon_threadsafe(on_producers, remaining)
                # Split settlement across available workers so large batches settle
                # and prepare_root() in parallel instead of serially on one thread.
                stride = max(2, ceil(len(batch) / workers.settle)) if workers.settle > 1 and len(batch) >= 4 else len(batch)
                for start in range(0, len(batch), stride):
                    sub = batch[start:start + stride]
                    with cond:
                        in_flight += 1
                        in_settle += len(sub)
                    executor.submit(process_sync, sub)
                update_backpressure()
        except BaseException as exc:  # noqa: BLE001 - Propagate take thread error to capture().
            if not stop_requested:
                record_error(exc)
        finally:
            loop.call_soon_threadsafe(_set_done, error)

    refill_task: asyncio.Task[None] | None = None
    take_thread = Thread(target=take_loop, name="autospire-take", daemon=True)
    take_thread.start()
    try:
        if stream is not None:
            refill_task = asyncio.create_task(refill(stream))
        await done_future
        if refill_task is not None:
            await refill_task
        await asyncio.to_thread(take_thread.join)
        return completed, dict(engine.stats())
    finally:
        if refill_task is not None and not refill_task.done():
            refill_task.cancel()
            await asyncio.gather(refill_task, return_exceptions=True)
        with cond:
            stop_requested = True
            cond.notify_all()
        await asyncio.to_thread(engine.close)
        await asyncio.to_thread(take_thread.join)
        if finish is not None:
            for lane in lanes:
                if not lane.finished:
                    finish(lane.slot.run_id)
