"""Bridge Rust rollout batches to the actor and settle each complete action exactly once."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from math import ceil
from threading import Condition, Thread
from time import perf_counter
from typing import TYPE_CHECKING

from autospire.engine.native_rollout import NativeRollout, Root
from autospire.engine.rust_session import run_recipe_work
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.engine.transport import EngineError
from autospire.host_workers import host_workers
from autospire.json_types import JSONObject
from autospire.recipes import RecipeError, RecipeVocabulary

from .qualification import GrpoGroupPlan, GrpoSlot
from .recipe_collection import RecipeSample, _Attempt, _Ledger, _milliseconds

if TYPE_CHECKING:
    from autospire.torch_model.recipe_runtime import BatchItem, Choice, RecipeActor

    from .recipe_collection import PreparedRoot


@dataclass(slots=True)
class _Lane:
    plan: GrpoGroupPlan
    slot: GrpoSlot
    ledger: _Ledger | None = None
    sample: RecipeSample | None = None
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
        else:
            assert self.ledger is not None and self.sample is not None
            decision, continuity = receipt._bind(vocab, self.ledger.current)
            self.ledger.commit(decision, receipt, continuity, self.sample, root.position)
        self.sample = None
        if privileged:
            self.ledger.current_critic_inputs = root.critic()

    def request(self) -> BatchItem:
        assert self.ledger is not None
        return (
            self.slot.run_id, self.ledger.current, self.ledger.steps, self.slot.seed(self.ledger.substantive),
            self.plan.start.character,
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
        assert ledger is not None
        ledger.summarize(row)
        return _Attempt(row, ledger.episode(
            self.slot.run_id, start.ascension, self.plan.policy_id, critic, root.trajectory(ledger.steps),
        ))


def _starts(lanes: Sequence[_Lane]) -> list[tuple[str, str, int]]:
    return [(lane.plan.start.character, lane.plan.start.seed, lane.plan.start.ascension) for lane in lanes]


async def capture(
    plans: Sequence[GrpoGroupPlan], vocabulary: RecipeVocabulary, actor: RecipeActor, *,
    capacity: int, timeout: float, budget: int, critic: tuple[str, int] | None,
    audit: bool, executor: ThreadPoolExecutor, on_finished: Callable[[int], None] | None,
    on_producers: Callable[[int], None] | None, finish: Callable[[str], None] | None,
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
    # Several settlement jobs can complete in one Actor replay. Coalesce
    # their feedback on the settlement pool, independently of a blocking take.
    cond = Condition()
    leased = finished = in_flight = 0
    pending: tuple[list[Root], list[tuple[int, float] | str]] | None = None
    drain_producers = min(capacity, len(lanes))
    error: BaseException | None = None
    stop_requested = False
    done_future: asyncio.Future[None] = loop.create_future()
    actor.set_producers(drain_producers)

    def _set_done() -> None:
        if not done_future.done():
            if error is not None:
                done_future.set_exception(error)
            else:
                done_future.set_result(None)

    def record_error(exc: BaseException) -> None:
        nonlocal error, stop_requested
        with cond:
            if stop_requested:
                return
            error = exc
            stop_requested = True
            cond.notify_all()
        loop.call_soon_threadsafe(_set_done)

    def work_done() -> None:
        nonlocal in_flight
        with cond:
            in_flight -= 1
            if not in_flight:
                cond.notify_all()

    def worker_done(job: Future[None]) -> None:
        try:
            job.result()
        except BaseException as exc:  # noqa: BLE001 - Forward settlement and feedback failures.
            record_error(exc)
        finally:
            work_done()

    def schedule[*Args](work: Callable[[*Args], None], *args: *Args) -> None:
        nonlocal in_flight
        with cond:
            if stop_requested:
                return
            job = executor.submit(work, *args)
            in_flight += 1
            job.add_done_callback(worker_done)

    def submit_feedback() -> None:
        nonlocal pending, leased
        with cond:
            feedback, pending = pending, None
            if stop_requested:
                return
        assert feedback is not None
        engine.submit(*feedback)
        with cond:
            leased -= len(feedback[0])
            cond.notify()

    def queue_feedback(roots: list[Root], samples: list[tuple[int, float] | str]) -> None:
        nonlocal pending
        with cond:
            if stop_requested:
                return
            if pending is None:
                pending = roots, samples
                schedule(submit_feedback)
            else:
                pending[0].extend(roots)
                pending[1].extend(samples)

    def handle_ended(ended: list[tuple[Root, _Attempt]]) -> None:
        try:
            for root, result in ended:
                if stop_requested:
                    return
                lane = lanes[root.slot]
                name = lane.slot.run_id
                completed[name] = result, root.retry_reason
                lane.finished = True
                if finish is not None:
                    finish(name)
                lane.ledger = None
                lane.sample = None
                if on_finished is not None:
                    on_finished(len(completed))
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
            if stop_requested:
                break
            lane = lanes[root.slot]
            try:
                lane.settle(root, vocabulary, critic is not None, audit)
                if stop_requested:
                    break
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

    def process_sync(batch: list[Root]) -> None:
        nonlocal in_flight
        roots, prepared, ended, failures = settle(batch)
        if stop_requested:
            return
        if failures:
            queue_feedback([r for r, _ in failures], [reason for _, reason in failures])
        if ended:
            loop.call_soon_threadsafe(handle_ended, ended)
        if not roots:
            return
        for root in roots:
            if not root.position and root.attempt:
                actor.finish(lanes[root.slot].slot.run_id)

        def on_roots(results: list[tuple[int, Choice | str]]) -> None:
            try:
                if stop_requested:
                    return
                feedback: list[tuple[int, float] | str] = []
                selected = []
                for i, choice in results:
                    root = roots[i]
                    selected.append(root)
                    if isinstance(choice, str):
                        feedback.append(choice)
                    else:
                        lanes[root.slot].sample = choice
                        feedback.append(choice[:2])
                queue_feedback(selected, feedback)
            except BaseException as exc:  # noqa: BLE001 - Propagate callback error to capture().
                record_error(exc)
            finally:
                work_done()

        def on_error(exc: BaseException) -> None:
            record_error(exc)
            work_done()

        items = [lanes[r.slot].request() for r in roots]
        # Actor writes history before delivering exactly one completion. Its
        # ownership can outlive this worker, or finish inline during submit.
        with cond:
            if stop_requested:
                return
            in_flight += 1
        try:
            actor.submit_roots(items, prepared, on_roots=on_roots, on_error=on_error)
        except BaseException as exc:  # noqa: BLE001 - No callback when submission itself fails.
            on_error(exc)

    def take_loop() -> None:
        nonlocal leased, finished, drain_producers
        try:
            while True:
                with cond:
                    if stop_requested:
                        break
                    if engine.done:
                        if in_flight == 0:
                            break
                        cond.wait()
                        continue
                    available = min(capacity, len(lanes) - finished) - leased
                    if available <= 0:
                        cond.wait()
                        continue
                width = min(actor.batch_width, available)
                # Let the Actor own the single batching deadline. A second
                # wait in the engine delays settlement when producers drain.
                batch = engine.take(width, wait_for_first=True)
                if stop_requested:
                    break
                if not batch:
                    continue
                # Rust refills terminal lanes immediately. Reclaim Actor slots
                # before a replacement can overtake slow trajectory settlement.
                terminal = 0
                for root in batch:
                    if root.failure is not None or root.view.outcome:
                        actor.release_slot(lanes[root.slot].slot.run_id)
                        terminal += 1
                with cond:
                    leased += len(batch) - terminal
                    finished += terminal
                    remaining = len(lanes) - finished
                    shrink_to: int | None = None
                    if terminal and remaining < drain_producers:
                        drain_producers = remaining
                        shrink_to = remaining
                if shrink_to is not None:
                    actor.set_producers(shrink_to)
                    if on_producers is not None and on_producers != actor.set_producers:
                        loop.call_soon_threadsafe(on_producers, shrink_to)
                # Split settlement across available workers so large batches settle
                # and prepare_root() in parallel instead of serially on one thread.
                stride = max(4, ceil(len(batch) / workers.settle))
                for start in range(0, len(batch), stride):
                    schedule(process_sync, batch[start:start + stride])
        except BaseException as exc:  # noqa: BLE001 - Propagate take thread error to capture().
            record_error(exc)
        finally:
            loop.call_soon_threadsafe(_set_done)

    def close_and_drain() -> None:
        # Wake a blocking take first. No new admissions are possible once the
        # take thread exits, but already submitted Actor work still owns slots.
        try:
            engine.close()
        finally:
            take_thread.join()
            if drain_producers:
                # Flush partial Actor batches without waiting for producers
                # whose preparations have been cancelled.
                actor.set_producers(0)
            with cond:
                cond.wait_for(lambda: in_flight == 0)

    take_thread = Thread(target=take_loop, name="autospire-take", daemon=True)
    take_thread.start()
    try:
        await done_future
        return completed, dict(engine.stats())
    finally:
        with cond:
            stop_requested = True
            cond.notify_all()
        try:
            await run_recipe_work(None, close_and_drain)
        finally:
            if finish is not None:
                for lane in lanes:
                    if not lane.finished:
                        finish(lane.slot.run_id)
