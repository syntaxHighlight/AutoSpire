"""Exercise cancellation while the native round still owns settlement and Actor work."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import pytest

from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.rollouts import native_round
from autospire.torch_model import recipe_runtime


def _start(
    monkeypatch: pytest.MonkeyPatch, executor: ThreadPoolExecutor, engine: Mock, actor, finish, *, capacity: int = 1,
) -> asyncio.Task:
    def settle(lane, root, *args):
        lane.ledger = Mock(current=root.slot, steps=[], substantive=0)

    roots = [Mock(slot=i, position=0, attempt=0, failure=None, view=Mock(outcome=0)) for i in range(capacity)]
    engine.take.side_effect = [[root] for root in roots]
    monkeypatch.setattr(native_round, "NativeRollout", Mock(return_value=engine))
    monkeypatch.setattr(native_round._Lane, "settle", settle)
    monkeypatch.setattr(actor, "finish", finish)
    plan = Mock(slots=[Mock(run_id=f"r{i}") for i in range(capacity)])
    return asyncio.create_task(native_round.capture(
        [plan], Mock(message=Mock(spec=InstalledVocabulary)), actor, capacity=capacity,
        timeout=3, budget=2, privileged=False, audit=False, executor=executor,
        on_finished=None,
    ))


@pytest.mark.parametrize("stage", ["prepare", "queued_choice", "queued_error"])
def test_cancel_drains_actor_history_before_reusing_slot(monkeypatch: pytest.MonkeyPatch, stage: str) -> None:
    # Use the production slot, request, history and finish paths. Drive the
    # scheduler's one completion manually so the callback cannot race the test.
    monkeypatch.setattr(recipe_runtime, "DeviceExecutor", Mock())
    monkeypatch.setattr(recipe_runtime, "ready_queue", lambda: None)
    actor = recipe_runtime.RecipeActor(Mock(spec=recipe_runtime.RecipePolicy), width=1, wait_seconds=0, work_limit=8, concurrency=1)
    actor.graphs = Mock()
    prepared = Mock(encoding=Mock(row_count=1, message_count=0, owner_tags=(), map_hops=0))
    prepared.entities.indices.size = 1
    paused, release, closed = Event(), Event(), Event()
    engine = Mock(done=False)
    engine.close.side_effect = closed.set
    finish = Mock(wraps=actor.finish)
    enqueue = actor._queue_requests

    def prepare(*args):
        if stage == "prepare":
            paused.set()
            assert release.wait(5)
        return prepared, 0.0

    def queue(requests):
        enqueue(requests)
        paused.set()

    monkeypatch.setattr(actor, "prepare_root", prepare)
    monkeypatch.setattr(actor, "_queue_requests", queue)

    async def exercise() -> None:
        with ThreadPoolExecutor(max_workers=1) as executor:
            task = _start(monkeypatch, executor, engine, actor, finish)
            try:
                assert await asyncio.to_thread(paused.wait, 3)
                task.cancel()
                assert await asyncio.to_thread(closed.wait, 3)
                await asyncio.wait({task}, timeout=0.05)
                finished_early = task.done() or finish.called
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done() and not finish.called
            finally:
                release.set()
                if stage != "prepare":
                    _, request = actor._pending.popitem()
                    if stage == "queued_error":
                        request.fail(RuntimeError("stopped Actor"))
                    else:
                        request.deliver(recipe_runtime._Draw(0, -0.1, prepared))
            with pytest.raises(asyncio.CancelledError):
                await task
        assert not finished_early
        finish.assert_called_once_with("r0")
        engine.submit.assert_not_called()
        assert actor.producers == 0
        assert not actor._pending and not actor._histories and not actor._slots and actor._free == [0]
        actor._build_root_inputs("next", Mock(), [], None, (prepared, 0.0))
        assert actor._slots == {"next": 0}
        actor.finish("next")

    try:
        asyncio.run(exercise())
    finally:
        actor._prepare_executor.shutdown()


def test_stop_discards_feedback_already_queued_on_settlement_executor(monkeypatch: pytest.MonkeyPatch) -> None:
    queued, release, closed = Event(), Event(), Event()
    engine = Mock(done=False)
    engine.close.side_effect = closed.set
    actor = Mock(batch_width=1)
    finish = Mock()

    def submit(*args, on_roots, **kwargs):
        on_roots([(0, (0, -0.1, None))])
        queued.set()
        assert release.wait(5)

    actor.submit_roots.side_effect = submit

    async def exercise() -> None:
        with ThreadPoolExecutor(max_workers=1) as executor:
            task = _start(monkeypatch, executor, engine, actor, finish)
            try:
                assert await asyncio.to_thread(queued.wait, 3)
                task.cancel()
                assert await asyncio.to_thread(closed.wait, 3)
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        engine.submit.assert_not_called()
        finish.assert_called_once_with("r0")

    asyncio.run(exercise())


@pytest.mark.parametrize("rejected", ["settlement", "feedback"])
def test_executor_rejection_cannot_strand_a_submission(monkeypatch: pytest.MonkeyPatch, rejected: str) -> None:
    actor, engine, finish = Mock(batch_width=1), Mock(done=False), Mock()

    async def exercise() -> None:
        with ThreadPoolExecutor(max_workers=1) as executor:
            def submit(*args, on_roots, **kwargs):
                executor.shutdown(wait=False)
                on_roots([(0, (0, -0.1, None))])

            actor.submit_roots.side_effect = submit
            if rejected == "settlement":
                executor.shutdown()
            task = _start(monkeypatch, executor, engine, actor, finish)
            with pytest.raises(RuntimeError, match="shutdown"):
                await asyncio.wait_for(task, 3)
        engine.close.assert_called_once()
        engine.submit.assert_not_called()
        finish.assert_called_once_with("r0")

    asyncio.run(exercise())


@pytest.mark.parametrize("finish_failure", [False, True])
def test_normal_async_delivery_and_final_callback_failure(monkeypatch: pytest.MonkeyPatch, finish_failure: bool) -> None:
    actor, engine, finish = Mock(batch_width=1), Mock(done=False), Mock()
    engine.stats.return_value = {"jobs": 2}
    if finish_failure:
        finish.side_effect = RuntimeError("finish failed")

    def take(*args, **kwargs):
        if engine.submit.called:
            engine.done = True
            return [Mock(slot=0, failure="budget", retry_reason=None)]
        return [Mock(slot=0, position=0, attempt=0, failure=None, view=Mock(outcome=0))]

    async def exercise() -> None:
        loop = asyncio.get_running_loop()

        def submit(*args, on_roots, **kwargs):
            loop.call_soon_threadsafe(on_roots, [(0, (0, -0.1, None))])

        actor.submit_roots.side_effect = submit
        with ThreadPoolExecutor(max_workers=1) as executor:
            task = _start(monkeypatch, executor, engine, actor, finish)
            engine.take.side_effect = take
            if finish_failure:
                with pytest.raises(RuntimeError, match="finish failed"):
                    await asyncio.wait_for(task, 3)
            else:
                results, stats = await asyncio.wait_for(task, 3)
                assert stats == {"jobs": 2} and results["r0"][0].row["stop"] == "budget"
        engine.close.assert_called_once()
        engine.submit.assert_called_once()
        finish.assert_called_once_with("r0")

    asyncio.run(exercise())


@pytest.mark.parametrize("synchronous", [False, True])
def test_actor_failure_stops_other_preparations_and_drains_before_finish(
    monkeypatch: pytest.MonkeyPatch, synchronous: bool,
) -> None:
    preparing, release, closed = Event(), Event(), Event()
    actor, engine, finish = Mock(batch_width=1), Mock(done=False), Mock()
    engine.close.side_effect = closed.set

    def prepare(slot, *args):
        if slot == 1:
            preparing.set()
            assert release.wait(5)
        return slot, 0.0

    def fail(*args, on_error, **kwargs):
        assert preparing.wait(3)
        if synchronous:
            raise RuntimeError("Actor failed")
        on_error(RuntimeError("Actor failed"))

    actor.prepare_root.side_effect = prepare
    actor.submit_roots.side_effect = fail

    async def exercise() -> None:
        with ThreadPoolExecutor(max_workers=2) as executor:
            task = _start(monkeypatch, executor, engine, actor, finish, capacity=2)
            try:
                assert await asyncio.to_thread(closed.wait, 3)
                await asyncio.wait({task}, timeout=0.05)
                finished_early = task.done() or finish.called
            finally:
                release.set()
            with pytest.raises(RuntimeError, match="Actor failed"):
                await task
        assert not finished_early
        assert [call.args[0] for call in finish.call_args_list] == ["r0", "r1"]
        actor.submit_roots.assert_called_once()
        engine.submit.assert_not_called()

    asyncio.run(exercise())
