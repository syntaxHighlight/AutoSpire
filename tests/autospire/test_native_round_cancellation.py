"""Exercise cancellation while the native round still owns Actor work."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import pytest

from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.rollouts import native_round


def _start(
    monkeypatch: pytest.MonkeyPatch, executor: ThreadPoolExecutor, engine: Mock, actor, finish, *, capacity: int = 1,
    **capture_options,
) -> asyncio.Task:
    native_cls = Mock()
    native_cls.new_batched.return_value = engine
    monkeypatch.setattr(native_round, "NativeRollout", native_cls)
    monkeypatch.setattr(actor, "finish", finish)
    plan = Mock(
        start=Mock(character="IRONCLAD", seed="s", ascension=0),
        policy_id="test",
        slots=[Mock(run_id=f"r{i}", group_slot=i, policy_seed=i + 1) for i in range(capacity)],
    )
    return asyncio.create_task(native_round.capture(
        [plan], Mock(message=Mock(spec=InstalledVocabulary)), actor, capacity=capacity,
        timeout=3, budget=2, privileged=False, audit=False, executor=executor,
        on_finished=None, **capture_options,
    ))


def test_cancel_drains_drive_thread_before_finish(monkeypatch: pytest.MonkeyPatch) -> None:
    paused, release, stopped, closed = Event(), Event(), Event(), Event()
    engine = Mock()
    engine.stop.side_effect = stopped.set
    engine.close.side_effect = closed.set
    actor = Mock(batch_width=1)
    finish = Mock()

    def drive(eng, *, on_ended, **kwargs):
        del eng, on_ended, kwargs
        paused.set()
        assert release.wait(5)

    actor.drive_native_rollout.side_effect = drive

    async def exercise() -> None:
        with ThreadPoolExecutor(max_workers=1) as executor:
            task = _start(monkeypatch, executor, engine, actor, finish)
            try:
                assert await asyncio.to_thread(paused.wait, 3)
                task.cancel()
                assert await asyncio.to_thread(stopped.wait, 3)
                await asyncio.wait({task}, timeout=0.05)
                finished_early = task.done() or finish.called or closed.is_set()
                # A second cancellation must not let cleanup race the running drive thread.
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done() and not finish.called
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert not finished_early
        assert closed.is_set()
        finish.assert_called_once_with("r0")

    asyncio.run(exercise())


def test_stop_discards_late_ended_after_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    paused, release, stopped = Event(), Event(), Event()
    engine = Mock()
    engine.stop.side_effect = stopped.set
    actor = Mock(batch_width=1)
    finish = Mock()
    on_ended_ref: list = []

    def drive(eng, *, on_ended, **kwargs):
        del eng, kwargs
        on_ended_ref.append(on_ended)
        paused.set()
        assert release.wait(5)

    actor.drive_native_rollout.side_effect = drive

    async def exercise() -> None:
        with ThreadPoolExecutor(max_workers=1) as executor:
            task = _start(monkeypatch, executor, engine, actor, finish)
            try:
                assert await asyncio.to_thread(paused.wait, 3)
                task.cancel()
                assert await asyncio.to_thread(stopped.wait, 3)
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        # Calling on_ended after cancellation must be a safe no-op.
        on_ended_ref[0]([Mock(slot=0, failure="budget", retry_reason=None)])
        finish.assert_called_once_with("r0")

    asyncio.run(exercise())


def test_actor_failure_stops_engine_and_drains_before_finish(monkeypatch: pytest.MonkeyPatch) -> None:
    stopped, closed = Event(), Event()
    engine = Mock()
    engine.stop.side_effect = stopped.set
    engine.close.side_effect = closed.set
    actor = Mock(batch_width=2)
    finish = Mock()
    actor.drive_native_rollout.side_effect = RuntimeError("device OOM")

    async def exercise() -> None:
        with ThreadPoolExecutor(max_workers=1) as executor:
            task = _start(monkeypatch, executor, engine, actor, finish, capacity=2)
            with pytest.raises(RuntimeError, match="device OOM"):
                await task
        assert stopped.is_set() and closed.is_set()
        assert finish.call_count == 2

    asyncio.run(exercise())


@pytest.mark.parametrize("cancel", [False, True])
def test_capture_delivers_already_accepted_slots_before_propagating_stop(
    monkeypatch: pytest.MonkeyPatch, cancel: bool,
) -> None:
    from autospire.rollouts.native_steps import _Attempt

    started, stopped = Event(), Event()
    engine = Mock()
    engine.stop.side_effect = stopped.set
    actor = Mock(batch_width=2)
    delivered = []
    completed = {}

    def materialize(item, **kwargs):
        started.set()
        assert stopped.wait(3)
        return _Attempt({"run_id": "r0", "stop": "terminal"})

    def drive(eng, *, on_ended, **kwargs):
        on_ended([Mock(slot=0, retry_reason=None)])
        assert started.wait(3)
        if cancel:
            assert stopped.wait(3)
        else:
            raise RuntimeError("next batch failed")

    monkeypatch.setattr(native_round, "materialize_completed_slot", materialize)
    actor.drive_native_rollout.side_effect = drive

    async def exercise() -> None:
        with ThreadPoolExecutor(max_workers=1) as executor:
            task = _start(
                monkeypatch, executor, engine, actor, Mock(), capacity=2,
                summary_only=True, on_attempt=delivered.append, completed=completed,
            )
            if cancel:
                assert await asyncio.to_thread(started.wait, 3)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                with pytest.raises(RuntimeError, match="next batch failed"):
                    await task
            assert [result.row["run_id"] for result in delivered] == ["r0"]
            assert completed == {"r0": (delivered[0], None)}
        engine.close.assert_called_once()
        assert sorted(c.args[0] for c in actor.finish.call_args_list) == ["r0", "r1"]

    asyncio.run(exercise())
