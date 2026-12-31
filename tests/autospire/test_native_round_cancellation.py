"""Exercise cancellation while the native round still owns Actor work."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import pytest

from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.rollouts import native_round


def _start(
    monkeypatch: pytest.MonkeyPatch, executor: ThreadPoolExecutor, engine: Mock, actor, *, capacity: int = 1,
    **capture_options,
) -> asyncio.Task:
    native_cls = Mock()
    native_cls.new_batched.return_value = engine
    monkeypatch.setattr(native_round, "NativeRollout", native_cls)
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


def test_cancel_drains_drive_thread_before_close(monkeypatch: pytest.MonkeyPatch) -> None:
    paused, release, stopped, closed = Event(), Event(), Event(), Event()
    engine = Mock()
    engine.stop.side_effect = stopped.set
    engine.close.side_effect = closed.set
    actor = Mock(batch_width=1)

    def drive(eng, *, on_ended, **kwargs):
        del eng, on_ended, kwargs
        paused.set()
        assert release.wait(5)

    actor.drive_native_rollout.side_effect = drive

    async def exercise() -> None:
        with ThreadPoolExecutor(max_workers=1) as executor:
            task = _start(monkeypatch, executor, engine, actor)
            try:
                assert await asyncio.to_thread(paused.wait, 3)
                task.cancel()
                assert await asyncio.to_thread(stopped.wait, 3)
                await asyncio.wait({task}, timeout=0.05)
                finished_early = task.done() or closed.is_set()
                # A second cancellation must not let cleanup race the running drive thread.
                task.cancel()
                await asyncio.sleep(0)
                assert not task.done() and not closed.is_set()
            finally:
                release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert not finished_early
        assert closed.is_set()

    asyncio.run(exercise())


def test_stop_discards_late_ended_after_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    paused, release, stopped = Event(), Event(), Event()
    engine = Mock()
    engine.stop.side_effect = stopped.set
    actor = Mock(batch_width=1)
    on_ended_ref: list = []
    delivered: list = []

    def drive(eng, *, on_ended, **kwargs):
        del eng, kwargs
        on_ended_ref.append(on_ended)
        paused.set()
        assert release.wait(5)

    actor.drive_native_rollout.side_effect = drive

    async def exercise() -> None:
        with ThreadPoolExecutor(max_workers=1) as executor:
            task = _start(monkeypatch, executor, engine, actor, on_attempt=delivered.append)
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
        assert delivered == []
        engine.close.assert_called_once()

    asyncio.run(exercise())


def test_actor_failure_stops_engine_and_drains_before_close(monkeypatch: pytest.MonkeyPatch) -> None:
    stopped, closed = Event(), Event()
    engine = Mock()
    engine.stop.side_effect = stopped.set
    engine.close.side_effect = closed.set
    actor = Mock(batch_width=2)
    actor.drive_native_rollout.side_effect = RuntimeError("device OOM")

    async def exercise() -> None:
        with ThreadPoolExecutor(max_workers=1) as executor:
            task = _start(monkeypatch, executor, engine, actor, capacity=2)
            with pytest.raises(RuntimeError, match="device OOM"):
                await task
        assert stopped.is_set() and closed.is_set()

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
                monkeypatch, executor, engine, actor, capacity=2,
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

    asyncio.run(exercise())


def test_cancel_during_real_drive_native_rollout_drains_inflight_static_flight_without_submit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import numpy as np

    from autospire.config import ModelConfig
    from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy

    model = recipe_policy(8, ModelConfig(16, 2, "A"), device="cpu")
    stopped, waiting_second_take = Event(), Event()
    finished_flights: list[int] = []
    submitted: list[list[int]] = []
    pulls = 0

    def take_batch(*_args: object) -> tuple[object | None, list[object], bool]:
        nonlocal pulls
        idx = pulls
        pulls += 1
        if idx == 0:
            return SimpleNamespace(slots=[0], visible_keys=[100], token_counts=[1]), [], False
        waiting_second_take.set()
        assert stopped.wait(5)
        return None, [], True

    engine = Mock()
    engine.take_batch.side_effect = take_batch
    engine.submit_batch.side_effect = lambda slots, *_args: submitted.append(list(slots))
    engine.stop.side_effect = stopped.set
    engine.stats.return_value = {}

    def prepare(batch: SimpleNamespace, *, greedy: bool, run_styles: object = None) -> SimpleNamespace:
        del greedy, run_styles
        starts = np.full(5, 16, dtype=np.int32)
        return SimpleNamespace(
            batch=4,
            backbone_cap=256,
            bucket_label="4",
            host=SimpleNamespace(views=(None,) * 7 + (starts,)),
            slots=batch.slots,
        )

    def finish(plan: SimpleNamespace) -> tuple[list[int], list[float]]:
        finished_flights.append(plan.slots[0])
        return plan.slots, [-0.5]

    async def exercise() -> None:
        async with RecipeActor(model, width=1, wait_seconds=0, work_limit=128) as actor:
            actor.graphs = SimpleNamespace(
                prepare_native_batch=prepare,
                launch_native=lambda plan, *_args, **_kwargs: plan,
                finish_native=finish,
                release=lambda _plan: None,
            )  # type: ignore[assignment]
            with ThreadPoolExecutor(max_workers=1) as executor:
                task = _start(monkeypatch, executor, engine, actor)
                assert await asyncio.to_thread(waiting_second_take.wait, 3)
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            assert not hasattr(actor, "_scheduler_thread")
            assert finished_flights == [0]
            assert stopped.is_set()
            engine.close.assert_called_once()

    asyncio.run(exercise())
