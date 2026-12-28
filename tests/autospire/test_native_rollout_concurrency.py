"""Concurrent feedback can overtake a pending take, but close cannot."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from autospire.engine import EngineError
from autospire.engine.native import default_extension_path, load_native_extension
from autospire.engine.rollout import NativeRollout
from autospire.engine.training_vocabulary import InstalledVocabulary


def test_pending_take_allows_submit_and_protects_output(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = Path(__file__).resolve().parents[2]
    fork = repo / "vendor" / "spire-sim"
    if not default_extension_path(fork).is_file():
        pytest.skip("compiled _spire_native extension not present")
    ext = load_native_extension(fork)
    vocabulary = InstalledVocabulary.load(ext, repo, fork)
    run = NativeRollout.new_batched(
        vocabulary, [("SILENT", "test2", 0, "r0", 0, 101, True, False)], workers=1, capacity=1,
        privileged=False, max_steps=1, timeout_ms=5000, retries=0,
    )
    batch, ended, done = run.take_batch(1, 1, 65536, 5000)
    assert batch is not None and not ended and not done
    taking, submitted, returned, resume = Event(), Event(), Event(), Event()
    real_raw = run._raw

    class _WrappedRaw:
        def __getattr__(self, name: str) -> object:
            return getattr(real_raw, name)

        def take_batch(self, *args: object) -> object:
            taking.set()
            assert submitted.wait(3)
            out = real_raw.take_batch(*args)
            returned.set()
            assert resume.wait(3)
            return out

    monkeypatch.setattr(run, "_raw", _WrappedRaw())
    with ThreadPoolExecutor(max_workers=3) as executor:
        pending = executor.submit(run.take_batch, 1, 1, 65536, 5000)
        try:
            assert taking.wait(3)
            executor.submit(run.submit_batch, batch, [0], [0.0], ["failed"]).result(timeout=2)
            submitted.set()
            assert returned.wait(3)
            close = executor.submit(run.close)
            with run._lifetime:
                assert run._lifetime.wait_for(lambda: run._closed, timeout=1)
            assert not close.done()
            with pytest.raises(EngineError, match="closed"):
                run.submit_batch(batch, [0], [0.0], ["stale"])
        finally:
            resume.set()
        next_batch, next_ended, next_done = pending.result()
        assert next_batch is None and next_done
        assert len(next_ended) == 1 and next_ended[0].failure == "failed"
        close.result()


def test_capture_submits_ready_feedback_while_next_take_is_pending(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    from unittest.mock import Mock

    from autospire.rollouts import native_round

    submitted = Event()
    batch = Mock(slots=[0], action_counts=[3], policy_seeds=[42])
    ended_slots = [
        Mock(
            slot=i, run_id=rid, seed="s", character="SILENT", ascension=0, attempt=0,
            failure="budget", retry_reason=None, wall_ms=1.0,
        )
        for i, rid in enumerate(("a", "b"))
    ]
    calls = 0

    def take_batch(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return batch, [], False
        assert submitted.is_set()
        return None, ended_slots, True

    engine = Mock()
    engine.take_batch.side_effect = take_batch
    engine.submit_batch.side_effect = lambda *_: submitted.set()
    engine.stats.return_value = {}
    native_cls = Mock()
    native_cls.new_batched.return_value = engine
    monkeypatch.setattr(native_round, "NativeRollout", native_cls)
    actor = native_round._UniformActor(1)
    vocabulary = Mock(message=Mock(spec=InstalledVocabulary))
    plan = Mock(
        start=Mock(character="SILENT", seed="s", ascension=0),
        policy_id="test",
        slots=[
            Mock(run_id="a", group_slot=0, policy_seed=1),
            Mock(run_id="b", group_slot=1, policy_seed=2),
        ],
    )
    with ThreadPoolExecutor(max_workers=2) as executor:
        results, _ = asyncio.run(native_round.capture(
            [plan], vocabulary, actor, capacity=2, timeout=3, budget=1, privileged=False, audit=False,
            executor=executor, on_finished=None,
        ))
    assert set(results) == {"a", "b"}
    assert engine.submit_batch.call_count == 1
