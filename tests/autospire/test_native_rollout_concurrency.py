"""Concurrent feedback can overtake a pending take, but close cannot."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from autospire.engine.native_rollout import NativeRollout
from autospire.engine.rust_session import _library_filename, _load_rust_library
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.engine.transport import EngineError


def test_pending_take_allows_submit_and_protects_output(monkeypatch: pytest.MonkeyPatch) -> None:
    repo = Path(__file__).resolve().parents[2]
    fork = repo / "vendor" / "spire-sim"
    library = fork / "target" / "campaign" / "release" / _library_filename()
    if not library.is_file():
        pytest.skip("compiled libspire_native not present")
    lib = _load_rust_library(str(library))
    vocabulary = InstalledVocabulary.load(lib, repo, fork)
    run = NativeRollout(
        vocabulary, [("SILENT", "test2", 0)], workers=1, capacity=1,
        privileged=False, max_steps=1, timeout_ms=5000, retries=0,
    )
    (root,) = run.take(1)
    taking, submitted, returned, resume = Event(), Event(), Event(), Event()
    take = lib.training_rollout_take

    def pending_take(*args: object) -> int:
        taking.set()
        assert submitted.wait(3)
        n = take(*args)
        returned.set()
        assert resume.wait(3)
        return n

    monkeypatch.setattr(lib, "training_rollout_take", pending_take)
    with ThreadPoolExecutor(max_workers=3) as executor:
        pending = executor.submit(run.take, 1, wait_for_first=True)
        try:
            assert taking.wait(3)
            executor.submit(run.submit, [root], ["failed"]).result(timeout=2)
            submitted.set()
            assert returned.wait(3)
            close = executor.submit(run.close)
            with run._lifetime:
                assert run._lifetime.wait_for(lambda: run._closed, timeout=1)
            assert not close.done()
            with pytest.raises(EngineError, match="closed"):
                run.submit([root], ["stale"])
        finally:
            resume.set()
        (failure,) = pending.result()
        assert failure.failure == "failed"
        close.result()


def test_capture_submits_ready_feedback_while_next_take_is_pending(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    from unittest.mock import Mock

    from autospire.rollouts import native_round

    taking, submitted = Event(), Event()
    first = Mock(slot=0, failure=None, position=0, attempt=0)
    first.view.outcome = None
    engine = Mock(done=False)
    actor = Mock(batch_width=1)
    vocabulary = Mock(message=Mock(spec=InstalledVocabulary))
    plan = Mock(slots=[Mock(run_id="a"), Mock(run_id="b")])

    def take(*args, **kwargs):
        if not taking.is_set() and not first.delivered:
            first.delivered = True
            return [first]
        taking.set()
        assert submitted.wait(3), "take blocked feedback from a different slot"
        engine.done = True
        return [Mock(slot=i, failure="budget", retry_reason=None) for i in (0, 1)]

    def sample(*args, on_roots, **kwargs):
        assert taking.wait(3)
        on_roots([(0, (1, -0.1, None))])

    def settle(lane, *args):
        lane.ledger = Mock(steps=[])

    first.delivered = False
    actor.submit_roots.side_effect = sample
    engine.take.side_effect = take
    engine.submit.side_effect = lambda *_: submitted.set()
    engine.stats.return_value = {}
    monkeypatch.setattr(native_round, "NativeRollout", Mock(return_value=engine))
    monkeypatch.setattr(native_round._Lane, "settle", settle)
    with ThreadPoolExecutor(max_workers=2) as executor:
        results, _ = asyncio.run(native_round.capture(
            [plan], vocabulary, actor, capacity=2, timeout=3, budget=1, critic=None, audit=False,
            executor=executor, on_finished=None, on_producers=None, finish=None,
        ))
    assert set(results) == {"a", "b"}
    engine.submit.assert_called_once_with([first], [(1, -0.1)])
