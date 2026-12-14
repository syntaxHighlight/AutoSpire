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
