
from contextlib import ExitStack
from pathlib import Path
from runpy import run_path

import pytest

pytestmark = pytest.mark.slow

StageTimer = run_path(str(Path(__file__).resolve().parents[2] / "scripts/bench_learner.py"))["StageTimer"]


def test_nested_stage_accounting_and_classmethod(monkeypatch):
    ticks = iter([1.0, 2.0, 6.0, 8.0])
    monkeypatch.setitem(StageTimer.stage.__wrapped__.__globals__, "perf_counter", lambda: next(ticks))
    barriers = []
    timer = StageTimer(lambda: barriers.append(True))

    class Adjoint:
        @classmethod
        def prepare(cls, *, retain_graph):
            return cls, retain_graph

    with ExitStack() as stack:
        timer.wrap(stack, Adjoint, "prepare", "history")
        with timer.stage("targets"):
            assert Adjoint.prepare(retain_graph=True) == (Adjoint, True)
    assert timer.stages == {"targets": 3.0, "targets.history": 4.0}
    assert len(barriers) == 4


def test_failure_closes_timing_scope():
    timer = StageTimer()
    with pytest.raises(RuntimeError), timer.stage("actor"):
        raise RuntimeError
    with timer.stage("drain"):
        pass
    assert set(timer.stages) == {"actor", "drain"}
