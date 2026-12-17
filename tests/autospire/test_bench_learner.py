import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from runpy import run_path

import pytest

from autospire import benchmark

pytestmark = pytest.mark.slow

ROOT = Path(__file__).resolve().parents[2]
learner = run_path(str(ROOT / "scripts/bench_learner.py"))
StageTimer = learner["StageTimer"]


@pytest.mark.parametrize("command", ["profile-update", "replay"])
@pytest.mark.parametrize("mode", ["rloo", "gae"])
def test_learner_benchmarks_select_synchronous_updates(tmp_path, monkeypatch, command, mode):
    class Configured(Exception):
        pass

    async def inspect(model, config, root, *, emit):
        assert config.credit_mode(1) == config.credit_mode(2) == mode
        raise Configured

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(benchmark.online, "train_configured_online", inspect)
    output = tmp_path / "bench"
    with pytest.raises(Configured):
        if command == "profile-update":
            benchmark.main([
                "online", str(output), "--bootstrap-rounds", "0", "--rloo-every-rounds", str(int(mode == "rloo")),
                "--profile-update",
            ])
        else:
            asyncio.run(learner["run"](output, seed=7, groups=1, factors=[1], sync_stages=False, mode=mode))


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


def test_learner_timer_excludes_concurrent_host_packing() -> None:
    class Model:
        @staticmethod
        def prepare() -> str:
            return "packed"

    barriers: list[int] = []
    timer = StageTimer(lambda: barriers.append(1))
    with ExitStack() as stack, ThreadPoolExecutor(max_workers=1) as executor:
        timer.wrap(stack, Model, "prepare", "pack")
        with timer.stage("learner"):
            assert executor.submit(Model.prepare).result() == "packed"
            assert Model.prepare() == "packed"
    assert len(barriers) == 4
    assert set(timer.stages) == {"learner", "learner.pack"}
