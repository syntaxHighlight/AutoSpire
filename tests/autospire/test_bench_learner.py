import asyncio
import json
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
def test_learner_benchmarks_enable_joint_updates(tmp_path, monkeypatch, command):
    class Configured(Exception):
        pass

    async def inspect(model, config, root, *, emit):
        assert config.fields["criticTrunkGradScale"] == 0.5
        assert config.fields["differenceWeight"] == 1
        assert config.fields["groupSize"] == 4
        raise Configured

    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(benchmark.online, "train_configured_online", inspect)
    output = tmp_path / "bench"
    with pytest.raises(Configured):
        if command == "profile-update":
            benchmark.main([
                "online", str(output), "--profile-update",
            ])
        else:
            asyncio.run(learner["run"](output, seed=7, groups=1, factors=[1], sync_stages=False))


def test_replay_restores_frozen_rows_for_each_joint_update(tmp_path, monkeypatch):
    from autospire.config import ModelConfig, read_config, real
    from autospire.engine.rust_session import _library_filename
    from autospire.presets import preset_paths

    if not (ROOT / "vendor/spire-sim/target/campaign/release" / _library_filename()).is_file():
        pytest.skip("requires compiled Rust simulator")
    monkeypatch.chdir(ROOT)
    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")
    paths = preset_paths(model=None, training=None)
    config = read_config(paths["training"])
    config.update(groupSize=2)
    paths["training"] = tmp_path / "training.json"
    paths["training"].write_text(json.dumps(config))
    paths["model"] = tmp_path / "model.json"
    paths["model"].write_text(json.dumps(ModelConfig(16, 2, 2, 1, "A | B").to_json()))
    run = learner["run"]
    monkeypatch.setitem(run.__globals__, "preset_paths", lambda **kwargs: paths)
    output = tmp_path / "bench"
    asyncio.run(run(output, seed=7, groups=1, factors=[1], sync_stages=False))
    trials = [json.loads(path.read_text()) for path in sorted(output.glob("trial-*.json"))]
    assert len(trials) == 3
    reused = [trial["critic_visible"]["reused_rows"] for trial in trials]
    assert reused[0] > 0 and reused == [reused[0]] * 3
    assert trials[-1]["audit"] <= config["behaviorLogProbabilityTolerance"]
    for trial in trials:
        assert trial["batches"] == trial["critic_batches"] > 0
        assert trial["actor_gradient_norm"] > 0 and trial["critic_gradient_norm"] > 0
        assert trial["critic_trunk_grad_ratio"] > 0
        assert trial["difference_grad_raw_ratio"] > 0
        assert 0 < trial["difference_grad_effective_ratio"] <= real(config, "differenceGradCap") + 1e-6
        assert trial["delta_relative"] < 1e-5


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
