
from types import SimpleNamespace

import pytest

from autospire import bench_timeline

pytestmark = pytest.mark.slow


def test_timeline_limits_capture_and_restores_training(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 10.
    monkeypatch.setattr(bench_timeline, "perf_counter", lambda: now)
    monkeypatch.setattr(bench_timeline, "default_device", lambda: SimpleNamespace(type="cpu"))

    def sample(*, mark=None):
        if mark:
            mark("root")
            mark("root_readback")
        return 7

    actor = SimpleNamespace(_sample=sample, _take=None, prepare_root=None, _prepare_batch=None)

    def update():
        nonlocal now
        assert actor._sample() == 7
        now += 1.5
        return 5

    online = SimpleNamespace(train_rloo=update)
    monkeypatch.setattr(bench_timeline, "RecipeActor", actor)
    monkeypatch.setattr(bench_timeline, "online", online)
    with bench_timeline.timeline() as spans:
        actor._sample()
        assert online.train_rloo() == 5
        actor._sample()
    assert online.train_rloo is update
    assert [s["name"] for s in spans] == ["root", "root_readback", "sample_finish", "update"]
    assert spans[-1]["host_ms"] == 1500
