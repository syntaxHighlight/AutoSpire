from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from autospire import bench_timeline
from autospire.engine.native_rollout import NativeRollout, Root
from autospire.torch_model.actor_graph import ActorGraphs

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


def test_timeline_tracks_online_batch_handoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")
    monkeypatch.setattr(bench_timeline, "perf_counter", lambda: 10.)
    actor = object.__new__(bench_timeline.RecipeActor)
    monkeypatch.setattr(bench_timeline.RecipeActor, "_sample", lambda self, batch, prepared, *, mark=None: [])
    rollout = object.__new__(NativeRollout)
    root = object.__new__(Root)
    submitted = []
    monkeypatch.setattr(NativeRollout, "take", lambda self, width, *, wait_for_first: [root])
    monkeypatch.setattr(Root, "successor", lambda self: "bound")
    monkeypatch.setattr(NativeRollout, "submit", lambda self, roots, samples: submitted.extend(zip(roots, samples, strict=True)))

    with bench_timeline.timeline() as spans:
        packed = Mock()
        for _ in range(40):
            actor._sample([], packed)
        batch = rollout.take(1, wait_for_first=True)
        assert batch[0].successor() == "bound"
        rollout.submit(batch, [(1, -0.5)])
    assert submitted == [(root, (1, -0.5))]
    assert [span["name"] for span in spans] == ["sample_finish", "receive", "bind", "submit"]


@pytest.mark.parametrize("selection", ["cuda:1", "cuda"])
def test_cuda_markers_share_the_training_gpu_but_keep_each_owner_stream(
    monkeypatch: pytest.MonkeyPatch, selection: str,
) -> None:
    monkeypatch.setenv("AUTOSPIRE_DEVICE", selection)
    monkeypatch.setattr(bench_timeline, "perf_counter", lambda: 10.)
    training = torch.device("cuda:1")
    owner = "main"
    markers = []
    barriers = []

    def current_stream(device=None):
        current = torch.device("cuda:0") if owner == "main" and selection == "cuda:1" else training
        if device is None or device.index is None:
            device = current
        return SimpleNamespace(device=device, owner=owner)

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self, stream=None):
            self.stream = stream or current_stream()
            assert self.stream.owner == owner
            self.time = len(markers)
            markers.append(self.stream)

        def synchronize(self):
            barriers.append(self.stream.device)

        def elapsed_time(self, other):
            assert self.stream.device == other.stream.device == training
            return other.time - self.time

    ops = [
        SimpleNamespace(device_type=torch.autograd.DeviceType.CUDA, device_index=index,
                        device_resource_id=7, name=f"gpu-{index}",
                        time_range=SimpleNamespace(start=0, elapsed_us=lambda: 100))
        for index in (0, 1)
    ]
    monkeypatch.setattr(torch.profiler, "profile", lambda: nullcontext(SimpleNamespace(events=lambda: ops)))
    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: barriers.append(current_stream(device).device))
    actor = object.__new__(bench_timeline.RecipeActor)
    graphs = object.__new__(ActorGraphs)
    packed, flight = Mock(), Mock()
    monkeypatch.setattr(bench_timeline.RecipeActor, "_sample", lambda *args, mark=None: mark("root") if mark else None)
    monkeypatch.setattr(ActorGraphs, "launch", lambda self, plan, items, visible_round: flight)
    online = SimpleNamespace(train_rloo=lambda: 5)
    monkeypatch.setattr(bench_timeline, "online", online)
    with bench_timeline.timeline() as spans:
        owner = "actor"
        for _ in range(40):
            actor._sample([], packed)
        assert graphs.launch(Mock(), [], None) is flight
        owner = "learner"
        assert online.train_rloo() == 5
        owner = "main"
    assert barriers == [training, training]
    assert [row["operation"] for row in spans if row["name"] == "cuda_activity"] == ["gpu-1"]
    assert [(row["name"], row["stream_start_ms"], row["stream_ms"]) for row in spans if "stream_ms" in row] == [
        ("root", 1, 1), ("sample_finish", 2, 1), ("graph_launch", 4, 1), ("update", 6, 1),
    ]
