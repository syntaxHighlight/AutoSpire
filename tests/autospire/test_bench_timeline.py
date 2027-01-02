from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from autospire.bench import timeline as bench_timeline
from autospire.engine.rollout import ActorBatch, NativeRollout
from autospire.torch_model.actor_graph import ActorGraphs


def test_timeline_limits_capture_and_restores_training(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 10.
    monkeypatch.setattr(bench_timeline, "perf_counter", lambda: now)
    monkeypatch.setattr(bench_timeline, "default_device", lambda: SimpleNamespace(type="cpu"))

    def sample(*_args, **_kwargs):
        return 7

    actor = SimpleNamespace(_sample_native_eager=sample)

    def update():
        nonlocal now
        assert actor._sample_native_eager() == 7
        now += 1.5
        return 5

    online = SimpleNamespace(train_rloo=update)
    monkeypatch.setattr(bench_timeline, "RecipeActor", actor)
    monkeypatch.setattr(bench_timeline, "online", online)
    with bench_timeline.timeline() as spans:
        actor._sample_native_eager()
        assert online.train_rloo() == 5
        actor._sample_native_eager()
    assert online.train_rloo is update
    assert [s["name"] for s in spans] == ["sample_finish", "update"]
    assert spans[-1]["host_ms"] == 1500


def test_timeline_tracks_online_batch_handoff(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")
    monkeypatch.setattr(bench_timeline, "perf_counter", lambda: 10.)
    actor = object.__new__(bench_timeline.RecipeActor)
    monkeypatch.setattr(bench_timeline.RecipeActor, "_sample_native_eager", lambda self, batch, depth: ([], []))
    rollout = object.__new__(NativeRollout)
    fake_batch = object.__new__(ActorBatch)
    submitted = []
    monkeypatch.setattr(NativeRollout, "take_batch", lambda self, *a, **kw: (fake_batch, [], False))
    monkeypatch.setattr(
        NativeRollout,
        "submit_batch",
        lambda self, slots, ordinals, logps, errors=None: submitted.append((slots, ordinals, logps)),
    )

    with bench_timeline.timeline() as spans:
        packed = Mock()
        for _ in range(40):
            actor._sample_native_eager(packed, 0)
        batch, _, _ = rollout.take_batch(1, 1, 100, 0)
        assert batch is fake_batch
        rollout.submit_batch([0], [1], [-0.5], None)
    assert submitted == [([0], [1], [-0.5])]
    assert [span["name"] for span in spans] == ["sample_finish", "receive", "submit"]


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
    monkeypatch.setattr(bench_timeline.RecipeActor, "_sample_native_eager", lambda *args: ([], []))
    monkeypatch.setattr(ActorGraphs, "launch_native", lambda self, *args, **kwargs: flight)
    online = SimpleNamespace(train_rloo=lambda: 5)
    monkeypatch.setattr(bench_timeline, "online", online)
    with bench_timeline.timeline() as spans:
        owner = "actor"
        for _ in range(40):
            actor._sample_native_eager(packed, 0)
        assert graphs.launch_native(Mock(), [], [], None) is flight
        owner = "learner"
        assert online.train_rloo() == 5
        owner = "main"
    assert barriers == [training, training]
    assert [row["operation"] for row in spans if row["name"] == "cuda_activity"] == ["gpu-1"]
    assert [(row["name"], row["stream_start_ms"], row["stream_ms"]) for row in spans if "stream_ms" in row] == [
        ("sample_finish", 1, 1), ("graph_launch", 3, 1), ("update", 5, 1),
    ]


def test_timeline_targets_all_exist_and_hooks_avoid_direct_online_patch(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.bench.profiling import ProfilerHooks

    assert bench_timeline._TIMELINE_TARGETS
    for owner, method_name, label in bench_timeline._TIMELINE_TARGETS:
        assert isinstance(label, str) and label
        assert hasattr(owner, method_name), f"Missing timeline target {owner!r}.{method_name}"
        assert callable(getattr(owner, method_name)), f"Non-callable timeline target {owner!r}.{method_name}"

    monkeypatch.setattr(bench_timeline, "default_device", lambda: SimpleNamespace(type="cpu"))
    orig_train_rloo = bench_timeline.online.train_rloo
    hooks = ProfilerHooks()
    with bench_timeline.timeline(hooks=hooks) as spans:
        assert bench_timeline.online.train_rloo is orig_train_rloo
        assert hooks.has_update_hooks
        wrapped = hooks.wrap_update(lambda: 42)
        assert wrapped() == 42
    assert [row["name"] for row in spans] == ["update"]
