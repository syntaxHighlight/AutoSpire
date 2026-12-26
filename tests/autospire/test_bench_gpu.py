from io import StringIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from autospire.bench.gpu_diagnostics import analyze
from autospire.gpu_telemetry import CpuUtilizationSampler, monitor_gpu, training_gpu, utilization
from autospire.training import _support


@pytest.mark.parametrize(("device", "prefix"), [("cuda:1", ""), ("cuda", "GPU-")])
def test_monitor_uses_cuda_device_uuid_after_visible_device_remapping(monkeypatch, device, prefix):
    uuid = "12345678-abcd-4321-9876-abcdef123456"
    monkeypatch.setenv("AUTOSPIRE_DEVICE", device)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "7,3")
    properties = Mock(return_value=SimpleNamespace(uuid=prefix + uuid))
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    process = Mock(stdout=StringIO("53, N/A, 76.1, 1024, 1500\n"))
    launch = Mock(return_value=process)
    monkeypatch.setattr("autospire.gpu_telemetry.subprocess.Popen", launch)
    with monitor_gpu() as gpu:
        pass
    properties.assert_called_once_with(torch.device(device))
    command = launch.call_args.args[0]
    assert command[command.index("-i") + 1] == "GPU-" + uuid
    assert gpu["samples"][0][1:] == [53, None, 76.1, 1024, 1500]


@pytest.mark.parametrize(("device", "uuid"), [("cpu", None), ("cuda:1", None), ("cuda:1", "MIG-unavailable")])
def test_monitor_refuses_to_sample_an_unrelated_gpu(monkeypatch, device, uuid):
    monkeypatch.setenv("AUTOSPIRE_DEVICE", device)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: SimpleNamespace(uuid=uuid))
    monkeypatch.setattr("autospire.gpu_telemetry.subprocess.Popen", lambda *_a, **_kw: pytest.fail("unidentified GPU"))
    with pytest.raises(RuntimeError, match="telemetry"), monitor_gpu():
        pytest.fail("unmeasurable telemetry")


@pytest.mark.parametrize("failure", [FileNotFoundError("nvidia-smi"), RuntimeError("missing UUID")])
def test_automatic_training_telemetry_can_be_unavailable(monkeypatch, tmp_path, failure):
    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cuda:1")
    monkeypatch.setenv("AUTOSPIRE_REVISION", "stub")
    monkeypatch.delenv("AUTOSPIRE_GPU_TELEMETRY", raising=False)
    monitor = Mock(side_effect=failure)
    monkeypatch.setattr("autospire.gpu_telemetry.monitor_gpu", monitor)
    with pytest.warns(RuntimeWarning, match="GPU telemetry"), training_gpu(tmp_path) as snapshot:
        assert snapshot is None
    assert not (tmp_path / "gpu-summary.json").exists()
    monkeypatch.setenv("AUTOSPIRE_GPU_TELEMETRY", "1")
    with pytest.raises(type(failure)), training_gpu(tmp_path):
        pytest.fail("explicit monitoring must fail")
    monkeypatch.setenv("AUTOSPIRE_GPU_TELEMETRY", "0")
    with training_gpu(tmp_path) as snapshot:
        assert snapshot is None
    assert monitor.call_count == 2


def test_memory_stats_follow_explicit_device_on_host_and_learner(monkeypatch):
    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cuda:1")
    device = torch.device("cuda:1")
    monkeypatch.setattr(_support, "_round_peak_bytes", 0)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda d=None: 12 if d == device else 1)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda d=None: 16 if d == device else 2)
    peaks = iter([22, 18])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda d=None: next(peaks) if d == device else 3)
    monkeypatch.setattr(torch.cuda, "memory_stats", lambda d=None: {"num_alloc_retries": 7 if d == device else 4})
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: SimpleNamespace(total_memory=64 if d == device else 32))
    resets = []
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", resets.append)
    assert _support.memory_active() == 12
    assert _support.memory_cache() == 16
    assert _support.memory_alloc_retries() == 7
    assert _support.memory_device_total() == 64
    _support.reset_memory_peak()
    assert _support.sample_memory_peak() == _support.memory_peak() == 22
    assert resets == [device, device]


def test_samples_overlap_once_and_preserve_unavailable_metrics():
    gpu = dict(fields=["busy", "power"], samples=[[1, 20, None], [2, 60, None], [3, 99, None]])
    assert utilization(gpu, [(1, 3), (2, 3)]) == {"samples": 2, "busy": 40, "power": None}
    assert utilization(gpu, [(4, 5)])["busy"] is None


def test_steady_window_uses_commits_and_excludes_drain():
    data = dict(
        rounds=[
            [kind, r, 10 * r + t] for r in range(3) for kind, t in [("rloo_round_started", 0), ("rloo_round_committed", 9)]
        ],
        updates=[(4, 8), (14, 18), (24, 28)],
        gpu=dict(fields=["busy"], samples=[[8, 90], [11, 15], [15, 60], [19, 10], [25, 80]]),
    )
    stats = analyze(data, dict(warmup_rounds=1, drain_rounds=1, rounds=[1, 2, 3]))
    assert stats["window"]["busy"] == 37.5
    assert stats["collection"]["busy"] == 15
    assert stats["updates"]["busy"] == 60
    data["updates"] = []
    plain = analyze(data, dict(warmup_rounds=1, drain_rounds=1, rounds=[1, 2, 3]))
    assert plain == {"window": stats["window"]}


def test_cpu_utilization_sampler_measures_process_cpu_against_quota():
    wall = [100.0]
    cpu = [10.0]
    sampler = CpuUtilizationSampler(cpu_quota=8.0, process_time=lambda: cpu[0], monotonic=lambda: wall[0])
    # 2.0s wall, 12.0 CPU-seconds used out of 16.0 available -> 75.0%
    wall[0] = 102.0
    cpu[0] = 22.0
    assert sampler.sample() == pytest.approx(75.0)
    # Zero wall elapsed -> None
    assert sampler.sample() is None
    # Clamps at 100.0% if brief burst exceeds quota
    wall[0] = 103.0
    cpu[0] = 35.0
    assert sampler.sample() == pytest.approx(100.0)


def test_cpu_utilization_sampler_caps_container_quota_by_host_cpus(monkeypatch):
    monkeypatch.setattr("autospire.host_workers.container_cpu_quota", lambda: 12.0)
    monkeypatch.setattr("autospire.gpu_telemetry.os.process_cpu_count", lambda: 64)
    wall = [10.0]
    cpu = [0.0]
    sampler = CpuUtilizationSampler(process_time=lambda: cpu[0], monotonic=lambda: wall[0])
    wall[0] = 12.0
    cpu[0] = 12.0
    # 12 CPU-s over 2s * 12 quota CPUs -> 50.0% (not diluted by 64 host CPUs)
    assert sampler.sample() == pytest.approx(50.0)

    monkeypatch.setattr("autospire.host_workers.container_cpu_quota", lambda: None)
    monkeypatch.setattr("autospire.gpu_telemetry.os.process_cpu_count", lambda: 16)
    sampler_no_quota = CpuUtilizationSampler(process_time=lambda: cpu[0], monotonic=lambda: wall[0])
    wall[0] = 14.0
    cpu[0] = 28.0
    # 16 CPU-s over 2s * 16 host CPUs -> 50.0%
    assert sampler_no_quota.sample() == pytest.approx(50.0)


def test_analyze_clips_collection_and_updates_to_commit_window():
    # Round 2 starts at t=7 before warmup round 1 commits at t=9; warmup sample at t=8 (busy=90) must be excluded.
    data = dict(
        rounds=[
            ["rloo_round_started", 0, 0],
            ["rloo_round_committed", 0, 9],
            ["rloo_round_started", 1, 7],
            ["rloo_round_committed", 1, 19],
            ["rloo_round_started", 2, 17],
            ["rloo_round_committed", 2, 29],
        ],
        updates=[(4, 8), (14, 18), (24, 28)],
        gpu=dict(fields=["busy"], samples=[[8, 90], [11, 15], [15, 60], [19, 10], [25, 80]]),
    )
    stats = analyze(data, dict(warmup_rounds=1, drain_rounds=1, rounds=[1, 2, 3]))
    assert stats["window"]["busy"] == 37.5
    assert stats["collection"] == {"samples": 1, "busy": 15}
    assert stats["updates"] == {"samples": 1, "busy": 60}

    # Collection completely before commit window -> empty (samples=0, busy=None); updates clipped at commit bounds.
    early_only = dict(
        rounds=[
            ["rloo_round_started", 0, 0],
            ["rloo_round_committed", 0, 9],
            ["rloo_round_started", 1, 5],
            ["rloo_round_committed", 1, 19],
            ["rloo_round_started", 2, 18],
            ["rloo_round_committed", 2, 29],
        ],
        updates=[(1, 4), (8, 20), (24, 28)],
        gpu=dict(fields=["busy"], samples=[[6, 88], [8, 90], [15, 60], [19, 10]]),
    )
    clipped = analyze(early_only, dict(warmup_rounds=1, drain_rounds=1, rounds=[1, 2, 3]))
    assert clipped["collection"] == {"samples": 0, "busy": None}
    assert clipped["updates"] == {"samples": 1, "busy": 60}


def test_timeline_counts_pure_graph_eager_and_fallback_once_per_batch(monkeypatch: pytest.MonkeyPatch):
    from contextlib import nullcontext

    from autospire.bench import timeline as bench_timeline
    from autospire.torch_model.actor_graph import ActorGraphs

    monkeypatch.setattr(bench_timeline, "perf_counter", lambda: 10.0)
    monkeypatch.setattr(bench_timeline, "default_device", lambda: SimpleNamespace(type="cpu"))

    flight = object()
    graphs = object.__new__(ActorGraphs)
    actor = object.__new__(bench_timeline.RecipeActor)
    monkeypatch.setattr(ActorGraphs, "launch_native", lambda self, *a, **kw: flight)
    monkeypatch.setattr(bench_timeline.RecipeActor, "_sample_native_eager", lambda self, *a, **kw: ([], []))
    monkeypatch.setattr(bench_timeline, "online", SimpleNamespace(train_rloo=lambda: 1))

    # Pure static graph replay: 42 launches then update -> 3 graph_launch spans (40th..42nd) + update.
    with bench_timeline.timeline() as spans:
        for _ in range(42):
            assert graphs.launch_native(None, [], [], None) is flight  # type: ignore[arg-type]
        assert bench_timeline.online.train_rloo() == 1
    assert [s["name"] for s in spans] == ["graph_launch", "graph_launch", "graph_launch", "update"]

    # Graph fallback (launch_native returns None, then eager runs): each batch counts once, opening at batch 40.
    monkeypatch.setattr(ActorGraphs, "launch_native", lambda self, *a, **kw: None)
    with bench_timeline.timeline() as fallback_spans:
        for _ in range(39):
            assert graphs.launch_native(None, [], [], None) is None  # type: ignore[arg-type]
            actor._sample_native_eager(None, 0)
        assert fallback_spans == []
        # 40th batch: failed graph launch must not open window or emit; eager completion opens and emits once.
        assert graphs.launch_native(None, [], [], None) is None  # type: ignore[arg-type]
        assert fallback_spans == []
        actor._sample_native_eager(None, 0)
    assert [s["name"] for s in fallback_spans] == ["sample_finish"]

    # CUDA 20th-batch CUPTI capture also fires on pure static graph replay.
    training = torch.device("cuda:0")
    monkeypatch.setattr(bench_timeline, "default_device", lambda: training)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: SimpleNamespace(device=training))

    class FakeEvent:
        def __init__(self, *, enable_timing: bool):
            assert enable_timing

        def record(self, stream=None) -> None:
            self.stream = stream

        def synchronize(self) -> None:
            pass

        def elapsed_time(self, other: FakeEvent) -> float:
            return 1.0

    ops = [
        SimpleNamespace(
            device_type=torch.autograd.DeviceType.CUDA, device_index=0,
            device_resource_id=7, name="graph_kernel",
            time_range=SimpleNamespace(start=0, elapsed_us=lambda: 50),
        )
    ]
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device=None: None)
    monkeypatch.setattr(torch.profiler, "profile", lambda: nullcontext(SimpleNamespace(events=lambda: ops)))
    monkeypatch.setattr(ActorGraphs, "launch_native", lambda self, *a, **kw: flight)
    with bench_timeline.timeline() as cuda_spans:
        for _ in range(25):
            graphs.launch_native(None, [], [], None)  # type: ignore[arg-type]
    assert [s["operation"] for s in cuda_spans if s["name"] == "cuda_activity"] == ["graph_kernel"]


def test_nsys_sqlite_marks_missing_metrics_and_distinguishes_stream_overlap(tmp_path):
    import sqlite3

    from autospire.bench import cuda_profile

    # Empty SQLite: missing measurements must be None, not 0%.
    empty_db = tmp_path / "empty.sqlite"
    sqlite3.connect(str(empty_db)).close()
    empty = cuda_profile.analyze_nsys_sqlite(empty_db)
    assert empty["window_ms"] is None
    assert empty["gpu_kernel_busy_pct"] is None
    assert empty["gpu_total_busy_pct"] is None
    assert empty["multi_stream_overlap_ms"] == 0.0
    assert empty["multi_stream_parallel_saved_ms"] == 0.0
    empty_md = cuda_profile.format_nsys_markdown(empty)
    assert "Window: **n/a**" in empty_md
    assert "True GPU Kernel Busy: **n/a**" in empty_md
    assert "True GPU Total Busy (Kernel + Memcpy): **n/a**" in empty_md

    # NVTX-only SQLite (no kernel/memcpy tables): window exists, GPU busy % is missing (None).
    nvtx_only_db = tmp_path / "nvtx_only.sqlite"
    conn = sqlite3.connect(str(nvtx_only_db))
    conn.executescript("""
        CREATE TABLE NVTX_EVENTS (start INTEGER, end INTEGER, text TEXT, textId INTEGER);
        INSERT INTO NVTX_EVENTS VALUES (0, 1000000, 'stage', NULL);
    """)
    conn.commit()
    conn.close()
    nvtx_only = cuda_profile.analyze_nsys_sqlite(nvtx_only_db)
    assert nvtx_only["window_ms"] == pytest.approx(1.0)
    assert nvtx_only["gpu_kernel_busy_pct"] is None
    assert nvtx_only["gpu_total_busy_pct"] is None

    # Three streams completely overlapping for 1.0 ms:
    # wall-clock overlap (>=2 streams active) = 1.0 ms; cumulative parallel saved = 2.0 ms.
    three_db = tmp_path / "three_streams.sqlite"
    conn = sqlite3.connect(str(three_db))
    conn.executescript("""
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, demangledName INTEGER, graphId INTEGER, streamId INTEGER);
        INSERT INTO StringIds VALUES (1, 'k');
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
            (0, 1000000, 1, 0, 1),
            (0, 1000000, 1, 0, 2),
            (0, 1000000, 1, 0, 3);
    """)
    conn.commit()
    conn.close()
    three = cuda_profile.analyze_nsys_sqlite(three_db)
    assert three["multi_stream_overlap_ms"] == pytest.approx(1.0)
    assert three["multi_stream_parallel_saved_ms"] == pytest.approx(2.0)
    three_md = cuda_profile.format_nsys_markdown(three)
    assert "Multi-stream overlap (>=2 streams wall time): **1.00 ms**" in three_md
    assert "Cumulative parallel saved: **2.00 ms**" in three_md

    # Three staggered streams: S1 [0..1ms], S2 [0..0.6ms], S3 [0.4..1.0ms] ->
    # wall overlap = 1.0 ms (always >=2 streams), cumulative saved = (1.0 + 0.6 + 0.6) - 1.0 = 1.2 ms.
    staggered_db = tmp_path / "staggered.sqlite"
    conn = sqlite3.connect(str(staggered_db))
    conn.executescript("""
        CREATE TABLE StringIds (id INTEGER PRIMARY KEY, value TEXT);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL (start INTEGER, end INTEGER, demangledName INTEGER, graphId INTEGER, streamId INTEGER);
        INSERT INTO StringIds VALUES (1, 'k');
        INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES
            (0, 1000000, 1, 0, 1),
            (0, 600000, 1, 0, 2),
            (400000, 1000000, 1, 0, 3);
    """)
    conn.commit()
    conn.close()
    staggered = cuda_profile.analyze_nsys_sqlite(staggered_db)
    assert staggered["multi_stream_overlap_ms"] == pytest.approx(1.0)
    assert staggered["multi_stream_parallel_saved_ms"] == pytest.approx(1.2)
