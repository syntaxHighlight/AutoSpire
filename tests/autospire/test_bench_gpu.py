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


def test_cpu_utilization_sampler_reads_proc_stat_deltas(tmp_path):
    stat = tmp_path / "stat"
    stat.write_text("cpu  100 0 50 800 50 0 0 0 0 0\ncpu0 100 0 50 800 50 0 0 0 0 0\n")
    sampler = CpuUtilizationSampler(stat)
    # Delta: total = +200 (150 busy + 50 idle/iowait) -> 75.0%
    stat.write_text("cpu  200 0 100 840 60 0 0 0 0 0\n")
    assert sampler.sample() == pytest.approx(75.0)
    # No change -> None
    assert sampler.sample() is None
    # Missing file -> None
    missing = CpuUtilizationSampler(tmp_path / "missing")
    assert missing.sample() is None


def test_cpu_utilization_sampler_prefers_cgroup_v2(tmp_path, monkeypatch):
    cg_stat = tmp_path / "cpu.stat"
    cg_stat.write_text("usage_usec 10000000\nuser_usec 8000000\n")
    now = [100.0]
    monkeypatch.setattr("autospire.gpu_telemetry.time.monotonic", lambda: now[0])
    sampler = CpuUtilizationSampler(cgroup_v2_stat=cg_stat, cgroup_v1_usage=tmp_path / "missing", cpu_quota=25.0)
    # 2.0s elapsed, 25.0 CPU-seconds used out of 50.0 available -> 50.0%
    now[0] = 102.0
    cg_stat.write_text("usage_usec 35000000\n")
    assert sampler.sample() == pytest.approx(50.0)


def test_cpu_utilization_sampler_falls_back_to_proc_stat_when_cgroup_escapes_mount(tmp_path):
    cg_stat = tmp_path / "cpu.stat"
    cg_stat.write_text("usage_usec 1000\n")
    proc_cg = tmp_path / "cgroup"
    proc_cg.write_text("0::/../../jupyter-children\n")
    stat = tmp_path / "stat"
    stat.write_text("cpu  100 0 50 800 50 0 0 0 0 0\n")
    sampler = CpuUtilizationSampler(
        stat,
        cgroup_v2_stat=cg_stat,
        cgroup_v1_usage=tmp_path / "missing",
        proc_self_cgroup=proc_cg,
    )
    stat.write_text("cpu  150 0 100 840 60 0 0 0 0 0\n")
    # Delta: +100 busy, +50 idle -> 66.67%
    assert sampler.sample() == pytest.approx(200.0 / 3.0)
