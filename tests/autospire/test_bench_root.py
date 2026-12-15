from pathlib import Path
from runpy import run_path

import pytest

pytestmark = pytest.mark.slow

activities = run_path(str(Path(__file__).resolve().parents[2] / "scripts/bench_root.py"))["activities"]


def span(name, start, duration, category="", correlation=0, tid=1):
    return dict(ph="X", name=name, ts=start, dur=duration, cat=category, tid=tid,
                args={"correlation": correlation})


def test_delayed_kernels_follow_issuing_thread_and_union_overlaps():
    result = activities([
        span("root3/embedding", 0, 10),
        span("root3/backbone", 10, 20),
        span("cudaLaunchKernel", 2, 1, "cuda_runtime", 7),
        span("cudaLaunchKernel", 4, 1, "cuda_runtime", 8, tid=2),
        span("cudaStreamSynchronize", 10, 6, "cuda_runtime", 9),
        span("other", 25, 3, "kernel", 8),
        span("later", 16, 6, "kernel", 7),
        span("early", 15, 4, "kernel", 7),
    ])
    stages = result["stages"]
    assert stages["embedding"]["kernels"] == 2
    assert stages["embedding"]["under_5us"] == 1
    assert stages["backbone"]["sync_us"] == 6
    assert stages["unmatched"]["device_us"] == 3
    assert result["covered_us"] == 10
    assert result["span_us"] == 13


def test_missing_device_trace_has_no_span():
    result = activities([span("root3/actions", 0, 5)])
    assert result["span_us"] is None
    assert result["covered_us"] == 0


def test_root_uploads_exclude_device_copies_and_readback():
    result = activities([
        span("root3/history", 0, 10),
        span("cudaMemcpyAsync", 1, 1, "cuda_runtime", 1),
        span("cudaMemcpyAsync", 3, 1, "cuda_runtime", 2),
        span("cudaMemcpyAsync", 5, 1, "cuda_runtime", 3),
        span("Memcpy HtoD (Pinned -> Device)", 11, 1, "gpu_memcpy", 1),
        span("Memcpy DtoD", 12, 1, "gpu_memcpy", 2),
        span("Memcpy DtoH", 13, 1, "gpu_memcpy", 3),
    ])
    history = result["stages"]["history"]
    assert history["copies"] == 3
    assert history["h2d"] == history["d2h"] == 1
