"""Timestamp online work and sample NVIDIA telemetry without a kernel profiler."""

import sys
from contextlib import nullcontext
from pathlib import Path

from autospire import benchmark
from autospire.bench_gpu import GpuTelemetryRecorder, monitor_gpu, save_gpu_summary


def run() -> None:
    if (len(sys.argv) < 3 or sys.argv[1] not in {"online", "learner"}
            or {"--timeline", "--profile-update"}.intersection(sys.argv)):
        raise SystemExit("usage: bench_gpu.py {online|learner} OUTPUT [options] (no profiler or timeline)")
    path = Path(sys.argv[2])
    recorder = GpuTelemetryRecorder()
    with nullcontext() if {"--help", "-h"}.intersection(sys.argv) else monitor_gpu() as gpu:
        if sys.argv[1] == "learner":
            import runpy

            del sys.argv[1]
            runpy.run_path(str(Path(__file__).with_name("bench_learner.py")), run_name="__main__")
        else:
            benchmark.main(emit=recorder.on_event, diagnostics=recorder.diagnostics())
    if gpu is not None:
        save_gpu_summary(path, recorder.snapshot(gpu))


if __name__ == "__main__":
    run()
