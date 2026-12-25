"""Production runtime GPU and CPU telemetry sampling without kernel profilers."""

from __future__ import annotations

import json
import os
import subprocess
import time
import warnings
from collections import Counter
from contextlib import ExitStack, contextmanager
from pathlib import Path
from statistics import fmean
from threading import Thread
from time import perf_counter
from typing import Any
from uuid import UUID

import torch

from kernels.torch_device import default_device


@contextmanager
def monitor_gpu() -> Any:
    device = default_device()
    if device.type != "cuda":
        raise RuntimeError(f"GPU telemetry requires CUDA training, got {device}")
    # CUDA ordinals can be reordered by CUDA_VISIBLE_DEVICES and need not match nvidia-smi.
    uuid = getattr(torch.cuda.get_device_properties(device), "uuid", None)
    try:
        gpu_id = "GPU-" + str(UUID(str(uuid).removeprefix("GPU-")))
    except ValueError as error:
        raise RuntimeError(f"GPU telemetry cannot identify a physical GPU for {device}") from error
    fields = ["utilization.gpu", "utilization.memory", "power.draw", "memory.used", "clocks.sm"]
    data: list[list[float | None]] = []
    process = subprocess.Popen(
        ["nvidia-smi", "-i", gpu_id, "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits", "-lms", "200"],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None

    def read(stream: Any) -> None:
        for line in stream:
            values = [value.strip() for value in line.split(",")]
            if len(values) == len(fields):
                data.append([perf_counter(), *[float(v) if v.replace(".", "", 1).isdigit() else None for v in values]])

    thread = Thread(target=read, args=(process.stdout,), daemon=True)
    thread.start()
    try:
        yield dict(fields=fields, samples=data)
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=2)
        thread.join(timeout=2)
        process.stdout.close()


def utilization(telemetry: dict[str, Any], windows: list[tuple[float, float]]) -> dict[str, Any]:
    rows = [row for row in telemetry["samples"] if any(a <= row[0] < b for a, b in windows)]
    result: dict[str, Any] = {"samples": len(rows)}
    for index, name in enumerate(telemetry["fields"], 1):
        values = [row[index] for row in rows if row[index] is not None]
        result[name] = fmean(values) if values else None
    return result


class CpuUtilizationSampler:
    """Zero-thread, zero-subprocess process CPU utilization sampler (summed across all threads)."""

    def __init__(
        self,
        *,
        cpu_quota: float | None = None,
        process_time: Any = time.process_time,
        monotonic: Any = time.monotonic,
    ) -> None:
        from autospire.host_workers import container_cpu_quota

        host_cpus = float(os.process_cpu_count() or 1)
        if cpu_quota is not None:
            self._quota_cpus = float(cpu_quota)
        else:
            quota = container_cpu_quota()
            self._quota_cpus = min(host_cpus, quota) if quota is not None and quota > 0.0 else host_cpus
        self._process_time = process_time
        self._monotonic = monotonic
        self._prev: tuple[float, float] = (float(self._monotonic()), float(self._process_time()))

    def sample(self) -> float | None:
        now = float(self._monotonic())
        cpu = float(self._process_time())
        prev_wall, prev_cpu = self._prev
        self._prev = (now, cpu)
        wall_delta = now - prev_wall
        cpu_delta = cpu - prev_cpu
        if wall_delta <= 0.0 or cpu_delta < 0.0 or self._quota_cpus <= 0.0:
            return None
        return max(0.0, min(100.0, 100.0 * cpu_delta / (wall_delta * self._quota_cpus)))


@contextmanager
def training_gpu(path: Path) -> Any:
    """Consume each sample once, keeping running totals for long training sessions."""
    setting = os.getenv("AUTOSPIRE_GPU_TELEMETRY")
    automatic = setting is None and default_device().type == "cuda"
    if setting != "1" and not automatic:
        yield None
        return
    totals: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    count = 0
    with ExitStack() as stack:
        # Only monitor startup is optional. Never catch errors from the training body.
        try:
            telemetry = stack.enter_context(monitor_gpu())
        except (OSError, RuntimeError) as error:
            if not automatic:
                raise
            warnings.warn(f"GPU telemetry unavailable: {error}", RuntimeWarning, stacklevel=2)
            yield None
            return

        def snapshot() -> dict[str, Any]:
            nonlocal count
            samples = telemetry["samples"]
            # A reader thread may append between the copy and deletion.
            rows = samples[:]
            del samples[:len(rows)]
            count += len(rows)
            result: dict[str, Any] = {"samples": len(rows)}
            for index, name in enumerate(telemetry["fields"], 1):
                values = [row[index] for row in rows if row[index] is not None]
                totals[name] += sum(values)
                counts[name] += len(values)
                result[name] = fmean(values) if values else None
            return result

        try:
            yield snapshot
        finally:
            stack.close()
            snapshot()
            if count:
                window = {name: totals[name] / n if n else None for name, n in counts.items()}
                (path / "gpu-summary.json").write_text(json.dumps({"window": {"samples": count, **window}}) + "\n")
        if not count:
            if not automatic:
                raise RuntimeError("No GPU telemetry collected")
            warnings.warn("No GPU telemetry collected", RuntimeWarning, stacklevel=2)
