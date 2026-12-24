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
    """Zero-thread, zero-subprocess CPU utilization sampler (prefers container cgroup v2/v1, falls back to /proc/stat)."""

    def __init__(
        self,
        proc_stat: Path | None = None,
        *,
        cgroup_v2_stat: Path = Path("/sys/fs/cgroup/cpu.stat"),
        cgroup_v1_usage: Path = Path("/sys/fs/cgroup/cpu/cpuacct.usage"),
        proc_self_cgroup: Path | None = None,
        cpu_quota: float | None = None,
    ) -> None:
        from autospire.host_workers import container_cpu_quota

        self._mode = "proc"
        self._path = proc_stat if proc_stat is not None else Path("/proc/stat")
        self._quota_cpus = float(cpu_quota) if cpu_quota is not None else (
            container_cpu_quota() or float(os.process_cpu_count() or 1)
        )
        self._prev_cg: tuple[float, float] | None = None
        self._prev: tuple[int, int] | None = None

        if proc_stat is None or proc_self_cgroup is not None:
            cg_file = proc_self_cgroup if proc_self_cgroup is not None else (
                Path("/proc/self/cgroup") if cgroup_v2_stat == Path("/sys/fs/cgroup/cpu.stat") else None
            )
            resolved_v2 = self._resolve_cgroup_v2_path(cgroup_v2_stat, cg_file)
            if resolved_v2 is not None:
                v2_usage = self._read_cgroup_v2(resolved_v2)
                if v2_usage is not None:
                    self._mode = "cgroup_v2"
                    self._path = resolved_v2
                    self._prev_cg = (time.monotonic(), v2_usage)
                    return
            resolved_v1 = self._resolve_cgroup_v1_path(cgroup_v1_usage, cg_file)
            if resolved_v1 is not None:
                v1_usage = self._read_cgroup_v1(resolved_v1)
                if v1_usage is not None:
                    self._mode = "cgroup_v1"
                    self._path = resolved_v1
                    self._prev_cg = (time.monotonic(), v1_usage)
                    return
        self._prev = self._read_totals()

    @staticmethod
    def _resolve_cgroup_v2_path(default_stat: Path, proc_self_cgroup: Path | None) -> Path | None:
        if proc_self_cgroup is None:
            return default_stat
        try:
            lines = proc_self_cgroup.read_text(encoding="ascii").splitlines()
        except OSError:
            return default_stat
        for line in lines:
            parts = line.split(":", 2)
            if len(parts) == 3 and parts[0] == "0" and parts[1] == "":
                rel = parts[2].strip()
                if ".." in rel.split("/"):
                    # Process lives outside /sys/fs/cgroup mount root (e.g. Colab jupyter-children).
                    return None
                sub = rel.lstrip("/")
                if sub:
                    candidate = default_stat.parent / sub / default_stat.name
                    if candidate.is_file():
                        return candidate
                return default_stat
        return default_stat

    @staticmethod
    def _resolve_cgroup_v1_path(default_usage: Path, proc_self_cgroup: Path | None) -> Path | None:
        if proc_self_cgroup is None:
            return default_usage
        try:
            lines = proc_self_cgroup.read_text(encoding="ascii").splitlines()
        except OSError:
            return default_usage
        for line in lines:
            parts = line.split(":", 2)
            if len(parts) == 3 and "cpuacct" in parts[1].split(","):
                rel = parts[2].strip()
                if ".." in rel.split("/"):
                    return None
                sub = rel.lstrip("/")
                if sub:
                    candidate = default_usage.parent / sub / default_usage.name
                    if candidate.is_file():
                        return candidate
                return default_usage
        return default_usage

    @staticmethod
    def _read_cgroup_v2(path: Path) -> float | None:
        try:
            for line in path.read_text(encoding="ascii").splitlines():
                if line.startswith("usage_usec "):
                    return int(line.split()[1]) / 1_000_000.0
        except (OSError, ValueError, IndexError):
            pass
        return None

    @staticmethod
    def _read_cgroup_v1(path: Path) -> float | None:
        try:
            return int(path.read_text(encoding="ascii").strip()) / 1_000_000_000.0
        except (OSError, ValueError):
            return None

    def _read_totals(self) -> tuple[int, int] | None:
        try:
            with self._path.open("r", encoding="ascii") as handle:
                line = handle.readline()
        except OSError:
            return None
        parts = line.split()
        if len(parts) < 5 or parts[0] != "cpu":
            return None
        values = [int(token) for token in parts[1:]]
        idle = values[3] + (values[4] if len(values) > 4 else 0)
        return sum(values), idle

    def sample(self) -> float | None:
        if self._mode in ("cgroup_v2", "cgroup_v1"):
            usage = self._read_cgroup_v2(self._path) if self._mode == "cgroup_v2" else self._read_cgroup_v1(self._path)
            if usage is None:
                return None
            now = time.monotonic()
            prev = self._prev_cg
            self._prev_cg = (now, usage)
            if prev is None:
                return None
            wall_delta = now - prev[0]
            if wall_delta <= 0.0 or self._quota_cpus <= 0.0:
                return None
            usage_delta = usage - prev[1]
            if usage_delta < 0.0:
                return None
            return max(0.0, min(100.0, 100.0 * usage_delta / (wall_delta * self._quota_cpus)))

        current = self._read_totals()
        if current is None:
            return None
        prev = self._prev
        self._prev = current
        if prev is None:
            return None
        total_delta = current[0] - prev[0]
        if total_delta <= 0:
            return None
        idle_delta = current[1] - prev[1]
        busy = max(0.0, min(1.0, 1.0 - idle_delta / total_delta))
        return 100.0 * busy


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
