"""Benchmark-only GPU telemetry recording, CUDA-graph coverage, and window analysis."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, contextmanager
from functools import wraps
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import torch

from autospire.gpu_telemetry import utilization
from autospire.torch_model.actor_graph import _CudaGraphCache
from autospire.training import online
from kernels.torch_device import pinned_slabs

if TYPE_CHECKING:
    from autospire.bench.profiling import ProfilerHooks


class GpuTelemetryRecorder:
    """Record round timestamps, RSS/pinned-slab snapshots, and optional update/graph diagnostics."""

    def __init__(self) -> None:
        self.updates: list[list[float]] = []
        self.rounds: list[list[Any]] = []
        self.keys: list[tuple[Any, Any]] = []
        self.batches: list[int] = []
        self.memory: list[dict[str, Any]] = []

    def diagnostics(self, *, hooks: ProfilerHooks | None = None) -> AbstractContextManager[None]:
        from autospire.bench.profiling import ProfilerHooks

        graph = _CudaGraphCache.get

        def observe(cache: Any, key: Any) -> Any:
            self.keys.append((key[0], key[1]))
            return graph(cache, key)

        def wrap_update(step: Callable[..., Any]) -> Callable[..., Any]:
            @wraps(step)
            def update(*args: Any, **kwargs: Any) -> Any:
                start = perf_counter()
                result = step(*args, **kwargs)
                self.updates.append([start, perf_counter()])
                return result

            return update

        @contextmanager
        def _ctx() -> Any:
            if hooks is not None:
                hooks.add_update_wrapper(wrap_update)
                with patch.object(_CudaGraphCache, "get", observe):
                    yield
                return
            standalone = ProfilerHooks()
            standalone.add_update_wrapper(wrap_update)
            with (
                standalone.patch_train_rloo(online),
                patch.object(_CudaGraphCache, "get", observe),
            ):
                yield

        return _ctx()

    def on_event(self, row: Any) -> None:
        if not isinstance(row, dict):
            return
        kind = row.get("type")
        if kind in ("rloo_round_started", "rloo_round_committed"):
            self.rounds.append([kind, row["round"], perf_counter()])
        if kind == "rloo_round_started":
            self.batches.append(len(self.keys))
        elif kind == "rloo_round_committed":
            statm = Path("/proc/self/statm")
            if statm.is_file():
                resident = int(statm.read_text().split()[1])
                rss_mib: float | None = resident * os.sysconf("SC_PAGE_SIZE") / 2**20
            else:
                rss_mib = None
            host_alloc = (
                torch.cuda.memory.host_memory_stats()["num_host_alloc"] if torch.cuda.is_available() else 0
            )
            self.memory.append(dict(
                round=row["round"], rss_mib=rss_mib,
                pinned_slabs=pinned_slabs.stats(), num_host_alloc=host_alloc,
            ))

    def snapshot(self, gpu: dict[str, Any]) -> dict[str, Any]:
        return dict(
            gpu=gpu, updates=self.updates, rounds=self.rounds,
            keys=self.keys, batches=self.batches, memory=self.memory,
        )


def save_gpu_summary(path: Path, data: dict[str, Any]) -> dict[str, Any]:
    gpu = data["gpu"]
    if data["rounds"]:
        benchmark = json.loads((path / "benchmark.json").read_bytes())
        result = analyze(data, benchmark)
        result["measurement"] = {k: benchmark[k] for k in ("warmup_rounds", "measured_rounds", "drain_rounds")}
    else:
        result = {}
    if not gpu["samples"]:
        raise RuntimeError("No GPU telemetry collected")
    (path / "gpu.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    (path / "gpu-summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return result


def _clip_windows(windows: Sequence[tuple[float, float]], low: float, high: float) -> list[tuple[float, float]]:
    clipped: list[tuple[float, float]] = []
    for a, b in windows:
        lo = max(a, low)
        hi = min(b, high)
        if lo < hi:
            clipped.append((lo, hi))
    return clipped


def analyze(data: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Measure collection and updates inside the steady window bounded by commits."""
    warmup = result["warmup_rounds"]
    drain = result["drain_rounds"]
    stop = len(result["rounds"]) - drain
    commits = [t for kind, _, t in data["rounds"] if kind == "rloo_round_committed"]
    start = commits[warmup - 1] if warmup else data["rounds"][0][2]
    end = commits[stop - 1]
    out = {"window": utilization(data["gpu"], [(start, end)])}
    if not data["updates"]:
        return out
    updates = data["updates"][warmup:stop]
    out["updates"] = utilization(data["gpu"], _clip_windows([(a, b) for a, b in updates], start, end))
    starts = [t for kind, _, t in data["rounds"] if kind == "rloo_round_started"]
    collection_windows = _clip_windows(
        [(t, a) for t, (a, _) in zip(starts[warmup:stop], updates, strict=True)],
        start,
        end,
    )
    out["collection"] = utilization(data["gpu"], collection_windows)
    return out
