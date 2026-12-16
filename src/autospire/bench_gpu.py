"""Analyze timestamped GPU samples and collect NVIDIA telemetry without a kernel profiler."""

from __future__ import annotations

import json
import os
import subprocess
from collections import Counter
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from statistics import fmean
from threading import Thread
from time import perf_counter
from typing import Any
from unittest.mock import patch

import torch

from autospire.torch_model.layers import _CudaGraphCache
from autospire.training import online
from kernels.torch_device import pinned_slabs


@contextmanager
def monitor_gpu() -> Any:
    fields = ["utilization.gpu", "utilization.memory", "power.draw", "memory.used", "clocks.sm"]
    data: list[list[float | None]] = []
    process = subprocess.Popen(
        ["nvidia-smi", "-i", "0", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits", "-lms", "200"],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None

    def read(stream: Any) -> None:
        for line in stream:
            values = [value.strip() for value in line.split(",")]
            if len(values) == len(fields):
                data.append([perf_counter(), *[float(v) if v.replace(".", "", 1).isdigit() else None for v in values]])

    thread = Thread(target=read, args=(process.stdout,))
    thread.start()
    try:
        yield dict(fields=fields, samples=data)
    finally:
        process.terminate()
        process.wait()
        thread.join()
        process.stdout.close()


class GpuTelemetryRecorder:
    """Record round timestamps, RSS/pinned-slab snapshots, and optional update/graph diagnostics."""

    def __init__(self) -> None:
        self.updates: list[list[float]] = []
        self.rounds: list[list[Any]] = []
        self.keys: list[tuple[Any, Any]] = []
        self.batches: list[int] = []
        self.memory: list[dict[str, Any]] = []
        self._streaming_update_start: float | None = None

    def diagnostics(self) -> AbstractContextManager[None]:
        step = online.train_rloo
        acc_cls = online.StreamingRLOOAccumulator
        acc_begin = acc_cls.begin_round
        acc_microbatch = acc_cls.accumulate_microbatch
        acc_finalize = acc_cls.finalize_round
        acc_abort = acc_cls.abort_round
        graph = _CudaGraphCache.get

        def observe(cache: Any, key: Any) -> Any:
            self.keys.append((key[0], key[1]))
            return graph(cache, key)

        def update(*args: Any, **kwargs: Any) -> Any:
            start = perf_counter()
            result = step(*args, **kwargs)
            self.updates.append([start, perf_counter()])
            return result

        def wrapped_begin(acc_self: Any, *args: Any, **kwargs: Any) -> Any:
            self._streaming_update_start = None
            return acc_begin(acc_self, *args, **kwargs)

        def wrapped_microbatch(acc_self: Any, *args: Any, **kwargs: Any) -> Any:
            if self._streaming_update_start is None:
                self._streaming_update_start = perf_counter()
            return acc_microbatch(acc_self, *args, **kwargs)

        def wrapped_finalize(acc_self: Any, *args: Any, **kwargs: Any) -> Any:
            start = perf_counter() if self._streaming_update_start is None else self._streaming_update_start
            self._streaming_update_start = None
            result = acc_finalize(acc_self, *args, **kwargs)
            self.updates.append([start, perf_counter()])
            return result

        def wrapped_abort(acc_self: Any, *args: Any, **kwargs: Any) -> Any:
            self._streaming_update_start = None
            return acc_abort(acc_self, *args, **kwargs)

        @contextmanager
        def _ctx() -> Any:
            with (
                patch.object(online, "train_rloo", update),
                patch.object(acc_cls, "begin_round", wrapped_begin),
                patch.object(acc_cls, "accumulate_microbatch", wrapped_microbatch),
                patch.object(acc_cls, "finalize_round", wrapped_finalize),
                patch.object(acc_cls, "abort_round", wrapped_abort),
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
        result = analyze(data, json.loads((path / "benchmark.json").read_bytes()))
    else:
        result = {}
        for trial in sorted(path.glob("trial-*.json")):
            row = json.loads(trial.read_bytes())
            result[trial.stem] = utilization(gpu, [(row["start"], row["end"])])
    if not gpu["samples"]:
        raise RuntimeError("No GPU telemetry collected")
    (path / "gpu.json").write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    (path / "gpu-summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return result


def utilization(telemetry: dict[str, Any], windows: list[tuple[float, float]]) -> dict[str, Any]:
    rows = [row for row in telemetry["samples"] if any(a <= row[0] < b for a, b in windows)]
    result: dict[str, Any] = {"samples": len(rows)}
    for index, name in enumerate(telemetry["fields"], 1):
        values = [row[index] for row in rows if row[index] is not None]
        result[name] = fmean(values) if values else None
    return result


def coverage(data: dict[str, Any], warmup: int, drain: int, capacity: int = 32) -> dict[str, Any]:
    """Counterfactual cache coverage only. Scheduling and admission costs are not simulated."""
    offsets = [*data["batches"], len(data["keys"])]
    keys = [(size, tiles, (), False, 0) for size, tiles in data["keys"]]
    prefix = keys[: offsets[warmup]]
    measured = keys[offsets[warmup] : offsets[len(data["batches"]) - drain]]
    result = {}
    for name, history in (("first", keys[: offsets[1]]), ("longer", prefix)):
        cache = _CudaGraphCache(max_entries=capacity)
        cache.begin_warmup()
        for key in history:
            if cache.get(key) is None and cache.admit(key):
                cache.put(key, True)
        cache.seal()
        result[name] = dict(entries=len(cache), captures=cache.captures, hits=sum(cache.get(k) is not None for k in measured))
    hot = dict(Counter(prefix).most_common(capacity))
    result["frequent"] = dict(entries=len(hot), hits=sum(k in hot for k in measured))
    result["queries"] = len(measured)
    return result


def analyze(data: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """Steady wall interval is bounded by commits. Incoming capture may start before this interval."""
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
    out["updates"] = utilization(data["gpu"], updates)
    if result["configuration"]["max_policy_lag"] == 0:
        starts = [t for kind, _, t in data["rounds"] if kind == "rloo_round_started"]
        out["collection"] = utilization(data["gpu"], [(t, a) for t, (a, _) in zip(starts[warmup:stop], updates, strict=True)])
    elif warmup:
        out["coverage"] = coverage(data, warmup, drain)
    return out


@contextmanager
def training_gpu(path: Path) -> Any:
    """Consume each sample once, keeping running totals for long training sessions."""
    totals: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    count = 0
    with monitor_gpu() as telemetry:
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
            snapshot()
            window = {name: totals[name] / n if n else None for name, n in counts.items()}
            (path / "gpu-summary.json").write_text(json.dumps({"window": {"samples": count, **window}}) + "\n")
