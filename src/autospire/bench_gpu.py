"""Analyze timestamped GPU samples and the observed graph-key order offline."""

from collections import Counter
from statistics import fmean
from typing import Any

from autospire.torch_model.layers import _CudaGraphCache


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
