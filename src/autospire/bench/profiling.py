"""Opt-in NVTX instrumentation, CUDA profiler capture windows, and memory snapshots."""

from __future__ import annotations

import json
import pickle
import sys
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from functools import wraps
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch

import torch

from autospire.engine.rollout import NativeRollout
from autospire.rollouts import native_round
from autospire.torch_model.actor_graph import ActorGraphs
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.recipe_runtime import RecipeActor
from autospire.torch_model.sampling_policy import SamplingPolicy
from autospire.training import online, rloo
from autospire.training.optimizing import MoonlightOptimizer
from kernels.torch_device import default_device

type ProfileRangeMode = Literal["round", "capture", "update"]
type UpdateWrapper = Callable[[Callable[..., Any]], Callable[..., Any]]


class ProfilerHooks:
    """Compose opt-in benchmark update wrappers into one hook instead of nested train_rloo patches."""

    def __init__(self) -> None:
        self._update_wrappers: list[UpdateWrapper] = []

    def add_update_wrapper(self, wrapper: UpdateWrapper) -> None:
        self._update_wrappers.append(wrapper)

    @property
    def has_update_hooks(self) -> bool:
        return bool(self._update_wrappers)

    def wrap_update(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        wrapped = fn
        for wrapper in self._update_wrappers:
            wrapped = wrapper(wrapped)
        return wrapped

    @contextmanager
    def patch_train_rloo(self, target_module: Any = online) -> Generator[None]:
        if not self._update_wrappers:
            yield
            return
        base = target_module.train_rloo
        wrapped = self.wrap_update(base)
        with patch.object(target_module, "train_rloo", wrapped):
            yield


def nth_update_wrapper(target: int, capture: Callable[[Callable[..., Any]], Any]) -> UpdateWrapper:
    """Build an update wrapper that runs `capture` only around the `target`-th update call."""

    def wrap(train: Callable[..., Any]) -> Callable[..., Any]:
        index = 0

        @wraps(train)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            nonlocal index
            index += 1
            if index != target:
                return train(*args, **kwargs)
            return capture(lambda: train(*args, **kwargs))

        return wrapped

    return wrap

_NVTX_TARGETS: tuple[tuple[Any, str, str], ...] = (
    (RecipeActor, "drive_native_rollout", "actor/drive_native"),
    (RecipeActor, "_launch_native_static", "actor/launch_static"),
    (RecipeActor, "_sample_native_eager", "actor/sample_eager"),
    (ActorGraphs, "prepare_native_batch", "actor/prepare_native"),
    (ActorGraphs, "launch_native", "actor/graph_launch_native"),
    (ActorGraphs, "finish_native", "actor/graph_finish_native"),
    (NativeRollout, "take_batch", "rollout/take_batch"),
    (NativeRollout, "submit_batch", "rollout/submit_batch"),
    (native_round, "materialize_completed_slot", "rollout/materialize"),
    (online, "_round_objectives", "round/objectives"),
    (online, "train_rloo", "learner/train_rloo"),
    (rloo, "_prepare", "learner/prepare"),
    (rloo, "_plan_recipe_minibatches", "learner/plan"),
    (rloo, "_compute_round_credit", "learner/round_credit"),
    (rloo, "_differentiate_device_batch", "learner/joint_microbatch"),
    (rloo, "commit_gradient_step", "learner/publish"),
    (RecipePolicy, "publish_compute_weights", "model/publish_weights"),
    (RecipePolicy, "prepare_training_batch", "model/prepare_training_batch"),
    (SamplingPolicy, "proximal_batch_log_probs", "model/proximal_forward"),
    (RecipePolicy, "training_batch_losses", "model/joint_forward"),
    (RecipePolicy, "training_critic_values", "model/critic_values"),
    (MoonlightOptimizer, "step", "learner/optimizer_step"),
)


def _cuda_active() -> bool:
    return default_device().type == "cuda" and torch.cuda.is_available()


def _nvtx_push(name: str) -> None:
    torch.cuda.nvtx.range_push(name)


def _nvtx_pop() -> None:
    torch.cuda.nvtx.range_pop()


def _cuda_sync() -> None:
    if _cuda_active():
        torch.cuda.synchronize()


def _cuda_profiler_start() -> None:
    if not _cuda_active():
        return
    cudart = torch.cuda.cudart()
    if cudart is not None:
        cudart.cudaProfilerStart()


def _cuda_profiler_stop() -> None:
    if not _cuda_active():
        return
    cudart = torch.cuda.cudart()
    if cudart is not None:
        cudart.cudaProfilerStop()


@contextmanager
def nvtx_instrument(*, enabled: bool = True) -> Generator[None]:
    """Patch Actor, Learner, Model, and Optimizer boundaries with balanced NVTX ranges."""
    if not enabled or not _cuda_active():
        yield
        return

    def wrap(fn: Callable[..., Any], label: str) -> Callable[..., Any]:
        @wraps(fn)
        def traced(*args: Any, **kwargs: Any) -> Any:
            _nvtx_push(label)
            try:
                return fn(*args, **kwargs)
            finally:
                _nvtx_pop()

        return traced

    with ExitStack() as stack:
        for owner, method, label in _NVTX_TARGETS:
            stack.enter_context(patch.object(owner, method, wrap(getattr(owner, method), label)))
        yield


class CudaProfileWindow:
    """Bracket one or more steady-state rounds, captures, or updates with cudaProfilerStart/Stop."""

    def __init__(self, mode: ProfileRangeMode, target_round: int, *, end_round: int | None = None) -> None:
        if target_round < 1:
            raise ValueError("target_round must be >= 1")
        resolved_end = target_round if end_round is None else end_round
        if resolved_end < target_round:
            raise ValueError("end_round must be >= target_round")
        self.mode = mode
        self.target_round = target_round
        self.end_round = resolved_end
        self._active = False
        self._done = False
        self._current_round: int | None = None

    def _start(self) -> None:
        if self._active or self._done:
            return
        _cuda_sync()
        _cuda_profiler_start()
        self._active = True

    def _stop(self) -> None:
        if not self._active:
            return
        try:
            _cuda_sync()
            _cuda_profiler_stop()
        finally:
            self._active = False
            self._done = True

    def on_event(self, row: Any) -> None:
        if not isinstance(row, dict):
            return
        kind = row.get("type")
        round_index = row.get("round")
        if self.mode == "update":
            if kind == "rloo_update_started" and isinstance(round_index, int):
                self._current_round = round_index
            return
        if kind == "rloo_round_started" and round_index == self.target_round:
            self._start()
        elif round_index == self.end_round and (
            (self.mode == "capture" and kind == "rloo_update_started")
            or (self.mode == "round" and kind == "rloo_round_committed")
        ):
            self._stop()

    def _update_wrapper(self) -> UpdateWrapper:
        def wrap(train: Callable[..., Any]) -> Callable[..., Any]:
            index = 0

            @wraps(train)
            def wrapped(*args: Any, **kwargs: Any) -> Any:
                nonlocal index
                index += 1
                current = self._current_round if self._current_round is not None else index
                if current == self.target_round:
                    self._start()
                try:
                    return train(*args, **kwargs)
                finally:
                    if current == self.end_round:
                        self._stop()

            return wrapped

        return wrap

    @contextmanager
    def context(self, *, hooks: ProfilerHooks | None = None) -> Generator[None]:
        if self.mode != "update":
            try:
                yield
            finally:
                self._stop()
            return

        wrapper = self._update_wrapper()
        if hooks is not None:
            hooks.add_update_wrapper(wrapper)
            try:
                yield
            finally:
                self._stop()
            return

        standalone = ProfilerHooks()
        standalone.add_update_wrapper(wrapper)
        with standalone.patch_train_rloo(online):
            try:
                yield
            finally:
                self._stop()


def _frame_label(frames: list[dict[str, Any]] | None) -> str:
    if not frames:
        return "<unknown>"
    for frame in frames:
        filename = str(frame.get("filename", ""))
        if "autospire" in filename or "kernels" in filename:
            return f"{Path(filename).name}:{frame.get('line', 0)}:{frame.get('name', '?')}"
    top = frames[0]
    return f"{Path(str(top.get('filename', '?'))).name}:{top.get('line', 0)}:{top.get('name', '?')}"


def summarize_memory_snapshot(snapshot: dict[str, Any] | Path) -> dict[str, Any]:
    """Summarize peak allocated/reserved VRAM, fragmentation, and top live allocations at peak."""
    if isinstance(snapshot, Path):
        with snapshot.open("rb") as stream:
            data: dict[str, Any] = pickle.load(stream)  # noqa: S301
    else:
        data = snapshot

    segments = data.get("segments") or []
    end_reserved = sum(int(seg.get("total_size", 0)) for seg in segments)
    end_allocated = sum(int(seg.get("allocated_size", 0)) for seg in segments)

    traces = data.get("device_traces") or []
    peak_allocated = end_allocated
    peak_reserved = end_reserved
    top_at_peak: list[dict[str, Any]] = []

    best_trace = max(traces, key=len, default=[]) if traces else []
    if best_trace:
        alloc_delta = 0
        min_alloc_delta = 0
        max_alloc_delta = 0
        res_delta = 0
        min_res_delta = 0
        max_res_delta = 0
        peak_idx = -1
        for idx, event in enumerate(best_trace):
            action = event.get("action")
            size = int(event.get("size", 0))
            if action == "alloc":
                alloc_delta += size
                if alloc_delta > max_alloc_delta:
                    max_alloc_delta = alloc_delta
                    peak_idx = idx
            elif action == "free_completed":
                alloc_delta -= size
                if alloc_delta < min_alloc_delta:
                    min_alloc_delta = alloc_delta
            elif action == "segment_alloc":
                res_delta += size
                if res_delta > max_res_delta:
                    max_res_delta = res_delta
            elif action == "segment_free":
                res_delta -= size
                if res_delta < min_res_delta:
                    min_res_delta = res_delta

        init_alloc = max(0, end_allocated - alloc_delta, -min_alloc_delta)
        init_res = max(0, end_reserved - res_delta, -min_res_delta)
        peak_allocated = max(peak_allocated, init_alloc + max_alloc_delta)
        peak_reserved = max(peak_reserved, init_res + max_res_delta)

        if peak_idx >= 0:
            live: dict[int, tuple[int, str]] = {}
            for event in best_trace[: peak_idx + 1]:
                action = event.get("action")
                addr = int(event.get("addr", 0))
                if action == "alloc":
                    live[addr] = (int(event.get("size", 0)), _frame_label(event.get("frames")))
                elif action == "free_completed":
                    live.pop(addr, None)
            by_frame: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            for size, label in live.values():
                entry = by_frame[label]
                entry[0] += size
                entry[1] += 1
            ranked = sorted(by_frame.items(), key=lambda kv: kv[1][0], reverse=True)[:20]
            top_at_peak = [
                {"frame": label, "bytes": total, "mib": round(total / 2**20, 2), "count": count}
                for label, (total, count) in ranked
            ]

    frag = (1.0 - peak_allocated / peak_reserved) if peak_reserved > 0 else 0.0
    return {
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "peak_allocated_mib": round(peak_allocated / 2**20, 2),
        "peak_reserved_mib": round(peak_reserved / 2**20, 2),
        "end_allocated_bytes": end_allocated,
        "end_reserved_bytes": end_reserved,
        "segment_count": len(segments),
        "fragmentation_ratio": round(max(0.0, frag), 4),
        "top_allocations_at_peak": top_at_peak,
    }


@contextmanager
def _on_nth_update(
    target: int,
    wrapper: Callable[[Callable[..., Any]], Any],
    *,
    hooks: ProfilerHooks | None = None,
) -> Generator[None]:
    """Wrap only the `target`-th update call via `hooks` or a standalone `online.train_rloo` patch."""
    update_wrapper = nth_update_wrapper(target, wrapper)
    if hooks is not None:
        hooks.add_update_wrapper(update_wrapper)
        yield
        return
    standalone = ProfilerHooks()
    standalone.add_update_wrapper(update_wrapper)
    with standalone.patch_train_rloo(online):
        yield


@contextmanager
def memory_snapshot_update(
    root: Path,
    target: int,
    *,
    hooks: ProfilerHooks | None = None,
) -> Generator[None]:
    """Record CUDA allocator history during the target warmup update and dump a snapshot."""
    if not _cuda_active():
        yield
        return

    def capture(run: Callable[..., Any]) -> Any:
        torch.cuda.memory._record_memory_history(max_entries=100_000)
        try:
            result = run()
            snapshot_path = root / "memory_snapshot.pickle"
            torch.cuda.memory._dump_snapshot(str(snapshot_path))
            summary = summarize_memory_snapshot(snapshot_path)
            (root / "memory_summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
            )
            return result
        finally:
            torch.cuda.memory._record_memory_history(enabled=None)

    with _on_nth_update(target, capture, hooks=hooks):
        yield


_THREAD_PREFIXES: tuple[str, ...] = (
    "autospire-rollout",
    "autospire-take",
    "autospire-prepare",
    "autospire-torch",
    "autospire-learner",
    "rloo-prefetch",
    "autospire-evidence",
    "MainThread",
)


def _thread_group(name: str) -> str:
    for prefix in _THREAD_PREFIXES:
        if name.startswith(prefix):
            return prefix
    return name


class CpuSampler:
    """Free-threaded 500 Hz Python stack sampler split into capture and update phases."""

    def __init__(self, target_round: int, *, interval_seconds: float = 0.002) -> None:
        if target_round < 1:
            raise ValueError("target_round must be >= 1")
        self.target_round = target_round
        self.interval_seconds = interval_seconds
        self._phase = "idle"
        self._stop = threading.Event()
        self._ticks: Counter[str] = Counter()
        self._leaf: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
        self._cum: dict[str, dict[str, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))

    def on_event(self, row: Any) -> None:
        if not isinstance(row, dict) or row.get("round") != self.target_round:
            return
        kind = row.get("type")
        if kind == "rloo_round_started":
            self._phase = "capture"
        elif kind == "rloo_update_started":
            self._phase = "update"
        elif kind == "rloo_round_committed":
            self._phase = "done"

    def _poll(self) -> None:
        my_id = threading.get_ident()
        while not self._stop.is_set():
            phase = self._phase
            if phase in ("capture", "update"):
                self._ticks[phase] += 1
                tmap = {t.ident: _thread_group(t.name) for t in threading.enumerate()}
                for tid, frame in sys._current_frames().items():
                    if tid == my_id:
                        continue
                    grp = tmap.get(tid, f"tid-{tid}")
                    leaf = f"{Path(frame.f_code.co_filename).name}:{frame.f_lineno}:{frame.f_code.co_name}"
                    seen: set[str] = set()
                    cur: Any = frame
                    first_app: str | None = None
                    while cur is not None:
                        code = cur.f_code
                        fn = code.co_filename
                        if "autospire" in fn or "kernels" in fn:
                            lbl = f"{Path(fn).name}:{cur.f_lineno}:{code.co_name}"
                            if lbl not in seen:
                                seen.add(lbl)
                                self._cum[phase][grp][lbl] += 1
                                if first_app is None:
                                    first_app = lbl
                        cur = cur.f_back
                    if first_app is not None:
                        self._leaf[phase][grp][f"{first_app} [leaf={leaf}]"] += 1
            time.sleep(self.interval_seconds)

    def summary(self) -> dict[str, Any]:
        phases: dict[str, Any] = {}
        for phase in ("capture", "update"):
            ticks = self._ticks[phase]
            groups: dict[str, Any] = {}
            for grp, counts in sorted(self._leaf[phase].items(), key=lambda kv: sum(kv[1].values()), reverse=True):
                total = sum(counts.values())
                if total == 0:
                    continue
                groups[grp] = {
                    "samples": total,
                    "avg_busy_threads": round(total / max(1, ticks), 2),
                    "top_leaf": [
                        {"frame": k, "samples": v, "pct": round(v / total * 100, 1)}
                        for k, v in counts.most_common(10)
                    ],
                    "top_cumulative": [
                        {"frame": k, "samples": v, "wall_pct": round(v / max(1, ticks) * 100, 1)}
                        for k, v in self._cum[phase][grp].most_common(8)
                    ],
                }
            phases[phase] = {
                "ticks": ticks,
                "approx_ms": round(ticks * self.interval_seconds * 1000, 1),
                "groups": groups,
            }
        return {"target_round": self.target_round, "interval_ms": self.interval_seconds * 1000, "phases": phases}

    @staticmethod
    def format_markdown(data: dict[str, Any]) -> str:
        lines = [f"# CPU Sampling Profile (Round {data['target_round']}, {data['interval_ms']:.1f} ms interval)", ""]
        for phase in ("capture", "update"):
            p = data["phases"][phase]
            lines.append(f"## {phase.upper()} (ticks={p['ticks']}, ~{p['approx_ms']:.0f} ms)")
            lines.append("")
            for grp, info in p["groups"].items():
                lines.append(f"### `{grp}` — {info['samples']} samples (avg {info['avg_busy_threads']:.2f} busy threads)")
                lines.append("")
                lines.append("| Samples | % | Top Leaf App Frame |")
                lines.append("| ---: | ---: | --- |")
                for row in info["top_leaf"][:8]:
                    lines.append(f"| {row['samples']} | {row['pct']:.1f}% | `{row['frame']}` |")
                lines.append("")
        return "\n".join(lines)

    @contextmanager
    def context(self, root: Path) -> Generator[None]:
        thread = threading.Thread(target=self._poll, name="autospire-cpu-sampler", daemon=True)
        thread.start()
        try:
            yield
        finally:
            self._stop.set()
            thread.join(timeout=2.0)
            data = self.summary()
            (root / "cpu_profile.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            (root / "cpu_profile.md").write_text(self.format_markdown(data), encoding="utf-8")
