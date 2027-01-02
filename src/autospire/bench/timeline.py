"""Opt-in host and CUDA stream trace for a diagnostic online run."""

from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from functools import wraps
from threading import get_native_id
from time import perf_counter
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import torch

from autospire.engine.rollout import NativeRollout
from autospire.torch_model.actor_graph import ActorGraphs
from autospire.torch_model.recipe_runtime import RecipeActor
from autospire.training import online
from kernels.torch_device import default_device

if TYPE_CHECKING:
    from autospire.bench.profiling import ProfilerHooks

_TIMELINE_TARGETS: tuple[tuple[Any, str, str], ...] = (
    (NativeRollout, "take_batch", "receive"),
    (NativeRollout, "submit_batch", "submit"),
    (ActorGraphs, "launch_native", "graph_launch"),
    (RecipeActor, "_sample_native_eager", "sample"),
    (online, "train_rloo", "update"),
)


@contextmanager
def timeline(*, hooks: ProfilerHooks | None = None) -> Generator[list[dict[str, Any]]]:
    """Trace one second of warmed sampling and one at the first update, including its full span.

    CUDA timestamps are stream markers, not kernel utilization. Resolve them once
    after training. Never fence an individual stage to obtain its duration.
    """
    rows: list[dict[str, Any]] = []
    events: list[tuple[dict[str, Any], torch.cuda.Event, torch.cuda.Event]] = []
    anchor = None
    device = default_device()
    if device.type == "cuda":
        anchor_stream = torch.cuda.current_stream(device)
        device = anchor_stream.device
        anchor = torch.cuda.Event(enable_timing=True)
        anchor.record(anchor_stream)
        anchor.synchronize()
    epoch = perf_counter()
    deadline = 0.0
    samples = 0
    updating = False

    def _succeeded_batch(name: str, result: Any) -> bool:
        return name == "sample" or (name == "graph_launch" and result is not None)

    def wrap(fn: Callable[..., Any], name: str) -> Callable[..., Any]:
        @wraps(fn)
        def timed(*args: Any, **kwargs: Any) -> Any:
            nonlocal deadline, samples, updating
            start = perf_counter()
            if name == "update" and not updating:
                updating = True
                deadline = start + 1

            is_batch_attempt = not updating and name in ("sample", "graph_launch")
            if is_batch_attempt and samples == 19 and anchor is not None:
                # One CUPTI sample, separate from the stream windows below.
                with torch.profiler.profile() as profiler:
                    begin = perf_counter()
                    result = fn(*args, **kwargs)
                if _succeeded_batch(name, result):
                    samples += 1
                    for op in profiler.events():
                        if op.device_type != torch.autograd.DeviceType.CUDA or op.device_index != device.index:
                            continue
                        rows.append(dict(
                            name="cuda_activity", operation=op.name, stream=op.device_resource_id,
                            start_ms=(begin - epoch) * 1000 + op.time_range.start / 1000,
                            device_ms=op.time_range.elapsed_us() / 1000,
                        ))
                return result

            opens_window = is_batch_attempt and samples == 39
            if start >= deadline and not opens_window:
                result = fn(*args, **kwargs)
                if is_batch_attempt and _succeeded_batch(name, result):
                    samples += 1
                return result

            tid = get_native_id()
            # Actor and Learner own different streams on the same training device.
            stream = None
            previous = None
            if anchor is not None and name in ("sample", "graph_launch", "update"):
                stream = torch.cuda.current_stream(device)
                previous = torch.cuda.Event(enable_timing=True)
                previous.record(stream)

            def mark(stage: str) -> None:
                nonlocal start, previous
                end = perf_counter()
                row = dict(name=stage, tid=tid, start_ms=(start - epoch) * 1000, host_ms=(end - start) * 1000)
                if previous is not None:
                    event = torch.cuda.Event(enable_timing=True)
                    event.record(stream)
                    events.append((row, previous, event))
                    previous = event
                rows.append(row)
                start = end

            result = fn(*args, **kwargs)
            if is_batch_attempt and _succeeded_batch(name, result):
                samples += 1
                if opens_window:
                    deadline = start + 1
            elif opens_window:
                # Failed graph_launch at the 40th batch boundary fell back; wait for eager completion.
                return result
            mark("sample_finish" if name == "sample" else name)
            return result

        return timed

    from autospire.bench.profiling import ProfilerHooks

    with ExitStack() as stack:
        for source, method, label in (
            (NativeRollout, "take_batch", "receive"),
            (NativeRollout, "submit_batch", "submit"),
            (ActorGraphs, "launch_native", "graph_launch"),
            (RecipeActor, "_sample_native_eager", "sample"),
        ):
            stack.enter_context(patch.object(source, method, wrap(getattr(source, method), label)))
        if hooks is not None:
            hooks.add_update_wrapper(lambda fn: wrap(fn, "update"))
        else:
            standalone = ProfilerHooks()
            standalone.add_update_wrapper(lambda fn: wrap(fn, "update"))
            stack.enter_context(standalone.patch_train_rloo(online))
        yield rows
    if anchor is not None:
        torch.cuda.synchronize(device)
        for row, first, last in events:
            row.update(stream_start_ms=anchor.elapsed_time(first), stream_ms=first.elapsed_time(last))
    rows.sort(key=lambda row: row["start_ms"])
