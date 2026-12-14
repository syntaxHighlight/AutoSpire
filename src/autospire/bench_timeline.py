"""Opt-in host and CUDA stream trace for a diagnostic online run."""

from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from functools import wraps
from threading import get_native_id
from time import perf_counter
from typing import Any
from unittest.mock import patch

import torch

from autospire.engine.native_frame import NativeFrame
from autospire.engine.native_pool import NativePool
from autospire.torch_model.recipe_runtime import RecipeActor
from autospire.training import online
from kernels.torch_device import default_device


@contextmanager
def timeline() -> Generator[list[dict[str, Any]]]:
    """Trace one second of warmed sampling and one at the first update, including its full span.

    CUDA timestamps are stream markers, not kernel utilization. Resolve them once
    after training. Never fence an individual stage to obtain its duration.
    """
    rows: list[dict[str, Any]] = []
    events: list[tuple[dict[str, Any], torch.cuda.Event, torch.cuda.Event]] = []
    anchor = None
    if default_device().type == "cuda":
        anchor = torch.cuda.Event(enable_timing=True)
        anchor.record()
        anchor.synchronize()
    epoch = perf_counter()
    deadline = 0.0
    samples = 0
    updating = False

    def wrap(fn: Callable[..., Any], name: str) -> Callable[..., Any]:
        @wraps(fn)
        def timed(*args: Any, **kwargs: Any) -> Any:
            nonlocal deadline, samples, updating
            start = perf_counter()
            if name == "update" and not updating:
                updating = True
                deadline = start + 1
            elif name == "sample" and not updating:
                samples += 1
                if samples == 20 and anchor is not None:
                    # One CUPTI sample, separate from the stream windows below.
                    with torch.profiler.profile() as profiler:
                        begin = perf_counter()
                        result = fn(*args, **kwargs)
                    for op in profiler.events():
                        if op.device_type != torch.autograd.DeviceType.CUDA:
                            continue
                        rows.append(dict(name="cuda_activity", operation=op.name, stream=op.device_resource_id,
                                         start_ms=(begin - epoch) * 1000 + op.time_range.start / 1000,
                                         device_ms=op.time_range.elapsed_us() / 1000))
                    return result
                if samples == 40:
                    deadline = start + 1
            if start >= deadline:
                return fn(*args, **kwargs)
            tid = get_native_id()
            cuda = anchor is not None and name in ("sample", "update")
            previous = torch.cuda.Event(enable_timing=True) if cuda else None
            if previous is not None:
                previous.record()

            def mark(stage: str) -> None:
                nonlocal start, previous
                end = perf_counter()
                row = dict(name=stage, tid=tid, start_ms=(start - epoch) * 1000, host_ms=(end - start) * 1000)
                if previous is not None:
                    event = torch.cuda.Event(enable_timing=True)
                    event.record()
                    events.append((row, previous, event))
                    previous = event
                rows.append(row)
                start = end

            if name == "job":
                # The completion belongs to this handle's Future, even after refill.
                pending = fn(*args, **kwargs)

                def received(_: Any) -> None:
                    mark("job")

                pending.add_done_callback(received)
                return pending
            if name == "sample":
                kwargs["mark"] = mark
            result = fn(*args, **kwargs)
            mark("sample_finish" if name == "sample" else name)
            return result

        return timed

    with ExitStack() as stack:
        for source, method, label in (
            (NativePool, "submit", "job"), (NativePool, "_flush", "submit"), (NativePool, "_receive", "receive"),
            (NativeFrame, "decision", "bind"), (RecipeActor, "_take", "take"),
            (RecipeActor, "prepare_root", "prepare"), (RecipeActor, "_prepare_batch", "pack"),
            (RecipeActor, "_sample", "sample"), (online, "train_rloo", "update"),
        ):
            stack.enter_context(patch.object(source, method, wrap(getattr(source, method), label)))
        yield rows
    if anchor is not None:
        torch.cuda.synchronize()
        for row, first, last in events:
            row.update(stream_start_ms=anchor.elapsed_time(first), stream_ms=first.elapsed_time(last))
    rows.sort(key=lambda row: row["start_ms"])
