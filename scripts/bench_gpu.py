"""Timestamp online work and sample NVIDIA telemetry without a kernel profiler."""

import json
import os
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from pathlib import Path
from threading import Thread
from time import perf_counter
from unittest.mock import patch

import torch

from autospire import benchmark
from autospire.bench_gpu import analyze, utilization
from autospire.torch_model.layers import _CudaGraphCache
from autospire.training import online
from kernels.torch_device import pinned_slabs


@contextmanager
def monitor():
    fields = ["utilization.gpu", "utilization.memory", "power.draw", "memory.used", "clocks.sm"]
    data = []
    process = subprocess.Popen(
        ["nvidia-smi", "-i", "0", "--query-gpu=" + ",".join(fields), "--format=csv,noheader,nounits", "-lms", "200"],
        stdout=subprocess.PIPE,
        text=True,
    )
    assert process.stdout is not None

    def read(stream):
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


def run():
    if (len(sys.argv) < 3 or sys.argv[1] not in {"online", "learner"}
            or {"--timeline", "--profile-update"}.intersection(sys.argv)):
        raise SystemExit("usage: bench_gpu.py {online|learner} OUTPUT --seed SEED [options] (no profiler or timeline)")
    path = Path(sys.argv[2])
    step = online.train_rloo
    acc_cls = online.StreamingRLOOAccumulator
    acc_begin = acc_cls.begin_round
    acc_microbatch = acc_cls.accumulate_microbatch
    acc_finalize = acc_cls.finalize_round
    acc_abort = acc_cls.abort_round
    graph = _CudaGraphCache.get
    updates = []
    rounds = []
    keys = []
    batches = []
    memory = []
    streaming_update_start: float | None = None

    def observe(cache, key):
        keys.append((key[0], key[1]))
        return graph(cache, key)

    def update(*args, **kwargs):
        start = perf_counter()
        result = step(*args, **kwargs)
        updates.append([start, perf_counter()])
        return result

    def wrapped_begin(self, *args, **kwargs):
        nonlocal streaming_update_start
        streaming_update_start = None
        return acc_begin(self, *args, **kwargs)

    def wrapped_microbatch(self, *args, **kwargs):
        nonlocal streaming_update_start
        if streaming_update_start is None:
            streaming_update_start = perf_counter()
        return acc_microbatch(self, *args, **kwargs)

    def wrapped_finalize(self, *args, **kwargs):
        nonlocal streaming_update_start
        start = perf_counter() if streaming_update_start is None else streaming_update_start
        streaming_update_start = None
        result = acc_finalize(self, *args, **kwargs)
        updates.append([start, perf_counter()])
        return result

    def wrapped_abort(self, *args, **kwargs):
        nonlocal streaming_update_start
        streaming_update_start = None
        return acc_abort(self, *args, **kwargs)

    @contextmanager
    def diagnostics():
        with (
            patch.object(online, "train_rloo", update),
            patch.object(acc_cls, "begin_round", wrapped_begin),
            patch.object(acc_cls, "accumulate_microbatch", wrapped_microbatch),
            patch.object(acc_cls, "finalize_round", wrapped_finalize),
            patch.object(acc_cls, "abort_round", wrapped_abort),
            patch.object(_CudaGraphCache, "get", observe),
        ):
            yield

    def event(row):
        if row["type"] in ("rloo_round_started", "rloo_round_committed"):
            rounds.append([row["type"], row["round"], perf_counter()])
        if row["type"] == "rloo_round_started":
            batches.append(len(keys))
        elif row["type"] == "rloo_round_committed":
            # Snapshot current Linux RSS at commit, independently of peak RSS.
            resident = int(Path("/proc/self/statm").read_text().split()[1])
            memory.append(dict(
                round=row["round"], rss_mib=resident * os.sysconf("SC_PAGE_SIZE") / 2**20,
                pinned_slabs=pinned_slabs.stats(), num_host_alloc=torch.cuda.memory.host_memory_stats()["num_host_alloc"],
            ))

    with nullcontext() if {"--help", "-h"}.intersection(sys.argv) else monitor() as gpu:
        if sys.argv[1] == "learner":
            import runpy

            del sys.argv[1]
            runpy.run_path(str(Path(__file__).with_name("bench_learner.py")), run_name="__main__")
        else:
            benchmark.main(emit=event, diagnostics=diagnostics())
    data = dict(gpu=gpu, updates=updates, rounds=rounds, keys=keys, batches=batches, memory=memory)
    benchmark.save(path / "gpu.json", data)
    summarize(path, data)


def summarize(path, data):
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
    benchmark.save(path / "gpu-summary.json", result)


if __name__ == "__main__":
    run()
