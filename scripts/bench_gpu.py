"""Timestamp online work and sample NVIDIA telemetry without a kernel profiler."""

import json
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from threading import Thread
from time import perf_counter
from unittest.mock import patch

from autospire import benchmark
from autospire.bench_gpu import analyze, utilization
from autospire.torch_model.layers import _CudaGraphCache
from autospire.training import online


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
    if len(sys.argv) < 3 or sys.argv[1] not in {"online", "learner"} or "--timeline" in sys.argv:
        raise SystemExit("usage: bench_gpu.py {online|learner} OUTPUT --seed SEED [options] (without --timeline)")
    path = Path(sys.argv[2])
    train = online.train_configured_online
    step = online.train_rloo
    graph = _CudaGraphCache.get
    updates = []
    rounds = []
    keys = []
    batches = []

    def observe(cache, key):
        keys.append((key[0], key[1]))
        return graph(cache, key)

    def update(*args, **kwargs):
        start = perf_counter()
        result = step(*args, **kwargs)
        updates.append([start, perf_counter()])
        return result

    async def training(*args, emit, **kwargs):
        def event(row):
            if row["type"] in ("rloo_round_started", "rloo_round_committed"):
                rounds.append([row["type"], row["round"], perf_counter()])
            if row["type"] == "rloo_round_started":
                batches.append(len(keys))
            emit(row)

        return await train(*args, emit=event, **kwargs)

    with monitor() as gpu:
        if sys.argv[1] == "learner":
            import runpy

            del sys.argv[1]
            runpy.run_path(str(Path(__file__).with_name("bench_learner.py")), run_name="__main__")
        else:
            with (
                patch.object(online, "train_configured_online", training),
                patch.object(online, "train_rloo", update),
                patch.object(_CudaGraphCache, "get", observe),
            ):
                benchmark.main()
    data = dict(gpu=gpu, updates=updates, rounds=rounds, keys=keys, batches=batches)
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
