"""Replay real Actor batches on their owning thread around one real Learner update."""

import argparse
import asyncio
import json
from collections import Counter
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from threading import get_native_id
from time import perf_counter, thread_time
from typing import Any
from unittest.mock import patch

import torch

from autospire.bench_online import _summarize
from autospire.benchmark import environment, save
from autospire.config import ModelConfig, TrainingConfig, read_config
from autospire.torch_model.history import CausalCache
from autospire.torch_model.layers import TransformerStack
from autospire.torch_model.recipe_runtime import RecipeActor, _Request, _RootInputs
from autospire.training import online


def activities(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Join device work to the issuing CPU stage, never to the stage running when it finished."""
    spans = [e for e in events if e.get("ph") == "X"]
    stages = [e for e in spans if e["name"].startswith("root3/")]
    result = {s["name"][6:]: Counter() for s in stages}
    owner = {}
    for e in spans:
        if e.get("cat") not in {"cuda_runtime", "cuda_driver"}:
            continue
        stage = next((s for s in stages if s["tid"] == e["tid"] and s["ts"] <= e["ts"] < s["ts"] + s["dur"]), None)
        if stage is None:
            continue
        key = stage["name"][6:]
        if "correlation" in e["args"]:
            owner[e["args"]["correlation"]] = key
        out = result[key]
        out["runtime_us"] += e["dur"]
        if "Synchronize" in e["name"]:
            out["syncs"] += 1
            out["sync_us"] += e["dur"]
        if "Launch" in e["name"]:
            out["launches"] += 1

    gpu = [e for e in spans if e.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset"}]
    covered = stop = 0.
    for e in sorted(gpu, key=lambda e: e["ts"]):
        key = owner.get(e["args"].get("correlation"), "unmatched")
        out = result.setdefault(key, Counter())
        out["device_us"] += e["dur"]
        if e["cat"] == "kernel":
            out["kernels"] += 1
            out["under_5us"] += int(e["dur"] < 5)
        elif e["cat"] == "gpu_memcpy":
            out["copies"] += 1
            out["copy_us"] += e["dur"]
            out["d2h"] += int("DtoH" in e["name"])
            out["h2d"] += int("HtoD" in e["name"])
        end = e["ts"] + e["dur"]
        covered += max(0., end - max(e["ts"], stop))
        stop = max(stop, end)
    return dict(stages=result, covered_us=covered, span_us=stop-min(e["ts"] for e in gpu) if gpu else None)


@contextmanager
def stage_hooks(model, mark):
    """Time existing methods without splitting the forward or fencing individual stages."""
    def wrap(fn, name):
        def measured(*args, **kwargs):
            result = fn(*args, **kwargs)
            mark(name)
            return result
        return measured

    with ExitStack() as stack:
        for method, label in [("_encoded_entities", "embedding"), ("_scene_pack_encoded", "scene"),
                              ("_scene_forward_packed", "backbone"), ("_score_decisions", "actions")]:
            stack.enter_context(patch.object(model, method, wrap(getattr(model, method), label)))
        yield


class Replay:
    def __init__(self, actor, batches, sample, histories):
        self.actor = actor
        self.batches = batches
        self.sample = sample
        self.cuda = actor.model.device.type == "cuda"
        self.packed = list(actor._prepare_executor.map(actor._prepare_batch, batches))
        self.histories = histories
        self.graph_plans = []
        self.reference = {}
        self.tokens = {}
        self.output = {}

    def prepare_graphs(self):
        graphs = self.actor.graphs
        assert graphs is not None
        for packed in self.packed:
            slots, _, _ = self.histories[len(self.graph_plans)]
            static = graphs.prepare(packed.root_plan, slots, dedicated=True)
            roots = [(index, replace(item, slot=slot, history=None), key, draw)
                     for (index, item, key, draw), slot in zip(packed.roots, slots, strict=True)]
            self.graph_plans.append(replace(packed, roots=roots, static=static))

    @torch.inference_mode()
    def measure(self, label: str, passes: int, *, stages: bool = False, blocked: bool = False) -> None:
        rows = []
        scene = self.actor.model.scene
        order = list(range(len(self.batches))) * passes
        if blocked:
            order.sort()
        for i in order:
            batch, packed = self.batches[i], self.packed[i]
            if label.startswith("graph_"):
                packed = self.graph_plans[i]
                # Rewind only this diagnostic batch. Never time the rewind,
                # and never let one replay advance the next one's History.
                pool = self.actor.graphs.pool
                slots, recurrent, latest = self.histories[i]
                ids = torch.tensor(slots, device=pool.latest.device)
                pool.recurrent.index_copy_(0, ids, recurrent)
                pool.latest.index_copy_(0, ids, latest)
                torch.cuda.current_stream().synchronize()
            marks = []
            events = []
            def mark(name, events=events, marks=marks):
                if name == "root":
                    return  # The actions hook has already closed this interval.
                if self.cuda:
                    event = torch.cuda.Event(enable_timing=True)
                    event.record()
                    events.append(event)
                marks.append((name, perf_counter(), thread_time()))

            before = scene.cuda_graph_stats()
            with ExitStack() as stack:
                if stages:
                    stack.enter_context(stage_hooks(self.actor.model, mark))
                    mark("start")
                started = perf_counter()
                draws = self.sample(self.actor, batch, packed, mark=mark if stages else None)
                ended = perf_counter()
            after = scene.cuda_graph_stats()
            probs = torch.tensor([d.logp for d in draws], device="cpu")
            if not torch.isfinite(probs).all():
                raise ValueError("Nonfinite behavior log probability")
            tokens = [d.token for d in draws]
            if self.tokens.setdefault(i, tokens) != tokens:
                raise ValueError("Sampled actions differ from the reference batch")
            self.reference.setdefault(i, probs)
            torch.testing.assert_close(probs, self.reference[i], atol=0.005, rtol=0.)
            row = dict(batch=i, max_logp_error=(probs - self.reference[i]).abs().max().item(), start=started, end=ended, wall_ms=(ended-started)*1000,
                       hits=after["hits"]-before["hits"], misses=after["misses"]-before["misses"])
            if label.startswith("graph_"):
                row["whole_actor"] = packed.static is not None
            if stages:
                if events:
                    events[-1].synchronize()
                row["stages"] = {
                    name: dict(host_ms=(wall-marks[j-1][1])*1000, cpu_ms=(cpu-marks[j-1][2])*1000,
                               stream_ms=events[j-1].elapsed_time(events[j]) if events else None)
                    for j, (name, wall, cpu) in enumerate(marks) if j
                }
            rows.append(row)
        self.output[label] = rows

    @torch.inference_mode()
    def profile(self, path: Path) -> None:
        # A separate pass measures trace perturbation, including host API and synchronization costs.
        rows = []
        for i in (0, len(self.batches)//2, len(self.batches)-1):
            scope = None
            def mark(name):
                nonlocal scope
                if name == "root":
                    return
                if scope is not None:
                    scope.__exit__(None, None, None)
                next_stage = {"start": "history", "history": "embedding", "embedding": "scene",
                              "scene": "backbone", "backbone": "actions", "actions": "root_sample",
                              "root_sample": "root_readback"}.get(name)
                if next_stage:
                    scope = torch.profiler.record_function("root3/"+next_stage)
                    scope.__enter__()

            with torch.profiler.profile() as prof, stage_hooks(self.actor.model, mark):
                start = perf_counter()
                mark("start")
                self.sample(self.actor, self.batches[i], self.packed[i], mark=mark)
                elapsed = perf_counter()-start
            trace = path / f"sample-{i}.json"
            prof.export_chrome_trace(str(trace))
            rows.append(dict(batch=i, wall_ms=elapsed*1000, **activities(json.loads(trace.read_bytes())["traceEvents"])))
        self.output["profile"] = rows


async def run(path: Path, seed: int) -> None:
    loop = asyncio.get_running_loop()
    empty = loop.create_future()
    batches: list[list[_Request]] = []
    histories = []
    sample = RecipeActor._sample
    learn = online.train_rloo
    actor = None
    count = 0
    report = {}

    def collect(owner, batch, packed):
        nonlocal actor, count
        actor = owner
        count += 1
        if count in range(16, 96, 10):
            roots = [replace(batch[i], inputs=root, result=empty) for i, root, _, _ in packed.roots]
            if roots:
                if owner.graphs is not None:
                    pool = owner.graphs.pool
                    slots = [r.inputs.slot for r in roots]
                    ids = torch.tensor(slots, device=pool.latest.device)
                    recurrent = pool.recurrent.index_select(0, ids)
                    latest = pool.latest.index_select(0, ids)
                    histories.append((slots, recurrent, latest))
                    # The independent reference uses the original per-run cache.
                    roots = [
                        replace(r, inputs=replace(r.inputs, slot=None,
                                history=CausalCache(latest[i], tuple(recurrent[i].unbind(0)))))
                        for i, r in enumerate(roots)
                    ]
                batches.append(roots)
        return sample(owner, batch, packed)

    def update(*args, **kwargs):
        assert actor is not None and len(batches) >= 3 and not actor.model.scene.allow_cuda_graphs
        def submit(fn):
            return asyncio.run_coroutine_threadsafe(actor.run(fn), loop)

        replay = submit(lambda: Replay(actor, batches, sample, histories)).result()
        report["inputs"] = [[(r.inputs.prepared.character, r.inputs.prepared.entities.row_count, r.key)
                             for r in batch if isinstance(r.inputs, _RootInputs)] for batch in batches]
        if replay.cuda:
            # Compare the same states and random keys without changing attention dispatch.
            with (
                patch("kernels.actor.use_actor_kernels", return_value=False),
                patch("autospire.torch_model.recipe_policy.use_actor_kernels", return_value=False),
                patch("autospire.torch_model.scene_encoder.use_scene_kernels", return_value=False),
                patch("autospire.torch_model.history.use_actor_kernels", return_value=False),
                patch.object(actor.model.history, "_pool_cache", None),
            ):
                submit(lambda: replay.measure("reference", 1)).result()
        submit(lambda: replay.measure("warmup", 1)).result()
        submit(lambda: replay.measure("plain", 3)).result()
        submit(lambda: replay.measure("blocked", 3, blocked=True)).result()
        submit(lambda: replay.measure("solo", 3, stages=True)).result()
        # Include Critic work in the overlap window. Large policy packs
        # leave too little time after the first policy forward begins.
        def concurrent_samples():
            replay.measure("joint", 1, stages=True)
            replay.measure("joint_plain", 1)

        start = perf_counter()
        parallel = submit(concurrent_samples)
        result = learn(*args, **kwargs)
        stop = perf_counter()
        parallel.result()
        if not all(start <= r["start"] < r["end"] <= stop for r in replay.output["joint"] + replay.output["joint_plain"]):
            raise ValueError("Concurrent replay exceeded the actual update window")
        report.update(learner_thread=get_native_id(), update_seconds=stop-start)
        submit(lambda: replay.measure("after", 3)).result()
        submit(lambda: replay.measure("blocked_after", 3, blocked=True)).result()
        if replay.cuda:
            submit(lambda: replay.profile(path)).result()
            # Capture only after the real update and profiling have stopped.
            actor.model.scene.allow_cuda_graphs = True
            try:
                submit(replay.prepare_graphs).result()
                submit(lambda: replay.measure("graph_first", 1)).result()
                submit(lambda: replay.measure("graph_warm", 3)).result()
            finally:
                actor.model.scene.allow_cuda_graphs = False
        report["measurements"] = replay.output
        return result

    fields = read_config(Path("configs/training/rloo-all-characters.yaml"))
    fields.update(trainingSeed=seed, rounds=1, groupsPerRound=16, maxPolicyLag=1, criticWarmupRounds=0,
                  rolloutConcurrency=64, onlineMaximumInFlight=64, rolloutBatchSize=32)
    model = ModelConfig.from_json(read_config(Path("configs/models/scene-20m-mingru-critic.yaml")))
    path.mkdir(parents=True)
    save(path/"setup.json", dict(environment=environment(), args=dict(seed=seed, timeline=True), training=fields))
    # This diagnostic controls its own capture window after the learner has stopped.
    def disable_graphs(scene):
        scene.allow_cuda_graphs = False

    with (
        patch.object(TransformerStack, "begin_graph_warmup", disable_graphs),
        patch.object(TransformerStack, "seal_cuda_graphs", disable_graphs),
        patch.object(RecipeActor, "_sample", collect),
        patch.object(online, "train_rloo", update),
    ):
        await online.train_configured_online(model, TrainingConfig.from_json(fields), path, emit=lambda _: None)
    if _summarize(path, 0)["updates"] != 1:
        raise ValueError("Expected one real optimizer update")
    save(path/"roots.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    asyncio.run(run(args.output, args.seed))
