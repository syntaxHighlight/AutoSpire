"""Compare frozen CUDA backbone execution on actual batches, outside production training."""

import json
import sys
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from autospire.bench_frozen import ProbeActor
from autospire.benchmark import main, save
from autospire.torch_model.layers import (
    _GraphExperts,
    _prepare_grouped_slices,
    _run_affine,
    _swiglu,
    pack_static_grouped_slices,
    pack_static_scene_tiles,
)
from autospire.torch_model.recipe_policy import RecipePolicy


def measure(fn, args, reference, capture=False):
    torch.cuda.synchronize()
    start = perf_counter()
    if capture:
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = fn(*args)

        def call():
            graph.replay()
            return out
    else:

        def call():
            return fn(*args)

    first = call()
    torch.cuda.synchronize()
    cold = (perf_counter() - start) * 1000
    errors = (first.float() - reference.float()).abs()
    maximum = errors.max().item()
    relative = (errors.norm() / reference.float().norm()).item()
    samples = []
    for _ in range(9):
        torch.cuda.synchronize()
        start = perf_counter()
        for _ in range(10):
            call()
        torch.cuda.synchronize()
        samples.append((perf_counter() - start) * 100)
    return dict(first_ms=cold, warm_ms=median(samples), max_abs=maximum, relative_l2=relative)


def compare(fn, inputs, result):
    args = inputs[0]
    ref = fn(*args).clone()
    result["eager"] = measure(fn, args, ref)
    result["graph"] = measure(fn, args, ref, True)
    for dynamic in (False, True):
        builds = []

        def backend(gm, values, builds=builds):
            builds.append(len(list(gm.graph.nodes)))
            return gm.forward

        probe = torch.compile(fn, fullgraph=True, dynamic=dynamic, backend=backend)
        name = "dynamic" if dynamic else "static"
        result[name] = builds
        try:
            for example in inputs:
                probe(*example)
        except Exception as exc:  # noqa: BLE001 - record failed compiler variants independently
            result[name + "_error"] = str(exc)[:600]
    if "static_error" not in result:
        compiled = torch.compile(fn, fullgraph=True, dynamic=False, options={"triton.cudagraphs": False})
        result["compile"] = measure(compiled, args, ref)
        result["compile_graph"] = measure(compiled, args, ref, True)


@torch.inference_mode()
def diagnose(model, packs, path):
    from kernels._triton_cuda import triton_scene_attention_static

    index = next(i for i in model._actor_order if model._frozen_split_ffn[i] is not None)
    shared, _, stacked = model._frozen_split_ffn[index]
    inputs = []
    for p in packs:
        n = len(p.tokens)
        offsets, scene, starts, _ = pack_static_scene_tiles(p.starts, bucket_len=n)
        ids, order = pack_static_grouped_slices(p.character_slices, stacked[0], bucket_len=n)
        inputs.append((p.tokens.float(), *(torch.as_tensor(x, device="cuda") for x in (offsets, scene, starts, ids, order))))

    # Padded rows belong to the final expert only. Attention retains real offsets.
    slices = packs[0].character_slices
    first_slices = (*slices[:-1], (*slices[-1][:2], len(packs[0].tokens)))
    eager_meta = _prepare_grouped_slices(first_slices, model.device, stacked[0])

    def body(tokens, offsets, scene, starts, ids, order, safe=True):
        attn = triton_scene_attention_static(offsets, scene, starts, len(scene))
        meta = _GraphExperts(ids, order) if safe else eager_meta
        for i in model._actor_order:
            tokens = model.scene.blocks[i].forward_packed(
                tokens,
                attn,
                compute_dtype=torch.bfloat16,
                character_slices=None if safe else first_slices,
                cached_qkv=model._frozen_qkv[i],
                cached_split_ffn=model._frozen_split_ffn[i],
                grouped_slice_meta=meta,
            )
        return tokens

    def ffn(x):
        return _run_affine(shared[1], _swiglu(_run_affine(shared[0], x)))

    report: dict[str, object] = dict(
        shapes=[(len(p.tokens), len(x[2]), p.starts[-1], len(p.character_slices)) for p, x in zip(packs, inputs, strict=True)]
    )
    diffs = []
    report["production_error"] = diffs
    for p, x in zip(packs, inputs, strict=True):
        production = model._scene_forward_packed(p, count=len(p.starts) - 1, online=True)
        valid = body(*x)[: p.starts[-1]]
        error = valid - production[: p.starts[-1]]
        diffs.append((error.abs().max().item(), (error.norm() / valid.norm()).item()))
    for name, fn, examples in [("body", body, inputs), ("shared", ffn, [(x[0].bfloat16(),) for x in inputs])]:
        result = {}
        report[name] = result
        try:
            if name == "body":
                ref = body(*inputs[0]).clone()
                result["grouped_mm"] = measure(body, (*inputs[0], False), ref)
            compare(fn, examples, result)
        except Exception as exc:  # noqa: BLE001 - record failed compiler variants independently
            result["error"] = f"{type(exc).__name__}: {exc}"[:1000]
    save(path, report)


def run():
    packs = []
    collecting = True
    forward = RecipePolicy._scene_forward_packed
    replay = ProbeActor.replay
    path = Path(sys.argv[2]) / "compile.json"

    def record(model, pack, **kwargs):
        model.scene.allow_cuda_graphs = False
        if (
            collecting
            and len(packs) < 6
            and len(pack.character_slices) >= 2
            and sum(len(p.tokens) == len(pack.tokens) for p in packs) < 2
        ):
            packs.append(replace(pack, tokens=pack.tokens.clone()))
        return forward(model, pack, **kwargs)

    def finish(actor, *args, **kwargs):
        nonlocal collecting
        if collecting:
            collecting = False
            diagnose(actor.model, tuple(packs), path)
        return replay(actor, *args, **kwargs)

    with patch.object(RecipePolicy, "_scene_forward_packed", record), patch.object(ProbeActor, "replay", finish):
        main()
    print(json.loads(path.read_text()))


if __name__ == "__main__":
    run()
