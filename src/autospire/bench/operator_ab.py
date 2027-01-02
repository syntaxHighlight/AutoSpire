"""Phase 2 operator & kernel A/B microbenchmark and numerical parity harness for G4 (SM120) / CUDA.

Run on G4:
    uv run --no-sync python -m autospire.bench.operator_ab

Run a subset or fast local CPU smoke check:
    uv run --project . python -m autospire.bench.operator_ab --quick --device cpu
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Callable, Generator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from statistics import median
from time import perf_counter
from typing import Any, cast

import numpy as np
import torch

from autospire.config import DEFAULT_CHARACTER_EXPERT_CHARACTERS, CharacterExpertsConfig, CriticConfig
from autospire.representation.packing import PackedV8Batch, build_action_bucket_plan
from autospire.representation.scene_schema import (
    OPERATIONS,
    SCENE_KINDS,
    V8_ACTION_REF_SLOTS,
    V8_ACTION_SCALAR_DIM,
    V8_CAT_SLOTS,
    V8_NUM_SLOTS,
    V8_TAG_SLOTS,
)
from autospire.torch_model.critic import CriticHead, CriticOutput
from autospire.torch_model.sampling_policy import SamplingPolicy
from autospire.training.rloo_credit import _critic_value_report
from autospire.training.rloo_math import RLOOOptions, TrainingBatchLosses
from autospire.training.rloo_update import PolicyReportHost, ProximalBatch, _batch_report, _Reports
from kernels.torch_device import DeviceColumns
from kernels.torch_scene_attention import prepare_readout_attention
from kernels.v4_ops import shared_relu_squared_ffn
from kernels.v8_ops import structured_token_bag


@dataclass(frozen=True, slots=True)
class CaseResult:
    group: str
    variant: str
    median_ms: float
    speedup_vs_base: float | None = None
    peak_mib: float | None = None
    max_abs_err: float | None = None
    parity_ok: bool = True
    note: str = ""


@contextmanager
def _env_override(values: dict[str, str | None]) -> Generator[None]:
    previous: dict[str, str | None] = {}
    for key, val in values.items():
        previous[key] = os.environ.get(key)
        if val is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = val
    try:
        yield
    finally:
        for key, prev in previous.items():
            if prev is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = prev


def _time_fn(
    fn: Callable[[], Any],
    *,
    device: torch.device,
    warmup: int,
    iters: int,
    measure_peak_mib: bool = False,
) -> tuple[float, float | None]:
    for _ in range(warmup):
        fn()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_mib: float | None = None
        if measure_peak_mib:
            torch.cuda.reset_peak_memory_stats(device)
            fn()
            torch.cuda.synchronize(device)
            peak_mib = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        samples: list[float] = []
        for _ in range(iters):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            fn()
            end.record()
            torch.cuda.synchronize(device)
            samples.append(float(start.elapsed_time(end)))
        return median(samples), peak_mib

    samples = []
    for _ in range(iters):
        t0 = perf_counter()
        fn()
        samples.append((perf_counter() - t0) * 1000.0)
    return median(samples), None


def _max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    finite = torch.isfinite(a) & torch.isfinite(b)
    if not torch.equal(torch.isfinite(a), torch.isfinite(b)):
        return float("inf")
    if not bool(finite.any().item()):
        return 0.0
    return float((a[finite].float() - b[finite].float()).abs().max().item())


def bench_a5_token_bag(device: torch.device, *, quick: bool) -> list[CaseResult]:
    """A5: Token Bag prefix early-exit + striped backward atomic contention relief."""
    torch.manual_seed(42)
    rng = np.random.default_rng(42)
    rows = 4_096 if quick else 320_000
    vocab, width = 4_096, 256
    warmup, iters = (2, 5) if quick else (5, 15)

    cat_np = np.zeros((rows, V8_CAT_SLOTS), dtype=np.int32)
    num_np = np.zeros((rows, V8_NUM_SLOTS), dtype=np.int32)
    val_np = np.zeros((rows, V8_NUM_SLOTS), dtype=np.float32)
    # Realistic left-aligned STS2 density (~12 cat slots, ~3 num slots) with hot Zipf vocab IDs.
    hot_pool = rng.integers(1, 65, size=(rows, 12), dtype=np.int32)
    cold_pool = rng.integers(65, vocab, size=(rows, 12), dtype=np.int32)
    is_hot = rng.random((rows, 12)) < 0.65
    cat_vals = np.where(is_hot, hot_pool, cold_pool)
    cat_lens = rng.integers(6, 15, size=rows)
    for col in range(12):
        mask = col < cat_lens
        cat_np[mask, col] = cat_vals[mask, col]
    num_lens = rng.integers(0, 5, size=rows)
    for col in range(4):
        mask = col < num_lens
        num_np[mask, col] = rng.integers(1, 32, size=int(mask.sum()), dtype=np.int32)
        val_np[mask, col] = rng.normal(0.0, 1.0, size=int(mask.sum())).astype(np.float32)

    cat_ids = torch.from_numpy(cat_np).to(device)
    num_ids = torch.from_numpy(num_np).to(device)
    num_vals = torch.from_numpy(val_np).to(device)
    base_weight = torch.randn((vocab, width), device=device, dtype=torch.float32) * 0.02
    grad_out = torch.randn((rows, width), device=device, dtype=torch.float32)

    variants: list[tuple[str, dict[str, str | None]]] = [
        ("base(break=0,stripes=1)", {"AUTOSPIRE_TOKEN_BAG_PREFIX_BREAK": "0", "AUTOSPIRE_TOKEN_BAG_BWD_STRIPES": "1"}),
        ("break=1,stripes=1", {"AUTOSPIRE_TOKEN_BAG_PREFIX_BREAK": "1", "AUTOSPIRE_TOKEN_BAG_BWD_STRIPES": "1"}),
        ("break=1,stripes=16", {"AUTOSPIRE_TOKEN_BAG_PREFIX_BREAK": "1", "AUTOSPIRE_TOKEN_BAG_BWD_STRIPES": "16"}),
        ("break=1,stripes=32", {"AUTOSPIRE_TOKEN_BAG_PREFIX_BREAK": "1", "AUTOSPIRE_TOKEN_BAG_BWD_STRIPES": "32"}),
        ("break=1,stripes=64", {"AUTOSPIRE_TOKEN_BAG_PREFIX_BREAK": "1", "AUTOSPIRE_TOKEN_BAG_BWD_STRIPES": "64"}),
    ]
    results: list[CaseResult] = []
    ref_out: torch.Tensor | None = None
    ref_grad: torch.Tensor | None = None
    base_ms: float | None = None

    for label, env in variants:
        with _env_override(env):
            def _run() -> tuple[torch.Tensor, torch.Tensor]:
                w = base_weight.detach().clone().requires_grad_(True)
                disc, num = structured_token_bag(cat_ids, num_ids, num_vals, w)
                combined = disc + num
                combined.backward(grad_out)
                assert w.grad is not None
                return combined.detach(), w.grad.detach()

            out, gw = _run()
            ms, _ = _time_fn(_run, device=device, warmup=warmup, iters=iters)
        if ref_out is None:
            ref_out, ref_grad, base_ms = out, gw, ms
            err = 0.0
        else:
            assert ref_grad is not None
            err = max(_max_abs_diff(out, ref_out), _max_abs_diff(gw, ref_grad))
        results.append(CaseResult(
            group="A5_token_bag_fb",
            variant=label,
            median_ms=ms,
            speedup_vs_base=(base_ms / ms) if (base_ms is not None and ms > 0) else None,
            max_abs_err=err,
            parity_ok=err < 1e-3,
            note=f"M={rows},V={vocab},D={width}",
        ))
    return results


def bench_a4_ffn_save_pre(device: torch.device, *, quick: bool) -> list[CaseResult]:
    """A4: Shared ReLU^2 FFN single-activation save (AUTOSPIRE_FFN_SAVE_PRE=0 vs 1)."""
    torch.manual_seed(43)
    rows = 4_096 if quick else 320_000
    width, hidden = 256, 384
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    warmup, iters = (2, 5) if quick else (5, 15)

    x0 = torch.randn((rows, width), device=device, dtype=dtype)
    w1_0 = torch.randn((hidden, width), device=device, dtype=dtype) * 0.05
    w2_0 = torch.randn((width, hidden), device=device, dtype=dtype) * 0.05
    dy = torch.randn((rows, width), device=device, dtype=dtype)

    variants = [("save_pre=0(default)", "0"), ("save_pre=1(recompute)", "1")]
    results: list[CaseResult] = []
    refs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    base_ms: float | None = None

    for label, flag in variants:
        with _env_override({"AUTOSPIRE_FFN_SAVE_PRE": flag}):
            def _run() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                x = x0.detach().clone().requires_grad_(True)
                w1 = w1_0.detach().clone().requires_grad_(True)
                w2 = w2_0.detach().clone().requires_grad_(True)
                y = shared_relu_squared_ffn(x, w1, w2)
                y.backward(dy)
                assert x.grad is not None and w1.grad is not None and w2.grad is not None
                return y.detach(), x.grad.detach(), w1.grad.detach(), w2.grad.detach()

            cur = _run()
            ms, peak = _time_fn(_run, device=device, warmup=warmup, iters=iters, measure_peak_mib=True)
        if refs is None:
            refs, base_ms = cur, ms
            err = 0.0
        else:
            err = max(_max_abs_diff(a, b) for a, b in zip(cur, refs, strict=True))
        tol = 5e-2 if dtype == torch.bfloat16 else 1e-4
        results.append(CaseResult(
            group="A4_ffn_save_pre",
            variant=label,
            median_ms=ms,
            speedup_vs_base=(base_ms / ms) if (base_ms is not None and ms > 0) else None,
            peak_mib=peak,
            max_abs_err=err,
            parity_ok=err < tol,
            note=f"M={rows},D={width},H={hidden}",
        ))
    return results


def bench_a4_grouped_tile_sweep(device: torch.device, *, quick: bool) -> list[CaseResult]:
    """A4: SM120 triton_grouped_linear tile sweep at Actor inference shape."""
    if device.type != "cuda":
        return [CaseResult("A4_grouped_tile", "skipped(cpu)", 0.0, note="CUDA-only Triton kernel")]
    from kernels._triton_cuda import triton_grouped_linear

    torch.manual_seed(44)
    experts = 6
    rows_per = 512 if quick else 2_048
    rows = experts * rows_per
    k_dim, n_dim = 256, 192
    warmup, iters = (3, 10) if quick else (5, 25)

    x = torch.randn((rows, k_dim), device=device, dtype=torch.bfloat16)
    w_t = (torch.randn((experts, n_dim, k_dim), device=device, dtype=torch.bfloat16) * 0.05).transpose(1, 2)
    group_ids = torch.repeat_interleave(
        torch.arange(experts, device=device, dtype=torch.int32), rows_per,
    )
    expert_ids = torch.arange(experts, device=device, dtype=torch.int32)

    tiles: list[tuple[str, str | None]] = [
        ("default", None),
        ("64x64x64_w4_s3", "64,64,64,4,3"),
        ("64x128x64_w4_s3", "64,128,64,4,3"),
        ("64x128x64_w8_s3", "64,128,64,8,3"),
        ("128x64x64_w4_s3", "128,64,64,4,3"),
        ("128x64x64_w8_s3", "128,64,64,8,3"),
        ("128x128x64_w8_s3", "128,128,64,8,3"),
        ("64x128x32_w4_s4", "64,128,32,4,4"),
    ]
    results: list[CaseResult] = []
    ref_out: torch.Tensor | None = None
    base_ms: float | None = None
    for label, tile_str in tiles:
        with _env_override({"AUTOSPIRE_GROUPED_LINEAR_TILE": tile_str}):
            out = triton_grouped_linear(x, w_t, group_ids, expert_ids)
            ms, _ = _time_fn(
                lambda: triton_grouped_linear(x, w_t, group_ids, expert_ids),
                device=device,
                warmup=warmup,
                iters=iters,
            )
        if ref_out is None:
            ref_out, base_ms = out.detach(), ms
            err = 0.0
        else:
            err = _max_abs_diff(out, ref_out)
        results.append(CaseResult(
            group="A4_grouped_tile",
            variant=label,
            median_ms=ms,
            speedup_vs_base=(base_ms / ms) if (base_ms is not None and ms > 0) else None,
            max_abs_err=err,
            parity_ok=err < 2e-2,
            note=f"E={experts},M={rows},K={k_dim},N={n_dim}",
        ))
    return results


def bench_a7_q1_readout(device: torch.device, *, quick: bool) -> list[CaseResult]:
    """A7: Q=1 dedicated Triton readout kernel vs tiled general readout (fwd + bwd)."""
    torch.manual_seed(45)
    rng = np.random.default_rng(45)
    num_scenes = 256 if quick else 10_000
    heads, head_dim = 4, 64
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    warmup, iters = (2, 5) if quick else (5, 20)

    k_lens = rng.integers(8, 28, size=num_scenes, dtype=np.int32)
    k_starts = tuple(int(x) for x in np.concatenate(([0], np.cumsum(k_lens))))
    q_starts = tuple(range(num_scenes + 1))
    total_k = k_starts[-1]

    q0 = torch.randn((num_scenes, heads, head_dim), device=device, dtype=dtype)
    k0 = torch.randn((total_k, heads, head_dim), device=device, dtype=dtype)
    v0 = torch.randn((total_k, heads, head_dim), device=device, dtype=dtype)
    do = torch.randn((num_scenes, heads, head_dim), device=device, dtype=dtype)

    variants = [("q1_kernel=0(tiled)", "0"), ("q1_kernel=1(dedicated)", "1")]
    results: list[CaseResult] = []
    ref_fwd: torch.Tensor | None = None
    ref_bwd: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    base_fwd_ms: float | None = None
    base_fb_ms: float | None = None

    for label, flag in variants:
        with _env_override({"AUTOSPIRE_Q1_READOUT_KERNEL": flag}):
            attend = prepare_readout_attention(k_starts, q_starts, device=device)()

            @torch.no_grad()
            def _run_fwd(fn: Callable[..., torch.Tensor] = attend) -> torch.Tensor:
                return fn(q0, k0, v0)

            def _run_fb(
                fn: Callable[..., torch.Tensor] = attend,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                q = q0.detach().clone().requires_grad_(True)
                k = k0.detach().clone().requires_grad_(True)
                v = v0.detach().clone().requires_grad_(True)
                out = fn(q, k, v)
                out.backward(do)
                assert q.grad is not None and k.grad is not None and v.grad is not None
                return out.detach(), q.grad.detach(), k.grad.detach(), v.grad.detach()

            out_f = _run_fwd()
            fwd_ms, _ = _time_fn(_run_fwd, device=device, warmup=warmup, iters=iters)
            _, dq, dk, dv = _run_fb()
            fb_ms, _ = _time_fn(_run_fb, device=device, warmup=warmup, iters=iters)

        if ref_fwd is None:
            ref_fwd, ref_bwd = out_f, (dq, dk, dv)
            base_fwd_ms, base_fb_ms = fwd_ms, fb_ms
            err_f = err_b = 0.0
        else:
            assert ref_bwd is not None
            err_f = _max_abs_diff(out_f, ref_fwd)
            err_b = max(_max_abs_diff(a, b) for a, b in zip((dq, dk, dv), ref_bwd, strict=True))
        tol = 3e-2 if dtype == torch.bfloat16 else 1e-4
        results.append(CaseResult(
            group="A7_q1_readout_fwd",
            variant=label,
            median_ms=fwd_ms,
            speedup_vs_base=(base_fwd_ms / fwd_ms) if (base_fwd_ms is not None and fwd_ms > 0) else None,
            max_abs_err=err_f,
            parity_ok=err_f < tol,
            note=f"B={num_scenes},avgK={total_k / num_scenes:.1f}",
        ))
        results.append(CaseResult(
            group="A7_q1_readout_fb",
            variant=label,
            median_ms=fb_ms,
            speedup_vs_base=(base_fb_ms / fb_ms) if (base_fb_ms is not None and fb_ms > 0) else None,
            max_abs_err=err_b,
            parity_ok=err_b < tol,
            note=f"B={num_scenes},avgK={total_k / num_scenes:.1f}",
        ))
    return results


def _make_proximal_batch(num_scenes: int, tokens_per_scene: int, chars: tuple[str, ...]) -> PackedV8Batch:
    rng = np.random.default_rng(46)
    total_tokens = num_scenes * tokens_per_scene
    token_starts = tuple(i * tokens_per_scene for i in range(num_scenes + 1))
    output_spans = tuple((token_starts[i] + 1, token_starts[i + 1]) for i in range(num_scenes))

    cat_ids = np.zeros((total_tokens, V8_CAT_SLOTS), dtype=np.int32)
    num_ids = np.zeros((total_tokens, V8_NUM_SLOTS), dtype=np.int32)
    num_vals = np.zeros((total_tokens, V8_NUM_SLOTS), dtype=np.float32)
    owner_tags = np.full((total_tokens, V8_TAG_SLOTS), -1, dtype=np.int32)
    owner_slots = np.full((total_tokens, V8_TAG_SLOTS), -1, dtype=np.int32)
    owner_pos = np.zeros((total_tokens, V8_TAG_SLOTS), dtype=np.float32)
    summary_scene_kinds = np.full((total_tokens,), -1, dtype=np.int32)

    cat_ids[:, :8] = rng.integers(1, 256, size=(total_tokens, 8), dtype=np.int32)
    num_ids[:, :2] = rng.integers(1, 64, size=(total_tokens, 2), dtype=np.int32)
    num_vals[:, :2] = rng.normal(0.0, 1.0, size=(total_tokens, 2)).astype(np.float32)
    starts_arr = np.asarray(token_starts[:-1], dtype=np.int32)
    summary_scene_kinds[starts_arr] = rng.integers(0, len(SCENE_KINDS), size=num_scenes, dtype=np.int32)

    per_char = num_scenes // len(chars)
    char_slices: list[tuple[str, int, int]] = []
    cursor = 0
    for idx, name in enumerate(chars):
        cnt = num_scenes - cursor if idx == len(chars) - 1 else per_char
        char_slices.append((name, token_starts[cursor], token_starts[cursor + cnt]))
        cursor += cnt

    k_max = 16
    action_ops = np.full((num_scenes, k_max), -1, dtype=np.int32)
    action_groups = np.full((num_scenes, k_max), -1, dtype=np.int32)
    action_refs = np.full((num_scenes, k_max, V8_ACTION_REF_SLOTS), -1, dtype=np.int32)
    action_scalars = np.zeros((num_scenes, k_max, V8_ACTION_SCALAR_DIM), dtype=np.float32)
    decision_scene_kinds = summary_scene_kinds[starts_arr].copy()
    summary_indices = starts_arr.copy()
    chosen_ordinals = np.zeros((num_scenes,), dtype=np.int64)

    ks = rng.integers(3, 13, size=num_scenes)
    for i in range(num_scenes):
        k = int(ks[i])
        base = token_starts[i]
        action_ops[i, :k] = rng.integers(0, len(OPERATIONS), size=k, dtype=np.int32)
        action_groups[i, :k] = rng.integers(0, 6, size=k, dtype=np.int32)
        # Reference ~30-35% of tokens per scene (matches real combat/card-select density).
        ref_span = max(2, min(10, tokens_per_scene - 1))
        action_refs[i, :k, 0] = base + rng.integers(1, ref_span + 1, size=k, dtype=np.int32)
        action_refs[i, :k, 1] = np.where(
            rng.random(k) < 0.5,
            base + rng.integers(1, ref_span + 1, size=k, dtype=np.int32),
            -1,
        )
        action_scalars[i, :k] = rng.normal(0.0, 0.5, size=(k, V8_ACTION_SCALAR_DIM)).astype(np.float32)
        chosen_ordinals[i] = int(rng.integers(0, k))

    return PackedV8Batch(
        total_tokens=total_tokens,
        cat_ids=cat_ids,
        num_ids=num_ids,
        num_vals=num_vals,
        owner_tags=owner_tags,
        owner_slots=owner_slots,
        owner_pos=owner_pos,
        summary_scene_kinds=summary_scene_kinds,
        token_starts=token_starts,
        output_spans=output_spans,
        character_slices=tuple(char_slices),
        policy_count=num_scenes,
        k_max=k_max,
        action_ops=action_ops,
        action_groups=action_groups,
        action_refs=action_refs,
        action_scalars=action_scalars,
        decision_scene_kinds=decision_scene_kinds,
        summary_indices=summary_indices,
        chosen_ordinals=chosen_ordinals,
        action_buckets=build_action_bucket_plan(action_groups),
    )


def bench_a10_proximal_sparse(device: torch.device, *, quick: bool) -> list[CaseResult]:
    """A10: ν proximal_batch_log_probs sparse last-layer readout vs full 8L-MoE backbone."""
    torch.manual_seed(46)
    chars = DEFAULT_CHARACTER_EXPERT_CHARACTERS
    schedule = "ABCD" if quick else "ABCDEFGH"
    width = 64 if quick else 256
    shared_w = 96 if quick else 384
    expert_w = 48 if quick else 192
    num_scenes = 36 if quick else 2_048
    tokens_per_scene = 24 if quick else 32
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    warmup, iters = (2, 4) if quick else (4, 12)

    policy = SamplingPolicy(
        table_size=512,
        width=width,
        heads=4,
        schedule=schedule,
        compute_dtype=dtype,
        character_experts=CharacterExpertsConfig(
            layers=schedule,
            shared_width=shared_w,
            expert_width=expert_w,
            characters=chars,
        ),
    ).to(device)
    policy.enable_frozen_cache()
    if device.type == "cuda":
        policy.enable_torch_compile()
    packed = _make_proximal_batch(num_scenes, tokens_per_scene, chars)

    variants = [("sparse_readout=0(full)", "0"), ("sparse_readout=1(sparse)", "1")]
    results: list[CaseResult] = []
    ref_sel: torch.Tensor | None = None
    ref_all: torch.Tensor | None = None
    base_ms: float | None = None

    for label, flag in variants:
        with _env_override({"AUTOSPIRE_PROXIMAL_SPARSE_READOUT": flag}):
            sel, all_lp = policy.proximal_batch_log_probs(packed)
            ms, _ = _time_fn(
                lambda: policy.proximal_batch_log_probs(packed),
                device=device,
                warmup=warmup,
                iters=iters,
            )
        assert all_lp is not None
        if ref_sel is None:
            ref_sel, ref_all, base_ms = sel, all_lp, ms
            err = 0.0
        else:
            assert ref_all is not None
            err = max(_max_abs_diff(sel, ref_sel), _max_abs_diff(all_lp, ref_all))
        tol = 5e-2 if dtype == torch.bfloat16 else 1e-4
        results.append(CaseResult(
            group="A10_proximal_sparse",
            variant=label,
            median_ms=ms,
            speedup_vs_base=(base_ms / ms) if (base_ms is not None and ms > 0) else None,
            max_abs_err=err,
            parity_ok=err < tol,
            note=f"B={num_scenes},T={tokens_per_scene},L={len(schedule)},D={width}",
        ))
    return results


def bench_a9_compiled_losses(device: torch.device, *, quick: bool) -> list[CaseResult]:
    """A9: torch.compile(dynamic=True) PPO/KL/Entropy + Critic HL-Gauss loss fusion."""
    torch.manual_seed(47)
    n = 256 if quick else 10_000
    k_max = 32
    bins = 128
    warmup, iters = (2, 5) if quick else (5, 25)

    # Policy loss inputs
    logits0 = torch.randn((n, k_max), device=device, dtype=torch.float32)
    all_lp0 = torch.log_softmax(logits0, dim=-1)
    chosen = torch.randint(0, k_max, (n,), device=device)
    cur0 = all_lp0.gather(1, chosen[:, None]).squeeze(1)
    ent0 = -(all_lp0.exp() * all_lp0).sum(dim=-1)
    tail0 = logits0.square().mean(dim=-1) * 0.05

    host = np.zeros((7, n), dtype=np.float32)
    host[0] = (np.arange(n) % 3 != 0).astype(np.float32)
    host[1] = np.linspace(-1.0, 1.0, n, dtype=np.float32)
    host[2] = 1.0 / n
    host[3] = 0.01 / n
    host[4] = cur0.detach().cpu().numpy() - 0.03
    host[5] = np.where(host[0] > 0.5, 0.0, 0.02 / n)
    host[6] = (np.arange(n) % 6).astype(np.float32)
    prepared = PolicyReportHost(num_choices=n, active_count=n, has_policy_signal=True, metadata=host)
    meta_pol = torch.from_numpy(host).to(device)
    choice_counts = torch.full((n,), k_max, dtype=torch.int32, device=device)
    diag_ones = torch.ones((n,), dtype=torch.float32, device=device)
    prox = ProximalBatch(
        selected_logps=(cur0 - 0.01).detach(),
        all_logps=torch.log_softmax(logits0 + 0.02, dim=-1).detach(),
    )
    options = RLOOOptions(
        policy_update_enabled=True,
        combat_entropy_weight=0.01,
        tail_barrier_weight=0.02,
        ppo_clip_eps=0.2,
        proximal_weight_clip=2.0,
    )

    # Critic loss inputs
    cfg = CriticConfig(layers=1, readout_layers=0, hl_gauss_bins=bins, value_min=-0.5, value_max=7.5)
    critic = CriticHead(16, 4, heads=2, feed_forward_width=32, config=cfg).to(device)
    v0 = torch.randn((n, bins), device=device, dtype=torch.float32)
    m0 = torch.randn((n, bins), device=device, dtype=torch.float32)
    w0 = torch.randn((n,), device=device, dtype=torch.float32)
    h0 = torch.randn((n,), device=device, dtype=torch.float32)
    meta_cri = torch.stack((
        torch.linspace(-0.5, 7.0, n, device=device),
        torch.linspace(0.0, 6.5, n, device=device),
        (torch.arange(n, device=device) % 2).float(),
        torch.linspace(0.1, 1.0, n, device=device),
        (torch.arange(n, device=device) % 3 != 0).float(),
    ))

    # Avoid slow C++ Inductor cold compile on CPU unless CUDA is active.
    variants = [("compile=0(eager)", "0")]
    if device.type == "cuda":
        variants.append(("compile=1(inductor)", "1"))

    results: list[CaseResult] = []
    ref_pol: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    ref_cri: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    base_pol_ms: float | None = None
    base_cri_ms: float | None = None

    for label, flag in variants:
        with _env_override({"AUTOSPIRE_COMPILE_LOSSES": flag}):
            class _SingleColumn:
                def __getitem__(self, _key: Any) -> torch.Tensor:
                    return meta_pol

            def _run_pol_clean() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                cur = cur0.detach().clone().requires_grad_(True)
                ent = ent0.detach().clone().requires_grad_(True)
                tail = tail0.detach().clone().requires_grad_(True)
                losses = TrainingBatchLosses(
                    log_probs=cur,
                    entropies=ent,
                    choice_counts=choice_counts,
                    tail_barrier=tail,
                    raw_max_gap=diag_ones,
                    softcap_sat=diag_ones,
                    dead_option=diag_ones,
                    strat_multi_mask=diag_ones,
                    all_log_probs=all_lp0,
                )
                total, row, _ = _batch_report(
                    losses,
                    options,
                    reports=_Reports(),
                    debug_validation=False,
                    audit_behavior=False,
                    off_policy=True,
                    at_proximal=False,
                    prepared=prepared,
                    uploaded=cast(DeviceColumns, _SingleColumn()),
                    proximal_batch=prox,
                )
                total.backward()
                assert cur.grad is not None
                return total.detach(), row.detach(), cur.grad.detach()

            def _run_cri() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                v = v0.detach().clone().requires_grad_(True)
                m = m0.detach().clone().requires_grad_(True)
                w = w0.detach().clone().requires_grad_(True)
                h = h0.detach().clone().requires_grad_(True)
                loss, stats = _critic_value_report(critic, CriticOutput(v, m, w, h), cfg, meta_cri, float(n))
                loss.backward()
                assert v.grad is not None
                return loss.detach(), stats.detach(), v.grad.detach()

            pol_out = _run_pol_clean()
            pol_ms, _ = _time_fn(_run_pol_clean, device=device, warmup=warmup, iters=iters)
            cri_out = _run_cri()
            cri_ms, _ = _time_fn(_run_cri, device=device, warmup=warmup, iters=iters)

        if ref_pol is None:
            ref_pol, ref_cri = pol_out, cri_out
            base_pol_ms, base_cri_ms = pol_ms, cri_ms
            err_p = err_c = 0.0
        else:
            assert ref_cri is not None
            err_p = max(_max_abs_diff(a, b) for a, b in zip(pol_out, ref_pol, strict=True))
            err_c = max(_max_abs_diff(a, b) for a, b in zip(cri_out, ref_cri, strict=True))

        results.append(CaseResult(
            group="A9_policy_loss_fb",
            variant=label,
            median_ms=pol_ms,
            speedup_vs_base=(base_pol_ms / pol_ms) if (base_pol_ms is not None and pol_ms > 0) else None,
            max_abs_err=err_p,
            parity_ok=err_p < 1e-4,
            note=f"B={n},K={k_max}",
        ))
        results.append(CaseResult(
            group="A9_critic_loss_fb",
            variant=label,
            median_ms=cri_ms,
            speedup_vs_base=(base_cri_ms / cri_ms) if (base_cri_ms is not None and cri_ms > 0) else None,
            max_abs_err=err_c,
            parity_ok=err_c < 1e-4,
            note=f"B={n},bins={bins}",
        ))
    return results


_BENCHMARKS: dict[str, Callable[..., list[CaseResult]]] = {
    "a5": bench_a5_token_bag,
    "a4_ffn": bench_a4_ffn_save_pre,
    "a4_tile": bench_a4_grouped_tile_sweep,
    "a7": bench_a7_q1_readout,
    "a10": bench_a10_proximal_sparse,
    "a9": bench_a9_compiled_losses,
}


def _print_table(results: list[CaseResult]) -> None:
    print(f"{'Group':<22} {'Variant':<26} {'Median(ms)':>10} {'Speedup':>9} {'Peak(MiB)':>10} {'MaxErr':>10} {'OK':>4}  Note")
    print("-" * 108)
    for r in results:
        spd = f"{r.speedup_vs_base:.2f}x" if r.speedup_vs_base is not None else "-"
        peak = f"{r.peak_mib:.1f}" if r.peak_mib is not None else "-"
        err = f"{r.max_abs_err:.2e}" if r.max_abs_err is not None else "-"
        ok = "PASS" if r.parity_ok else "FAIL"
        print(f"{r.group:<22} {r.variant:<26} {r.median_ms:>10.3f} {spd:>9} {peak:>10} {err:>10} {ok:>4}  {r.note}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Phase 2 operator & kernel A/B benchmark")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--only", default="all", help="Comma-separated subset of: a5,a4_ffn,a4_tile,a7,a10,a9")
    parser.add_argument("--quick", action="store_true", help="Use reduced batch sizes for quick smoke runs")
    parser.add_argument("--json-out", default="", help="Optional path to write raw JSON results")
    args = parser.parse_args(argv)

    device = torch.device(args.device)
    if device.type == "cuda":
        dev_name = torch.cuda.get_device_name(device)
        cc = torch.cuda.get_device_capability(device)
        print(f"Device: {dev_name} (SM{cc[0]}{cc[1]}), PyTorch {torch.__version__}, quick={args.quick}")
    else:
        print(f"Device: {device}, PyTorch {torch.__version__}, quick={args.quick}")

    selected = list(_BENCHMARKS.keys()) if args.only == "all" else [k.strip() for k in args.only.split(",") if k.strip()]
    all_results: list[CaseResult] = []
    for key in selected:
        if key not in _BENCHMARKS:
            raise SystemExit(f"Unknown benchmark key: {key!r}; choices: {', '.join(_BENCHMARKS)}")
        all_results.extend(_BENCHMARKS[key](device, quick=args.quick))

    print()
    _print_table(all_results)
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump([asdict(r) for r in all_results], fh, indent=2)
    return 0 if all(r.parity_ok for r in all_results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
