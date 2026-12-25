"""Differentiable message passing and ragged decision heads on the caller's CUDA stream."""

from __future__ import annotations

import math
from typing import Any

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore

from .actor import root_cdf

_NEG_TWO_LOG_10K = tl.constexpr(-2.0 * math.log(10_000))


def _optional(x: torch.Tensor | None) -> torch.Tensor | None:
    return x.contiguous() if x is not None else None


def _dispatch(op: type[torch.autograd.Function], *args: Any) -> torch.Tensor:
    # Skip autograd bookkeeping in the online actor.
    if torch.is_grad_enabled():
        return op.apply(*args)
    return op.forward(None, *args)


def _accumulator(x: torch.Tensor) -> torch.Tensor:
    return torch.zeros_like(x, dtype=torch.float32)


def _edge_grad(ctx: Any, index: int, values: torch.Tensor) -> torch.Tensor | None:
    # Packed positions and degree weights are constants in the production model.
    return torch.empty_like(values) if ctx.needs_input_grad[index] else None


@triton.jit
def _fold_input(
    X, Targets, Kinds, Positions, Scale, PositionWeight, Out, D: tl.constexpr, BLOCK: tl.constexpr,
    DX=None, DPos=None, DScale=None, DWeight=None,
):
    edge = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BLOCK)
    target = tl.load(Targets + edge).to(tl.int64)
    kind = tl.load(Kinds + edge).to(tl.int64)
    pos = tl.load(Positions + edge)
    x = tl.load(X + target * D + d, d < D, 0.)
    scale = tl.load(Scale + kind * D + d, d < D, 0.).to(tl.float32)
    weight = tl.load(PositionWeight + d, d < D, 0.).to(tl.float32)
    order = 1. + scale + pos * weight
    if DX is None:
        tl.store(Out + edge * D + d, x * order, d < D)
    else:
        grad = tl.load(Out + edge * D + d, d < D, 0.).to(tl.float32)
        dm = grad * x
        tl.atomic_add(DX + target * D + d, grad * order, mask=d < D, sem="relaxed")
        tl.atomic_add(DScale + kind * D + d, dm, mask=d < D, sem="relaxed")
        tl.atomic_add(DWeight + d, dm * pos, mask=d < D, sem="relaxed")
        if DPos is not None:
            tl.store(DPos + edge, tl.sum(dm * weight, axis=0))


class _Fold(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x, targets, kinds, positions, scale, weight, out_dtype=None):
        if ctx is not None:
            ctx.save_for_backward(x, targets, kinds, positions, scale, weight)
        width = x.shape[1]
        out = x.new_empty((len(targets), width), dtype=x.dtype if out_dtype is None else out_dtype)
        if out.numel():
            _fold_input[(len(targets),)](
                x, targets, kinds, positions, scale, weight, out, width, triton.next_power_of_2(width),
            )
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad,) = grad_outputs
        x, targets, kinds, positions, scale, weight = ctx.saved_tensors
        dx, ds, dw = _accumulator(x), _accumulator(scale), _accumulator(weight)
        dp = _edge_grad(ctx, 3, positions)
        width = x.shape[1]
        if grad.numel():
            _fold_input[(len(targets),)](
                x, targets, kinds, positions, scale, weight, grad.contiguous(), width, triton.next_power_of_2(width),
                dx, dp, ds, dw,
            )
        return dx, None, None, dp, ds, dw, None


def fold_input(
    x: torch.Tensor, targets: torch.Tensor, kinds: torch.Tensor, positions: torch.Tensor,
    scale: torch.Tensor, position_weight: torch.Tensor, *, out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    if x.dtype != torch.float32:
        raise ValueError("fold input must be float32")
    return _dispatch(
        _Fold, x.contiguous(), targets.contiguous(), kinds.contiguous(), positions.contiguous(),
        scale.contiguous(), position_weight.contiguous(), out_dtype,
    )


@triton.jit
def _scatter_silu(
    X, Rows, Scale, Kinds, Bias, Out,
    D: tl.constexpr, BLOCK: tl.constexpr, DX=None, DScale=None, DBias=None,
):
    edge = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BLOCK)
    idx = edge * D + d
    row = tl.load(Rows + edge).to(tl.int64) * D + d
    x = tl.load(X + idx, d < D, 0.).to(tl.float32)
    if Bias is not None:
        kind = tl.load(Kinds + edge).to(tl.int64)
        x += tl.load(Bias + kind * D + d, d < D, 0.).to(tl.float32)
    scale = tl.load(Scale + edge)
    sig = tl.sigmoid(x)
    if DX is None:
        tl.atomic_add(Out + row, x * sig * scale, mask=(d < D) & (scale != 0), sem="relaxed")
    else:
        grad = tl.load(Out + row, d < D, 0.)
        dx = grad * scale * sig * (1. + x * (1. - sig))
        tl.store(DX + idx, dx, d < D)
        if DBias is not None:
            tl.atomic_add(DBias + kind * D + d, dx, mask=d < D, sem="relaxed")
        if DScale is not None:
            tl.store(DScale + edge, tl.sum(grad * x * sig, axis=0))


class _Scatter(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x, up, parents, ps, kinds, bias):
        if ctx is not None:
            ctx.save_for_backward(up, parents, ps, kinds, bias)
        if not len(parents) or not x.numel():
            return x
        out = x.clone(memory_format=torch.contiguous_format)
        width = x.shape[1]
        _scatter_silu[(len(parents),)](
            up, parents, ps, kinds, bias, out, width, triton.next_power_of_2(width),
        )
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad,) = grad_outputs
        up, parents, ps, kinds, bias = ctx.saved_tensors
        du = torch.empty_like(up)
        db = _accumulator(bias) if bias is not None else None
        dp = _edge_grad(ctx, 3, ps)
        width = up.shape[1]
        if len(parents) and grad.numel():
            _scatter_silu[(len(parents),)](
                up, parents, ps, kinds, bias, grad.contiguous(), width,
                triton.next_power_of_2(width), du, dp, db,
            )
        return grad, du, None, dp, None, db


def scatter_silu(
    x: torch.Tensor, up: torch.Tensor, parents: torch.Tensor, parent_scale: torch.Tensor, *,
    kinds: torch.Tensor | None = None, bias: torch.Tensor | None = None,
) -> torch.Tensor:
    if x.dtype != torch.float32 or up.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("scatter requires an FP32 accumulator and matching FP32 or BF16 projections")
    return _dispatch(
        _Scatter, x, up.contiguous(), parents.contiguous(),
        parent_scale.contiguous(), _optional(kinds), _optional(bias),
    )


@triton.jit
def _pad_roots(LogP, Starts, Padded, width, size, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = i // width
    start = tl.load(Starts + row, i < size, 0)
    stop = tl.load(Starts + row + 1, i < size, 0)
    source = start + i % width
    value = tl.load(LogP + source, source < stop, -float("inf"))
    tl.store(Padded + i, value, i < size)


@triton.jit
def _draw_roots(CDF, Uniforms, Starts, LogP, Ordinals, Selected, width, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    start = tl.load(Starts + row)
    stop = tl.load(Starts + row + 1)
    u = tl.load(Uniforms + row)
    if u < 0.0:
        # A negative draw selects the first maximum, including ties across tiles.
        best = -float("inf")
        index = 0
        for base in range(0, width, BLOCK):
            col = base + tl.arange(0, BLOCK)
            scores = tl.load(LogP + start + col, col < stop - start, -float("inf"))
            value, offset = tl.max(scores, axis=0, return_indices=True, return_indices_tie_break_left=True)
            index = tl.where(value > best, base + offset, index)
            best = tl.maximum(best, value)
    else:
        count = 0
        for base in range(0, width, BLOCK):
            col = base + tl.arange(0, BLOCK)
            cdf = tl.load(CDF + row * width + col, col < width, float("inf"))
            count += tl.sum((cdf <= u).to(tl.int32), axis=0)
        index = tl.minimum(count, stop - start - 1).to(tl.int32)
    tl.store(Ordinals + row, index)
    tl.store(Selected + row, tl.load(LogP + start + index))


def sample_roots(
    logp: torch.Tensor, uniforms: torch.Tensor, starts: torch.Tensor, width: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a contiguous batch with the same CDF and thresholds as eager sampling."""
    rows = len(uniforms)
    if width == 1:
        return torch.zeros(rows, device=logp.device, dtype=torch.int32), logp
    if len(logp) == rows * width:
        padded = logp.view(rows, width)
    else:
        padded = logp.new_empty((rows, width))
        _pad_roots[(triton.cdiv(padded.numel(), 128),)](logp, starts, padded, width, padded.numel(), 128)
    cdf, thresholds = root_cdf(padded, uniforms)
    ordinals = torch.empty(rows, device=logp.device, dtype=torch.long)
    selected = logp.new_empty(rows)
    _draw_roots[(rows,)](cdf, thresholds, starts, logp, ordinals, selected, width, 128)
    return ordinals, selected


@triton.jit
def _root_pairs(
    Context, Keys, Operations, Roles, Scalar, Position, Pairs, Arguments, Out,
    D: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BLOCK)
    mask = d < D
    fields = Pairs + 4 * row
    op = tl.load(fields).to(tl.int64)
    summary = tl.load(fields + 1).to(tl.int64)
    first = tl.load(fields + 2)
    stop = tl.load(fields + 3)
    action = tl.load(Operations + op * D + d, mask, 0.).to(tl.float32)
    for j in range(first, stop):
        j64 = tl.cast(j, tl.int64)
        kind = tl.load(Arguments + 3 * j64)
        role = tl.load(Arguments + 3 * j64 + 1).to(tl.int64)
        value = tl.load(Arguments + 3 * j64 + 2)
        if kind == 0:
            operand = tl.load(Context + value.to(tl.int64) * D + d, mask, 0.).to(tl.float32)
        elif kind == 1:
            operand = tl.load(Keys + value.to(tl.int64) * D + d, mask, 0.).to(tl.float32)
        elif kind == 2:
            v = value.to(tl.float32)
            mag = tl.log(1.0 + tl.abs(v))
            sv = tl.where(v >= 0.0, mag, -mag)
            operand = sv * tl.load(Scalar + d, mask, 0.).to(tl.float32)
        else:
            angle = value * tl.exp((d // 2).to(tl.float32) * (_NEG_TWO_LOG_10K / D))
            embedding = tl.where(d % 2 == 0, tl.sin(angle), tl.cos(angle))
            operand = embedding * tl.load(Position + d, mask, 0.).to(tl.float32)
        action += tl.load(Roles + role * D + d, mask, 0.).to(tl.float32) + operand
    dst = Out + row * 2 * D + d
    tl.store(dst, action, mask)
    tl.store(dst + D, tl.load(Context + summary * D + d, mask, 0.), mask)


def root_pairs(
    context: torch.Tensor, keys: torch.Tensor, operations: torch.Tensor, roles: torch.Tensor,
    scalar: torch.Tensor, position: torch.Tensor, pairs: torch.Tensor, arguments: torch.Tensor,
) -> torch.Tensor:
    """Assemble one [action, summary] row per program, without an operand scatter."""
    width = context.shape[1]
    rows = pairs.numel() // 4
    out = context.new_empty((rows, 2 * width), dtype=torch.float32)
    _root_pairs[(rows,)](
        context.contiguous(), keys.contiguous(), operations, roles, scalar, position, pairs, arguments,
        out, width, triton.next_power_of_2(width),
    )
    return out


@triton.jit
def _static_log_softmax_sample(
    Scores, Uniforms, Starts, Ordinals, Selected,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    start = tl.load(Starts + row)
    stop = tl.load(Starts + row + 1)
    seg_len = stop - start
    if seg_len <= 1:
        tl.store(Ordinals + row, 0)
        tl.store(Selected + row, 0.0)
        return

    u_f32 = tl.load(Uniforms + row)

    # Pass 1: max score and leftmost argmax (for greedy and log-softmax stability).
    best_val = -float("inf")
    best_idx = 0
    for base in range(0, seg_len, BLOCK):
        col = base + tl.arange(0, BLOCK)
        mask = col < seg_len
        s = tl.load(Scores + start + col, mask=mask, other=-float("inf"))
        val, off = tl.max(s, axis=0, return_indices=True, return_indices_tie_break_left=True)
        best_idx = tl.where(val > best_val, base + off, best_idx)
        best_val = tl.maximum(best_val, val)

    # Pass 2: FP64 sum_exp for both log-sum-exp and exact FP64 CDF total mass (eliminates Pass 3a).
    sum_exp = tl.full((), 0.0, dtype=tl.float64)
    for base in range(0, seg_len, BLOCK):
        col = base + tl.arange(0, BLOCK)
        mask = col < seg_len
        s = tl.load(Scores + start + col, mask=mask, other=-float("inf"))
        p64 = tl.where(mask, tl.exp(s - best_val).to(tl.float64), 0.0)
        sum_exp += tl.sum(p64, axis=0)
    lse = best_val + tl.log(sum_exp.to(tl.float32))

    if u_f32 < -0.5:
        tl.store(Ordinals + row, best_idx)
        tl.store(Selected + row, best_val - lse)
        return

    u64 = u_f32.to(tl.float64)
    u64 = tl.where((u64 < 0.0) & (u64 >= -0.5), u64 + 1.0, u64)
    threshold = u64 * sum_exp

    # Pass 3: FP64 prefix-sum CDF count matching _draw_roots (exp(s - best_val) scales both sides identically).
    running = tl.full((), 0.0, dtype=tl.float64)
    count = 0
    for base in range(0, seg_len, BLOCK):
        col = base + tl.arange(0, BLOCK)
        mask = col < seg_len
        s = tl.load(Scores + start + col, mask=mask, other=-float("inf"))
        p64 = tl.where(mask, tl.exp(s - best_val).to(tl.float64), 0.0)
        cdf_tile = running + tl.cumsum(p64, axis=0)
        count += tl.sum(tl.where(mask, (cdf_tile <= threshold).to(tl.int32), 0), axis=0)
        running += tl.sum(p64, axis=0)

    index = tl.minimum(count, seg_len - 1)
    sel_logp = tl.load(Scores + start + index) - lse
    tl.store(Ordinals + row, index)
    tl.store(Selected + row, sel_logp)


def static_log_softmax_sample(
    scores: torch.Tensor, uniforms: torch.Tensor, starts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CUDA-Graph-safe O(seg_len) fused segment log_softmax + FP64 strict-CDF sampling."""
    rows = uniforms.numel()
    ordinals = torch.empty(rows, device=scores.device, dtype=torch.long)
    selected = scores.new_empty(rows)
    if rows > 0:
        _static_log_softmax_sample[(rows,)](
            scores.contiguous(), uniforms.contiguous(), starts.contiguous(), ordinals, selected,
            BLOCK=128,
        )
    return ordinals, selected


@triton.jit
def _bag_sum(Indices, Weight, Offsets, Coefficients, Out, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BLOCK)
    start = tl.load(Offsets + row)
    stop = tl.load(Offsets + row + 1)
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    # Keep CSR order and reduce in FP32. Repeated terminal offsets write exact
    # zeros without touching the unused tail of fixed-capacity actor buffers.
    for i in range(start, stop):
        index = tl.load(Indices + i).to(tl.int64)
        value = tl.load(Weight + index * D + d, d < D, 0.0).to(tl.float32)
        if Coefficients is not None:
            scale = tl.load(Coefficients + i).to(Weight.dtype.element_ty).to(tl.float32)
            value = value * scale
        acc += value
    tl.store(Out + row * D + d, acc, d < D)


def static_embedding_bag(
    indices: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    per_sample_weights: torch.Tensor | None = None,
) -> torch.Tensor:
    """Inference-only CSR sum over fixed-capacity actor buckets with a terminal offset."""
    rows, width = offsets.numel() - 1, weight.shape[1]
    out = weight.new_empty((rows, width))
    if out.numel():
        _bag_sum[(rows,)](
            indices.contiguous(),
            weight.contiguous(),
            offsets.contiguous(),
            None if per_sample_weights is None else per_sample_weights.contiguous(),
            out,
            width,
            triton.next_power_of_2(width),
            num_warps=1 if width <= 256 else 4,
        )
    return out


@triton.jit
def _dual_bag_sum(
    Indices, Weight, Offsets, NumericMask, Coefficients, OutDisc, OutNum,
    D: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BLOCK)
    mask = d < D
    start = tl.load(Offsets + row)
    stop = tl.load(Offsets + row + 1)
    acc_disc = tl.full((BLOCK,), 0.0, tl.float32)
    acc_num = tl.full((BLOCK,), 0.0, tl.float32)
    # Keep CSR order and split discrete/numeric sums in FP32 in one pass.
    for i in range(start, stop):
        index = tl.load(Indices + i).to(tl.int64)
        value = tl.load(Weight + index * D + d, mask, 0.0).to(tl.float32)
        if Coefficients is not None:
            scale = tl.load(Coefficients + i).to(Weight.dtype.element_ty).to(tl.float32)
            value = value * scale
        is_num = tl.load(NumericMask + index) != 0
        acc_num += tl.where(is_num, value, 0.0)
        acc_disc += tl.where(is_num, 0.0, value)
    dst = row * D + d
    tl.store(OutDisc + dst, acc_disc, mask)
    tl.store(OutNum + dst, acc_num, mask)


def static_dual_embedding_bag(
    indices: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    numeric_mask: torch.Tensor,
    per_sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass CSR embedding bag splitting discrete and numeric channels."""
    rows = max(0, offsets.numel() - 1)
    width = weight.shape[1]
    out_disc = weight.new_empty((rows, width))
    out_num = weight.new_empty((rows, width))
    if out_disc.numel():
        mask_c = numeric_mask.contiguous()
        if mask_c.dtype == torch.bool:
            mask_c = mask_c.view(torch.uint8)
        _dual_bag_sum[(rows,)](
            indices.contiguous(),
            weight.contiguous(),
            offsets.contiguous(),
            mask_c,
            None if per_sample_weights is None else per_sample_weights.contiguous(),
            out_disc,
            out_num,
            width,
            triton.next_power_of_2(width),
            num_warps=1 if width <= 256 else 4,
        )
    return out_disc, out_num


@triton.jit
def _dual_bag_bwd(
    Indices, Offsets, NumericMask, Coefficients, GradDisc, GradNum, DWeight,
    D: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    start = tl.load(Offsets + row)
    stop = tl.load(Offsets + row + 1)
    if start >= stop:
        return
    d = tl.arange(0, BLOCK)
    mask = d < D
    g_disc = tl.load(GradDisc + row * D + d, mask, 0.0).to(tl.float32)
    g_num = tl.load(GradNum + row * D + d, mask, 0.0).to(tl.float32)
    for i in range(start, stop):
        index = tl.load(Indices + i).to(tl.int64)
        is_num = tl.load(NumericMask + index) != 0
        g = tl.where(is_num, g_num, g_disc)
        if Coefficients is not None:
            scale = tl.load(Coefficients + i).to(GradDisc.dtype.element_ty).to(tl.float32)
            g = g * scale
        tl.atomic_add(DWeight + index * D + d, g, mask=mask)


class _DualEmbeddingBag(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        indices: torch.Tensor,
        weight: torch.Tensor,
        offsets: torch.Tensor,
        numeric_mask: torch.Tensor,
        per_sample_weights: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        indices_c = indices.contiguous()
        offsets_c = offsets.contiguous()
        mask_c = numeric_mask.contiguous()
        if mask_c.dtype == torch.bool:
            mask_c = mask_c.view(torch.uint8)
        coeffs_c = None if per_sample_weights is None else per_sample_weights.contiguous()
        out_disc, out_num = static_dual_embedding_bag(indices_c, weight, offsets_c, mask_c, coeffs_c)
        ctx.save_for_backward(indices_c, offsets_c, mask_c, coeffs_c)
        ctx.table_size = weight.shape[0]
        ctx.weight_dtype = weight.dtype
        return out_disc, out_num

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[None, torch.Tensor, None, None, None]:
        grad_disc, grad_num = grad_outputs
        indices_c, offsets_c, mask_c, coeffs_c = ctx.saved_tensors
        rows = max(0, offsets_c.numel() - 1)
        width = grad_disc.shape[1]
        dw = torch.zeros((ctx.table_size, width), device=grad_disc.device, dtype=torch.float32)
        if rows and width:
            _dual_bag_bwd[(rows,)](
                indices_c,
                offsets_c,
                mask_c,
                coeffs_c,
                grad_disc.contiguous(),
                grad_num.contiguous(),
                dw,
                width,
                triton.next_power_of_2(width),
                num_warps=1 if width <= 256 else 4,
            )
        return None, dw.to(ctx.weight_dtype), None, None, None


def dual_embedding_bag(
    indices: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    numeric_mask: torch.Tensor,
    per_sample_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable single-pass CSR embedding bag splitting discrete and numeric channels."""
    if torch.is_grad_enabled() and weight.requires_grad:
        return _DualEmbeddingBag.apply(indices, weight, offsets, numeric_mask, per_sample_weights)
    return static_dual_embedding_bag(indices, weight, offsets, numeric_mask, per_sample_weights)
