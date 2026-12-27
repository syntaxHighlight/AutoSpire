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
    scale = tl.load(Scale + edge)
    if DX is None:  # noqa: SIM102
        if scale == 0.0:
            return
    d = tl.arange(0, BLOCK)
    idx = edge * D + d
    row = tl.load(Rows + edge).to(tl.int64) * D + d
    x = tl.load(X + idx, d < D, 0.).to(tl.float32)
    if Bias is not None:
        kind = tl.load(Kinds + edge).to(tl.int64)
        x += tl.load(Bias + kind * D + d, d < D, 0.).to(tl.float32)
    sig = tl.sigmoid(x)
    if DX is None:
        tl.atomic_add(Out + row, x * sig * scale, mask=d < D, sem="relaxed")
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
    def forward(ctx: Any, x, up, parents, ps, kinds, bias, inplace: bool = False):
        if ctx is not None:
            ctx.save_for_backward(up, parents, ps, kinds, bias)
        if not len(parents) or not x.numel():
            return x
        out = x if (inplace and ctx is None and x.is_contiguous()) else x.clone(memory_format=torch.contiguous_format)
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
        return grad, du, None, dp, None, db, None


def scatter_silu(
    x: torch.Tensor, up: torch.Tensor, parents: torch.Tensor, parent_scale: torch.Tensor, *,
    kinds: torch.Tensor | None = None, bias: torch.Tensor | None = None, inplace: bool = False,
) -> torch.Tensor:
    if x.dtype != torch.float32 or up.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("scatter requires an FP32 accumulator and matching FP32 or BF16 projections")
    use_inplace = inplace and not torch.is_grad_enabled()
    return _dispatch(
        _Scatter, x, up.contiguous(), parents.contiguous(),
        parent_scale.contiguous(), _optional(kinds), _optional(bias), use_inplace,
    )


@triton.jit
def _weighted_scatter_add_fwd(
    Src, Dst, Weights, Out,
    D: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    w = tl.load(Weights + row).to(tl.float32)
    if w == 0.0:
        return
    dst = tl.load(Dst + row).to(tl.int64)
    d = tl.arange(0, BLOCK)
    mask = d < D
    val = tl.load(Src + row * D + d, mask, 0.0).to(tl.float32)
    tl.atomic_add(Out + dst * D + d, val * w, mask=mask, sem="relaxed")


@triton.jit
def _weighted_scatter_add_bwd(
    Src, Dst, Weights, GradOut, DSrc, DWeights,
    D: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    w = tl.load(Weights + row).to(tl.float32)
    d = tl.arange(0, BLOCK)
    mask = d < D
    if w == 0.0:
        if DSrc is not None:
            tl.store(DSrc + row * D + d, tl.zeros((BLOCK,), dtype=tl.float32), mask)
        if DWeights is not None:
            dst = tl.load(Dst + row).to(tl.int64)
            go = tl.load(GradOut + dst * D + d, mask, 0.0).to(tl.float32)
            val = tl.load(Src + row * D + d, mask, 0.0).to(tl.float32)
            tl.store(DWeights + row, tl.sum(go * val, axis=0))
        return
    dst = tl.load(Dst + row).to(tl.int64)
    go = tl.load(GradOut + dst * D + d, mask, 0.0).to(tl.float32)
    if DSrc is not None:
        tl.store(DSrc + row * D + d, go * w, mask)
    if DWeights is not None:
        val = tl.load(Src + row * D + d, mask, 0.0).to(tl.float32)
        tl.store(DWeights + row, tl.sum(go * val, axis=0))


class _WeightedScatterAdd(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, src: torch.Tensor, dst_indices: torch.Tensor, weights: torch.Tensor, out_rows: int,
    ) -> torch.Tensor:
        if ctx is not None:
            ctx.save_for_backward(src, dst_indices, weights)
        rows, width = src.shape
        out = torch.zeros((out_rows, width), dtype=torch.float32, device=src.device)
        if rows and width:
            _weighted_scatter_add_fwd[(rows,)](
                src, dst_indices, weights, out, width, triton.next_power_of_2(width),
                num_warps=1 if width <= 256 else 4,
            )
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor | None, None, torch.Tensor | None, None]:
        (grad_out,) = grad_outputs
        src, dst_indices, weights = ctx.saved_tensors
        dsrc = torch.empty_like(src) if ctx.needs_input_grad[0] else None
        dw = _edge_grad(ctx, 2, weights)
        rows, width = src.shape
        if rows and width and (dsrc is not None or dw is not None):
            _weighted_scatter_add_bwd[(rows,)](
                src, dst_indices, weights, grad_out.contiguous(), dsrc, dw,
                width, triton.next_power_of_2(width),
                num_warps=1 if width <= 256 else 4,
            )
        return dsrc, None, dw, None


def weighted_scatter_add(
    src: torch.Tensor, dst_indices: torch.Tensor, weights: torch.Tensor, out_rows: int,
) -> torch.Tensor:
    """CUDA-Graph-safe weighted scatter-add skipping zero-weight rows before atomic_add."""
    if src.ndim != 2:
        raise ValueError(f"weighted_scatter_add expects 2D src, got {tuple(src.shape)}")
    if src.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"weighted_scatter_add requires float32 or bfloat16 src, got {src.dtype}")
    return _dispatch(
        _WeightedScatterAdd,
        src.contiguous(),
        dst_indices.contiguous(),
        weights.contiguous(),
        out_rows,
    )


@triton.jit
def _owner_scatter_add_inplace(
    Out, Rows, Tags, Slots, Pos,
    TagPerm, TagEmb, TagWeight, RelScale, RelBias, PosWeight,
    skip_row, NUM_TAGS: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr,
):
    edge = tl.program_id(0).to(tl.int64)
    row = tl.load(Rows + edge).to(tl.int64)
    if (skip_row >= 0) & (row == skip_row):
        return
    tag = tl.load(Tags + edge).to(tl.int64)
    rem = tag % NUM_TAGS
    tag_mod = tl.where(rem < 0, rem + NUM_TAGS, rem)
    mapped = tl.load(TagPerm + tag_mod).to(tl.int64)
    slot = tl.load(Slots + edge).to(tl.int64)
    pos = tl.load(Pos + edge).to(tl.float32)

    d = tl.arange(0, BLOCK)
    mask = d < D
    base_tag = tl.load(TagEmb + mapped * D + d, mask, 0.0).to(tl.float32)
    tag_w = tl.load(TagWeight + d, mask, 0.0).to(tl.float32)
    rel_s = tl.load(RelScale + slot * D + d, mask, 0.0).to(tl.float32)
    rel_b = tl.load(RelBias + slot * D + d, mask, 0.0).to(tl.float32)
    pos_w = tl.load(PosWeight + d, mask, 0.0).to(tl.float32)
    msg = base_tag * (tag_w + rel_s) + rel_b + pos * pos_w
    tl.atomic_add(Out + row * D + d, msg, mask=mask, sem="relaxed")


def owner_scatter_add_inplace(
    out: torch.Tensor,
    rows: torch.Tensor,
    tags: torch.Tensor,
    slots: torch.Tensor,
    pos: torch.Tensor,
    tag_perm: torch.Tensor,
    tag_emb: torch.Tensor,
    tag_weight: torch.Tensor,
    rel_scale: torch.Tensor,
    rel_bias: torch.Tensor,
    pos_weight: torch.Tensor,
    *,
    skip_row: int = -1,
) -> torch.Tensor:
    """Fused no-grad owner binding scatter-add directly into FP32 ``out``, skipping ``skip_row``."""
    if out.dtype != torch.float32 or not out.is_contiguous():
        raise ValueError("owner_scatter_add_inplace requires a contiguous float32 output tensor")
    edges = rows.numel()
    width = out.shape[1]
    if edges and width:
        _owner_scatter_add_inplace[(edges,)](
            out,
            rows.contiguous(),
            tags.contiguous(),
            slots.contiguous(),
            pos.contiguous(),
            tag_perm.contiguous(),
            tag_emb.contiguous(),
            tag_weight.contiguous(),
            rel_scale.contiguous(),
            rel_bias.contiguous(),
            pos_weight.contiguous(),
            int(skip_row),
            int(tag_perm.shape[0]),
            width,
            triton.next_power_of_2(width),
            num_warps=1 if width <= 256 else 4,
        )
    return out


def _norm_tile(width: int) -> tuple[int, int, int]:
    block = triton.next_power_of_2(width)
    rows = max(1, min(16, 2048 // block))
    warps = 2 if block <= 64 else (4 if block <= 1024 else 8)
    return block, rows, warps


@triton.jit
def _grouped_rms_norm_fwd(
    X, Weight, RowExperts, Out, Eps, N,
    D: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr,
):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    col = tl.arange(0, BLOCK)
    row_mask = row < N
    col_mask = col < D
    mask = row_mask[:, None] & col_mask[None, :]
    idx = row.to(tl.int64)[:, None] * D + col[None, :]
    x = tl.load(X + idx, mask, 0.0).to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, axis=1) / D + Eps)
    exp = tl.load(RowExperts + row, row_mask, 0).to(tl.int64)
    w = tl.load(Weight + exp[:, None] * D + col[None, :], mask, 0.0).to(tl.float32)
    tl.store(Out + idx, x * scale[:, None] * w, mask)


def grouped_rms_norm_fwd(
    x: torch.Tensor,
    weight: torch.Tensor,
    row_experts: torch.Tensor,
    eps: float,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Per-row-expert RMSNorm in FP32 registers (inference-only, CUDA-Graph-safe)."""
    shape = x.shape
    width = shape[-1]
    x_2d = x.contiguous().reshape(-1, width)
    n = x_2d.shape[0]
    target_dtype = x.dtype if out_dtype is None else out_dtype
    out = x_2d.new_empty((n, width), dtype=target_dtype)
    if n and width:
        block, rows, warps = _norm_tile(width)
        _grouped_rms_norm_fwd[(triton.cdiv(n, rows),)](
            x_2d, weight.contiguous(), row_experts.contiguous(), out, eps, n,
            width, block, rows, num_warps=warps,
        )
    return out.reshape(shape)


@triton.jit
def _grouped_qk_rms_norm_fwd(
    QKV, QWeight, KWeight, RowExperts, Out, QEps, KEps, T,
    H: tl.constexpr, D: tl.constexpr, BLOCK: tl.constexpr, ROWS_T: tl.constexpr,
    COPY_V: tl.constexpr,
):
    t = tl.program_id(0) * ROWS_T + tl.arange(0, ROWS_T)
    h = tl.program_id(1).to(tl.int64)
    col = tl.arange(0, BLOCK)
    t_mask = t < T
    col_mask = col < D
    mask = t_mask[:, None] & col_mask[None, :]
    q_idx = (t.to(tl.int64) * (3 * H) + h)[:, None] * D + col[None, :]
    k_idx = q_idx + H * D

    exp = tl.load(RowExperts + t, t_mask, 0).to(tl.int64)
    w_idx = exp[:, None] * D + col[None, :]

    qw = tl.load(QWeight + w_idx, mask, 0.0).to(tl.float32)
    q = tl.load(QKV + q_idx, mask, 0.0).to(tl.float32)
    q_scale = tl.rsqrt(tl.sum(q * q, axis=1) / D + QEps)
    tl.store(Out + q_idx, q * q_scale[:, None] * qw, mask)

    kw = tl.load(KWeight + w_idx, mask, 0.0).to(tl.float32)
    k = tl.load(QKV + k_idx, mask, 0.0).to(tl.float32)
    k_scale = tl.rsqrt(tl.sum(k * k, axis=1) / D + KEps)
    tl.store(Out + k_idx, k * k_scale[:, None] * kw, mask)

    if COPY_V:
        v_idx = q_idx + 2 * H * D
        v = tl.load(QKV + v_idx, mask, 0.0)
        tl.store(Out + v_idx, v, mask)


def grouped_qk_rms_norm_fwd(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    row_experts: torch.Tensor,
    q_eps: float,
    k_eps: float,
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """Apply per-row-expert RMSNorm to packed Q and K in [T, 3, H, D] while preserving V."""
    if qkv.ndim != 4 or qkv.shape[1] != 3:
        raise ValueError(f"grouped_qk_rms_norm_fwd expects [T, 3, H, D], got {tuple(qkv.shape)}")
    t_dim, _, h_dim, d_dim = qkv.shape
    qkv_c = qkv.contiguous()
    out = qkv_c if inplace else torch.empty_like(qkv_c)
    if t_dim and h_dim and d_dim:
        block, rows_t, warps = _norm_tile(d_dim)
        _grouped_qk_rms_norm_fwd[(triton.cdiv(t_dim, rows_t), h_dim)](
            qkv_c, q_weight.contiguous(), k_weight.contiguous(), row_experts.contiguous(),
            out, q_eps, k_eps, t_dim, h_dim, d_dim, block, rows_t, not inplace,
            num_warps=warps,
        )
    return out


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
            sw = tl.load(Scalar + role * D + d, mask, 0.).to(tl.float32)
            operand = sv * sw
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
    """Assemble one [action, summary] row per program using 2D [num_roles, width] scalar weights."""
    width = context.shape[1]
    if scalar.ndim != 2 or scalar.shape != roles.shape:
        raise ValueError(f"2D scalar weight shape {tuple(scalar.shape)} must match roles {tuple(roles.shape)}")
    rows = pairs.numel() // 4
    out = context.new_empty((rows, 2 * width), dtype=torch.float32)
    if rows and width:
        _root_pairs[(rows,)](
            context.contiguous(), keys.contiguous(), operations, roles,
            scalar.contiguous(), position, pairs, arguments,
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
        # Summary-only replays transfer only ordinals. Never let a non-finite
        # or positive logp produce a valid action in that mode.
        greedy_logp = best_val - lse
        valid = (greedy_logp > -float("inf")) & (greedy_logp <= 0.0)
        tl.store(Ordinals + row, tl.where(valid, best_idx, -1))
        tl.store(Selected + row, greedy_logp)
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
    valid = (sel_logp > -float("inf")) & (sel_logp <= 0.0)
    tl.store(Ordinals + row, tl.where(valid, index, -1))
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
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-pass CSR embedding bag splitting discrete and numeric channels.

    Reads ``weight`` rows directly in FP32 registers (supporting both FP32 training
    weights and BF16 frozen inference weights) and writes outputs in ``out_dtype``
    (defaulting to ``weight.dtype``).
    """
    rows = max(0, offsets.numel() - 1)
    width = weight.shape[1]
    target_dtype = weight.dtype if out_dtype is None else out_dtype
    out_disc = weight.new_empty((rows, width), dtype=target_dtype)
    out_num = weight.new_empty((rows, width), dtype=target_dtype)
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
    D: tl.constexpr, BLOCK: tl.constexpr, WEIGHT_BF16: tl.constexpr = False,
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
            scale = tl.load(Coefficients + i)
            if WEIGHT_BF16:
                scale = scale.to(tl.bfloat16)
            g = g * scale.to(tl.float32)
        tl.atomic_add(DWeight + index * D + d, g, mask=mask, sem="relaxed")


class _DualEmbeddingBag(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        indices: torch.Tensor,
        weight: torch.Tensor,
        offsets: torch.Tensor,
        numeric_mask: torch.Tensor,
        per_sample_weights: torch.Tensor | None,
        out_dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        indices_c = indices.contiguous()
        offsets_c = offsets.contiguous()
        mask_c = numeric_mask.contiguous()
        if mask_c.dtype == torch.bool:
            mask_c = mask_c.view(torch.uint8)
        coeffs_c = None if per_sample_weights is None else per_sample_weights.contiguous()
        out_disc, out_num = static_dual_embedding_bag(
            indices_c, weight, offsets_c, mask_c, coeffs_c, out_dtype=out_dtype,
        )
        ctx.save_for_backward(indices_c, offsets_c, mask_c, coeffs_c)
        ctx.table_size = weight.shape[0]
        ctx.weight_dtype = weight.dtype
        return out_disc, out_num

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[None, torch.Tensor, None, None, None, None]:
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
                WEIGHT_BF16=ctx.weight_dtype == torch.bfloat16,
                num_warps=1 if width <= 256 else 4,
            )
        # Avoid a full-table FP32->BF16->FP32 round-trip when training directly on FP32 weights.
        dw_out = dw if ctx.weight_dtype == torch.float32 else dw.to(ctx.weight_dtype)
        return None, dw_out, None, None, None, None


def dual_embedding_bag(
    indices: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    numeric_mask: torch.Tensor,
    per_sample_weights: torch.Tensor | None = None,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable single-pass CSR embedding bag splitting discrete and numeric channels."""
    if per_sample_weights is not None and per_sample_weights.requires_grad:
        raise ValueError("dual_embedding_bag does not support gradients for per_sample_weights")
    if torch.is_grad_enabled() and weight.requires_grad:
        return _DualEmbeddingBag.apply(
            indices, weight, offsets, numeric_mask, per_sample_weights, out_dtype,
        )
    return static_dual_embedding_bag(
        indices, weight, offsets, numeric_mask, per_sample_weights, out_dtype=out_dtype,
    )
