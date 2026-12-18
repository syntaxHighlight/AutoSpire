"""Differentiable message passing and ragged decision heads on the caller's CUDA stream."""

from __future__ import annotations

from typing import Any

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore
from triton.language.extra.cuda import libdevice  # type: ignore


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
    edge = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    target = tl.load(Targets + edge)
    kind = tl.load(Kinds + edge)
    pos = tl.load(Positions + edge)
    x = tl.load(X + target * D + d, d < D, 0.)
    scale = tl.load(Scale + kind * D + d, d < D, 0.).to(tl.float32)
    weight = tl.load(PositionWeight + d, d < D, 0.).to(tl.float32)
    order = 1. + scale + pos * weight
    if DX is None:
        tl.store(Out + edge * D + d, x * order, d < D)
    else:
        grad = tl.load(Out + edge * D + d, d < D, 0.)
        dm = grad * x
        tl.atomic_add(DX + target * D + d, grad * order, mask=d < D, sem="relaxed")
        tl.atomic_add(DScale + kind * D + d, dm, mask=d < D, sem="relaxed")
        tl.atomic_add(DWeight + d, dm * pos, mask=d < D, sem="relaxed")
        if DPos is not None:
            tl.store(DPos + edge, tl.sum(dm * weight, axis=0))


class _Fold(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x, targets, kinds, positions, scale, weight):
        if ctx is not None:
            ctx.save_for_backward(x, targets, kinds, positions, scale, weight)
        width = x.shape[1]
        out = x.new_empty((len(targets), width))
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
        return dx, None, None, dp, ds, dw


def fold_input(
    x: torch.Tensor, targets: torch.Tensor, kinds: torch.Tensor, positions: torch.Tensor,
    scale: torch.Tensor, position_weight: torch.Tensor,
) -> torch.Tensor:
    if x.dtype != torch.float32:
        raise ValueError("fold input must be float32")
    return _dispatch(
        _Fold, x.contiguous(), targets.contiguous(), kinds.contiguous(), positions.contiguous(),
        scale.contiguous(), position_weight.contiguous(),
    )


@triton.jit
def _silu_edge(X, Rows, Scale, Kinds, Bias, Out, DX, DScale, DBias, D: tl.constexpr, BLOCK: tl.constexpr):
    edge = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    idx = edge * D + d
    row = tl.load(Rows + edge) * D + d
    x = tl.load(X + idx, d < D, 0.).to(tl.float32)
    if Bias is not None:
        kind = tl.load(Kinds + edge)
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


@triton.jit
def _scatter_silu(
    Up, Down, Parents, Children, ParentScale, ChildScale, Kinds, Bias, Out,
    D: tl.constexpr, BLOCK: tl.constexpr, DUp=None, DDown=None, DP=None, DC=None, DBias=None,
):
    _silu_edge(Up, Parents, ParentScale, Kinds, Bias, Out, DUp, DP, DBias, D, BLOCK)
    if Down is not None:
        _silu_edge(Down, Children, ChildScale, None, None, Out, DDown, DC, None, D, BLOCK)


class _Scatter(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x, up, down, parents, children, ps, cs, kinds, bias):
        if ctx is not None:
            ctx.save_for_backward(up, down, parents, children, ps, cs, kinds, bias)
        if not len(parents) or not x.numel():
            return x
        update = torch.zeros_like(x, memory_format=torch.contiguous_format)
        width = x.shape[1]
        _scatter_silu[(len(parents),)](
            up, down, parents, children, ps, cs, kinds, bias, update, width, triton.next_power_of_2(width),
        )
        return x + update

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad,) = grad_outputs
        up, down, parents, children, ps, cs, kinds, bias = ctx.saved_tensors
        du = torch.empty_like(up)
        dd = torch.empty_like(down) if down is not None else None
        db = _accumulator(bias) if bias is not None else None
        dp, dc = _edge_grad(ctx, 5, ps), _edge_grad(ctx, 6, cs)
        width = up.shape[1]
        if len(parents) and grad.numel():
            _scatter_silu[(len(parents),)](
                up, down, parents, children, ps, cs, kinds, bias, grad.contiguous(), width,
                triton.next_power_of_2(width), du, dd, dp, dc, db,
            )
        return grad, du, dd, None, None, dp, dc, None, db


def scatter_silu(
    x: torch.Tensor, up: torch.Tensor, parents: torch.Tensor, parent_scale: torch.Tensor, *,
    kinds: torch.Tensor | None = None, bias: torch.Tensor | None = None,
    down: torch.Tensor | None = None, children: torch.Tensor | None = None, child_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    if x.dtype != torch.float32 or up.dtype not in (torch.float32, torch.bfloat16) or (down is not None and down.dtype != up.dtype):
        raise ValueError("scatter requires an FP32 accumulator and matching FP32 or BF16 projections")
    return _dispatch(
        _Scatter, x, up.contiguous(), _optional(down), parents.contiguous(), _optional(children),
        parent_scale.contiguous(), _optional(child_scale), _optional(kinds), _optional(bias),
    )


@triton.jit
def _add_owner_tags(X, Rows, Tags, Table, Weight, D: tl.constexpr, BLOCK: tl.constexpr):
    edge = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    row = tl.load(Rows + edge)
    tag = tl.load(Tags + edge)
    value = tl.load(Table + tag * D + d, d < D, 0.)
    weight = tl.load(Weight + d, d < D, 0.).to(tl.float32)
    # A child can also own other entities and receive more than one tag.
    tl.atomic_add(X + row * D + d, value * weight, mask=d < D, sem="relaxed")


def add_owner_tags_(
    x: torch.Tensor, rows: torch.Tensor, tags: torch.Tensor, table: torch.Tensor, weight: torch.Tensor,
) -> None:
    """Apply tags to the caller's private contiguous FP32 inference buffer."""
    if not len(rows) or not x.numel():
        return
    if x.dtype != torch.float32 or not x.is_contiguous():
        raise ValueError("owner tag updates require a contiguous float32 scene")
    width = x.shape[1]
    _add_owner_tags[(len(rows),)](
        x, rows.contiguous(), tags.contiguous(), table.contiguous(), weight.contiguous(), width, triton.next_power_of_2(width),
    )


# The six columns are views into two packed buffers. Their offsets change in
# every microbatch and must not create a cache entry per alignment combination.
@triton.jit(
    do_not_specialize=["N"],
    do_not_specialize_on_alignment=["Src", "Tgt", "Kinds", "Positions", "SrcScale", "TgtScale"],
)
def _relations(
    Source, Target, Src, Tgt, Kinds, Positions, SrcScale, TgtScale,
    Embedding, PositionWeight, Reverse, Out, N, D: tl.constexpr, BLOCK: tl.constexpr, EDGES: tl.constexpr,
    DSource=None, DTarget=None, DPos=None, DS=None, DT=None, DEmbedding=None, DWeight=None, DReverse=None,
):
    start = tl.program_id(0) * EDGES
    edge = start + tl.arange(0, EDGES)
    d = tl.arange(0, BLOCK)
    valid = edge < N
    mask = valid[:, None] & (d[None, :] < D)
    src = tl.load(Src + edge, valid, 0)[:, None] * D + d[None, :]
    tgt = tl.load(Tgt + edge, valid, 0)[:, None] * D + d[None, :]
    kind = tl.load(Kinds + edge, valid, 0)
    offsets = kind[:, None] * D + d[None, :]
    pos = tl.load(Positions + edge, valid, 0.)
    w = tl.load(PositionWeight + d, d < D, 0.).to(tl.float32)
    bias = tl.load(Embedding + offsets, mask, 0.).to(tl.float32) + pos[:, None] * w[None, :]
    fwd = tl.load(Source + src, mask, 0.).to(tl.float32) + tl.load(Target + tgt, mask, 0.).to(tl.float32)
    bwd = tl.load(Source + tgt, mask, 0.).to(tl.float32) + tl.load(Target + src, mask, 0.).to(tl.float32)
    rev = tl.load(Reverse + d, d < D, 0.).to(tl.float32)
    a = libdevice.tanh(fwd + bias)
    b = libdevice.tanh(bwd + bias + rev[None, :])
    ss = tl.load(SrcScale + edge, valid, 0.)[:, None]
    ts = tl.load(TgtScale + edge, valid, 0.)[:, None]
    if DSource is None:
        tl.atomic_add(Out + src, a * ss, mask=mask & (ss != 0), sem="relaxed")
        tl.atomic_add(Out + tgt, b * ts, mask=mask & (ts != 0), sem="relaxed")
    else:
        ga = tl.load(Out + src, mask, 0.)
        gb = tl.load(Out + tgt, mask, 0.)
        da = ga * ss * (1. - a * a)
        db = gb * ts * (1. - b * b)
        # Edges may share either endpoint, including self loops.
        tl.atomic_add(DSource + src, da, mask=mask, sem="relaxed")
        tl.atomic_add(DSource + tgt, db, mask=mask, sem="relaxed")
        tl.atomic_add(DTarget + tgt, da, mask=mask, sem="relaxed")
        tl.atomic_add(DTarget + src, db, mask=mask, sem="relaxed")
        delta = da + db
        tl.atomic_add(DWeight + d, tl.sum(delta * pos[:, None], axis=0), mask=d < D, sem="relaxed")
        tl.atomic_add(DReverse + d, tl.sum(db, axis=0), mask=d < D, sem="relaxed")
        # Fold matches of the tile's first kind into one write. Other kinds
        # still scatter directly, so no sorting or per-kind scratch is needed.
        first = tl.load(Kinds + start)
        same = kind[:, None] == first
        total = tl.sum(tl.where(same, delta, 0.), axis=0)
        tl.atomic_add(DEmbedding + first * D + d, total, mask=d < D, sem="relaxed")
        tl.atomic_add(DEmbedding + offsets, delta, mask=mask & ~same, sem="relaxed")
        if DPos is not None:
            tl.store(DPos + edge, tl.sum(delta * w[None, :], axis=1), valid)
        if DS is not None:
            tl.store(DS + edge, tl.sum(ga * a, axis=1), valid)
        if DT is not None:
            tl.store(DT + edge, tl.sum(gb * b, axis=1), valid)


class _Relations(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, *inputs):
        source, _, src = inputs[:3]
        n, width = src.numel(), source.shape[1]
        block = triton.next_power_of_2(max(1, width))
        tile = max(1, min(8, 1024 // block))
        grid = (triton.cdiv(n, tile),)
        if ctx is not None:
            ctx.save_for_backward(*inputs)
            ctx.launch = grid, n, width, block, tile
        update = _accumulator(source)
        if n and update.numel():
            _relations[grid](*inputs, update, n, width, block, tile)
        return update

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad,) = grad_outputs
        inputs = ctx.saved_tensors
        grid, n, width, block, tile = ctx.launch
        source, target, _, _, _, positions, ss, ts, embedding, _, _ = inputs
        # Two zero fills instead of five. Parameter gradients must not retain
        # the much larger endpoint buffer when autograd adopts their storage.
        rows = len(source), len(target)
        dx, dy = source.new_zeros((sum(rows), width), dtype=torch.float32).split(rows)
        params = source.new_zeros((len(embedding) + 2, width), dtype=torch.float32)
        de, dw, dr = params[:-2], params[-2], params[-1]
        dp, ds, dt = _edge_grad(ctx, 5, positions), _edge_grad(ctx, 6, ss), _edge_grad(ctx, 7, ts)
        if n and grad.numel():
            _relations[grid](*inputs, grad.contiguous(), n, width, block, tile, dx, dy, dp, ds, dt, de, dw, dr)
        elif n:
            # With no feature columns, each per-edge dot product is zero.
            for edge_grad in (dp, ds, dt):
                if edge_grad is not None:
                    edge_grad.zero_()
        return dx, dy, None, None, None, dp, ds, dt, de, dw, dr


def relations(
    source: torch.Tensor, target: torch.Tensor, src: torch.Tensor, tgt: torch.Tensor, kinds: torch.Tensor,
    positions: torch.Tensor, src_scale: torch.Tensor, tgt_scale: torch.Tensor, embedding: torch.Tensor,
    position_weight: torch.Tensor, reverse: torch.Tensor,
) -> torch.Tensor:
    if source.dtype not in (torch.float32, torch.bfloat16) or target.dtype != source.dtype:
        raise ValueError("relation projections must match and use FP32 or BF16")
    return _dispatch(
        _Relations, source.contiguous(), target.contiguous(), src.contiguous(), tgt.contiguous(), kinds.contiguous(),
        positions.contiguous(), src_scale.contiguous(), tgt_scale.contiguous(), embedding.contiguous(),
        position_weight.contiguous(), reverse.contiguous(),
    )


@triton.jit
def _norm(X, Residual, Weight, Out, Eps, D: tl.constexpr, BLOCK: tl.constexpr, DX=None, DW=None):
    d = tl.arange(0, BLOCK)
    idx = tl.program_id(0) * D + d
    x = tl.load(X + idx, d < D, 0.).to(tl.float32)
    if Residual is not None:
        x += tl.load(Residual + idx, d < D, 0.).to(tl.float32)
    scale = tl.rsqrt(tl.sum(x * x, axis=0) / D + Eps)
    w = tl.load(Weight + d, d < D, 0.).to(tl.float32)
    y = x * scale
    if DX is None:
        tl.store(Out + idx, y * w, d < D)
    else:
        grad = tl.load(Out + idx, d < D, 0.).to(tl.float32)
        dot = tl.sum(grad * w * y, axis=0) / D
        tl.store(DX + idx, scale * (grad * w - y * dot), d < D)
        tl.atomic_add(DW + d, grad * y, mask=d < D, sem="relaxed")


class _Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x, residual, weight, eps, dtype):
        if ctx is not None:
            ctx.save_for_backward(x, residual, weight)
            ctx.eps = eps
        out = torch.empty_like(x, dtype=dtype)
        width = x.shape[1]
        if x.numel():
            _norm[(len(x),)](x, residual, weight, out, eps, width, triton.next_power_of_2(width))
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any):
        (grad,) = grad_outputs
        x, residual, weight = ctx.saved_tensors
        dx = torch.empty_like(x, dtype=torch.float32)
        dw = _accumulator(weight)
        width = x.shape[1]
        if x.numel():
            _norm[(len(x),)](x, residual, weight, grad.contiguous(), ctx.eps, width, triton.next_power_of_2(width), dx, dw)
        return dx, dx if residual is not None else None, dw, None, None


def norm(
    x: torch.Tensor, residual: torch.Tensor | None, layer: torch.nn.RMSNorm, dtype: torch.dtype,
) -> torch.Tensor:
    if not x.is_floating_point():
        raise ValueError("norm requires floating-point inputs")
    eps = torch.finfo(torch.float32).eps if layer.eps is None else layer.eps
    return _dispatch(_Norm, x.contiguous(), _optional(residual), layer.weight.contiguous(), eps, dtype)


@triton.jit
def _score(Projected, Weight, Bias, Scores, Cap, D: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    gate = tl.load(Projected + row * 2 * D + d, d < D, 0.).to(tl.float32)
    up = tl.load(Projected + row * 2 * D + D + d, d < D, 0.).to(tl.float32)
    w = tl.load(Weight + d, d < D, 0.).to(tl.float32)
    score = tl.sum(gate * tl.sigmoid(gate) * up * w, axis=0)
    if Bias is not None:
        score += tl.load(Bias).to(tl.float32)
    if Cap is not None:
        score = Cap * libdevice.tanh(score / Cap)
    tl.store(Scores + row, score)


@triton.jit
def _log_softmax(Scores, Starts, Out, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    start = tl.load(Starts + row)
    end = tl.load(Starts + row + 1)
    d = tl.arange(0, BLOCK)
    maximum = tl.full((), -float("inf"), tl.float32)
    total = tl.full((), 0., tl.float32)
    for offset in range(start, end, BLOCK):
        idx = offset + d
        values = tl.load(Scores + idx, idx < end, -float("inf"))
        peak = tl.maximum(maximum, tl.max(values, axis=0))
        total = total * tl.exp(maximum - peak) + tl.sum(tl.exp(values - peak), axis=0)
        maximum = peak
    for offset in range(start, end, BLOCK):
        idx = offset + d
        values = tl.load(Scores + idx, idx < end, 0.)
        tl.store(Out + idx, values - maximum - tl.log(total), idx < end)


def decision_log_probs(
    projected: torch.Tensor, output: torch.nn.Linear, starts: torch.Tensor, cap: float | None,
) -> torch.Tensor:
    width = projected.shape[1] // 2
    scores = projected.new_empty(len(projected), dtype=torch.float32)
    if not len(projected):
        return scores
    if projected.dtype not in (torch.float32, torch.bfloat16):
        raise ValueError("decision projections must use FP32 or BF16")
    if projected.shape[1] != 2 * output.in_features or not width or len(starts) < 2:
        raise ValueError("invalid decision projection or segment shape")
    _score[(len(projected),)](
        projected.contiguous(), output.weight.contiguous(), _optional(output.bias), scores, cap, width, triton.next_power_of_2(width),
    )
    log_probs = torch.empty_like(scores)
    _log_softmax[(len(starts) - 1,)](scores, starts.contiguous(), log_probs, 128)
    return log_probs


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
    """Sample a full contiguous root batch. Keep the reference FP32 exp and scan order."""
    rows = len(uniforms)
    if width == 1:
        return torch.zeros(rows, device=logp.device, dtype=torch.int32), logp
    if len(logp) == rows * width:
        padded = logp.view(rows, width)
    else:
        padded = logp.new_empty((rows, width))
        _pad_roots[(triton.cdiv(padded.numel(), 128),)](logp, starts, padded, width, padded.numel(), 128)
    cdf = torch.cumsum(torch.exp(padded), dim=-1)
    ordinals = torch.empty(rows, device=logp.device, dtype=torch.long)
    selected = logp.new_empty(rows)
    _draw_roots[(rows,)](cdf, uniforms, starts, logp, ordinals, selected, width, 128)
    return ordinals, selected


@triton.jit
def _root_pairs(
    Context, Keys, Operations, Roles, Categories, Scalar, Position, Pairs, Arguments, Out,
    D: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    mask = d < D
    fields = Pairs + 4 * row
    op = tl.load(fields)
    summary = tl.load(fields + 1)
    first = tl.load(fields + 2)
    stop = tl.load(fields + 3)
    action = tl.load(Operations + op * D + d, mask, 0.).to(tl.float32)
    for j in range(first, stop):
        kind = tl.load(Arguments + 3 * j)
        role = tl.load(Arguments + 3 * j + 1)
        value = tl.load(Arguments + 3 * j + 2)
        if kind == 0:
            operand = tl.load(Context + value * D + d, mask, 0.).to(tl.float32)
        elif kind == 1:
            operand = tl.load(Keys + value * D + d, mask, 0.).to(tl.float32)
        elif kind == 2:
            operand = value.to(tl.float32) * tl.load(Scalar + d, mask, 0.).to(tl.float32)
        elif kind == 3:
            operand = tl.load(Categories + value * D + d, mask, 0.).to(tl.float32)
        else:
            angle = value * tl.exp((d // 2).to(tl.float32) * (-18.420680743952367 / D))
            embedding = tl.where(d % 2 == 0, tl.sin(angle), tl.cos(angle))
            operand = embedding * tl.load(Position + d, mask, 0.).to(tl.float32)
        action += libdevice.tanh(tl.load(Roles + role * D + d, mask, 0.).to(tl.float32) + operand)
    dst = Out + row * 2 * D + d
    tl.store(dst, action, mask)
    tl.store(dst + D, tl.load(Context + summary * D + d, mask, 0.), mask)


def root_pairs(
    context: torch.Tensor, keys: torch.Tensor, operations: torch.Tensor, roles: torch.Tensor,
    categories: torch.Tensor, scalar: torch.Tensor, position: torch.Tensor, pairs: torch.Tensor, arguments: torch.Tensor,
) -> torch.Tensor:
    """Assemble one [action, summary] row per program, without an operand scatter."""
    width = context.shape[1]
    rows = pairs.numel() // 4
    out = context.new_empty((rows, 2 * width), dtype=torch.float32)
    _root_pairs[(rows,)](
        context.contiguous(), keys.contiguous(), operations, roles, categories, scalar, position, pairs, arguments,
        out, width, triton.next_power_of_2(width),
    )
    return out
