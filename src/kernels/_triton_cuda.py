"""CUDA-tuned Triton kernels for SwiGLU and grouped linear."""

from __future__ import annotations

from typing import Any

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore


@triton.jit
def _swiglu_kernel(X, Y, DX, M, D: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * COLS + tl.arange(0, COLS)
    mask = (rows[:, None] < M) & (cols[None, :] < D)
    rows64 = rows.to(tl.int64)
    cols64 = cols.to(tl.int64)
    src = rows64[:, None] * (2 * D) + cols64[None, :]
    idx = rows64[:, None] * D + cols64[None, :]
    gate = tl.load(X + src, mask, 0.).to(tl.float32)
    up = tl.load(X + src + D, mask, 0.).to(tl.float32)
    sig = tl.sigmoid(gate)
    # Keep both BF16 roundings from silu(gate) * up and its product rule.
    silu = (gate * sig).to(tl.bfloat16).to(tl.float32)
    if DX is None:
        tl.store(Y + idx, silu * up, mask)
    else:
        dy = tl.load(Y + idx, mask, 0.).to(tl.float32)
        product = (dy * up).to(tl.bfloat16).to(tl.float32)
        tl.store(DX + src, product * sig * (1. + gate * (1. - sig)), mask)
        tl.store(DX + src + D, dy * silu, mask)


def _swiglu_config(width: int, *, backward: bool) -> tuple[int, int, int]:
    if width <= 256:
        cols = triton.next_power_of_2(width)
        return 1024 // cols, cols, 4
    # Keep both halves of wide FFN rows (672/960/1024) in a single CTA across SM89/SM90/SM120:
    # splitting 1024-wide rows into 512-wide chunks regressed SM120 by +6.3% on round-3072.
    if width <= 1024:
        return (1 if backward else 2), 1024, 8
    # For H > 1024 (e.g. 1280, 1536, 2048), avoid wasting most of a trailing 1024-wide CTA.
    cols = 512 if width % 512 == 0 else (256 if width % 256 == 0 else 1024)
    if cols == 256:
        return (2 if backward else 4), 256, 4
    if cols == 512:
        return (1 if backward else 2), 512, 4
    return (1 if backward else 2), 1024, 8


def _launch_swiglu(x: torch.Tensor, y: torch.Tensor, dx: torch.Tensor | None) -> None:
    if not y.numel():
        return
    width = y.shape[-1]
    count = y.numel() // width
    rows, cols, warps = _swiglu_config(width, backward=dx is not None)
    grid = (triton.cdiv(count, rows), triton.cdiv(width, cols))
    _swiglu_kernel[grid](x, y, dx, count, width, rows, cols, num_warps=warps)


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        if ctx is not None:
            ctx.save_for_backward(x)
        result = x.new_empty((*x.shape[:-1], x.shape[-1] // 2))
        _launch_swiglu(x, result, None)
        return result

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        (dy,) = grad_outputs
        dx = torch.empty_like(x)
        _launch_swiglu(x, dy.contiguous(), dx)
        return dx


def swiglu(projected: torch.Tensor) -> torch.Tensor:
    if projected.dtype != torch.bfloat16 or projected.shape[-1] % 2:
        raise ValueError("SwiGLU requires concatenated BF16 gate and up projections")
    x = projected.contiguous()
    return _SwiGLU.apply(x) if torch.is_grad_enabled() else _SwiGLU.forward(None, x)


@triton.jit
def _grouped_linear_tile(
    X, W, expert, offs_m, offs_n, m_mask,
    K: tl.constexpr, N: tl.constexpr,
    stride_xm, stride_xk, stride_wg, stride_wk, stride_wn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    offs_m64 = offs_m.to(tl.int64)
    offs_n64 = offs_n.to(tl.int64)
    expert64 = expert.to(tl.int64)
    w_base = W + expert64 * stride_wg
    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        offs_k64 = offs_k.to(tl.int64)
        a = tl.load(
            X + offs_m64[:, None] * stride_xm + offs_k64[None, :] * stride_xk,
            mask=m_mask[:, None] & (offs_k[None, :] < K), other=0.0,
        )
        b = tl.load(
            w_base + offs_k64[:, None] * stride_wk + offs_n64[None, :] * stride_wn,
            mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0.0,
        )
        acc = tl.dot(a, b, acc)
    return acc


@triton.jit
def _triton_grouped_linear_fwd(
    X, W, GROUP_IDS, EXPERT_IDS, OUT,
    M, K: tl.constexpr, N: tl.constexpr,
    stride_xm, stride_xk, stride_wg, stride_wk, stride_wn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SWIGLU: tl.constexpr = False,
):
    m_start = tl.program_id(0) * BLOCK_M
    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    first = tl.load(GROUP_IDS + m_start)
    last = tl.load(GROUP_IDS + tl.minimum(m_start + BLOCK_M, M) - 1)
    first_exp = tl.load(EXPERT_IDS + first)

    # Only tiles crossing a boundary need additional products; deduplicate repeated experts.
    if SWIGLU:
        out = _grouped_linear_swiglu_tile(
            X, W, first_exp, offs_m, offs_n, m_mask,
            K, N, stride_xm, stride_xk, stride_wg, stride_wk, stride_wn,
            BLOCK_M, BLOCK_N, BLOCK_K,
        )
    else:
        out = _grouped_linear_tile(
            X, W, first_exp, offs_m, offs_n, m_mask,
            K, N, stride_xm, stride_xk, stride_wg, stride_wk, stride_wn,
            BLOCK_M, BLOCK_N, BLOCK_K,
        )
    if first != last:
        row_g = tl.load(GROUP_IDS + offs_m, mask=m_mask, other=-1)
        row_exp = tl.load(EXPERT_IDS + row_g.to(tl.int64), mask=m_mask & (row_g >= 0), other=-1)
        one64 = tl.full((), 1, dtype=tl.int64)
        seen_mask = one64 << first_exp.to(tl.int64)
        for g in range(first + 1, last + 1):
            exp = tl.load(EXPERT_IDS + g)
            exp_bit = one64 << exp.to(tl.int64)
            if (seen_mask & exp_bit) == 0:
                seen_mask = seen_mask | exp_bit
                if SWIGLU:
                    tile = _grouped_linear_swiglu_tile(
                        X, W, exp, offs_m, offs_n, m_mask,
                        K, N, stride_xm, stride_xk, stride_wg, stride_wk, stride_wn,
                        BLOCK_M, BLOCK_N, BLOCK_K,
                    )
                else:
                    tile = _grouped_linear_tile(
                        X, W, exp, offs_m, offs_n, m_mask,
                        K, N, stride_xm, stride_xk, stride_wg, stride_wk, stride_wn,
                        BLOCK_M, BLOCK_N, BLOCK_K,
                    )
                out = tl.where((row_exp == exp)[:, None], tile, out)
    tl.store(
        OUT + offs_m.to(tl.int64)[:, None] * N + offs_n.to(tl.int64)[None, :],
        out,
        mask=m_mask[:, None] & (offs_n[None, :] < N),
    )


def _grouped_linear_config(
    m: int, k: int, n: int, *, sm_major: int = 8, dtype: torch.dtype = torch.bfloat16,
) -> tuple[int, int, int, int, int]:
    # SM90/SM120 benefit from BLOCK_K=64 + 3-4 stage pipelining for BF16 when K is divisible by 64,
    # plus smaller (32, 64) tiles on short Actor buckets to saturate wide SM counts.
    if dtype == torch.bfloat16 and sm_major >= 9 and k % 64 == 0:
        if n > k:
            return 64, 128, 64, 4, 3
        if m <= 1024 and n <= 512:
            return 32, 64, 64, 4, 4
        if n <= 384:
            return 64, 64, 64, 4, 3
        return 64, 128, 64, 4, 3
    # L4 BF16 Actor buckets (and non-BF16 inputs), measured with both one and six active experts.
    if n > k:
        return 64, 128, 32, 4, 2
    return 64, 64, (64 if m < 2048 and dtype == torch.bfloat16 else 32), 4, 2


def triton_grouped_linear(
    x: torch.Tensor,
    w_t: torch.Tensor,
    group_ids: torch.Tensor,
    expert_ids: torch.Tensor,
) -> torch.Tensor:
    """Select the frozen weight at expert_ids[group_ids[m]] for each row m.

    Assumes ``group_ids`` is monotonically non-decreasing (rows sorted by character).
    Pass strides through so the frozen [expert, output, input] storage can be
    transposed as a view without materializing another weight table at replay.
    """
    m_dim, k_dim = x.shape
    n_dim = w_t.shape[2]
    out = x.new_empty((m_dim, n_dim))
    if m_dim == 0 or n_dim == 0:
        return out
    sm_major = torch.cuda.get_device_capability(x.device)[0] if x.is_cuda else 8
    block_m, block_n, block_k, warps, stages = _grouped_linear_config(
        m_dim, k_dim, n_dim, sm_major=sm_major, dtype=x.dtype,
    )
    grid = (triton.cdiv(m_dim, block_m), triton.cdiv(n_dim, block_n))
    _triton_grouped_linear_fwd[grid](
        x, w_t, group_ids.contiguous(), expert_ids.contiguous(), out,
        m_dim, k_dim, n_dim, *x.stride(), *w_t.stride(),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        num_warps=warps, num_stages=stages,
    )
    return out


@triton.jit
def _grouped_linear_swiglu_tile(
    X, W, expert, offs_m, offs_n, m_mask,
    K: tl.constexpr, D: tl.constexpr,
    stride_xm, stride_xk, stride_wg, stride_wk, stride_wn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    gate = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    up = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)
    offs_m64 = offs_m.to(tl.int64)
    offs_n64 = offs_n.to(tl.int64)
    expert64 = expert.to(tl.int64)
    w_base = W + expert64 * stride_wg
    n_mask = offs_n < D
    for k_start in range(0, K, BLOCK_K):
        offs_k = k_start + tl.arange(0, BLOCK_K)
        offs_k64 = offs_k.to(tl.int64)
        k_mask = offs_k < K
        a = tl.load(
            X + offs_m64[:, None] * stride_xm + offs_k64[None, :] * stride_xk,
            mask=m_mask[:, None] & k_mask[None, :], other=0.0,
        )
        w_off = offs_k64[:, None] * stride_wk + offs_n64[None, :] * stride_wn
        bg = tl.load(w_base + w_off, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        bu = tl.load(w_base + w_off + D * stride_wn, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
        gate = tl.dot(a, bg, gate)
        up = tl.dot(a, bu, up)
    g = gate.to(tl.bfloat16)
    u = up.to(tl.bfloat16)
    gv = g.to(tl.float32)
    silu = (gv * tl.sigmoid(gv)).to(tl.bfloat16)
    return silu * u


def triton_grouped_linear_swiglu(
    x: torch.Tensor,
    w_t: torch.Tensor,
    group_ids: torch.Tensor,
    expert_ids: torch.Tensor,
) -> torch.Tensor:
    """Fused grouped linear + SwiGLU for Actor inference, avoiding the [M, 2*D] DRAM round-trip."""
    if x.dtype != torch.bfloat16:
        raise ValueError("triton_grouped_linear_swiglu requires bfloat16 inputs")
    m_dim, k_dim = x.shape
    n_dim = w_t.shape[2]
    if n_dim % 2:
        raise ValueError("triton_grouped_linear_swiglu requires even output width (gate + up)")
    d_dim = n_dim // 2
    out = x.new_empty((m_dim, d_dim))
    if m_dim == 0 or d_dim == 0:
        return out
    sm_major = torch.cuda.get_device_capability(x.device)[0] if x.is_cuda else 8
    if sm_major >= 9 and k_dim % 64 == 0:
        block_m, block_n, block_k = (64, 64, 64)
    else:
        block_m, block_n, block_k = (64, 128, 32) if m_dim <= 1024 else (64, 64, 32)
    grid = (triton.cdiv(m_dim, block_m), triton.cdiv(d_dim, block_n))
    _triton_grouped_linear_fwd[grid](
        x, w_t, group_ids.contiguous(), expert_ids.contiguous(), out,
        m_dim, k_dim, d_dim, *x.stride(), *w_t.stride(),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, SWIGLU=True,
        num_warps=4, num_stages=3,
    )
    return out


@triton.jit
def _triton_grouped_linear_by_row_fwd(
    X, W, ROW_EXPERTS, OUT,
    M, K: tl.constexpr, N: tl.constexpr,
    stride_xm, stride_xk, stride_wg, stride_wk, stride_wn,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr = 4,
    SWIGLU: tl.constexpr = False,
):
    m_start = tl.program_id(0) * BLOCK_M
    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    row_exp = tl.load(ROW_EXPERTS + offs_m, mask=m_mask, other=-1)

    if SWIGLU:
        out = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.bfloat16)
    else:
        out = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

    for e in tl.static_range(NUM_EXPERTS):
        is_e = row_exp == e
        if tl.sum(is_e.to(tl.int32), axis=0) > 0:
            exp = tl.full((), e, dtype=tl.int32)
            if SWIGLU:
                tile = _grouped_linear_swiglu_tile(
                    X, W, exp, offs_m, offs_n, m_mask,
                    K, N, stride_xm, stride_xk, stride_wg, stride_wk, stride_wn,
                    BLOCK_M, BLOCK_N, BLOCK_K,
                )
            else:
                tile = _grouped_linear_tile(
                    X, W, exp, offs_m, offs_n, m_mask,
                    K, N, stride_xm, stride_xk, stride_wg, stride_wk, stride_wn,
                    BLOCK_M, BLOCK_N, BLOCK_K,
                )
            out = tl.where(is_e[:, None], tile, out)

    tl.store(
        OUT + offs_m.to(tl.int64)[:, None] * N + offs_n.to(tl.int64)[None, :],
        out,
        mask=m_mask[:, None] & (offs_n[None, :] < N),
    )


def triton_grouped_linear_by_row(
    x: torch.Tensor,
    w_t: torch.Tensor,
    row_expert_ids: torch.Tensor,
    *,
    num_experts: int = 4,
) -> torch.Tensor:
    """CUDA-Graph-safe grouped linear indexed per row for small fixed ``num_experts``."""
    if num_experts <= 0 or w_t.shape[0] < num_experts:
        raise ValueError(f"Expected w_t with at least {num_experts} experts, got {w_t.shape[0]}")
    m_dim, k_dim = x.shape
    n_dim = w_t.shape[2]
    out = x.new_empty((m_dim, n_dim))
    if m_dim == 0 or n_dim == 0:
        return out
    sm_major = torch.cuda.get_device_capability(x.device)[0] if x.is_cuda else 8
    block_m, block_n, block_k, warps, stages = _grouped_linear_config(
        m_dim, k_dim, n_dim, sm_major=sm_major, dtype=x.dtype,
    )
    grid = (triton.cdiv(m_dim, block_m), triton.cdiv(n_dim, block_n))
    _triton_grouped_linear_by_row_fwd[grid](
        x, w_t, row_expert_ids.contiguous(), out,
        m_dim, k_dim, n_dim, *x.stride(), *w_t.stride(),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        NUM_EXPERTS=num_experts, SWIGLU=False,
        num_warps=warps, num_stages=stages,
    )
    return out


def triton_grouped_linear_swiglu_by_row(
    x: torch.Tensor,
    w_t: torch.Tensor,
    row_expert_ids: torch.Tensor,
    *,
    num_experts: int = 4,
) -> torch.Tensor:
    """CUDA-Graph-safe fused per-row grouped linear + SwiGLU for small fixed ``num_experts``."""
    if x.dtype != torch.bfloat16:
        raise ValueError("triton_grouped_linear_swiglu_by_row requires bfloat16 inputs")
    if num_experts <= 0 or w_t.shape[0] < num_experts:
        raise ValueError(f"Expected w_t with at least {num_experts} experts, got {w_t.shape[0]}")
    m_dim, k_dim = x.shape
    n_dim = w_t.shape[2]
    if n_dim % 2:
        raise ValueError("triton_grouped_linear_swiglu_by_row requires even output width (gate + up)")
    d_dim = n_dim // 2
    out = x.new_empty((m_dim, d_dim))
    if m_dim == 0 or d_dim == 0:
        return out
    sm_major = torch.cuda.get_device_capability(x.device)[0] if x.is_cuda else 8
    if sm_major >= 9 and k_dim % 64 == 0:
        block_m, block_n, block_k = (64, 64, 64)
    else:
        block_m, block_n, block_k = (64, 128, 32) if m_dim <= 1024 else (64, 64, 32)
    grid = (triton.cdiv(m_dim, block_m), triton.cdiv(d_dim, block_n))
    _triton_grouped_linear_by_row_fwd[grid](
        x, w_t, row_expert_ids.contiguous(), out,
        m_dim, k_dim, d_dim, *x.stride(), *w_t.stride(),
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k,
        NUM_EXPERTS=num_experts, SWIGLU=True,
        num_warps=4, num_stages=3,
    )
    return out


