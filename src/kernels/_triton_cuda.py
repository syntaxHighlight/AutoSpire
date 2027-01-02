"""CUDA-tuned Triton kernels for ReLU² activation and grouped linear."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any

import torch
import triton  # type: ignore
import triton.language as tl  # type: ignore


@triton.jit
def _relu_squared_kernel(X, Y, DX, M, D: tl.constexpr, ROWS: tl.constexpr, COLS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    cols = tl.program_id(1) * COLS + tl.arange(0, COLS)
    mask = (rows[:, None] < M) & (cols[None, :] < D)
    idx = rows.to(tl.int64)[:, None] * D + cols.to(tl.int64)[None, :]
    x = tl.load(X + idx, mask, 0.0).to(tl.float32)
    pos = tl.maximum(x, 0.0)
    if DX is None:
        tl.store(Y + idx, pos * pos, mask)
    else:
        dy = tl.load(Y + idx, mask, 0.0).to(tl.float32)
        tl.store(DX + idx, 2.0 * pos * dy, mask)


def _relu_squared_config(width: int, *, backward: bool) -> tuple[int, int, int]:
    if width <= 256:
        cols = triton.next_power_of_2(width)
        return 1024 // cols, cols, 4
    if width <= 1024:
        return (2 if backward else 4), 1024, 8
    cols = 512 if width % 512 == 0 else (256 if width % 256 == 0 else 1024)
    if cols == 256:
        return (4 if backward else 4), 256, 4
    if cols == 512:
        return (2 if backward else 4), 512, 4
    return (1 if backward else 2), 1024, 8


def _launch_relu_squared(x: torch.Tensor, y: torch.Tensor, dx: torch.Tensor | None) -> None:
    if not y.numel():
        return
    width = y.shape[-1]
    count = y.numel() // width
    rows, cols, warps = _relu_squared_config(width, backward=dx is not None)
    grid = (triton.cdiv(count, rows), triton.cdiv(width, cols))
    _relu_squared_kernel[grid](x, y, dx, count, width, rows, cols, num_warps=warps)


class _ReluSquared(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        if ctx is not None:
            ctx.save_for_backward(x)
        result = torch.empty_like(x)
        _launch_relu_squared(x, result, None)
        return result

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> torch.Tensor:
        (x,) = ctx.saved_tensors
        (dy,) = grad_outputs
        dx = torch.empty_like(x)
        _launch_relu_squared(x, dy.contiguous(), dx)
        return dx


def relu_squared(projected: torch.Tensor) -> torch.Tensor:
    if projected.dtype != torch.bfloat16:
        raise ValueError("Triton relu_squared requires bfloat16 inputs")
    x = projected.contiguous()
    return _ReluSquared.apply(x) if torch.is_grad_enabled() else _ReluSquared.forward(None, x)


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
    RELU2: tl.constexpr = False,
):
    m_start = tl.program_id(0) * BLOCK_M
    offs_m = m_start + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    first = tl.load(GROUP_IDS + m_start)
    last = tl.load(GROUP_IDS + tl.minimum(m_start + BLOCK_M, M) - 1)
    first_exp = tl.load(EXPERT_IDS + first)

    # Only tiles crossing a boundary need additional products; deduplicate repeated experts.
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
                tile = _grouped_linear_tile(
                    X, W, exp, offs_m, offs_n, m_mask,
                    K, N, stride_xm, stride_xk, stride_wg, stride_wk, stride_wn,
                    BLOCK_M, BLOCK_N, BLOCK_K,
                )
                out = tl.where((row_exp == exp)[:, None], tile, out)
    if RELU2:
        # Round linear output to BF16 before ReLU² to match Learner's F.grouped_mm -> relu_squared parity.
        v = tl.maximum(out.to(tl.bfloat16).to(tl.float32), 0.0)
        out = v * v
    tl.store(
        OUT + offs_m.to(tl.int64)[:, None] * N + offs_n.to(tl.int64)[None, :],
        out,
        mask=m_mask[:, None] & (offs_n[None, :] < N),
    )


@lru_cache(maxsize=4)
def _parse_grouped_tile_override(raw: str) -> tuple[int, int, int, int, int] | None:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 5:
        return None
    vals = tuple(int(p) for p in parts)
    return (vals[0], vals[1], vals[2], vals[3], vals[4])


def _grouped_linear_config(
    m: int, k: int, n: int, *, sm_major: int = 8, dtype: torch.dtype = torch.bfloat16,
) -> tuple[int, int, int, int, int]:
    override = os.environ.get("AUTOSPIRE_GROUPED_LINEAR_TILE")
    if override:
        parsed = _parse_grouped_tile_override(override)
        if parsed is not None:
            return parsed
    if dtype == torch.bfloat16 and sm_major >= 9 and k % 64 == 0:
        if n > k:
            return 64, 128, 64, 4, 3
        if m <= 1024 and n <= 512:
            return 32, 64, 64, 4, 4
        if n <= 384:
            return 64, 64, 64, 4, 3
        return 64, 128, 64, 4, 3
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


def triton_grouped_linear_relu_squared(
    x: torch.Tensor,
    w_t: torch.Tensor,
    group_ids: torch.Tensor,
    expert_ids: torch.Tensor,
) -> torch.Tensor:
    """Fused grouped linear + ReLU² for Actor inference, avoiding the [M, H] DRAM round-trip."""
    if x.dtype != torch.bfloat16:
        raise ValueError("triton_grouped_linear_relu_squared requires bfloat16 inputs")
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
        BLOCK_M=block_m, BLOCK_N=block_n, BLOCK_K=block_k, RELU2=True,
        num_warps=warps, num_stages=stages,
    )
    return out
