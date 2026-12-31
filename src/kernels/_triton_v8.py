"""Triton GPU kernels for V8 fixed-width structured token bag and dense [B, K_max] action sampling."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _v8_structured_bag_fwd(
    CatIds,
    NumIds,
    NumVals,
    Weight,
    OutDisc,
    OutNum,
    K_CAT: tl.constexpr,
    K_NUM: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BLOCK)
    mask = d < D

    acc_disc = tl.full((BLOCK,), 0.0, tl.float32)
    cat_base = row * K_CAT
    for k in range(0, K_CAT):
        idx = tl.load(CatIds + cat_base + k).to(tl.int64)
        if idx > 0:
            acc_disc += tl.load(Weight + idx * D + d, mask, 0.0).to(tl.float32)

    acc_num = tl.full((BLOCK,), 0.0, tl.float32)
    num_base = row * K_NUM
    for k in range(0, K_NUM):
        idx = tl.load(NumIds + num_base + k).to(tl.int64)
        if idx > 0:
            scale = tl.load(NumVals + num_base + k).to(tl.float32)
            acc_num += tl.load(Weight + idx * D + d, mask, 0.0).to(tl.float32) * scale

    dst = row * D + d
    tl.store(OutDisc + dst, acc_disc, mask)
    tl.store(OutNum + dst, acc_num, mask)


@triton.jit
def _v8_structured_bag_bwd(
    CatIds,
    NumIds,
    NumVals,
    GradDisc,
    GradNum,
    DWeight,
    K_CAT: tl.constexpr,
    K_NUM: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BLOCK)
    mask = d < D
    g_disc = tl.load(GradDisc + row * D + d, mask, 0.0).to(tl.float32)
    g_num = tl.load(GradNum + row * D + d, mask, 0.0).to(tl.float32)

    cat_base = row * K_CAT
    for k in range(0, K_CAT):
        idx = tl.load(CatIds + cat_base + k).to(tl.int64)
        if idx > 0:
            tl.atomic_add(DWeight + idx * D + d, g_disc, mask=mask, sem="relaxed")

    num_base = row * K_NUM
    for k in range(0, K_NUM):
        idx = tl.load(NumIds + num_base + k).to(tl.int64)
        if idx > 0:
            scale = tl.load(NumVals + num_base + k).to(tl.float32)
            tl.atomic_add(DWeight + idx * D + d, g_num * scale, mask=mask, sem="relaxed")


@triton.jit
def _v8_sample_dense_actions(
    LogP,
    Uniforms,
    Ordinals,
    Selected,
    K_MAX,
    BLOCK: tl.constexpr,
):
    """Strict FP64 CDF sampler over rectangular [B, K_MAX] log-probabilities (padded slots = -inf)."""
    row = tl.program_id(0).to(tl.int64)
    u = tl.load(Uniforms + row)
    base_ptr = LogP + row * K_MAX

    if u < -0.5:
        best_val = -float("inf")
        best_idx = 0
        for base in range(0, K_MAX, BLOCK):
            col = base + tl.arange(0, BLOCK)
            in_bounds = col < K_MAX
            lp = tl.load(base_ptr + col, in_bounds, -float("inf"))
            blk_max = tl.max(lp, axis=0)
            if blk_max > best_val:
                is_max = in_bounds & (lp == blk_max)
                blk_idx = tl.min(tl.where(is_max, col, K_MAX), axis=0)
                best_val = blk_max
                best_idx = blk_idx
        index = best_idx
    else:
        total = tl.full((), 0.0, tl.float64)
        last_valid = 0
        for base in range(0, K_MAX, BLOCK):
            col = base + tl.arange(0, BLOCK)
            in_bounds = col < K_MAX
            lp = tl.load(base_ptr + col, in_bounds, -float("inf"))
            valid_col = in_bounds & (lp > -float("inf"))
            mass = tl.where(valid_col, tl.exp(lp).to(tl.float64), 0.0)
            total += tl.sum(mass, axis=0)
            blk_last = tl.max(tl.where(valid_col, col, -1), axis=0)
            if blk_last > last_valid:
                last_valid = blk_last
        u64 = tl.where(u < 0.0, u.to(tl.float64) + 1.0, u.to(tl.float64))
        threshold = u64 * total
        running = tl.full((), 0.0, tl.float64)
        count = 0
        for base in range(0, K_MAX, BLOCK):
            col = base + tl.arange(0, BLOCK)
            in_bounds = col < K_MAX
            lp = tl.load(base_ptr + col, in_bounds, -float("inf"))
            valid_col = in_bounds & (lp > -float("inf"))
            mass = tl.where(valid_col, tl.exp(lp).to(tl.float64), 0.0)
            cdf = running + tl.cumsum(mass, axis=0)
            count += tl.sum((in_bounds & (col < last_valid) & (cdf <= threshold)).to(tl.int32), axis=0)
            running += tl.sum(mass, axis=0)
        index = count

    selected = tl.load(base_ptr + index)
    valid_draw = (selected > -float("inf")) & (selected <= 0.0)
    tl.store(Ordinals + row, tl.where(valid_draw, index, -1))
    tl.store(Selected + row, selected)


class _StructuredTokenBagFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        cat_ids: torch.Tensor,
        num_ids: torch.Tensor,
        num_vals: torch.Tensor,
        weight: torch.Tensor,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, k_cat = cat_ids.shape
        k_num = num_ids.shape[1]
        width = weight.shape[1]
        cat_c = cat_ids.contiguous()
        num_c = num_ids.contiguous()
        val_c = num_vals.contiguous()
        w_c = weight.contiguous()
        out_disc = weight.new_empty((rows, width), dtype=out_dtype)
        out_num = weight.new_empty((rows, width), dtype=out_dtype)
        if rows > 0:
            _v8_structured_bag_fwd[(rows,)](
                cat_c,
                num_c,
                val_c,
                w_c,
                out_disc,
                out_num,
                K_CAT=k_cat,
                K_NUM=k_num,
                D=width,
                BLOCK=triton.next_power_of_2(width),
                num_warps=1 if width <= 256 else 4,
            )
        ctx.save_for_backward(cat_c, num_c, val_c)
        ctx.weight_shape = weight.shape
        ctx.weight_dtype = weight.dtype
        return out_disc, out_num

    @staticmethod
    def backward(
        ctx: Any,
        *grad_outputs: Any,
    ) -> tuple[None, None, None, torch.Tensor | None, None]:
        grad_disc, grad_num = grad_outputs
        cat_c, num_c, val_c = ctx.saved_tensors
        rows, k_cat = cat_c.shape
        k_num = num_c.shape[1]
        vocab_size, width = ctx.weight_shape
        dweight = torch.zeros((vocab_size, width), dtype=torch.float32, device=cat_c.device)
        if rows > 0:
            gd = (
                torch.zeros((rows, width), dtype=torch.float32, device=cat_c.device)
                if grad_disc is None
                else grad_disc.contiguous()
            )
            gn = (
                torch.zeros((rows, width), dtype=torch.float32, device=cat_c.device)
                if grad_num is None
                else grad_num.contiguous()
            )
            _v8_structured_bag_bwd[(rows,)](
                cat_c,
                num_c,
                val_c,
                gd,
                gn,
                dweight,
                K_CAT=k_cat,
                K_NUM=k_num,
                D=width,
                BLOCK=triton.next_power_of_2(width),
                num_warps=1 if width <= 256 else 4,
            )
        return None, None, None, dweight.to(ctx.weight_dtype), None


def triton_structured_token_bag(
    cat_ids: torch.Tensor,
    num_ids: torch.Tensor,
    num_vals: torch.Tensor,
    weight: torch.Tensor,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    if torch.is_grad_enabled() and weight.requires_grad:
        return _StructuredTokenBagFn.apply(cat_ids, num_ids, num_vals, weight, out_dtype)  # type: ignore[return-value]
    rows, k_cat = cat_ids.shape
    k_num = num_ids.shape[1]
    width = weight.shape[1]
    out_disc = weight.new_empty((rows, width), dtype=out_dtype)
    out_num = weight.new_empty((rows, width), dtype=out_dtype)
    if rows > 0:
        _v8_structured_bag_fwd[(rows,)](
            cat_ids.contiguous(),
            num_ids.contiguous(),
            num_vals.contiguous(),
            weight.contiguous(),
            out_disc,
            out_num,
            K_CAT=k_cat,
            K_NUM=k_num,
            D=width,
            BLOCK=triton.next_power_of_2(width),
            num_warps=1 if width <= 256 else 4,
        )
    return out_disc, out_num


def triton_sample_dense_actions(
    log_probs: torch.Tensor,
    uniforms: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, k_max = log_probs.shape
    ordinals = torch.empty((batch,), dtype=torch.int64, device=log_probs.device)
    selected = torch.empty((batch,), dtype=torch.float32, device=log_probs.device)
    _v8_sample_dense_actions[(batch,)](
        log_probs.float().contiguous(),
        uniforms.float().contiguous(),
        ordinals,
        selected,
        k_max,
        BLOCK=min(128, max(32, triton.next_power_of_2(k_max))),
    )
    return ordinals, selected
