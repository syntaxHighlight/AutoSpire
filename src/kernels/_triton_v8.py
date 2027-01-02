"""Triton GPU kernels for V8 fixed-width structured token bag and dense [B, K_max] action sampling."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

from .token_action_ops import resolve_token_bag_bwd_stripes, token_bag_prefix_break_enabled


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
    PREFIX_BREAK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, BLOCK)
    mask = d < D

    acc_disc = tl.full((BLOCK,), 0.0, tl.float32)
    cat_base = row * K_CAT
    if PREFIX_BREAK:
        k = 0
        while k < K_CAT:
            idx = tl.load(CatIds + cat_base + k).to(tl.int64)
            if idx <= 0:
                k = K_CAT
            else:
                acc_disc += tl.load(Weight + idx * D + d, mask, 0.0).to(tl.float32)
                k += 1
    else:
        for k in range(0, K_CAT):
            idx = tl.load(CatIds + cat_base + k).to(tl.int64)
            if idx > 0:
                acc_disc += tl.load(Weight + idx * D + d, mask, 0.0).to(tl.float32)

    acc_num = tl.full((BLOCK,), 0.0, tl.float32)
    num_base = row * K_NUM
    if PREFIX_BREAK:
        k = 0
        while k < K_NUM:
            idx = tl.load(NumIds + num_base + k).to(tl.int64)
            if idx <= 0:
                k = K_NUM
            else:
                scale = tl.load(NumVals + num_base + k).to(tl.float32)
                acc_num += tl.load(Weight + idx * D + d, mask, 0.0).to(tl.float32) * scale
                k += 1
    else:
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
    VOCAB,
    K_CAT: tl.constexpr,
    K_NUM: tl.constexpr,
    D: tl.constexpr,
    BLOCK: tl.constexpr,
    STRIPES: tl.constexpr,
    PREFIX_BREAK: tl.constexpr,
):
    pid = tl.program_id(0)
    row = pid.to(tl.int64)
    d = tl.arange(0, BLOCK)
    mask = d < D
    g_disc = tl.load(GradDisc + row * D + d, mask, 0.0).to(tl.float32)
    g_num = tl.load(GradNum + row * D + d, mask, 0.0).to(tl.float32)

    if STRIPES > 1:
        stripe = (pid % STRIPES).to(tl.int64)
        dw_base = DWeight + stripe * (VOCAB.to(tl.int64) * D)
    else:
        dw_base = DWeight

    cat_base = row * K_CAT
    if PREFIX_BREAK:
        k = 0
        while k < K_CAT:
            idx = tl.load(CatIds + cat_base + k).to(tl.int64)
            if idx <= 0:
                k = K_CAT
            else:
                tl.atomic_add(dw_base + idx * D + d, g_disc, mask=mask, sem="relaxed")
                k += 1
    else:
        for k in range(0, K_CAT):
            idx = tl.load(CatIds + cat_base + k).to(tl.int64)
            if idx > 0:
                tl.atomic_add(dw_base + idx * D + d, g_disc, mask=mask, sem="relaxed")

    num_base = row * K_NUM
    if PREFIX_BREAK:
        k = 0
        while k < K_NUM:
            idx = tl.load(NumIds + num_base + k).to(tl.int64)
            if idx <= 0:
                k = K_NUM
            else:
                scale = tl.load(NumVals + num_base + k).to(tl.float32)
                tl.atomic_add(dw_base + idx * D + d, g_num * scale, mask=mask, sem="relaxed")
                k += 1
    else:
        for k in range(0, K_NUM):
            idx = tl.load(NumIds + num_base + k).to(tl.int64)
            if idx > 0:
                scale = tl.load(NumVals + num_base + k).to(tl.float32)
                tl.atomic_add(dw_base + idx * D + d, g_num * scale, mask=mask, sem="relaxed")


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


@triton.jit
def _v8_sample_dense_actions_kway(
    LogP,
    Uniforms,
    Ordinals,
    BaseLogPs,
    Top1Prob,
    Entropy,
    EligibleCount,
    K_MAX,
    min_action_prob,
    MAX_BRANCHES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """FP64 without-replacement K-way sampler over rectangular `[B, K_MAX]` log-probs.

    1 CTA per batch row, zero dynamic allocation, zero host sync, CUDA Graph safe.
    Returns marginal `BaseLogPs` (never renormalized conditional log-probs), `Top1Prob`,
    `Entropy`, and `EligibleCount` (count of valid actions with `p_a >= min_action_prob`).
    """
    row = tl.program_id(0).to(tl.int64)
    base_ptr = LogP + row * K_MAX
    u_base = Uniforms + row * MAX_BRANCHES
    ord_base = Ordinals + row * MAX_BRANCHES
    lp_base = BaseLogPs + row * MAX_BRANCHES

    # 1. Full valid distribution summary in FP64.
    total0 = tl.full((), 0.0, tl.float64)
    max_mass0 = tl.full((), 0.0, tl.float64)
    neg_ent = tl.full((), 0.0, tl.float64)
    for base in range(0, K_MAX, BLOCK):
        col = base + tl.arange(0, BLOCK)
        in_bounds = col < K_MAX
        lp = tl.load(base_ptr + col, in_bounds, -float("inf"))
        valid = in_bounds & (lp > -float("inf")) & (lp <= 0.0)
        mass = tl.where(valid, tl.exp(lp).to(tl.float64), 0.0)
        lp64 = tl.where(valid, lp.to(tl.float64), 0.0)
        total0 += tl.sum(mass, axis=0)
        max_mass0 = tl.maximum(max_mass0, tl.max(mass, axis=0))
        neg_ent += tl.sum(mass * lp64, axis=0)

    has_mass0 = total0 > 0.0
    top1 = tl.where(has_mass0, max_mass0 / tl.where(has_mass0, total0, 1.0), 0.0)
    ent = tl.maximum(tl.full((), 0.0, tl.float64), -neg_ent)
    tl.store(Top1Prob + row, top1.to(tl.float32))
    tl.store(Entropy + row, ent.to(tl.float32))

    min_prob64 = tl.full((), 0.0, tl.float64) + min_action_prob
    prob_thresh = min_prob64 * total0
    allow_zero_mass = min_prob64 <= 0.0
    eligible = tl.full((), 0, tl.int32)
    for base in range(0, K_MAX, BLOCK):
        col = base + tl.arange(0, BLOCK)
        in_bounds = col < K_MAX
        lp = tl.load(base_ptr + col, in_bounds, -float("inf"))
        valid = in_bounds & (lp > -float("inf")) & (lp <= 0.0)
        mass = tl.where(valid, tl.exp(lp).to(tl.float64), 0.0)
        is_eligible = valid & (allow_zero_mass | (has_mass0 & (mass >= prob_thresh)))
        eligible += tl.sum(is_eligible.to(tl.int32), axis=0)
    tl.store(EligibleCount + row, eligible)

    # 2. Sequential without-replacement sampling across m = 0..MAX_BRANCHES-1.
    s0 = tl.full((), -1, tl.int32)
    s1 = tl.full((), -1, tl.int32)
    s2 = tl.full((), -1, tl.int32)
    s3 = tl.full((), -1, tl.int32)

    for m in tl.static_range(MAX_BRANCHES):
        u = tl.load(u_base + m)
        rem_total = tl.full((), 0.0, tl.float64)
        last_valid = tl.full((), -1, tl.int32)
        best_val = tl.full((), -float("inf"), tl.float32)
        best_idx = tl.full((), -1, tl.int32)

        for base in range(0, K_MAX, BLOCK):
            col = base + tl.arange(0, BLOCK)
            in_bounds = col < K_MAX
            lp = tl.load(base_ptr + col, in_bounds, -float("inf"))
            avail = (
                in_bounds
                & (lp > -float("inf"))
                & (lp <= 0.0)
                & (col != s0)
                & (col != s1)
                & (col != s2)
                & (col != s3)
            )
            mass = tl.where(avail, tl.exp(lp).to(tl.float64), 0.0)
            rem_total += tl.sum(mass, axis=0)
            blk_last = tl.max(tl.where(avail, col, -1), axis=0)
            last_valid = tl.maximum(last_valid, blk_last)
            masked_lp = tl.where(avail, lp, -float("inf"))
            blk_max = tl.max(masked_lp, axis=0)
            if blk_max > best_val:
                is_max = avail & (lp == blk_max)
                best_idx = tl.min(tl.where(is_max, col, K_MAX), axis=0)
                best_val = blk_max

        chosen = tl.full((), -1, tl.int32)
        chosen_lp = tl.full((), 0.0, tl.float32)
        if last_valid >= 0:
            if (u < -0.5) | (rem_total <= 0.0):
                chosen = best_idx
            else:
                u64 = tl.where(u < 0.0, u.to(tl.float64) + 1.0, u.to(tl.float64))
                threshold = u64 * rem_total
                running = tl.full((), 0.0, tl.float64)
                count = tl.full((), 0, tl.int32)
                for base in range(0, K_MAX, BLOCK):
                    col = base + tl.arange(0, BLOCK)
                    in_bounds = col < K_MAX
                    lp = tl.load(base_ptr + col, in_bounds, -float("inf"))
                    avail = (
                        in_bounds
                        & (lp > -float("inf"))
                        & (lp <= 0.0)
                        & (col != s0)
                        & (col != s1)
                        & (col != s2)
                        & (col != s3)
                    )
                    mass = tl.where(avail, tl.exp(lp).to(tl.float64), 0.0)
                    cdf = running + tl.cumsum(mass, axis=0)
                    count += tl.sum((in_bounds & (col < last_valid) & (cdf <= threshold)).to(tl.int32), axis=0)
                    running += tl.sum(mass, axis=0)
                chosen = count
            chosen_lp = tl.load(base_ptr + chosen.to(tl.int64))

        tl.store(ord_base + m, chosen.to(tl.int64))
        tl.store(lp_base + m, chosen_lp)
        if m == 0:
            s0 = chosen
        if m == 1:
            s1 = chosen
        if m == 2:
            s2 = chosen
        if m == 3:
            s3 = chosen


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
                PREFIX_BREAK=token_bag_prefix_break_enabled(),
                num_warps=2 if width == 256 else (1 if width < 256 else 4),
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
        stripes = resolve_token_bag_bwd_stripes(rows, vocab_size, width)
        if rows > 0:
            dweight_buf = torch.zeros(
                (stripes, vocab_size, width) if stripes > 1 else (vocab_size, width),
                dtype=torch.float32,
                device=cat_c.device,
            )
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
                dweight_buf,
                vocab_size,
                K_CAT=k_cat,
                K_NUM=k_num,
                D=width,
                BLOCK=triton.next_power_of_2(width),
                STRIPES=stripes,
                PREFIX_BREAK=token_bag_prefix_break_enabled(),
                num_warps=2 if width == 256 else (1 if width < 256 else 4),
            )
            dweight = dweight_buf.sum(dim=0) if stripes > 1 else dweight_buf
        else:
            dweight = torch.zeros((vocab_size, width), dtype=torch.float32, device=cat_c.device)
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
            PREFIX_BREAK=token_bag_prefix_break_enabled(),
            num_warps=2 if width == 256 else (1 if width < 256 else 4),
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


def triton_sample_dense_actions_kway(
    log_probs: torch.Tensor,
    uniforms: torch.Tensor,
    *,
    min_action_prob: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, k_max = log_probs.shape
    max_branches = uniforms.shape[1]
    if not 1 <= max_branches <= 4:
        raise ValueError(f"triton_sample_dense_actions_kway supports 1..4 branches, got {max_branches}")
    device = log_probs.device
    ordinals = torch.empty((batch, max_branches), dtype=torch.int64, device=device)
    base_logps = torch.empty((batch, max_branches), dtype=torch.float32, device=device)
    top1_prob = torch.empty((batch,), dtype=torch.float32, device=device)
    entropy = torch.empty((batch,), dtype=torch.float32, device=device)
    eligible_count = torch.empty((batch,), dtype=torch.int32, device=device)
    if batch > 0 and k_max > 0:
        _v8_sample_dense_actions_kway[(batch,)](
            log_probs.float().contiguous(),
            uniforms.float().contiguous(),
            ordinals,
            base_logps,
            top1_prob,
            entropy,
            eligible_count,
            k_max,
            float(min_action_prob),
            MAX_BRANCHES=max_branches,
            BLOCK=min(128, max(32, triton.next_power_of_2(k_max))),
        )
    elif batch > 0:
        ordinals.fill_(-1)
        base_logps.zero_()
        top1_prob.zero_()
        entropy.zero_()
        eligible_count.zero_()
    return ordinals, base_logps, top1_prob, entropy, eligible_count


@triton.jit
def _v8_owner_tag_tail_fwd(
    X,
    OwnerTags,
    OwnerSlots,
    OwnerPos,
    SummarySceneKinds,
    OwnerTagPerm,
    OwnerTagEmb,
    OwnerTagW,
    OwnerRelScale,
    OwnerRelBias,
    OwnerPosW,
    NormW,
    SceneEmb,
    Out,
    Rstd,
    eps,
    num_tags,
    num_slots,
    num_scenes,
    K_TAG: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    STORE_RSTD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    sk = tl.load(SummarySceneKinds + row)
    if sk >= 0:
        sk_c = tl.minimum(sk, num_scenes - 1).to(tl.int64)
        s_vec = tl.load(SceneEmb + sk_c * D + offs_d, mask=d_mask, other=0.0)
        tl.store(Out + row * D + offs_d, s_vec.to(Out.dtype.element_ty), mask=d_mask)
        if STORE_RSTD:
            tl.store(Rstd + row, 0.0)
    else:
        y = tl.load(X + row * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        tag_w = tl.load(OwnerTagW + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        pos_w = tl.load(OwnerPosW + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        row_tag_base = row * K_TAG
        for s in tl.static_range(K_TAG):
            tag = tl.load(OwnerTags + row_tag_base + s)
            if tag >= 0:
                t_clamped = tl.minimum(tag, num_tags - 1).to(tl.int64)
                t_idx = tl.load(OwnerTagPerm + t_clamped).to(tl.int64)
                slot = tl.load(OwnerSlots + row_tag_base + s)
                s_idx = tl.minimum(tl.maximum(slot, 0), num_slots - 1).to(tl.int64)
                pos = tl.load(OwnerPos + row_tag_base + s).to(tl.float32)
                tv = tl.load(OwnerTagEmb + t_idx * D + offs_d, mask=d_mask, other=0.0).to(tl.float32) * tag_w
                rs = tl.load(OwnerRelScale + s_idx * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
                rb = tl.load(OwnerRelBias + s_idx * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
                y += tv * (1.0 + rs) + rb + pos * pos_w
        mean_sq = tl.sum(tl.where(d_mask, y * y, 0.0), axis=0) / D
        r = tl.rsqrt(mean_sq + eps)
        nw = tl.load(NormW + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        out_vec = (y * r) * nw
        tl.store(Out + row * D + offs_d, out_vec.to(Out.dtype.element_ty), mask=d_mask)
        if STORE_RSTD:
            tl.store(Rstd + row, r)


@triton.jit
def _v8_owner_tag_tail_bwd(
    GradOut,
    X,
    Rstd,
    OwnerTags,
    OwnerSlots,
    OwnerPos,
    SummarySceneKinds,
    OwnerTagPerm,
    OwnerTagEmb,
    OwnerTagW,
    OwnerRelScale,
    OwnerRelBias,
    OwnerPosW,
    NormW,
    GradX,
    BufTagEmb,
    BufRelScale,
    BufRelBias,
    BufSceneEmb,
    BufNormW,
    BufTagW,
    BufPosW,
    rows,
    num_ctas,
    num_tags,
    num_slots,
    num_scenes,
    K_TAG: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    cta = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    tag_w = tl.load(OwnerTagW + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    pos_w = tl.load(OwnerPosW + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    norm_w = tl.load(NormW + offs_d, mask=d_mask, other=0.0).to(tl.float32)

    acc_norm_w = tl.zeros([BLOCK_D], dtype=tl.float32)
    acc_tag_w = tl.zeros([BLOCK_D], dtype=tl.float32)
    acc_pos_w = tl.zeros([BLOCK_D], dtype=tl.float32)
    zero_x = tl.zeros([BLOCK_D], dtype=GradX.dtype.element_ty)

    tag_buf_base = BufTagEmb + cta * num_tags * D
    rs_buf_base = BufRelScale + cta * num_slots * D
    rb_buf_base = BufRelBias + cta * num_slots * D
    sc_buf_base = BufSceneEmb + cta * num_scenes * D

    row = cta
    while row < rows:
        g = tl.load(GradOut + row * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        sk = tl.load(SummarySceneKinds + row)
        if sk >= 0:
            sk_c = tl.minimum(sk, num_scenes - 1).to(tl.int64)
            p_sc = sc_buf_base + sk_c * D + offs_d
            prev = tl.load(p_sc, mask=d_mask, other=0.0)
            tl.store(p_sc, prev + g, mask=d_mask)
            tl.store(GradX + row * D + offs_d, zero_x, mask=d_mask)
        else:
            y = tl.load(X + row * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
            row_tag_base = row * K_TAG
            for s in tl.static_range(K_TAG):
                tag = tl.load(OwnerTags + row_tag_base + s)
                if tag >= 0:
                    t_clamped = tl.minimum(tag, num_tags - 1).to(tl.int64)
                    t_idx = tl.load(OwnerTagPerm + t_clamped).to(tl.int64)
                    slot = tl.load(OwnerSlots + row_tag_base + s)
                    s_idx = tl.minimum(tl.maximum(slot, 0), num_slots - 1).to(tl.int64)
                    pos = tl.load(OwnerPos + row_tag_base + s).to(tl.float32)
                    tv = tl.load(OwnerTagEmb + t_idx * D + offs_d, mask=d_mask, other=0.0).to(tl.float32) * tag_w
                    rs = tl.load(OwnerRelScale + s_idx * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
                    rb = tl.load(OwnerRelBias + s_idx * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
                    y += tv * (1.0 + rs) + rb + pos * pos_w
            r = tl.load(Rstd + row)
            y_hat = y * r
            acc_norm_w += g * y_hat
            gw = g * norm_w
            dot = tl.sum(tl.where(d_mask, gw * y_hat, 0.0), axis=0) / D
            dy = r * (gw - y_hat * dot)
            tl.store(GradX + row * D + offs_d, dy.to(GradX.dtype.element_ty), mask=d_mask)

            for s in tl.static_range(K_TAG):
                tag = tl.load(OwnerTags + row_tag_base + s)
                if tag >= 0:
                    t_clamped = tl.minimum(tag, num_tags - 1).to(tl.int64)
                    t_idx = tl.load(OwnerTagPerm + t_clamped).to(tl.int64)
                    slot = tl.load(OwnerSlots + row_tag_base + s)
                    s_idx = tl.minimum(tl.maximum(slot, 0), num_slots - 1).to(tl.int64)
                    pos = tl.load(OwnerPos + row_tag_base + s).to(tl.float32)
                    e_t = tl.load(OwnerTagEmb + t_idx * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
                    rs = tl.load(OwnerRelScale + s_idx * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
                    d_tv = dy * (1.0 + rs)

                    p_te = tag_buf_base + t_idx * D + offs_d
                    tl.store(p_te, tl.load(p_te, mask=d_mask, other=0.0) + d_tv * tag_w, mask=d_mask)
                    acc_tag_w += d_tv * e_t

                    p_rs = rs_buf_base + s_idx * D + offs_d
                    tl.store(p_rs, tl.load(p_rs, mask=d_mask, other=0.0) + dy * (e_t * tag_w), mask=d_mask)

                    p_rb = rb_buf_base + s_idx * D + offs_d
                    tl.store(p_rb, tl.load(p_rb, mask=d_mask, other=0.0) + dy, mask=d_mask)

                    acc_pos_w += dy * pos
        row += num_ctas

    tl.store(BufNormW + cta * D + offs_d, acc_norm_w, mask=d_mask)
    tl.store(BufTagW + cta * D + offs_d, acc_tag_w, mask=d_mask)
    tl.store(BufPosW + cta * D + offs_d, acc_pos_w, mask=d_mask)


class _OwnerTagTailFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        owner_tags: torch.Tensor,
        owner_slots: torch.Tensor,
        owner_pos: torch.Tensor,
        summary_scene_kinds: torch.Tensor,
        owner_tag_perm: torch.Tensor,
        owner_tag_emb: torch.Tensor,
        owner_tag_w: torch.Tensor,
        owner_rel_scale: torch.Tensor,
        owner_rel_bias: torch.Tensor,
        owner_pos_w: torch.Tensor,
        norm_w: torch.Tensor,
        scene_emb: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        rows, width = x.shape
        k_tag = owner_tags.shape[1]
        x_c = x.contiguous()
        tags_c = owner_tags.contiguous()
        slots_c = owner_slots.contiguous()
        pos_c = owner_pos.contiguous()
        sk_c = summary_scene_kinds.contiguous()
        perm_c = owner_tag_perm.contiguous()
        te_c = owner_tag_emb.contiguous()
        tw_c = owner_tag_w.contiguous()
        rs_c = owner_rel_scale.contiguous()
        rb_c = owner_rel_bias.contiguous()
        pw_c = owner_pos_w.contiguous()
        nw_c = norm_w.contiguous()
        se_c = scene_emb.contiguous()

        out = x.new_empty((rows, width), dtype=out_dtype)
        rstd = torch.empty((rows,), dtype=torch.float32, device=x.device)
        if rows > 0:
            _v8_owner_tag_tail_fwd[(rows,)](
                x_c, tags_c, slots_c, pos_c, sk_c,
                perm_c, te_c, tw_c, rs_c, rb_c, pw_c, nw_c, se_c,
                out, rstd,
                eps, te_c.shape[0], rs_c.shape[0], se_c.shape[0],
                K_TAG=k_tag,
                D=width,
                BLOCK_D=triton.next_power_of_2(width),
                STORE_RSTD=True,
                num_warps=2 if width == 256 else (1 if width < 256 else 4),
            )
        ctx.save_for_backward(
            x_c, rstd, tags_c, slots_c, pos_c, sk_c,
            perm_c, te_c, tw_c, rs_c, rb_c, pw_c, nw_c,
        )
        ctx.num_scenes = se_c.shape[0]
        ctx.scene_dtype = scene_emb.dtype
        return out

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor | None, ...]:
        (grad_out,) = grad_outputs
        (
            x_c, rstd, tags_c, slots_c, pos_c, sk_c,
            perm_c, te_c, tw_c, rs_c, rb_c, pw_c, nw_c,
        ) = ctx.saved_tensors
        rows, width = x_c.shape
        k_tag = tags_c.shape[1]
        num_tags = te_c.shape[0]
        num_slots = rs_c.shape[0]
        num_scenes: int = ctx.num_scenes

        if rows == 0:
            return (
                torch.zeros_like(x_c),
                None, None, None, None, None,
                torch.zeros_like(te_c),
                torch.zeros_like(tw_c),
                torch.zeros_like(rs_c),
                torch.zeros_like(rb_c),
                torch.zeros_like(pw_c),
                torch.zeros_like(nw_c),
                torch.zeros((num_scenes, width), dtype=ctx.scene_dtype, device=x_c.device),
                None, None,
            )

        num_ctas = min(rows, 192 if rows >= 32768 else 128)
        device = x_c.device
        grad_x = torch.empty_like(x_c)
        buf_te = torch.zeros((num_ctas, num_tags, width), dtype=torch.float32, device=device)
        buf_rs = torch.zeros((num_ctas, num_slots, width), dtype=torch.float32, device=device)
        buf_rb = torch.zeros((num_ctas, num_slots, width), dtype=torch.float32, device=device)
        buf_se = torch.zeros((num_ctas, num_scenes, width), dtype=torch.float32, device=device)
        buf_nw = torch.empty((num_ctas, width), dtype=torch.float32, device=device)
        buf_tw = torch.empty((num_ctas, width), dtype=torch.float32, device=device)
        buf_pw = torch.empty((num_ctas, width), dtype=torch.float32, device=device)

        _v8_owner_tag_tail_bwd[(num_ctas,)](
            grad_out.contiguous(), x_c, rstd, tags_c, slots_c, pos_c, sk_c,
            perm_c, te_c, tw_c, rs_c, rb_c, pw_c, nw_c,
            grad_x, buf_te, buf_rs, buf_rb, buf_se, buf_nw, buf_tw, buf_pw,
            rows, num_ctas, num_tags, num_slots, num_scenes,
            K_TAG=k_tag,
            D=width,
            BLOCK_D=triton.next_power_of_2(width),
            num_warps=4 if width >= 256 else 2,
        )
        return (
            grad_x,
            None, None, None, None, None,
            buf_te.sum(dim=0).to(te_c.dtype),
            buf_tw.sum(dim=0).to(tw_c.dtype),
            buf_rs.sum(dim=0).to(rs_c.dtype),
            buf_rb.sum(dim=0).to(rb_c.dtype),
            buf_pw.sum(dim=0).to(pw_c.dtype),
            buf_nw.sum(dim=0).to(nw_c.dtype),
            buf_se.sum(dim=0).to(ctx.scene_dtype),
            None, None,
        )


def triton_owner_tag_tail(
    x: torch.Tensor,
    owner_tags: torch.Tensor,
    owner_slots: torch.Tensor,
    owner_pos: torch.Tensor,
    summary_scene_kinds: torch.Tensor,
    owner_tag_perm: torch.Tensor,
    owner_tag_emb: torch.Tensor,
    owner_tag_w: torch.Tensor,
    owner_rel_scale: torch.Tensor,
    owner_rel_bias: torch.Tensor,
    owner_pos_w: torch.Tensor,
    norm_w: torch.Tensor,
    scene_emb: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if torch.is_grad_enabled() and (
        x.requires_grad
        or owner_tag_emb.requires_grad
        or owner_tag_w.requires_grad
        or owner_rel_scale.requires_grad
        or owner_rel_bias.requires_grad
        or owner_pos_w.requires_grad
        or norm_w.requires_grad
        or scene_emb.requires_grad
    ):
        out = _OwnerTagTailFn.apply(
            x, owner_tags, owner_slots, owner_pos, summary_scene_kinds,
            owner_tag_perm, owner_tag_emb, owner_tag_w, owner_rel_scale, owner_rel_bias,
            owner_pos_w, norm_w, scene_emb, eps, out_dtype,
        )
        assert isinstance(out, torch.Tensor)
        return out
    rows, width = x.shape
    k_tag = owner_tags.shape[1]
    out = x.new_empty((rows, width), dtype=out_dtype)
    if rows > 0:
        _v8_owner_tag_tail_fwd[(rows,)](
            x.contiguous(),
            owner_tags.contiguous(),
            owner_slots.contiguous(),
            owner_pos.contiguous(),
            summary_scene_kinds.contiguous(),
            owner_tag_perm.contiguous(),
            owner_tag_emb.contiguous(),
            owner_tag_w.contiguous(),
            owner_rel_scale.contiguous(),
            owner_rel_bias.contiguous(),
            owner_pos_w.contiguous(),
            norm_w.contiguous(),
            scene_emb.contiguous(),
            out,
            out,
            eps,
            owner_tag_emb.shape[0],
            owner_rel_scale.shape[0],
            scene_emb.shape[0],
            K_TAG=k_tag,
            D=width,
            BLOCK_D=triton.next_power_of_2(width),
            STORE_RSTD=False,
            num_warps=2 if width == 256 else (1 if width < 256 else 4),
        )
    return out


@triton.jit
def _v8_action_refs_fwd(
    CTX,
    REFS,
    ROLE,
    OUT,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)
    r0 = tl.load(REFS + row * 3 + 0)
    r1 = tl.load(REFS + row * 3 + 1)
    r2 = tl.load(REFS + row * 3 + 2)
    if r0 >= 0:
        acc += tl.load(CTX + r0.to(tl.int64) * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        acc += tl.load(ROLE + 0 * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    if r1 >= 0:
        acc += tl.load(CTX + r1.to(tl.int64) * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        acc += tl.load(ROLE + 1 * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    if r2 >= 0:
        acc += tl.load(CTX + r2.to(tl.int64) * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        acc += tl.load(ROLE + 2 * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    tl.store(OUT + row * D + offs_d, acc, mask=d_mask)


@triton.jit
def _v8_action_refs_bwd_ctx(
    GRAD_OUT,
    REFS,
    GRAD_CTX,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    r0 = tl.load(REFS + row * 3 + 0)
    r1 = tl.load(REFS + row * 3 + 1)
    r2 = tl.load(REFS + row * 3 + 2)
    if (r0 < 0) & (r1 < 0) & (r2 < 0):
        return
    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    g = tl.load(GRAD_OUT + row * D + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    if r0 >= 0:
        tl.atomic_add(GRAD_CTX + r0.to(tl.int64) * D + offs_d, g, mask=d_mask)
    if r1 >= 0:
        tl.atomic_add(GRAD_CTX + r1.to(tl.int64) * D + offs_d, g, mask=d_mask)
    if r2 >= 0:
        tl.atomic_add(GRAD_CTX + r2.to(tl.int64) * D + offs_d, g, mask=d_mask)


def triton_action_refs_fwd(
    context: torch.Tensor,
    action_refs: torch.Tensor,
    ref_role: torch.Tensor,
) -> torch.Tensor:
    bsz, k_max, _ = action_refs.shape
    width = context.shape[1]
    out = torch.empty((bsz, k_max, width), dtype=torch.float32, device=context.device)
    total = bsz * k_max
    if total > 0:
        _v8_action_refs_fwd[(total,)](
            context.contiguous(),
            action_refs.contiguous(),
            ref_role.contiguous(),
            out,
            D=width,
            BLOCK_D=triton.next_power_of_2(width),
            num_warps=4 if width >= 256 else 2,
        )
    return out


def triton_action_refs_bwd_ctx(
    grad_out: torch.Tensor,
    action_refs: torch.Tensor,
    num_tokens: int,
) -> torch.Tensor:
    bsz, k_max, _ = action_refs.shape
    width = grad_out.shape[-1]
    grad_ctx = torch.zeros((num_tokens, width), dtype=torch.float32, device=grad_out.device)
    total = bsz * k_max
    if total > 0 and num_tokens > 0:
        _v8_action_refs_bwd_ctx[(total,)](
            grad_out.contiguous(),
            action_refs.contiguous(),
            grad_ctx,
            D=width,
            BLOCK_D=triton.next_power_of_2(width),
            num_warps=4 if width >= 256 else 2,
        )
    return grad_ctx
