"""V8 fixed-width rectangular PyTorch/Triton kernels: structured token bag and dense [B, K_max] action sampler."""

from __future__ import annotations

import os

import torch

from .actor import use_scene_kernels


def token_bag_prefix_break_enabled() -> bool:
    return os.environ.get("AUTOSPIRE_TOKEN_BAG_PREFIX_BREAK", "1") != "0"


def resolve_token_bag_bwd_stripes(rows: int, vocab_size: int, width: int) -> int:
    raw = os.environ.get("AUTOSPIRE_TOKEN_BAG_BWD_STRIPES")
    if raw is not None:
        return max(1, int(raw))
    # 32 stripes (~128 MiB at vocab<=4096, D=256) cuts L2 atomicAdd serialization on hot IDs by 32x.
    if rows >= 4096 and vocab_size > 0 and vocab_size * width <= 8_388_608:
        return 32
    return 1


def structured_token_bag(
    cat_ids: torch.Tensor,
    num_ids: torch.Tensor,
    num_vals: torch.Tensor,
    weight: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode fixed-width `[N, K_cat]` discrete + `[N, K_num]` numeric tokens in FP32.

    Zero CSR offsets, zero `numeric_mask` branching. Slot value `0` is strictly padding.
    """
    target_dtype = weight.dtype if out_dtype is None else out_dtype
    if weight.is_cuda and use_scene_kernels(weight.device):
        from ._triton_v8 import triton_structured_token_bag

        return triton_structured_token_bag(cat_ids, num_ids, num_vals, weight, target_dtype)

    # Pure-PyTorch rectangular fallback (CPU / unit tests / no-Triton): exact FP32 accumulation.
    w_f32 = weight.float()
    cat_l = cat_ids.long()
    num_l = num_ids.long()
    cat_mask = (cat_l > 0).to(torch.float32).unsqueeze(-1)
    num_mask = (num_l > 0).to(torch.float32) * num_vals.float()
    disc = (w_f32[cat_l.clamp_min(0)] * cat_mask).sum(dim=1)
    num = (w_f32[num_l.clamp_min(0)] * num_mask.unsqueeze(-1)).sum(dim=1)
    return disc.to(target_dtype), num.to(target_dtype)


def sample_dense_actions(
    log_probs: torch.Tensor,
    uniforms: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample action ordinals from rectangular `[B, K_max]` log-probs (padded = `-inf`).

    Uses strict FP64 CDF arithmetic (`u < -0.5` selects greedy argmax; `u < 0` shifts by `+1.0`).
    CUDA Graph compatible with zero host synchronization.
    """
    batch, k_max = log_probs.shape
    if batch == 0 or k_max == 0:
        return (
            torch.zeros((batch,), dtype=torch.int64, device=log_probs.device),
            torch.zeros((batch,), dtype=torch.float32, device=log_probs.device),
        )
    if log_probs.is_cuda and use_scene_kernels(log_probs.device):
        from ._triton_v8 import triton_sample_dense_actions

        return triton_sample_dense_actions(log_probs, uniforms)

    lp = log_probs.float()
    u = uniforms.float()
    valid = lp > -float("inf")
    greedy_idx = lp.argmax(dim=-1)

    probs64 = torch.where(valid, lp.exp().to(torch.float64), torch.zeros(1, dtype=torch.float64, device=lp.device))
    total64 = probs64.sum(dim=-1)
    u64 = torch.where(u < 0.0, u.to(torch.float64) + 1.0, u.to(torch.float64))
    threshold = u64 * total64
    cdf = probs64.cumsum(dim=-1)
    cols = torch.arange(k_max, dtype=torch.int64, device=lp.device)[None, :]
    last_valid = torch.where(valid, cols, torch.full_like(cols, -1)).max(dim=-1).values.clamp_min(0)
    stoch_idx = ((cols < last_valid[:, None]) & (cdf <= threshold[:, None])).sum(dim=-1)

    is_greedy = u < -0.5
    chosen = torch.where(is_greedy, greedy_idx, stoch_idx)
    selected = lp.gather(1, chosen[:, None]).squeeze(1)
    valid_draw = (selected > -float("inf")) & (selected <= 0.0)
    return torch.where(valid_draw, chosen, torch.full_like(chosen, -1)), selected
