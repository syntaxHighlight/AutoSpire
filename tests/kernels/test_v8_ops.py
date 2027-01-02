"""Behavioral tests for V8 fixed-width rectangular kernels: structured_token_bag and sample_dense_actions."""

from __future__ import annotations

import math

import pytest
import torch

from kernels.token_action_ops import (
    resolve_token_bag_bwd_stripes,
    sample_dense_actions,
    structured_token_bag,
    token_bag_prefix_break_enabled,
)

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_structured_token_bag_forward_and_backward_matches_exact_fp32_sum(
    device: str, dtype: torch.dtype,
) -> None:
    torch.manual_seed(801)
    vocab, width, rows = 24, 32, 5
    weight = torch.randn((vocab, width), device=device, dtype=torch.float32, requires_grad=True)
    ref_weight = weight.detach().clone().requires_grad_()

    cat_ids = torch.zeros((rows, 32), device=device, dtype=torch.int32)
    cat_ids[0, :3] = torch.tensor([1, 5, 9], device=device, dtype=torch.int32)
    cat_ids[1, :2] = torch.tensor([2, 2], device=device, dtype=torch.int32)
    # Row 2 is completely empty (all 0 padding).
    cat_ids[3, :1] = torch.tensor([7], device=device, dtype=torch.int32)
    cat_ids[4, :4] = torch.tensor([3, 4, 5, 6], device=device, dtype=torch.int32)

    num_ids = torch.zeros((rows, 32), device=device, dtype=torch.int32)
    num_vals = torch.zeros((rows, 32), device=device, dtype=torch.float32)
    num_ids[0, :2] = torch.tensor([11, 12], device=device, dtype=torch.int32)
    num_vals[0, :2] = torch.tensor([0.5, -1.25], device=device, dtype=torch.float32)
    num_ids[3, :2] = torch.tensor([11, 15], device=device, dtype=torch.int32)
    num_vals[3, :2] = torch.tensor([2.0, 0.25], device=device, dtype=torch.float32)

    disc, num = structured_token_bag(cat_ids, num_ids, num_vals, weight, out_dtype=dtype)
    assert disc.dtype == dtype and num.dtype == dtype
    assert torch.count_nonzero(disc[2]) == 0
    assert torch.count_nonzero(num[2]) == 0

    # Reference exact FP32 sum.
    ref_disc = (ref_weight[cat_ids.long()] * (cat_ids > 0).float().unsqueeze(-1)).sum(dim=1)
    ref_num = (ref_weight[num_ids.long()] * ((num_ids > 0).float() * num_vals).unsqueeze(-1)).sum(dim=1)
    torch.testing.assert_close(disc.float(), ref_disc.to(dtype).float(), atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(num.float(), ref_num.to(dtype).float(), atol=1e-4, rtol=1e-4)

    grad_d = torch.randn((rows, width), device=device, dtype=torch.float32)
    grad_n = torch.randn((rows, width), device=device, dtype=torch.float32)
    (disc.float() * grad_d + num.float() * grad_n).sum().backward()
    (ref_disc.to(dtype).float() * grad_d + ref_num.to(dtype).float() * grad_n).sum().backward()
    assert weight.grad is not None and ref_weight.grad is not None
    # Padding row 0 must receive strictly zero gradient.
    assert torch.count_nonzero(weight.grad[0]) == 0
    torch.testing.assert_close(weight.grad, ref_weight.grad, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
@pytest.mark.parametrize("k_max", [4, 32, 64])
def test_sample_dense_actions_greedy_ties_fp64_cdf_and_padding_mask(device: str, k_max: int) -> None:
    log_probs = torch.full((4, k_max), -float("inf"), device=device, dtype=torch.float32)
    # Row 0: tie between index 1 and 3 -> greedy picks lowest index (1).
    log_probs[0, :4] = torch.tensor([-2.0, -0.5, -2.0, -0.5], device=device).log_softmax(-1)
    # Row 1: 2 equal options (0.5, 0.5) -> u=0.25 picks 0, u=0.75 (encoded as -0.25) picks 1.
    log_probs[1, :2] = math.log(0.5)
    log_probs[2, :2] = math.log(0.5)
    # Row 3: tiny tail mass at index 2 (exp(-12)) reached by u very close to 1.0 (encoded as -1e-6).
    log_probs[3, :3] = torch.tensor([0.0, -1.0, -12.0], device=device).log_softmax(-1)

    uniforms = torch.tensor([-1.0, 0.25, -0.25, -1e-7], device=device, dtype=torch.float32)
    ordinals, selected = sample_dense_actions(log_probs, uniforms)
    assert ordinals.tolist() == [1, 0, 1, 2]
    expected_sel = log_probs[torch.arange(4, device=device), ordinals]
    torch.testing.assert_close(selected, expected_sel, atol=0, rtol=0)


def test_token_bag_prefix_break_and_stripe_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUTOSPIRE_TOKEN_BAG_PREFIX_BREAK", raising=False)
    monkeypatch.delenv("AUTOSPIRE_TOKEN_BAG_BWD_STRIPES", raising=False)
    assert token_bag_prefix_break_enabled() is True
    assert resolve_token_bag_bwd_stripes(1024, 4096, 256) == 1
    assert resolve_token_bag_bwd_stripes(320_000, 4096, 256) == 12
    assert resolve_token_bag_bwd_stripes(320_000, 65536, 256) == 1

    monkeypatch.setenv("AUTOSPIRE_TOKEN_BAG_PREFIX_BREAK", "0")
    assert token_bag_prefix_break_enabled() is False
    monkeypatch.setenv("AUTOSPIRE_TOKEN_BAG_BWD_STRIPES", "16")
    assert resolve_token_bag_bwd_stripes(128, 4096, 256) == 16
