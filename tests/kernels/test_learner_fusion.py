"""CUDA VJPs for the learner residual stream and asymmetric PCGrad."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from autospire.torch_model.recipe_policy import _PCGradSplit

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _import_triton_module(monkeypatch: pytest.MonkeyPatch, module_name: str) -> Any:
    if importlib.util.find_spec("triton") is None:
        triton_stub = ModuleType("triton")
        tl_stub = ModuleType("triton.language")
        triton_stub.jit = lambda fn: fn  # type: ignore[attr-defined]
        triton_stub.next_power_of_2 = lambda n: 1 if n <= 1 else 1 << (n - 1).bit_length()  # type: ignore[attr-defined]
        triton_stub.cdiv = lambda a, b: (a + b - 1) // b  # type: ignore[attr-defined]
        tl_stub.constexpr = Any  # type: ignore[attr-defined]
        triton_stub.language = tl_stub  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "triton", triton_stub)
        monkeypatch.setitem(sys.modules, "triton.language", tl_stub)
        monkeypatch.delitem(sys.modules, module_name, raising=False)
    return importlib.import_module(module_name)


def test_rms_norm_tile_and_bwd_programs_scale_with_width_and_sm_count(monkeypatch: pytest.MonkeyPatch) -> None:
    learner = _import_triton_module(monkeypatch, "kernels._triton_learner")

    assert learner._rms_norm_tile(32) == (32, 16, 2)
    assert learner._rms_norm_tile(64) == (64, 16, 2)
    assert learner._rms_norm_tile(128) == (128, 16, 4)
    assert learner._rms_norm_tile(256) == (256, 8, 4)
    assert learner._rms_norm_tile(384) == (512, 4, 4)
    assert learner._rms_norm_tile(512) == (512, 4, 4)
    assert learner._rms_norm_tile(768) == (1024, 2, 4)
    assert learner._rms_norm_tile(1024) == (1024, 2, 4)
    assert learner._rms_norm_tile(1536) == (2048, 1, 8)

    assert learner._rms_norm_bwd_programs(0, 4, torch.device("cuda")) == 0
    assert learner._rms_norm_bwd_programs(100_000, 4, torch.device("cpu")) == 512

    for sm_count, expected_cap in ((58, 512), (132, 528), (188, 752)):
        monkeypatch.setattr(
            torch.cuda, "get_device_properties", lambda _d, sm=sm_count: SimpleNamespace(multi_processor_count=sm),
        )
        assert learner._rms_norm_bwd_programs(100_000, 4, torch.device("cuda")) == expected_cap
        assert learner._rms_norm_bwd_programs(100, 4, torch.device("cuda")) == 25


def test_swiglu_config_preserves_full_row_tiles_across_architectures(monkeypatch: pytest.MonkeyPatch) -> None:
    triton_cuda = _import_triton_module(monkeypatch, "kernels._triton_cuda")

    for sm_major in (None, 8, 9, 12):
        assert triton_cuda._swiglu_config(672, backward=False, sm_major=sm_major) == (2, 1024, 8)
        assert triton_cuda._swiglu_config(672, backward=True, sm_major=sm_major) == (1, 1024, 8)
        assert triton_cuda._swiglu_config(1024, backward=False, sm_major=sm_major) == (2, 1024, 8)
        assert triton_cuda._swiglu_config(1024, backward=True, sm_major=sm_major) == (1, 1024, 8)
        assert triton_cuda._swiglu_config(224, backward=False, sm_major=sm_major) == (4, 256, 4)


@_CUDA
@pytest.mark.parametrize("cap", [0., 0.2, 4.])
def test_cuda_pcgrad_projection_and_stats_match_unfused(monkeypatch: pytest.MonkeyPatch, cap: float) -> None:
    torch.manual_seed(197)
    policy = torch.randn(67, 2897, device="cuda").T
    auxiliary = torch.randn_like(policy) - policy

    def backward(fused: bool) -> tuple[torch.Tensor, torch.Tensor]:
        monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1" if fused else "0")
        stats: list[torch.Tensor] = []
        output = torch.zeros_like(policy, requires_grad=True)
        branches = _PCGradSplit.apply(output, cap, stats)
        torch.autograd.backward(branches[:2], (policy, auxiliary))
        assert output.grad is not None
        assert len(stats) == 1
        return output.grad, stats[0]

    reference = backward(False)
    actual = backward(True)
    torch.testing.assert_close(actual, reference, rtol=1e-5, atol=2e-6)


@_CUDA
def test_cuda_pcgrad_projects_antiparallel_gradients_across_scales(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    scales = torch.tensor([1.e-8, 1.e-7, 1., 1.e3], device="cuda")[:, None]
    policy = scales * torch.tensor([[3., 4.]], device="cuda")
    grads: list[torch.Tensor] = []
    stats: list[torch.Tensor] = []
    for pol in policy:
        output = torch.zeros_like(pol, requires_grad=True)
        branches = _PCGradSplit.apply(output, 0.2, stats)
        torch.autograd.backward(branches[:2], (pol, -pol))
        assert output.grad is not None
        grads.append(output.grad)

    torch.testing.assert_close(torch.stack(grads) / scales, policy / scales, rtol=1e-6, atol=1e-6)
    expected = torch.tensor([-1., 1., 1., 0., 1.], device="cuda")
    torch.testing.assert_close(torch.stack(stats), expected.expand(4, -1), rtol=1e-6, atol=1e-6)


@_CUDA
def test_cuda_pcgrad_unequal_scales_preserve_resolvable_orthogonal_directions(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    # Use multiple tiles, including a small orthogonal component on a separate tile.
    policy = torch.zeros(6, 4096, device="cuda")
    policy[:, 0] = torch.tensor([3e-7, 1e-7, 3e-7, 3e-7, 1.5e-8, 1.5e-8], device="cuda")
    successor = torch.zeros_like(policy)
    successor[:, 0] = torch.tensor([-1.5, -0.3, -1.5, -1.5, -1e-8, 1e-8], device="cuda")
    successor[2:4, -1] = torch.tensor([3e-8, 1.5e-6], device="cuda")
    grads: list[torch.Tensor] = []
    stats: list[torch.Tensor] = []
    for pol, succ in zip(policy, successor, strict=True):
        output = torch.zeros_like(pol, requires_grad=True)
        branches = _PCGradSplit.apply(output, 0.2, stats)
        torch.autograd.backward(branches[:2], (pol, succ))
        assert output.grad is not None
        grads.append(output.grad)

    expected = policy.clone()
    expected[2:4, -1] = torch.tensor([3e-8, 6e-8], device="cuda")
    expected[5, 0] *= 1.2
    torch.testing.assert_close(torch.stack(grads), expected, rtol=1e-6, atol=0.)
    torch.testing.assert_close(torch.stack(stats)[:, 3], torch.tensor([0., 0., 0.1, 0.2, 0., 0.], device="cuda"),
                               rtol=1e-6, atol=0.)


@_CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("has_policy,has_successor,cap", [
    (True, True, 0.2),
    (True, True, None),
    (True, False, 0.2),
    (False, False, None),
])
def test_cuda_pcgrad_critic_reductions_and_trunk_sum(
    monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype,
    has_policy: bool, has_successor: bool, cap: float | None,
) -> None:
    torch.manual_seed(720)
    policy = torch.randn(67, 1029, device="cuda").T.to(dtype)
    auxiliary = torch.randn_like(policy) - policy
    critic = torch.randn_like(policy) + policy * 0.5
    active = (has_policy, has_successor, True)

    def backward(fused: bool) -> tuple[torch.Tensor, list[torch.Tensor]]:
        monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1" if fused else "0")
        output = torch.zeros_like(policy, dtype=dtype if fused else torch.float32, requires_grad=True)
        stats: list[torch.Tensor] = []
        branches = _PCGradSplit.apply(output, cap, stats)
        if fused:
            monkeypatch.setattr("kernels.torch_device.copy_from_host_", lambda *_: pytest.fail("PCGrad uploaded in backward"))
        grads = (policy, auxiliary, critic)
        torch.autograd.backward(
            [branch for branch, used in zip(branches, active, strict=True) if used],
            [grad.to(output.dtype) for grad, used in zip(grads, active, strict=True) if used],
        )
        assert output.grad is not None
        return output.grad, stats

    # The reference receives the same rounded input gradients, but rounds the
    # result only after projection and addition of the scaled Critic gradient.
    expected, reports = backward(False)
    actual, stats = backward(True)
    torch.testing.assert_close(actual, expected.to(dtype))
    torch.testing.assert_close(stats, reports, rtol=1e-5, atol=2e-6)


@_CUDA
@pytest.mark.parametrize("rows", [257, 28672])
def test_l4_ffn_epilogue_matches_separate_addmm_and_swiglu(rows: int) -> None:
    from unittest.mock import patch

    from autospire.torch_model.layers import _training_ffn
    from kernels._triton_cuda import swiglu, training_ffn

    torch.manual_seed(20261205)
    x, weight, bias, output, offset = (
        (torch.randn(shape, dtype=torch.bfloat16, device="cuda") * .1).requires_grad_()
        for shape in ((rows, 256), (1344, 256), (1344,), (256, 672), (256,))
    )
    hidden = swiglu(torch.nn.functional.linear(x, weight, bias))
    expected = torch.nn.functional.linear(hidden, output, offset)
    inputs = x, weight, bias, output, offset
    if torch.cuda.get_device_capability(x.device) == (8, 9):
        with patch("kernels._triton_cuda.training_ffn", wraps=training_ffn) as fused:
            actual = _training_ffn(x, (weight, bias, output, offset))
            fused.assert_called_once()
    else:
        actual = training_ffn(*inputs)
    torch.testing.assert_close(actual, expected)
    cotangent = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, cotangent), torch.autograd.grad(expected, inputs, cotangent),
        atol=1e-3, rtol=2e-2,
    )


@_CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_long_policy_norm_weight_gradient_against_fp64_sum(dtype: torch.dtype) -> None:
    from autospire.torch_model.layers import policy_norm

    torch.manual_seed(722)
    n, width = 8197, 256
    norm = torch.nn.RMSNorm(width, eps=1e-5, device="cuda")
    with torch.no_grad():
        norm.weight.normal_()
    x = torch.randn(n, width, device="cuda", dtype=dtype)
    out = policy_norm(norm, x)
    dn = torch.randn_like(out)
    (dw,) = torch.autograd.grad(out, norm.weight, dn)
    assert dw.dtype == torch.float32
    xd = x.double()
    y = xd * torch.rsqrt(xd.square().mean(-1, keepdim=True) + 1e-5)
    torch.testing.assert_close(dw.double(), (dn.double() * y).sum(0), rtol=1e-4, atol=1e-4)


@_CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("width", [67, 256, 384, 512, 1024])
@pytest.mark.parametrize("rows", [0, 3, 4099])
def test_cuda_rms_norm_and_residual_norm_match_reference(dtype: torch.dtype, width: int, rows: int) -> None:
    from kernels._triton_learner import residual_norm, rms_norm

    torch.manual_seed(20261225)
    layer = torch.nn.RMSNorm(width, eps=1e-5, device="cuda")
    with torch.no_grad():
        layer.weight.normal_()
    x = torch.randn((rows, width), device="cuda", dtype=dtype, requires_grad=True)
    branch = torch.randn((rows, width), device="cuda", dtype=dtype, requires_grad=True)

    out = rms_norm(x, layer)
    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = layer.weight.detach().clone().requires_grad_(True)
    out_ref = (x_ref.float() * torch.rsqrt(x_ref.float().square().mean(-1, keepdim=True) + 1e-5) * w_ref.float()).to(dtype)
    tol = dict(rtol=1e-4, atol=1e-4) if dtype == torch.float32 else dict(rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out, out_ref, **tol)
    if rows > 0:
        cot = torch.randn_like(out)
        dx, dw = torch.autograd.grad(out, (x, layer.weight), cot)
        dx_ref, dw_ref = torch.autograd.grad(out_ref, (x_ref, w_ref), cot)
        torch.testing.assert_close(dx, dx_ref, **tol)
        torch.testing.assert_close(dw, dw_ref, rtol=1e-3, atol=1e-3)

    res, normed = residual_norm(x, branch, layer)
    xr = x.detach().clone().requires_grad_(True)
    br = branch.detach().clone().requires_grad_(True)
    wr = layer.weight.detach().clone().requires_grad_(True)
    res_ref = (xr.float() + br.float()).to(dtype)
    norm_ref = (res_ref.float() * torch.rsqrt(res_ref.float().square().mean(-1, keepdim=True) + 1e-5) * wr.float()).to(dtype)
    torch.testing.assert_close(res, res_ref, **tol)
    torch.testing.assert_close(normed, norm_ref, **tol)
    if rows > 0:
        dr = torch.randn_like(res)
        dn = torch.randn_like(normed)
        grads = torch.autograd.grad((res, normed), (x, branch, layer.weight), (dr, dn))
        grads_ref = torch.autograd.grad((res_ref, norm_ref), (xr, br, wr), (dr, dn))
        torch.testing.assert_close(grads[0], grads_ref[0], **tol)
        torch.testing.assert_close(grads[1], grads_ref[1], **tol)
        torch.testing.assert_close(grads[2], grads_ref[2], rtol=1e-3, atol=1e-3)


@_CUDA
@pytest.mark.parametrize("width", [672, 768, 1024, 1536])
def test_cuda_swiglu_large_widths_match_eager_bf16_roundings(width: int) -> None:
    from kernels._triton_cuda import swiglu

    torch.manual_seed(20261226)
    rows = 1027
    inputs = torch.randn((rows, 2 * width), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gate, up = inputs.chunk(2, dim=-1)
    expected = F.silu(gate) * up
    actual = swiglu(inputs)
    cotangent = torch.randn((rows, width), device="cuda", dtype=torch.bfloat16)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, cotangent)[0],
        torch.autograd.grad(expected, inputs, cotangent)[0],
    )


@_CUDA
@pytest.mark.parametrize("with_out_norm", [True, False])
@pytest.mark.parametrize("width", [64, 384, 512])
def test_dual_channel_norm_matches_eager_fwd_and_bwd(with_out_norm: bool, width: int) -> None:
    from kernels._triton_learner import dual_channel_norm

    torch.manual_seed(20261227)
    rows = 259
    disc = torch.randn((rows, width), device="cuda", dtype=torch.bfloat16)
    num = torch.randn((rows, width), device="cuda", dtype=torch.bfloat16)
    disc[0].zero_()
    num[0].zero_()
    num[1].zero_()

    disc_norm = torch.nn.RMSNorm(width, eps=1e-5, device="cuda")
    num_norm = torch.nn.RMSNorm(width, eps=1e-5, device="cuda")
    out_norm = torch.nn.RMSNorm(width, eps=1e-5, device="cuda") if with_out_norm else None
    with torch.no_grad():
        disc_norm.weight.normal_(1.0, 0.2)
        num_norm.weight.normal_(1.0, 0.2)
        if out_norm is not None:
            out_norm.weight.normal_(1.0, 0.2)
    scale = torch.randn(width, device="cuda", dtype=torch.float32)

    d_t = disc.clone().requires_grad_()
    n_t = num.clone().requires_grad_()
    s_t = scale.clone().requires_grad_()
    dw_t = disc_norm.weight.detach().clone().requires_grad_()
    nw_t = num_norm.weight.detach().clone().requires_grad_()
    ow_t = None if out_norm is None else out_norm.weight.detach().clone().requires_grad_()

    def _ref_rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + 1e-5) * w.float()

    c_ref = _ref_rms(d_t, dw_t) + _ref_rms(n_t, nw_t) * s_t
    y_ref = (_ref_rms(c_ref, ow_t) if ow_t is not None else c_ref).to(torch.bfloat16)

    d_f = disc.clone().requires_grad_()
    n_f = num.clone().requires_grad_()
    s_f = scale.clone().requires_grad_()
    y_act = dual_channel_norm(d_f, n_f, disc_norm, num_norm, s_f, out_norm, out_dtype=torch.bfloat16)

    torch.testing.assert_close(y_act, y_ref, atol=2e-2, rtol=2e-2)
    assert torch.all(y_act[0] == 0)

    cotangent = torch.randn_like(y_act)
    ref_vars = [d_t, n_t, dw_t, nw_t, s_t] + ([] if ow_t is None else [ow_t])
    act_vars = [d_f, n_f, disc_norm.weight, num_norm.weight, s_f] + ([] if out_norm is None else [out_norm.weight])
    g_ref = torch.autograd.grad(y_ref, ref_vars, cotangent)
    g_act = torch.autograd.grad(y_act, act_vars, cotangent)
    for ga, gr in zip(g_act, g_ref, strict=True):
        torch.testing.assert_close(ga.float(), gr.float(), atol=5e-2, rtol=3e-2)


@_CUDA
def test_dual_embedding_bag_matches_eager_fwd_and_bwd() -> None:
    from kernels._triton_actor import dual_embedding_bag

    torch.manual_seed(20261228)
    vocab, width, bags = 64, 384, 51
    weight_init = torch.randn((vocab, width), device="cuda", dtype=torch.bfloat16)
    indices = torch.randint(0, vocab, (420,), device="cuda", dtype=torch.long)
    lens = torch.randint(0, 15, (bags,), device="cuda", dtype=torch.long)
    lens[0] = 0
    offsets = torch.cat([torch.zeros(1, device="cuda", dtype=torch.long), lens.cumsum(0)])
    indices = indices[: int(offsets[-1])]
    coeffs = torch.randn(indices.numel(), device="cuda", dtype=torch.bfloat16)
    mask = (torch.arange(vocab, device="cuda") % 3 == 0).to(torch.uint8)

    w_ref = weight_init.clone().requires_grad_()
    is_num = mask[indices].to(w_ref.dtype)
    d_ref = F.embedding_bag(indices, w_ref, offsets, mode="sum", per_sample_weights=coeffs * (1 - is_num), include_last_offset=True)
    n_ref = F.embedding_bag(indices, w_ref, offsets, mode="sum", per_sample_weights=coeffs * is_num, include_last_offset=True)

    w_act = weight_init.clone().requires_grad_()
    d_act, n_act = dual_embedding_bag(indices, w_act, offsets, mask, coeffs)

    torch.testing.assert_close(d_act, d_ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(n_act, n_ref, atol=2e-2, rtol=2e-2)
    gd, gn = torch.randn_like(d_act), torch.randn_like(n_act)
    (d_ref * gd + n_ref * gn).sum().backward()
    (d_act * gd + n_act * gn).sum().backward()
    assert w_ref.grad is not None and w_act.grad is not None
    torch.testing.assert_close(w_act.grad, w_ref.grad, atol=5e-2, rtol=3e-2)


@_CUDA
def test_fused_qk_norm_scene_attention_matches_separate_fwd_and_bwd() -> None:
    from kernels._triton_cuda import prepare_tiled_self_attention
    from kernels._triton_learner import qk_rms_norm

    torch.manual_seed(20261229)
    starts = (0, 31, 95, 160)
    heads, head_dim = 6, 64
    qkv_init = torch.randn((160, 3, heads, head_dim), device="cuda", dtype=torch.bfloat16)
    q_norm = torch.nn.RMSNorm(head_dim, eps=1e-5, device="cuda")
    k_norm = torch.nn.RMSNorm(head_dim, eps=1e-5, device="cuda")
    with torch.no_grad():
        q_norm.weight.normal_(1.0, 0.2)
        k_norm.weight.normal_(1.0, 0.2)

    attend = prepare_tiled_self_attention(starts, device=torch.device("cuda"))()

    qkv_ref = qkv_init.clone().requires_grad_()
    qn_ref = torch.nn.RMSNorm(head_dim, eps=1e-5, device="cuda")
    kn_ref = torch.nn.RMSNorm(head_dim, eps=1e-5, device="cuda")
    with torch.no_grad():
        qn_ref.weight.copy_(q_norm.weight)
        kn_ref.weight.copy_(k_norm.weight)
    out_ref = attend(qk_rms_norm(qkv_ref, qn_ref, kn_ref))

    qkv_act = qkv_init.clone().requires_grad_()
    out_act = attend(qkv_act, q_norm, k_norm)

    torch.testing.assert_close(out_act, out_ref, atol=2e-2, rtol=2e-2)
    cotangent = torch.randn_like(out_act)
    g_ref = torch.autograd.grad(out_ref, (qkv_ref, qn_ref.weight, kn_ref.weight), cotangent)
    g_act = torch.autograd.grad(out_act, (qkv_act, q_norm.weight, k_norm.weight), cotangent)
    for ga, gr in zip(g_act, g_ref, strict=True):
        torch.testing.assert_close(ga.float(), gr.float(), atol=5e-2, rtol=3e-2)
