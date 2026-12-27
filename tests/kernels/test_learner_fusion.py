"""CUDA VJPs for the learner residual stream and asymmetric PCGrad."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from autospire.torch_model.recipe_policy import _PCGradSplit

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def test_rms_norm_tile_and_bwd_programs_scale_with_width_and_sm_count(
    import_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    learner = import_triton_module("kernels._triton_learner")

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


def test_swiglu_config_preserves_full_row_tiles_across_architectures(
    import_triton_module: Callable[[str], Any],
) -> None:
    triton_cuda = import_triton_module("kernels._triton_cuda")

    assert triton_cuda._swiglu_config(224, backward=False) == (4, 256, 4)
    assert triton_cuda._swiglu_config(672, backward=False) == (2, 1024, 8)
    assert triton_cuda._swiglu_config(672, backward=True) == (1, 1024, 8)
    assert triton_cuda._swiglu_config(1024, backward=False) == (2, 1024, 8)
    assert triton_cuda._swiglu_config(1024, backward=True) == (1, 1024, 8)
    assert triton_cuda._swiglu_config(1280, backward=False) == (4, 256, 4)
    assert triton_cuda._swiglu_config(1280, backward=True) == (2, 256, 4)
    assert triton_cuda._swiglu_config(1536, backward=False) == (2, 512, 4)
    assert triton_cuda._swiglu_config(1536, backward=True) == (1, 512, 4)


_PCGRAD_DEVICES = ["cpu", pytest.param("cuda", marks=_CUDA)]


def _analytic_pcgrad_fp64(
    cap: float | None,
    policy: torch.Tensor | None,
    auxiliary: torch.Tensor | None,
    critic: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Independent closed-form FP64 reference for asymmetric PCGrad + trunk sum."""
    ref_tensor = policy if policy is not None else (auxiliary if auxiliary is not None else critic)
    assert ref_tensor is not None
    pol = torch.zeros_like(ref_tensor, dtype=torch.float64) if policy is None else policy.double()
    out = pol.clone()
    report: torch.Tensor | None = None
    if auxiliary is not None:
        diff = auxiliary.double()
        if cap is None:
            out = out + diff
        else:
            pol_norm = float(torch.linalg.vector_norm(pol).item())
            diff_norm = float(torch.linalg.vector_norm(diff).item())
            dot = float((diff * pol).sum().item())
            has_pol = pol_norm > 1e-8
            has_both = has_pol and diff_norm > 1e-8
            conflict = has_pol and dot < 0.0
            if conflict:
                proj = diff - (dot / (pol_norm * pol_norm)) * pol
                roundoff = (2.0 * torch.finfo(torch.float32).eps) * diff.abs()
                resolved = bool((proj.abs() > roundoff).any().item())
            else:
                proj = diff
                resolved = True
            proj_norm = float(torch.linalg.vector_norm(proj).item())
            if has_pol and (not conflict or resolved):
                scale = min(1.0, (cap * pol_norm) / (proj_norm if proj_norm > 0.0 else 1.0))
            else:
                scale = 0.0
            eff = proj * scale
            eff_norm = float(torch.linalg.vector_norm(eff).item())
            out = pol + eff
            report = torch.tensor(
                [
                    dot / (pol_norm * diff_norm) if has_both else 0.0,
                    1.0 if (has_both and conflict) else 0.0,
                    diff_norm / pol_norm if has_both else 0.0,
                    eff_norm / pol_norm if has_both else 0.0,
                    1.0 if has_both else 0.0,
                ],
                dtype=torch.float32,
                device=ref_tensor.device,
            )
    if critic is not None:
        out = out + critic.double()
    return out, report


@pytest.mark.parametrize("device", _PCGRAD_DEVICES)
@pytest.mark.parametrize("scenario", ["orthogonal", "positive", "conflicting", "multi_block_conflicting"])
@pytest.mark.parametrize("cap", [0.0, 0.2, 4.0])
def test_pcgrad_projection_and_stats_match_analytic_expectation(
    device: str, scenario: str, cap: float,
) -> None:
    torch.manual_seed(197)
    if scenario == "orthogonal":
        # Disjoint support across blocks -> dot == 0 exactly.
        policy = torch.zeros(4096, device=device)
        auxiliary = torch.zeros(4096, device=device)
        policy[:1024] = torch.randn(1024, device=device)
        auxiliary[2048:3072] = torch.randn(1024, device=device)
    elif scenario == "positive":
        policy = torch.randn(1024, device=device)
        auxiliary = 0.5 * policy + torch.randn(1024, device=device) * 0.1
    elif scenario == "conflicting":
        # Closed-form 2D conflict: pol = (3, 4), aux = (-5, 0) -> dot = -15, proj = (-16/5, 12/5).
        policy = torch.tensor([3.0, 4.0], device=device)
        auxiliary = torch.tensor([-5.0, 0.0], device=device)
    else:
        policy = torch.randn(67, 2897, device=device).T
        auxiliary = torch.randn_like(policy) - policy

    stats: list[torch.Tensor] = []
    output = torch.zeros_like(policy, requires_grad=True)
    branches = _PCGradSplit.apply(output, cap, stats)
    torch.autograd.backward(branches[:2], (policy, auxiliary))
    assert output.grad is not None and len(stats) == 1

    expected_grad, expected_stats = _analytic_pcgrad_fp64(cap, policy, auxiliary)
    assert expected_stats is not None
    torch.testing.assert_close(output.grad, expected_grad.to(policy.dtype), rtol=1e-5, atol=2e-6)
    torch.testing.assert_close(stats[0], expected_stats, rtol=1e-5, atol=2e-6)

    if cap == 0.0:
        torch.testing.assert_close(output.grad, policy, rtol=0.0, atol=0.0)
        assert stats[0][3].item() == 0.0
    elif scenario == "conflicting":
        # Projected auxiliary contribution must be orthogonal to policy gradient.
        eff = output.grad.double() - policy.double()
        assert abs(float((eff * policy.double()).sum().item())) < 1e-5
        assert stats[0][1].item() == 1.0
    elif scenario == "orthogonal":
        assert stats[0][0].item() == pytest.approx(0.0, abs=1e-6)
        assert stats[0][1].item() == 0.0


@pytest.mark.parametrize("device", _PCGRAD_DEVICES)
def test_pcgrad_projects_antiparallel_gradients_across_scales(device: str) -> None:
    scales = torch.tensor([1.e-8, 1.e-7, 1., 1.e3], device=device)[:, None]
    policy = scales * torch.tensor([[3., 4.]], device=device)
    grads: list[torch.Tensor] = []
    stats: list[torch.Tensor] = []
    for pol in policy:
        output = torch.zeros_like(pol, requires_grad=True)
        branches = _PCGradSplit.apply(output, 0.2, stats)
        torch.autograd.backward(branches[:2], (pol, -pol))
        assert output.grad is not None
        grads.append(output.grad)

    torch.testing.assert_close(torch.stack(grads) / scales, policy / scales, rtol=1e-6, atol=1e-6)
    expected = torch.tensor([-1., 1., 1., 0., 1.], device=device)
    torch.testing.assert_close(torch.stack(stats), expected.expand(4, -1), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("device", _PCGRAD_DEVICES)
def test_pcgrad_unequal_scales_preserve_resolvable_orthogonal_directions(device: str) -> None:
    # Use multiple blocks, including a small orthogonal component on a distant block.
    policy = torch.zeros(6, 4096, device=device)
    policy[:, 0] = torch.tensor([3e-7, 1e-7, 3e-7, 3e-7, 1.5e-8, 1.5e-8], device=device)
    successor = torch.zeros_like(policy)
    successor[:, 0] = torch.tensor([-1.5, -0.3, -1.5, -1.5, -1e-8, 1e-8], device=device)
    successor[2:4, -1] = torch.tensor([3e-8, 1.5e-6], device=device)
    grads: list[torch.Tensor] = []
    stats: list[torch.Tensor] = []
    for pol, succ in zip(policy, successor, strict=True):
        output = torch.zeros_like(pol, requires_grad=True)
        branches = _PCGradSplit.apply(output, 0.2, stats)
        torch.autograd.backward(branches[:2], (pol, succ))
        assert output.grad is not None
        grads.append(output.grad)

    expected = policy.clone()
    expected[2:4, -1] = torch.tensor([3e-8, 6e-8], device=device)
    expected[5, 0] *= 1.2
    torch.testing.assert_close(torch.stack(grads), expected, rtol=1e-6, atol=0.)
    torch.testing.assert_close(torch.stack(stats)[:, 3], torch.tensor([0., 0., 0.1, 0.2, 0., 0.], device=device),
                               rtol=1e-6, atol=0.)


@pytest.mark.parametrize("device", _PCGRAD_DEVICES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("has_policy,has_successor,cap", [
    (True, True, 0.2),
    (True, True, None),
    (True, False, 0.2),
    (False, False, None),
])
def test_pcgrad_critic_reductions_and_trunk_sum_match_analytic(
    monkeypatch: pytest.MonkeyPatch, device: str, dtype: torch.dtype,
    has_policy: bool, has_successor: bool, cap: float | None,
) -> None:
    torch.manual_seed(720)
    policy = torch.randn(67, 1029, device=device).T.to(dtype)
    auxiliary = torch.randn_like(policy) - policy
    critic = torch.randn_like(policy) + policy * 0.5
    active = (has_policy, has_successor, True)

    output = torch.zeros_like(policy, dtype=dtype, requires_grad=True)
    stats: list[torch.Tensor] = []
    branches = _PCGradSplit.apply(output, cap, stats)
    if device == "cuda":
        monkeypatch.setattr("kernels.torch_device.copy_from_host_", lambda *_: pytest.fail("PCGrad uploaded in backward"))
    grads = (policy, auxiliary, critic)
    torch.autograd.backward(
        [branch for branch, used in zip(branches, active, strict=True) if used],
        [grad for grad, used in zip(grads, active, strict=True) if used],
    )
    assert output.grad is not None

    # The analytic FP64 reference receives the exact same rounded input gradients
    # and rounds only after projection and addition of the scaled Critic gradient.
    expected_grad, expected_report = _analytic_pcgrad_fp64(
        cap,
        policy if has_policy else None,
        auxiliary if has_successor else None,
        critic,
    )
    torch.testing.assert_close(output.grad, expected_grad.to(dtype))
    if expected_report is None:
        assert stats == []
    else:
        assert len(stats) == 1
        torch.testing.assert_close(stats[0], expected_report, rtol=1e-5, atol=2e-6)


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
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("width", [67, 256, 384, 512, 1024])
@pytest.mark.parametrize("rows", [0, 3, 4099])
def test_cuda_residual_norm_add2_matches_unfused_fwd_and_bwd(dtype: torch.dtype, width: int, rows: int) -> None:
    from kernels._triton_learner import residual_norm, residual_norm_add2

    torch.manual_seed(20261227)
    layer = torch.nn.RMSNorm(width, eps=1e-5, device="cuda")
    with torch.no_grad():
        layer.weight.normal_()
    x = torch.randn((rows, width), device="cuda", dtype=dtype, requires_grad=True)
    b1 = torch.randn((rows, width), device="cuda", dtype=dtype, requires_grad=True)
    b2 = torch.randn((rows, width), device="cuda", dtype=dtype, requires_grad=True)

    res, normed = residual_norm_add2(x, b1, b2, layer)

    xu = x.detach().clone().requires_grad_(True)
    b1u = b1.detach().clone().requires_grad_(True)
    b2u = b2.detach().clone().requires_grad_(True)
    layer_u = torch.nn.RMSNorm(width, eps=1e-5, device="cuda")
    with torch.no_grad():
        layer_u.weight.copy_(layer.weight)
    res_u, norm_u = residual_norm(xu, b1u + b2u, layer_u)

    torch.testing.assert_close(res, res_u, rtol=0, atol=0)
    torch.testing.assert_close(normed, norm_u, rtol=0, atol=0)

    if rows > 0:
        dr = torch.randn_like(res)
        dn = torch.randn_like(normed)
        grads = torch.autograd.grad((res, normed), (x, b1, b2, layer.weight), (dr, dn))
        grads_u = torch.autograd.grad((res_u, norm_u), (xu, b1u, b2u, layer_u.weight), (dr, dn))
        torch.testing.assert_close(grads[0], grads_u[0], rtol=0, atol=0)
        torch.testing.assert_close(grads[1], grads_u[1], rtol=0, atol=0)
        torch.testing.assert_close(grads[2], grads_u[2], rtol=0, atol=0)
        torch.testing.assert_close(grads[3], grads_u[3], rtol=1e-4, atol=1e-4)

    with torch.no_grad():
        res_ng, norm_ng = residual_norm_add2(x.detach(), b1.detach(), b2.detach(), layer)
        torch.testing.assert_close(res_ng, res_u.detach(), rtol=0, atol=0)
        torch.testing.assert_close(norm_ng, norm_u.detach(), rtol=0, atol=0)


def test_residual_norm_add2_validation_zero_rows_and_shared_branch_grad(
    import_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    learner = import_triton_module("kernels._triton_learner")
    width = 32
    layer = torch.nn.RMSNorm(width, eps=1e-5)
    with torch.no_grad():
        layer.weight.normal_()

    with pytest.raises(ValueError, match="matching 2D shapes"):
        learner.residual_norm_add2(torch.zeros(width), torch.zeros(width), torch.zeros(width), layer)
    with pytest.raises(ValueError, match="matching 2D shapes"):
        learner.residual_norm_add2(torch.zeros(4, width), torch.zeros(3, width), torch.zeros(4, width), layer)
    with pytest.raises(ValueError, match="matching branch dtypes"):
        learner.residual_norm_add2(
            torch.zeros(4, width, dtype=torch.bfloat16),
            torch.zeros(4, width, dtype=torch.bfloat16),
            torch.zeros(4, width, dtype=torch.float32),
            layer,
        )

    fwd_calls: list[int] = []
    bwd_calls: list[int] = []

    class _SimAdd2Fwd:
        def __getitem__(self, _grid: Any) -> Callable[..., None]:
            def _launch(x: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor, w: torch.Tensor,
                        res: torch.Tensor, out: torch.Tensor, eps: float, n: int, *_args: Any, **_kw: Any) -> None:
                fwd_calls.append(int(n))
                with torch.no_grad():
                    branch = (b1.float() + b2.float()).to(b1.dtype).float()
                    skip = (x.float() + branch).to(res.dtype)
                    res.copy_(skip)
                    xf = skip.float()
                    scale = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
                    out.copy_((xf * scale * w.float()).to(out.dtype))
            return _launch

    class _SimBwd:
        def __getitem__(self, _grid: Any) -> Callable[..., None]:
            def _launch(residual: torch.Tensor, w: torch.Tensor, dr: torch.Tensor, dn: torch.Tensor,
                        dx: torch.Tensor, db: torch.Tensor | None, dw: torch.Tensor, eps: float,
                        n: int, *_args: Any, **_kw: Any) -> None:
                bwd_calls.append(int(n))
                with torch.no_grad():
                    xf = residual.float()
                    scale = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
                    y = xf * scale
                    weighted = dn.float() * w.float()
                    dot = (weighted * y).mean(-1, keepdim=True)
                    grad_x = scale * (weighted - y * dot) + dr.float()
                    dx.copy_(grad_x.to(dx.dtype))
                    if db is not None:
                        db.copy_(grad_x.to(db.dtype))
                    dw.zero_()
                    dw[0].copy_((dn.float() * y).sum(0))
            return _launch

    monkeypatch.setattr(learner, "_rms_norm_add2_fwd", _SimAdd2Fwd())
    monkeypatch.setattr(learner, "_rms_norm_bwd", _SimBwd())

    # Zero rows skip both kernels and produce zero weight gradient.
    x0 = torch.empty((0, width), dtype=torch.bfloat16, requires_grad=True)
    b10 = torch.empty((0, width), dtype=torch.bfloat16, requires_grad=True)
    b20 = torch.empty((0, width), dtype=torch.bfloat16, requires_grad=True)
    r0, n0 = learner.residual_norm_add2(x0, b10, b20, layer)
    g0 = torch.autograd.grad((r0, n0), (x0, b10, b20, layer.weight), (torch.empty_like(r0), torch.empty_like(n0)))
    assert torch.count_nonzero(g0[3]) == 0
    assert not fwd_calls and not bwd_calls

    # Non-zero rows match unfused BF16 branch-sum rounding + RMSNorm in fwd and bwd.
    torch.manual_seed(42)
    x = torch.randn((11, width), dtype=torch.bfloat16, requires_grad=True)
    b1 = torch.randn((11, width), dtype=torch.bfloat16, requires_grad=True)
    b2 = torch.randn((11, width), dtype=torch.bfloat16, requires_grad=True)
    res, normed = learner.residual_norm_add2(x, b1, b2, layer)
    assert fwd_calls == [11]

    xr = x.detach().clone().requires_grad_(True)
    b1r = b1.detach().clone().requires_grad_(True)
    b2r = b2.detach().clone().requires_grad_(True)
    wr = layer.weight.detach().clone().requires_grad_(True)
    res_ref = xr + (b1r + b2r)
    norm_ref = F.rms_norm(res_ref.float(), (width,), wr.float(), 1e-5).to(torch.bfloat16)
    torch.testing.assert_close(res, res_ref, rtol=0, atol=0)
    torch.testing.assert_close(normed, norm_ref, rtol=1e-2, atol=1e-2)

    dr = torch.randn_like(res)
    dn = torch.randn_like(normed)
    dx, db1, db2, dw = torch.autograd.grad((res, normed), (x, b1, b2, layer.weight), (dr, dn))
    dx_r, db1_r, db2_r, dw_r = torch.autograd.grad((res_ref, norm_ref), (xr, b1r, b2r, wr), (dr, dn))
    assert bwd_calls == [11]
    torch.testing.assert_close(dx, dx_r, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(db1, db1_r, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(db2, db2_r, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(dw, dw_r, rtol=1e-3, atol=1e-3)

    # Verify _ResidualNormAdd2.backward shares one branch gradient tensor without copying.
    class _Ctx:
        saved_tensors = (res.detach(), layer.weight.detach())
        tile = learner._rms_norm_tile(width)
        branch_dtype = torch.bfloat16
        eps = 1e-5

    g_same = learner._ResidualNormAdd2.backward(_Ctx(), dr, dn)
    assert g_same[1] is g_same[2]
    assert g_same[0] is g_same[1]

    # When stream dtype (FP32) differs from branch dtype (BF16), db1 is db2 and distinct from dx.
    class _CtxMixed:
        saved_tensors = (res.detach().float(), layer.weight.detach())
        tile = learner._rms_norm_tile(width)
        branch_dtype = torch.bfloat16
        eps = 1e-5

    g_mixed = learner._ResidualNormAdd2.backward(_CtxMixed(), dr.float(), dn)
    assert g_mixed[0].dtype == torch.float32
    assert g_mixed[1].dtype == torch.bfloat16
    assert g_mixed[1] is g_mixed[2]
    assert g_mixed[1] is not g_mixed[0]

    # Differentiating only one output (dr=None or dn=None) succeeds cleanly.
    _, normed2 = learner.residual_norm_add2(x, b1, b2, layer)
    only_norm_grads = torch.autograd.grad(normed2, (x, b1, b2, layer.weight), dn)
    assert all(torch.isfinite(g).all().item() for g in only_norm_grads)


def test_residual_norm_add2_branch2_inv_validation_and_simulated_fwd_bwd(
    import_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    learner = import_triton_module("kernels._triton_learner")
    width = 32
    layer = torch.nn.RMSNorm(width, eps=1e-5)
    with torch.no_grad():
        layer.weight.normal_()

    valid_inv = torch.tensor([1, 0, -1, -1], dtype=torch.int32)
    with pytest.raises(ValueError, match="branch2_inv"):
        learner.residual_norm_add2(
            torch.zeros(4, width), torch.zeros(4, width), torch.zeros(5, width), layer, branch2_inv=valid_inv,
        )
    with pytest.raises(ValueError, match="1D branch2_inv"):
        learner.residual_norm_add2(
            torch.zeros(4, width), torch.zeros(4, width), torch.zeros(2, width), layer,
            branch2_inv=torch.zeros((4, 1), dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="1D branch2_inv"):
        learner.residual_norm_add2(
            torch.zeros(4, width), torch.zeros(4, width), torch.zeros(2, width), layer,
            branch2_inv=torch.zeros(3, dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="int32 or int64"):
        learner.residual_norm_add2(
            torch.zeros(4, width), torch.zeros(4, width), torch.zeros(2, width), layer,
            branch2_inv=torch.zeros(4, dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="matching branch dtypes"):
        learner.residual_norm_add2(
            torch.zeros(4, width, dtype=torch.bfloat16),
            torch.zeros(4, width, dtype=torch.bfloat16),
            torch.zeros(2, width, dtype=torch.float32),
            layer,
            branch2_inv=valid_inv,
        )

    fwd_calls: list[tuple[int, bool]] = []
    bwd_calls: list[tuple[int, bool]] = []

    class _SimAdd2FwdIdx:
        def __getitem__(self, _grid: Any) -> Callable[..., None]:
            def _launch(
                x: torch.Tensor, b1: torch.Tensor, b2: torch.Tensor, w: torch.Tensor,
                res: torch.Tensor, out: torch.Tensor, eps: float, n: int,
                _d: int, _block: int, _rows: int,
                b2_inv: torch.Tensor | None = None, has_b2_idx: bool = False, **_kw: Any,
            ) -> None:
                fwd_calls.append((int(n), bool(has_b2_idx)))
                with torch.no_grad():
                    if has_b2_idx:
                        assert b2_inv is not None
                        valid = b2_inv >= 0
                        if b2.shape[0] == 0:
                            b2_unperm = torch.zeros_like(b1)
                        else:
                            gathered = b2.index_select(0, b2_inv.clamp_min(0).to(torch.int64))
                            b2_unperm = torch.where(valid[:, None], gathered, 0.0)
                    else:
                        b2_unperm = b2
                    branch = (b1.float() + b2_unperm.float()).to(b1.dtype).float()
                    skip = (x.float() + branch).to(res.dtype)
                    res.copy_(skip)
                    xf = skip.float()
                    scale = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
                    out.copy_((xf * scale * w.float()).to(out.dtype))
            return _launch

    class _SimBwdIdx:
        def __getitem__(self, _grid: Any) -> Callable[..., None]:
            def _launch(
                residual: torch.Tensor, w: torch.Tensor, dr: torch.Tensor, dn: torch.Tensor,
                dx: torch.Tensor, db: torch.Tensor | None, dw: torch.Tensor, eps: float,
                n: int, _d: int, _block: int, _rows: int, _has_res: bool,
                b2_inv: torch.Tensor | None = None, db2: torch.Tensor | None = None,
                has_b2_idx: bool = False, **_kw: Any,
            ) -> None:
                bwd_calls.append((int(n), bool(has_b2_idx)))
                with torch.no_grad():
                    xf = residual.float()
                    scale = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
                    y = xf * scale
                    weighted = dn.float() * w.float()
                    dot = (weighted * y).mean(-1, keepdim=True)
                    grad_x = scale * (weighted - y * dot) + dr.float()
                    dx.copy_(grad_x.to(dx.dtype))
                    if db is not None:
                        db.copy_(grad_x.to(db.dtype))
                    if has_b2_idx:
                        assert b2_inv is not None and db2 is not None
                        valid = b2_inv >= 0
                        if valid.any():
                            db2[b2_inv[valid].to(torch.int64)] = grad_x[valid].to(db2.dtype)
                    dw.zero_()
                    dw[0].copy_((dn.float() * y).sum(0))
            return _launch

    monkeypatch.setattr(learner, "_rms_norm_add2_fwd", _SimAdd2FwdIdx())
    monkeypatch.setattr(learner, "_rms_norm_bwd", _SimBwdIdx())

    # Zero rows skip both kernels and produce zero weight grad + empty db2.
    x0 = torch.empty((0, width), dtype=torch.bfloat16, requires_grad=True)
    b10 = torch.empty((0, width), dtype=torch.bfloat16, requires_grad=True)
    b20 = torch.empty((0, width), dtype=torch.bfloat16, requires_grad=True)
    inv0 = torch.empty((0,), dtype=torch.int32)
    r0, n0 = learner.residual_norm_add2(x0, b10, b20, layer, branch2_inv=inv0)
    g0 = torch.autograd.grad((r0, n0), (x0, b10, b20, layer.weight), (torch.empty_like(r0), torch.empty_like(n0)))
    assert g0[2].shape == (0, width) and torch.count_nonzero(g0[3]) == 0
    assert not fwd_calls and not bwd_calls

    # Test full bijection (active == N) and tail padding (active < N with -1 sentinel), int32 & int64,
    # and both matching (BF16) and mixed (FP32 stream / BF16 branch) dtypes.
    torch.manual_seed(20261230)
    for n_rows, active_rows, inv_dtype, stream_dtype in (
        (11, 11, torch.int32, torch.bfloat16),
        (15, 11, torch.int32, torch.bfloat16),
        (15, 11, torch.int64, torch.float32),
    ):
        fwd_calls.clear()
        bwd_calls.clear()
        perm = torch.randperm(active_rows)
        inv = torch.full((n_rows,), -1, dtype=inv_dtype)
        inv[:active_rows].scatter_(0, perm, torch.arange(active_rows, dtype=inv_dtype))

        x = torch.randn((n_rows, width), dtype=stream_dtype, requires_grad=True)
        b1 = torch.randn((n_rows, width), dtype=torch.bfloat16, requires_grad=True)
        b2 = torch.randn((active_rows, width), dtype=torch.bfloat16, requires_grad=True)

        res, normed = learner.residual_norm_add2(x, b1, b2, layer, branch2_inv=inv)
        assert fwd_calls == [(n_rows, True)]

        xr = x.detach().clone().requires_grad_(True)
        b1r = b1.detach().clone().requires_grad_(True)
        b2r = b2.detach().clone().requires_grad_(True)
        wr = layer.weight.detach().clone().requires_grad_(True)
        b2_unperm = F.pad(b2r.index_select(0, inv[:active_rows].long()), (0, 0, 0, n_rows - active_rows))
        res_ref = (xr.float() + (b1r + b2_unperm).float()).to(stream_dtype)
        norm_ref = F.rms_norm(res_ref.float(), (width,), wr.float(), 1e-5).to(torch.bfloat16)
        torch.testing.assert_close(res, res_ref, rtol=0, atol=0)
        torch.testing.assert_close(normed, norm_ref, rtol=1e-2, atol=1e-2)

        dr = torch.randn_like(res)
        dn = torch.randn_like(normed)
        dx, db1, db2, dw = torch.autograd.grad((res, normed), (x, b1, b2, layer.weight), (dr, dn))
        dx_r, db1_r, db2_r, dw_r = torch.autograd.grad((res_ref, norm_ref), (xr, b1r, b2r, wr), (dr, dn))
        assert bwd_calls == [(n_rows, True)]
        assert dx.dtype == stream_dtype and db1.dtype == torch.bfloat16 and db2.dtype == torch.bfloat16
        torch.testing.assert_close(dx, dx_r, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(db1, db1_r, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(db2, db2_r, rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(dw, dw_r, rtol=1e-3, atol=1e-3)

        # When branch2 does not require grad, backward skips DB2 scatter cleanly.
        bwd_calls.clear()
        res_nb2, norm_nb2 = learner.residual_norm_add2(x, b1, b2.detach(), layer, branch2_inv=inv)
        torch.autograd.grad((res_nb2, norm_nb2), (x, b1, layer.weight), (dr, dn))
        assert bwd_calls == [(n_rows, False)]

        # No-grad forward matches.
        with torch.no_grad():
            res_ng, norm_ng = learner.residual_norm_add2(x.detach(), b1.detach(), b2.detach(), layer, branch2_inv=inv)
            torch.testing.assert_close(res_ng, res.detach(), rtol=0, atol=0)
            torch.testing.assert_close(norm_ng, normed.detach(), rtol=0, atol=0)


@_CUDA
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("inv_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("width", [67, 384, 512])
@pytest.mark.parametrize("rows,active_rows", [(0, 0), (13, 13), (19, 11), (4099, 3977)])
def test_cuda_residual_norm_add2_with_branch2_inv_matches_unfused_fwd_and_bwd(
    dtype: torch.dtype, inv_dtype: torch.dtype, width: int, rows: int, active_rows: int,
) -> None:
    from kernels._triton_learner import residual_norm, residual_norm_add2

    torch.manual_seed(20261231)
    layer = torch.nn.RMSNorm(width, eps=1e-5, device="cuda")
    with torch.no_grad():
        layer.weight.normal_()
    x = torch.randn((rows, width), device="cuda", dtype=dtype, requires_grad=True)
    b1 = torch.randn((rows, width), device="cuda", dtype=dtype, requires_grad=True)
    b2 = torch.randn((active_rows, width), device="cuda", dtype=dtype, requires_grad=True)

    inv = torch.full((rows,), -1, device="cuda", dtype=inv_dtype)
    if active_rows > 0:
        perm = torch.randperm(active_rows, device="cuda")
        inv[:active_rows].scatter_(0, perm, torch.arange(active_rows, device="cuda", dtype=inv_dtype))

    res, normed = residual_norm_add2(x, b1, b2, layer, branch2_inv=inv)

    xu = x.detach().clone().requires_grad_(True)
    b1u = b1.detach().clone().requires_grad_(True)
    b2u = b2.detach().clone().requires_grad_(True)
    layer_u = torch.nn.RMSNorm(width, eps=1e-5, device="cuda")
    with torch.no_grad():
        layer_u.weight.copy_(layer.weight)
    if active_rows == 0:
        b2u_unperm = torch.zeros_like(b1u)
    else:
        b2u_unperm = b2u.index_select(0, inv[:active_rows].long())
        if active_rows < rows:
            b2u_unperm = F.pad(b2u_unperm, (0, 0, 0, rows - active_rows))
    res_u, norm_u = residual_norm(xu, b1u + b2u_unperm, layer_u)

    torch.testing.assert_close(res, res_u, rtol=0, atol=0)
    torch.testing.assert_close(normed, norm_u, rtol=0, atol=0)

    if rows > 0:
        dr = torch.randn_like(res)
        dn = torch.randn_like(normed)
        grads = torch.autograd.grad((res, normed), (x, b1, b2, layer.weight), (dr, dn))
        grads_u = torch.autograd.grad((res_u, norm_u), (xu, b1u, b2u, layer_u.weight), (dr, dn))
        torch.testing.assert_close(grads[0], grads_u[0], rtol=0, atol=0)
        torch.testing.assert_close(grads[1], grads_u[1], rtol=0, atol=0)
        torch.testing.assert_close(grads[2], grads_u[2], rtol=0, atol=0)
        torch.testing.assert_close(grads[3], grads_u[3], rtol=1e-4, atol=1e-4)

    with torch.no_grad():
        res_ng, norm_ng = residual_norm_add2(x.detach(), b1.detach(), b2.detach(), layer, branch2_inv=inv)
        torch.testing.assert_close(res_ng, res_u.detach(), rtol=0, atol=0)
        torch.testing.assert_close(norm_ng, norm_u.detach(), rtol=0, atol=0)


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


def test_dual_channel_norm_validation_zero_rows_and_3d_shape(
    import_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    learner = import_triton_module("kernels._triton_learner")
    width = 64
    disc_norm = torch.nn.RMSNorm(width, eps=1e-5)
    num_norm = torch.nn.RMSNorm(width, eps=1e-5)
    out_norm = torch.nn.RMSNorm(width, eps=1e-5)
    scale = torch.ones(width)

    # Shape mismatch must raise ValueError.
    with pytest.raises(ValueError, match="matching shapes"):
        learner.dual_channel_norm(torch.zeros(4, width), torch.zeros(3, width), disc_norm, num_norm, scale)
    with pytest.raises(ValueError, match="matching shapes"):
        learner.dual_channel_norm(torch.zeros(2, 3, width), torch.zeros(6, width), disc_norm, num_norm, scale)

    fwd_calls: list[tuple[tuple[int, ...], int]] = []
    bwd_calls: list[tuple[tuple[int, ...], int]] = []

    class _RecordKernel:
        def __init__(self, log: list[tuple[tuple[int, ...], int]], n_index: int) -> None:
            self._log = log
            self._n_index = n_index

        def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
            def _launch(*args: Any, **_kwargs: Any) -> None:
                self._log.append((grid, int(args[self._n_index])))
            return _launch

    monkeypatch.setattr(learner, "_dual_channel_norm_fwd", _RecordKernel(fwd_calls, 10))
    monkeypatch.setattr(learner, "_dual_channel_norm_bwd", _RecordKernel(bwd_calls, 16))

    # 0-row inputs (2D and 3D) skip kernel launches in both fwd and bwd.
    for empty_shape in ((0, width), (2, 0, width)):
        d0 = torch.empty(empty_shape, dtype=torch.bfloat16, requires_grad=True)
        n0 = torch.empty(empty_shape, dtype=torch.bfloat16, requires_grad=True)
        y0 = learner.dual_channel_norm(d0, n0, disc_norm, num_norm, scale, out_norm, out_dtype=torch.bfloat16)
        assert y0.shape == empty_shape and y0.dtype == torch.bfloat16
        grads0 = torch.autograd.grad(y0, (d0, n0, disc_norm.weight, num_norm.weight, out_norm.weight), torch.empty_like(y0))
        assert grads0[0].shape == empty_shape and grads0[1].shape == empty_shape
        assert all(torch.count_nonzero(g) == 0 for g in grads0[2:])
    assert not fwd_calls and not bwd_calls

    # 3D inputs flatten leading dimensions to 2D for the kernel and restore shape.
    d3 = torch.zeros((3, 5, width), dtype=torch.bfloat16, requires_grad=True)
    n3 = torch.zeros((3, 5, width), dtype=torch.bfloat16, requires_grad=True)
    y3 = learner.dual_channel_norm(d3, n3, disc_norm, num_norm, scale, out_norm, out_dtype=torch.bfloat16)
    assert y3.shape == (3, 5, width)
    assert fwd_calls == [((4,), 15)]
    gd3, gn3 = torch.autograd.grad(y3, (d3, n3), torch.zeros_like(y3))
    assert gd3.shape == (3, 5, width) and gn3.shape == (3, 5, width)
    assert bwd_calls == [((4,), 15)]


def test_dual_embedding_bag_validation_zero_rows_and_bool_mask(
    import_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    actor = import_triton_module("kernels._triton_actor")
    weight = torch.zeros((16, 32), dtype=torch.bfloat16, requires_grad=True)
    indices = torch.tensor([1, 2, 3], dtype=torch.long)
    offsets = torch.tensor([0, 2, 3], dtype=torch.long)
    bool_mask = torch.arange(16) % 2 == 0

    # per_sample_weights.requires_grad must raise ValueError.
    bad_weights = torch.ones(3, dtype=torch.bfloat16, requires_grad=True)
    with pytest.raises(ValueError, match="per_sample_weights"):
        actor.dual_embedding_bag(indices, weight, offsets, bool_mask, bad_weights)

    fwd_calls: list[tuple[tuple[int, ...], tuple[Any, ...]]] = []
    bwd_calls: list[tuple[tuple[int, ...], tuple[Any, ...]]] = []

    class _RecordKernel:
        def __init__(self, log: list[tuple[tuple[int, ...], tuple[Any, ...]]]) -> None:
            self._log = log

        def __getitem__(self, grid: tuple[int, ...]) -> Callable[..., None]:
            def _launch(*args: Any, **_kwargs: Any) -> None:
                self._log.append((grid, args))
            return _launch

    monkeypatch.setattr(actor, "_dual_bag_sum", _RecordKernel(fwd_calls))
    monkeypatch.setattr(actor, "_dual_bag_bwd", _RecordKernel(bwd_calls))

    # 0-row batch skips both forward and backward kernel launches.
    zero_offsets = torch.zeros(1, dtype=torch.long)
    d0, n0 = actor.dual_embedding_bag(indices[:0], weight, zero_offsets, bool_mask, None)
    assert d0.shape == (0, 32) and n0.shape == (0, 32)
    (dw0,) = torch.autograd.grad((d0, n0), (weight,), (torch.empty_like(d0), torch.empty_like(n0)))
    assert dw0.shape == weight.shape and torch.count_nonzero(dw0) == 0
    assert not fwd_calls and not bwd_calls

    # weights=None + bool mask converts mask to uint8 view and passes None coeffs to both kernels.
    d_out, n_out = actor.dual_embedding_bag(indices, weight, offsets, bool_mask, None)
    assert d_out.shape == (2, 32) and n_out.shape == (2, 32)
    assert len(fwd_calls) == 1
    assert fwd_calls[0][1][3].dtype == torch.uint8 and fwd_calls[0][1][4] is None
    torch.autograd.grad((d_out, n_out), (weight,), (torch.zeros_like(d_out), torch.zeros_like(n_out)))
    assert len(bwd_calls) == 1
    assert bwd_calls[0][1][2].dtype == torch.uint8 and bwd_calls[0][1][3] is None


def test_qk_rms_norm_split_and_fused_attention_boundary_contracts(
    import_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    learner = import_triton_module("kernels._triton_learner")
    triton_attn = import_triton_module("kernels._triton_attention")

    qkv = torch.zeros((12, 3, 4, 32), dtype=torch.bfloat16)
    dqkv = torch.zeros_like(qkv)
    qw = torch.ones(32)
    kw = torch.ones(32)

    # Shape, contiguity, and active-row validation.
    with pytest.raises(ValueError, match=r"\[T, 3, H, D\]"):
        learner.qk_rms_norm_split_fwd(torch.zeros((12, 2, 4, 32)), qw, kw, 1e-5, 1e-5)
    with pytest.raises(ValueError, match="contiguous"):
        learner.qk_rms_norm_split_fwd(qkv.transpose(0, 2), qw, kw, 1e-5, 1e-5)
    with pytest.raises(ValueError, match="contiguous"):
        learner.qk_rms_norm_split_fwd(torch.zeros((24, 3, 4, 32))[::2], qw, kw, 1e-5, 1e-5)
    with pytest.raises(ValueError, match="active"):
        learner.qk_rms_norm_split_fwd(qkv, qw, kw, 1e-5, 1e-5, active=13)
    with pytest.raises(ValueError, match="active"):
        learner.qk_rms_norm_inplace_bwd(qkv, qw, kw, dqkv, 1e-5, 1e-5, active=-1)
    with pytest.raises(ValueError, match="contiguous"):
        learner.qk_rms_norm_inplace_bwd(qkv, qw, kw, torch.zeros((24, 3, 4, 32), dtype=torch.bfloat16)[::2], 1e-5, 1e-5)

    fwd_rows: list[int] = []
    bwd_rows: list[int] = []

    class _RecordQKFwd:
        def __getitem__(self, _grid: Any) -> Callable[..., None]:
            def _launch(*args: Any, **_kwargs: Any) -> None:
                fwd_rows.append(int(args[6]))
            return _launch

    class _RecordQKBwd:
        def __getitem__(self, _grid: Any) -> Callable[..., None]:
            def _launch(*args: Any, **_kwargs: Any) -> None:
                bwd_rows.append(int(args[9]))
            return _launch

    monkeypatch.setattr(learner, "_qk_rms_norm_fwd", _RecordQKFwd())
    monkeypatch.setattr(learner, "_qk_rms_norm_bwd", _RecordQKBwd())

    # active=0 skips kernel launches and returns exact zero weight grads.
    qk0 = learner.qk_rms_norm_split_fwd(qkv, qw, kw, 1e-5, 1e-5, active=0)
    assert qk0.shape == (12, 2, 4, 32)
    dqw0, dkw0 = learner.qk_rms_norm_inplace_bwd(qkv, qw, kw, dqkv, 1e-5, 1e-5, active=0)
    assert torch.count_nonzero(dqw0) == 0 and torch.count_nonzero(dkw0) == 0
    assert not fwd_rows and not bwd_rows

    # active=7 passes n_rows=7 instead of full padded T=12.
    learner.qk_rms_norm_split_fwd(qkv, qw, kw, 1e-5, 1e-5, active=7)
    learner.qk_rms_norm_inplace_bwd(qkv, qw, kw, dqkv, 1e-5, 1e-5, active=7)
    assert fwd_rows == [7] and bwd_rows == [7]

    # Verify prepare_tiled_self_attention QK-Norm contract without CUDA.
    monkeypatch.setattr(
        triton_attn, "pack_indices_to_device",
        lambda arrays, _dev, dtype=torch.int32: tuple(torch.as_tensor(a, dtype=dtype) for a in arrays),
    )
    monkeypatch.setattr(
        triton_attn, "_tiled_forward",
        lambda q, *_args, **_kwargs: (torch.zeros_like(q), torch.zeros(q.shape[:2])),
    )
    monkeypatch.setattr(triton_attn, "_tiled_backward", lambda *_args, **_kwargs: None)

    starts = (0, 3, 7)
    attend = triton_attn.prepare_tiled_self_attention(starts, device=torch.device("cpu"))()
    assert not hasattr(attend, "supports_qk_norm")
    q_norm = torch.nn.RMSNorm(32, eps=1e-5)
    k_norm = torch.nn.RMSNorm(32, eps=1e-5)

    with pytest.raises(ValueError, match="q_norm and k_norm"):
        attend(qkv, q_norm, None)
    with pytest.raises(ValueError, match="q_norm and k_norm"):
        attend(qkv, None, k_norm)

    # No-grad default inplace=False uses split_fwd with active=7 and does not touch qkv.
    fwd_rows.clear()
    bwd_rows.clear()
    inplace_calls: list[bool] = []
    orig_qk_rms_norm = learner.qk_rms_norm

    def _spy_qk_rms_norm(*args: Any, inplace: bool = False, **kwargs: Any) -> torch.Tensor:
        inplace_calls.append(inplace)
        return orig_qk_rms_norm(*args, inplace=inplace, **kwargs)

    monkeypatch.setattr(learner, "qk_rms_norm", _spy_qk_rms_norm)
    qkv_orig = torch.randn((12, 3, 4, 32), dtype=torch.bfloat16)
    qkv_snap = qkv_orig.clone()
    with torch.inference_mode():
        attend(qkv_orig, q_norm, k_norm)
        assert torch.equal(qkv_orig, qkv_snap)
        assert fwd_rows == [7] and not inplace_calls

        attend(qkv_orig, q_norm, k_norm, inplace=True)
        assert inplace_calls == [True]

    # Grad-enabled passes active=7 to both split_fwd and inplace_bwd.
    fwd_rows.clear()
    bwd_rows.clear()
    qkv_grad = torch.randn((12, 3, 4, 32), dtype=torch.bfloat16, requires_grad=True)
    out = attend(qkv_grad, q_norm, k_norm)
    torch.autograd.grad(out, (qkv_grad, q_norm.weight, k_norm.weight), torch.zeros_like(out))
    assert fwd_rows == [7] and bwd_rows == [7]


@_CUDA
@pytest.mark.parametrize("with_out_norm", [True, False])
@pytest.mark.parametrize("shape", [(0, 64), (259, 64), (3, 17, 384), (259, 512)])
def test_dual_channel_norm_matches_eager_fwd_and_bwd(with_out_norm: bool, shape: tuple[int, ...]) -> None:
    from kernels._triton_learner import dual_channel_norm

    torch.manual_seed(20261227)
    width = shape[-1]
    disc = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    num = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
    if disc.numel() > 0:
        disc.reshape(-1, width)[0].zero_()
        num.reshape(-1, width)[0].zero_()
        if disc.reshape(-1, width).shape[0] > 1:
            num.reshape(-1, width)[1].zero_()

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

    assert y_act.shape == shape
    torch.testing.assert_close(y_act, y_ref, atol=2e-2, rtol=2e-2)
    if disc.numel() > 0:
        assert torch.all(y_act.reshape(-1, width)[0] == 0)

    cotangent = torch.randn_like(y_act)
    ref_vars = [d_t, n_t, dw_t, nw_t, s_t] + ([] if ow_t is None else [ow_t])
    act_vars = [d_f, n_f, disc_norm.weight, num_norm.weight, s_f] + ([] if out_norm is None else [out_norm.weight])
    g_ref = torch.autograd.grad(y_ref, ref_vars, cotangent)
    g_act = torch.autograd.grad(y_act, act_vars, cotangent)
    for ga, gr in zip(g_act, g_ref, strict=True):
        torch.testing.assert_close(ga.float(), gr.float(), atol=5e-2, rtol=3e-2)


@_CUDA
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("mask_dtype", [torch.uint8, torch.bool])
@pytest.mark.parametrize("bags", [0, 51])
def test_dual_embedding_bag_matches_eager_fwd_and_bwd(
    weighted: bool, mask_dtype: torch.dtype, bags: int,
) -> None:
    from kernels._triton_actor import dual_embedding_bag

    torch.manual_seed(20261228)
    vocab, width = 64, 384
    weight_init = torch.randn((vocab, width), device="cuda", dtype=torch.bfloat16)
    if bags == 0:
        indices = torch.empty((0,), device="cuda", dtype=torch.long)
        offsets = torch.zeros(1, device="cuda", dtype=torch.long)
    else:
        indices = torch.randint(0, vocab, (420,), device="cuda", dtype=torch.long)
        lens = torch.randint(0, 15, (bags,), device="cuda", dtype=torch.long)
        lens[0] = 0
        offsets = torch.cat([torch.zeros(1, device="cuda", dtype=torch.long), lens.cumsum(0)])
        indices = indices[: int(offsets[-1])]
    coeffs = torch.randn(indices.numel(), device="cuda", dtype=torch.bfloat16) if weighted else None
    mask = (torch.arange(vocab, device="cuda") % 3 == 0).to(mask_dtype)

    w_ref = weight_init.clone().requires_grad_()
    is_num = mask[indices].to(w_ref.dtype)
    base = torch.ones_like(is_num) if coeffs is None else coeffs
    d_ref = F.embedding_bag(indices, w_ref, offsets, mode="sum", per_sample_weights=base * (1 - is_num), include_last_offset=True)
    n_ref = F.embedding_bag(indices, w_ref, offsets, mode="sum", per_sample_weights=base * is_num, include_last_offset=True)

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
    from kernels._triton_attention import prepare_tiled_self_attention
    from kernels._triton_learner import qk_rms_norm

    torch.manual_seed(20261229)
    starts = (0, 31, 95, 160)
    active = starts[-1]
    padded_rows = active + 19
    heads, head_dim = 6, 64
    qkv_init = torch.randn((padded_rows, 3, heads, head_dim), device="cuda", dtype=torch.bfloat16)
    qkv_clean = qkv_init.clone()
    qkv_clean[active:] = 0.0
    qkv_nan_tail = qkv_init.clone()
    qkv_nan_tail[active:] = float("nan")

    q_norm = torch.nn.RMSNorm(head_dim, eps=1e-5, device="cuda")
    k_norm = torch.nn.RMSNorm(head_dim, eps=1e-5, device="cuda")
    with torch.no_grad():
        q_norm.weight.normal_(1.0, 0.2)
        k_norm.weight.normal_(1.0, 0.2)

    attend = prepare_tiled_self_attention(starts, device=torch.device("cuda"))()

    with pytest.raises(ValueError, match="q_norm and k_norm"):
        attend(qkv_clean, q_norm, None)

    qkv_ref = qkv_clean[:active].clone().requires_grad_()
    qn_ref = torch.nn.RMSNorm(head_dim, eps=1e-5, device="cuda")
    kn_ref = torch.nn.RMSNorm(head_dim, eps=1e-5, device="cuda")
    with torch.no_grad():
        qn_ref.weight.copy_(q_norm.weight)
        kn_ref.weight.copy_(k_norm.weight)
    out_ref = attend(qk_rms_norm(qkv_ref, qn_ref, kn_ref))

    # Padded tail containing NaN must not pollute output or weight gradients.
    qkv_act = qkv_nan_tail.clone().requires_grad_()
    out_act = attend(qkv_act, q_norm, k_norm)
    assert torch.isfinite(out_act).all().item()
    assert torch.all(out_act[active:] == 0).item()
    torch.testing.assert_close(out_act[:active], out_ref, atol=2e-2, rtol=2e-2)

    cotangent = torch.randn_like(out_act)
    g_ref = torch.autograd.grad(out_ref, (qkv_ref, qn_ref.weight, kn_ref.weight), cotangent[:active])
    g_act = torch.autograd.grad(out_act, (qkv_act, q_norm.weight, k_norm.weight), cotangent)
    assert torch.isfinite(g_act[0]).all().item()
    assert torch.all(g_act[0][active:] == 0).item()
    torch.testing.assert_close(g_act[0][:active].float(), g_ref[0].float(), atol=5e-2, rtol=3e-2)
    for ga, gr in zip(g_act[1:], g_ref[1:], strict=True):
        assert torch.isfinite(ga).all().item()
        torch.testing.assert_close(ga.float(), gr.float(), atol=5e-2, rtol=3e-2)

    # Default inplace=False in inference mode must not mutate caller qkv.
    with torch.inference_mode():
        qkv_ro = qkv_clean.clone()
        qkv_snap = qkv_ro.clone()
        out_inf = attend(qkv_ro, q_norm, k_norm)
        assert torch.equal(qkv_ro, qkv_snap)
        torch.testing.assert_close(out_inf[:active], out_ref, atol=2e-2, rtol=2e-2)

        # Explicit inplace=True in inference mode normalizes only [:active] and leaves padded tail intact.
        qkv_ip = qkv_nan_tail.clone()
        tail_before = qkv_ip[active:].clone()
        out_ip = attend(qkv_ip, q_norm, k_norm, inplace=True)
        assert torch.isfinite(out_ip).all().item()
        assert torch.all(out_ip[active:] == 0).item()
        torch.testing.assert_close(out_ip[:active], out_ref, atol=2e-2, rtol=2e-2)
        assert torch.equal(torch.isnan(qkv_ip[active:]), torch.isnan(tail_before))


def test_qk_rms_norm_validates_active_bounds_cpu(import_triton_module: Any) -> None:
    learner = import_triton_module("kernels._triton_learner")
    qkv = torch.randn((8, 3, 2, 16))
    q_norm = torch.nn.RMSNorm(16)
    k_norm = torch.nn.RMSNorm(16)
    with torch.no_grad():
        with pytest.raises(ValueError, match="active"):
            learner.qk_rms_norm(qkv, q_norm, k_norm, inplace=True, active=9)
        with pytest.raises(ValueError, match="active"):
            learner.qk_rms_norm(qkv, q_norm, k_norm, inplace=True, active=-1)
