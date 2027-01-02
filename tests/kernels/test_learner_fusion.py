"""CUDA VJPs for the learner residual stream."""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn.functional as F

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


def test_relu_squared_config_preserves_full_row_tiles_across_architectures(
    import_triton_module: Callable[[str], Any],
) -> None:
    triton_cuda = import_triton_module("kernels._triton_cuda")

    assert triton_cuda._relu_squared_config(224, backward=False) == (4, 256, 4)
    assert triton_cuda._relu_squared_config(672, backward=False) == (4, 1024, 8)
    assert triton_cuda._relu_squared_config(672, backward=True) == (2, 1024, 8)
    assert triton_cuda._relu_squared_config(1024, backward=False) == (4, 1024, 8)
    assert triton_cuda._relu_squared_config(1024, backward=True) == (2, 1024, 8)
    assert triton_cuda._relu_squared_config(1280, backward=False) == (4, 256, 4)
    assert triton_cuda._relu_squared_config(1280, backward=True) == (4, 256, 4)
    assert triton_cuda._relu_squared_config(1536, backward=False) == (4, 512, 4)
    assert triton_cuda._relu_squared_config(1536, backward=True) == (2, 512, 4)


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
    from kernels._triton_learner import residual_norm
    from kernels.nn_ops import _triton_rms_norm_weight

    torch.manual_seed(20261225)
    layer = torch.nn.RMSNorm(width, eps=1e-5, device="cuda")
    with torch.no_grad():
        layer.weight.normal_()
    x = torch.randn((rows, width), device="cuda", dtype=dtype, requires_grad=True)
    branch = torch.randn((rows, width), device="cuda", dtype=dtype, requires_grad=True)

    out = _triton_rms_norm_weight(x, layer.weight, 1e-5, dtype)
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
