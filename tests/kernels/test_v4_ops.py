"""Unit tests for V4 modern operator primitives and FP32-weight DualEmbeddingBag."""

from __future__ import annotations

from collections.abc import Callable
from itertools import accumulate
from typing import Any

import pytest
import torch
import torch.nn.functional as F

from kernels import v4_ops
from kernels.v4_ops import (
    fused_residual_norm,
    fused_residual_norm_add2,
    grouped_moe_ffn,
    liger_rms_norm,
    liger_swiglu,
)

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("rows", [0, 13])
def test_shared_ffn_fallback_preserves_projection_and_gradients(rows: int) -> None:
    torch.manual_seed(116)
    x, wi, wo = (
        torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
        for shape in ((rows, 16), (74, 16), (16, 37))
    )
    expected = F.linear(liger_swiglu(F.linear(x, wi)), wo)
    actual = v4_ops.shared_swiglu_ffn(x, wi, wo)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    dy = torch.randn_like(actual)
    torch.testing.assert_close(
        torch.autograd.grad(actual, (x, wi, wo), dy), torch.autograd.grad(expected, (x, wi, wo), dy),
        rtol=0, atol=0,
    )


@_CUDA
@pytest.mark.parametrize("width,hidden", [(384, 640), (384, 896), (384, 1152), (256, 384), (256, 640), (256, 768)])
def test_sm89_shared_ffn_preserves_bf16_rounding_and_vjp(
    width: int, hidden: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("SM89 training path")
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    torch.manual_seed(117)
    rows = 4099
    x, wi, wo = (
        (torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.125).requires_grad_()
        for shape in ((rows, width), (2 * hidden, width), (width, hidden))
    )
    expected = F.linear(liger_swiglu(F.linear(x, wi)), wo)
    monkeypatch.setattr(v4_ops, "liger_swiglu", lambda *_: pytest.fail("unfused shared SwiGLU"))
    with torch.inference_mode():
        assert torch.equal(v4_ops.shared_swiglu_ffn(x, wi, wo), expected)
    actual = v4_ops.shared_swiglu_ffn(x, wi, wo)
    assert torch.equal(actual, expected)
    dy = torch.randn(width, rows, device="cuda", dtype=x.dtype).mT
    torch.testing.assert_close(
        torch.autograd.grad(actual, (x, wi, wo), dy), torch.autograd.grad(expected, (x, wi, wo), dy),
        rtol=0, atol=0,
    )


@_CUDA
@pytest.mark.parametrize("width,hidden", [(384, 512), (384, 256), (256, 384), (256, 128)])
@pytest.mark.parametrize("first", [1, 33])
def test_sm89_expert_ffn_preserves_sliced_rounding_and_vjp(
    width: int, hidden: int, first: int, monkeypatch: pytest.MonkeyPatch,
) -> None:
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("SM89 training path")
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    torch.manual_seed(257)
    sizes = (0, first, 4070 - first, 0, 12413, 0)
    starts = tuple(accumulate(sizes, initial=0))
    active = starts[-1]
    x, wi, wo = (
        (torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.125).requires_grad_()
        for shape in ((active + 7, width), (len(sizes), 2 * hidden, width), (len(sizes), width, hidden))
    )
    with torch.no_grad():
        x[active:] = torch.nan
    projected = v4_ops._SlicedMM.apply(x[:active], wi.mT, sizes)
    expected = F.pad(v4_ops._SlicedMM.apply(liger_swiglu(projected), wo.mT, sizes), (0, 0, 0, 7))
    actual = grouped_moe_ffn(x, wi.mT, wo.mT, starts)
    assert torch.equal(actual, expected)
    dy = torch.randn(width, len(x), device="cuda", dtype=x.dtype).mT
    inputs = (x, wi, wo)
    torch.testing.assert_close(
        torch.autograd.grad(actual, inputs, dy), torch.autograd.grad(expected, inputs, dy), rtol=0, atol=0,
    )


@_CUDA
def test_sm89_frozen_ffn_replays_with_fresh_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    if torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("SM89 inference path")
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    torch.manual_seed(171)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.inference_mode():
        x, wi, wo = (
            torch.randn(shape, dtype=torch.bfloat16, device="cuda") * 0.125
            for shape in ((1024, 384), (2304, 384), (384, 1152))
        )
        monkeypatch.setattr(v4_ops, "liger_swiglu", lambda *_: pytest.fail("unfused Actor SwiGLU"))
        v4_ops.shared_swiglu_ffn(x, wi, wo)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = v4_ops.shared_swiglu_ffn(x, wi, wo)
        for _ in range(2):
            x.normal_()
            expected = F.linear(liger_swiglu(F.linear(x, wi)), wo)
            graph.replay()
            assert torch.equal(actual, expected)


def _reference_moe_ffn(
    x: torch.Tensor,
    w_in_t: torch.Tensor,
    w_out_t: torch.Tensor,
    starts: tuple[int, ...],
) -> torch.Tensor:
    """Standard per-slice F.linear + F.silu SwiGLU MoE reference with zero trailing rows."""
    m_dim, width = x.shape
    num_experts = w_in_t.shape[0]
    active = starts[-1]
    if active == 0:
        return x.new_zeros((m_dim, width)) + (x[:0].sum() + w_in_t[:0].sum() + w_out_t[:0].sum()) * 0
    chunks: list[torch.Tensor] = []
    for idx in range(num_experts):
        s, e = starts[idx], starts[idx + 1]
        if s == e:
            continue
        pre = F.linear(x[s:e], w_in_t[idx].transpose(0, 1))
        gate, up = pre.chunk(2, dim=-1)
        act = F.silu(gate) * up
        chunks.append(F.linear(act, w_out_t[idx].transpose(0, 1)))
    y_active = chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=0)
    return y_active if active == m_dim else F.pad(y_active, (0, 0, 0, m_dim - active))


@pytest.mark.parametrize(
    ("m_dim", "starts"),
    [
        (8, (0, 8)),  # single expert
        (12, (0, 3, 7, 12)),  # multiple experts
        (10, (0, 0, 4, 10)),  # leading empty expert
        (10, (0, 4, 4, 10)),  # middle empty expert
        (10, (0, 4, 10, 10)),  # trailing empty expert
        (11, (0, 0, 5, 5, 5, 11)),  # multiple empty experts
        (15, (0, 3, 3, 9, 10)),  # trailing zero padding rows (active=10 < M=15)
        (6, (0, 0, 0, 0)),  # all-empty with non-zero M
        (0, (0, 0, 0)),  # zero rows
    ],
)
@pytest.mark.parametrize(
    ("device", "dtype"),
    [
        ("cpu", torch.float32),
        ("cpu", torch.bfloat16),
        pytest.param("cuda", torch.bfloat16, marks=_CUDA),
    ],
)
def test_grouped_moe_ffn_matches_reference_fwd_and_bwd(
    m_dim: int,
    starts: tuple[int, ...],
    device: str,
    dtype: torch.dtype,
) -> None:
    torch.manual_seed(20261228 + m_dim + len(starts))
    num_experts = len(starts) - 1
    width, hidden = 32, 48
    scale = 0.2
    x_init = torch.randn((m_dim, width), device=device, dtype=dtype) * scale
    wi_init = torch.randn((num_experts, width, 2 * hidden), device=device, dtype=dtype) * scale
    wo_init = torch.randn((num_experts, hidden, width), device=device, dtype=dtype) * scale

    x_ref = x_init.clone().requires_grad_()
    wi_ref = wi_init.clone().requires_grad_()
    wo_ref = wo_init.clone().requires_grad_()
    y_ref = _reference_moe_ffn(x_ref, wi_ref, wo_ref, starts)

    x_act = x_init.clone().requires_grad_()
    wi_act = wi_init.clone().requires_grad_()
    wo_act = wo_init.clone().requires_grad_()
    y_act = grouped_moe_ffn(x_act, wi_act, wo_act, starts)

    atol, rtol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-5, 1e-5)
    torch.testing.assert_close(y_act, y_ref, atol=atol, rtol=rtol)

    active = starts[-1]
    if active < m_dim:
        assert torch.count_nonzero(y_act[active:]) == 0

    grad_out = torch.randn_like(y_act)
    gx_ref, gwi_ref, gwo_ref = torch.autograd.grad(y_ref, (x_ref, wi_ref, wo_ref), grad_out)
    gx_act, gwi_act, gwo_act = torch.autograd.grad(y_act, (x_act, wi_act, wo_act), grad_out)
    torch.testing.assert_close(gx_act, gx_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(gwi_act, gwi_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(gwo_act, gwo_ref, atol=atol, rtol=rtol)

    if active < m_dim:
        assert torch.count_nonzero(gx_act[active:]) == 0
    for idx in range(num_experts):
        if starts[idx] == starts[idx + 1]:
            assert torch.count_nonzero(gwi_act[idx]) == 0
            assert torch.count_nonzero(gwo_act[idx]) == 0


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
def test_grouped_moe_ffn_broadcast_grad_col_major_and_preuploaded_offs(device: str) -> None:
    """Verify .sum().backward() (stride (0, 0) grad_out), col-major weights, and pre-uploaded offs."""
    torch.manual_seed(91)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    starts = (0, 0, 5, 9, 9)
    m_dim, width, hidden = 12, 32, 24
    num_experts = len(starts) - 1

    x = (torch.randn((m_dim, width), device=device, dtype=dtype) * 0.2).requires_grad_()
    # Column-major transposed views [E, K, N] backed by [E, N, K] parameters.
    wi_raw = (torch.randn((num_experts, 2 * hidden, width), device=device, dtype=dtype) * 0.2).requires_grad_()
    wo_raw = (torch.randn((num_experts, width, hidden), device=device, dtype=dtype) * 0.2).requires_grad_()
    offs = torch.tensor(starts[1:], dtype=torch.int32, device=device)

    y = grouped_moe_ffn(
        x, wi_raw.transpose(-2, -1), wo_raw.transpose(-2, -1), starts,
        offs=offs,
    )
    y.sum().backward()
    assert x.grad is not None and wi_raw.grad is not None and wo_raw.grad is not None
    assert torch.count_nonzero(x.grad[starts[-1]:]) == 0
    assert torch.count_nonzero(wi_raw.grad[0]) == 0
    assert torch.count_nonzero(wi_raw.grad[3]) == 0

    x_ref = x.detach().clone().requires_grad_()
    wi_ref = wi_raw.detach().clone().requires_grad_()
    wo_ref = wo_raw.detach().clone().requires_grad_()
    y_ref = _reference_moe_ffn(x_ref, wi_ref.transpose(-2, -1), wo_ref.transpose(-2, -1), starts)
    y_ref.sum().backward()
    assert x_ref.grad is not None and wi_ref.grad is not None and wo_ref.grad is not None
    atol, rtol = (3e-2, 3e-2) if dtype == torch.bfloat16 else (1e-5, 1e-5)
    torch.testing.assert_close(y.detach(), y_ref.detach(), atol=atol, rtol=rtol)
    torch.testing.assert_close(x.grad, x_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(wi_raw.grad, wi_ref.grad, atol=atol, rtol=rtol)
    torch.testing.assert_close(wo_raw.grad, wo_ref.grad, atol=atol, rtol=rtol)


@pytest.mark.parametrize("grad_x,grad_w", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("transpose", [False, True])
def test_host_sliced_mm_preserves_gradients_with_empty_experts(
    grad_x: bool, grad_w: bool, transpose: bool,
) -> None:
    torch.manual_seed(94)
    x = torch.randn(7, 8, requires_grad=grad_x)
    weights = torch.randn(5, 12, 8).mT if transpose else torch.randn(5, 8, 12)
    weights.requires_grad_(grad_w)
    actual = v4_ops._SlicedMM.apply(x, weights, (0, 2, 0, 5, 0))
    expected = torch.cat((x[:2] @ weights[1], x[2:] @ weights[3]))
    torch.testing.assert_close(actual, expected)
    params = [p for p in (x, weights) if p.requires_grad]
    grad = torch.arange(12, dtype=x.dtype).expand_as(expected)
    torch.testing.assert_close(torch.autograd.grad(actual, params, grad), torch.autograd.grad(expected, params, grad))


def test_safe_grouped_mm_guards_broadcast_grad_on_meta() -> None:
    """Prove _safe_grouped_mm eliminates PyTorch's stride-(0, 0) Invalid strides/sizes error."""
    x = torch.empty((8, 16), dtype=torch.bfloat16, device="meta", requires_grad=True)
    w = torch.empty((2, 16, 32), dtype=torch.bfloat16, device="meta", requires_grad=True)
    offs = torch.tensor([4, 8], dtype=torch.int32, device="meta")
    broadcast_grad = torch.empty((), dtype=torch.bfloat16, device="meta").expand(8, 32)

    raw_out = F.grouped_mm(x, w, offs=offs)
    with pytest.raises(RuntimeError, match="Invalid strides/sizes"):
        torch.autograd.grad(raw_out, (x, w), broadcast_grad)

    guarded_out = v4_ops._safe_grouped_mm(x, w, offs)
    gx, gw = torch.autograd.grad(guarded_out, (x, w), broadcast_grad)
    assert gx.shape == x.shape and gw.shape == w.shape


def test_grouped_moe_ffn_validation_and_layout_contracts() -> None:
    x = torch.zeros((8, 16), dtype=torch.float32)
    wi = torch.zeros((2, 16, 32), dtype=torch.float32)
    wo = torch.zeros((2, 16, 16), dtype=torch.float32)

    with pytest.raises(ValueError, match="starts\\[0\\] == 0"):
        grouped_moe_ffn(x, wi, wo, (1, 4, 8))
    with pytest.raises(ValueError, match="monotonically non-decreasing"):
        grouped_moe_ffn(x, wi, wo, (0, 6, 4))
    with pytest.raises(ValueError, match="exceeds input rows"):
        grouped_moe_ffn(x, wi, wo, (0, 4, 9))
    with pytest.raises(ValueError, match="length E \\+ 1"):
        grouped_moe_ffn(x, wi, wo, (0, 8))
    with pytest.raises(ValueError, match="2D x"):
        grouped_moe_ffn(x.unsqueeze(0), wi, wo, (0, 4, 8))
    with pytest.raises(ValueError, match="dtype mismatch"):
        grouped_moe_ffn(x.bfloat16(), wi, wo, (0, 4, 8))
    with pytest.raises(ValueError, match="1D int32 offs"):
        grouped_moe_ffn(x, wi, wo, (0, 4, 8), offs=torch.tensor([4, 8], dtype=torch.int64))

    # 16-byte stride alignment checks for F.grouped_mm (alignment=8 for BF16).
    valid_row_major = torch.empty((2, 16, 32), dtype=torch.bfloat16)
    valid_col_major = torch.empty((2, 32, 16), dtype=torch.bfloat16).transpose(-2, -1)
    v4_ops._validate_grouped_mm_3d_layout("w", valid_row_major, 8)
    v4_ops._validate_grouped_mm_3d_layout("w", valid_col_major, 8)

    bad_unaligned = torch.empty((2, 16, 12), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="16-byte aligned"):
        v4_ops._validate_grouped_mm_3d_layout("w", bad_unaligned, 8)
    bad_strided = torch.empty((2, 16, 64), dtype=torch.bfloat16)[:, :, ::2]
    with pytest.raises(ValueError, match="16-byte aligned"):
        v4_ops._validate_grouped_mm_3d_layout("w", bad_strided, 8)
    bad_broadcast = torch.empty((1, 16, 32), dtype=torch.bfloat16).expand(2, 16, 32)
    with pytest.raises(ValueError, match="16-byte aligned"):
        v4_ops._validate_grouped_mm_3d_layout("w", bad_broadcast, 8)


@_CUDA
def test_cuda_grouped_moe_ffn_fail_fast_on_dtype_and_alignment() -> None:
    x_fp32 = torch.zeros((8, 16), device="cuda", dtype=torch.float32)
    wi_fp32 = torch.zeros((2, 16, 32), device="cuda", dtype=torch.float32)
    wo_fp32 = torch.zeros((2, 16, 16), device="cuda", dtype=torch.float32)
    with pytest.raises(ValueError, match="requires bfloat16"):
        grouped_moe_ffn(x_fp32, wi_fp32, wo_fp32, (0, 4, 8))

    x_bad = torch.zeros((8, 12), device="cuda", dtype=torch.bfloat16)
    wi_bad = torch.zeros((2, 12, 32), device="cuda", dtype=torch.bfloat16)
    wo_bad = torch.zeros((2, 16, 12), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="multiples of 8"):
        grouped_moe_ffn(x_bad, wi_bad, wo_bad, (0, 4, 8))


@pytest.mark.parametrize("shape", [(0, 32), (7, 32), (2, 5, 32)])
@pytest.mark.parametrize(
    ("x_dtype", "out_dtype"),
    [
        (torch.float32, None),
        (torch.float32, torch.bfloat16),
        (torch.bfloat16, None),
        (torch.bfloat16, torch.bfloat16),
        (torch.bfloat16, torch.float32),
    ],
)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
def test_liger_rms_norm_matches_reference_fwd_and_bwd(
    shape: tuple[int, ...],
    x_dtype: torch.dtype,
    out_dtype: torch.dtype | None,
    device: str,
) -> None:
    torch.manual_seed(303)
    width = shape[-1]
    x_init = torch.randn(shape, device=device, dtype=x_dtype)
    w_init = torch.randn(width, device=device, dtype=torch.float32) * 0.5 + 1.0
    eps = 1e-5
    expected_dtype = x_dtype if out_dtype is None else out_dtype

    x_ref = x_init.clone().requires_grad_()
    w_ref = w_init.clone().requires_grad_()
    y_ref = F.rms_norm(x_ref.float(), (width,), w_ref.float(), eps).to(expected_dtype)

    x_act = x_init.clone().requires_grad_()
    w_act = w_init.clone().requires_grad_()
    y_act = liger_rms_norm(x_act, w_act, eps, out_dtype=out_dtype)

    assert y_act.dtype == expected_dtype and y_act.shape == shape
    atol, rtol = (2e-2, 2e-2) if torch.bfloat16 in (x_dtype, expected_dtype) else (1e-5, 1e-5)
    torch.testing.assert_close(y_act, y_ref, atol=atol, rtol=rtol)

    grad_out = torch.randn_like(y_act)
    gx_ref, gw_ref = torch.autograd.grad(y_ref, (x_ref, w_ref), grad_out)
    gx_act, gw_act = torch.autograd.grad(y_act, (x_act, w_act), grad_out)
    assert gx_act.dtype == x_dtype and gw_act.dtype == torch.float32
    torch.testing.assert_close(gx_act, gx_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(gw_act, gw_ref, atol=atol, rtol=rtol)


def test_liger_rms_norm_dispatch_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="at least 1D"):
        liger_rms_norm(torch.tensor(1.0), torch.ones(1))
    with pytest.raises(ValueError, match="must match width"):
        liger_rms_norm(torch.zeros((4, 16)), torch.ones(8))

    # eps=None resolves to float32 machine epsilon.
    x = torch.randn((4, 16), dtype=torch.float32)
    w = torch.ones(16, dtype=torch.float32)
    torch.testing.assert_close(
        liger_rms_norm(x, w, None),
        F.rms_norm(x, (16,), w, torch.finfo(torch.float32).eps),
    )

    # Verify CUDA dispatch selects Liger when out_dtype == x.dtype and Triton fused cast otherwise.
    liger_calls: list[tuple[Any, ...]] = []
    triton_calls: list[tuple[torch.dtype, torch.dtype]] = []

    class _FakeLigerRMSNorm(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, *args: Any) -> torch.Tensor:
            liger_calls.append(args)
            inp, weight, eps = args[0], args[1], args[2]
            return F.rms_norm(inp.float(), (inp.shape[-1],), weight.float(), eps).to(inp.dtype)

        @staticmethod
        def backward(ctx: Any, *grad_outputs: Any) -> tuple[Any, ...]:
            return (None,) * 6

    def _fake_triton(
        inp: torch.Tensor, weight: torch.Tensor, eps: float, out_dtype: torch.dtype,
    ) -> torch.Tensor:
        triton_calls.append((inp.dtype, out_dtype))
        return F.rms_norm(inp.float(), (inp.shape[-1],), weight.float(), eps).to(out_dtype)

    monkeypatch.setattr(v4_ops, "use_scene_kernels", lambda _dev: True)
    monkeypatch.setattr(v4_ops, "_load_liger_rms_norm", lambda: _FakeLigerRMSNorm)
    monkeypatch.setattr(v4_ops, "_triton_rms_norm_weight", _fake_triton)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda _self: True))

    x_bf16 = torch.randn((3, 16), dtype=torch.bfloat16)
    y_same = liger_rms_norm(x_bf16, w, 1e-5, out_dtype=torch.bfloat16)
    assert y_same.dtype == torch.bfloat16
    assert len(liger_calls) == 1 and not triton_calls
    assert liger_calls[0][3:] == (0.0, "gemma", False)

    y_cast = liger_rms_norm(x, w, 1e-5, out_dtype=torch.bfloat16)
    assert y_cast.dtype == torch.bfloat16
    assert triton_calls == [(torch.float32, torch.bfloat16)]


@pytest.mark.parametrize("shape", [(0, 32), (9, 32), (2, 5, 48)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
def test_liger_swiglu_matches_reference(
    shape: tuple[int, ...], dtype: torch.dtype, device: str,
) -> None:
    torch.manual_seed(404)
    proj_init = torch.randn(shape, device=device, dtype=dtype)
    proj_ref = proj_init.clone().requires_grad_()
    gate_r, up_r = proj_ref.chunk(2, dim=-1)
    y_ref = F.silu(gate_r) * up_r

    proj_act = proj_init.clone().requires_grad_()
    y_act = liger_swiglu(proj_act)

    atol, rtol = (2e-2, 2e-2) if dtype == torch.bfloat16 else (1e-5, 1e-5)
    torch.testing.assert_close(y_act, y_ref, atol=atol, rtol=rtol)
    grad_out = torch.randn_like(y_act)
    (g_ref,) = torch.autograd.grad(y_ref, (proj_ref,), grad_out)
    (g_act,) = torch.autograd.grad(y_act, (proj_act,), grad_out)
    torch.testing.assert_close(g_act, g_ref, atol=atol, rtol=rtol)


def test_liger_swiglu_validation() -> None:
    with pytest.raises(ValueError, match="even trailing dimension"):
        liger_swiglu(torch.zeros((4, 15)))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
def test_fused_residual_norm_and_add2_fwd_and_bwd(device: str) -> None:
    torch.manual_seed(505)
    n_rows, width = 10, 32
    layer = torch.nn.RMSNorm(width, eps=1e-5).to(device)
    x = torch.randn((n_rows, width), device=device, dtype=torch.float32, requires_grad=True)
    b1 = torch.randn((n_rows, width), device=device, dtype=torch.bfloat16, requires_grad=True)
    res, normed = fused_residual_norm(x, b1, layer)
    assert res.dtype == torch.float32 and normed.dtype == torch.bfloat16
    expected_res = x + b1.float()
    expected_norm = F.rms_norm(expected_res, (width,), layer.weight.float(), 1e-5).to(torch.bfloat16)
    torch.testing.assert_close(res, expected_res, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(normed, expected_norm, atol=2e-2, rtol=2e-2)
    gx, gb1, gw = torch.autograd.grad((res, normed), (x, b1, layer.weight), (torch.randn_like(res), torch.randn_like(normed)))
    assert gx.shape == x.shape and gb1.dtype == torch.bfloat16 and gw.shape == layer.weight.shape

    # add2 with partial branch2_inv bijection + -1 sentinel rows.
    b2 = torch.randn((4, width), device=device, dtype=torch.bfloat16, requires_grad=True)
    inv = torch.tensor([-1, 2, -1, 0, -1, -1, 3, -1, 1, -1], device=device, dtype=torch.int32)
    x2 = x.detach().clone().requires_grad_()
    b1_2 = b1.detach().clone().requires_grad_()
    res2, normed2 = fused_residual_norm_add2(x2, b1_2, b2, layer, branch2_inv=inv)
    assert res2.dtype == torch.float32 and normed2.dtype == torch.bfloat16
    mapped = torch.zeros_like(b1_2)
    for row_idx, src_idx in enumerate(inv.tolist()):
        if src_idx >= 0:
            mapped[row_idx] = b2[src_idx]
    exp_res2 = x2 + (b1_2.float() + mapped.float()).to(torch.bfloat16).float()
    exp_norm2 = F.rms_norm(exp_res2, (width,), layer.weight.float(), 1e-5).to(torch.bfloat16)
    torch.testing.assert_close(res2, exp_res2, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(normed2, exp_norm2, atol=2e-2, rtol=2e-2)
    gx2, gb1_2, gb2_2 = torch.autograd.grad(
        (res2, normed2), (x2, b1_2, b2), (torch.randn_like(res2), torch.randn_like(normed2)),
    )
    assert gx2.shape == x2.shape and gb1_2.shape == b1_2.shape and gb2_2.shape == b2.shape


def test_dual_embedding_bag_fp32_weight_and_out_dtype_contract(
    import_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    actor = import_triton_module("kernels._triton_actor")
    indices = torch.tensor([1, 4, 2, 7], dtype=torch.long)
    offsets = torch.tensor([0, 2, 4], dtype=torch.long)
    mask = torch.arange(16) % 2 == 0
    coeffs = torch.tensor([0.5, 1.5, -1.0, 2.0], dtype=torch.bfloat16)

    fwd_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    bwd_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    class _RecordKernel:
        def __init__(self, log: list[tuple[tuple[Any, ...], dict[str, Any]]]) -> None:
            self._log = log

        def __getitem__(self, _grid: tuple[int, ...]) -> Callable[..., None]:
            def _launch(*args: Any, **kwargs: Any) -> None:
                self._log.append((args, kwargs))
            return _launch

    monkeypatch.setattr(actor, "_dual_bag_sum", _RecordKernel(fwd_calls))
    monkeypatch.setattr(actor, "_dual_bag_bwd", _RecordKernel(bwd_calls))

    # Training contract: FP32 weight + out_dtype=bfloat16 passes FP32 weight directly and
    # returns the exact FP32 dw buffer without a BF16 round-trip cast.
    w_fp32 = torch.randn((16, 32), dtype=torch.float32, requires_grad=True)
    d_out, n_out = actor.dual_embedding_bag(
        indices, w_fp32, offsets, mask, coeffs, out_dtype=torch.bfloat16,
    )
    assert d_out.dtype == torch.bfloat16 and n_out.dtype == torch.bfloat16
    assert d_out.shape == (2, 32) and n_out.shape == (2, 32)
    assert len(fwd_calls) == 1
    assert fwd_calls[0][0][1] is w_fp32
    assert fwd_calls[0][0][5].dtype == torch.bfloat16
    assert fwd_calls[0][0][6].dtype == torch.bfloat16

    (dw_fp32,) = torch.autograd.grad(
        (d_out, n_out), (w_fp32,), (torch.zeros_like(d_out), torch.zeros_like(n_out)),
    )
    assert len(bwd_calls) == 1
    assert bwd_calls[0][1]["WEIGHT_BF16"] is False
    # Exact tensor identity confirms zero .to(bfloat16) copy/cast on FP32 dw.
    assert dw_fp32 is bwd_calls[0][0][6]
    assert dw_fp32.dtype == torch.float32

    # Inference / frozen BF16 weight compatibility: out_dtype defaults to weight.dtype (bfloat16).
    fwd_calls.clear()
    bwd_calls.clear()
    w_bf16 = torch.randn((16, 32), dtype=torch.bfloat16, requires_grad=True)
    d_bf16, n_bf16 = actor.dual_embedding_bag(indices, w_bf16, offsets, mask, coeffs)
    assert d_bf16.dtype == torch.bfloat16 and n_bf16.dtype == torch.bfloat16
    (dw_bf16,) = torch.autograd.grad(
        (d_bf16, n_bf16), (w_bf16,), (torch.zeros_like(d_bf16), torch.zeros_like(n_bf16)),
    )
    assert bwd_calls[0][1]["WEIGHT_BF16"] is True
    assert dw_bf16.dtype == torch.bfloat16

    # 0-row batch with FP32 weight + out_dtype=bfloat16 skips launches and preserves dtypes.
    fwd_calls.clear()
    bwd_calls.clear()
    d0, n0 = actor.dual_embedding_bag(
        indices[:0], w_fp32, torch.zeros(1, dtype=torch.long), mask, None, out_dtype=torch.bfloat16,
    )
    assert d0.shape == (0, 32) and d0.dtype == torch.bfloat16 and n0.dtype == torch.bfloat16
    (dw0,) = torch.autograd.grad((d0, n0), (w_fp32,), (torch.empty_like(d0), torch.empty_like(n0)))
    assert dw0.dtype == torch.float32 and torch.count_nonzero(dw0) == 0
    assert not fwd_calls and not bwd_calls


@_CUDA
@pytest.mark.parametrize("weighted", [True, False])
@pytest.mark.parametrize("out_dtype", [torch.bfloat16, torch.float32])
def test_cuda_dual_embedding_bag_fp32_weight_matches_eager(
    weighted: bool, out_dtype: torch.dtype,
) -> None:
    from kernels._triton_actor import dual_embedding_bag

    torch.manual_seed(20261229)
    vocab, width, bags = 48, 256, 37
    w_init = torch.randn((vocab, width), device="cuda", dtype=torch.float32)
    lens = torch.randint(0, 12, (bags,), device="cuda", dtype=torch.long)
    lens[0] = 0
    offsets = torch.cat([torch.zeros(1, device="cuda", dtype=torch.long), lens.cumsum(0)])
    indices = torch.randint(0, vocab, (int(offsets[-1]),), device="cuda", dtype=torch.long)
    coeffs = torch.randn(indices.numel(), device="cuda", dtype=torch.bfloat16) if weighted else None
    mask = (torch.arange(vocab, device="cuda") % 3 == 0).to(torch.uint8)

    w_ref = w_init.clone().requires_grad_()
    is_num = mask[indices].to(torch.float32)
    base = torch.ones_like(is_num) if coeffs is None else coeffs.float()
    d_ref = F.embedding_bag(
        indices, w_ref, offsets, mode="sum", per_sample_weights=base * (1.0 - is_num), include_last_offset=True,
    ).to(out_dtype)
    n_ref = F.embedding_bag(
        indices, w_ref, offsets, mode="sum", per_sample_weights=base * is_num, include_last_offset=True,
    ).to(out_dtype)

    w_act = w_init.clone().requires_grad_()
    d_act, n_act = dual_embedding_bag(indices, w_act, offsets, mask, coeffs, out_dtype=out_dtype)
    assert d_act.dtype == out_dtype and n_act.dtype == out_dtype

    atol, rtol = (2e-2, 2e-2) if out_dtype == torch.bfloat16 else (1e-5, 1e-5)
    torch.testing.assert_close(d_act, d_ref, atol=atol, rtol=rtol)
    torch.testing.assert_close(n_act, n_ref, atol=atol, rtol=rtol)

    gd, gn = torch.randn_like(d_act), torch.randn_like(n_act)
    (dw_ref,) = torch.autograd.grad((d_ref, n_ref), (w_ref,), (gd, gn))
    (dw_act,) = torch.autograd.grad((d_act, n_act), (w_act,), (gd, gn))
    assert dw_act.dtype == torch.float32
    torch.testing.assert_close(dw_act, dw_ref, atol=1e-4, rtol=1e-4)
