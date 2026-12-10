"""Independent float64 recurrence and analytic VJP protect the FP32 scan."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from numpy.typing import NDArray

from kernels import torch_affine_scan
from kernels.torch_affine_scan import affine_scan

_MPS_ONLY = (
    pytest.mark.metal,
    pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Metal/MPS required"),
)

_DEVICES = (
    torch.device("cpu"),
    pytest.param(torch.device("mps"), marks=_MPS_ONLY),
)


def _oracle(
    gate: torch.Tensor, candidate: torch.Tensor, state: torch.Tensor, cotangent: torch.Tensor,
) -> tuple[NDArray[np.float64], ...]:
    # This oracle neither calls a production scan nor differentiates PyTorch code.
    g, c, initial, dh = (
        value.detach().cpu().numpy().astype(np.float64)
        for value in (gate, candidate, state, cotangent)
    )
    a = np.exp(-np.logaddexp(0.0, g))
    z = np.exp(-np.logaddexp(0.0, -g))
    sigmoid_c = np.exp(-np.logaddexp(0.0, -c))
    p = np.where(c >= 0, c + 0.5, sigmoid_c)
    hidden = np.empty_like(g)
    previous = initial.copy()
    for time in range(g.shape[1]):
        previous = z[:, time] * p[:, time] + a[:, time] * previous
        hidden[:, time] = previous
    dg, dc = np.zeros_like(g), np.zeros_like(c)
    adjoint = np.zeros_like(initial)
    for time in reversed(range(g.shape[1])):
        adjoint += dh[:, time]
        carry = initial if time == 0 else hidden[:, time - 1]
        dg[:, time] = adjoint * z[:, time] * a[:, time] * (p[:, time] - carry)
        dc[:, time] = adjoint * z[:, time] * np.where(
            c[:, time] >= 0, 1.0, sigmoid_c[:, time] * (1.0 - sigmoid_c[:, time]),
        )
        adjoint *= a[:, time]
    return hidden, dg, dc, adjoint


def _scan_with_vjp(
    gate: torch.Tensor, candidate: torch.Tensor, state: torch.Tensor, cotangent: torch.Tensor,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    # Detaching preserves noncontiguous strides while creating leaf tensors for autograd.
    g = gate.detach().requires_grad_(True)
    c = candidate.detach().requires_grad_(True)
    s = state.detach().requires_grad_(True)
    output = affine_scan(g, c, s)
    dg, dc, ds = torch.autograd.grad(output, (g, c, s), grad_outputs=cotangent)
    return output, (dg, dc, ds)


def _assert_oracle(
    gate: torch.Tensor, candidate: torch.Tensor, state: torch.Tensor, cotangent: torch.Tensor,
) -> None:
    expected = _oracle(gate, candidate, state, cotangent)
    output, gradients = _scan_with_vjp(gate, candidate, state, cotangent)
    for actual, reference in zip((output, *gradients), expected, strict=True):
        assert actual.dtype == torch.float32
        assert actual.device.type == gate.device.type
        actual_np = actual.detach().cpu().numpy()
        assert np.isfinite(actual_np).all()
        np.testing.assert_allclose(actual_np, reference, atol=3e-5, rtol=5e-4)


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("length", [1, 2, 7, 64, 65, 129, 1025])
@pytest.mark.parametrize("final_only", [False, True])
def test_hidden_and_all_three_vjps_match_independent_oracle(
    device: torch.device, length: int, final_only: bool,
) -> None:
    shape = (2, length, 8)
    gate = torch.tensor([-1000.0, -40.0, -8.0, 0.0, 8.0, 40.0, 1000.0, 1.0], dtype=torch.float32, device=device).expand(shape)
    candidate = torch.tensor(
        [-1000.0, -10.0, -0.001, 0.0, 0.001, 1.0, 1e4, 1.0], dtype=torch.float32, device=device,
    ).expand(shape)
    state = torch.tensor([[1.0, -0.5, 0.25, 1.5, -1.0, 0.5, 0.75, 2.0]] * 2, dtype=torch.float32, device=device)
    rng = np.random.default_rng(802 + length)
    cotangent = torch.from_numpy(rng.normal(size=shape).astype(np.float32)).to(device)
    if final_only:
        mask = torch.arange(length, device=device)[None, :, None] == length - 1
        cotangent = torch.where(mask, cotangent, torch.zeros_like(cotangent))
    _assert_oracle(gate, candidate, state, cotangent)


@pytest.mark.parametrize("device", _DEVICES)
def test_large_steady_candidate_roundoff_is_bounded_in_input_scale(device: torch.device) -> None:
    # FP32 hidden at scale 1e4 has an ulp near 1e-3. Its use in p-previous
    # can give tiny gate VJPs that absolute 3e-5 cannot resolve. Compare all
    # outputs and analytic VJPs in units of the candidate's scale instead.
    shape = (2, 129, 1)
    gate = torch.ones(shape, dtype=torch.float32, device=device)
    candidate = torch.full(shape, 1e4, dtype=torch.float32, device=device)
    state = torch.ones((2, 1), dtype=torch.float32, device=device)
    cotangent = torch.from_numpy(np.random.default_rng(86).normal(size=shape).astype(np.float32)).to(device)
    expected = _oracle(gate, candidate, state, cotangent)
    output, gradients = _scan_with_vjp(gate, candidate, state, cotangent)
    for actual, reference in zip((output, *gradients), expected, strict=True):
        np.testing.assert_allclose(
            actual.detach().cpu().numpy() / 1e4, reference / 1e4, atol=3e-7, rtol=5e-4,
        )


@pytest.mark.parametrize("device", _DEVICES)
def test_saturated_gate_gradient_does_not_cancel_to_zero(device: torch.device) -> None:
    gate = torch.tensor([[[40.0, -40.0]]], dtype=torch.float32, device=device, requires_grad=True)
    candidate = torch.ones_like(gate)
    state = torch.zeros((1, 2), dtype=torch.float32, device=device)
    (gradient,) = torch.autograd.grad(affine_scan(gate, candidate, state).sum(), (gate,))
    # Allclose's absolute tolerance would otherwise allow an incorrect zero VJP.
    reference = 1.5 * np.exp(-40.0) / (1.0 + np.exp(-40.0)) ** 2
    np.testing.assert_allclose(gradient.detach().cpu().numpy(), reference, atol=0.0, rtol=5e-5)


@pytest.mark.parametrize("device", _DEVICES)
def test_noncontiguous_primals_and_cotangent_match_oracle(device: torch.device) -> None:
    rng = np.random.default_rng(84)
    gate, candidate = (
        torch.from_numpy(rng.normal(size=(2, 14, 16)).astype(np.float32)).to(device)[:, ::2, ::2]
        for _ in range(2)
    )
    state = torch.from_numpy(rng.normal(size=(2, 16)).astype(np.float32)).to(device)[:, ::2]
    cotangent = torch.from_numpy(rng.normal(size=(7, 2, 8)).astype(np.float32)).to(device).transpose(0, 1)
    assert not gate.is_contiguous()
    assert not candidate.is_contiguous()
    assert not state.is_contiguous()
    assert not cotangent.is_contiguous()
    _assert_oracle(gate, candidate, state, cotangent)


@pytest.mark.parametrize("device", _DEVICES)
def test_repeated_scan_and_vjp_keep_initial_state_live(device: torch.device) -> None:
    rng = np.random.default_rng(85)
    gate, candidate, cotangent = (
        torch.from_numpy(rng.normal(size=(2, 9, 5)).astype(np.float32)).to(device)
        for _ in range(3)
    )
    state = torch.from_numpy(rng.normal(size=(2, 5)).astype(np.float32)).to(device)
    for shift in (3.0, 6.0):
        initial = state + shift
        _assert_oracle(gate, candidate, initial, cotangent)


@pytest.mark.parametrize("shape", [(2, 0, 4), (0, 3, 4), (2, 3, 0), (3, 4)])
def test_empty_or_non_sequence_projection_is_rejected(shape: tuple[int, ...]) -> None:
    projection = torch.zeros(shape, dtype=torch.float32)
    with pytest.raises(ValueError, match="nonempty"):
        affine_scan(projection, projection, torch.zeros((2, 4), dtype=torch.float32))


@pytest.mark.parametrize("bad_input", ["candidate", "state", "dtype"])
def test_invalid_kernel_shapes_and_dtypes_fail_before_dispatch(bad_input: str) -> None:
    gate, candidate = torch.zeros((2, 3, 4), dtype=torch.float32), torch.zeros((2, 3, 4), dtype=torch.float32)
    state = torch.zeros((2, 4), dtype=torch.float32)
    if bad_input == "candidate":
        candidate = candidate[:, :2]
    elif bad_input == "state":
        state = state[:, :3]
    else:
        state = state.to(torch.bfloat16)
    with pytest.raises(ValueError, match="affine scan"):
        affine_scan(gate, candidate, state)


def test_cpu_tensors_use_portable_scan_without_compiling_metal_shader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_shader() -> None:
        raise AssertionError("CPU scan attempted to compile a Metal shader")

    monkeypatch.setattr(torch_affine_scan, "_metal_library", unexpected_shader)
    gate = torch.zeros((1, 3, 2), dtype=torch.float32)
    candidate = torch.ones((1, 3, 2), dtype=torch.float32)
    state = torch.ones((1, 2), dtype=torch.float32)
    _assert_oracle(gate, candidate, state, torch.ones_like(gate))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")
def test_cuda_tensors_use_portable_scan_without_compiling_metal_shader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_shader() -> None:
        raise AssertionError("CUDA scan attempted to compile a Metal shader")

    monkeypatch.setattr(torch_affine_scan, "_metal_library", unexpected_shader)
    device = torch.device("cuda")
    gate = torch.tensor([[[0.0], [1.0], [-2.0]], [[1.0], [0.0], [-1.0]]], dtype=torch.float32, device=device)
    candidate = torch.tensor([[[1.0], [-2.0], [3.0]], [[-1.0], [2.0], [-3.0]]], dtype=torch.float32, device=device)
    state = torch.tensor([[1.0], [-1.0]], dtype=torch.float32, device=device)
    _assert_oracle(gate, candidate, state, torch.ones_like(gate))


@pytest.mark.metal
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Metal/MPS required")
def test_metal_shader_failure_is_not_replaced_by_portable_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def broken_shader() -> None:
        raise RuntimeError("intentional Metal shader compilation failure")

    monkeypatch.setattr(torch_affine_scan, "_metal_library", broken_shader)
    device = torch.device("mps")
    with pytest.raises(RuntimeError, match="intentional Metal shader compilation failure"):
        affine_scan(
            torch.zeros((1, 1, 1), dtype=torch.float32, device=device),
            torch.zeros((1, 1, 1), dtype=torch.float32, device=device),
            torch.zeros((1, 1), dtype=torch.float32, device=device),
        )


@pytest.mark.metal
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Metal/MPS required")
def test_metal_higher_order_gradient_is_explicitly_unsupported() -> None:
    device = torch.device("mps")
    gate = torch.zeros((1, 2, 3), dtype=torch.float32, device=device, requires_grad=True)
    loss = affine_scan(gate, torch.ones_like(gate), torch.zeros((1, 3), dtype=torch.float32, device=device)).sum()
    (first_grad,) = torch.autograd.grad(loss, (gate,), create_graph=True)
    with pytest.raises(RuntimeError, match="grad_fn|require grad"):
        torch.autograd.grad(first_grad.sum(), (gate,))
