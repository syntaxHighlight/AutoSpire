"""Fused GDN-2 FFN activation preserves Torch values and training gradients."""

from collections.abc import Callable

import pytest
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from policy.gdn2_swiglu import gdn2_swiglu


def _reference(gate: Tensor, up: Tensor) -> Tensor:
    return F.silu(gate) * up


@pytest.mark.parametrize('device', ['cpu', 'mps'])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('shape', [(1,), (2, 7, 33), (2, 17, 256), (2, 0, 5)])
@pytest.mark.parametrize('strided', [False, True])
def test_values_gradients_and_input_ownership(
    device: str, dtype: torch.dtype, shape: tuple[int, ...], strided: bool,
) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS is unavailable')
    torch.manual_seed(9021)
    allocation = (*shape, 2) if strided else shape
    gate = torch.randn(allocation, device=device, dtype=dtype)
    up = torch.randn(allocation, device=device, dtype=dtype)
    if strided:
        gate, up = gate[..., 0], up[..., 0]
    gate.requires_grad_()
    up.requires_grad_()
    original_gate, original_up = gate.detach().clone(), up.detach().clone()
    expected_gate = gate.detach().clone().requires_grad_()
    expected_up = up.detach().clone().requires_grad_()
    actual, expected = gdn2_swiglu(gate, up), _reference(expected_gate, expected_up)
    dy = torch.randn((*shape, 2), device=device, dtype=dtype)[..., 0]
    actual_gradients = torch.autograd.grad(actual, (gate, up), dy)
    expected_gradients = torch.autograd.grad(expected, (expected_gate, expected_up), dy)
    atol, rtol = (2e-3, 1e-2) if dtype == torch.bfloat16 else (2e-6, 2e-5)
    assert actual.dtype == expected.dtype
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    for actual_gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(actual_gradient, expected_gradient, atol=atol, rtol=rtol)
    torch.testing.assert_close(gate, original_gate, atol=0, rtol=0)
    torch.testing.assert_close(up, original_up, atol=0, rtol=0)


@pytest.mark.parametrize('compiled', [False, True])
@pytest.mark.parametrize('recompute', [False, True])
def test_mps_compilation_and_checkpoint_match_reference(compiled: bool, recompute: bool) -> None:
    if not torch.backends.mps.is_available():
        pytest.skip('MPS is unavailable')
    function: Callable[[Tensor, Tensor], Tensor] = gdn2_swiglu
    if compiled:
        function = torch.compile(function, backend='aot_eager', fullgraph=True)
    gate = torch.linspace(-80, 80, 257, device='mps').to(torch.bfloat16).requires_grad_()
    up = torch.linspace(-2, 2, 257, device='mps').to(torch.bfloat16).requires_grad_()
    expected = _reference(gate, up)
    actual = (checkpoint(function, gate, up, use_reentrant=False)
              if recompute else function(gate, up))
    dy = torch.ones_like(actual)
    gradients = torch.autograd.grad(actual, (gate, up), dy)
    reference = torch.autograd.grad(expected, (gate, up), dy)
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=1e-2)
    for value, target in zip(gradients, reference, strict=True):
        torch.testing.assert_close(value, target, atol=2e-3, rtol=1e-2)


def test_native_fallback_keeps_broadcasting_and_mixed_dtypes() -> None:
    gate = torch.randn(2, 3, dtype=torch.float64, requires_grad=True)
    up = torch.randn(3, dtype=torch.float32, requires_grad=True)
    actual, expected = gdn2_swiglu(gate, up), _reference(gate, up)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.autograd.gradcheck(gdn2_swiglu, (
        gate, up.double().detach().requires_grad_()))
