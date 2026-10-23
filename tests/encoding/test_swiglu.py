"""Shared activation covers packed projections and keeps model parameter ownership."""

import copy

import pytest
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from encoding.scene_encoder import SceneTransformerLayer
from encoding.swiglu import _row_layout, swiglu
from policy.complete_action import SwiGLU
from policy.value import ValueHead


@pytest.mark.parametrize('device', ['cpu', 'mps'])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('shape', [(3, 17), (2, 3, 17)])
def test_packed_projection_values_and_gradients(
    device: str, dtype: torch.dtype, shape: tuple[int, ...],
) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS is unavailable')
    torch.manual_seed(931)
    packed = torch.randn((*shape[:-1], 2 * shape[-1]), device=device,
                         dtype=dtype, requires_grad=True)
    reference = packed.detach().clone().requires_grad_()
    gate, up = packed.chunk(2, dim=-1)
    expected_gate, expected_up = reference.chunk(2, dim=-1)
    assert not gate.is_contiguous()
    assert _row_layout(gate) == (2 * shape[-1], 1)
    assert up.storage_offset() == shape[-1]
    actual = swiglu(gate, up)
    expected = F.silu(expected_gate) * expected_up
    # Expanded gradients from a sum have zero strides and should not need copying.
    actual_gradient, = torch.autograd.grad(actual.sum(), (packed,))
    expected_gradient, = torch.autograd.grad(expected.sum(), (reference,))
    atol, rtol = (2e-3, 1e-2) if dtype == torch.bfloat16 else (2e-6, 2e-5)
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    torch.testing.assert_close(actual_gradient, expected_gradient, atol=atol, rtol=rtol)


def test_unflattenable_rows_use_native_fallback() -> None:
    gate = torch.randn(2, 3, 5, dtype=torch.float64).transpose(0, 1).requires_grad_()
    up = torch.randn_like(gate).requires_grad_()
    assert _row_layout(gate) is None
    assert torch.autograd.gradcheck(swiglu, (gate, up))


def _assert_model_gradients(model: nn.Module, reference: nn.Module,
                            actual: Tensor, expected: Tensor) -> None:
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    parameters, targets = tuple(model.parameters()), tuple(reference.parameters())
    gradients = torch.autograd.grad(actual.sum(), parameters, allow_unused=True)
    expected_gradients = torch.autograd.grad(expected.sum(), targets, allow_unused=True)
    assert model.state_dict().keys() == reference.state_dict().keys()
    for gradient, target in zip(gradients, expected_gradients, strict=True):
        if target is None:
            assert gradient is None
        else:
            torch.testing.assert_close(gradient, target, atol=0, rtol=0)


def test_scene_integration_preserves_parameters_and_native_math() -> None:
    torch.manual_seed(932)
    model = SceneTransformerLayer(8, 2, 24)
    reference = copy.deepcopy(model)
    value = torch.randn(2, 3, 8, requires_grad=True)
    actual = model._ff_block(value)
    expected = reference.linear2(F.silu(reference.linear1(value)) * reference.value(value))
    _assert_model_gradients(model, reference, actual, expected)


@pytest.mark.parametrize('kind', ['action', 'value'])
def test_action_value_integration_preserves_parameters_and_native_math(kind: str) -> None:
    torch.manual_seed(932)
    model = SwiGLU(8) if kind == 'action' else ValueHead(8).hidden
    reference = copy.deepcopy(model)
    value = torch.randn(2, 3, 8, requires_grad=True)
    actual = model(value)
    gate, up = reference.up(value).chunk(2, dim=-1)
    expected = reference.down(F.silu(gate) * up)
    _assert_model_gradients(model, reference, actual, expected)
