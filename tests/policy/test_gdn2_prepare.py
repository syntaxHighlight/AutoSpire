"""GDN preparation preserves the mixed precision training and loop contracts."""

from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from torch import Tensor
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from policy.gdn2_prepare import gdn2_prepare
from policy.gdn2_trace import GDN2TraceBackbone


def _reference(q: Tensor, k: Tensor, v: Tensor, f: Tensor, b: Tensor, w: Tensor,
               a: Tensor, dt: Tensor) -> tuple[Tensor, ...]:
    qs, ks = F.silu(q), F.silu(k)
    shape = q.shape
    decay = (-a.float().exp()[None, None, :, None]
             * F.softplus(f.flatten(-2).float() + dt.float()).reshape(shape))
    return (F.normalize(qs.float(), dim=-1, eps=1e-6).to(q.dtype),
            F.normalize(ks.float(), dim=-1, eps=1e-6).to(k.dtype), F.silu(v),
            decay, b.float().sigmoid(), w.float().sigmoid())


@pytest.mark.parametrize('device', ['cpu', 'mps'])
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('dimensions', [(5, 7), (32, 32), (33, 17)])
@pytest.mark.parametrize('small_norm', [False, True])
def test_prepare_values_gradients_and_ownership(
    device: str, dtype: torch.dtype, dimensions: tuple[int, int], small_norm: bool,
) -> None:
    if device == 'mps' and not torch.backends.mps.is_available():
        pytest.skip('MPS is unavailable')
    torch.manual_seed(9137)
    dk, dv = dimensions
    inputs = [torch.randn(2, 3, 2, width, device=device, dtype=dtype)
              for width in (dk, dk, dv, dk, dk, dv)]
    if small_norm:
        inputs[0].mul_(1e-8)
        inputs[1].zero_()
    inputs.extend((torch.randn(2, device=device), torch.randn(2 * dk, device=device)))
    values = [value.requires_grad_() for value in inputs]
    originals = [value.detach().clone() for value in values]
    reference_inputs = [value.detach().clone().requires_grad_() for value in values]
    actual = gdn2_prepare(*values)
    expected = _reference(*reference_inputs)
    gradients = [torch.randn_like(value) for value in expected]
    actual_grad = torch.autograd.grad(actual, values, gradients)
    expected_grad = torch.autograd.grad(expected, reference_inputs, gradients)
    atol, rtol = (3e-3, 2e-2) if dtype == torch.bfloat16 else (1e-5, 1e-4)
    for result, target in zip(actual, expected, strict=True):
        assert result.dtype == target.dtype
        torch.testing.assert_close(result, target, atol=atol, rtol=rtol)
    for index, (result, target) in enumerate(zip(actual_grad, expected_grad, strict=True)):
        # Below eps the q/k Jacobian is 1/eps, so scale the absolute
        # tolerance with that derivative while retaining a relative check.
        grad_atol = atol * 1e6 if small_norm and index < 2 else atol
        torch.testing.assert_close(result, target, atol=grad_atol, rtol=rtol)
    for value, original in zip(values, originals, strict=True):
        torch.testing.assert_close(value, original, atol=0, rtol=0)


def test_cpu_strided_fallback_and_unused_output_gradients() -> None:
    q = torch.randn(1, 3, 2, 10)[..., ::2].requires_grad_()
    a, dt = torch.randn(2, requires_grad=True), torch.randn(10, requires_grad=True)
    actual = gdn2_prepare(q, q, q, q, q, q, a, dt)
    expected = _reference(q, q, q, q, q, q, a, dt)
    torch.testing.assert_close(actual[3], expected[3], atol=0, rtol=0)
    for value, target in zip(torch.autograd.grad(actual[3].sum(), (q, a, dt)),
                             torch.autograd.grad(expected[3].sum(), (q, a, dt)), strict=True):
        torch.testing.assert_close(value, target, atol=0, rtol=0)


def test_fake_mps_prepare_reports_shape_and_dtype_without_compilation() -> None:
    with FakeTensorMode():
        q = torch.empty(2, 3, 4, 5, device='mps', dtype=torch.bfloat16)
        v = torch.empty(2, 3, 4, 7, device='mps', dtype=torch.bfloat16)
        a = torch.empty(4, device='mps')
        dt = torch.empty(20, device='mps')
        with patch('policy.gdn2_prepare._library', side_effect=AssertionError('compiled')):
            result = gdn2_prepare(q, q, v, q, q, v, a, dt)
        assert [value.shape for value in result] == [q.shape, q.shape, v.shape,
                                                    q.shape, q.shape, v.shape]
        assert [value.dtype for value in result] == [torch.bfloat16] * 3 + [torch.float32] * 3


def test_mps_prepare_partial_outputs_and_compilation() -> None:
    if not torch.backends.mps.is_available():
        pytest.skip('MPS is unavailable')
    q = torch.randn(1, 3, 2, 5, device='mps', dtype=torch.bfloat16).requires_grad_()
    a = torch.randn(2, device='mps', requires_grad=True)
    dt = torch.randn(10, device='mps', requires_grad=True)
    function = torch.compile(gdn2_prepare, backend='aot_eager', fullgraph=True)
    actual = function(q, q, q, q, q, q, a, dt)
    expected = _reference(q, q, q, q, q, q, a, dt)
    for value, target in zip(torch.autograd.grad(actual[3].sum(), (q, a, dt)),
                             torch.autograd.grad(expected[3].sum(), (q, a, dt)), strict=True):
        torch.testing.assert_close(value, target, atol=3e-3, rtol=2e-2)


def test_checkpoint_per_loop_preserves_states_and_all_parameter_gradients() -> None:
    torch.manual_seed(9139)
    model = GDN2TraceBackbone(dimension=8, heads=2, layers=2, loops=3,
                              max_tokens=8, key_dimension=3, value_dimension=5,
                              chunk_size=4).train()
    reference = deepcopy(model)
    model.activation_checkpointing = True
    inputs = torch.randn(2, 5, 8, requires_grad=True)
    reference_inputs = inputs.detach().clone().requires_grad_()
    padding = torch.tensor([[False, False, False, False, False],
                            [False, False, False, True, True]])
    initial = tuple(tuple(torch.randn(2, 2, 3, 5, requires_grad=True) for _ in range(2))
                    for _ in range(3))
    expected_initial = tuple(tuple(value.detach().clone().requires_grad_() for value in loop)
                             for loop in initial)
    with patch('policy.gdn2_trace.checkpoint', wraps=checkpoint) as checked:
        actual, states = model._run(inputs, padding, initial)
        assert checked.call_count == model.loops
        assert all(call.kwargs['use_reentrant'] is False for call in checked.call_args_list)
    expected, expected_states = reference._run(reference_inputs, padding, expected_initial)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    weights = torch.randn_like(actual)
    loss, expected_loss = (actual * weights).sum(), (expected * weights).sum()
    for actual_loop, expected_loop in zip(states, expected_states, strict=True):
        for state, expected_state in zip(actual_loop, expected_loop, strict=True):
            torch.testing.assert_close(state, expected_state, atol=0, rtol=0)
            loss = loss + state.square().sum()
            expected_loss = expected_loss + expected_state.square().sum()
    actual_gradients = torch.autograd.grad(
        loss, (inputs, *model.parameters(), *(value for loop in initial for value in loop)))
    expected_gradients = torch.autograd.grad(
        expected_loss, (reference_inputs, *reference.parameters(),
                        *(value for loop in expected_initial for value in loop)))
    for gradient, expected_gradient in zip(actual_gradients, expected_gradients, strict=True):
        torch.testing.assert_close(gradient, expected_gradient, atol=1e-6, rtol=1e-5)
