"""Ragged numeric fusion preserves field-local learned values and mixed precision."""

from copy import deepcopy
from decimal import Decimal
from unittest.mock import patch

import pytest
import torch
from torch import Tensor, nn
from torch._subclasses.fake_tensor import FakeTensorMode

from encoding.number_batching import NumberRequest, forward_many
from game.numbers import (
    DecimalCodec,
    DecimalFeatures,
    NumberCodec,
    NumberFeatures,
    SemanticNumberEmbedding,
)
from game.wire import Availability


def test_workspace_buckets_depend_on_capacity_not_exact_lengths() -> None:
    pytest.importorskip('tilelang')
    from encoding.number_kernel import _bucket, _layout
    assert [_bucket(value) for value in (0, 1, 2, 3, 4, 5, 7, 8)] == [1, 1, 2, 4, 4, 8, 8, 8]
    for width in (8, 16):
        assert _layout(width, 23)[-1] == 12 + 23 * 8 + 22 + 14 * width + width**2 + 2 * width


def test_fake_forward_backward_need_no_device_or_compilation() -> None:
    pytest.importorskip('tilelang')
    from encoding.number_kernel import _backward_kernel, _forward, _layout
    with FakeTensorMode():
        meta = torch.empty((16, 3), dtype=torch.int64)
        quantity = torch.empty((16, 2), requires_grad=True)
        parameters = torch.empty((4 * _layout(8, 23)[-1],), requires_grad=True)
        offsets = torch.empty((4, 2), dtype=torch.int32)
        with patch('encoding.number_kernel._compile', side_effect=AssertionError('compiled')):
            output, features, pre, hidden, indices = _forward(
                meta, quantity, parameters, offsets, 8, 23, False, True)
            assert output.dtype == torch.bfloat16
            assert output.shape == (16, 8)
            assert not features.requires_grad and not indices.requires_grad
            dq, dp = _backward_kernel(meta, quantity, parameters, offsets, features, pre,
                                      hidden, indices, torch.empty_like(output), 8, 23)
            assert dq.shape == quantity.shape and dp.shape == parameters.shape
            output.sum().backward()
            assert quantity.grad is not None and parameters.grad is not None


def _requests(discrete: bool, rows_by_field: tuple[int, ...] = (0, 1, 4, 9)) -> list[NumberRequest]:
    requests: list[NumberRequest] = []
    for index, rows in enumerate(rows_by_field):
        module = SemanticNumberEmbedding(8, discrete_max=4 if discrete else None)
        boundaries = module.boundaries
        assert isinstance(boundaries, Tensor)
        boundaries.add_(index * .01)
        # Repeated buckets/status entries exercise reductions, including missing
        # values carrying extreme unused quantity values and empty fields.
        values = [None if row % 3 == 2 else (row % 2) * 7 - 2 for row in range(rows)]
        statuses = [Availability.UNKNOWN if value is None else Availability.KNOWN
                    for value in values]
        packed: NumberFeatures | DecimalFeatures
        if not discrete and index % 2:
            packed = DecimalCodec(10.).features(
                [None if value is None else Decimal(value) for value in values], statuses)
        else:
            packed = NumberCodec(10.).features(values, statuses)
        packed.quantity.requires_grad_()
        requests.append((module, packed))
    return requests


def _optimizers(requests: list[NumberRequest]) -> tuple[torch.optim.Optimizer,
                                                      torch.optim.Optimizer]:
    hidden: list[Tensor] = []
    for module, _ in requests:
        for index in (0, 2):
            projection = module.projection[index]
            assert isinstance(projection, nn.Linear)
            hidden.append(projection.weight)
    hidden_ids = {id(parameter) for parameter in hidden}
    other = [parameter for module, _ in requests for parameter in module.parameters()
             if id(parameter) not in hidden_ids]
    return (torch.optim.Muon(hidden, lr=.01, momentum=.95, adjust_lr_fn='original',
                             weight_decay=.01),
            torch.optim.AdamW(other, lr=.0003, weight_decay=.01))


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='requires MPS')
@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
@pytest.mark.parametrize('discrete', [False, True])
def test_mps_row_counts_reuse_forward_and_backward_kernels(
    precision: str, discrete: bool,
) -> None:
    pytest.importorskip('tilelang')
    from encoding.number_kernel import (
        _backward_parameters_kernel,
        _backward_rows_kernel,
        _forward_kernel,
    )
    factories = (_forward_kernel, _backward_rows_kernel, _backward_parameters_kernel)
    misses: tuple[int, ...] | None = None
    torch.manual_seed(981)
    # Exact shapes deliberately cross a threadgroup boundary; production keeps
    # its workspace buckets, but neither layout should specialize the program.
    for lengths in ((0, 0, 0, 1), (0, 0, 1, 2), (0, 1, 4, 124), (0, 1, 4, 128), (0, 0, 0, 0)):
        requests = _requests(discrete, lengths)
        reference = deepcopy(requests)
        for group in (requests, reference):
            for module, _ in group:
                module.to('mps')
        with torch.autocast('mps', dtype=torch.bfloat16, enabled=precision == 'bf16'):
            expected = tuple(module(packed) for module, packed in reference)
            with patch('encoding.number_kernel._bucket', side_effect=lambda rows: max(1, rows)):
                actual = forward_many(requests)
        gradients = [torch.randn_like(value) for value in actual]
        torch.autograd.backward(actual, gradients)
        torch.autograd.backward(expected, gradients)
        rtol, atol = (3e-2, 3e-3) if precision == 'bf16' else (1e-5, 1e-6)
        for result, other in zip(actual, expected, strict=True):
            torch.testing.assert_close(result, other, rtol=rtol, atol=atol)
        # Long FP32 reductions differ from MPS Linear's summation order by a
        # few ulps; static and dynamic TileLang variants produce identical grads.
        gradient_atol = 5e-6 if precision == 'fp32' else atol
        for (module, packed), (other, other_packed) in zip(requests, reference, strict=True):
            for parameter, other_parameter in zip(module.parameters(), other.parameters(), strict=True):
                assert parameter.grad is not None and other_parameter.grad is not None
                torch.testing.assert_close(parameter.grad, other_parameter.grad,
                                           rtol=rtol, atol=gradient_atol)
            torch.testing.assert_close(packed.quantity.grad, other_packed.quantity.grad,
                                       rtol=rtol, atol=atol)
        current = tuple(factory.cache_info().misses for factory in factories)
        if misses is not None:
            assert current == misses
        misses = current


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason='requires MPS')
@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
@pytest.mark.parametrize('discrete', [False, True])
def test_mps_ragged_features_mlp_gradients_and_parameter_identity(
    precision: str, discrete: bool,
) -> None:
    pytest.importorskip('tilelang')
    torch.manual_seed(981)
    requests = _requests(discrete)
    reference = deepcopy(requests)
    for group in (requests, reference):
        for module, _ in group:
            module.to('mps')
    # Module.to preserves the Parameter objects on MPS; packing must do so too.
    identities = [id(parameter) for module, _ in requests for parameter in module.parameters()]
    weight_keys = [tuple(module.state_dict()) for module, _ in requests]
    actual_optimizers = _optimizers(requests)
    reference_optimizers = _optimizers(reference)
    with torch.autocast('mps', dtype=torch.bfloat16, enabled=precision == 'bf16'):
        expected = tuple(module(packed) for module, packed in reference)
        actual = forward_many(requests)
    gradients = [torch.randn_like(value) for value in actual]
    rtol, atol = (3e-2, 3e-3) if precision == 'bf16' else (1e-5, 1e-6)
    for result, other in zip(actual, expected, strict=True):
        assert result.dtype == other.dtype
        torch.testing.assert_close(result, other, rtol=rtol, atol=atol)
    torch.autograd.backward(actual, gradients)
    torch.autograd.backward(expected, gradients)
    for (module, packed), (other, other_packed) in zip(requests, reference, strict=True):
        assert module.state_dict().keys() == other.state_dict().keys()
        for parameter, other_parameter in zip(module.parameters(), other.parameters(), strict=True):
            assert parameter.grad is not None and other_parameter.grad is not None
            torch.testing.assert_close(parameter.grad, other_parameter.grad, rtol=rtol, atol=atol)
        torch.testing.assert_close(packed.quantity.grad, other_packed.quantity.grad,
                                   rtol=rtol, atol=atol)
    assert identities == [id(parameter) for module, _ in requests for parameter in module.parameters()]
    # Use the production role split: independent Linear matrices undergo Muon's
    # nonlinear orthogonalization; embeddings and biases retain AdamW states.
    for actual_optimizer, reference_optimizer in zip(actual_optimizers, reference_optimizers,
                                                      strict=True):
        actual_optimizer.step()
        reference_optimizer.step()
        actual_state = actual_optimizer.state_dict()
        reference_state = reference_optimizer.state_dict()
        assert actual_state['state'].keys() == reference_state['state'].keys()
        assert actual_state['param_groups'] == reference_state['param_groups']
        for index, state in actual_state['state'].items():
            assert state.keys() == reference_state['state'][index].keys()
    for (module, _), (other, _) in zip(requests, reference, strict=True):
        for parameter, other_parameter in zip(module.parameters(), other.parameters(), strict=True):
            torch.testing.assert_close(parameter, other_parameter, rtol=rtol, atol=atol)
    assert weight_keys == [tuple(module.state_dict()) for module, _ in requests]
    assert identities == [id(parameter) for module, _ in requests for parameter in module.parameters()]
