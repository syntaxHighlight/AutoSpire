"""Independent numeric MLPs can batch without sharing weights or padding fields."""

from collections.abc import Sequence
from copy import deepcopy
from decimal import Decimal
from unittest.mock import patch
from warnings import catch_warnings, simplefilter

import pytest
import torch
from torch import Tensor, nn

from encoding import number_batching as ragged_batching
from encoding import number_reference as number_batching
from encoding.number_batching import NumberRequest, forward_many
from game.numbers import (
    DecimalCodec,
    DecimalFeatures,
    NumberCodec,
    NumberFeatures,
    SemanticNumberEmbedding,
)
from game.wire import Availability


def _inputs() -> list[NumberFeatures | DecimalFeatures]:
    integers = NumberCodec(10.).features(
        [-20, 0, 7, None, None, 2**31 - 1],
        [Availability.KNOWN] * 3 + [Availability.UNKNOWN, Availability.NOT_APPLICABLE,
                                  Availability.KNOWN])
    decimals = DecimalCodec(100.).features(
        [Decimal('-79228162514264337593543950335'), Decimal('0.0000000000000000000000000001'),
         Decimal('12.25'), None, None, Decimal('79228162514264337593543950335')],
        [Availability.KNOWN] * 3 + [Availability.UNKNOWN, Availability.NOT_APPLICABLE,
                                  Availability.KNOWN])
    return [integers, decimals, DecimalCodec().features([Decimal('-0.25'), Decimal('1.25')],
                                                   [Availability.KNOWN] * 2),
            NumberCodec(10.).features([], []), integers, decimals]


def _slice_number(packed: NumberFeatures | DecimalFeatures, start: int,
                  end: int) -> NumberFeatures | DecimalFeatures:
    if isinstance(packed, NumberFeatures):
        return NumberFeatures(packed.values[start:end], packed.status[start:end],
                              packed.quantity[start:end])
    return DecimalFeatures(packed.status[start:end], packed.quantity[start:end])


@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
@pytest.mark.parametrize('slots', [3, 8192])
def test_batched_number_mlp_matches_outputs_gradients_optimizer_step_and_checkpoint(
    precision: str, slots: int,
) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(883)
    modules = nn.ModuleList([SemanticNumberEmbedding(8, discrete_max=4),
                             SemanticNumberEmbedding(8), SemanticNumberEmbedding(8),
                             SemanticNumberEmbedding(8, discrete_max=1),
                             SemanticNumberEmbedding(16), SemanticNumberEmbedding(8),
                             SemanticNumberEmbedding(8)])
    reference = deepcopy(modules)
    # A separate whole-field BF16 reference keeps the original reduction visible.
    # Splitting rows changes when weight/bias gradients are rounded to BF16.
    whole_reference = deepcopy(modules) if precision == 'bf16' and slots == 3 else None
    packed = _inputs()
    requests: list[NumberRequest] = []
    for module, number in zip(list(modules)[:6], packed, strict=True):
        assert isinstance(module, SemanticNumberEmbedding)
        requests.append((module, number))
    expected_parts: list[tuple[Tensor, ...]] = []
    for module, number in zip(list(reference)[:6], packed, strict=True):
        row_limit = slots if whole_reference is not None else max(1, len(number.status))
        row_parts: list[Tensor] = []
        # Oversized fields use direct original-module calls for each row chunk.
        # Keep one autocast context so its weight-cast cache matches forward_many.
        with torch.autocast('cpu', dtype=torch.bfloat16, enabled=precision == 'bf16'):
            for start in range(0, max(1, len(number.status)), row_limit):
                row_parts.append(module(_slice_number(number, start, start + row_limit)))
        expected_parts.append(tuple(row_parts))
    expected = tuple(parts[0] if len(parts) == 1 else torch.cat(parts) for parts in expected_parts)
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=precision == 'bf16'):
        with patch('encoding.number_reference._project_number_fields',
                   wraps=number_batching._project_number_fields) as grouped:
            actual = forward_many(requests, max_field_slots=slots)
        whole = (tuple(module(number) for module, number in zip(list(whole_reference)[:6], packed,
                                                               strict=True))
                 if whole_reference is not None else None)
    if slots >= 12:
        # Fields 1 and 5 have separate parameters and identical N=6, continuous
        # bucket rules and decimal layout. Exercise actual multi-field vmap in
        # both precisions, rather than only mapping singleton compatibility groups.
        assert any(len(call.args[0]) > 1 for call in grouped.call_args_list)
    rtol, atol = (3e-2, 3e-3) if precision == 'bf16' else (3e-6, 3e-7)
    gradients = [torch.randn_like(value) for value in expected]
    for result, other in zip(actual, expected, strict=True):
        assert result.dtype == other.dtype
        torch.testing.assert_close(result, other, rtol=rtol, atol=atol)
    if whole is not None:
        for result, other in zip(actual, whole, strict=True):
            torch.testing.assert_close(result, other, rtol=rtol, atol=atol)
    chunk_absolute_sums: dict[str, Tensor] = {}
    if whole_reference is not None:
        for index, (module, parts, gradient) in enumerate(zip(
            list(reference)[:6], expected_parts, gradients, strict=True,
        )):
            parameters = dict(module.named_parameters())
            start = 0
            for part in parts:
                chunk_gradients = torch.autograd.grad(
                    part, tuple(parameters.values()), gradient[start:start + len(part)],
                    retain_graph=True)
                start += len(part)
                for name, value in zip(parameters, chunk_gradients, strict=True):
                    key = f'{index}.{name}'
                    previous = chunk_absolute_sums.get(key)
                    chunk_absolute_sums[key] = value.abs() if previous is None else (
                        previous + value.abs())
    torch.autograd.backward(actual, gradients)
    torch.autograd.backward(expected, gradients)
    if whole is not None:
        torch.autograd.backward(whole, gradients)
    for (name, parameter), (expected_name, other) in zip(
        modules.named_parameters(), reference.named_parameters(), strict=True,
    ):
        assert name == expected_name
        if other.grad is None:
            assert parameter.grad is None, name
        else:
            assert parameter.grad is not None, name
            torch.testing.assert_close(parameter.grad, other.grad, rtol=rtol, atol=atol,
                                       msg=lambda message: f'{name}: {message}')
    if whole_reference is not None:
        for (name, parameter), (_, other) in zip(
            modules.named_parameters(), whole_reference.named_parameters(), strict=True,
        ):
            if parameter.grad is None or other.grad is None:
                assert parameter.grad is other.grad is None
                continue
            # BF16 unit roundoff u=eps/2. Per-chunk rounding followed by a
            # FP32 sum versus one whole-field rounding has absolute error bounded
            # by u/(1-u) * (sum|rounded chunks| + |rounded whole|), plus FP32
            # summation error. Retain the original vmap-comparison tolerance too.
            # The sum of magnitudes handles cancellation; relative-only bounds
            # would incorrectly reject near-zero whole-field gradients.
            absolute_sum = chunk_absolute_sums[name]
            u = torch.finfo(torch.bfloat16).eps / 2
            fp32_eps = torch.finfo(torch.float32).eps
            chunk_count = max(len(parts) for parts in expected_parts)
            gamma = chunk_count * fp32_eps / (1 - chunk_count * fp32_eps)
            bound = (u / (1 - u) * (absolute_sum + other.grad.abs()) + gamma * absolute_sum
                     + atol + rtol * parameter.grad.abs())
            difference = (parameter.grad - other.grad).abs()
            assert torch.all(difference <= bound), (
                f'{name}: BF16 chunk reduction exceeded roundoff bound; '
                f'max error={difference.max().item()}, max bound={bound.max().item()}')
    for group in (modules, reference):
        torch.optim.SGD(group.parameters(), lr=0.01, momentum=0.9, weight_decay=0.01).step()
    for parameter, other in zip(modules.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(parameter, other, rtol=rtol, atol=atol)
    assert modules.state_dict().keys() == reference.state_dict().keys()
    loaded = deepcopy(reference)
    loaded.load_state_dict(modules.state_dict(), strict=True)
    for parameter, other in zip(modules.parameters(), loaded.parameters(), strict=True):
        torch.testing.assert_close(parameter, other, rtol=0, atol=0)


def test_numeric_projection_batches_same_row_count_and_bounds_all_temporary_field_slots() -> None:
    torch.set_num_threads(2)
    modules = [SemanticNumberEmbedding(8) for _ in range(9)]
    rows = [4, 4, 4, 2, 2, 9, 0, 0, 0]
    requests = [(module, NumberCodec(10.).features(list(range(count)), [Availability.KNOWN] * count))
                for module, count in zip(modules, rows, strict=True)]
    original = number_batching._project_number_fields
    shapes: list[tuple[int, int]] = []

    def capture(fields: Sequence[NumberRequest]) -> tuple[Tensor, ...]:
        count = len(fields[0][1].status)
        assert all(len(packed.status) == count for _, packed in fields)
        shapes.append((len(fields), count))
        return original(fields)

    with patch('encoding.number_reference._project_number_fields', side_effect=capture):
        outputs = forward_many(requests, max_field_slots=8)
    assert [len(value) for value in outputs] == rows
    assert all(shape[0] * max(1, shape[1]) <= 8 for shape in shapes)
    # Two fields with N=4 batch together, N=2 fields batch without padding,
    # the oversized nine-row field splits 8+1, and all empty fields stay connected.
    assert shapes == [
        (2, 4), (1, 4), (2, 2), (1, 8), (1, 1), (3, 0),
    ]
    torch.autograd.backward([value.sum() for value in outputs])
    assert all(parameter.grad is not None for module in modules for parameter in module.parameters())
    for module in modules[-3:]:
        assert all(parameter.grad is not None and not torch.count_nonzero(parameter.grad)
                   for parameter in module.parameters())


def test_number_batching_empty_requests_and_invalid_budgets() -> None:
    assert forward_many([]) == ()
    for slots in (0, -1):
        with pytest.raises(ValueError, match='positive integer'):
            forward_many([], max_field_slots=slots)


@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
@pytest.mark.parametrize('rows', [1, 4])
def test_continuous_bucketization_materializes_the_physical_column_before_vmap(
    precision: str, rows: int,
) -> None:
    torch.manual_seed(884)
    modules = [SemanticNumberEmbedding(8) for _ in range(3)]
    # Each field retains its own boundaries rather than sharing the first field's.
    for index, module in enumerate(modules):
        boundaries = module.boundaries
        assert isinstance(boundaries, Tensor)
        boundaries.add_(index * .03)
    reference = deepcopy(modules)
    packed = [NumberCodec(10.).features(
        [index + 1] * rows if index != 2 else [None] * rows,
        [Availability.KNOWN if index != 2 else Availability.UNKNOWN] * rows,
    ) for index in range(3)]
    for number in packed:
        number.quantity.requires_grad_()
    reference_inputs = deepcopy(packed)
    with torch.autocast('cpu', dtype=torch.bfloat16, enabled=precision == 'bf16'):
        expected = tuple(module(value) for module, value in zip(
            reference, reference_inputs, strict=True))
        with catch_warnings(record=True) as caught:
            simplefilter('always')
            with patch('encoding.number_reference.torch.searchsorted',
                       wraps=torch.searchsorted) as searchsorted:
                actual = forward_many(list(zip(modules, packed, strict=True)))
        assert searchsorted.call_count == 1
        # Unlike a logical tensor inside vmap, this exposes all physical strides.
        values = searchsorted.call_args.args[1]
        assert values.shape == (3, rows)
        assert values.is_contiguous()
        assert not any('non-contiguous' in str(item.message) for item in caught)
    rtol, atol = (3e-2, 3e-3) if precision == 'bf16' else (3e-6, 3e-7)
    gradients = [torch.randn_like(value) for value in expected]
    for value, other in zip(actual, expected, strict=True):
        torch.testing.assert_close(value, other, rtol=rtol, atol=atol)
    torch.autograd.backward(actual, gradients)
    torch.autograd.backward(expected, gradients)
    for module, other in zip(modules, reference, strict=True):
        for parameter, expected_parameter in zip(module.parameters(), other.parameters(),
                                                 strict=True):
            torch.testing.assert_close(parameter.grad, expected_parameter.grad,
                                       rtol=rtol, atol=atol)
    for number, other_number in zip(packed, reference_inputs, strict=True):
        torch.testing.assert_close(number.quantity.grad, other_number.quantity.grad,
                                   rtol=rtol, atol=atol)


def test_fused_dispatch_batches_ragged_rows_and_bounds_real_field_slots() -> None:
    modules = [SemanticNumberEmbedding(8) for _ in range(9)]
    rows = [4, 4, 4, 2, 2, 9, 0, 0, 0]
    requests = [(module, NumberCodec(10.).features(list(range(count)), [Availability.KNOWN] * count))
                for module, count in zip(modules, rows, strict=True)]
    shapes: list[tuple[int, ...]] = []

    def capture(fields: Sequence[NumberRequest]) -> tuple[Tensor, ...]:
        shapes.append(tuple(len(packed.status) for _, packed in fields))
        return tuple(module(packed) for module, packed in fields)

    # Exercise only the fused scheduler on CPU; real MPS forward/backward has
    # separate parity tests. The fallback retains its original exact-row groups.
    with patch.object(ragged_batching, '_supports_fusion', return_value=True):
        with patch.object(ragged_batching, '_project_number_fields', side_effect=capture):
            outputs = forward_many(requests, max_field_slots=8)
    assert [len(value) for value in outputs] == rows
    assert all(sum(max(1, count) for count in shape) <= 8 for shape in shapes)
    assert shapes == [(4, 4), (4, 2, 2), (8,), (1, 0, 0, 0)]
    torch.autograd.backward([value.sum() for value in outputs])
    assert all(parameter.grad is not None for module in modules for parameter in module.parameters())
