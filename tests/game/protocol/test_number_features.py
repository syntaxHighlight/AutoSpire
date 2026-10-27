"""Compact learning features preserve exact-protocol model behavior."""

from copy import deepcopy
from decimal import Decimal

import pytest
import torch

from game.numbers import (
    DecimalCodec,
    DecimalFeatures,
    NumberCodec,
    NumberFeatures,
    PackedDecimal,
    PackedNumber,
    SemanticNumberEmbedding,
    ratio_features,
)
from game.wire import Availability


@pytest.mark.parametrize('decimal', [False, True])
def test_learning_features_preserve_exact_codec_outputs_and_parameter_gradients(decimal: bool) -> None:
    exact: PackedNumber | PackedDecimal
    compact: NumberFeatures | DecimalFeatures
    statuses = [Availability.KNOWN] * 4 + [Availability.UNKNOWN, Availability.NOT_APPLICABLE]
    if decimal:
        decimal_values = [Decimal('-79228162514264337593543950335'), Decimal('1E-28'),
                          Decimal('-0E-28'), Decimal('1.2300'), None, None]
        decimal_codec = DecimalCodec(100.)
        exact = decimal_codec.pack(decimal_values, statuses)
        compact = decimal_codec.features(decimal_values, statuses)
        assert isinstance(compact, DecimalFeatures)
    else:
        integer_values = [-(2**31), 2**31 - 1, 0, 73, None, None]
        integer_codec = NumberCodec(100.)
        exact = integer_codec.pack(integer_values, statuses)
        compact = integer_codec.features(integer_values, statuses)
        assert isinstance(compact, NumberFeatures)
        torch.testing.assert_close(compact.values, exact.values, rtol=0, atol=0)
    torch.testing.assert_close(compact.status, exact.status, rtol=0, atol=0)
    torch.testing.assert_close(compact.quantity, exact.quantity, rtol=0, atol=0)
    assert torch.equal(torch.signbit(compact.quantity), torch.signbit(exact.quantity))
    torch.manual_seed(915)
    actual = SemanticNumberEmbedding(8)
    reference = deepcopy(actual)
    expected = reference(exact)
    result = actual(compact)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    result.square().sum().backward()
    expected.square().sum().backward()
    for parameter, other in zip(actual.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(parameter.grad, other.grad, rtol=0, atol=0)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
def test_missing_numeric_mask_clears_nonfinite_payload_without_mutating_shared_views(
    dtype: torch.dtype,
) -> None:
    storage = torch.tensor([[1., 99., .5, 99.], [float('nan'), 99., float('inf'), 99.],
                            [-float('inf'), 99., float('nan'), 99.]], dtype=dtype)
    original = storage.clone()
    quantity = storage[:, ::2].requires_grad_()
    status = torch.tensor([Availability.KNOWN, Availability.UNKNOWN, Availability.NOT_APPLICABLE])
    values = torch.tensor([10, 0, 0])
    packed = NumberFeatures(values, status, quantity)
    reference_quantity = quantity.detach().clone().requires_grad_()
    reference_input = NumberFeatures(values, status, torch.where(
        (status == Availability.KNOWN)[:, None], reference_quantity, 0.))
    torch.manual_seed(916)
    module = SemanticNumberEmbedding(8).to(dtype=dtype)
    reference = deepcopy(module)
    first = module(packed)
    second = module(packed)
    expected = reference(reference_input)
    torch.testing.assert_close(first, expected, rtol=0, atol=0)
    torch.testing.assert_close(second, expected, rtol=0, atol=0)
    first.sum().backward()
    expected.sum().backward()
    torch.testing.assert_close(quantity.grad, reference_quantity.grad, rtol=0, atol=0)
    assert quantity.grad is not None
    assert torch.count_nonzero(quantity.grad[1:]) == 0
    assert torch.isfinite(first).all()
    torch.testing.assert_close(storage, original, rtol=0, atol=0, equal_nan=True)
    for parameter, other in zip(module.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(parameter.grad, other.grad, rtol=0, atol=0)


@pytest.mark.parametrize('length', [0, 1, 11, 37])
def test_ratio_mask_preserves_availability_clipping_and_integer_sources(length: int) -> None:
    numerator_values = [0, 1, -1, 50, -50, 17, 17, 0, 0, 17, 17]
    denominator_values = [8, 2, 2, 2, 2, 0, -3, 8, 8, 0, 0]
    numerator_status = [Availability.KNOWN] * 7 + [Availability.UNKNOWN,
                         Availability.NOT_APPLICABLE] + [Availability.KNOWN] * 2
    denominator_status = [Availability.KNOWN] * 9 + [Availability.UNKNOWN,
                           Availability.NOT_APPLICABLE]
    expected_rows = [[0., 1.], [.5, 1.], [-.5, 1.], [4., 1.], [-4., 1.],
                     [0., 0.], [0., 0.], [0., 0.], [0., 0.], [0., 0.], [0., 0.]]
    indices = [index % len(numerator_values) for index in range(length)]
    codec = NumberCodec(1.)
    numerator = codec.features(
        [numerator_values[index] if numerator_status[index] == Availability.KNOWN else None
         for index in indices], [numerator_status[index] for index in indices])
    denominator = codec.features(
        [denominator_values[index] if denominator_status[index] == Availability.KNOWN else None
         for index in indices], [denominator_status[index] for index in indices])
    original_numerator = numerator.values.clone()
    original_denominator = denominator.values.clone()

    actual = ratio_features(numerator, denominator)

    expected = torch.tensor([expected_rows[index] for index in indices],
                            dtype=torch.float32).reshape(length, 2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.dtype == torch.float32
    assert numerator.values.dtype == denominator.values.dtype == torch.int64
    torch.testing.assert_close(numerator.values, original_numerator, rtol=0, atol=0)
    torch.testing.assert_close(denominator.values, original_denominator, rtol=0, atol=0)
