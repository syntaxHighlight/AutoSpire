from decimal import Decimal

import pytest
import torch

from autospire.game.numbers import (
    DecimalCodec,
    NumberCodec,
    SemanticNumberEmbedding,
    ratio_features,
)
from autospire.game.wire import Availability


def test_decimal_coefficients_are_exact_including_full_dotnet_precision():
    from autospire.game.numbers import DecimalCodec

    packed = DecimalCodec(scale=1).pack(
        [Decimal("0.25"), Decimal("79228162514264337593543950335")],
        [Availability.KNOWN, Availability.KNOWN],
    )
    assert packed.digits[0, :3].tolist() == [5, 2, 0]
    assert packed.scale.tolist() == [2, 0]
    assert (
        "".join(str(d) for d in reversed(packed.digits[1].tolist()))
        == "79228162514264337593543950335"
    )
    assert packed.quantity[0, 0].item() == pytest.approx(0.25)


def test_exact_integer_digits_and_missing_are_not_zero():
    codec = NumberCodec(scale=100, bits=32)
    packed = codec.pack(
        [73, -2147483648, 0, None], [Availability.KNOWN] * 3 + [Availability.UNKNOWN]
    )
    assert packed.digits[0].tolist() == [3, 7, 0, 0, 0, 0, 0, 0, 0, 0]
    assert packed.digits[1].tolist() == [8, 4, 6, 3, 8, 4, 7, 4, 1, 2]
    assert packed.sign.tolist() == [2, 0, 1, 1]
    assert packed.values.dtype == torch.int64
    assert packed.values[1].item() == -2147483648
    assert packed.status[2].item() != packed.status[3].item()
    assert packed.quantity[0, 0].item() == pytest.approx(0.73)
    with pytest.raises(ValueError, match="range"):
        codec.pack([2147483648], [Availability.KNOWN])


@pytest.mark.parametrize("value", [True, 1.5, "73", None])
def test_known_numeric_fields_reject_implicit_coercion(value):
    with pytest.raises(ValueError, match="exact integer"):
        NumberCodec(scale=100).pack([value], [Availability.KNOWN])


def test_unknown_and_not_applicable_have_distinct_status_and_no_payload():
    packed = NumberCodec(scale=100).pack(
        [None, None], [Availability.UNKNOWN, Availability.NOT_APPLICABLE]
    )
    assert packed.status.tolist() == [1, 2]
    assert packed.values.tolist() == [0, 0]
    with pytest.raises(ValueError, match="must not carry"):
        NumberCodec(scale=100).pack([73], [Availability.UNKNOWN])


@pytest.mark.parametrize("discrete_max", [None, 10])
def test_semantic_numbers_distinguish_missing_zero_sign_and_overflow(discrete_max):
    torch.manual_seed(31)
    packed = NumberCodec(scale=10).pack(
        [None, None, 0, -1, 1, 100, 200, -(2**31), 2**31 - 1],
        [Availability.UNKNOWN, Availability.NOT_APPLICABLE] + [Availability.KNOWN] * 7,
    )
    module = SemanticNumberEmbedding(16, discrete_max=discrete_max)
    result = module(packed)
    assert torch.isfinite(result).all()
    # Even outside the discrete range, magnitudes must not collapse to one bucket value.
    for a, b in [(0, 1), (0, 2), (1, 2), (3, 4), (5, 6), (7, 8)]:
        assert not torch.allclose(result[a], result[b])
    result.square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in module.parameters())
    assert module.status.weight.grad.abs().sum() > 0
    assert module.buckets.weight.grad.abs().sum() > 0


def test_semantic_decimal_embedding_handles_fractions_and_full_source_range():
    torch.manual_seed(32)
    packed = DecimalCodec(scale=100).pack(
        [Decimal("0.25"), Decimal("0.5"), Decimal("79228162514264337593543950335")],
        [Availability.KNOWN] * 3,
    )
    module = SemanticNumberEmbedding(16)
    result = module(packed)
    assert not torch.allclose(result[0], result[1])
    assert torch.isfinite(result).all()
    result.square().sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in module.parameters())


def test_ratio_features_preserve_valid_zero_and_mark_unavailable_denominators():
    codec = NumberCodec(scale=100)
    numerator = codec.pack(
        [40, 80, 0, 10, None, 10],
        [Availability.KNOWN] * 4 + [Availability.UNKNOWN, Availability.KNOWN],
    )
    denominator = codec.pack(
        [80, 160, 80, 0, 80, None],
        [Availability.KNOWN] * 5 + [Availability.NOT_APPLICABLE],
    )
    torch.testing.assert_close(ratio_features(numerator, denominator), torch.tensor([
        [.5, 1.], [.5, 1.], [0., 1.], [0., 0.], [0., 0.], [0., 0.],
    ]))
