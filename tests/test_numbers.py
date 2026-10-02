from decimal import Decimal

import pytest
import torch

from autospire.numbers import Availability, NumberCodec


def test_decimal_coefficients_are_exact_including_full_dotnet_precision():
    from autospire.numbers import DecimalCodec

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
