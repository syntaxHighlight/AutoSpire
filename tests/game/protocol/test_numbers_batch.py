"""Batched codecs must retain every feature of the pre-batching reference."""

from collections.abc import Callable, Sequence
from dataclasses import fields
from decimal import Decimal, localcontext
from random import Random

import pytest
import torch

from game.numbers import (
    DecimalCodec,
    NumberCodec,
    PackedDecimal,
    PackedNumber,
    decimal_components,
)
from game.wire import Availability


def reference_integer(
    values: Sequence[int | None], statuses: Sequence[Availability], scale: float, bits: int,
) -> PackedNumber:
    """Original tensor operations, including float32 conversion before division."""
    integers = torch.tensor([value if value is not None else 0 for value in values],
                            dtype=torch.int64)
    width = len(str(2 ** (bits - 1)))
    powers = 10 ** torch.arange(width, dtype=torch.int64)
    magnitude = integers.to(torch.float32) / scale
    return PackedNumber(
        integers, torch.tensor(list(statuses), dtype=torch.int64),
        (integers.abs().unsqueeze(-1) // powers) % 10,
        integers.sign() + 1,
        torch.stack((magnitude, magnitude.sign() * magnitude.abs().log1p()), -1),
    )


def reference_decimal(
    values: Sequence[int | Decimal | None], statuses: Sequence[Availability], scale: float,
) -> PackedDecimal:
    """Original scalar coefficient normalization and per-digit Python extraction."""
    digits = []
    signs = []
    scales = []
    magnitudes = []
    for value in values:
        decimal = Decimal(value if value is not None else 0)
        sign, coefficient_digits, exponent = decimal.as_tuple()
        assert isinstance(exponent, int)
        coefficient = int("".join(map(str, coefficient_digits)))
        while exponent < 0 and coefficient and coefficient % 10 == 0:
            coefficient //= 10
            exponent += 1
        if exponent > 0:
            assert exponent <= 28
            coefficient *= 10**exponent
            exponent = 0
        assert 0 <= -exponent <= 28 and coefficient < 2**96
        digits.append([(coefficient // 10**i) % 10 for i in range(29)])
        signs.append(1 if coefficient == 0 else 0 if sign else 2)
        scales.append(-exponent)
        magnitudes.append(float(decimal) / scale)
    magnitude = torch.tensor(magnitudes, dtype=torch.float32)
    return PackedDecimal(
        torch.tensor(list(statuses), dtype=torch.int64),
        torch.tensor(digits, dtype=torch.int64).reshape(-1, 29),
        torch.tensor(signs, dtype=torch.int64),
        torch.tensor(scales, dtype=torch.int64),
        torch.stack((magnitude, magnitude.sign() * magnitude.abs().log1p()), -1),
    )


def assert_packed_equal(
    actual: PackedNumber | PackedDecimal, expected: PackedNumber | PackedDecimal,
) -> None:
    assert type(actual) is type(expected)
    for field in fields(actual):
        torch.testing.assert_close(getattr(actual, field.name), getattr(expected, field.name),
                                   rtol=0, atol=0, equal_nan=True)
    # assert_close treats the two zeros as equal, but their quantity signs must survive.
    assert torch.equal(torch.signbit(actual.quantity), torch.signbit(expected.quantity))


@pytest.mark.parametrize("bits", range(2, 64))
def test_every_integer_width_matches_original_at_limits(bits: int) -> None:
    limit = 2 ** (bits - 1)
    values = [-limit, -1, 0, 1, limit - 1, None, None]
    statuses = [Availability.KNOWN] * 5 + [Availability.UNKNOWN, Availability.NOT_APPLICABLE]
    assert_packed_equal(NumberCodec(100, bits).pack(values, statuses),
                        reference_integer(values, statuses, 100, bits))
    for value in (-limit - 1, limit):
        with pytest.raises(ValueError, match="integer outside field range"):
            NumberCodec(100, bits).pack([value], [Availability.KNOWN])


@pytest.mark.parametrize("count", [0, 1, 7, 32, 257, 1024])
@pytest.mark.parametrize("scale", [1., 100., 3e-35, 1e300])
def test_integer_batches_match_original(count: int, scale: float) -> None:
    random = Random(702)
    values: list[int | None] = [random.randrange(-(2**62), 2**62) for _ in range(count)]
    statuses = [Availability.KNOWN] * count
    for index in range(0, count, 7):
        values[index] = None
        statuses[index] = Availability.UNKNOWN if index % 2 else Availability.NOT_APPLICABLE
    codec = NumberCodec(scale, bits=63)
    expected = reference_integer(values, statuses, scale, 63)
    actual = codec.pack(values, statuses)
    assert_packed_equal(actual, expected)
    actual.digits.zero_()
    # The cached powers are read-only inputs; modifying a result cannot poison later calls.
    assert_packed_equal(codec.pack(values, statuses), expected)


def decimal_samples() -> list[int | Decimal | None]:
    values: list[int | Decimal | None] = [
        None, None, 0, Decimal("-0"), Decimal("-0E-28"), Decimal("0E-28"),
        Decimal("0E+28"), Decimal("1E-28"), Decimal("-1E-28"), Decimal("1E+28"),
        Decimal("73.2500"), Decimal("-1.00000000000000000000000000000"),
        Decimal("79228162514264337593543950335.0"),
    ]
    # Exercise both sides of the limb boundary, int64, and the full 96-bit limit.
    for coefficient in (10**15 - 1, 10**15, 10**15 + 1, 2**63 - 1, 2**63, 2**96 - 1):
        values.extend((coefficient, -coefficient))
    random = Random(703)
    for _ in range(1024):
        coefficient = random.randrange(2**96)
        digits = tuple(int(digit) for digit in str(coefficient))
        values.append(Decimal((random.randrange(2), digits, -random.randrange(29))))
    return values


@pytest.mark.parametrize("count", [0, 1, 7, 32, 257, 1049])
@pytest.mark.parametrize("scale", [1., 100., 3e-35, 1e300])
def test_decimal_batches_match_original(count: int, scale: float) -> None:
    values = decimal_samples()[:count]
    statuses = [Availability.KNOWN if value is not None else
                Availability.UNKNOWN if index % 2 else Availability.NOT_APPLICABLE
                for index, value in enumerate(values)]
    # Canonicalization must not depend on Decimal's active rounding context.
    with localcontext() as context:
        context.prec = 6
        expected = reference_decimal(values, statuses, scale)
        codec = DecimalCodec(scale)
        actual = codec.pack(values, statuses)
        assert_packed_equal(actual, expected)
        actual.digits.zero_()
        actual.status.zero_()
        actual.sign.zero_()
        actual.scale.zero_()
        assert_packed_equal(codec.pack(values, statuses), expected)


@pytest.mark.parametrize(("value", "expected"), [
    (Decimal("-0E-28"), (0, 1, 28)),
    (Decimal("0E+28"), (0, 1, 0)),
    (Decimal("-73.25000"), (7325, 0, 2)),
    (Decimal("1E+28"), (10**28, 2, 0)),
    (Decimal("79228162514264337593543950335.0"), (2**96 - 1, 2, 0)),
])
def test_shared_decimal_validation_retains_exact_components(
    value: int | Decimal, expected: tuple[int, int, int],
) -> None:
    assert decimal_components(value) == expected


@pytest.mark.parametrize("value", [
    Decimal("NaN"), Decimal("sNaN"), Decimal("Infinity"), Decimal("-Infinity"),
    Decimal("1E-29"), Decimal("0E-29"), Decimal("0E+29"), Decimal("1E+29"),
    2**96, -(2**96), Decimal("79228162514264337593543950335.1"),
])
def test_shared_decimal_validation_and_codec_reject_invalid_source_values(
    value: int | Decimal,
) -> None:
    with pytest.raises(ValueError) as shared:
        decimal_components(value)
    with pytest.raises(ValueError) as packed:
        DecimalCodec().pack([value], [Availability.KNOWN])
    assert str(shared.value) == str(packed.value)


@pytest.mark.parametrize("decimal", [False, True])
def test_numeric_batches_validate_lengths_availability_and_payload(decimal: bool) -> None:
    codec = DecimalCodec() if decimal else NumberCodec(100)
    with pytest.raises(ValueError, match="length mismatch"):
        codec.pack([], [Availability.KNOWN])
    with pytest.raises(ValueError, match="length mismatch"):
        codec.pack([0], [])
    with pytest.raises(ValueError, match="must not carry a value"):
        codec.pack([0], [Availability.UNKNOWN])
    with pytest.raises(ValueError, match="must not carry a value"):
        codec.pack([0], [Availability.NOT_APPLICABLE])


@pytest.mark.parametrize("scale", [0., -1., float("nan"), float("inf"), -float("inf")])
def test_numeric_codecs_reject_invalid_scaling(scale: float) -> None:
    with pytest.raises(ValueError, match="scale must be finite and positive"):
        NumberCodec(scale)
    with pytest.raises(ValueError, match="scale must be finite and positive"):
        DecimalCodec(scale)


@pytest.mark.parametrize("value", [True, 1.5, "73", None])
def test_decimal_batch_rejects_nonexact_inputs(value: object) -> None:
    # Erase argument constraints only here to exercise invalid runtime boundary inputs.
    pack: Callable[..., PackedDecimal] = DecimalCodec().pack
    validate: Callable[..., tuple[int, int, int]] = decimal_components
    with pytest.raises(ValueError, match="decimal input must be exact"):
        pack([value], [Availability.KNOWN])
    with pytest.raises(ValueError, match="decimal input must be exact"):
        validate(value)


@pytest.mark.parametrize("status", [0, 1, True, None, "KNOWN"])
def test_numeric_batch_rejects_nonenum_availability(status: object) -> None:
    for codec in (NumberCodec(100), DecimalCodec()):
        pack: Callable[..., PackedNumber | PackedDecimal] = codec.pack
        with pytest.raises(ValueError, match="invalid availability"):
            pack([None], [status])
