"""Exact source decimal acceptance is independent of the learning runtime."""

from collections.abc import Callable
from decimal import Decimal

import pytest

from game.number_schema import decimal_components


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
def test_shared_decimal_validation_rejects_invalid_source_values(
    value: int | Decimal,
) -> None:
    with pytest.raises(ValueError):
        decimal_components(value)


@pytest.mark.parametrize("value", [True, 1.5, "73", None])
def test_decimal_schema_rejects_nonexact_inputs(value: object) -> None:
    # Erase argument constraints only here to exercise invalid runtime boundary inputs.
    validate: Callable[..., tuple[int, int, int]] = decimal_components
    with pytest.raises(ValueError, match="decimal input must be exact"):
        validate(value)
