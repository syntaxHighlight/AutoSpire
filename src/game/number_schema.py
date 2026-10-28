"""Exact numeric validation and shared scale, independent of tensor runtimes."""

from decimal import Decimal

SHARED_NUMBER_SCALE = 128.0

SCALAR_BUCKET_BOUNDARIES = (
    -16., -8., -4., -2., -1., -.5, -.25, -.125, -.0625,
    0., .0625, .125, .25, .5, 1., 2., 4., 8., 16., 32., 64., 128.,
)


def decimal_components(value: int | Decimal) -> tuple[int, int, int]:
    """Validate an exact .NET decimal; return coefficient, sign index and scale.

    This also lets shallow prepared inputs validate without allocating tensors.
    Zero keeps its source scale, while its sign index is always the neutral 1.
    """
    if type(value) not in (int, Decimal):
        raise ValueError("decimal input must be exact")
    decimal = Decimal(value)
    if not decimal.is_finite():
        raise ValueError("nonfinite decimal")
    sign, coefficient_digits, exponent = decimal.as_tuple()
    assert isinstance(exponent, int)
    coefficient = int("".join(map(str, coefficient_digits)))
    # Avoid Decimal.normalize(), which may round a 29-digit .NET coefficient.
    while exponent < 0 and coefficient and coefficient % 10 == 0:
        coefficient //= 10
        exponent += 1
    if exponent > 0:
        if exponent > 28:
            raise ValueError("decimal outside source range")
        coefficient *= 10**exponent
        exponent = 0
    if not 0 <= -exponent <= 28 or coefficient >= 2**96:
        raise ValueError("decimal outside source range")
    return coefficient, 1 if coefficient == 0 else 0 if sign else 2, -exponent


