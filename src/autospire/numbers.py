"""Lossless integer storage and field-local, batched numerical features."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from enum import IntEnum
from typing import cast

import torch
from torch import Tensor, nn


class Availability(IntEnum):
    KNOWN = 0
    UNKNOWN = 1
    NOT_APPLICABLE = 2


@dataclass(frozen=True)
class PackedNumber:
    values: Tensor
    status: Tensor
    digits: Tensor
    sign: Tensor
    quantity: Tensor

    def to(self, device: str | torch.device) -> "PackedNumber":
        return PackedNumber(
            *(
                v.to(device)
                for v in (self.values, self.status, self.digits, self.sign, self.quantity)
            )
        )


@dataclass(frozen=True)
class PackedDecimal:
    """Exact .NET decimal: 96-bit coefficient digits, sign and decimal scale."""

    status: Tensor
    digits: Tensor
    sign: Tensor
    scale: Tensor
    quantity: Tensor

    def to(self, device: str | torch.device) -> "PackedDecimal":
        return PackedDecimal(
            *(
                v.to(device)
                for v in (self.status, self.digits, self.sign, self.scale, self.quantity)
            )
        )


class DecimalCodec:
    def __init__(self, scale: float = 100) -> None:
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("scale must be finite and positive")
        self.scale = scale

    def pack(
        self, values: Sequence[int | Decimal | None], statuses: Sequence[Availability]
    ) -> PackedDecimal:
        if len(values) != len(statuses):
            raise ValueError("value/status length mismatch")
        digits = []
        signs = []
        scales = []
        magnitudes = []
        for value, status in zip(values, statuses, strict=True):
            if not isinstance(status, Availability):
                raise ValueError("invalid availability")
            if status != Availability.KNOWN:
                if value is not None:
                    raise ValueError("unavailable field must not carry a value")
                value = 0
            if type(value) not in (int, Decimal):
                raise ValueError("decimal input must be exact")
            assert isinstance(value, (int, Decimal))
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
            digits.append([(coefficient // 10**i) % 10 for i in range(29)])
            signs.append(1 if coefficient == 0 else 0 if sign else 2)
            scales.append(-exponent)
            magnitudes.append(float(decimal) / self.scale)
        magnitude = torch.tensor(magnitudes, dtype=torch.float32)
        return PackedDecimal(
            torch.tensor(list(statuses), dtype=torch.int64),
            torch.tensor(digits, dtype=torch.int64).reshape(-1, 29),
            torch.tensor(signs, dtype=torch.int64),
            torch.tensor(scales, dtype=torch.int64),
            torch.stack((magnitude, magnitude.sign() * magnitude.abs().log1p()), -1),
        )


class NumberCodec:
    def __init__(self, scale: float, bits: int = 32) -> None:
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("scale must be finite and positive")
        if bits < 2 or bits > 63:
            raise ValueError("bits must be between 2 and 63")
        self.scale = scale
        self.bits = bits
        self.width = len(str(2 ** (bits - 1)))

    def pack(self, values: Sequence[int | None], statuses: Sequence[Availability]) -> PackedNumber:
        if len(values) != len(statuses):
            raise ValueError("value/status length mismatch")
        raw: list[int] = []
        for value, status in zip(values, statuses, strict=True):
            if not isinstance(status, Availability):
                raise ValueError("invalid availability")
            if status == Availability.KNOWN:
                if type(value) is not int:
                    raise ValueError("known value must be an exact integer")
                assert value is not None
                if not -(2 ** (self.bits - 1)) <= value < 2 ** (self.bits - 1):
                    raise ValueError("integer outside field range")
                raw.append(value)
            else:
                if value is not None:
                    raise ValueError("unavailable field must not carry a value")
                raw.append(0)
        integers = torch.tensor(raw, dtype=torch.int64)
        status_tensor = torch.tensor(list(statuses), dtype=torch.int64)
        # Integer arithmetic occurs on CPU before transfer to MPS.
        powers = 10 ** torch.arange(self.width, dtype=torch.int64)
        digits = (integers.abs().unsqueeze(-1) // powers) % 10
        magnitude = integers.to(torch.float32) / self.scale
        quantity = torch.stack((magnitude, magnitude.sign() * magnitude.abs().log1p()), -1)
        return PackedNumber(integers, status_tensor, digits, integers.sign() + 1, quantity)


# Thresholds apply after field scaling. Dense near zero, coarser in the tails.
SCALAR_BUCKET_BOUNDARIES = (
    -16., -8., -4., -2., -1., -.5, -.25, -.125, -.0625,
    0., .0625, .125, .25, .5, 1., 2., 4., 8., 16., 32., 64., 128.,
)


class SemanticNumberEmbedding(nn.Module):
    """Field-local buckets + smooth magnitude features, independent of batch stats.

    Exact values/digits remain in the packed protocol; this learned representation
    prioritizes magnitude and thresholds rather than decimal digit arithmetic.
    Discrete tails have separate under/overflow buckets and retain magnitude.
    """

    def __init__(self, output_dim: int, *, discrete_max: int | None = None) -> None:
        super().__init__()
        self.discrete_max = discrete_max
        self.register_buffer("boundaries", torch.tensor(SCALAR_BUCKET_BOUNDARIES))
        self.buckets = nn.Embedding(
            discrete_max + 3 if discrete_max is not None else len(SCALAR_BUCKET_BOUNDARIES) + 1,
            8,
        )
        self.status = nn.Embedding(3, 4)
        self.projection = nn.Sequential(
            nn.Linear(14, output_dim), nn.SiLU(), nn.Linear(output_dim, output_dim),
        )

    def forward(self, packed: PackedNumber | PackedDecimal) -> Tensor:
        device = self.buckets.weight.device
        status = packed.status.to(device)
        known = status == Availability.KNOWN
        quantity = packed.quantity.to(device)
        quantity = torch.where(known[:, None], quantity, 0.)
        if self.discrete_max is not None:
            assert isinstance(packed, PackedNumber)
            indices = packed.values.to(device).clamp(-1, self.discrete_max + 1) + 1
        else:
            indices = torch.bucketize(quantity[:, 0].contiguous(), cast(Tensor, self.boundaries))
        features = torch.stack((quantity[:, 0].clamp(-4., 4.), quantity[:, 1] / 4.), -1)
        buckets = self.buckets(indices) * known[:, None]
        return cast(Tensor, self.projection(torch.cat((self.status(status), buckets, features), -1)))


def ratio_features(numerator: PackedNumber, denominator: PackedNumber) -> Tensor:
    """A bounded ratio and validity bit; missing/zero denominators are not zero HP."""
    valid = (
        (numerator.status == Availability.KNOWN)
        & (denominator.status == Availability.KNOWN)
        & (denominator.values > 0)
    )
    ratio = numerator.values.float() / denominator.values.float().clamp_min(1.)
    ratio = torch.where(valid, ratio, 0.).clamp(-4., 4.)
    return torch.stack((ratio, valid.to(ratio.dtype)), -1)
