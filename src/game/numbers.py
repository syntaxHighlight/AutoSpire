"""Lossless integer storage and field-local, batched numerical features."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from functools import cache
from typing import cast

import torch
from torch import Tensor, nn

from game.wire import Availability


@cache
def _digit_powers(width: int, device: torch.device) -> Tensor:
    return 10 ** torch.arange(width, dtype=torch.int64, device=device)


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


@dataclass(frozen=True)
class NumberFeatures:
    """Learning input; exact integer values also support buckets and ratios."""

    values: Tensor
    status: Tensor
    quantity: Tensor

    def to(self, device: str | torch.device) -> "NumberFeatures":
        return NumberFeatures(self.values.to(device), self.status.to(device), self.quantity.to(device))


@dataclass(frozen=True)
class DecimalFeatures:
    """Learning input; exact decimal metadata stays in the source protocol."""

    status: Tensor
    quantity: Tensor

    def to(self, device: str | torch.device) -> "DecimalFeatures":
        return DecimalFeatures(self.status.to(device), self.quantity.to(device))


def _quantity(magnitude: Tensor) -> Tensor:
    return torch.stack((magnitude, magnitude.sign() * magnitude.abs().log1p()), -1)

SHARED_NUMBER_SCALE = 128.0


def shared_number_features(
    packed: NumberFeatures | DecimalFeatures, *, source_scale: float,
) -> NumberFeatures | DecimalFeatures:
    """Convert cached field-scaled features to one shared numerical coordinate.

    Integer values are authoritative. Decimal cached magnitude already contains
    source scaling; undo only that fixed scale, without touching source arrays.
    Availability is retained and is never replaced by an ordinary numerical zero.
    """
    if not math.isfinite(source_scale) or source_scale <= 0:
        raise ValueError('source scale must be finite and positive')
    magnitude = (packed.values.float() / SHARED_NUMBER_SCALE if isinstance(packed, NumberFeatures)
                 else packed.quantity[:, 0] * (source_scale / SHARED_NUMBER_SCALE))
    quantity = _quantity(magnitude)
    if isinstance(packed, NumberFeatures):
        return NumberFeatures(packed.values, packed.status, quantity)
    return DecimalFeatures(packed.status, quantity)


class DecimalCodec:
    def __init__(self, scale: float = 100) -> None:
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError("scale must be finite and positive")
        self.scale = scale

    def _validated(
        self, values: Sequence[int | Decimal | None], statuses: Sequence[Availability],
    ) -> list[tuple[int, int, int, float]]:
        if len(values) != len(statuses):
            raise ValueError("value/status length mismatch")
        result = []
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
            coefficient, sign, scale = decimal_components(value)
            result.append((coefficient, sign, scale, float(value) / self.scale))
        return result

    def features(
        self, values: Sequence[int | Decimal | None], statuses: Sequence[Availability],
    ) -> DecimalFeatures:
        """Validate exact sources without expanding unused decimal digits."""
        data = self._validated(values, statuses)
        magnitude = torch.tensor([item[3] for item in data], dtype=torch.float32)
        return DecimalFeatures(torch.tensor(list(statuses), dtype=torch.int64), _quantity(magnitude))

    def pack(
        self, values: Sequence[int | Decimal | None], statuses: Sequence[Availability]
    ) -> PackedDecimal:
        data = self._validated(values, statuses)
        if not values:
            empty = torch.empty(0, dtype=torch.int64)
            return PackedDecimal(empty, empty.reshape(0, 29), empty, empty,
                                 torch.empty((0, 2), dtype=torch.float32))
        components = []
        for status, (coefficient, sign, scale, _) in zip(statuses, data, strict=True):
            # Two base-10**15 limbs fit int64 even for a full 96-bit coefficient.
            high, low = divmod(coefficient, 10**15)
            components.append((status, sign, scale, low, high))
        magnitudes = [item[3] for item in data]
        metadata = torch.tensor(components, dtype=torch.int64).reshape(-1, 5)
        digits = metadata[:, 3:, None] // _digit_powers(15, metadata.device)
        digits.remainder_(10)
        magnitude = torch.tensor(magnitudes, dtype=torch.float32)
        return PackedDecimal(
            metadata[:, 0],
            digits.reshape(-1, 30)[:, :29],
            metadata[:, 1],
            metadata[:, 2],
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

    def features(self, values: Sequence[int | None], statuses: Sequence[Availability]) -> NumberFeatures:
        if len(values) != len(statuses):
            raise ValueError("value/status length mismatch")
        raw: list[int] = []
        limit = 2 ** (self.bits - 1)
        for value, status in zip(values, statuses, strict=True):
            if not isinstance(status, Availability):
                raise ValueError("invalid availability")
            if status == Availability.KNOWN:
                if type(value) is not int:
                    raise ValueError("known value must be an exact integer")
                assert value is not None
                if not -limit <= value < limit:
                    raise ValueError("integer outside field range")
                raw.append(value)
            else:
                if value is not None:
                    raise ValueError("unavailable field must not carry a value")
                raw.append(0)
        integers = torch.tensor(raw, dtype=torch.int64)
        status_tensor = torch.tensor(list(statuses), dtype=torch.int64)
        magnitude = integers.to(torch.float32) / self.scale
        return NumberFeatures(integers, status_tensor, _quantity(magnitude))

    def pack(self, values: Sequence[int | None], statuses: Sequence[Availability]) -> PackedNumber:
        """Explicit exact digit expansion for protocol consumers, outside training."""
        features = self.features(values, statuses)
        integers = features.values
        digits = integers.abs().unsqueeze(-1) // _digit_powers(self.width, integers.device)
        digits.remainder_(10)
        return PackedNumber(integers, features.status, digits, integers.sign() + 1, features.quantity)


# Thresholds apply after field scaling. Dense near zero, coarser in the tails.
SCALAR_BUCKET_BOUNDARIES = (
    -16., -8., -4., -2., -1., -.5, -.25, -.125, -.0625,
    0., .0625, .125, .25, .5, 1., 2., 4., 8., 16., 32., 64., 128.,
)


class SemanticNumberEmbedding(nn.Module):
    """Field-local buckets + smooth magnitude features, independent of batch stats.

    Exact decimal metadata remains in the source protocol; this learned representation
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

    def _continuous_bucket_indices(self, quantity: Tensor) -> Tensor:
        return torch.bucketize(quantity[:, 0].contiguous(), cast(Tensor, self.boundaries))

    def forward(self, packed: NumberFeatures | DecimalFeatures | PackedNumber | PackedDecimal) -> Tensor:
        device = self.buckets.weight.device
        status = packed.status.to(device)
        known = status == Availability.KNOWN
        quantity = packed.quantity.to(device)
        quantity = quantity.masked_fill(~known[:, None], 0.)
        if self.discrete_max is not None:
            assert isinstance(packed, (NumberFeatures, PackedNumber))
            indices = packed.values.to(device).clamp(-1, self.discrete_max + 1) + 1
        else:
            indices = self._continuous_bucket_indices(quantity)
        features = torch.stack((quantity[:, 0].clamp(-4., 4.), quantity[:, 1] / 4.), -1)
        buckets = self.buckets(indices) * known[:, None]
        return cast(Tensor, self.projection(torch.cat((self.status(status), buckets, features), -1)))


class SharedNumberEmbedding(nn.Module):
    """One bounded, multiscale representation for every Scene scalar.

    Inputs use shared_number_features. Two power-of-two linear scales retain
    small-number sensitivity and exact BF16 inputs for integers within +/-256;
    the signed logarithm retains magnitude after either linear channel clips.
    This 15-channel module is intentionally separate from the legacy 14-channel
    SemanticNumberEmbedding and its field-local fused storage/kernel contract.
    """

    def __init__(self, output_dim: int) -> None:
        super().__init__()
        if type(output_dim) is not int or output_dim < 1:
            raise ValueError('shared numerical width must be a positive integer')
        self.register_buffer('boundaries', torch.tensor(SCALAR_BUCKET_BOUNDARIES))
        self.buckets = nn.Embedding(len(SCALAR_BUCKET_BOUNDARIES) + 1, 8)
        self.status = nn.Embedding(3, 4)
        self.projection = nn.Linear(15, output_dim)

    def forward(self, packed: NumberFeatures | DecimalFeatures) -> Tensor:
        device = self.buckets.weight.device
        status = packed.status.to(device)
        known = status == Availability.KNOWN
        quantity = packed.quantity.to(device).masked_fill(~known[:, None], 0.)
        magnitude = quantity[:, 0]
        indices = torch.bucketize(magnitude.contiguous(), cast(Tensor, self.boundaries))
        features = torch.stack(((magnitude * (SHARED_NUMBER_SCALE / 8.0)).clamp(-4., 4.),
                                magnitude.clamp(-4., 4.), quantity[:, 1] / 4.), -1)
        buckets = self.buckets(indices) * known[:, None]
        return cast(Tensor, self.projection(torch.cat((self.status(status), buckets, features), -1)))


def ratio_features(numerator: NumberFeatures | PackedNumber,
                   denominator: NumberFeatures | PackedNumber) -> Tensor:
    """A bounded ratio and validity bit; missing/zero denominators are not zero HP."""
    valid = (
        (numerator.status == Availability.KNOWN)
        & (denominator.status == Availability.KNOWN)
        & (denominator.values > 0)
    )
    ratio = numerator.values.float() / denominator.values.float().clamp_min(1.)
    ratio = ratio.masked_fill(~valid, 0.).clamp(-4., 4.)
    return torch.stack((ratio, valid.to(ratio.dtype)), -1)
