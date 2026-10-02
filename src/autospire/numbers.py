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


class DecimalEmbedding(nn.Module):
    def __init__(self, output_dim: int) -> None:
        super().__init__()
        self.digits = nn.Embedding(10, 4)
        self.sign = nn.Embedding(3, 4)
        self.status = nn.Embedding(3, 4)
        self.scale = nn.Embedding(29, 4)
        self.projection = nn.Linear(29 * 4 + 14, output_dim)

    def forward(self, packed: PackedDecimal) -> Tensor:
        device = self.projection.weight.device
        components = [
            self.digits(packed.digits.to(device)).flatten(-2),
            self.sign(packed.sign.to(device)),
            self.status(packed.status.to(device)),
            self.scale(packed.scale.to(device)),
            packed.quantity.to(device),
        ]
        return cast(Tensor, self.projection(torch.cat(components, -1)))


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


class NumberEmbedding(nn.Module):
    def __init__(
        self, width: int, output_dim: int, *, use_quantity: bool = True, use_digits: bool = True
    ) -> None:
        super().__init__()
        self.use_quantity = use_quantity
        self.use_digits = use_digits
        self.digits = nn.Embedding(10, 4)
        self.sign = nn.Embedding(3, 4)
        self.status = nn.Embedding(3, 4)
        self.projection = nn.Linear(
            8 + (width * 4 if use_digits else 0) + (2 if use_quantity else 0), output_dim
        )

    def forward(self, packed: PackedNumber) -> Tensor:
        device = self.projection.weight.device
        components = [self.status(packed.status.to(device)), self.sign(packed.sign.to(device))]
        if self.use_digits:
            components.append(self.digits(packed.digits.to(device)).flatten(-2))
        if self.use_quantity:
            components.append(packed.quantity.to(device))
        return cast(Tensor, self.projection(torch.cat(components, dim=-1)))
