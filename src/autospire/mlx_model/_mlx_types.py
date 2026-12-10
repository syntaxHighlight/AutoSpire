"""Typed boundary adapters for imprecise MLX stub return types."""

from __future__ import annotations

from typing import cast

import mlx.core as mx
from mlx.utils import tree_flatten


def flatten_arrays(tree: object) -> list[tuple[str, mx.array]]:
    """Flatten an MLX parameter tree into typed ``(name, array)`` pairs."""
    return cast(list[tuple[str, mx.array]], tree_flatten(tree))


def scalar_bool(value: mx.array) -> bool:
    return bool(value.item())


def scalar_int(value: mx.array) -> int:
    raw = value.item()
    assert isinstance(raw, (int, float))
    return int(raw)


def scalar_float(value: mx.array) -> float:
    raw = value.item()
    assert isinstance(raw, (int, float))
    return float(raw)


def int_list(value: mx.array) -> list[int]:
    return cast(list[int], value.tolist())


def float_list(value: mx.array) -> list[float]:
    return cast(list[float], value.tolist())


def bool_list(value: mx.array) -> list[bool]:
    return cast(list[bool], value.tolist())


def float_matrix(value: mx.array) -> list[list[float]]:
    return cast(list[list[float]], value.tolist())
