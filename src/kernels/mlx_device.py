"""Identify the backend for the active MLX device."""

from mlx import core as mx


def metal_active() -> bool:
    return mx.default_device().type == mx.gpu and mx.metal.is_available()


def cuda_active() -> bool:
    return mx.default_device().type == mx.gpu and mx.cuda.is_available()
