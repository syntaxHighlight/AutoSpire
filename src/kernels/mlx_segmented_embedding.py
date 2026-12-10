"""Fused Metal segmented embedding lookup with FP32 accumulation and portable fallback."""

from __future__ import annotations

from collections.abc import Callable
from functools import cache
from typing import Protocol, cast

import mlx.core as mx

from .mlx_device import metal_active


class _Kernel(Protocol):
    def __call__(
        self, *, inputs: list[mx.array], template: list[tuple[str, bool | int | mx.Dtype]],
        grid: tuple[int, int, int], threadgroup: tuple[int, int, int],
        output_shapes: list[tuple[int, ...]], output_dtypes: list[mx.Dtype], init_value: float | None = None,
    ) -> list[mx.array]: ...


_Inputs = tuple[mx.array, mx.array, mx.array, mx.array | None]
_VJP = Callable[[_Inputs, mx.array, mx.array], _Inputs]
_Embedding = Callable[[mx.array, mx.array, mx.array, mx.array | None], mx.array]


class _SegmentedEmbedding(Protocol):
    def __call__(
        self, weight: mx.array, indices: mx.array, offsets: mx.array, coefficients: mx.array | None,
    ) -> mx.array: ...

    def vjp(self, function: _VJP) -> _VJP: ...


_ELEMENT = r'''
    uint element = thread_position_in_grid.x;
    uint row = element / WIDTH, feature = element % WIDTH;
    if (row >= uint(offsets_shape[0] - 1)) return;
'''

_FORWARD_SOURCE = _ELEMENT + r'''
    float total = 0.0f;
    for (uint term = offsets[row]; term < uint(offsets[row + 1]); ++term) {
        float value = float(Compute(weight[uint(indices[term]) * WIDTH + feature]));
        total += WEIGHTED ? value * coefficients[term] : value;
    }
    out[element] = Compute(total);
'''

_WEIGHT_BACKWARD_SOURCE = _ELEMENT + r'''
    float target = float(cotangent[element]);
    for (uint term = offsets[row]; term < uint(offsets[row + 1]); ++term) {
        uint index = uint(indices[term]) * WIDTH + feature;
        // Mirror the derivative of converting each lookup to the compute type.
        float gradient = float(Compute(WEIGHTED ? target * coefficients[term] : target));
        atomic_fetch_add_explicit(&grad[index], gradient, memory_order_relaxed);
    }
'''


@cache
def _kernels() -> tuple[_Kernel, _Kernel]:
    forward = cast(_Kernel, mx.fast.metal_kernel(
        name="recipe_segmented_embedding", input_names=["weight", "indices", "offsets", "coefficients"],
        output_names=["out"], source=_FORWARD_SOURCE,
    ))
    weight_backward = cast(_Kernel, mx.fast.metal_kernel(
        name="recipe_segmented_embedding_weight_backward",
        input_names=["cotangent", "indices", "offsets", "coefficients"], output_names=["grad"],
        source=_WEIGHT_BACKWARD_SOURCE, atomic_outputs=True,
    ))
    return forward, weight_backward


@cache
def _metal_segmented_embedding(dtype: mx.Dtype) -> _SegmentedEmbedding:
    forward, weight_backward = _kernels()
    # The unit-weight specialization never reads the coefficient buffer.
    unit = mx.array([], dtype=mx.float32)

    def run(weight: mx.array, indices: mx.array, offsets: mx.array, coefficients: mx.array | None) -> mx.array:
        rows, width = offsets.size - 1, weight.shape[1]
        if not indices.size:
            return mx.zeros((rows, width), dtype=dtype)
        result, = forward(
            inputs=[weight, indices, offsets, unit if coefficients is None else coefficients],
            template=[("WIDTH", width), ("Compute", dtype), ("WEIGHTED", coefficients is not None)],
            grid=(rows * width, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[(rows, width)], output_dtypes=[dtype],
        )
        return result

    operation = cast(_SegmentedEmbedding, mx.custom_function(run))

    @operation.vjp
    def backward(primals: _Inputs, cotangent: mx.array, _output: mx.array) -> _Inputs:
        weight, indices, offsets, coefficients = primals
        rows, width = cotangent.shape
        grad_coefficients = None if coefficients is None else mx.zeros_like(coefficients)
        if not indices.size:
            return mx.zeros_like(weight), mx.zeros_like(indices), mx.zeros_like(offsets), grad_coefficients
        grad_weight, = weight_backward(
            inputs=[cotangent, indices, offsets, unit if coefficients is None else coefficients],
            template=[("WIDTH", width), ("Compute", dtype), ("WEIGHTED", coefficients is not None)],
            grid=(rows * width, 1, 1), threadgroup=(128, 1, 1),
            output_shapes=[weight.shape], output_dtypes=[mx.float32], init_value=0.0,
        )
        return grad_weight.astype(weight.dtype), mx.zeros_like(indices), mx.zeros_like(offsets), grad_coefficients

    return operation


@cache
def segmented_embedding(dtype: mx.Dtype) -> _Embedding:
    """Sum gathered weights with fixed recipe coefficients and validated CSR offsets."""
    def run(weight: mx.array, indices: mx.array, offsets: mx.array, coefficients: mx.array | None) -> mx.array:
        if metal_active():
            return _metal_segmented_embedding(dtype)(weight, indices, offsets, coefficients)
        shape = (offsets.size - 1, weight.shape[1])
        if not indices.size:
            return mx.zeros(shape, dtype=dtype)
        # Use right insertion so repeated offsets skip empty rows.
        terms = mx.arange(indices.size, dtype=offsets.dtype)
        owners = mx.stop_gradient(mx.searchsorted(offsets[1:], terms, side="right"))
        # Gathering from FP32 makes the gather's VJP accumulate in FP32 too.
        # The intermediate cast rounds each lookup and each term cotangent.
        source = weight if weight.dtype == mx.float32 else weight.astype(mx.float32)
        values = source[mx.stop_gradient(indices)].astype(dtype).astype(mx.float32)
        if coefficients is not None:
            values = values * mx.stop_gradient(coefficients)[:, None]
        return mx.zeros(shape, dtype=mx.float32).at[owners].add(values).astype(dtype)

    return run
