"""Embedding lookup and FP32 segmented sum over recipe terms."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import cache
from itertools import accumulate
from typing import Literal, Protocol, cast

import mlx.core as mx
import numpy as np
from mlx import nn
from numpy.typing import NDArray

from autospire.config import Precision
from autospire.recipes import RecipeRowGroup, RecipeRows, RecipeUnsignedColumn
from kernels.mlx_device import metal_active

from .layers import policy_linear, policy_norm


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


def split_packed_rows(values: mx.array, bounds: Sequence[int]) -> list[mx.array]:
    """Keep each split small enough for MLX to concatenate its VJP in one pass."""
    count = len(bounds) - 1
    if count <= 8:
        return mx.split(values, list(bounds[1:-1])) if count else []
    blocks = (*range(0, count, 8), count)
    packed = split_packed_rows(values, tuple(bounds[i] for i in blocks))
    return [part for value, start, stop in zip(packed, blocks[:-1], blocks[1:], strict=True)
            for part in split_packed_rows(value, tuple(offset - bounds[start] for offset in bounds[start:stop + 1]))]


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
        values = weight.astype(mx.float32)[mx.stop_gradient(indices)].astype(dtype).astype(mx.float32)
        if coefficients is not None:
            values = values * mx.stop_gradient(coefficients)[:, None]
        return mx.zeros(shape, dtype=mx.float32).at[owners].add(values).astype(dtype)

    return run


@dataclass(frozen=True, slots=True, eq=False)
class PreparedRecipeBatch:
    row_counts: tuple[int, ...]
    indices: RecipeUnsignedColumn
    offsets: RecipeUnsignedColumn
    coefficients: NDArray[np.float32] | None

    @property
    def row_count(self) -> int:
        return self.offsets.size - 1


def _combine_offsets(parts: Sequence[RecipeRows], row_count: int) -> RecipeUnsignedColumn:
    if len(parts) == 1 and parts[0].offsets[0] == 0:
        return parts[0].offsets
    offsets = np.empty(row_count + 1, dtype=np.uint32)
    offsets[0] = 0
    row = term = 0
    for part in parts:
        count = part.row_count
        end = row + count
        if count == 1:
            term += part.indices.size
            offsets[end] = term
            row = end
            continue
        dest = offsets[row + 1:end + 1]
        delta = term - int(part.offsets[0])
        if delta < 0:
            np.subtract(part.offsets[1:], np.uint32(-delta), out=dest)
        else:
            np.add(part.offsets[1:], np.uint32(delta), out=dest)
        row = end
        term += part.indices.size
    offsets.setflags(write=False)
    return offsets


def _combine_coefficients(groups: Sequence[RecipeRows], item_count: int) -> NDArray[np.float32] | None:
    if len(groups) == 1 and groups[0].coefficient_positions is None:
        return groups[0].coefficients
    if not any(group.coefficients is not None and group.coefficients.size for group in groups):
        return None
    coefficients = np.ones(item_count, dtype=np.float32)
    start = 0
    for group in groups:
        end = start + group.indices.size
        values = group.coefficients
        if values is not None and values.size:
            positions = group.coefficient_positions
            if positions is None:
                coefficients[start:end] = values
            else:
                origin = int(group.offsets[0])
                coefficients[start + (positions - origin if origin else positions)] = values
        start = end
    coefficients.setflags(write=False)
    return coefficients


class EntityRecipeEncoder(nn.Module):
    def __init__(
        self, table_size: int, width: int, compute_dtype: mx.Dtype | str = mx.float32, *,
        embedding_width: int | None = None, embedding_precision: Precision | None = None,
        embedding_normalization: Literal["none", "rmsnorm"] = "none",
    ) -> None:
        super().__init__()
        if isinstance(compute_dtype, str):
            if compute_dtype not in ("float32", "bfloat16"):
                raise ValueError(f"Unsupported recipe compute dtype {compute_dtype}")
            compute_dtype = mx.bfloat16 if compute_dtype == "bfloat16" else mx.float32
        if compute_dtype not in (mx.float32, mx.bfloat16):
            raise ValueError(f"Unsupported recipe compute dtype {compute_dtype}")
        self.width = width
        self.compute_dtype = compute_dtype
        self.embedding_width = width if embedding_width is None else embedding_width
        self.embedding_compute_dtype = compute_dtype if embedding_precision is None else (
            mx.bfloat16 if embedding_precision == "bfloat16" else mx.float32
        )
        self.embedding = nn.Embedding(table_size, self.embedding_width)
        # Keep zero-term recipes zero in both the pooled and projected spaces.
        self.projection = nn.Linear(self.embedding_width, width, bias=False) if self.embedding_width != width else None
        self.normalization = nn.RMSNorm(width) if embedding_normalization == "rmsnorm" else None

    def prepare_batch(self, rows: Sequence[RecipeRowGroup]) -> PreparedRecipeBatch:
        """Lay out all groups consecutively, retaining their row counts for routing."""
        row_counts = tuple(group.row_count for group in rows)
        parts = tuple(part for group in rows for part in group.parts if part.row_count)
        offsets = _combine_offsets(parts, sum(row_counts))
        active = tuple(part for part in parts if part.indices.size)
        if not active:
            empty = np.frombuffer(b"", dtype=np.uint32)
            return PreparedRecipeBatch(row_counts, empty, offsets, None)

        if len(active) == 1:
            indices = active[0].indices
        else:
            indices = np.concatenate([group.indices for group in active])
            indices.setflags(write=False)
        return PreparedRecipeBatch(row_counts, indices, offsets, _combine_coefficients(active, indices.size))

    def encode_prepared(self, batch: PreparedRecipeBatch) -> mx.array:
        if not batch.indices.size:
            return mx.zeros((batch.row_count, self.width), dtype=self.compute_dtype)
        coefficients = None if batch.coefficients is None else mx.array(batch.coefficients)
        rows = segmented_embedding(self.embedding_compute_dtype)(
            self.embedding.weight, mx.array(batch.indices), mx.array(batch.offsets), coefficients,
        )
        if self.projection is not None:
            rows = policy_linear(self.projection, rows)
        if self.normalization is not None:
            rows = policy_norm(self.normalization, rows)
        return rows if self.embedding_compute_dtype == self.compute_dtype else rows.astype(self.compute_dtype)

    def encode_packed_batches(self, batches: Sequence[PreparedRecipeBatch]) -> mx.array:
        """Encode retained columns into a single row buffer."""
        if len(batches) == 1:
            return self.encode_prepared(batches[0])
        rows = tuple(RecipeRows(batch.row_count, batch.offsets, batch.indices, batch.coefficients)
                     for batch in batches)
        return self.encode_prepared(self.prepare_batch(rows))

    def encode_batches(self, batches: Sequence[PreparedRecipeBatch]) -> list[mx.array]:
        """Concatenate retained columns for one lookup and split by input batch."""
        if len(batches) < 2:
            return [self.encode_prepared(batch) for batch in batches]
        bounds = tuple(accumulate((batch.row_count for batch in batches), initial=0))
        return split_packed_rows(self.encode_packed_batches(batches), bounds)

    def __call__(self, rows: RecipeRowGroup) -> mx.array:
        return self.encode_prepared(self.prepare_batch((rows,)))
