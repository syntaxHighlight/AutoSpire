"""MLX entity recipe encoder over pre-packed CSR batches."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import mlx.core as mx
from mlx import nn

from autospire.config import Precision
from autospire.recipes import RecipeRowGroup
from autospire.representation.packing import (
    PreparedRecipeBatch,
    concat_prepared_recipe_batches,
    prepare_recipe_batch,
)
from kernels.mlx_segmented_embedding import segmented_embedding

from .layers import policy_linear, policy_norm


def split_packed_rows(values: mx.array, bounds: Sequence[int]) -> list[mx.array]:
    """Keep each split small enough for MLX to concatenate its VJP in one pass."""
    count = len(bounds) - 1
    if count <= 8:
        if not count:
            return []
        split = mx.split(values, list(bounds[1:-1]))
        assert isinstance(split, list)
        return split
    blocks = (*range(0, count, 8), count)
    packed = split_packed_rows(values, tuple(bounds[i] for i in blocks))
    return [part for value, start, stop in zip(packed, blocks[:-1], blocks[1:], strict=True)
            for part in split_packed_rows(value, tuple(offset - bounds[start] for offset in bounds[start:stop + 1]))]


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
        return prepare_recipe_batch(rows)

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
        return self.encode_prepared(concat_prepared_recipe_batches(batches))
