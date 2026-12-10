"""PyTorch entity recipe encoder over pre-packed CSR batches."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn.functional as F
from torch import nn

from autospire.config import Precision
from autospire.recipes import RecipeRowGroup
from autospire.representation.packing import (
    PreparedRecipeBatch,
    concat_prepared_recipe_batches,
    prepare_recipe_batch,
)
from kernels.torch_device import pack_indices_to_device, to_device

from .layers import policy_linear, policy_norm


def split_packed_rows(values: torch.Tensor, bounds: Sequence[int]) -> list[torch.Tensor]:
    """Split packed rows along segment boundaries."""
    count = len(bounds) - 1
    if not count:
        return []
    lengths = [bounds[i + 1] - bounds[i] for i in range(count)]
    return list(torch.split(values, lengths, dim=0))


def parse_compute_dtype(compute_dtype: torch.dtype | str) -> torch.dtype:
    if isinstance(compute_dtype, str):
        if compute_dtype == "bfloat16":
            return torch.bfloat16
        if compute_dtype == "float32":
            return torch.float32
        raise ValueError(f"Unsupported recipe compute dtype {compute_dtype}")
    if compute_dtype not in (torch.float32, torch.bfloat16):
        raise ValueError(f"Unsupported recipe compute dtype {compute_dtype}")
    return compute_dtype


class EntityRecipeEncoder(nn.Module):
    def __init__(
        self, table_size: int, width: int, compute_dtype: torch.dtype | str = torch.float32, *,
        embedding_width: int | None = None, embedding_precision: Precision | None = None,
        embedding_normalization: Literal["none", "rmsnorm"] = "none",
    ) -> None:
        super().__init__()
        resolved = parse_compute_dtype(compute_dtype)
        self.width = width
        self.compute_dtype = resolved
        self.embedding_width = width if embedding_width is None else embedding_width
        self.embedding_compute_dtype = resolved if embedding_precision is None else parse_compute_dtype(embedding_precision)
        self.embedding = nn.Embedding(table_size, self.embedding_width)
        # Keep zero-term recipes zero in both the pooled and projected spaces.
        self.projection = nn.Linear(self.embedding_width, width, bias=False) if self.embedding_width != width else None
        self.normalization = nn.RMSNorm(width, eps=1e-5) if embedding_normalization == "rmsnorm" else None

    def prepare_batch(self, rows: Sequence[RecipeRowGroup]) -> PreparedRecipeBatch:
        """Lay out all groups consecutively, retaining their row counts for routing."""
        return prepare_recipe_batch(rows)

    def encode_prepared(self, batch: PreparedRecipeBatch) -> torch.Tensor:
        device = self.embedding.weight.device
        if not batch.indices.size:
            return torch.zeros((batch.row_count, self.width), dtype=self.compute_dtype, device=device)
        weight = (
            self.embedding.weight
            if self.embedding_compute_dtype == self.embedding.weight.dtype
            else self.embedding.weight.to(self.embedding_compute_dtype)
        )
        indices, offsets = pack_indices_to_device((batch.indices, batch.offsets), device, dtype=torch.long)
        coefficients = (
            None if batch.coefficients is None
            else to_device(batch.coefficients, device, dtype=self.embedding_compute_dtype)
        )
        rows = F.embedding_bag(
            indices, weight, offsets, mode="sum", per_sample_weights=coefficients, include_last_offset=True,
        )
        if self.projection is not None:
            rows = policy_linear(self.projection, rows)
        if self.normalization is not None:
            rows = policy_norm(self.normalization, rows)
        return rows if rows.dtype == self.compute_dtype else rows.to(self.compute_dtype)

    def encode_packed_batches(self, batches: Sequence[PreparedRecipeBatch]) -> torch.Tensor:
        """Encode retained columns into a single row buffer."""
        return self.encode_prepared(concat_prepared_recipe_batches(batches))
