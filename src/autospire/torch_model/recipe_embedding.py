"""PyTorch entity recipe encoder over pre-packed CSR batches."""

from __future__ import annotations

from collections.abc import Sequence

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
from kernels.torch_device import DeviceColumns, pack_indices_to_device, to_device

from .frozen_weights import FrozenLinear, refresh_copy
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
    ) -> None:
        super().__init__()
        resolved = parse_compute_dtype(compute_dtype)
        self.width = width
        self.compute_dtype = resolved
        self.embedding_width = width if embedding_width is None else embedding_width
        self.embedding_compute_dtype = resolved if embedding_precision is None else parse_compute_dtype(embedding_precision)
        self.embedding = nn.Embedding(table_size, self.embedding_width)
        # Keep zero-term recipes zero in both the pooled and projected spaces.
        self._frozen_embedding: torch.Tensor | None = None
        self._frozen = False
        self.projection = FrozenLinear(self.embedding_width, width, bias=False) if self.embedding_width != width else None
        self.normalization = nn.RMSNorm(width, eps=1e-5)

    @property
    def projection_dtype(self) -> torch.dtype:
        # A higher precision embedding bag can feed a BF16 scene projection.
        if self.embedding.weight.is_cuda and self.compute_dtype == torch.bfloat16:
            return torch.bfloat16
        return self.embedding_compute_dtype

    def refresh_frozen_weights(self) -> None:
        with torch.inference_mode(False), torch.no_grad():
            dtype = self.embedding_compute_dtype
            if dtype != self.embedding.weight.dtype:
                self._frozen_embedding = refresh_copy(self._frozen_embedding, self.embedding.weight, dtype)
            if self.projection is not None:
                self.projection.refresh(self.projection_dtype)
            self._frozen = True

    def disable_frozen_weights(self, *, release: bool) -> None:
        self._frozen = False
        if release:
            self._frozen_embedding = None
        if self.projection is not None:
            self.projection.disable(release=release)

    def prepare_batch(self, rows: Sequence[RecipeRowGroup]) -> PreparedRecipeBatch:
        """Lay out all groups consecutively, retaining their row counts for routing."""
        return prepare_recipe_batch(rows)

    def _embedding_weight(self) -> torch.Tensor:
        if self._frozen and self._frozen_embedding is not None and not torch.is_grad_enabled():
            return self._frozen_embedding
        return self.embedding.weight.to(self.embedding_compute_dtype)

    def encode_static(
        self, indices: torch.Tensor, offsets: torch.Tensor, coefficients: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a fixed actor bucket. Padded rows repeat the terminal CSR offset."""
        weight = self._embedding_weight()
        if weight.is_cuda:
            from kernels._triton_embedding import embedding_bag

            rows = embedding_bag(indices, weight, offsets, coefficients)
        else:
            # The reference operator expects an exactly sized term buffer.
            terms = int(offsets[-1])
            rows = F.embedding_bag(
                indices[:terms], weight, offsets, mode="sum", include_last_offset=True,
                per_sample_weights=None if coefficients is None else coefficients[:terms].to(weight.dtype),
            )
        return self._project(rows)

    def encode_prepared(self, batch: PreparedRecipeBatch, columns: DeviceColumns | None = None) -> torch.Tensor:
        device = self.embedding.weight.device
        if not batch.indices.size:
            return torch.zeros((batch.row_count, self.width), dtype=self.compute_dtype, device=device)
        weight = self._embedding_weight()
        if columns is None:
            indices, offsets = pack_indices_to_device((batch.indices, batch.offsets), device, dtype=torch.long)
            coefficients = (
                None if batch.coefficients is None
                else to_device(batch.coefficients, device, dtype=self.embedding_compute_dtype)
            )
        else:
            indices, offsets = columns[batch.indices], columns[batch.offsets]
            coefficients = None if batch.coefficients is None else columns[batch.coefficients].to(self.embedding_compute_dtype)
        rows = F.embedding_bag(
            indices, weight, offsets, mode="sum", per_sample_weights=coefficients, include_last_offset=True,
        )
        return self._project(rows)

    def _project(self, rows: torch.Tensor) -> torch.Tensor:
        if self.projection is not None:
            rows = policy_linear(self.projection, rows.to(self.projection_dtype))
        if self.normalization is not None:
            rows = policy_norm(self.normalization, rows)
        return rows if rows.dtype == self.compute_dtype else rows.to(self.compute_dtype)

    def encode_packed_batches(self, batches: Sequence[PreparedRecipeBatch]) -> torch.Tensor:
        """Encode retained columns into a single row buffer."""
        return self.encode_prepared(concat_prepared_recipe_batches(batches))
