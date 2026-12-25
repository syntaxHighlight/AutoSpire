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
from kernels.actor import use_scene_kernels
from kernels.torch_device import DeviceColumns, pack_indices_to_device, to_device

from .frozen_weights import ComputeBuffer, FrozenLinear
from .layers import _swiglu, policy_linear, policy_norm, select_rows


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
    numeric_mask: torch.Tensor | None

    def __init__(
        self, table_size: int, width: int, compute_dtype: torch.dtype | str = torch.float32, *,
        embedding_width: int | None = None, embedding_precision: Precision | None = None,
        numeric_symbol_ids: Sequence[int] | None = None,
    ) -> None:
        super().__init__()
        resolved = parse_compute_dtype(compute_dtype)
        self.width = width
        self.compute_dtype = resolved
        self.embedding_width = width if embedding_width is None else embedding_width
        self.embedding_compute_dtype = resolved if embedding_precision is None else parse_compute_dtype(embedding_precision)
        self.embedding = nn.Embedding(table_size, self.embedding_width)
        # Keep zero-term recipes zero in both the pooled and projected spaces.
        self._embedding_buf = ComputeBuffer()
        self.register_buffer("numeric_mask", None, persistent=False)
        self.set_numeric_symbols(numeric_symbol_ids)
        self.discrete_norm = nn.RMSNorm(self.embedding_width, eps=1e-5)
        self.numeric_norm = nn.RMSNorm(self.embedding_width, eps=1e-5)
        self.numeric_scale = nn.Parameter(torch.ones(self.embedding_width))
        self.projection = FrozenLinear(self.embedding_width, width, bias=False) if self.embedding_width != width else None
        self.normalization = nn.RMSNorm(width, eps=1e-5)
        self.entity_ffn_in = FrozenLinear(width, 2 * width, bias=False)
        self.entity_ffn_out = FrozenLinear(width, width, bias=False)
        with torch.no_grad():
            nn.init.zeros_(self.entity_ffn_out.weight)

    def set_numeric_symbols(self, numeric_symbol_ids: Sequence[int] | None) -> None:
        """Update the non-persistent numeric symbol mask in-place when possible."""
        if numeric_symbol_ids is None:
            self.register_buffer("numeric_mask", None, persistent=False)
            return
        table_size = self.embedding.num_embeddings
        device = self.embedding.weight.device
        mask = torch.zeros(table_size, dtype=torch.uint8, device=device)
        valid_ids = [idx for idx in numeric_symbol_ids if 0 <= idx < table_size]
        if valid_ids:
            mask[torch.tensor(valid_ids, dtype=torch.long, device=device)] = 1
        if (
            self.numeric_mask is not None
            and self.numeric_mask.shape == mask.shape
            and self.numeric_mask.device == device
        ):
            with torch.inference_mode(False):
                self.numeric_mask.copy_(mask)
        else:
            self.register_buffer("numeric_mask", mask, persistent=False)

    @property
    def projection_dtype(self) -> torch.dtype:
        # A higher precision embedding bag can feed a BF16 scene projection.
        if self.embedding.weight.is_cuda and self.compute_dtype == torch.bfloat16:
            return torch.bfloat16
        return self.embedding_compute_dtype

    def publish_compute_weights(self) -> None:
        self._embedding_buf.publish(self.embedding.weight, self.embedding_compute_dtype)
        if self.projection is not None:
            self.projection.publish_compute_weights(self.projection_dtype)
        if self.embedding.weight.is_cuda:
            self.entity_ffn_in.publish_compute_weights(self.compute_dtype)
            self.entity_ffn_out.publish_compute_weights(self.compute_dtype)
        else:
            self.entity_ffn_in.clear_compute_weights(release=False)
            self.entity_ffn_out.clear_compute_weights(release=False)

    def clear_compute_weights(self, *, release: bool = False) -> None:
        self._embedding_buf.clear(release=release)
        if self.projection is not None:
            self.projection.clear_compute_weights(release=release)
        self.entity_ffn_in.clear_compute_weights(release=release)
        self.entity_ffn_out.clear_compute_weights(release=release)

    def prepare_batch(self, rows: Sequence[RecipeRowGroup]) -> PreparedRecipeBatch:
        """Lay out all groups consecutively, retaining their row counts for routing."""
        return prepare_recipe_batch(rows)

    def _embedding_weight(self) -> torch.Tensor:
        return self._embedding_buf.get(self.embedding.weight, self.embedding_compute_dtype)

    def _combine_and_normalize(self, disc: torch.Tensor, num: torch.Tensor) -> torch.Tensor:
        if disc.is_cuda and use_scene_kernels(disc.device):
            from kernels._triton_learner import dual_channel_norm

            if self.projection is None:
                return dual_channel_norm(
                    disc, num, self.discrete_norm, self.numeric_norm, self.numeric_scale,
                    self.normalization, out_dtype=self.compute_dtype,
                )
            rows = dual_channel_norm(
                disc, num, self.discrete_norm, self.numeric_norm, self.numeric_scale,
                None, out_dtype=self.projection_dtype,
            )
            rows = policy_linear(self.projection, rows)
            rows = policy_norm(self.normalization, rows)
            return rows if rows.dtype == self.compute_dtype else rows.to(self.compute_dtype)
        rows = (
            policy_norm(self.discrete_norm, disc)
            + policy_norm(self.numeric_norm, num) * self.numeric_scale.to(disc.dtype)
        )
        if self.projection is not None:
            rows = policy_linear(self.projection, rows.to(self.projection_dtype))
        rows = policy_norm(self.normalization, rows)
        return rows if rows.dtype == self.compute_dtype else rows.to(self.compute_dtype)

    def encode_static(
        self, indices: torch.Tensor, offsets: torch.Tensor, coefficients: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Encode a fixed actor bucket. Padded rows repeat the terminal CSR offset."""
        weight = self._embedding_weight()
        if self.numeric_mask is not None:
            if weight.is_cuda:
                from kernels._triton_actor import static_dual_embedding_bag

                disc, num = static_dual_embedding_bag(indices, weight, offsets, self.numeric_mask, coefficients)
            else:
                # PyTorch F.embedding_bag expects an exact-sized term buffer.
                terms = int(offsets[-1])
                idx = indices[:terms]
                is_num = self.numeric_mask[idx].to(weight.dtype)
                base_w = torch.ones_like(is_num) if coefficients is None else coefficients[:terms].to(weight.dtype)
                disc = F.embedding_bag(
                    idx, weight, offsets, mode="sum", include_last_offset=True,
                    per_sample_weights=base_w * (1.0 - is_num),
                )
                num = F.embedding_bag(
                    idx, weight, offsets, mode="sum", include_last_offset=True,
                    per_sample_weights=base_w * is_num,
                )
            return self._apply_entity_ffn(self._combine_and_normalize(disc, num))
        if weight.is_cuda:
            from kernels._triton_actor import static_embedding_bag

            rows = static_embedding_bag(indices, weight, offsets, coefficients)
        else:
            # PyTorch F.embedding_bag expects an exact-sized term buffer.
            terms = int(offsets[-1])
            rows = F.embedding_bag(
                indices[:terms], weight, offsets, mode="sum", include_last_offset=True,
                per_sample_weights=None if coefficients is None else coefficients[:terms].to(weight.dtype),
            )
        rows = policy_norm(self.discrete_norm, rows)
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
        if self.numeric_mask is not None:
            if weight.is_cuda and use_scene_kernels(weight.device) and (coefficients is None or not coefficients.requires_grad):
                from kernels._triton_actor import dual_embedding_bag

                disc, num = dual_embedding_bag(indices, weight, offsets, self.numeric_mask, coefficients)
            else:
                is_num = select_rows(self.numeric_mask, indices).to(weight.dtype)
                base_w = torch.ones_like(is_num) if coefficients is None else coefficients
                disc = F.embedding_bag(
                    indices, weight, offsets, mode="sum", per_sample_weights=base_w * (1.0 - is_num), include_last_offset=True,
                )
                num = F.embedding_bag(
                    indices, weight, offsets, mode="sum", per_sample_weights=base_w * is_num, include_last_offset=True,
                )
            return self._apply_entity_ffn(self._combine_and_normalize(disc, num))
        rows = F.embedding_bag(
            indices, weight, offsets, mode="sum", per_sample_weights=coefficients, include_last_offset=True,
        )
        rows = policy_norm(self.discrete_norm, rows)
        return self._project(rows)

    def _apply_entity_ffn(self, rows: torch.Tensor) -> torch.Tensor:
        if rows.is_cuda and rows.dtype != self.compute_dtype:
            rows = rows.to(self.compute_dtype)
        proj_dtype = self.compute_dtype if rows.is_cuda else torch.float32
        proj = policy_linear(self.entity_ffn_in, rows.to(proj_dtype))
        hidden = _swiglu(proj)
        rows = rows + policy_linear(self.entity_ffn_out, hidden).to(rows.dtype)
        return rows if rows.dtype == self.compute_dtype else rows.to(self.compute_dtype)

    def _project(self, rows: torch.Tensor) -> torch.Tensor:
        if self.projection is not None:
            rows = policy_linear(self.projection, rows.to(self.projection_dtype))
        rows = policy_norm(self.normalization, rows)
        return self._apply_entity_ffn(rows)

    def encode_packed_batches(self, batches: Sequence[PreparedRecipeBatch]) -> torch.Tensor:
        """Encode retained columns into a single row buffer."""
        return self.encode_prepared(concat_prepared_recipe_batches(batches))
