"""Differentiable entity encoding over immutable prepared host columns."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

import mlx.core as mx
import numpy as np
from mlx import nn
from numpy.typing import NDArray

from autospire.config import FieldProjection
from model.record_embedding import Field, RecordEmbedding

from .inputs import (
    FIELD_NAMES,
    EntityTokenPreparation,
    EntityVocabulary,
    ModelInputError,
    ModelToken,
    PreparedEntityGroups,
    PreparedEntityTokens,
    PreparedRecordColumns,
    _Column,
)


@dataclass(frozen=True, slots=True, eq=False)
class _GatherProjection:
    record_count: int
    columns: tuple[tuple[int, _Column], ...]
    field_ids: NDArray[np.uint32]
    record_ids: NDArray[np.uint32]


type _FieldProjection = PreparedRecordColumns | _GatherProjection


def _gather_projection(columns: PreparedRecordColumns) -> _GatherProjection:
    # A transposed presence mask emits fields in projection order and rows in input order.
    fields, records = np.nonzero(columns.present.T)
    ends = np.searchsorted(fields, np.arange(len(columns.columns) + 1))
    selected: list[tuple[int, _Column]] = []
    for field, (start, stop) in enumerate(pairwise(ends)):
        if start != stop:
            values = columns.columns[field][records[start:stop]]
            values.setflags(write=False)
            selected.append((field, values))
    field_ids = fields.astype(np.uint32)
    record_ids = records.astype(np.uint32)
    field_ids.setflags(write=False)
    record_ids.setflags(write=False)
    return _GatherProjection(columns.record_count, tuple(selected), field_ids, record_ids)


class _RecordFields(RecordEmbedding):
    def __init__(self, layout: Sequence[Field], width: int, mode: FieldProjection = "dense") -> None:
        super().__init__(layout, width)
        self.mode = mode
        # Keep parameter names aligned with the reference during same-weight tests.
        self.projection: nn.Linear = self.project
        del self["project"]

    def project_columns(self, columns: _FieldProjection, dtype: mx.Dtype) -> mx.array:
        if isinstance(columns, _GatherProjection):
            return self._gather_columns(columns, dtype)
        encoded = [
            _encode_column(encoder, mx.array(values), dtype)
            for encoder, values in zip(self.encoders, columns.columns, strict=True)
        ]
        present = mx.array(columns.present)
        fields = mx.where(present[..., None], mx.stack(encoded, axis=1), mx.zeros((), dtype=dtype))
        dense = fields.reshape(columns.record_count, len(self.layout) * self.dim)
        joined = mx.concatenate((dense, present.astype(dtype)), axis=1)
        projection = self.projection
        if dtype == projection.weight.dtype:
            return projection(joined)
        weight = projection.weight.astype(dtype).T
        return mx.addmm(projection.bias.astype(dtype), joined, weight)

    def _gather_columns(self, columns: _GatherProjection, dtype: mx.Dtype) -> mx.array:
        bias = self.projection.bias.astype(dtype)
        if not columns.columns:
            return mx.broadcast_to(bias, (columns.record_count, self.dim))
        encoded = [
            _encode_column(self.encoders[field], mx.array(values), dtype) for field, values in columns.columns
        ]
        field_count = len(self.layout)
        field_width = field_count * self.dim
        # Accumulate across fields in FP32 with one output rounding, as in the dense projection.
        weight = self.projection.weight.astype(dtype).astype(mx.float32)
        matrices = weight[:, :field_width].reshape(self.dim, field_count, self.dim).transpose(1, 2, 0)
        fields = mx.array(columns.field_ids)
        records = mx.array(columns.record_ids)
        inputs = mx.concatenate(encoded).astype(mx.float32)[:, None, :]
        products = mx.gather_mm(inputs, matrices, rhs_indices=fields, sorted_indices=True).squeeze(1)
        contributions = products + weight[:, field_width:].T[fields]
        totals = mx.zeros((columns.record_count, self.dim), dtype=mx.float32).at[records].add(contributions)
        return (totals + bias).astype(dtype)


def _encode_column(encoder: nn.Linear | nn.Embedding, column: mx.array, dtype: mx.Dtype) -> mx.array:
    return encoder(column[:, None] if isinstance(encoder, nn.Linear) else column).astype(dtype)


@dataclass(frozen=True, slots=True, eq=False)
class _FieldRoutes:
    owner_recipes: NDArray[np.int32]
    rows: NDArray[np.int32]
    row_recipes: NDArray[np.int32]
    counts: NDArray[np.float32]


def _field_routes(prepared: PreparedEntityTokens, compact_ids: NDArray[np.int32]) -> _FieldRoutes | None:
    # Preparation and combination keep each owner's fields contiguous and ordered.
    counts = np.bincount(prepared.field_owners, minlength=prepared.count)
    ends = np.empty(prepared.count + 1, dtype=np.intp)
    ends[0] = 0
    np.cumsum(counts, out=ends[1:])
    recipes: dict[bytes, int] = {}
    unique_rows: list[NDArray[np.int32]] = []
    owner_recipes = np.empty(prepared.count, dtype=np.int32)
    for owner, (start, stop) in enumerate(pairwise(ends)):
        rows = compact_ids[start:stop]
        key = rows.tobytes()
        recipe = recipes.get(key)
        if recipe is None:
            recipe = len(unique_rows)
            recipes[key] = recipe
            unique_rows.append(rows)
        owner_recipes[owner] = recipe
    lengths = np.fromiter(map(len, unique_rows), dtype=np.int32, count=len(unique_rows))
    if int(lengths.sum()) == len(compact_ids):
        return None
    rows = np.concatenate(unique_rows)
    row_recipes = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)
    counts = np.maximum(lengths, 1).astype(np.float32)
    for array in (owner_recipes, rows, row_recipes, counts):
        array.setflags(write=False)
    return _FieldRoutes(owner_recipes, rows, row_recipes, counts)


@dataclass(frozen=True, slots=True, eq=False)
class _FieldChunk:
    projection: _FieldProjection | None
    compact_rows: NDArray[np.int32] | None
    owners: NDArray[np.int32]


@dataclass(frozen=True, slots=True, eq=False)
class PreparedEntityBatch:
    """Read-only field projection and pooling for the chosen batch members."""

    vocabulary_id: str
    count: int
    layout: tuple[mx.Dtype, FieldProjection, int]
    compact: _FieldProjection | None
    chunks: tuple[_FieldChunk, ...]
    field_counts: NDArray[np.float32]
    owner_recipes: NDArray[np.int32] | None
    tag_rows: NDArray[np.int32]
    tag_components: NDArray[np.int32]
    tag_counts: NDArray[np.float32]
    tagged_token_positions: NDArray[np.int32]


@dataclass(frozen=True, slots=True, eq=False)
class PreparedEntityGroupPlan:
    batch: PreparedEntityBatch
    group_counts: tuple[int, ...]


class EntityTokenEncoder(nn.Module):
    field_projection_rows = 16_384

    def __init__(
        self, vocabulary: EntityVocabulary, width: int, compute_dtype: mx.Dtype | str = mx.float32,
        *, field_projection: FieldProjection = "dense",
    ) -> None:
        super().__init__()
        if isinstance(compute_dtype, str):
            if compute_dtype not in ("float32", "bfloat16"):
                raise ValueError(f"Unsupported entity compute dtype {compute_dtype}")
            compute_dtype = mx.bfloat16 if compute_dtype == "bfloat16" else mx.float32
        if compute_dtype not in (mx.float32, mx.bfloat16):
            raise ValueError(f"Unsupported entity compute dtype {compute_dtype}")
        self.width = width
        self.compute_dtype = compute_dtype
        self.preparation = EntityTokenPreparation(vocabulary)
        self.fields = _RecordFields(
            [Field(name, size) for name, size in zip(FIELD_NAMES, self.preparation.field_cardinalities, strict=True)],
            width, field_projection,
        )
        self.mechanismTags = nn.Embedding(len(vocabulary.mechanism_tag_names) + 1, width)

    def __call__(self, tokens: Sequence[ModelToken]) -> mx.array:
        return self.encode_prepared(self.prepare(tokens))

    def prepare(self, tokens: Sequence[ModelToken]) -> PreparedEntityTokens:
        return self.preparation.prepare(tokens)

    def prepare_batch(self, prepared: PreparedEntityTokens) -> PreparedEntityBatch:
        if prepared.vocabulary_id != self.preparation.vocabulary_id:
            raise ModelInputError("Prepared entities use a different vocabulary")
        return self._prepare_batch(prepared)

    def _prepare_batch(self, prepared: PreparedEntityTokens) -> PreparedEntityBatch:
        """Build the projection for columns in this encoder's vocabulary."""
        dtype, mode, budget = layout = self._batch_layout
        rows = prepared.records
        distinct = rows.distinct_rows(min(budget, rows.record_count // 2), backend=self.preparation.backend) if (
            rows.record_count >= 256 and (dtype == mx.bfloat16 or mode == "gather")
        ) else None
        compact = None
        compact_rows = None
        owners = prepared.field_owners
        counts = prepared.field_counts
        owner_recipes = None
        if distinct is not None:
            representatives, inverse = distinct
            compact = self._prepare_projection(representatives)
            compact_rows = inverse
            routes = _field_routes(prepared, inverse)
            if routes is not None:
                compact_rows = routes.rows
                owners = routes.row_recipes
                counts = routes.counts
                owner_recipes = routes.owner_recipes

        chunks: list[_FieldChunk] = []
        row_count = len(owners)
        for start in range(0, row_count, budget):
            selection = slice(start, min(start + budget, row_count))
            projection = self._prepare_projection(rows.select(selection)) if compact_rows is None else None
            indices = compact_rows[selection] if compact_rows is not None else None
            chunks.append(_FieldChunk(projection, indices, owners[selection]))
        return PreparedEntityBatch(
            vocabulary_id=prepared.vocabulary_id,
            count=prepared.count,
            layout=layout,
            compact=compact,
            chunks=tuple(chunks),
            field_counts=counts,
            owner_recipes=owner_recipes,
            tag_rows=prepared.tag_rows,
            tag_components=prepared.tag_components,
            tag_counts=prepared.tag_counts,
            tagged_token_positions=prepared.tagged_token_positions,
        )

    @property
    def _batch_layout(self) -> tuple[mx.Dtype, FieldProjection, int]:
        return self.compute_dtype, self.fields.mode, self.field_projection_rows

    def _prepare_projection(self, columns: PreparedRecordColumns) -> _FieldProjection:
        return _gather_projection(columns) if self.fields.mode == "gather" else columns

    def encode_prepared(
        self, prepared: PreparedEntityBatch | PreparedEntityTokens, *, validate_layout: bool = True,
    ) -> mx.array:
        batch = self.prepare_batch(prepared) if isinstance(prepared, PreparedEntityTokens) else prepared
        if validate_layout and not isinstance(prepared, PreparedEntityTokens) and (
            batch.vocabulary_id != self.preparation.vocabulary_id or batch.layout != self._batch_layout
        ):
            raise ModelInputError("Prepared entity batch uses a different encoder layout")
        if not batch.chunks:
            return mx.zeros((batch.count, self.width), dtype=self.compute_dtype)
        base = self._encode_fields(batch)
        if len(batch.tag_rows):
            tags = self.mechanismTags(mx.array(batch.tag_rows)).astype(mx.float32)
            totals = mx.zeros((len(batch.tag_counts), self.width), dtype=mx.float32)
            totals = totals.at[mx.array(batch.tag_components)].add(tags)
            tags = totals / mx.array(batch.tag_counts)[:, None]
            base = base.at[mx.array(batch.tagged_token_positions)].add(tags)
        return base.astype(self.compute_dtype)

    def _encode_fields(self, prepared: PreparedEntityBatch) -> mx.array:
        dtype = self.compute_dtype
        compact = prepared.compact
        vectors = nn.gelu(self.fields.project_columns(compact, dtype)).astype(mx.float32) if (
            compact is not None
        ) else None
        totals = mx.zeros((len(prepared.field_counts), self.width), dtype=mx.float32)
        for chunk in prepared.chunks:
            if chunk.projection is not None:
                projected = nn.gelu(self.fields.project_columns(chunk.projection, dtype)).astype(mx.float32)
            else:
                assert vectors is not None and chunk.compact_rows is not None
                projected = vectors[mx.array(chunk.compact_rows)]
            totals = totals.at[mx.array(chunk.owners)].add(projected)
        pooled = totals / mx.array(prepared.field_counts)[:, None]
        return pooled[mx.array(prepared.owner_recipes)] if prepared.owner_recipes is not None else pooled

    def prepare_combined_batches(self, batches: Sequence[PreparedEntityTokens]) -> PreparedEntityGroupPlan | None:
        return self._prepare_groups(self.preparation.combine(batches))

    def _prepare_combined_batches(
        self, batches: Sequence[PreparedEntityTokens], *, group_counts: tuple[int, ...] | None = None,
    ) -> PreparedEntityGroupPlan | None:
        """Prepare groups already owned by this model's host preparer."""
        return self._prepare_groups(self.preparation._combine(batches), group_counts=group_counts)

    def _prepare_groups(
        self, combined: PreparedEntityGroups | None, *, group_counts: tuple[int, ...] | None = None,
    ) -> PreparedEntityGroupPlan | None:
        if combined is None:
            return None
        return PreparedEntityGroupPlan(self._prepare_batch(combined.tokens),
                                       combined.group_counts if group_counts is None else group_counts)

    def encode_prepared_groups(
        self, prepared: PreparedEntityGroupPlan, *, validate_layout: bool = True,
    ) -> tuple[mx.array, ...]:
        return _split_tokens(self.encode_prepared(prepared.batch, validate_layout=validate_layout), prepared.group_counts)

    def encode_prepared_batches(self, batches: Sequence[PreparedEntityTokens]) -> tuple[mx.array, ...]:
        groups = self.prepare_combined_batches(batches)
        return self.encode_prepared_groups(groups, validate_layout=False) if groups is not None else ()

    def encode_batched(self, groups: Sequence[Sequence[ModelToken]]) -> tuple[mx.array, ...]:
        if not groups:
            return ()
        return _split_tokens(self([token for group in groups for token in group]), tuple(map(len, groups)))


def _split_tokens(encoded: mx.array, counts: tuple[int, ...]) -> tuple[mx.array, ...]:
    start = 0
    batches = []
    for count in counts:
        batches.append(encoded[start:start + count])
        start += count
    return tuple(batches)
