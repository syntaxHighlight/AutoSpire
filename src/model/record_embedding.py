"""Embed named fields from mappings and Python objects with MLX."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from typing import NamedTuple

import mlx.core as mx
from mlx import nn

_FLOAT32_MAX = 3.4028234663852886e38


@dataclass(frozen=True)
class Field:
    """A numeric field, or an integer category in [0, cardinality).

    By default, read the named mapping key or object attribute. A custom reader
    can extract a nested value, normalize a number, or look up a vocabulary ID.
    Return None for a missing value. Python booleans work as two categories.
    """

    name: str
    cardinality: int | None = None
    read: Callable[[object], object] | None = None


class RecordBatch(NamedTuple):
    """One typed column per field and a boolean [records, fields] mask.

    Pass the batch to an encoder with the same field layout.
    """

    columns: tuple[mx.array, ...]
    present: mx.array


class EmbeddedRecords(NamedTuple):
    vectors: mx.array  # [records, dim]
    fields: mx.array  # [records, fields, dim]
    present: mx.array  # [records, fields]


class RecordEmbedding(nn.Module):
    """Embed one record layout, preserving the declared field order.

    Reuse the module for records with the same field semantics. Pack on the
    input boundary, then reuse the packed tensors for repeated forward passes.
    """

    def __init__(self, fields: Sequence[Field], dim: int) -> None:
        super().__init__()
        if not fields or len({field.name for field in fields}) != len(fields):
            raise ValueError('expected a nonempty layout with unique field names')
        if dim < 1:
            raise ValueError('embedding dimension must be positive')

        self.layout = tuple(fields)
        self.dim = dim
        for field in self.layout:
            if field.cardinality is not None and not 1 <= field.cardinality <= 2**31:
                raise ValueError(f'{field.name}: cardinality must be in [1, 2**31]')
        self.encoders = [
            nn.Linear(1, dim) if field.cardinality is None else nn.Embedding(field.cardinality, dim)
            for field in self.layout
        ]
        self.project = nn.Linear(len(self.layout) * (dim + 1), dim)

    def pack(self, records: Sequence[object]) -> RecordBatch:
        """Materialize typed columns. Missing values carry a masked zero placeholder."""
        columns: list[mx.array] = []
        masks: list[mx.array] = []
        for field in self.layout:
            values = [_read_value(field, record) for record in records]
            masks.append(mx.array([value is not None for value in values], dtype=mx.bool_))
            dtype = mx.float32 if field.cardinality is None else mx.int32
            columns.append(mx.array([
                0 if value is None else _scalar(field, value, row)
                for row, value in enumerate(values)
            ], dtype=dtype))
        return RecordBatch(tuple(columns), mx.stack(masks, axis=1))

    def __call__(self, batch: RecordBatch) -> EmbeddedRecords:
        fields = mx.stack([
            encoder(column[:, None] if isinstance(encoder, nn.Linear) else column)
            for encoder, column in zip(self.encoders, batch.columns, strict=True)
        ], axis=1)
        fields = mx.where(batch.present[..., None], fields, 0)
        flattened = fields.reshape(batch.present.shape[0], len(self.layout) * self.dim)
        vectors = self.project(mx.concatenate((flattened, batch.present.astype(fields.dtype)), axis=1))
        return EmbeddedRecords(vectors, fields, batch.present)


def _read_value(field: Field, record: object) -> object:
    if field.read is not None:
        return field.read(record)
    if isinstance(record, Mapping):
        return record.get(field.name)
    return getattr(record, field.name, None)


def _scalar(field: Field, value: object, row: int) -> int | float:
    if field.cardinality is not None:
        if isinstance(value, Integral) and 0 <= int(value) < field.cardinality:
            return int(value)
        raise ValueError(f'{field.name} at row {row}: expected an integer ID in [0, {field.cardinality})')
    if isinstance(value, Real) and not isinstance(value, bool) and -_FLOAT32_MAX <= value <= _FLOAT32_MAX:
        return float(value)
    raise ValueError(f'{field.name} at row {row}: expected a finite float32 value')
