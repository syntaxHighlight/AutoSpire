"""Revision-bound native model columns carried by the existing engine reply."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from hashlib import sha256
from math import prod
from struct import pack
from types import MappingProxyType

import numpy as np

from . import preparation_pb as wire
from .mlx_model.inputs import (
    EntityAddress,
    PreparedEntityTokens,
    PreparedRecordColumns,
    PreparedSceneColumns,
    PreparedTokenSource,
    SceneRecords,
    prepared_token_key,
)


class ModelColumnsError(ValueError):
    """The native column publication violates its installed encoding plan."""


def columns_identity(message: wire.PreparedModelColumns) -> bytes:
    hashed = sha256(b"autospire.model_columns.v1\0")

    def integer(value: int) -> None:
        if not 0 <= value <= 0xFFFFFFFF:
            raise ModelColumnsError("Native column metadata is outside uint32 range")
        hashed.update(pack("<I", value))

    for value in (message.plan_id, message.vocabulary_id):
        encoded = value.encode("utf-8")
        integer(len(encoded))
        hashed.update(encoded)
    for value in (message.token_count, message.record_count, len(message.arrays)):
        integer(value)
    for layout in message.arrays:
        integer(layout.dtype)
        integer(len(layout.shape))
        for dimension in layout.shape:
            integer(dimension)
        integer(layout.offset)
        integer(layout.byte_length)
    integer(len(message.data))
    hashed.update(message.data)
    return hashed.digest()


def read_columns(plan: wire.EncodingPlan, message: wire.PreparedModelColumns) -> PreparedEntityTokens:
    """Validate one newly published asset and wrap its retained byte buffer once."""
    if message.plan_id != plan.plan_id or message.vocabulary_id != plan.vocabulary_id:
        raise ModelColumnsError("Native columns use another encoding plan or vocabulary")
    rows, count = message.record_count, message.token_count
    layouts, data = message.arrays, message.data
    size = len(data)
    if len(layouts) != 15 or max(rows, count) > 1_000_000 or size > 64 * 1024**2:
        raise ModelColumnsError("Invalid native model column dimensions")
    if len(message.columns_id) != 32 or columns_identity(message) != message.columns_id:
        raise ModelColumnsError("Native model column identity mismatch")
    tags = layouts[11].shape
    components = layouts[13].shape
    if len(tags) != 1 or len(components) != 1 or max(*tags, *components) > 1_000_000:
        raise ModelColumnsError("Invalid native model tag dimensions")
    shapes = [(rows,)] * 8 + [(rows, 8), (rows,), (count,), tuple(tags), tuple(tags),
                              tuple(components), tuple(components)]
    types: list[np.dtype[np.float32] | np.dtype[np.int32] | np.dtype[np.bool_]] = [
        np.dtype("<f4") if index in (3, 7, 10, 13) else np.dtype("<i4") for index in range(15)
    ]
    types[8] = np.dtype("bool")
    codes = {np.dtype("<i4"): wire.PackedColumn.DType.INT32_LE,
             np.dtype("<f4"): wire.PackedColumn.DType.FLOAT32_LE,
             np.dtype("bool"): wire.PackedColumn.DType.BOOL8}
    arrays: list[np.ndarray] = []
    offset = 0
    for layout, shape, dtype in zip(layouts, shapes, types, strict=True):
        elements = prod(shape)
        length = elements * dtype.itemsize
        if (tuple(layout.shape) != shape or layout.dtype != codes[dtype]
                or layout.offset != offset or layout.byte_length != length or offset + length > size):
            raise ModelColumnsError("Native column layout or byte range mismatch")
        array = np.frombuffer(data, dtype=dtype, count=elements, offset=offset).reshape(shape)
        if dtype == np.dtype("bool") and np.any(array.view(np.uint8) > 1):
            raise ModelColumnsError("Native presence data is not boolean")
        if dtype == np.dtype("<f4") and not np.isfinite(array).all():
            raise ModelColumnsError("Native column contains nonfinite data")
        array.setflags(write=False)
        arrays.append(array)
        offset += length
    if offset != size:
        raise ModelColumnsError("Native column buffer has trailing data")
    columns, present = tuple(arrays[:8]), arrays[8]
    owners, counts, tag_rows, tag_components, tag_counts, positions = arrays[9:]
    if rows and (np.any(owners < 0) or np.any(owners >= count) or np.any(owners[1:] < owners[:-1])):
        raise ModelColumnsError("Native field owners are out of range or order")
    if not np.array_equal(counts, np.maximum(np.bincount(owners, minlength=count), 1).astype(np.float32)):
        raise ModelColumnsError("Native field counts disagree with owners")
    maxima = (len(plan.fields), len(plan.fields), len(plan.fields), None,
              len(plan.categories), len(plan.definitions), len(plan.categories), None)
    for index, (column, maximum) in enumerate(zip(columns, maxima, strict=True)):
        if maximum is not None and (np.any(column < 0) or np.any(column > maximum)):
            raise ModelColumnsError("Native categorical ID is out of range")
        if np.any(column.view(np.uint32)[~present[:, index]] != 0):
            raise ModelColumnsError("Absent native field contains nonzero data")
    if tags[0] and (np.any(tag_rows <= 0) or np.any(tag_rows > len(plan.mechanism_tags))
                   or np.any(tag_components < 0) or np.any(tag_components >= components[0])
                   or np.any(tag_components[1:] < tag_components[:-1])):
        raise ModelColumnsError("Native tag route is out of range or order")
    if components[0] and (np.any(positions < 0) or np.any(positions >= count) or np.any(tag_counts <= 0)
                          or np.any(positions[1:] < positions[:-1])):
        raise ModelColumnsError("Native tagged token is out of range or empty")
    if not np.array_equal(tag_counts, np.bincount(tag_components, minlength=components[0]).astype(np.float32)):
        raise ModelColumnsError("Native tag counts disagree with routes")
    return PreparedEntityTokens(plan.vocabulary_id, PreparedRecordColumns(columns, present), owners, counts,
                                tag_rows, tag_components, tag_counts, positions)


@dataclass(frozen=True, slots=True)
class ModelEntityBinding:
    kind: str
    source: PreparedTokenSource


@dataclass(frozen=True, slots=True)
class ModelColumnBindings:
    """Resolved references keyed by their unique public addresses."""

    revision: str
    vocabulary_id: str
    entities: Mapping[EntityAddress, ModelEntityBinding]

    def bind(self, scene: SceneRecords) -> SceneRecords:
        positions: dict[int, PreparedTokenSource] = {}
        for address, entity in self.entities.items():
            position = scene.position(address)
            if position is None or scene.entities[position].record.kind != entity.kind:
                raise ModelColumnsError("Native model record does not match its public scene binding")
            positions[position] = entity.source
        return replace(scene, prepared_columns=PreparedSceneColumns(self.vocabulary_id, MappingProxyType(positions)))


class ModelColumns:
    """Session-local asset index; retained arrays outlive index epoch changes."""

    def __init__(self) -> None:
        self.plan: wire.EncodingPlan | None = None
        self.epoch = 0
        self._assets: dict[bytes, tuple[PreparedTokenSource, ...]] = {}
        self.assets_received = 0
        self.bytes_received = 0

    def configure(self, plan: wire.EncodingPlan) -> None:
        if self.plan is not None and self.plan.plan_id != plan.plan_id:
            raise ModelColumnsError("An engine session has one immutable model encoding plan")
        self.plan = plan

    def receive(self, assets: list[wire.PreparedModelColumns], epoch: int) -> None:
        if epoch == 0:
            if assets:
                raise ModelColumnsError("Native model assets lack their cache epoch")
            return
        if self.plan is None or epoch < self.epoch:
            raise ModelColumnsError("Unsolicited or stale native model cache epoch")
        if epoch != self.epoch:
            self._assets.clear()
            self.epoch = epoch
        for asset in assets:
            if asset.columns_id in self._assets:
                raise ModelColumnsError("Duplicate native model asset publication")
            columns = read_columns(self.plan, asset)
            self._assets[asset.columns_id] = tuple(
                PreparedTokenSource(columns, index, prepared_token_key(columns, index)) for index in range(columns.count)
            )
            self.assets_received += 1
            self.bytes_received += len(asset.data)

    def resolve(self, references: wire.PreparedModelEntities, revision: str) -> ModelColumnBindings:
        if self.plan is None or references.plan_id != self.plan.plan_id or references.revision != revision:
            raise ModelColumnsError("Native model references use another plan or revision")
        entities: dict[EntityAddress, ModelEntityBinding] = {}
        for reference in references.entities:
            address = EntityAddress(reference.collection, reference.index)
            columns = self._assets.get(reference.columns_id)
            if (not reference.collection or not reference.kind or address in entities or columns is None
                    or reference.token_index >= len(columns)):
                raise ModelColumnsError("Invalid or unknown native model record reference")
            entities[address] = ModelEntityBinding(reference.kind, columns[reference.token_index])
        return ModelColumnBindings(revision, self.plan.vocabulary_id, MappingProxyType(entities))
