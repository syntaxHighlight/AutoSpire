"""Array consumption and graph-external local grammar adapters for packed Flow."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, TypeAlias, cast

import mlx.core as mx
import numpy as np

from encoding.mlx_field_inputs import consume_arrays
from game.observation import ProtocolError
from policy.host_flow_inputs import CANCEL as CANCEL
from policy.host_flow_inputs import END as END
from policy.host_flow_inputs import FLOW_CAPACITIES as FLOW_CAPACITIES
from policy.host_flow_inputs import MODE_OFFSET as MODE_OFFSET
from policy.host_flow_inputs import OBJECT_OFFSET as OBJECT_OFFSET
from policy.host_flow_inputs import OPERATION_OFFSET as OPERATION_OFFSET
from policy.host_flow_inputs import PAD as PAD
from policy.host_flow_inputs import SELECTED as SELECTED
from policy.host_flow_inputs import SPECIAL_OFFSET as SPECIAL_OFFSET
from policy.host_flow_inputs import SUBMIT as SUBMIT
from policy.host_flow_inputs import TOOL_OFFSET as TOOL_OFFSET
from policy.host_flow_inputs import UNSELECTED as UNSELECTED
from policy.host_flow_inputs import FlowCategoryIndices
from policy.host_flow_inputs import flow_capacity as flow_capacity
from policy.host_flow_inputs import prepare_flow_layout as prepare_host_flow_layout

if TYPE_CHECKING:
    from policy.action_layout import ActionLayout


FlowLayoutArrays: TypeAlias = tuple[mx.array, mx.array, mx.array, mx.array, mx.array,
                                   mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]
# Read bank, legality, roles, positions, contexts, dynamic keys, fixed/binary keys,
# anchor reads, valid slots, candidate owners, anchor validity, random namespace/identity.
FlowConditionArrays: TypeAlias = tuple[mx.array, mx.array, mx.array, mx.array, mx.array,
                                      mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]


def prepare_flow_layout(references: Sequence[tuple[str, ...]], layouts: Sequence['ActionLayout'], *,
                        padding: int = 0) -> FlowLayoutArrays:
    host = prepare_host_flow_layout(references, layouts, padding=padding)
    return cast(FlowLayoutArrays, consume_arrays(host))


def pack_flow_objects(objects: Sequence[mx.array], inputs: FlowLayoutArrays) -> mx.array:
    """Gather compact sources once, retaining gradients into the original Scene."""
    source, owners, _, _, _, valid, _, _, _, _, _ = inputs
    offsets = [0]
    for row in objects:
        offsets.append(offsets[-1] + row.shape[0])
    values = mx.concatenate(list(objects) + [mx.zeros((1, objects[0].shape[-1]),
                                                      dtype=objects[0].dtype)])
    indices = mx.array(offsets[:-1])[owners] + source
    return mx.where(valid[:, None], values[mx.where(valid, indices, offsets[-1])], 0.)


def pack_flow_noise(noisy: Sequence[mx.array], times: Sequence[mx.array],
                    lengths: Sequence[int], capacity: int) -> tuple[mx.array, mx.array]:
    if not noisy or not (len(noisy) == len(times) == len(lengths)):
        raise ValueError('Flow forward requires a nonempty matching batch')
    if any(row.shape != (length,) for row, length in zip(noisy, lengths, strict=True)):
        raise ProtocolError('Flow noise does not match its complete action layout')
    return (mx.stack([mx.pad(row, [(0, capacity - row.shape[0])], constant_values=-1)
                      for row in noisy]), mx.stack(list(times)))


@dataclass(frozen=True)
class FlowCategoryAdapter:
    """Decision-scoped grammar transport; never passed into a compiled Flow core."""

    bank: mx.array
    offsets: mx.array
    slots: mx.array
    destinations: mx.array
    fields: mx.array
    categories: mx.array
    valid: mx.array
    output_shape: tuple[int, int, int]

    def encode(self, rows: mx.array) -> mx.array:
        return mx.where(rows < 0, -1, self.bank[self.offsets + mx.maximum(rows, 0)])

    def decode(self, rows: mx.array) -> mx.array:
        """Return local grammar categories only when handing the endpoint to projection."""
        matches = self.bank == rows.reshape(-1)[self.fields]
        local = mx.full((rows.size,), -1, dtype=mx.int32).at[self.fields].maximum(
            mx.where(matches, self.categories, -1))
        return local.reshape(rows.shape)

    def unpack(self, scores: mx.array) -> mx.array:
        values = mx.zeros((math.prod(self.output_shape),), dtype=scores.dtype)
        values = values.at[self.destinations].add(scores[self.bank, self.slots])
        return mx.where(self.valid, values, -float('inf')).reshape(self.output_shape)


def prepare_category_adapter(categories: FlowCategoryIndices, capacity: int, *,
                             slots: int | None = None, count: int | None = None
                             ) -> FlowCategoryAdapter:
    """Create flat lookup/projection metadata once per decision/group, without a C bucket."""
    length = max(map(len, categories)) if slots is None else slots
    width = max(len(ids) for row in categories for ids in row) if count is None else count
    shape = (len(categories), length, width)
    offsets = np.zeros((len(categories), capacity), dtype=np.int32)
    bank: list[int] = []
    positions: list[int] = []
    destinations: list[int] = []
    fields: list[int] = []
    local_categories: list[int] = []
    for row, domain_slots in enumerate(categories):
        for slot, ids in enumerate(domain_slots):
            offsets[row, slot] = len(bank)
            bank.extend(ids)
            positions.extend([slot] * len(ids))
            fields.extend([row * capacity + slot] * len(ids))
            local_categories.extend(range(len(ids)))
            destinations.extend((row * length + slot) * width + category
                                for category in range(len(ids)))
    valid = np.zeros(math.prod(shape), dtype=np.bool_)
    valid[destinations] = True
    return FlowCategoryAdapter(mx.array(bank, dtype=mx.int32), mx.array(offsets),
        mx.array(positions, dtype=mx.int32), mx.array(destinations, dtype=mx.int32),
        mx.array(fields, dtype=mx.int32), mx.array(local_categories, dtype=mx.int32),
        mx.array(valid), shape)


def encode_flow_categories(rows: mx.array, categories: FlowCategoryIndices) -> mx.array:
    return prepare_category_adapter(categories, rows.shape[1]).encode(rows)


def unpack_flow_scores(scores: mx.array, categories: tuple[tuple[int, ...], ...], *,
                       slots: int | None = None, count: int | None = None) -> mx.array:
    return prepare_category_adapter((categories,), len(categories), slots=slots,
                                     count=count).unpack(scores)[0]
