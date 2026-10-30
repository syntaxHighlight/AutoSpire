"""CPU action-layout lowering and bounded array packing for Flow kernels."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, TypeAlias, cast

import mlx.core as mx

from encoding.mlx_field_inputs import consume_arrays
from game.observation import ProtocolError
from policy.host_flow_inputs import BINARY_OFFSET as BINARY_OFFSET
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
from policy.host_flow_inputs import flow_capacity as flow_capacity
from policy.host_flow_inputs import prepare_flow_layout as prepare_host_flow_layout

if TYPE_CHECKING:
    from policy.mlx_flow import ActionLayout

FlowLayoutArrays: TypeAlias = tuple[mx.array, mx.array, mx.array, mx.array,
                                   mx.array, mx.array, mx.array, mx.array]
# Read bank, allowed categories, role rows, positional rows, contexts,
# score keys, candidate IDs, set-anchor reads, valid slots, valid-slot counts.
FlowConditionArrays: TypeAlias = tuple[mx.array, mx.array, mx.array, mx.array, mx.array,
                                      mx.array, mx.array, mx.array, mx.array, mx.array]

def prepare_flow_layout(references: Sequence[tuple[str, ...]], layouts: Sequence[ActionLayout], *,
                        padding: int = 0, entity_capacity: int | None = None) -> FlowLayoutArrays:
    host = prepare_host_flow_layout(references, layouts, padding=padding,
                                    entity_capacity=entity_capacity)
    return cast(FlowLayoutArrays, consume_arrays(host))


def pack_flow_objects(objects: Sequence[mx.array], capacity: int) -> mx.array:
    """Pad differentiable scene tensors without inspecting their values."""
    if not objects or any(row.ndim != 2 or row.shape[0] > capacity for row in objects):
        raise ValueError('Flow object tensors do not fit their prepared entity capacity')
    return mx.stack([mx.pad(row, [(0, capacity - row.shape[0]), (0, 0)]) for row in objects])


def pack_flow_noise(noisy: Sequence[mx.array], times: Sequence[mx.array],
                    lengths: Sequence[int], capacity: int) -> tuple[mx.array, mx.array]:
    """Pack changing categories/time as explicit compiled runtime arguments."""
    if not noisy or not (len(noisy) == len(times) == len(lengths)):
        raise ValueError('Flow forward requires a nonempty matching batch')
    if any(row.shape != (length,) for row, length in zip(noisy, lengths, strict=True)):
        raise ProtocolError('Flow noise does not match its complete action layout')
    return (mx.stack([mx.pad(row, [(0, capacity - row.shape[0])]) for row in noisy]),
            mx.stack(list(times)))
