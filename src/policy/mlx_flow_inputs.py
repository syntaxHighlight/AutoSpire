"""CPU action-layout lowering and bounded array packing for Flow kernels."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, TypeAlias, cast

import mlx.core as mx

from encoding.mlx_field_inputs import consume_arrays
from game.action_structure import ACTION_SYMBOLS
from game.observation import ProtocolError
from policy.host_flow_inputs import prepare_flow_layout as prepare_host_flow_layout

if TYPE_CHECKING:
    from policy.mlx_flow import ActionLayout

PAD = '<flow:pad>'
END = '<flow:end>'
UNSELECTED = '<set:unselected>'
SELECTED = '<set:selected>'
SUBMIT = '<set:submit>'
CANCEL = '<set:cancel>'

FlowLayoutArrays: TypeAlias = tuple[mx.array, mx.array, mx.array, mx.array,
                                   mx.array, mx.array, mx.array, mx.array]
FlowConditionArrays: TypeAlias = tuple[mx.array, mx.array, mx.array, mx.array, mx.array,
                                      mx.array, mx.array, mx.array, mx.array, mx.array]

# These capacities form a finite shape vocabulary. Values are masked, never
# truncated; oversized public layouts fail before entering a compiled graph.
FLOW_CAPACITIES = tuple(1 << power for power in range(17))

# The bank is zero, operations, specials, binary states, selection modes, tools,
# projected entities, and numeric coordinate embeddings, in that order.
OPERATION_OFFSET = 1
SPECIAL_OFFSET = OPERATION_OFFSET + len(ACTION_SYMBOLS)
BINARY_OFFSET = SPECIAL_OFFSET + 2
MODE_OFFSET = BINARY_OFFSET + 2
TOOL_OFFSET = MODE_OFFSET + 2
OBJECT_OFFSET = TOOL_OFFSET + 2


def flow_capacity(count: int) -> int:
    """Select a bounded power-of-two capacity without losing a real element."""
    if type(count) is not int or count < 0:
        raise ValueError('Flow capacity requires a nonnegative integer')
    for capacity in FLOW_CAPACITIES:
        if count <= capacity:
            return capacity
    raise ProtocolError(f'Flow layout exceeds supported capacity {FLOW_CAPACITIES[-1]}')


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
