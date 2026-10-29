"""Pure NumPy action-layout IDs, masks and bounded capacities."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, TypeAlias

import numpy as np

from encoding.host_field_inputs import HostArray
from game.action_structure import ACTION_SYMBOLS
from game.observation import ProtocolError
from policy.mlx_actions import ROLES
from policy.mlx_crystal import COORDINATE_ROLES, coordinate_value

if TYPE_CHECKING:
    from policy.action_layout import ActionLayout

PAD = '<flow:pad>'
END = '<flow:end>'
UNSELECTED = '<set:unselected>'
SELECTED = '<set:selected>'
SUBMIT = '<set:submit>'
CANCEL = '<set:cancel>'

HostFlowLayoutArrays: TypeAlias = tuple[HostArray, HostArray, HostArray, HostArray,
                                   HostArray, HostArray, HostArray, HostArray]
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
                        padding: int = 0, entity_capacity: int | None = None) -> HostFlowLayoutArrays:
    """Lower strings/grammar to runtime IDs and masks, entirely outside the graph.

    ``entity_capacity`` can align the object axis with a caller's already packed
    scene output. Every index depends on input data, so same-shaped layouts are
    interchangeable arguments to one compiled callable.
    """
    if not layouts or len(references) != len(layouts):
        raise ValueError('Flow layout preparation requires a nonempty matching batch')
    if type(padding) is not int or padding < 0:
        raise ValueError('Flow padding must be nonnegative')
    entities = max(map(len, references))
    if entity_capacity is not None:
        if entity_capacity < entities:
            raise ValueError('Flow entity capacity cannot discard current entities')
        entities = entity_capacity
    entities = flow_capacity(entities + padding)
    slots = flow_capacity(max(len(layout.roles) for layout in layouts) + padding)
    categories = flow_capacity(max(max(map(len, layout.domains)) for layout in layouts))
    coordinate_values = [sorted({value for role, domain in zip(layout.roles, layout.domains,
                                                               strict=True)
                                if role in ('x', 'y') for token in domain
                                if (value := coordinate_value(token, role)) is not None})
                         for layout in layouts]
    coordinates = flow_capacity(max(map(len, coordinate_values)))
    shape = (len(layouts), slots, categories)
    source = np.zeros(shape, dtype=np.int32)
    addition = np.zeros(shape, dtype=np.int32)
    category_valid = np.zeros(shape, dtype=np.bool_)
    role_ids = np.zeros(shape[:2], dtype=np.int32)
    slot_valid = np.zeros(shape[:2], dtype=np.bool_)
    entity_valid = np.zeros((len(layouts), entities), dtype=np.bool_)
    numbers = np.zeros((len(layouts), coordinates), dtype=np.float32)
    ordered = np.ones((len(layouts),), dtype=np.bool_)
    for row, (refs, layout, values) in enumerate(zip(references, layouts, coordinate_values,
                                                   strict=True)):
        if len(set(refs)) != len(refs):
            raise ProtocolError('Flow current entity references must be unique')
        positions = {ref: index for index, ref in enumerate(refs)}
        number_indices = {number: index for index, number in enumerate(values)}
        numbers[row, :len(values)] = values
        entity_valid[row, :len(refs)] = True
        slot_valid[row, :len(layout.roles)] = True
        ordered[row] = not layout.unordered
        for slot, (role, domain) in enumerate(zip(layout.roles, layout.domains, strict=True)):
            role_ids[row, slot] = ROLES.index(role)
            category_valid[row, slot, :len(domain)] = True
            for category, token in enumerate(domain):
                if layout.unordered:
                    if slot == 0:
                        index = OPERATION_OFFSET + ACTION_SYMBOLS.index('select_cards')
                        addition[row, slot, category] = MODE_OFFSET + category
                    else:
                        reference = layout.candidate_references[slot - 1]
                        if reference not in positions:
                            raise ProtocolError('Flow candidate lacks an encoded current entity')
                        index = OBJECT_OFFSET + positions[reference]
                        addition[row, slot, category] = BINARY_OFFSET + category
                elif token in ACTION_SYMBOLS:
                    index = OPERATION_OFFSET + ACTION_SYMBOLS.index(token)
                elif token in (PAD, END):
                    index = SPECIAL_OFFSET + (PAD, END).index(token)
                elif token in positions:
                    index = OBJECT_OFFSET + positions[token]
                else:
                    number = coordinate_value(token, role) if role in COORDINATE_ROLES else None
                    if number is None:
                        raise ProtocolError('Flow candidate lacks an encoded current entity')
                    index = (TOOL_OFFSET + number if role == 'tool' else
                             OBJECT_OFFSET + entities + number_indices[number])
                source[row, slot, category] = index
    return (source, addition, category_valid, role_ids,
            slot_valid, entity_valid, numbers, ordered)

