"""Pure NumPy compact candidates, shared token IDs and packed legality."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, TypeAlias

import numpy as np

from encoding.host_field_inputs import HostArray
from game.action_structure import ACTION_SYMBOLS
from game.observation import ProtocolError
from policy.mlx_actions import ROLES
from policy.mlx_crystal import coordinate_value

if TYPE_CHECKING:
    from policy.action_layout import ActionLayout

NULL = '<flow:null>'
MASK = -1
PAD = '<flow:pad>'
END = '<flow:end>'
UNSELECTED = '<set:unselected>'
SELECTED = '<set:selected>'
SUBMIT = '<set:submit>'
CANCEL = '<set:cancel>'

# Compact Scene sources, sorted scene owners, packed candidate/slot legality,
# roles, slots, compact validity, anchors, ordered rows, anchor validity,
# pointer sources and pointer validity (unordered instances have no pointer rows).
HostFlowLayoutArrays: TypeAlias = tuple[HostArray, HostArray, HostArray, HostArray, HostArray,
                                       HostArray, HostArray, HostArray, HostArray, HostArray, HostArray]
FlowCategoryIndices: TypeAlias = tuple[tuple[tuple[int, ...], ...], ...]
FLOW_CAPACITIES = tuple(1 << power for power in range(17))
OPERATION_OFFSET = 0
TOOL_OFFSET = len(ACTION_SYMBOLS)
COORDINATE_OFFSET = TOOL_OFFSET + 2
SPECIAL_OFFSET = COORDINATE_OFFSET + 11
MODE_OFFSET = SPECIAL_OFFSET + 3
OBJECT_OFFSET = MODE_OFFSET + 2


def flow_capacity(count: int) -> int:
    """Select a bounded power-of-two capacity without losing a real element."""
    if type(count) is not int or count < 0:
        raise ValueError('Flow capacity requires a nonnegative integer')
    for capacity in FLOW_CAPACITIES:
        if count <= capacity:
            return capacity
    raise ProtocolError(f'Flow layout exceeds supported capacity {FLOW_CAPACITIES[-1]}')


def compact_flow_references(references: tuple[str, ...], layout: ActionLayout) -> tuple[str, ...]:
    """Select every legal instance, independently of any demonstration target."""
    if len(set(references)) != len(references):
        raise ProtocolError('Flow current entity references must be unique')
    available = set(references)
    required = set(layout.candidate_references) if layout.unordered else {
        token for domain in layout.domains for token in domain if token in available}
    # The source Scene order gives a deterministic identity-preserving mapping.
    return tuple(ref for ref in references if ref in required)



def flow_groups(references: Sequence[tuple[str, ...]], layouts: Sequence[ActionLayout]
                ) -> tuple[tuple[int, ...], ...]:
    """Bound total candidate work as well as slots; oversized scenes run alone."""
    buckets: dict[int, list[int]] = {}
    counts = []
    for index, (refs, layout) in enumerate(zip(references, layouts, strict=True)):
        buckets.setdefault(flow_capacity(len(layout.roles)), []).append(index)
        counts.append(len(compact_flow_references(refs, layout)))
    groups = []
    for slots, indices in sorted(buckets.items()):
        limit = max(1, min(32, 262144 // (slots * (slots + 1))))
        offset = 0
        while offset < len(indices):
            group = [indices[offset]]
            total = counts[group[0]]
            offset += 1
            while (offset < len(indices) and len(group) < limit
                   and total + counts[indices[offset]] <= 8192):
                total += counts[indices[offset]]
                group.append(indices[offset])
                offset += 1
            groups.append(tuple(group))
    return tuple(groups)

def _fixed_id(token: str, role: str) -> int:
    if token in ACTION_SYMBOLS:
        return OPERATION_OFFSET + ACTION_SYMBOLS.index(token)
    if token in (NULL, PAD, END, SUBMIT, CANCEL):
        return SPECIAL_OFFSET + (NULL, PAD, END, SUBMIT, CANCEL).index(token)
    coordinate_role = 'tool' if role == 'operation' else role
    number = (coordinate_value(token, coordinate_role)
              if coordinate_role in ('tool', 'x', 'y') else None)
    if number is None:
        raise ProtocolError('Flow candidate lacks an encoded current entity')
    return TOOL_OFFSET + number if coordinate_role == 'tool' else COORDINATE_OFFSET + number


def flow_category_indices(references: Sequence[tuple[str, ...]], layouts: Sequence[ActionLayout],
                          dynamic_capacity: int) -> FlowCategoryIndices:
    """Local grammar adapters stay CPU metadata, outside compiled numerical inputs."""
    batch = len(layouts)
    dynamic_start = batch * OBJECT_OFFSET
    binary_start = dynamic_start + dynamic_capacity
    offset = 0
    result = []
    for row, (refs, layout) in enumerate(zip(references, layouts, strict=True)):
        compact = compact_flow_references(refs, layout)
        positions = ({} if layout.unordered else
                     {ref: dynamic_start + offset + index for index, ref in enumerate(compact)})
        slots: list[tuple[int, ...]] = []
        for slot, (role, domain) in enumerate(zip(layout.roles, layout.domains, strict=True)):
            if layout.unordered and slot > 0:
                slots.append((binary_start + 2 * row, binary_start + 2 * row + 1))
            else:
                slots.append(tuple(positions[token] if token in positions else
                                   row * OBJECT_OFFSET + _fixed_id(token, role) for token in domain))
        result.append(tuple(slots))
        offset += 0 if layout.unordered else len(compact)
    return tuple(result)


def prepare_flow_layout(references: Sequence[tuple[str, ...]], layouts: Sequence[ActionLayout], *,
                        padding: int = 0) -> HostFlowLayoutArrays:
    """Resolve legality once; only total candidates and slot/scene capacities shape kernels."""
    if not layouts or len(references) != len(layouts):
        raise ValueError('Flow layout preparation requires a nonempty matching batch')
    if type(padding) is not int or padding < 0:
        raise ValueError('Flow padding must be nonnegative')
    compact = [compact_flow_references(refs, layout)
               for refs, layout in zip(references, layouts, strict=True)]
    count = sum(map(len, compact))
    entities = flow_capacity(count + padding)
    batch = len(layouts)
    slots = flow_capacity(max(len(layout.roles) for layout in layouts) + padding)
    source = np.zeros(entities, dtype=np.int32)
    owners = np.zeros(entities, dtype=np.int32)
    entity_valid = np.arange(entities) < count
    pointers = flow_capacity(sum(len(refs) for refs, layout in zip(compact, layouts, strict=True)
                                 if not layout.unordered) + padding)
    pointer_source = np.full(pointers, entities - 1, dtype=np.int32)
    pointer_valid = np.zeros(pointers, dtype=np.bool_)
    valid = np.zeros((batch * (OBJECT_OFFSET + 2) + pointers, slots), dtype=np.bool_)
    role_ids = np.zeros((batch, slots), dtype=np.int32)
    slot_valid = np.zeros((batch, slots), dtype=np.bool_)
    anchors = np.zeros((batch, slots), dtype=np.int32)
    anchor_valid = np.zeros((batch, slots), dtype=np.bool_)
    ordered = np.array([not layout.unordered for layout in layouts], dtype=np.bool_)
    categories = flow_category_indices(references, layouts, pointers)
    offset = 0
    pointer_offset = 0
    for row, (refs, chosen, layout, ids) in enumerate(zip(
            references, compact, layouts, categories, strict=True)):
        positions = {ref: index for index, ref in enumerate(refs)}
        chosen_positions = {ref: offset + index for index, ref in enumerate(chosen)}
        candidates = layout.candidate_references if layout.unordered else ()
        source[offset:offset + len(chosen)] = [positions[ref] for ref in chosen]
        owners[offset:offset + len(chosen)] = row
        if not layout.unordered:
            pointer_source[pointer_offset:pointer_offset + len(chosen)] = np.arange(offset, offset + len(chosen))
            pointer_valid[pointer_offset:pointer_offset + len(chosen)] = True
            pointer_offset += len(chosen)
        slot_valid[row, :len(layout.roles)] = True
        for slot, (role, domain_ids) in enumerate(zip(layout.roles, ids, strict=True)):
            role_ids[row, slot] = ROLES.index(role)
            valid[list(domain_ids), slot] = True
            if layout.unordered and slot:
                ref = candidates[slot - 1]
                if ref not in chosen_positions:
                    raise ProtocolError('Flow candidate lacks an encoded current entity')
                anchors[row, slot] = chosen_positions[ref]
                anchor_valid[row, slot] = True
        offset += len(chosen)
    # Padding remains sorted for gather_mm's one-sided sorted_indices contract.
    owners[count:] = batch - 1
    return (source, owners, valid, role_ids, slot_valid, entity_valid, anchors, ordered,
            anchor_valid, pointer_source, pointer_valid)
