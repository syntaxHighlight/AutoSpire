"""CPU lowering for complete actions, packed histories and Flow supervision.

The tuples in this module contain only arrays. Public references, layouts and
trajectory boundaries are resolved here, before differentiation or compilation.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeAlias

import mlx.core as mx
import numpy as np

from game.action_structure import ACTION_SYMBOLS
from game.observation import ProtocolError
from policy.mlx_actions import ROLES
from policy.mlx_crystal import COORDINATE_ROLES
from policy.mlx_flow import ActionLayout, FlowNoise
from policy.mlx_flow_inputs import FlowLayoutArrays, flow_capacity, prepare_flow_layout

ActionArrayInputs: TypeAlias = tuple[mx.array, mx.array, mx.array, mx.array, mx.array,
                                    mx.array, mx.array, mx.array, mx.array, mx.array]
HistoryArrayInputs: TypeAlias = tuple[mx.array, mx.array, mx.array, mx.array, mx.array,
                                     mx.array]
FlowGroupInputs: TypeAlias = tuple[mx.array, mx.array, FlowLayoutArrays, mx.array,
                                  mx.array, mx.array, mx.array, mx.array]


def prepare_action_inputs(actions: Sequence[tuple[str, ...] | None],
                          references: Sequence[tuple[str, ...]], layouts: Sequence[ActionLayout],
                          object_offsets: Sequence[int], *, capacity: int | None = None
                          ) -> ActionArrayInputs:
    """Resolve each component's source and role, preserving set/order semantics."""
    if not (len(actions) == len(references) == len(layouts) == len(object_offsets)):
        raise ValueError('complete action input batch size mismatch')
    size = flow_capacity(len(actions)) if capacity is None else capacity
    kinds: list[int] = []
    sources: list[int] = []
    roles: list[int] = []
    numbers: list[float] = []
    orders: list[int] = []
    owners: list[int] = []
    inverse_lengths = np.zeros(size, dtype=np.float32)
    counts = np.zeros(size, dtype=np.float32)
    action_valid = np.zeros(size, dtype=np.bool_)
    for row, (action, refs, layout, offset) in enumerate(zip(
        actions, references, layouts, object_offsets, strict=True,
    )):
        if action is None:
            continue
        semantic = layout.semantics(action)
        values: list[tuple[int, int, str, float]] = [
            (0, ACTION_SYMBOLS.index(semantic.operation), 'operation', 0.)]
        for ref, role in zip(semantic.references, semantic.roles, strict=True):
            try:
                index = refs.index(ref)
            except ValueError as error:
                raise ProtocolError('historical action reference lacks its original entity') from error
            values.append((1, offset + index, role, 0.))
        if (layout.crystal is not None and action[0] == 'choose_option'
                and len(action) > 1 and action[1] in layout.crystal.clicks):
            tool, x, y = layout.crystal.clicks[action[1]]
            values.extend(((2, tool, COORDINATE_ROLES[0], 0.),
                           (3, 0, COORDINATE_ROLES[1], float(x)),
                           (3, 0, COORDINATE_ROLES[2], float(y))))
        if semantic.unordered:
            values.append((4, int(semantic.cancelled), 'selection_mode', 0.))
        elif semantic.operation == 'select_cards':
            values.append((0, ACTION_SYMBOLS.index('finish'), 'stop', 0.))
        ordered = semantic.operation == 'select_cards' and not semantic.unordered
        for position, (kind, source, role, number) in enumerate(values):
            kinds.append(kind)
            sources.append(source)
            roles.append(ROLES.index(role))
            numbers.append(number)
            orders.append(position if ordered else -1)
            owners.append(row)
        inverse_lengths[row] = 1. / len(values)
        counts[row] = len(semantic.references)
        action_valid[row] = True
    components = flow_capacity(len(kinds))

    def padded(values: Sequence[int] | Sequence[float], dtype: np.dtype,
               fill: int = 0) -> mx.array:
        array = np.full(components, fill, dtype=dtype)
        array[:len(values)] = values
        return mx.array(array)

    return (padded(kinds, np.dtype(np.int32)), padded(sources, np.dtype(np.int32)),
            padded(roles, np.dtype(np.int32)), padded(numbers, np.dtype(np.float32)),
            padded(orders, np.dtype(np.int32), -1), padded(owners, np.dtype(np.int32)),
            mx.array(np.arange(components) < len(kinds)), mx.array(inverse_lengths),
            mx.array(counts), mx.array(action_valid))


@dataclass(frozen=True)
class PreparedFlowGroup:
    inputs: FlowGroupInputs
    indices: tuple[int, ...]
    shapes: tuple[tuple[int, int], ...]


def prepare_flow_groups(references: Sequence[tuple[str, ...]], layouts: Sequence[ActionLayout],
                        object_offsets: Sequence[int], object_sentinel: int,
                        noises: Sequence[FlowNoise]) -> tuple[PreparedFlowGroup, ...]:
    """Bound bucket work and lower labels/noise without closing over examples."""
    if not (len(references) == len(layouts) == len(object_offsets) == len(noises)):
        raise ValueError('Flow array supervision batch size mismatch')
    buckets: dict[tuple[int, int, int], list[int]] = {}
    for index, (refs, layout) in enumerate(zip(references, layouts, strict=True)):
        shape = (flow_capacity(len(layout.roles)), flow_capacity(max(map(len, layout.domains))),
                 flow_capacity(len(refs)))
        buckets.setdefault(shape, []).append(index)
    result = []
    for (slots, categories, entities), indices in sorted(buckets.items()):
        limit = max(1, min(32, 8192 // (slots * categories),
                           262144 // (slots * (slots + entities + 1))))
        # Full groups and the final power-of-two group have bounded structures.
        limit = 1 << (limit.bit_length() - 1)
        for start in range(0, len(indices), limit):
            group = indices[start:start + limit]
            batch = flow_capacity(len(group))
            padded_indices = [*group, *([group[0]] * (batch - len(group)))]
            inputs = prepare_flow_layout([references[index] for index in padded_indices],
                                         [layouts[index] for index in padded_indices],
                                         entity_capacity=entities)
            object_indices = np.full((batch, entities), object_sentinel, dtype=np.int32)
            weights = np.zeros((batch, slots), dtype=np.float32)
            noisy, targets, times = [], [], []
            for row, index in enumerate(padded_indices):
                layout, noise = layouts[index], noises[index]
                if noise.target.shape != (len(layout.roles),):
                    raise ProtocolError('Flow target does not match its complete action layout')
                object_indices[row, :len(references[index])] = np.arange(
                    object_offsets[index], object_offsets[index] + len(references[index]))
                noisy.append(mx.pad(noise.categories, [(0, slots - len(layout.roles))]))
                targets.append(mx.pad(noise.target, [(0, slots - len(layout.roles))]))
                times.append(noise.time)
                if row < len(group):
                    if layout.unordered:
                        mode = int(len(layout.domains[0]) > 1)
                        weights[row, 1 - mode:len(layout.roles)] = 1. / max(
                            1, len(layout.candidate_references) + mode)
                    else:
                        weights[row, :len(layout.roles)] = 1. / len(layout.roles)
            result.append(PreparedFlowGroup((mx.array(padded_indices), mx.array(object_indices),
                inputs, mx.stack(noisy), mx.stack(times), mx.stack(targets), mx.array(weights),
                mx.array(np.arange(batch) < len(group))),
                tuple(group), tuple((len(layouts[index].roles), max(map(len, layouts[index].domains)))
                                    for index in group)))
    return tuple(result)
