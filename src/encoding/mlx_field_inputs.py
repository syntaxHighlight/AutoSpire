"""CPU field preparation and a fixed, bucketed MLX array-only input tree."""

from collections.abc import Sequence
from typing import TypeAlias

import mlx.core as mx
import numpy as np

from encoding.arrays import ArrayDecimal, ArrayNumber, ArraySceneInput
from encoding.vocabulary import LAYOUTS, Vocabulary
from game.observation import ProtocolError

# categories, numbers, availability, Act value/status, destination row, valid row.
FieldGroupInputs: TypeAlias = tuple[mx.array, mx.array, mx.array, mx.array, mx.array,
                                  mx.array, mx.array]
FieldArrayInputs: TypeAlias = tuple[tuple[FieldGroupInputs, ...], mx.array]


def capacity(count: int) -> int:
    """Capacity, rather than the exact entity/edge count, defines a graph shape."""
    return 1 << (max(1, count) - 1).bit_length()


def row_capacity(count: int) -> int:
    """Keep masked empty/singleton rows in the same vector primitive family."""
    return max(2, capacity(count))


def prepare_fields_many(scenes: Sequence[ArraySceneInput], vocabulary: Vocabulary,
                        *, entity_capacity: int | None = None) -> FieldArrayInputs:
    offsets: list[int] = []
    count = 0
    for scene in scenes:
        if scene.vocabulary_fingerprint != vocabulary.fingerprint():
            raise ProtocolError('array vocabulary does not match MLX fields')
        declared = [int(location) for group in scene.groups.values() for location in group.locations]
        if sorted(declared) != list(range(len(scene.references))):
            raise ProtocolError('entity field groups do not partition references')
        offsets.append(count)
        count += len(scene.references)
    size = capacity(count) if entity_capacity is None else entity_capacity
    if size < count:
        raise ValueError('entity capacity is smaller than the field input')
    groups: list[FieldGroupInputs] = []
    for kind, layout in LAYOUTS.items():
        selected = [(index, scene.groups[kind]) for index, scene in enumerate(scenes)
                    if kind in scene.groups]
        rows = sum(len(group.locations) for _, group in selected)
        padded = row_capacity(rows)
        categories = np.zeros((padded, len(layout.categories)), dtype=np.int32)
        values = np.zeros((padded, len(layout.numbers)), dtype=np.float32)
        statuses = np.zeros_like(values, dtype=np.int32)
        act_values = np.zeros(padded, dtype=np.float32)
        act_statuses = np.zeros(padded, dtype=np.int32)
        locations = np.full(padded, size, dtype=np.int32)
        valid = np.arange(padded) < rows
        offset = 0
        for scene_index, group in selected:
            stop = offset + len(group.locations)
            categories[offset:stop] = group.categories
            locations[offset:stop] = group.locations + offsets[scene_index]
            for column, field in enumerate(layout.numbers):
                number = group.numbers[field]
                statuses[offset:stop, column] = number.status
                if isinstance(number, ArrayDecimal):
                    # Round the complete exact decimal once, as float(Decimal)
                    # does at the observation boundary.
                    values[offset:stop, column] = np.array([
                        float(f'{"-" if sign == 0 else ""}{int(high) * 10**15 + int(low)}e-{int(scale)}')
                        for (low, high), sign, scale in zip(number.coefficient, number.sign,
                                                          number.scale, strict=True)
                    ], dtype=np.float64)
                else:
                    values[offset:stop, column] = number.values.astype(np.float64)
            if kind == 'map_node':
                context = scenes[scene_index].groups.get('context')
                if context is None or len(context.locations) != 1:
                    raise ProtocolError('map coordinates require one current Act context')
                act = context.numbers['act']
                if not isinstance(act, ArrayNumber):
                    raise ProtocolError('map Act must be an integer')
                act_values[offset:stop] = act.values[0]
                act_statuses[offset:stop] = act.status[0]
            offset = stop
        groups.append((mx.array(categories), mx.array(values), mx.array(statuses),
                       mx.array(act_values), mx.array(act_statuses), mx.array(locations),
                       mx.array(valid)))
    return tuple(groups), mx.array(np.arange(size + 1) < count)
