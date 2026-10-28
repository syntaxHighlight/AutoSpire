"""Shallow observable field encoding with shared identity and numeric meaning."""

from collections.abc import Sequence
from decimal import Decimal
from typing import TYPE_CHECKING

import mlx.core as mx
import numpy as np
from mlx.nn.layers.base import Module
from mlx.nn.layers.embedding import Embedding
from mlx.nn.layers.linear import Linear

from encoding.vocabulary import IDENTITY_FIELDS, LAYOUTS, RATIO_FIELDS, Vocabulary
from game.number_schema import (
    SCALAR_BUCKET_BOUNDARIES,
    SHARED_NUMBER_SCALE,
    decimal_components,
)
from game.observation import Entity, Number, ProtocolError
from game.wire import Availability

if TYPE_CHECKING:
    from encoding.arrays import ArraySceneInput


def _number(number: Number, field: str) -> float:
    if not isinstance(number.status, Availability):
        raise ProtocolError('invalid numeric availability')
    if field == 'ascension' and number.status != Availability.KNOWN:
        raise ProtocolError('ascension must be known')
    if number.status != Availability.KNOWN:
        if number.value is not None:
            raise ProtocolError('unavailable field carries a value')
        return 0.0
    value = number.value
    if field == 'amount':
        if type(value) not in (int, Decimal):
            raise ProtocolError('amount must be an exact decimal')
        assert isinstance(value, (int, Decimal))
        decimal_components(value)
    elif type(value) is not int or not -(2**31) <= value < 2**31:
        raise ProtocolError('integer outside source range')
    assert isinstance(value, (int, Decimal))
    if field == 'ascension' and not 0 <= value <= 10:
        raise ProtocolError('ascension outside exact embedding range')
    return float(value)


class SharedNumberEmbedding(Module):
    """Availability, magnitude buckets and bounded multiscale features."""

    def __init__(self, dimension: int) -> None:
        # MLX 0.32.4 leaves Module.__init__ unannotated.
        super().__init__()  # type: ignore[no-untyped-call]
        self.status = Embedding(3, 4)
        self.buckets = Embedding(len(SCALAR_BUCKET_BOUNDARIES) + 1, 8)
        self.projection = Linear(15, dimension)

    def __call__(self, values: mx.array, statuses: mx.array) -> mx.array:
        known = statuses == int(Availability.KNOWN)
        magnitude = mx.where(known, values / SHARED_NUMBER_SCALE, 0.0)
        # Left insertion matches the original scalar bucket contract.
        boundaries = mx.array(SCALAR_BUCKET_BOUNDARIES, dtype=mx.float32)
        indices = mx.sum(magnitude[..., None] > boundaries, axis=-1).astype(mx.int32)
        features = mx.stack([mx.clip(magnitude * 16, -4, 4),
                             mx.clip(magnitude, -4, 4),
                             mx.sign(magnitude) * mx.log1p(mx.abs(magnitude)) / 4], axis=-1)
        inputs = mx.concatenate([self.status(statuses),
                                 self.buckets(indices) * known[..., None], features], axis=-1)
        return self.projection(inputs)


class EntityFieldEncoder(Module):
    """Encode every declared field without using observation-local references.

    Call with the entities of one scene. Attachment and relation aggregation are
    owned by Scene, which receives these rows in exactly the input order.
    """

    def __init__(self, vocabulary: Vocabulary, dimension: int = 192) -> None:
        # MLX 0.32.4 leaves Module.__init__ unannotated.
        super().__init__()  # type: ignore[no-untyped-call]
        if type(dimension) is not int or dimension < 1:
            raise ProtocolError('positive entity width required')
        self.dimension = dimension
        self._vocabulary = vocabulary
        self.identity = Embedding(max(1, len(vocabulary.identities)), 8)
        self.categories = {
            f'{kind}:{field}': Embedding(
                max(1, len(vocabulary.categories.get(f'{kind}:{field}', ()))), 8)
            for kind, layout in LAYOUTS.items() for field in layout.categories
            if f'{kind}:{field}' not in IDENTITY_FIELDS
        }
        self.numbers = SharedNumberEmbedding(8)
        self.projections = {
            kind: Linear(8 * (len(layout.categories) + len(layout.numbers))
                            + 2 * len(RATIO_FIELDS.get(kind, ())), dimension)
            for kind, layout in LAYOUTS.items()
        }
        self.map_act_projection = Linear(8, dimension, bias=False)

    def _encode_group(self, kind: str, categories: mx.array, values: mx.array,
                      statuses: mx.array, act: tuple[mx.array, mx.array] | None) -> mx.array:
        layout = LAYOUTS[kind]
        parts: list[mx.array] = []
        for index, field in enumerate(layout.categories):
            key = f'{kind}:{field}'
            embedding = self.identity if key in IDENTITY_FIELDS else self.categories[key]
            parts.append(embedding(categories[:, index]))
        if layout.numbers:
            parts.append(self.numbers(values, statuses).reshape(values.shape[0], -1))
        for numerator, denominator in RATIO_FIELDS.get(kind, ()):
            ni, di = layout.numbers.index(numerator), layout.numbers.index(denominator)
            valid = (statuses[:, ni] == int(Availability.KNOWN)) & (
                statuses[:, di] == int(Availability.KNOWN)) & (values[:, di] > 0)
            ratio = mx.where(valid, values[:, ni] / mx.maximum(values[:, di], 1), 0)
            parts.append(mx.stack([mx.clip(ratio, -4, 4), valid.astype(mx.float32)], axis=-1))
        encoded = self.projections[kind](mx.concatenate(parts, axis=-1))
        if kind == 'map_node':
            if act is None:
                raise ProtocolError('map coordinates require one current Act context')
            encoded = encoded + self.map_act_projection(self.numbers(*act))
        return encoded

    @staticmethod
    def _restore(rows: list[mx.array], locations: list[int], count: int,
                 dimension: int) -> mx.array:
        if not rows:
            return mx.zeros((0, dimension))
        if sorted(locations) != list(range(count)):
            raise ProtocolError('entity field groups do not partition references')
        inverse = [0] * count
        for grouped, original in enumerate(locations):
            inverse[original] = grouped
        return mx.concatenate(rows, axis=0)[mx.array(inverse)]

    def __call__(self, entities: Sequence[Entity]) -> mx.array:
        groups: dict[str, list[int]] = {}
        for index, entity in enumerate(entities):
            layout = LAYOUTS.get(entity.entity_type)
            if layout is None:
                raise ProtocolError(f'unknown entity type: {entity.entity_type}')
            if set(entity.categories) != set(layout.categories) or set(entity.numbers) != set(
                    layout.numbers):
                raise ProtocolError('entity fields do not match layout')
            groups.setdefault(entity.entity_type, []).append(index)
        act = None
        contexts = groups.get('context', [])
        if len(contexts) == 1:
            number = entities[contexts[0]].numbers['act']
            act = (mx.array([_number(number, 'act')]), mx.array([int(number.status)]))
        rows: list[mx.array] = []
        locations: list[int] = []
        for kind, indices in groups.items():
            selected = [entities[index] for index in indices]
            layout = LAYOUTS[kind]
            categories: list[list[int]] = []
            for entity in selected:
                ids = []
                for field in layout.categories:
                    key = f'{kind}:{field}'
                    vocabulary = self._vocabulary.category_indices.get(key, {})
                    if entity.categories[field] not in vocabulary:
                        raise ProtocolError(f'unknown category in {key}')
                    ids.append(vocabulary[entity.categories[field]])
                categories.append(ids)
            values = [[_number(entity.numbers[field], field) for field in layout.numbers]
                      for entity in selected]
            statuses = [[int(entity.numbers[field].status) for field in layout.numbers]
                        for entity in selected]
            rows.append(self._encode_group(
                kind, mx.array(categories, dtype=mx.int32), mx.array(values, dtype=mx.float32),
                mx.array(statuses, dtype=mx.int32), act))
            locations.extend(indices)
        return self._restore(rows, locations, len(entities), self.dimension)

    def encode_arrays(self, scene: 'ArraySceneInput') -> mx.array:
        """Read validated archive arrays directly, without rebuilding entity trees.

        Exact CPU transport arrays are converted at this boundary; no foreign
        autodiff graph enters encoding.
        """
        return self.encode_arrays_many([scene])[0]

    def encode_arrays_many(self, scenes: Sequence['ArraySceneInput']) -> tuple[mx.array, ...]:
        """Batch each typed field across scenes, preserving every original row and Act."""
        from encoding.arrays import ArrayDecimal, ArrayGroup, ArrayNumber

        offsets: list[int] = []
        count = 0
        for scene in scenes:
            if scene.vocabulary_fingerprint != self._vocabulary.fingerprint():
                raise ProtocolError('array vocabulary does not match MLX fields')
            offsets.append(count)
            count += len(scene.references)
        groups: dict[str, list[tuple[int, ArrayGroup]]] = {}
        for index, scene in enumerate(scenes):
            for kind, group in scene.groups.items():
                groups.setdefault(kind, []).append((index, group))
        rows: list[mx.array] = []
        locations: list[int] = []
        for kind, selected in groups.items():
            layout = LAYOUTS[kind]
            categories = np.concatenate([group.categories for _, group in selected]).astype(np.int32)
            values, statuses = [], []
            for field in layout.numbers:
                field_values, field_statuses = [], []
                for _, group in selected:
                    number = group.numbers[field]
                    field_statuses.append(np.asarray(number.status))
                    if isinstance(number, ArrayDecimal):
                        # Match float(Decimal) before the single float32 rounding;
                        # separate limb arithmetic can cross a rounding midpoint.
                        field_values.append(np.array([
                            float(f'{"-" if sign == 0 else ""}{int(high) * 10**15 + int(low)}e-{int(scale)}')
                            for (low, high), sign, scale in zip(number.coefficient, number.sign,
                                                              number.scale, strict=True)
                        ], dtype=np.float64))
                    else:
                        field_values.append(np.asarray(number.values).astype(np.float64))
                values.append(np.concatenate(field_values))
                statuses.append(np.concatenate(field_statuses))
            size = len(categories)
            act = None
            if kind == 'map_node':
                act_values, act_statuses = [], []
                for index, group in selected:
                    context = scenes[index].groups.get('context')
                    if context is None or len(context.locations) != 1:
                        raise ProtocolError('map coordinates require one current Act context')
                    number = context.numbers['act']
                    if not isinstance(number, ArrayNumber):
                        raise ProtocolError('map Act must be an integer')
                    act_values.extend([int(number.values[0])] * len(group.locations))
                    act_statuses.extend([int(number.status[0])] * len(group.locations))
                act = mx.array(act_values, dtype=mx.float32), mx.array(act_statuses, dtype=mx.int32)
            rows.append(self._encode_group(kind, mx.array(categories),
                mx.array(np.stack(values, axis=-1).astype(np.float32)) if values else mx.zeros((size, 0)),
                mx.array(np.stack(statuses, axis=-1).astype(np.int32)) if statuses else
                mx.zeros((size, 0), dtype=mx.int32), act))
            locations.extend(offsets[index] + int(location) for index, group in selected
                             for location in group.locations)
        restored = self._restore(rows, locations, count, self.dimension)
        return tuple(restored[offset:offset + len(scene.references)]
                     for offset, scene in zip(offsets, scenes, strict=True))
