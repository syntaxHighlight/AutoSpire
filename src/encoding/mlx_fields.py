"""Shallow observable field encoding with shared identity and numeric meaning."""

import math
from collections.abc import Sequence
from decimal import Decimal

import mlx.core as mx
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

    def __call__(self, entities: Sequence[Entity]) -> mx.array:
        if not entities:
            return mx.zeros((0, self.dimension))
        groups: dict[str, list[int]] = {}
        for index, entity in enumerate(entities):
            layout = LAYOUTS.get(entity.entity_type)
            if layout is None:
                raise ProtocolError(f'unknown entity type: {entity.entity_type}')
            if set(entity.categories) != set(layout.categories) or set(entity.numbers) != set(
                    layout.numbers):
                raise ProtocolError('entity fields do not match layout')
            groups.setdefault(entity.entity_type, []).append(index)
        rows: list[mx.array] = []
        locations: list[int] = []
        for kind, indices in groups.items():
            selected = [entities[index] for index in indices]
            layout = LAYOUTS[kind]
            parts: list[mx.array] = []
            for field in layout.categories:
                key = f'{kind}:{field}'
                vocabulary = self._vocabulary.category_indices.get(key, {})
                if any(entity.categories[field] not in vocabulary for entity in selected):
                    raise ProtocolError(f'unknown category in {key}')
                ids = mx.array([vocabulary[entity.categories[field]] for entity in selected])
                embedding = self.identity if key in IDENTITY_FIELDS else self.categories[key]
                parts.append(embedding(ids))
            raw = [[_number(entity.numbers[field], field) for field in layout.numbers]
                   for entity in selected]
            if layout.numbers:
                statuses = mx.array([[int(entity.numbers[field].status) for field in layout.numbers]
                                     for entity in selected])
                values = mx.array(raw, dtype=mx.float32)
                parts.append(self.numbers(values, statuses).reshape(len(selected), -1))
            for numerator, denominator in RATIO_FIELDS.get(kind, ()):
                ratios = []
                for entity in selected:
                    num, den = entity.numbers[numerator], entity.numbers[denominator]
                    valid = (num.status == den.status == Availability.KNOWN
                             and den.value is not None and den.value > 0)
                    ratio = float(num.value) / float(den.value) if (
                        valid and num.value is not None and den.value is not None) else 0.0
                    ratios.append((max(-4.0, min(4.0, ratio)), float(valid)))
                parts.append(mx.array(ratios))
            encoded = self.projections[kind](mx.concatenate(parts, axis=-1))
            if kind == 'map_node':
                contexts = groups.get('context', [])
                if len(contexts) != 1:
                    raise ProtocolError('map coordinates require one current Act context')
                act = entities[contexts[0]].numbers['act']
                value = _number(act, 'act')
                if not math.isfinite(value):
                    raise ProtocolError('nonfinite map Act')
                act_vector = self.numbers(mx.array([value]), mx.array([int(act.status)]))
                encoded = encoded + self.map_act_projection(act_vector)
            rows.append(encoded)
            locations.extend(indices)
        inverse = [0] * len(entities)
        for grouped, original in enumerate(locations):
            inverse[original] = grouped
        return mx.concatenate(rows, axis=0)[mx.array(inverse)]
