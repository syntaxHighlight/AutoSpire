"""Vocabulary-bound IDs, exact raw numbers and scene-local indices.

Preparation never builds tensors or numerical features. Batching packs each
numeric field once across scenes and entity kinds, then restores group views.
"""

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from decimal import Decimal

import torch

from encoding.scene_input import SceneInput
from encoding.tensors import LAYOUTS, SCALES, EntityBatch, EntityGroup, Vocabulary
from game.numbers import DecimalCodec, NumberCodec, PackedDecimal, PackedNumber, decimal_components
from game.observation import Number, ProtocolError
from game.wire import Availability

PREPARED_INPUT_SCHEMA = 'autospire-prepared-scene-input-v2'


def _mapping(value: object, keys: set[str] | None = None) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ProtocolError('invalid prepared object')
    if keys is not None and set(value) != keys:
        raise ProtocolError('invalid prepared object fields')
    return {key: item for key, item in value.items()}


def _list(value: object) -> list[object]:
    if not isinstance(value, (list, tuple)):
        raise ProtocolError('invalid prepared array')
    return list(value)


def _integers(value: object) -> tuple[int, ...]:
    result = []
    for item in _list(value):
        if type(item) is not int:
            raise ProtocolError('invalid prepared integer')
        result.append(item)
    return tuple(result)


def _rows(value: object) -> tuple[tuple[int, ...], ...]:
    return tuple(_integers(row) for row in _list(value))


def _strings(value: object) -> tuple[str, ...]:
    result = []
    for item in _list(value):
        if not isinstance(item, str) or not item:
            raise ProtocolError('invalid prepared reference')
        result.append(item)
    return tuple(result)


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class PreparedNumber:
    status: tuple[Availability, ...]
    values: tuple[int | Decimal | None, ...]

    @classmethod
    def from_numbers(cls, numbers: Sequence[Number], *, field: str) -> 'PreparedNumber':
        for number in numbers:
            value, status = number.value, number.status
            if not isinstance(status, Availability):
                raise ProtocolError('invalid prepared availability')
            if status != Availability.KNOWN:
                if value is not None:
                    raise ProtocolError('unavailable prepared number has value')
            elif field == 'amount':
                if type(value) not in (int, Decimal):
                    raise ProtocolError('prepared decimal input must be exact')
                assert isinstance(value, (int, Decimal))
                try:
                    decimal_components(value)
                except ValueError as error:
                    raise ProtocolError(f'invalid prepared decimal: {error}') from error
            elif type(value) is not int or not -(2**31) <= value < 2**31:
                raise ProtocolError('prepared integer outside exact source range')
            if field == 'ascension' and (
                status != Availability.KNOWN or value is None or not 0 <= value <= 10
            ):
                raise ProtocolError('prepared ascension outside exact embedding range')
        return cls(tuple(number.status for number in numbers),
                   tuple(number.value for number in numbers))

    def to_dict(self) -> dict[str, object]:
        return dict(status=tuple(int(status) for status in self.status),
                    values=tuple(str(value) if isinstance(value, Decimal) else value
                                 for value in self.values),
                    decimal=tuple(isinstance(value, Decimal) for value in self.values))

    @classmethod
    def from_dict(cls, value: object, *, field: str) -> 'PreparedNumber':
        try:
            data = _mapping(value, {'status', 'values', 'decimal'})
            statuses = _integers(data['status'])
            values, flags = _list(data['values']), _list(data['decimal'])
            if len(values) != len(statuses) or len(flags) != len(statuses):
                raise ProtocolError('invalid prepared numeric shape')
            numbers = []
            for status, raw, decimal in zip(statuses, values, flags, strict=True):
                if type(decimal) is not bool:
                    raise ProtocolError('invalid prepared decimal flag')
                parsed: int | Decimal | None
                if decimal:
                    if field != 'amount' or not isinstance(raw, str):
                        raise ProtocolError('invalid prepared decimal value')
                    parsed = Decimal(raw)
                    if str(parsed) != raw:
                        raise ProtocolError('invalid prepared decimal string')
                elif raw is None or type(raw) is int:
                    parsed = raw
                else:
                    raise ProtocolError('invalid prepared raw number')
                numbers.append(Number(parsed, Availability(status)))
            return cls.from_numbers(numbers, field=field)
        except (KeyError, TypeError, ValueError, ArithmeticError) as error:
            raise ProtocolError(f'invalid prepared number: {error}') from error


@dataclass(frozen=True)
class PreparedGroup:
    locations: tuple[int, ...]
    categories: tuple[tuple[int, ...], ...]
    numbers: dict[str, PreparedNumber]

    def to_dict(self) -> dict[str, object]:
        return dict(locations=self.locations, categories=self.categories,
                    numbers={key: value.to_dict() for key, value in self.numbers.items()})

    @classmethod
    def from_dict(cls, kind: str, value: object) -> 'PreparedGroup':
        if kind not in LAYOUTS:
            raise ProtocolError('unknown prepared entity type')
        data = _mapping(value, {'locations', 'categories', 'numbers'})
        result = cls(_integers(data['locations']), _rows(data['categories']),
                     {key: PreparedNumber.from_dict(number, field=key)
                      for key, number in _mapping(data['numbers']).items()})
        layout = LAYOUTS[kind]
        if (not result.locations or len(set(result.locations)) != len(result.locations) or
                tuple(sorted(result.locations)) != result.locations or
                len(result.categories) != len(result.locations) or
                any(len(row) != len(layout.categories) or any(v < 0 for v in row)
                    for row in result.categories) or set(result.numbers) != set(layout.numbers) or
                any(len(number.status) != len(result.locations)
                    for number in result.numbers.values())):
            raise ProtocolError('invalid prepared entity group')
        return result


@dataclass(frozen=True)
class PreparedSceneInput:
    vocabulary_fingerprint: str
    references: tuple[str, ...]
    groups: dict[str, PreparedGroup]
    relations: tuple[tuple[int, ...], ...]
    scene_fingerprint: str
    # Keep only an identity memo for the immutable, validated source. It shares
    # the caller's scene, is never serialized, and avoids JSON hashing in training.
    _scene: SceneInput | None = dataclass_field(default=None, repr=False, compare=False)

    @classmethod
    def from_scene(cls, scene: SceneInput, vocabulary: Vocabulary, *,
                   max_entities: int = 4096) -> 'PreparedSceneInput':
        if scene.protocol != vocabulary.protocol or scene.game_build != vocabulary.game_build:
            raise ProtocolError('batch version mismatch')
        entities = scene.all_entities
        if len(entities) > max_entities:
            raise ProtocolError('entity resource limit exceeded')
        references = tuple(entity.ref for entity in entities)
        if not references or any(not isinstance(ref, str) or not ref for ref in references):
            raise ProtocolError('invalid prepared reference')
        if len(set(references)) != len(references):
            raise ProtocolError('duplicate entity reference')
        rows: dict[str, list[int]] = {}
        for index, entity in enumerate(entities):
            if entity.entity_type not in LAYOUTS:
                raise ProtocolError('unknown entity type')
            rows.setdefault(entity.entity_type, []).append(index)
        groups = {}
        for kind, locations in rows.items():
            layout = LAYOUTS[kind]
            category_rows = []
            for index in locations:
                entity = entities[index]
                if (set(entity.categories) != set(layout.categories) or
                        set(entity.numbers) != set(layout.numbers)):
                    raise ProtocolError('entity fields do not match layout')
                ids = []
                for field in layout.categories:
                    indices = vocabulary.category_indices.get(f'{kind}:{field}', {})
                    if entity.categories[field] not in indices:
                        raise ProtocolError(f'unknown category: {kind}:{field}')
                    ids.append(indices[entity.categories[field]])
                category_rows.append(tuple(ids))
            groups[kind] = PreparedGroup(tuple(locations), tuple(category_rows), {
                field: PreparedNumber.from_numbers(
                    [entities[index].numbers[field] for index in locations], field=field)
                for field in layout.numbers
            })
        indices = {ref: index for index, ref in enumerate(references)}
        relation_ids = {name: index for index, name in enumerate(vocabulary.relations)}
        relations = []
        for edge in scene.relations:
            if edge.source not in indices or edge.target not in indices:
                raise ProtocolError('dangling relation reference')
            if edge.kind not in relation_ids:
                raise ProtocolError('unknown relation')
            relations.append((indices[edge.source], relation_ids[edge.kind], indices[edge.target]))
        return cls(vocabulary.fingerprint(), references, groups, tuple(relations),
                   _digest(scene.to_dict()), scene)

    def _payload(self) -> dict[str, object]:
        return dict(schema=PREPARED_INPUT_SCHEMA, vocabulary_fingerprint=self.vocabulary_fingerprint,
                    references=self.references,
                    groups={kind: group.to_dict() for kind, group in self.groups.items()},
                    relations=self.relations, scene_fingerprint=self.scene_fingerprint)

    def to_dict(self) -> dict[str, object]:
        payload = self._payload()
        return {**payload, 'sha256': _digest(payload)}

    @classmethod
    def from_dict(cls, value: object, *, scene: SceneInput | None = None) -> 'PreparedSceneInput':
        try:
            data = _mapping(value, {'schema', 'vocabulary_fingerprint', 'references',
                                    'groups', 'relations', 'scene_fingerprint', 'sha256'})
            checksum = data.pop('sha256')
            if data.get('schema') != PREPARED_INPUT_SCHEMA or _digest(data) != checksum:
                raise ProtocolError('prepared input schema or content hash mismatch')
            fingerprint, scene_fp = data['vocabulary_fingerprint'], data['scene_fingerprint']
            if any(not isinstance(v, str) or len(v) != 64 or
                   any(c not in '0123456789abcdef' for c in v) for v in (fingerprint, scene_fp)):
                raise ProtocolError('invalid prepared fingerprint')
            assert isinstance(fingerprint, str) and isinstance(scene_fp, str)
            result = cls(fingerprint, _strings(data['references']), {
                kind: PreparedGroup.from_dict(kind, group)
                for kind, group in _mapping(data['groups']).items()
            }, _rows(data['relations']), scene_fp)
            count = len(result.references)
            locations = [i for group in result.groups.values() for i in group.locations]
            if (not count or len(set(result.references)) != count or
                    sorted(locations) != list(range(count)) or
                    any(len(edge) != 3 or not 0 <= edge[0] < count or edge[1] < 0 or
                        not 0 <= edge[2] < count for edge in result.relations)):
                raise ProtocolError('invalid prepared local entity layout')
            if scene is not None:
                result.validate_scene(scene)
                return cls(result.vocabulary_fingerprint, result.references, result.groups,
                           result.relations, result.scene_fingerprint, scene)
            return result
        except (KeyError, TypeError, ValueError, OverflowError) as error:
            raise ProtocolError(f'invalid prepared scene input: {error}') from error

    def validate_scene(self, scene: SceneInput) -> None:
        if scene is self._scene:
            return
        entities = scene.all_entities
        if (_digest(scene.to_dict()) != self.scene_fingerprint or
                self.references != tuple(entity.ref for entity in entities) or
                any(entities[i].entity_type != kind for kind, group in self.groups.items()
                    for i in group.locations)):
            raise ProtocolError('prepared input does not match scene')


def batch_prepared(inputs: Sequence[PreparedSceneInput], vocabulary: Vocabulary, *,
                   max_entities: int = 4096) -> EntityBatch:
    """Pack raw numbers once per field across all scenes and entity kinds."""
    if not inputs:
        raise ProtocolError('empty prepared scene batch')
    fingerprint = vocabulary.fingerprint()
    largest = max(len(item.references) for item in inputs)
    if largest > max_entities:
        raise ProtocolError('entity resource limit exceeded')
    rows: dict[str, list[tuple[int, PreparedGroup]]] = {}
    edges = []
    for b, item in enumerate(inputs):
        if item.vocabulary_fingerprint != fingerprint:
            raise ProtocolError('prepared vocabulary fingerprint mismatch')
        for kind, group in item.groups.items():
            for i, field in enumerate(LAYOUTS[kind].categories):
                key = f'{kind}:{field}'
                valid_ids = set(vocabulary.category_indices.get(key, {}).values())
                if any(row[i] not in valid_ids for row in group.categories):
                    raise ProtocolError('prepared category outside vocabulary')
            rows.setdefault(kind, []).append((b, group))
        for source, relation, target in item.relations:
            if not 0 <= relation < len(vocabulary.relations):
                raise ProtocolError('prepared relation outside vocabulary')
            edges.append((b, source, relation, target))
    # A field has a fixed codec/scale independent of entity kind. Keep its rows
    # contiguous by kind so each EntityGroup can use views of the packed tensors.
    numeric_rows: dict[str, list[tuple[str, PreparedNumber]]] = {}
    for kind, values in rows.items():
        for field in LAYOUTS[kind].numbers:
            numeric_rows.setdefault(field, []).extend(
                (kind, group.numbers[field]) for _, group in values)
    numbers_by_kind: dict[str, dict[str, PackedNumber | PackedDecimal]] = {
        kind: {} for kind in rows
    }
    for field, entries in numeric_rows.items():
        statuses = [status for _, number in entries for status in number.status]
        raw = [value for _, number in entries for value in number.values]
        packed: PackedNumber | PackedDecimal
        if field == 'amount':
            packed = DecimalCodec(SCALES.get(field, 10.0)).pack(raw, statuses)
        else:
            integers: list[int | None] = []
            for value in raw:
                if value is not None and type(value) is not int:
                    raise ProtocolError('non-integer in prepared integer field')
                integers.append(value)
            packed = NumberCodec(SCALES.get(field, 10.0)).pack(integers, statuses)
        offset = 0
        counts: dict[str, int] = {}
        for kind, number in entries:
            counts[kind] = counts.get(kind, 0) + len(number.status)
        for kind, count in counts.items():
            part = slice(offset, offset + count)
            if isinstance(packed, PackedNumber):
                numbers_by_kind[kind][field] = PackedNumber(
                    packed.values[part], packed.status[part], packed.digits[part],
                    packed.sign[part], packed.quantity[part])
            else:
                numbers_by_kind[kind][field] = PackedDecimal(
                    packed.status[part], packed.digits[part], packed.sign[part],
                    packed.scale[part], packed.quantity[part])
            offset += count
    groups = {
        kind: EntityGroup(
            torch.tensor([(b, i) for b, group in values for i in group.locations], dtype=torch.int64),
            torch.tensor([row for _, group in values for row in group.categories], dtype=torch.int64),
            numbers_by_kind[kind],
        ) for kind, values in rows.items()
    }
    mask = torch.arange(largest)[None] < torch.tensor([len(i.references) for i in inputs])[:, None]
    return EntityBatch(groups, mask, torch.tensor(edges, dtype=torch.int64).reshape(-1, 4),
                       tuple(i.references for i in inputs), fingerprint)
