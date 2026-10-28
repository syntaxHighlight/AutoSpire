"""Shallow cached inputs preserve exact source numbers and training behavior."""

import hashlib
import json
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from encoding.prepared import (
    PREPARED_INPUT_SCHEMA,
    PreparedNumber,
    PreparedSceneInput,
)
from encoding.scene_input import SceneInput, SceneInputAdapter
from encoding.vocabulary import Vocabulary
from game.actions import ActionSpace
from game.observation import Number, ObservationAdapter, ProtocolError, Relation
from game.wire import Availability
from policy.trace_input import TraceStep, array_trace_step


def example(name: str) -> TraceStep:
    fixture = json.loads((Path(__file__).parents[1] / f'fixtures/protocol/{name}.json').read_text())
    observation = ObservationAdapter(game_build='24724944', ascension=0).encode(fixture['before'])
    space = ActionSpace.from_response(fixture['before'])
    action = tuple(fixture['action']) if 'action' in fixture else next(iter(space.commands))
    if name == 'card-selection':
        assert space.selection is not None
        action = ('select_cards', *tuple(space.selection.candidates)[:2], 'finish')
    return TraceStep(observation, space, action)


def prepare(step: TraceStep, vocabulary: Vocabulary) -> TraceStep:
    scene = SceneInputAdapter().encode(step.observation)
    packed = PreparedSceneInput.from_scene(scene, vocabulary)
    restored = PreparedSceneInput.from_dict(json.loads(json.dumps(packed.to_dict(), allow_nan=False)),
                                            scene=scene)
    assert restored == packed
    return replace(step, scene=scene, prepared=restored)


def rehash(data: dict[str, object]) -> None:
    data.pop('sha256')
    data['sha256'] = hashlib.sha256(json.dumps(data, sort_keys=True, separators=(',', ':'),
                                             allow_nan=False).encode()).hexdigest()


@pytest.mark.parametrize('decimal', [False, True], ids=['integer', 'decimal'])
@pytest.mark.parametrize('count', [0, 1, 9], ids=['empty', 'single', 'mixed'])
def test_raw_numbers_roundtrip_exact_type_sign_scale_and_status(decimal: bool, count: int) -> None:
    values: list[int | Decimal | None]
    if decimal:
        values = [Decimal('-79228162514264337593543950335'), Decimal('-0E-28'),
                  Decimal('79228162514264337593543950335'), Decimal('1E-28'),
                  Decimal('-1234567890123456789.123456789'), Decimal('1.2300'), 7, None, None]
    else:
        values = [-(2**31), 0, 2**31 - 1, 123, -456, 1, 7, None, None]
    statuses = ([Availability.KNOWN] * 7 +
                [Availability.UNKNOWN, Availability.NOT_APPLICABLE])[:count]
    numbers = [Number(value, status) for value, status in zip(values[:count], statuses, strict=True)]
    field = 'amount' if decimal else 'hp'
    actual = PreparedNumber.from_numbers(numbers, field=field)
    payload = json.loads(json.dumps(actual.to_dict(), allow_nan=False))
    assert set(payload) == {'values', 'status', 'decimal'}
    restored = PreparedNumber.from_dict(payload, field=field)
    assert restored.status == tuple(statuses)
    assert isinstance(restored.values, tuple)
    for before, after in zip(values[:count], restored.values, strict=True):
        assert type(after) is type(before)
        assert after == before
        if isinstance(before, Decimal):
            assert isinstance(after, Decimal)
            assert after.as_tuple() == before.as_tuple()
    numbers.clear()
    assert restored.to_dict() == actual.to_dict()


@pytest.mark.parametrize(('field', 'raw', 'status', 'decimal'), [
    ('hp', True, 0, False), ('hp', 1.0, 0, False), ('hp', '1', 0, False),
    ('hp', None, 0, False), ('hp', 2**31, 0, False), ('hp', -(2**31)-1, 0, False),
    ('hp', '1', 0, True), ('hp', 1, 1, False), ('hp', 0, 2, False),
    ('hp', None, 3, False), ('hp', 1, True, False), ('hp', 1, 0, 0),
    ('ascension', 11, 0, False), ('ascension', -1, 0, False),
    ('ascension', None, 1, False),
    ('amount', 'NaN', 0, True), ('amount', 'Infinity', 0, True),
    ('amount', 'not-decimal', 0, True), ('amount', ' 1.0', 0, True),
    ('amount', '1E-29', 0, True), ('amount', '-0E-29', 0, True),
    ('amount', '1E+29', 0, True), ('amount', str(2**96), 0, True),
    ('amount', 2**96, 0, False), ('amount', 1.5, 0, False),
    ('amount', 1, 0, True), ('amount', '-0', 1, True),
])
def test_invalid_raw_numbers_fail_at_external_boundary(
    field: str, raw: object, status: object, decimal: object,
) -> None:
    with pytest.raises(ProtocolError, match='prepared'):
        PreparedNumber.from_dict(dict(values=[raw], status=[status], decimal=[decimal]), field=field)


@pytest.mark.parametrize('payload', [
    {}, {'values': [], 'status': []},
    {'values': [0], 'status': [], 'decimal': [False]},
    {'values': [0], 'status': [0], 'decimal': []},
    {'values': [0], 'status': [0], 'decimal': [False], 'quantity': []},
    {'values': '0', 'status': [0], 'decimal': [False]},
])
def test_numeric_schema_rejects_missing_extra_and_mismatched_fields(payload: object) -> None:
    with pytest.raises(ProtocolError, match='prepared'):
        PreparedNumber.from_dict(payload, field='hp')


def test_from_scene_never_collates_packs_or_creates_tensors() -> None:
    raw = example('combat-extended')
    vocabulary = Vocabulary.from_observations([raw.observation])
    scene = SceneInputAdapter().encode(raw.observation)
    with (
        patch.object(SceneInput, 'to_observation', side_effect=AssertionError('offline observation')),
        patch.object(np, 'array', side_effect=AssertionError('offline numerical features')),
    ):
        prepared = PreparedSceneInput.from_scene(scene, vocabulary)
    assert prepared.references == tuple(entity.ref for entity in scene.all_entities)
    for group in prepared.groups.values():
        for number in group.numbers.values():
            assert set(number.to_dict()) == {'status', 'values', 'decimal'}


@pytest.mark.parametrize('damage', [
    'protocol', 'build', 'duplicate', 'kind', 'category', 'missing-category',
    'missing-number', 'integer-type', 'integer-range', 'ascension', 'unavailable',
    'dangling', 'relation', 'budget',
])
def test_direct_preparation_rejects_invalid_sources(damage: str) -> None:
    raw = example('map')
    vocabulary = Vocabulary.from_observations([raw.observation])
    scene = SceneInputAdapter().encode(raw.observation)
    context = scene.blocks[0].records[0]
    entity = context.entity
    categories, numbers = dict(entity.categories), dict(entity.numbers)
    if damage == 'protocol':
        scene = replace(scene, protocol='other')
    elif damage == 'build':
        scene = replace(scene, game_build='other')
    elif damage == 'duplicate':
        entity = replace(entity, ref='player')
    elif damage == 'kind':
        entity = replace(entity, entity_type='unsupported')
    elif damage == 'category':
        categories['room_type'] = 'unsupported'
    elif damage == 'missing-category':
        categories.pop('phase')
    elif damage == 'missing-number':
        numbers.pop('round')
    elif damage == 'integer-type':
        numbers['act'] = Number(Decimal('1'))
    elif damage == 'integer-range':
        numbers['act'] = Number(2**31)
    elif damage == 'ascension':
        numbers['ascension'] = Number(11)
    elif damage == 'unavailable':
        numbers['round'] = Number(0, Availability.NOT_APPLICABLE)
    elif damage == 'dangling':
        scene = replace(scene, relations=(*scene.relations, Relation('context', 'owned_by', 'absent')))
    elif damage == 'relation':
        scene = replace(scene, relations=(*scene.relations, Relation('context', 'other', 'player')))
    entity = replace(entity, categories=categories, numbers=numbers)
    block = replace(scene.blocks[0], records=(replace(context, entity=entity),))
    scene = replace(scene, blocks=(block, *scene.blocks[1:]))
    budget = 1 if damage == 'budget' else 4096
    with pytest.raises(ProtocolError):
        PreparedSceneInput.from_scene(scene, vocabulary, max_entities=budget)


def test_prepared_validates_vocabulary_scene_and_resource_budget() -> None:
    raw = example('map')
    vocabulary = Vocabulary.from_observations([raw.observation])
    step = prepare(raw, vocabulary)
    assert step.scene is not None and step.prepared is not None
    changed = replace(vocabulary, relations=tuple(reversed(vocabulary.relations)))
    with pytest.raises(ProtocolError, match='vocabulary fingerprint mismatch'):
        step.prepared.validate_vocabulary(changed)
    with pytest.raises(ProtocolError, match='resource limit'):
        step.prepared.validate_vocabulary(vocabulary, max_entities=1)
    other = SceneInputAdapter().encode(example('card-selection').observation)
    with pytest.raises(ProtocolError, match='does not match scene'):
        step.prepared.validate_scene(other)
    with pytest.raises(ProtocolError, match='requires its scene'):
        array_trace_step(replace(step, scene=None), vocabulary)


def test_array_preparation_reuses_matching_scene_and_reencodes_stale_vocabulary() -> None:
    raw = example('map')
    vocabulary = Vocabulary.from_observations([raw.observation])
    step = prepare(raw, vocabulary)
    changed = replace(vocabulary, relations=tuple(reversed(vocabulary.relations)))
    with patch.object(SceneInputAdapter, 'encode', side_effect=AssertionError('adapter')):
        actual = array_trace_step(step, changed)
        expected = array_trace_step(replace(step, prepared=None), changed)
    np.testing.assert_array_equal(actual.array_scene.relations, expected.array_scene.relations)
    assert actual.array_scene.vocabulary_fingerprint == changed.fingerprint()


@pytest.mark.parametrize('damage', ['hash', 'location', 'status', 'values', 'relations',
                                  'category', 'references', 'extra', 'group-extra', 'v1'])
def test_corrupted_prepared_inputs_fail_at_the_boundary(damage: str) -> None:
    raw = example('map')
    vocabulary = Vocabulary.from_observations([raw.observation])
    step = prepare(raw, vocabulary)
    assert step.prepared is not None
    data = json.loads(json.dumps(step.prepared.to_dict()))
    if damage == 'hash':
        data['vocabulary_fingerprint'] = '0' * 64
    elif damage == 'location':
        data['groups']['player']['locations'][0] = 999999
    elif damage == 'status':
        data['groups']['player']['numbers']['hp']['status'][0] = 99
    elif damage == 'values':
        data['groups']['player']['numbers']['hp']['values'][0] = 2**31
    elif damage == 'extra':
        data['features'] = []
    elif damage == 'group-extra':
        data['groups']['player']['features'] = []
    elif damage == 'v1':
        assert data['schema'] == PREPARED_INPUT_SCHEMA
        data['schema'] = 'autospire-prepared-scene-input-v1'
    elif damage == 'relations':
        data['relations'][0][2] = 999999
    elif damage == 'references':
        data['references'].reverse()
    else:
        data['groups']['player']['categories'][0][0] = 999999
    if damage != 'hash':
        rehash(data)
    with pytest.raises(ProtocolError, match='prepared'):
        item = PreparedSceneInput.from_dict(data, scene=step.scene)
        item.validate_vocabulary(vocabulary)
