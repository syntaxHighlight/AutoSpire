"""Shallow cached inputs preserve exact source numbers and training behavior."""

import hashlib
import json
from dataclasses import fields, replace
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from encoding.prepared import (
    PREPARED_INPUT_SCHEMA,
    PreparedNumber,
    PreparedSceneInput,
    batch_prepared,
)
from encoding.scene_encoder import SceneInputEncoder
from encoding.scene_input import SceneInput, SceneInputAdapter
from encoding.tensors import LAYOUTS, Vocabulary, collate
from game.actions import ActionSpace
from game.numbers import DecimalCodec, DecimalFeatures, NumberCodec, NumberFeatures
from game.observation import Number, ObservationAdapter, ProtocolError, Relation, integer
from game.wire import Availability
from policy.scene_trace import SceneTraceConfig, SceneTracePolicy, TraceStep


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
        patch('encoding.tensors.collate', side_effect=AssertionError('offline collate')),
        patch.object(SceneInput, 'to_observation', side_effect=AssertionError('offline observation')),
        patch.object(NumberCodec, 'pack', side_effect=AssertionError('offline integer features')),
        patch.object(DecimalCodec, 'pack', side_effect=AssertionError('offline decimal features')),
        patch('torch.tensor', side_effect=AssertionError('offline tensor')),
        patch('torch.zeros', side_effect=AssertionError('offline tensor')),
        patch('torch.arange', side_effect=AssertionError('offline tensor')),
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
def test_direct_tokenization_preserves_collate_validation(damage: str) -> None:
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
    with pytest.raises(ValueError):
        collate([scene.to_observation()], vocabulary, max_entities=budget)
    with pytest.raises(ProtocolError):
        PreparedSceneInput.from_scene(scene, vocabulary, max_entities=budget)


def test_batch_packs_each_field_once_across_scenes_and_entity_kinds() -> None:
    steps = [example(name) for name in ('map', 'combat-extended', 'card-selection')]
    combat = steps[1].observation
    changed = []
    for entity in combat.entities:
        numbers = dict(entity.numbers)
        if 'amount' in numbers and numbers['amount'].status == Availability.KNOWN:
            numbers['amount'] = Number(Decimal('-1234567890123456789.123456789'), Availability.KNOWN)
        if entity.entity_type == 'player':
            numbers.update(gold=integer(2**31 - 1), block=integer(-(2**31)))
        changed.append(replace(entity, numbers=numbers))
    steps[1] = replace(steps[1], observation=replace(combat, entities=tuple(changed)))
    vocabulary = Vocabulary.from_observations(s.observation for s in steps)
    prepared = [prepare(s, vocabulary) for s in steps]
    scenes = [s.scene for s in prepared if s.scene is not None]
    packed = [s.prepared for s in prepared if s.prepared is not None]
    expected = collate([s.to_observation() for s in scenes], vocabulary)
    with (
        patch('encoding.tensors.collate', side_effect=AssertionError('collate during batching')),
        patch.object(NumberCodec, 'features', autospec=True, side_effect=NumberCodec.features) as int_pack,
        patch.object(DecimalCodec, 'features', autospec=True, side_effect=DecimalCodec.features) as dec_pack,
    ):
        actual = batch_prepared(packed, vocabulary)
    numeric_fields = {field for kind in expected.groups for field in LAYOUTS[kind].numbers}
    assert int_pack.call_count == len(numeric_fields - {'amount'})
    assert dec_pack.call_count == 1
    # HP and amount both cross entity-kind boundaries as well as scene boundaries.
    hp_rows = sum(len(group.locations) for item in packed for kind, group in item.groups.items()
                  if 'hp' in LAYOUTS[kind].numbers)
    assert any(len(call.args[1]) == hp_rows for call in int_pack.call_args_list)
    amount_rows = sum(len(group.locations) for item in packed for kind, group in item.groups.items()
                      if 'amount' in LAYOUTS[kind].numbers)
    assert len(dec_pack.call_args.args[1]) == amount_rows
    assert actual.references == expected.references
    torch.testing.assert_close(actual.mask, expected.mask, rtol=0, atol=0)
    torch.testing.assert_close(actual.relations, expected.relations, rtol=0, atol=0)
    assert actual.groups.keys() == expected.groups.keys()
    decimal_seen = False
    for kind, group in actual.groups.items():
        other = expected.groups[kind]
        torch.testing.assert_close(group.locations, other.locations, rtol=0, atol=0)
        torch.testing.assert_close(group.categories, other.categories, rtol=0, atol=0)
        for name, number in group.numbers.items():
            reference = other.numbers[name]
            assert type(number) is type(reference)
            decimal_seen |= isinstance(number, DecimalFeatures)
            assert isinstance(number, (NumberFeatures, DecimalFeatures))
            for field in fields(number):
                torch.testing.assert_close(getattr(number, field.name), getattr(reference, field.name),
                                           rtol=0, atol=0)
    assert decimal_seen


@pytest.mark.parametrize('name', ['map', 'card-selection', 'combat-extended'])
def test_prepared_policy_outputs_loss_and_all_gradients_match_raw_without_adapter_or_collate(
    name: str,
) -> None:
    torch.set_num_threads(2)
    torch.manual_seed(73)
    raw = example(name)
    vocabulary = Vocabulary.from_observations([raw.observation])
    packed = prepare(raw, vocabulary)
    model = SceneTracePolicy(SceneTraceConfig(vocabulary, dimension=16, heads=2,
        scene_layers=2, trace_layers=1, summary_tokens=2, scene_loops=2))
    original = model.encode([(raw, raw), (raw,)])
    expected = model.supervise(original)
    torch.autograd.backward(expected.loss_sum)
    gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    with (
        patch.object(SceneInputAdapter, 'encode', side_effect=AssertionError('adapter during encode')),
        patch.object(SceneInput, 'to_dict', side_effect=AssertionError('JSON during encode')),
        patch('encoding.scene_encoder.collate', side_effect=AssertionError('collate during encode')),
        patch('encoding.tensors.collate', side_effect=AssertionError('collate during encode')),
    ):
        restored = model.encode([(packed, packed), (packed,)])
        actual = model.supervise(restored)
        torch.autograd.backward(actual.loss_sum)
    assert actual.action_count == expected.action_count > 0
    assert actual.choices == expected.choices
    assert actual.scores.tokens == expected.scores.tokens
    torch.testing.assert_close(actual.scores.logits, expected.scores.logits, rtol=0, atol=0)
    torch.testing.assert_close(restored.summaries, original.summaries, rtol=0, atol=0)
    torch.testing.assert_close(actual.loss_sum, expected.loss_sum, rtol=0, atol=0)
    for maps, objects in ((restored.maps, original.maps), (restored.objects, original.objects)):
        for actual_row, expected_row in zip(maps, objects, strict=True):
            torch.testing.assert_close(actual_row, expected_row, rtol=0, atol=0)
    assert {name for name, p in model.named_parameters() if p.grad is not None} == gradients.keys()
    for name, parameter in model.named_parameters():
        if parameter.grad is not None:
            torch.testing.assert_close(parameter.grad, gradients[name], rtol=0, atol=0)


def test_mixed_raw_scene_and_prepared_batch_reuses_adapted_sources() -> None:
    raw = example('card-selection')
    vocabulary = Vocabulary.from_observations([raw.observation])
    packed = prepare(raw, vocabulary)
    scene_only = replace(packed, prepared=None)
    model = SceneTracePolicy(SceneTraceConfig(vocabulary, dimension=16, heads=2, scene_layers=1,
                                             trace_layers=1, summary_tokens=1))
    expected = model.supervise(model.encode([(raw, raw, raw)]))
    with (
        patch.object(PreparedSceneInput, 'from_scene',
                     wraps=PreparedSceneInput.from_scene) as prepared,
        patch('encoding.scene_encoder.collate', side_effect=AssertionError('whole batch collate')),
        patch('encoding.tensors.collate', side_effect=AssertionError('raw collate')),
        patch.object(SceneInputAdapter, 'encode', wraps=SceneInputAdapter().encode) as adapted,
    ):
        actual = model.supervise(model.encode([(raw, packed, scene_only)]))
    assert adapted.call_count == 1
    prepared.assert_not_called()
    torch.testing.assert_close(actual.loss_sum, expected.loss_sum, rtol=0, atol=0)


def test_prepared_requires_matching_vocabulary_scene_and_resource_budget() -> None:
    raw = example('map')
    vocabulary = Vocabulary.from_observations([raw.observation])
    step = prepare(raw, vocabulary)
    assert step.scene is not None and step.prepared is not None
    changed = replace(vocabulary, relations=tuple(reversed(vocabulary.relations)))
    model = SceneInputEncoder(changed, dimension=16, heads=2)
    with pytest.raises(ProtocolError, match='vocabulary fingerprint mismatch'):
        model.forward_prepared([step.scene], [step.prepared])
    model = SceneInputEncoder(vocabulary, dimension=16, heads=2, max_entities=1)
    with pytest.raises(ProtocolError, match='resource limit'):
        model.forward_prepared([step.scene], [step.prepared])
    model = SceneInputEncoder(vocabulary, dimension=16, heads=2)
    other = SceneInputAdapter().encode(example('card-selection').observation)
    with pytest.raises(ProtocolError, match='does not match scene'):
        model.forward_prepared([other], [step.prepared])
    with pytest.raises(ProtocolError, match='count mismatch'):
        model.forward_prepared([step.scene], [])
    policy = SceneTracePolicy(SceneTraceConfig(vocabulary, dimension=16, heads=2))
    with patch.object(SceneInputAdapter, 'encode', side_effect=AssertionError('adapter')):
        with pytest.raises(ProtocolError, match='requires its scene'):
            policy.encode([[replace(step, scene=None)]])


def test_policy_rejects_prepared_data_bound_to_a_different_scene() -> None:
    raw = example('map')
    vocabulary = Vocabulary.from_observations([raw.observation])
    step = prepare(raw, vocabulary)
    assert step.scene is not None
    context = step.scene.blocks[0].records[0]
    changed = replace(context, entity=replace(context.entity, numbers={
        **context.entity.numbers, 'act': integer(2)}))
    scene = replace(step.scene, blocks=(replace(step.scene.blocks[0], records=(changed,)),
                                       *step.scene.blocks[1:]))
    policy = SceneTracePolicy(SceneTraceConfig(vocabulary, dimension=16, heads=2))
    with pytest.raises(ProtocolError, match='does not match scene'):
        policy.encode([[replace(step, scene=scene)]])


def test_policy_reencodes_prepared_vocabulary_mismatch_from_the_existing_scene() -> None:
    raw = example('map')
    vocabulary = Vocabulary.from_observations([raw.observation])
    step = prepare(raw, vocabulary)
    changed = replace(vocabulary, relations=tuple(reversed(vocabulary.relations)))
    policy = SceneTracePolicy(SceneTraceConfig(changed, dimension=16, heads=2))
    with patch.object(SceneInputAdapter, 'encode', side_effect=AssertionError('adapter')):
        actual = policy.supervise(policy.encode([[step]]))
        expected = policy.supervise(policy.encode([[replace(step, prepared=None)]]))
    assert actual.scores.tokens == expected.scores.tokens
    torch.testing.assert_close(actual.scores.logits, expected.scores.logits, rtol=0, atol=0)
    torch.testing.assert_close(actual.loss_sum, expected.loss_sum, rtol=0, atol=0)


def test_policy_passes_its_entity_budget_to_raw_scene_conversion() -> None:
    raw = example('map')
    vocabulary = Vocabulary.from_observations([raw.observation])
    card = next(entity for entity in raw.observation.entities if entity.entity_type == 'card')
    extra = tuple(replace(card, ref=f'budget-card-{i}')
                  for i in range(4097 - len(raw.observation.entities)))
    step = replace(raw, observation=replace(raw.observation,
                                            entities=(*raw.observation.entities, *extra)))
    policy = SceneTracePolicy(SceneTraceConfig(vocabulary, dimension=16, heads=2,
                                               max_entities=5000))
    # Stop at the Scene attention boundary: the regression is the conversion's
    # implicit 4096 cap, and allocating a >4096-object attention matrix adds no evidence.
    with patch.object(policy.scene, 'forward_arrays', side_effect=RuntimeError('Scene reached')):
        with pytest.raises(RuntimeError, match='Scene reached'):
            policy.encode([[step]])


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
        batch_prepared([item], vocabulary)
