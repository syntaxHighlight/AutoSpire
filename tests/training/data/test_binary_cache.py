"""Exact array archives can train directly, including sparse vocabulary remapping."""

import json
import sqlite3
from contextlib import closing
from dataclasses import fields, replace
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from encoding.arrays import ArrayDecimal, ArraySceneInput, batch_arrays
from encoding.prepared import PreparedSceneInput
from encoding.scene_input import SceneInput, SceneInputAdapter
from encoding.tensors import Vocabulary
from game.actions import ActionSpace
from game.observation import Number, Observation, ObservationAdapter
from game.wire import Availability
from policy.scene_trace import (
    ArrayTraceStep,
    SceneTraceConfig,
    SceneTracePolicy,
    TraceStep,
    array_trace_step,
)
from training.batching import trajectory_length
from training.data.binary_cache import (
    _list,
    _object,
    decode_binary_trajectory,
    encode_binary_trajectory,
)
from training.data.cache import merged_vocabulary, read_trajectory, verify_entry
from training.data.sql_cache import (
    DATABASE_NAME,
    persist_staged_trajectory,
    register_vocabulary,
    stage_trajectory,
)


@pytest.fixture(scope='module')
def native_steps() -> tuple[TraceStep, ...]:
    result = []
    for name in ('card-selection', 'map', 'combat-extended'):
        raw = json.loads((Path(__file__).parents[2] /
                          f'fixtures/protocol/{name}.json').read_bytes())
        observation = ObservationAdapter(game_build='24724944', ascension=0).encode(raw['before'])
        space = ActionSpace.from_response(raw['before'])
        action = tuple(raw['action']) if 'action' in raw else next(iter(space.commands))
        result.append(TraceStep(observation, space, action))
    return tuple(result)


def assert_scene_equal(actual: ArraySceneInput, expected: ArraySceneInput) -> None:
    assert actual.vocabulary_fingerprint == expected.vocabulary_fingerprint
    assert actual.references == expected.references
    assert actual.scene_type == expected.scene_type
    for name in ('relations', 'block_states', 'block_ids', 'record_indices',
                 'map_indices', 'attachment_indices'):
        torch.testing.assert_close(getattr(actual, name), getattr(expected, name), rtol=0, atol=0)
    assert actual.groups.keys() == expected.groups.keys()
    for kind, group in actual.groups.items():
        other = expected.groups[kind]
        torch.testing.assert_close(group.locations, other.locations, rtol=0, atol=0)
        torch.testing.assert_close(group.categories, other.categories, rtol=0, atol=0)
        assert group.numbers.keys() == other.numbers.keys()
        for field, number in group.numbers.items():
            expected_number = other.numbers[field]
            assert type(number) is type(expected_number)
            for member in fields(number):
                actual_tensor = getattr(number, member.name)
                torch.testing.assert_close(actual_tensor, getattr(expected_number, member.name),
                                           rtol=0, atol=0)
                assert actual_tensor.device.type == 'cpu'
                assert actual_tensor.is_contiguous()


@pytest.mark.parametrize('grow', [False, True])
def test_roundtrip_remaps_shared_sparse_ids_and_preserves_orders(
    native_steps: tuple[TraceStep, ...], grow: bool,
) -> None:
    local = Vocabulary.from_observations(step.observation for step in native_steps)
    arrays = tuple(array_trace_step(step, local) for step in native_steps)
    raw = encode_binary_trajectory(arrays, [3, 10, 27], local)
    target = None
    if grow:
        target = replace(local, categories={
            **local.categories,
            'context:boss': (*local.categories['context:boss'], '000_NEW_BOSS'),
            'choice:kind': (*local.categories['choice:kind'], 'CARD.000_NEW_SHARED'),
        }, relations=tuple(sorted((*local.relations, '000_new_relation'))))
        assert local.category_indices['card:kind'] != target.category_indices['card:kind']
    with (
        patch.object(torch.Tensor, 'any', side_effect=AssertionError('value scan')),
        patch.object(torch.Tensor, 'sort', side_effect=AssertionError('layout sort')),
        patch('torch.arange', side_effect=AssertionError('layout reconstruction')),
        patch('training.data.binary_cache.set', create=True,
              side_effect=AssertionError('reference/layout set comparison')),
    ):
        restored = decode_binary_trajectory(raw, target)
    for source, actual in zip(native_steps, restored, strict=True):
        expected = array_trace_step(source, local if target is None else target)
        assert_scene_equal(actual.array_scene, expected.array_scene)
        assert actual.action == expected.action
        assert actual.structure == expected.structure
        assert actual.reference_table == expected.reference_table
        assert actual.map_version == expected.map_version
        assert actual.space.structure is actual.structure
        assert actual.demonstration is not None
        assert actual.demonstration.structure is actual.structure
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        metadata = _object(json.loads(archive['metadata'].tobytes()))
        descriptor = _object(metadata['orders'])
        offset = descriptor['offset']
        assert isinstance(offset, int)
        assert archive['int64'][offset:offset + 3].tolist() == [3, 10, 27]


def test_archive_has_constant_few_members_and_no_redundant_scene_payload(
    native_steps: tuple[TraceStep, ...],
) -> None:
    local = Vocabulary.from_observations(step.observation for step in native_steps)
    arrays = tuple(array_trace_step(step, local) for step in native_steps) * 40
    raw = encode_binary_trajectory(arrays, list(range(len(arrays))), local)
    with ZipFile(BytesIO(raw)) as archive:
        assert set(archive.namelist()) == {'metadata.npy', 'int64.npy', 'int32.npy', 'uint8.npy'}
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata'].tobytes())
        assert 'prepared' not in str(metadata)
        assert 'sha256' not in str(metadata)
        assert 'entity_order' not in str(metadata)
        assert len(metadata['references']) == len(set(metadata['references']))
        for name in archive.files:
            assert not archive[name].dtype.hasobject
    assert len(decode_binary_trajectory(raw)) == len(arrays)


@pytest.mark.parametrize('amount', [
    Decimal('7922816251426433759354395.0335'), Decimal('-1234.0005'), Decimal('-0.000000'),
])
def test_decimal_components_and_model_features_roundtrip_exactly(
    native_steps: tuple[TraceStep, ...], amount: Decimal,
) -> None:
    step = native_steps[-1]
    assert any('amount' in entity.numbers for entity in step.observation.entities)
    observation = replace(step.observation, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'amount': Number(amount, Availability.KNOWN)})
        if 'amount' in entity.numbers else entity for entity in step.observation.entities))
    step = replace(step, observation=observation)
    vocabulary = Vocabulary.from_observations([observation])
    expected = array_trace_step(step, vocabulary)
    actual, = decode_binary_trajectory(encode_binary_trajectory([expected], [0], vocabulary))
    assert_scene_equal(actual.array_scene, expected.array_scene)
    assert any(isinstance(number, ArrayDecimal) for group in actual.array_scene.groups.values()
               for number in group.numbers.values())
    expected_batch = batch_arrays([expected.array_scene], vocabulary)
    actual_batch = batch_arrays([actual.array_scene], vocabulary)
    for kind, group in actual_batch.groups.items():
        for field, number in group.numbers.items():
            for member in fields(number):
                torch.testing.assert_close(getattr(number, member.name),
                    getattr(expected_batch.groups[kind].numbers[field], member.name), rtol=0, atol=0)


def test_sql_array_read_and_training_do_not_reconstruct_or_rehash_scenes(
    tmp_path: Path, native_steps: tuple[TraceStep, ...],
) -> None:
    staged = stage_trajectory('a' * 64, 'fixture', native_steps, [3, 10, 27])
    vocabulary = merged_vocabulary([staged.entry])
    assert staged.entry.payload_format == 'arrays-v1'
    assert staged.entry.trace_tokens == trajectory_length(native_steps)
    with closing(sqlite3.connect(tmp_path / DATABASE_NAME)) as connection, connection:
        persist_staged_trajectory(connection, staged.entry, staged.content)
        register_vocabulary(connection, vocabulary)
    entry = replace(staged.entry, vocabulary_fingerprint=vocabulary.fingerprint())
    verify_entry(tmp_path, entry)
    torch.manual_seed(23)
    model = SceneTracePolicy(SceneTraceConfig(vocabulary, dimension=16, heads=2,
        scene_layers=2, trace_layers=1, summary_tokens=1)).eval()
    expected = model.supervise(model.encode([native_steps]))
    with (
        patch.object(SceneInput, 'from_dict', side_effect=AssertionError('SceneInput')),
        patch.object(SceneInput, 'to_dict', side_effect=AssertionError('scene serialization')),
        patch.object(SceneInput, 'to_observation', side_effect=AssertionError('Observation')),
        patch.object(SceneInputAdapter, 'encode', side_effect=AssertionError('adapter')),
        patch.object(Observation, 'validate', side_effect=AssertionError('observation validation')),
        patch.object(PreparedSceneInput, 'from_dict', side_effect=AssertionError('prepared')),
        patch('encoding.prepared._digest', side_effect=AssertionError('per-step SHA')),
        patch('policy.scene_trace._map_version', side_effect=AssertionError('map SHA')),
        patch('training.data.sql_cache._verify_content', side_effect=AssertionError('raw SHA')),
    ):
        restored = read_trajectory(tmp_path, entry)
        assert all(isinstance(step, ArrayTraceStep) for step in restored)
        actual = model.supervise(model.encode([restored]))
    assert actual.choices == expected.choices
    torch.testing.assert_close(actual.loss_sum, expected.loss_sum, rtol=0, atol=0)
    torch.testing.assert_close(actual.scores.logits, expected.scores.logits, rtol=0, atol=0)


@pytest.mark.parametrize('damage', ['schema', 'offset', 'dtype', 'shape'])
def test_invalid_archive_descriptors_fail_at_read_boundary(
    native_steps: tuple[TraceStep, ...], damage: str,
) -> None:
    local = Vocabulary.from_observations(step.observation for step in native_steps)
    raw = encode_binary_trajectory([array_trace_step(native_steps[0], local)], [3], local)
    with np.load(BytesIO(raw), allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    metadata = _object(json.loads(arrays.pop('metadata').tobytes()))
    record = _object(_list(metadata['steps'])[0])
    scene = _object(record['scene'])
    if damage == 'schema':
        metadata['schema'] = 'wrong'
    else:
        descriptor = _object(scene['relations'])
        if damage == 'offset':
            descriptor['offset'] = -1
        elif damage == 'dtype':
            descriptor['pool'] = 'int32'
        else:
            descriptor['shape'] = [0, 4]
        scene['relations'] = descriptor
    record['scene'] = scene
    metadata['steps'] = [record]
    with BytesIO() as stream:
        np.savez(stream, allow_pickle=False,
                 metadata=np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8), **arrays)
        changed = stream.getvalue()
    with pytest.raises(ValueError, match='invalid binary|unsupported binary'):
        decode_binary_trajectory(changed)


def test_object_arrays_are_not_unpickled() -> None:
    with BytesIO() as stream:
        np.savez(stream, metadata=np.array([{'schema': 'arrays-v1'}], dtype=object))
        raw = stream.getvalue()
    with pytest.raises(ValueError, match='Object arrays cannot be loaded'):
        decode_binary_trajectory(raw)


def test_staging_rejects_array_steps(native_steps: tuple[TraceStep, ...]) -> None:
    vocabulary = Vocabulary.from_observations(step.observation for step in native_steps)
    # Public staging is deliberately a native-only boundary; use the array encoder
    # directly for migrations and existing array data.
    with pytest.raises(ValueError, match='native TraceStep'):
        stage_trajectory('a' * 64, 'fixture', [array_trace_step(native_steps[0], vocabulary)], [0])
