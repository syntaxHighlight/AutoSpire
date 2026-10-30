"""Derived inputs are incremental, source-bound and bypass expensive raw decoding."""

import json
import sqlite3
from contextlib import closing
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from encoding.map_input import cache_map_input
from encoding.vocabulary import Vocabulary
from game.action_structure import ActionStructure
from game.actions import ActionSpace
from game.observation import ObservationAdapter, integer
from policy.trace_input import ArrayTraceStep, TraceStep, array_trace_step, prepare_array_trajectory
from tests.training.data.test_binary_cache import assert_scene_equal
from training.data import derived_cache
from training.data.cache import CacheEntry, merged_vocabulary, read_trajectory
from training.data.derived_cache import (
    decode_derived_trajectory,
    derived_path,
    encode_derived_trajectory,
    prepare_derived_trajectory,
    read_derived_trajectory,
)
from training.data.sql_cache import (
    DATABASE_NAME,
    persist_staged_trajectory,
    register_vocabulary,
    stage_trajectory,
)


def _step(name: str) -> TraceStep:
    raw = json.loads((Path(__file__).parents[2] / f'fixtures/protocol/{name}.json').read_text())
    state = raw['state'] if name == 'terminal' else raw['before']
    return TraceStep(ObservationAdapter(game_build='24724944', ascension=0).encode(state),
                     ActionSpace.from_response(state),
                     None if name == 'terminal' else tuple(raw['action']))


def _trajectories() -> tuple[tuple[TraceStep, ...], ...]:
    mapped = _step('map')
    dynamic = replace(mapped, observation=replace(mapped.observation, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'visited': integer(1)})
        if entity.entity_type == 'map_node' else entity for entity in mapped.observation.entities)))
    topology = replace(mapped, observation=replace(mapped.observation, entities=tuple(
        replace(entity, categories={**entity.categories, 'kind': 'changed-visible-map-kind'})
        if entity.entity_type == 'map_node' else entity for entity in mapped.observation.entities)))
    choice = _step('card-selection')
    return ((mapped, dynamic, choice, mapped, topology, choice, _step('terminal')),
            (choice, choice))


def _persist(directory: Path, steps: tuple[TraceStep, ...]) -> CacheEntry:
    staged = stage_trajectory('a' * 64, 'derived-fixture', steps, range(len(steps)))
    vocabulary = merged_vocabulary([staged.entry])
    with closing(sqlite3.connect(directory / DATABASE_NAME)) as connection, connection:
        persist_staged_trajectory(connection, staged.entry, staged.content)
        register_vocabulary(connection, vocabulary)
    return replace(staged.entry, vocabulary_fingerprint=vocabulary.fingerprint())


def test_incremental_roundtrip_keeps_exact_arrays_and_native_commands(tmp_path: Path) -> None:
    entry = _persist(tmp_path, _trajectories()[0])
    original = read_trajectory(tmp_path, entry)
    assert prepare_derived_trajectory(tmp_path, entry)
    path = derived_path(tmp_path, entry)
    content = path.read_bytes()
    timestamp = path.stat().st_mtime_ns
    assert not prepare_derived_trajectory(tmp_path, entry)
    assert path.stat().st_mtime_ns == timestamp
    with (
        patch('training.data.binary_cache._decode', side_effect=AssertionError('raw decode')),
        patch('training.data.binary_cache._Reader.tensor', side_effect=AssertionError('descriptor')),
        patch.object(ActionStructure, 'from_dict', side_effect=AssertionError('action JSON')),
        patch.object(ActionStructure, 'to_dict', side_effect=AssertionError('action JSON')),
        patch.object(ActionStructure, 'align_demonstration', side_effect=AssertionError('align')),
    ):
        restored = read_trajectory(tmp_path, entry)
    assert path.read_bytes() == content
    for actual, expected in zip(restored, original, strict=True):
        assert isinstance(actual, ArrayTraceStep) and isinstance(expected, ArrayTraceStep)
        assert_scene_equal(actual.array_scene, expected.array_scene)
        assert actual.structure == expected.structure
        assert actual.space.commands == expected.space.commands
        assert actual.space.selection == expected.space.selection
        assert actual.space.structure is actual.structure
        if actual.action is not None:
            assert actual.space.command(actual.action, revision=actual.space.revision) == (
                expected.space.command(actual.action, revision=expected.space.revision))
            assert actual.demonstration is not None
            assert actual.demonstration.structure is actual.structure
            assert expected.demonstration is not None
            assert actual.demonstration.branching_positions == expected.demonstration.branching_positions
        assert actual.cached_map is not None
        assert actual.cached_map.source is actual.array_scene


def test_training_and_slices_never_prepare_maps_again(tmp_path: Path) -> None:
    trajectory = _trajectories()[0]
    vocabulary = Vocabulary.from_observations(step.observation for step in trajectory)
    arrays = tuple(array_trace_step(step, vocabulary) for step in trajectory)
    cached = tuple(replace(step, cached_map=cache_map_input(
        step.array_scene, vocabulary, required_refs=step.structure.references)) for step in arrays)
    entry = _persist(tmp_path, trajectory)
    restored = decode_derived_trajectory(encode_derived_trajectory(cached, entry), entry)
    for indices in ((0, 1, 2, 3, 4, 5, 6), (1, 2, 3, 4), (4, 1, 3), (3,), (0, 4, 1)):
        expected = prepare_array_trajectory([arrays[index] for index in indices], vocabulary)
        with (
            patch('encoding.map_input.map_version', side_effect=AssertionError('map version')),
            patch('encoding.map_input._repeated_map_input', side_effect=AssertionError('map crop')),
        ):
            actual = prepare_array_trajectory([restored[index] for index in indices], vocabulary)
        for current, original in zip(actual, expected, strict=True):
            if current.space.terminal:
                continue
            assert current.prepared_map is not None and original.prepared_map is not None
            assert current.prepared_map.version == original.prepared_map.version
            assert_scene_equal(current.prepared_map.scene, original.prepared_map.scene)


def test_source_vocabulary_and_algorithm_changes_do_not_reuse_artifact(tmp_path: Path) -> None:
    entry = _persist(tmp_path, _trajectories()[0])
    prepare_derived_trajectory(tmp_path, entry)
    content = derived_path(tmp_path, entry).read_bytes()
    for changed in (replace(entry, sha256='b' * 64),
                    replace(entry, vocabulary_fingerprint='c' * 64)):
        assert read_derived_trajectory(tmp_path, changed) is None
        with pytest.raises(ValueError, match='binding mismatch'):
            decode_derived_trajectory(content, changed)
    with patch('training.data.derived_cache.algorithm_fingerprint', return_value='new algorithm'):
        assert read_derived_trajectory(tmp_path, entry) is None
        with pytest.raises(ValueError, match='binding mismatch'):
            decode_derived_trajectory(content, entry)


def test_corruption_is_not_silently_ignored_or_rebuilt(tmp_path: Path) -> None:
    entry = _persist(tmp_path, _trajectories()[0])
    prepare_derived_trajectory(tmp_path, entry)
    path = derived_path(tmp_path, entry)
    path.write_bytes(b'corrupt derived archive')
    with pytest.raises(ValueError, match='invalid derived trajectory'):
        read_trajectory(tmp_path, entry)
    with pytest.raises(ValueError, match='invalid derived trajectory'):
        prepare_derived_trajectory(tmp_path, entry)
    assert path.read_bytes() == b'corrupt derived archive'


@pytest.mark.parametrize('damage', ['dtype', 'shape', 'duplicate', 'missing'])
def test_pool_descriptors_are_validated(tmp_path: Path, damage: str) -> None:
    entry = _persist(tmp_path, _trajectories()[0])
    prepare_derived_trajectory(tmp_path, entry)
    with np.load(derived_path(tmp_path, entry), allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    metadata = json.loads(arrays.pop('metadata').tobytes())
    bucket = metadata['buckets'][0]
    if damage == 'dtype':
        bucket[1] = 'float64'
    elif damage == 'shape':
        bucket[2] = [-1]
    elif damage == 'duplicate':
        bucket[3][1] = bucket[3][0]
    else:
        metadata['tensors'] += 1
    with BytesIO() as stream:
        np.savez(stream, allow_pickle=False, metadata=np.frombuffer(json.dumps(metadata).encode(), dtype=np.uint8),
                 **arrays)
        content = stream.getvalue()
    with pytest.raises(ValueError, match='invalid derived trajectory'):
        decode_derived_trajectory(content, entry)


def test_object_arrays_cannot_unpickle(tmp_path: Path) -> None:
    entry = _persist(tmp_path, _trajectories()[0])
    with BytesIO() as stream:
        np.savez(stream, metadata=np.array([{}], dtype=object))
        content = stream.getvalue()
    with pytest.raises(ValueError, match='Object arrays cannot be loaded'):
        decode_derived_trajectory(content, entry)


def test_interrupted_publication_never_exposes_partial_artifact(tmp_path: Path) -> None:
    entry = _persist(tmp_path, _trajectories()[0])
    before = (tmp_path / DATABASE_NAME).read_bytes()
    with patch('training.data.cache._publish', side_effect=RuntimeError('interrupted publication')):
        with pytest.raises(RuntimeError, match='interrupted publication'):
            prepare_derived_trajectory(tmp_path, entry)
    assert not derived_path(tmp_path, entry).exists()
    assert (tmp_path / DATABASE_NAME).read_bytes() == before
    assert prepare_derived_trajectory(tmp_path, entry)
    assert read_derived_trajectory(tmp_path, entry) is not None


@pytest.mark.parametrize('relative, original, changed', [
    ('policy/trace_input.py', 'def scene_reference_table(',
     'def scene_reference_table(  # equivalent source edit'),
    ('training/data/derived_cache.py', 'if not path.exists():', 'if not path.is_file():'),
    ('training/data/derived_cache.py', 'def algorithm_fingerprint() -> str:',
     'def algorithm_fingerprint() -> str:  # equivalent version lookup'),
])
def test_model_and_cache_io_edits_keep_the_same_derived_identity(
    tmp_path: Path, relative: str, original: str, changed: str,
) -> None:
    entry = CacheEntry('a' * 64, 'fingerprint-fixture', 'b' * 64, 1, 1, 1, {}, (),
                       vocabulary_fingerprint='c' * 64, storage='sqlite', payload_format='arrays-v1')
    expected = derived_path(tmp_path, entry)
    source = Path(__file__).parents[3] / 'src' / relative
    original_bytes = Path.read_bytes
    before = original_bytes(source)
    after = before.replace(original.encode(), changed.encode(), 1)
    assert after != before

    def changed_source(path: Path) -> bytes:
        return after if path == source else original_bytes(path)

    with patch.object(Path, 'read_bytes', changed_source):
        assert derived_path(tmp_path, entry) == expected


@pytest.mark.parametrize('version', ['DERIVED_SCHEMA', 'DERIVED_ALGORITHM_VERSION'])
def test_explicit_format_or_algorithm_bump_invalidates_existing_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str,
) -> None:
    entry = _persist(tmp_path, _trajectories()[0])
    assert prepare_derived_trajectory(tmp_path, entry)
    path = derived_path(tmp_path, entry)
    content = path.read_bytes()
    monkeypatch.setattr(derived_cache, version, 'new-explicit-version')
    assert derived_path(tmp_path, entry) != path
    assert read_derived_trajectory(tmp_path, entry) is None
    with pytest.raises(ValueError, match='binding mismatch'):
        decode_derived_trajectory(content, entry)
    assert path.read_bytes() == content


def test_selection_semantics_roundtrip_through_raw_and_derived_inputs(tmp_path: Path) -> None:
    trajectory = _trajectories()[1][1:]
    step = trajectory[0]
    assert step.space.selection is not None
    selection = replace(step.space.selection, selection_order='unordered')
    space = replace(step.space, selection=selection)
    trajectory = (replace(step, space=space),)
    entry = _persist(tmp_path, trajectory)
    raw = read_trajectory(tmp_path, entry)
    assert raw[0].structure.selection_order == 'unordered'
    assert prepare_derived_trajectory(tmp_path, entry)
    restored = read_trajectory(tmp_path, entry)
    assert restored[0].structure.selection_order == 'unordered'
    assert restored[0].space.selection == selection
    assert restored[0].action is not None
    assert restored[0].space.command(restored[0].action, revision=space.revision) == (
        raw[0].space.command(raw[0].action, revision=space.revision))


def test_crystal_parameters_survive_training_cache_roundtrip(tmp_path: Path) -> None:
    step = _step('crystal-sphere')
    assert step.action is not None
    expected = step.space.parameters[step.action]
    assert tuple(parameter.role for parameter in expected) == ('choice', 'tool', 'x', 'y')
    entry = _persist(tmp_path, (step,))
    assert prepare_derived_trajectory(tmp_path, entry)
    restored = read_trajectory(tmp_path, entry)[0]
    assert restored.action == step.action
    assert restored.space.parameters[step.action] == expected
    assert restored.space.command(step.action, revision=restored.space.revision) == (
        step.space.command(step.action, revision=step.space.revision))
