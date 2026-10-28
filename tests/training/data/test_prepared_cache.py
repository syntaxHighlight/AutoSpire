"""Independent vocabulary-bound slices coexist with source trajectory entries."""

import gzip
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

from encoding.arrays import ArraySceneInput
from encoding.prepared import PreparedSceneInput
from encoding.scene_input import SceneInputAdapter
from encoding.vocabulary import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter, integer
from policy.trace_input import TraceStep, array_trace_step
from tests.training.data.test_binary_cache import assert_scene_equal
from training.data.cache import (
    CacheEntry,
    merged_vocabulary,
    prepare_model_inputs,
    preprocessing_version,
    read_index,
    read_trajectory,
    write_index,
    write_trajectory,
)


def steps() -> tuple[TraceStep, ...]:
    result = []
    for name in ('card-selection', 'map'):
        fixture = json.loads((Path(__file__).parents[2] /
                              f'fixtures/protocol/{name}.json').read_text())
        observation = ObservationAdapter(game_build='24724944', ascension=0).encode(fixture['before'])
        result.append(TraceStep(observation, ActionSpace.from_response(fixture['before']),
                                tuple(fixture['action'])))
    return tuple(result)


@pytest.mark.parametrize('packed', [False, True])
def test_cache_roundtrip_restores_scene_and_optional_prepared_inputs(
    tmp_path: Path, packed: bool,
) -> None:
    original = steps()
    vocabulary = Vocabulary.from_observations(s.observation for s in original)
    entry = write_trajectory(tmp_path, 'a' * 64, 'fixture', original, [3, 10],
                             vocabulary=vocabulary if packed else None)
    write_index(tmp_path, [entry])
    assert read_index(tmp_path) == {entry.identity: entry}
    assert entry.vocabulary_fingerprint == (vocabulary.fingerprint() if packed else None)
    restored = read_trajectory(tmp_path, entry)
    for expected, actual in zip(original, restored, strict=True):
        assert actual.observation == expected.observation
        assert actual.action == expected.action
        assert actual.scene == SceneInputAdapter().encode(expected.observation)
        assert (actual.prepared is not None) == packed
        assert actual.structure is actual.space.structure
        assert actual.demonstration is not None
        assert actual.demonstration.structure is actual.structure
    with patch.object(SceneInputAdapter, 'encode', side_effect=AssertionError('adapter')):
        arrays = [array_trace_step(step, vocabulary).array_scene for step in restored]
    for actual, source in zip(arrays, original, strict=True):
        assert_scene_equal(actual, array_trace_step(source, vocabulary).array_scene)


def test_prepare_model_inputs_publishes_independent_deterministic_vocabulary_slice(
    tmp_path: Path,
) -> None:
    original = steps()
    entry = write_trajectory(tmp_path, 'a' * 64, 'fixture', original, [3, 10])
    write_index(tmp_path, [entry])
    source = (tmp_path / entry.filename).read_bytes()
    vocabulary = merged_vocabulary([entry])
    assert vocabulary.fingerprint() == Vocabulary.from_observations(
        s.observation for s in original).fingerprint()
    prepared = prepare_model_inputs(tmp_path, entry, vocabulary)
    assert prepared.identity != entry.identity
    assert prepared.vocabulary_fingerprint == vocabulary.fingerprint()
    assert (tmp_path / entry.filename).read_bytes() == source
    assert read_index(tmp_path) == {entry.identity: entry}  # Index publication belongs to the caller.
    assert prepared == prepare_model_inputs(tmp_path, entry, vocabulary)
    assert prepared.categories == entry.categories
    assert prepared.relations == entry.relations
    assert merged_vocabulary([prepared]).fingerprint() == vocabulary.fingerprint()
    raw_rows = [json.loads(line) for line in gzip.decompress(source).splitlines()]
    prepared_rows = [json.loads(line) for line in gzip.decompress(
        (tmp_path / prepared.filename).read_bytes()).splitlines()]
    assert [row['record'] for row in raw_rows[1:-1]] == [3, 10]
    assert [row['record'] for row in prepared_rows[1:-1]] == [3, 10]
    assert all(row['prepared'] is not None for row in prepared_rows[1:-1])
    write_index(tmp_path, [entry, prepared])
    assert read_index(tmp_path) == {e.identity: e for e in (entry, prepared)}
    assert all(s.prepared is None for s in read_trajectory(tmp_path, entry))
    assert all(s.prepared is not None for s in read_trajectory(tmp_path, prepared))
    other_vocabulary = replace(vocabulary, catalog_fingerprint='another-catalogue')
    other = prepare_model_inputs(tmp_path, entry, other_vocabulary)
    assert other.identity != prepared.identity
    assert other.vocabulary_fingerprint == other_vocabulary.fingerprint()
    assert preprocessing_version()['prepared'].startswith('autospire-prepared-scene-input-')


@pytest.mark.parametrize('damage', ['prepared', 'scene', 'fingerprint', 'references', 'branching'])
def test_semantically_damaged_cache_reports_original_record_after_transport_hash_repair(
    tmp_path: Path, damage: str,
) -> None:
    original = steps()
    vocabulary = Vocabulary.from_observations(s.observation for s in original)
    entry = write_trajectory(tmp_path, 'a' * 64, 'fixture', original, [3, 10], vocabulary=vocabulary)
    path = tmp_path / entry.filename
    rows = [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
    if damage == 'prepared':
        rows[1]['prepared']['groups']['player']['numbers']['hp']['status'][0] = 99
    elif damage == 'scene':
        scene = SceneInputAdapter().encode(original[0].observation)
        player = scene.block('player').records[0]
        altered = replace(player, entity=replace(player.entity, numbers={
            **player.entity.numbers, 'gold': integer(123456)}))
        scene = replace(scene, blocks=tuple(replace(block, records=(altered,))
            if block.kind == 'player' else block for block in scene.blocks))
        rows[1]['scene'] = scene.to_dict()
    elif damage == 'references':
        rows[1]['references'] = list(reversed(rows[1]['references']))
    elif damage == 'branching':
        rows[1]['branching'] = [999999]
    else:
        entry = replace(entry, vocabulary_fingerprint='b' * 64)
        rows[0]['vocabulary_fingerprint'] = entry.vocabulary_fingerprint
    raw = b''.join(json.dumps(row).encode() + b'\n' for row in rows)
    content = gzip.compress(raw, mtime=0)
    path.write_bytes(content)
    entry = replace(entry, sha256=hashlib.sha256(content).hexdigest(),
                    compressed_bytes=len(content), uncompressed_bytes=len(raw))
    with pytest.raises(ValueError, match='trajectory fixture, record 3: invalid preprocessing cache'):
        read_trajectory(tmp_path, entry)


def test_mismatched_prepared_vocabulary_fails_without_overwriting_source(tmp_path: Path) -> None:
    original = steps()
    vocabulary = Vocabulary.from_observations(s.observation for s in original)
    entry = write_trajectory(tmp_path, 'a' * 64, 'fixture', original, [3, 10], vocabulary=vocabulary)
    source = (tmp_path / entry.filename).read_bytes()
    other = replace(vocabulary, catalog_fingerprint='different')
    restored = read_trajectory(tmp_path, entry)
    with pytest.raises(ValueError, match='vocabulary fingerprint mismatch'):
        write_trajectory(tmp_path, 'b' * 64, entry.run_hash, restored, [3, 10], vocabulary=other)
    assert (tmp_path / entry.filename).read_bytes() == source
    assert list(tmp_path.iterdir()) == [tmp_path / entry.filename]
    data = entry.to_dict()
    data['vocabulary_fingerprint'] = 'not-a-fingerprint'
    with pytest.raises(ValueError, match='vocabulary fingerprint'):
        CacheEntry.from_dict(data)


def test_explicit_rebuild_repacks_old_entry_when_corpus_vocabulary_grows(tmp_path: Path) -> None:
    original = steps()
    vocabulary = Vocabulary.from_observations(s.observation for s in original)
    entry = write_trajectory(tmp_path, 'a' * 64, 'fixture', original, [3, 10], vocabulary=vocabulary)
    source = (tmp_path / entry.filename).read_bytes()
    expanded = replace(vocabulary, categories={
        **vocabulary.categories,
        'context:boss': (*vocabulary.categories['context:boss'], '000_NEW_BOSS'),
    }, relations=tuple(sorted((*vocabulary.relations, '000_new_relation'))))
    with (
        patch.object(PreparedSceneInput, 'from_scene', wraps=PreparedSceneInput.from_scene) as tokenized,
        patch.object(SceneInputAdapter, 'encode', wraps=SceneInputAdapter().encode) as adapted,
    ):
        rebuilt = prepare_model_inputs(tmp_path, entry, expanded)
    assert adapted.call_count == len(original)  # Only cache read validates canonical scenes.
    assert tokenized.call_count == len(original)
    assert rebuilt.identity != entry.identity
    assert rebuilt.vocabulary_fingerprint == expanded.fingerprint()
    assert (rebuilt.categories, rebuilt.relations) == (entry.categories, entry.relations)
    assert (tmp_path / entry.filename).read_bytes() == source
    assert rebuilt == prepare_model_inputs(tmp_path, entry, expanded)
    restored = read_trajectory(tmp_path, rebuilt)
    scenes = [s.scene for s in restored if s.scene is not None]
    prepared = [s.prepared for s in restored if s.prepared is not None]
    assert len(scenes) == len(prepared) == len(original)
    for scene, record in zip(scenes, prepared, strict=True):
        actual = ArraySceneInput.from_prepared(scene, record)
        expected = ArraySceneInput.from_scene(scene, expanded)
        previous = ArraySceneInput.from_scene(scene, vocabulary)
        assert_scene_equal(actual, expected)
        assert not np.array_equal(actual.relations, previous.relations)
        assert not np.array_equal(actual.groups['context'].categories,
                                  previous.groups['context'].categories)
    with patch.object(PreparedSceneInput, 'from_scene', side_effect=AssertionError('unneeded repack')):
        prepare_model_inputs(tmp_path, rebuilt, expanded)
