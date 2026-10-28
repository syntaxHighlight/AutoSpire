"""Compressed SQL trajectories bind vocabulary without rewriting source blobs."""

import gzip
import hashlib
import json
import sqlite3
import zlib
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from typing import Never
from unittest.mock import patch

import pytest

from encoding.arrays import ArraySceneInput
from encoding.prepared import PreparedGroup, PreparedNumber, PreparedSceneInput
from encoding.scene_input import SceneInput, SceneInputAdapter
from encoding.vocabulary import Vocabulary
from game.action_structure import ActionStructure
from game.actions import ActionSpace
from game.observation import Observation, ObservationAdapter
from policy.trace_input import ArrayTraceStep, TraceStep, array_trace_step
from tests.training.data.test_binary_cache import assert_scene_equal
from training.data import sql_cache as staging
from training.data.binary_cache import _decode
from training.data.cache import (
    CacheEntry,
    _certify_step,
    _json,
    _step_inputs,
    merged_vocabulary,
    read_trajectory,
    verify_entry,
    write_trajectory,
)
from training.data.sql_cache import (
    StagedTrajectory,
    persist_staged_trajectory,
    register_vocabulary,
    stage_trajectory,
)


def _steps() -> tuple[TraceStep, ...]:
    result = []
    for name in ('card-selection', 'map', 'combat-extended'):
        fixture = json.loads((Path(__file__).parents[2] /
                              f'fixtures/protocol/{name}.json').read_bytes())
        observation = ObservationAdapter(game_build='24724944', ascension=0).encode(fixture['before'])
        space = ActionSpace.from_response(fixture['before'])
        action = tuple(fixture['action']) if 'action' in fixture else next(iter(space.commands))
        step = TraceStep(observation, space, action)
        scene, structure, path, references = _step_inputs(step)
        result.append(_certify_step(replace(step, scene=scene, structure=structure,
                                           demonstration=path, reference_table=references)))
    return tuple(result)


def _legacy_stage(directory: Path, steps: tuple[TraceStep, ...]) -> StagedTrajectory:
    vocabulary = Vocabulary.from_observations(step.observation for step in steps)
    directory.mkdir(exist_ok=True)
    entry = write_trajectory(directory, 'a' * 64, 'fixture', steps, [3, 10, 27],
                             vocabulary=vocabulary)
    records = _rows(gzip.decompress((directory / entry.filename).read_bytes()))
    lines = [_json(dict(format=staging.STAGING_SCHEMA, identity=entry.identity,
                        run_hash=entry.run_hash, steps=entry.steps, vocabulary=asdict(vocabulary)))]
    for record in records[1:-1]:
        prepared = record.pop('prepared')
        lines.extend((_json(record), _json(prepared)))
    lines.append(_json(dict(complete=entry.steps)))
    raw = b''.join(lines)
    content = zlib.compress(raw, level=1)
    return StagedTrajectory(replace(entry, sha256=hashlib.sha256(raw).hexdigest(),
        compressed_bytes=len(content), uncompressed_bytes=len(raw), storage='sqlite',
        vocabulary_fingerprint=None), content)


def _forbidden(*args: object, **kwargs: object) -> Never:
    raise AssertionError('forbidden reconstruction, validation, or intermediate I/O')


def _rows(content: bytes) -> list[dict[str, object]]:
    result = []
    for line in content.splitlines():
        row = json.loads(line)
        assert isinstance(row, dict)
        result.append(row)
    return result


def _rehash(staged: StagedTrajectory, content: bytes) -> CacheEntry:
    raw = zlib.decompress(content)
    return replace(staged.entry, sha256=hashlib.sha256(raw).hexdigest(),
                   compressed_bytes=len(content), uncompressed_bytes=len(raw))


def _persist(directory: Path, staged: StagedTrajectory) -> Vocabulary:
    vocabulary = merged_vocabulary([staged.entry])
    with closing(sqlite3.connect(directory / staging.DATABASE_NAME)) as connection, connection:
        persist_staged_trajectory(connection, staged.entry, staged.content)
        register_vocabulary(connection, vocabulary)
    return vocabulary


def test_stage_compresses_and_prepares_each_scene_once(tmp_path: Path) -> None:
    original = _steps()
    with (
        patch('gzip.GzipFile', side_effect=_forbidden),
        patch('gzip.compress', side_effect=_forbidden),
        patch('tempfile.mkstemp', side_effect=_forbidden),
        patch.object(Path, 'open', side_effect=_forbidden),
        patch.object(SceneInputAdapter, 'encode', side_effect=_forbidden),
        patch.object(ArraySceneInput, 'from_scene',
                     wraps=ArraySceneInput.from_scene) as prepared,
    ):
        staged = stage_trajectory('a' * 64, 'fixture', original, [3, 10, 27])
    assert prepared.call_count == len(original)
    assert staged.entry.storage == 'sqlite'
    assert staged.entry.vocabulary_fingerprint is None
    raw = zlib.decompress(staged.content)
    assert staged.entry.compressed_bytes == len(staged.content) < staged.entry.uncompressed_bytes
    assert staged.entry.uncompressed_bytes == len(raw)
    assert staged.entry.sha256 == hashlib.sha256(raw).hexdigest()
    restored, orders = _decode(raw, None)
    assert len(restored) == len(original)
    assert orders == (3, 10, 27)
    assert staged.entry.payload_format == 'arrays-v1'
    assert staged.entry.trace_tokens is not None
    assert merged_vocabulary([staged.entry]) == Vocabulary.from_observations(
        step.observation for step in original)
    assert not list(tmp_path.iterdir())
    _persist(tmp_path, staged)
    verify_entry(tmp_path, staged.entry)  # Valid durable progress before vocabulary binding.
    with pytest.raises(ValueError, match='not finalized'):
        read_trajectory(tmp_path, staged.entry)
    assert [p.name for p in tmp_path.iterdir()] == [staging.DATABASE_NAME]


@pytest.mark.parametrize('grow', [False, True])
def test_sql_load_matches_legacy_writer_with_shared_identity_and_relation_remapping(
    tmp_path: Path, grow: bool,
) -> None:
    original = _steps()
    staged = stage_trajectory('a' * 64, 'fixture', original, [3, 10, 27])
    local = _persist(tmp_path, staged)
    vocabulary = local
    if grow:
        vocabulary = replace(local, categories={
            **local.categories,
            'context:boss': (*local.categories['context:boss'], '000_NEW_BOSS'),
            'choice:kind': (*local.categories['choice:kind'], 'CARD.000_NEW_SHARED'),
        }, relations=tuple(sorted((*local.relations, '000_new_relation'))),
            catalog_fingerprint='b' * 64)
        assert vocabulary.category_indices['card:kind'] != local.category_indices['card:kind']
        assert vocabulary.relations.index('owned_by') != local.relations.index('owned_by')
    with closing(sqlite3.connect(tmp_path / staging.DATABASE_NAME)) as connection, connection:
        register_vocabulary(connection, vocabulary)
        assert connection.execute('SELECT content FROM trajectory_blobs').fetchone()[0] == staged.content
    entry = replace(staged.entry, vocabulary_fingerprint=vocabulary.fingerprint())
    verify_entry(tmp_path, entry)
    expected_directory = tmp_path / 'expected'
    expected_directory.mkdir()
    expected = write_trajectory(expected_directory, entry.identity, entry.run_hash, original,
                                [3, 10, 27], vocabulary=vocabulary)
    restored = read_trajectory(tmp_path, entry)
    legacy = read_trajectory(expected_directory, expected)
    for source, step in zip(legacy, restored, strict=True):
        assert isinstance(source, TraceStep) and isinstance(step, ArrayTraceStep)
        assert_scene_equal(step.array_scene, array_trace_step(source, vocabulary).array_scene)
        assert step.action == source.action
    assert not list(tmp_path.glob('*.jsonl*'))


def test_sql_load_uses_arrays_without_prepared_json_roundtrip(tmp_path: Path) -> None:
    original = _steps()
    staged = stage_trajectory('a' * 64, 'fixture', original, [3, 10, 27])
    local = _persist(tmp_path, staged)
    vocabulary = replace(local, relations=tuple(sorted((*local.relations, '000_new_relation'))))
    with closing(sqlite3.connect(tmp_path / staging.DATABASE_NAME)) as connection, connection:
        register_vocabulary(connection, vocabulary)
    entry = replace(staged.entry, vocabulary_fingerprint=vocabulary.fingerprint())
    with (
        patch.object(PreparedSceneInput, 'from_dict', side_effect=_forbidden),
        patch.object(PreparedSceneInput, 'to_dict', side_effect=_forbidden),
        patch.object(PreparedSceneInput, '_payload', side_effect=_forbidden),
        patch('training.data.sql_cache._json', side_effect=_forbidden),
    ):
        restored = read_trajectory(tmp_path, entry)
    for step in restored:
        assert isinstance(step, ArrayTraceStep)
        assert step.array_scene.vocabulary_fingerprint == vocabulary.fingerprint()


def test_finalization_registers_only_vocabulary_and_never_decodes_or_rewrites_blobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = _steps()
    staged = stage_trajectory('a' * 64, 'fixture', original, [3, 10, 27])
    vocabulary = merged_vocabulary([staged.entry])
    with closing(sqlite3.connect(tmp_path / staging.DATABASE_NAME)) as connection:
        with connection:
            persist_staged_trajectory(connection, staged.entry, staged.content)
        statements: list[str] = []
        connection.set_trace_callback(statements.append)
        with monkeypatch.context() as guarded, connection:
            guarded.setattr(json, 'loads', _forbidden)
            guarded.setattr(staging, '_remap', _forbidden)
            guarded.setattr(staging, '_load_sql_entry', _forbidden)
            guarded.setattr(gzip, 'GzipFile', _forbidden)
            for owner, names in (
                (SceneInput, ('from_dict', 'to_dict', 'to_observation')),
                (SceneInputAdapter, ('encode',)),
                (Observation, ('validate',)),
                (ActionStructure, ('from_dict', 'align_demonstration')),
                (ActionSpace, ('from_structure',)),
                (PreparedSceneInput, ('from_dict', 'from_scene', 'validate_scene')),
                (PreparedGroup, ('from_dict',)),
                (PreparedNumber, ('from_dict', 'from_numbers')),
                (Vocabulary, ('from_observations',)),
            ):
                for name in names:
                    guarded.setattr(owner, name, _forbidden)
            register_vocabulary(connection, vocabulary)
            entry = replace(staged.entry, vocabulary_fingerprint=vocabulary.fingerprint())
        assert not any('trajectory_blobs' in sql for sql in statements
                       if not sql.startswith(('CREATE TABLE IF NOT EXISTS', 'PRAGMA table_info')))
        assert connection.execute('SELECT content FROM trajectory_blobs').fetchone()[0] == staged.content
    assert len(read_trajectory(tmp_path, entry)) == len(original)


def test_blob_and_source_status_share_caller_transaction(tmp_path: Path) -> None:
    staged = stage_trajectory('a' * 64, 'fixture', _steps(), [3, 10, 27])
    with closing(sqlite3.connect(tmp_path / staging.DATABASE_NAME)) as connection:
        connection.execute('CREATE TABLE source_status (identity TEXT PRIMARY KEY)')
        connection.execute('BEGIN')
        persist_staged_trajectory(connection, staged.entry, staged.content)
        connection.execute('INSERT INTO source_status VALUES (?)', (staged.entry.identity,))
        assert connection.in_transaction
        connection.rollback()
        assert connection.execute('SELECT count(*) FROM source_status').fetchone()[0] == 0
        # CREATE TABLE participates in the explicit transaction too.
        assert connection.execute("SELECT name FROM sqlite_master WHERE name='trajectory_blobs'").fetchone() is None
        with connection:
            persist_staged_trajectory(connection, staged.entry, staged.content)
            connection.execute('INSERT INTO source_status VALUES (?)', (staged.entry.identity,))
    verify_entry(tmp_path, staged.entry)


@pytest.mark.parametrize('damage', ['change', 'truncate', 'append', 'missing', 'identity', 'length'])
def test_external_sql_corruption_is_rejected(tmp_path: Path, damage: str) -> None:
    staged = stage_trajectory('a' * 64, 'fixture', _steps(), [3, 10, 27])
    vocabulary = _persist(tmp_path, staged)
    entry = replace(staged.entry, vocabulary_fingerprint=vocabulary.fingerprint())
    with closing(sqlite3.connect(tmp_path / staging.DATABASE_NAME)) as connection, connection:
        if damage == 'missing':
            connection.execute('DELETE FROM trajectory_blobs')
        elif damage == 'identity':
            connection.execute("UPDATE trajectory_blobs SET run_hash='other'")
        elif damage == 'length':
            connection.execute('UPDATE trajectory_blobs SET bytes=bytes+1')
        else:
            content = staged.content
            content = (b'X' + content[1:] if damage == 'change' else
                       content[:-1] if damage == 'truncate' else content + b'\n')
            connection.execute('UPDATE trajectory_blobs SET content=?', (content,))
    with pytest.raises(ValueError, match='invalid SQL cache'):
        verify_entry(tmp_path, entry)
    with pytest.raises(ValueError, match='invalid SQL cache'):
        read_trajectory(tmp_path, entry)


@pytest.mark.parametrize('damage', [
    'header', 'footer', 'extra', 'missing', 'newline', 'raw-frame', 'prepared-frame',
    'prepared-checksum', 'category-id', 'relation-id', 'prepared-schema', 'prepared-vocabulary',
    'scene', 'references', 'branching', 'numeric', 'category-shape', 'location', 'entity-reference',
])
def test_malformed_payload_boundaries_fail_even_with_repaired_blob_hash(
    tmp_path: Path, damage: str,
) -> None:
    staged = _legacy_stage(tmp_path / 'legacy', _steps())
    lines = zlib.decompress(staged.content).splitlines(keepends=True)
    if damage == 'header':
        lines[0] = lines[0].replace(b'"identity":"a', b'"identity":"b', 1)
    elif damage == 'footer':
        lines[-1] = b'{"complete":999}\n'
    elif damage == 'extra':
        lines.append(b'{}\n')
    elif damage == 'missing':
        del lines[-2]
    elif damage == 'newline':
        lines[-1] = lines[-1][:-1]
    elif damage == 'raw-frame':
        lines[-3] = b'[]\n'
    elif damage == 'prepared-frame':
        lines[-2] = b'[]\n'
    elif damage in ('scene', 'references', 'branching'):
        record = json.loads(lines[-3])
        if damage == 'scene':
            record['scene'] = {}
        elif damage == 'references':
            record['references'] = []
        else:
            record['branching'] = [999999]
        lines[-3] = json.dumps(record, sort_keys=True, separators=(',', ':')).encode() + b'\n'
    else:
        prepared = json.loads(lines[-2])
        if damage == 'category-id':
            prepared['groups']['player']['categories'][0][0] = -1
        elif damage == 'relation-id':
            prepared['relations'][0][1] = -1
        elif damage == 'prepared-schema':
            prepared['schema'] = 'wrong'
        elif damage == 'numeric':
            prepared['groups']['player']['numbers']['hp']['status'][0] = 99
        elif damage == 'category-shape':
            prepared['groups']['player']['categories'][0] = []
        elif damage == 'location':
            prepared['groups']['player']['locations'][0] = 999999
        elif damage == 'entity-reference':
            prepared['references'][0] = prepared['references'][1]
        elif damage == 'prepared-checksum':
            prepared['sha256'] = 'b' * 64
        else:
            prepared['vocabulary_fingerprint'] = 'b' * 64
        if damage != 'prepared-checksum':
            del prepared['sha256']
            prepared['sha256'] = hashlib.sha256(json.dumps(
                prepared, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        lines[-2] = json.dumps(prepared, sort_keys=True, separators=(',', ':')).encode() + b'\n'
    content = zlib.compress(b''.join(lines), level=1)
    entry = _rehash(staged, content)
    altered = StagedTrajectory(entry, content)
    vocabulary = _persist(tmp_path, altered)
    entry = replace(entry, vocabulary_fingerprint=vocabulary.fingerprint())
    with pytest.raises(ValueError, match='invalid preprocessing cache'):
        read_trajectory(tmp_path, entry)


def test_bound_line_reads_reject_oversized_frames(tmp_path: Path,
                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    staged = _legacy_stage(tmp_path / 'legacy', _steps())
    vocabulary = _persist(tmp_path, staged)
    entry = replace(staged.entry, vocabulary_fingerprint=vocabulary.fingerprint())
    monkeypatch.setattr(staging, 'MAX_STAGE_LINE_BYTES', 10)
    with pytest.raises(ValueError, match='oversized staged'):
        read_trajectory(tmp_path, entry)


def test_missing_database_read_does_not_create_a_path(tmp_path: Path) -> None:
    staged = stage_trajectory('a' * 64, 'fixture', _steps(), [3, 10, 27])
    with pytest.raises(ValueError, match='invalid SQL cache'):
        verify_entry(tmp_path, staged.entry)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('damage', ['missing', 'hash', 'malformed'])
def test_global_vocabulary_is_independently_verified(tmp_path: Path, damage: str) -> None:
    staged = stage_trajectory('a' * 64, 'fixture', _steps(), [3, 10, 27])
    vocabulary = _persist(tmp_path, staged)
    entry = replace(staged.entry, vocabulary_fingerprint=vocabulary.fingerprint())
    with closing(sqlite3.connect(tmp_path / staging.DATABASE_NAME)) as connection, connection:
        if damage == 'missing':
            connection.execute('DELETE FROM trajectory_vocabularies')
        else:
            changed = json.dumps(asdict(replace(vocabulary, protocol='wrong'))).encode()
            connection.execute('UPDATE trajectory_vocabularies SET content=?',
                               (b'[]' if damage == 'malformed' else changed,))
    with pytest.raises(ValueError, match='invalid SQL cache'):
        read_trajectory(tmp_path, entry)


@pytest.mark.parametrize('storage', [None, True, 0, [], {}, 'staged-memory', 'staged-jsonl', 'pickle', ''])
def test_cache_entry_parser_rejects_unknown_storage(storage: object) -> None:
    staged = stage_trajectory('a' * 64, 'fixture', _steps(), [3, 10, 27])
    data = json.loads(json.dumps(staged.entry.to_dict()))
    data['storage'] = storage
    with pytest.raises(ValueError, match='storage'):
        CacheEntry.from_dict(data)


def test_storage_roundtrip_and_legacy_default() -> None:
    staged = stage_trajectory('a' * 64, 'fixture', _steps(), [3, 10, 27])
    assert CacheEntry.from_dict(json.loads(json.dumps(staged.entry.to_dict()))) == staged.entry
    legacy = json.loads(json.dumps(staged.entry.to_dict()))
    del legacy['storage']
    entry = CacheEntry.from_dict(legacy)
    assert entry.storage == 'gzip'
    assert entry.filename == entry.identity + '.jsonl.gz'
    assert CacheEntry.from_dict(json.loads(json.dumps(entry.to_dict()))) == entry


@pytest.mark.parametrize('orders', [[], [3], [3, 10, -1], [3, 10, True]])
def test_invalid_record_positions_fail_during_staging(orders: list[int]) -> None:
    with pytest.raises(ValueError, match='paired|record position'):
        stage_trajectory('a' * 64, 'fixture', _steps(), orders)


def test_empty_stage_rejected() -> None:
    with pytest.raises(ValueError, match='nonempty'):
        stage_trajectory('a' * 64, 'fixture', (), ())
