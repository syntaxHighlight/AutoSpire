"""SQL compression preserves raw identities and rejects invalid blob transports."""

import hashlib
import json
import sqlite3
import sys
import zlib
from collections.abc import Iterator
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import patch

import pytest

from game.actions import ActionSpace
from game.observation import ObservationAdapter
from policy.scene_trace import ArrayTraceStep, TraceStep, array_trace_step
from tests.training.data.test_binary_cache import assert_scene_equal
from tests.training.preprocessing.test_staging import _legacy_stage
from training.data.binary_cache import _decode
from training.data.cache import (
    CacheEntry,
    _json,
    merged_vocabulary,
    read_trajectory,
    verify_entry,
)
from training.data.sql_cache import (
    DATABASE_NAME,
    StagedTrajectory,
    compress_sql_content,
    persist_staged_trajectory,
    read_sql_records,
    register_vocabulary,
    stage_trajectory,
    verify_sql_entry,
)


@pytest.fixture(scope='module')
def steps() -> tuple[TraceStep, ...]:
    result = []
    for name in ('card-selection', 'map', 'combat-extended'):
        fixture = json.loads((Path(__file__).parents[2] /
                              f'fixtures/protocol/{name}.json').read_bytes())
        observation = ObservationAdapter(game_build='24724944', ascension=0).encode(fixture['before'])
        space = ActionSpace.from_response(fixture['before'])
        action = tuple(fixture['action']) if 'action' in fixture else next(iter(space.commands))
        result.append(TraceStep(observation, space, action))
    return tuple(result)


@pytest.fixture(scope='module')
def staged(steps: tuple[TraceStep, ...]) -> StagedTrajectory:
    return stage_trajectory('a' * 64, 'fixture', steps, [3, 10, 27])


@pytest.fixture
def connection(tmp_path: Path) -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(tmp_path / DATABASE_NAME)) as connection:
        yield connection


def _persist(connection: sqlite3.Connection, staged: StagedTrajectory) -> CacheEntry:
    vocabulary = merged_vocabulary([staged.entry])
    with connection:
        persist_staged_trajectory(connection, staged.entry, staged.content)
        register_vocabulary(connection, vocabulary)
    return replace(staged.entry, vocabulary_fingerprint=vocabulary.fingerprint())


def _legacy(connection: sqlite3.Connection, staged: StagedTrajectory) -> CacheEntry:
    raw = zlib.decompress(staged.content)
    entry = replace(staged.entry, compressed_bytes=len(raw))
    vocabulary = merged_vocabulary([entry])
    with connection:
        connection.execute('CREATE TABLE trajectory_blobs ('
                           'identity TEXT PRIMARY KEY NOT NULL, run_hash TEXT NOT NULL, '
                           'sha256 TEXT NOT NULL, bytes INTEGER NOT NULL, steps INTEGER NOT NULL, '
                           'content BLOB NOT NULL)')
        connection.execute('INSERT INTO trajectory_blobs VALUES (?,?,?,?,?,?)',
                           (entry.identity, entry.run_hash, entry.sha256, len(raw), entry.steps, raw))
        connection.execute('CREATE TABLE trajectory_vocabularies ('
                           'fingerprint TEXT PRIMARY KEY NOT NULL, content BLOB NOT NULL)')
        connection.execute('INSERT INTO trajectory_vocabularies VALUES (?,?)',
                           (vocabulary.fingerprint(), _json(asdict(vocabulary))))
    return replace(entry, vocabulary_fingerprint=vocabulary.fingerprint())


def test_stage_and_persist_compress_level_one_with_raw_hash_and_explicit_schema(
    tmp_path: Path, connection: sqlite3.Connection, staged: StagedTrajectory,
    steps: tuple[TraceStep, ...],
) -> None:
    raw = zlib.decompress(staged.content)
    assert staged.content == zlib.compress(raw, level=1)
    assert staged.entry.storage == 'sqlite'
    assert staged.entry.sha256 == hashlib.sha256(raw).hexdigest()
    assert staged.entry.compressed_bytes == len(staged.content) < len(raw)
    assert staged.entry.uncompressed_bytes == len(raw)
    assert staged == stage_trajectory('a' * 64, 'fixture', steps, [3, 10, 27])
    assert not list(tmp_path.glob('*.jsonl*'))
    connection.execute('PRAGMA user_version=7')
    entry = _persist(connection, staged)
    row = connection.execute('SELECT codec,bytes,uncompressed_bytes,sha256,content '
                             'FROM trajectory_blobs').fetchone()
    assert row == ('zlib', len(staged.content), len(raw), staged.entry.sha256, staged.content)
    assert connection.execute('PRAGMA user_version').fetchone() == (7,)
    verify_sql_entry(tmp_path, staged.entry)
    assert _decode(raw, None)[1] == (3, 10, 27)
    restored = read_trajectory(tmp_path, entry)
    for expected, actual in zip(steps, restored, strict=True):
        assert isinstance(actual, ArrayTraceStep)
        assert actual.action == expected.action
        assert_scene_equal(actual.array_scene,
            array_trace_step(expected, merged_vocabulary([entry])).array_scene)


def test_compression_helper_retains_identity_raw_hash_and_caller_binding(
    staged: StagedTrajectory,
) -> None:
    raw = zlib.decompress(staged.content)
    entry = replace(staged.entry, compressed_bytes=len(raw), vocabulary_fingerprint='b' * 64)
    with patch('training.data.sql_cache.hashlib.sha256', side_effect=AssertionError('hash')):
        result = compress_sql_content(entry, raw)
    assert result.content == staged.content
    assert result.entry == replace(entry, compressed_bytes=len(staged.content))


@pytest.mark.parametrize('damage', ['size', 'storage', 'steps'])
def test_compression_helper_rejects_invalid_raw_metadata(
    staged: StagedTrajectory, damage: str,
) -> None:
    entry = staged.entry
    if damage == 'size':
        entry = replace(entry, uncompressed_bytes=entry.uncompressed_bytes + 1)
    elif damage == 'storage':
        entry = replace(entry, storage='gzip')
    else:
        entry = replace(entry, steps=0)
    with pytest.raises(ValueError, match='SQL trajectory'):
        compress_sql_content(entry, zlib.decompress(staged.content))


def test_legacy_raw_is_readable_without_changing_database(
    tmp_path: Path, connection: sqlite3.Connection, staged: StagedTrajectory,
    steps: tuple[TraceStep, ...],
) -> None:
    staged = _legacy_stage(tmp_path / 'legacy', steps)
    entry = _legacy(connection, staged)
    before = (tmp_path / DATABASE_NAME).read_bytes()
    verify_sql_entry(tmp_path, entry)
    restored = read_trajectory(tmp_path, entry)
    assert tuple(step.observation for step in restored) == tuple(step.observation for step in steps)
    assert tuple(step.action for step in restored) == tuple(step.action for step in steps)
    assert [row['record'] for row in read_sql_records(tmp_path, entry)] == [3, 10, 27]
    assert (tmp_path / DATABASE_NAME).read_bytes() == before


@pytest.mark.parametrize('operation', ['persist', 'vocabulary'])
def test_legacy_schema_rejects_writes_without_automatic_migration(
    tmp_path: Path, connection: sqlite3.Connection, staged: StagedTrajectory, operation: str,
) -> None:
    _legacy(connection, staged)
    before = (tmp_path / DATABASE_NAME).read_bytes()
    with pytest.raises(ValueError, match='read-only.*explicit migration'), connection:
        if operation == 'persist':
            persist_staged_trajectory(connection, staged.entry, staged.content)
        else:
            register_vocabulary(connection, merged_vocabulary([staged.entry]))
    assert (tmp_path / DATABASE_NAME).read_bytes() == before


@pytest.mark.parametrize('damage', [
    'bytes', 'raw-size', 'codec', 'explicit-raw', 'missing-codec', 'blob-length',
    'truncated', 'trailing', 'concatenated', 'oversize', 'short-raw', 'invalid-zlib', 'overflow-size',
])
def test_invalid_transports_are_rejected_on_read(
    tmp_path: Path, connection: sqlite3.Connection, staged: StagedTrajectory, damage: str,
) -> None:
    entry = _persist(connection, staged)
    with connection:
        if damage == 'bytes':
            connection.execute('UPDATE trajectory_blobs SET bytes=bytes+1')
        elif damage == 'raw-size':
            connection.execute('UPDATE trajectory_blobs SET uncompressed_bytes=uncompressed_bytes+1')
        elif damage == 'overflow-size':
            entry = replace(entry, uncompressed_bytes=sys.maxsize)
            connection.execute('UPDATE trajectory_blobs SET uncompressed_bytes=?',
                               (entry.uncompressed_bytes,))
        elif damage in ('codec', 'explicit-raw'):
            connection.execute('UPDATE trajectory_blobs SET codec=?',
                               ('raw' if damage == 'explicit-raw' else 'gzip',))
        elif damage == 'missing-codec':
            connection.execute('ALTER TABLE trajectory_blobs DROP COLUMN codec')
        else:
            content = staged.content
            if damage in ('truncated', 'blob-length'):
                content = content[:-1]
            elif damage == 'trailing':
                content += b'trailing'
            elif damage == 'concatenated':
                content += zlib.compress(b'second stream')
            elif damage == 'oversize':
                content = zlib.compress(b'x' * (entry.uncompressed_bytes + 100_000))
            elif damage == 'short-raw':
                content = zlib.compress(b'short')
            else:
                content = b'invalid zlib'
            connection.execute('UPDATE trajectory_blobs SET content=?', (content,))
            if damage != 'blob-length':
                entry = replace(entry, compressed_bytes=len(content))
                connection.execute('UPDATE trajectory_blobs SET bytes=?', (len(content),))
    for read in (verify_sql_entry, read_trajectory):
        with pytest.raises(ValueError, match='invalid SQL cache'):
            read(tmp_path, entry)


@pytest.mark.parametrize('damage', ['metadata', 'compressed-length', 'codec'])
def test_metadata_and_compressed_length_are_checked_before_decompression(
    tmp_path: Path, connection: sqlite3.Connection, staged: StagedTrajectory, damage: str,
) -> None:
    entry = _persist(connection, staged)
    with connection:
        if damage == 'metadata':
            connection.execute("UPDATE trajectory_blobs SET run_hash='other'")
        elif damage == 'codec':
            connection.execute("UPDATE trajectory_blobs SET codec='other'")
        else:
            connection.execute('UPDATE trajectory_blobs SET content=?', (staged.content[:-1],))
    with patch('training.data.sql_cache.zlib.decompressobj', side_effect=AssertionError('too early')):
        with pytest.raises(ValueError, match='invalid SQL cache'):
            verify_sql_entry(tmp_path, entry)


def test_persist_writes_staged_content_without_decompression_or_hashing(
    tmp_path: Path, connection: sqlite3.Connection, staged: StagedTrajectory,
) -> None:
    with (
        patch('training.data.sql_cache.zlib.decompressobj', side_effect=AssertionError('decompress')),
        patch('training.data.sql_cache.hashlib.sha256', side_effect=AssertionError('hash')),
    ):
        persist_staged_trajectory(connection, staged.entry, staged.content)
        connection.commit()
    assert connection.execute('SELECT sha256,content FROM trajectory_blobs').fetchone() == (
        staged.entry.sha256, staged.content)
    verify_entry(tmp_path, staged.entry)


@pytest.mark.parametrize('legacy', [False, True])
def test_normal_read_skips_raw_sha_but_explicit_verification_checks_it(
    tmp_path: Path, connection: sqlite3.Connection, staged: StagedTrajectory,
    steps: tuple[TraceStep, ...], legacy: bool,
) -> None:
    entry = _legacy(connection, staged) if legacy else _persist(connection, staged)
    entry = replace(entry, sha256='b' * 64)
    with connection:
        connection.execute('UPDATE trajectory_blobs SET sha256=?', (entry.sha256,))
    restored = read_trajectory(tmp_path, entry)
    assert tuple(step.action for step in restored) == tuple(step.action for step in steps)
    with pytest.raises(ValueError, match='hash or length mismatch'):
        verify_entry(tmp_path, entry)


@pytest.mark.parametrize('damage', ['compressed-length', 'raw-size', 'steps', 'storage'])
def test_persist_rejects_inconsistent_metadata_before_any_schema_write(
    connection: sqlite3.Connection, staged: StagedTrajectory, damage: str,
) -> None:
    entry = staged.entry
    if damage == 'compressed-length':
        entry = replace(entry, compressed_bytes=entry.compressed_bytes + 1)
    elif damage == 'raw-size':
        entry = replace(entry, uncompressed_bytes=0)
    elif damage == 'steps':
        entry = replace(entry, steps=0)
    else:
        entry = replace(entry, storage='gzip')
    with pytest.raises(ValueError, match='SQL trajectory'):
        persist_staged_trajectory(connection, entry, staged.content)
    assert connection.execute('SELECT name FROM sqlite_master').fetchall() == []


def test_semantic_scene_validation_survives_repaired_transport(
    tmp_path: Path, connection: sqlite3.Connection, steps: tuple[TraceStep, ...],
) -> None:
    staged = _legacy_stage(tmp_path / 'legacy', steps)
    lines = zlib.decompress(staged.content).splitlines(keepends=True)
    record = json.loads(lines[1])
    record['references'] = []
    lines[1] = _json(record)
    raw = b''.join(lines)
    entry = replace(staged.entry, sha256=hashlib.sha256(raw).hexdigest(), uncompressed_bytes=len(raw))
    entry = _persist(connection, compress_sql_content(entry, raw))
    verify_sql_entry(tmp_path, entry)
    with pytest.raises(ValueError, match='record 3:.*references mismatch'):
        read_trajectory(tmp_path, entry)
