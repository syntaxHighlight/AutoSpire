"""Per-trajectory zlib SQLite blobs with vocabulary binding at read time.

Each source is committed with its index row in the caller's transaction. Corpus
finalization registers only a vocabulary. New blobs contain contiguous arrays;
the JSONL reader remains available for explicitly migrated legacy caches.
"""

import hashlib
import json
import sqlite3
import zlib
from collections.abc import Iterator, Sequence
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from io import BytesIO
from pathlib import Path

from encoding.prepared import PreparedSceneInput
from encoding.vocabulary import LAYOUTS, Vocabulary
from policy.trace_input import TraceStep, array_trace_step
from training.batching import TRACE_LAYOUT, trajectory_length
from training.data.binary_cache import encode_binary_trajectory
from training.data.cache import (
    CacheEntry,
    _json,
    _step_inputs,
)

DATABASE_NAME = 'preprocessing.sqlite3'
STAGING_SCHEMA = 'autospire-sql-trajectories-v1'
MAX_STAGE_LINE_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class StagedTrajectory:
    entry: CacheEntry
    content: bytes


def _object(value: object) -> dict[str, object]:
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError('invalid staged object frame')
    return {key: item for key, item in value.items()}


def _array(value: object) -> list[object]:
    if not isinstance(value, list):
        raise ValueError('invalid staged array frame')
    return list(value)


def _strings(value: object) -> tuple[str, ...]:
    result = []
    for item in _array(value):
        if not isinstance(item, str):
            raise ValueError('invalid staged vocabulary value')
        result.append(item)
    return tuple(result)


def _vocabulary(value: object) -> Vocabulary:
    data = _object(value)
    protocol, build, catalog = data['protocol'], data['game_build'], data['catalog_fingerprint']
    if (not isinstance(protocol, str) or not isinstance(build, str) or
            (catalog is not None and not isinstance(catalog, str))):
        raise ValueError('invalid staged vocabulary metadata')
    return Vocabulary({key: _strings(values)
                       for key, values in _object(data['categories']).items()},
                      _strings(data['relations']), protocol, build, catalog)


def _line(value: object) -> bytes:
    content = _json(value)
    if len(content) > MAX_STAGE_LINE_BYTES:
        raise ValueError('oversized staged trajectory record')
    return content


def stage_trajectory(key: str, run_hash: str, steps: Sequence[TraceStep],
                     orders: Sequence[int]) -> StagedTrajectory:
    """Prepare native steps once against a local vocabulary, wholly in memory."""
    if not steps or len(steps) != len(orders):
        raise ValueError('staging requires nonempty, paired steps and record positions')
    if any(type(order) is not int or order < 0 for order in orders):
        raise ValueError('invalid original record position')
    if any(not isinstance(step, TraceStep) for step in steps):
        raise ValueError('staging requires native TraceStep inputs')
    local = Vocabulary.from_observations(step.observation for step in steps)
    base = Vocabulary.from_observations(())
    categories = {field: tuple(value for value in values
                               if value not in base.categories.get(field, ()))
                  for field, values in local.categories.items()}
    arrays = []
    for step in steps:
        scene, structure, path, references = _step_inputs(step)
        arrays.append(array_trace_step(replace(step, scene=scene, structure=structure,
                                              demonstration=path, reference_table=references), local))
    content = encode_binary_trajectory(arrays, orders, local)
    compressed = zlib.compress(content, level=1)
    entry = CacheEntry(key, run_hash, hashlib.sha256(content).hexdigest(), len(compressed),
                       len(content), len(steps),
                       {field: values for field, values in categories.items() if values},
                       tuple(value for value in local.relations if value not in base.relations),
                       storage='sqlite', payload_format='arrays-v1',
                       trace_tokens=trajectory_length(arrays), trace_layout=TRACE_LAYOUT)
    return StagedTrajectory(entry, compressed)


def compress_sql_content(entry: CacheEntry, raw: bytes) -> StagedTrajectory:
    """Compress caller-verified raw content, retaining identity, SHA and vocabulary binding.

    One-time migrations control vocabulary rebinding themselves. Only the stored
    byte count changes here; the caller has already checked the original raw SHA.
    """
    if entry.storage != 'sqlite':
        raise ValueError('SQL trajectory requires sqlite storage')
    if len(raw) != entry.uncompressed_bytes or not raw or entry.steps <= 0:
        raise ValueError('SQL trajectory content length mismatch')
    content = zlib.compress(raw, level=1)
    return StagedTrajectory(replace(entry, compressed_bytes=len(content)), content)


def _remapping(local: Vocabulary, target: Vocabulary
               ) -> tuple[dict[str, dict[int, int]], dict[int, int]]:
    if (local.protocol, local.game_build) != (target.protocol, target.game_build):
        raise ValueError('staged vocabulary version mismatch')
    categories = {}
    for field, indices in local.category_indices.items():
        destination = target.category_indices.get(field, {})
        if any(value not in destination for value in indices):
            raise ValueError(f'target vocabulary is missing staged category: {field}')
        # Shared semantic identities use the global identity table, not each
        # field's tuple offsets. These local IDs may therefore be sparse.
        categories[field] = {index: destination[value] for value, index in indices.items()}
    relations = {value: index for index, value in enumerate(target.relations)}
    if any(value not in relations for value in local.relations):
        raise ValueError('target vocabulary is missing staged relation')
    return categories, {index: relations[value] for index, value in enumerate(local.relations)}


def _mapped(value: object, indices: dict[int, int]) -> int:
    if type(value) is not int or value not in indices:
        raise ValueError('invalid staged ID frame')
    return indices[value]


def _remap(payload: dict[str, object], categories: dict[str, dict[int, int]],
           relations: dict[int, int], local_fingerprint: str, fingerprint: str
           ) -> PreparedSceneInput:
    # Validate the external local payload once, including its original checksum,
    # numeric semantics and entity layout. Remap the validated values directly:
    # no global JSON payload or replacement checksum is needed in memory.
    prepared = PreparedSceneInput.from_dict(payload)
    if prepared.vocabulary_fingerprint != local_fingerprint:
        raise ValueError('staged prepared vocabulary mismatch')
    groups = {
        kind: replace(group, categories=tuple(
            tuple(_mapped(cell, categories[f'{kind}:{field}'])
                  for field, cell in zip(LAYOUTS[kind].categories, row, strict=True))
            for row in group.categories))
        for kind, group in prepared.groups.items()
    }
    edges = tuple((source, _mapped(relation, relations), target)
                  for source, relation, target in prepared.relations)
    return replace(prepared, vocabulary_fingerprint=fingerprint, groups=groups, relations=edges)


def _verify_content(entry: CacheEntry, content: bytes) -> None:
    if entry.storage != 'sqlite':
        raise ValueError('SQL trajectory requires sqlite storage')
    if (type(entry.uncompressed_bytes) is not int or entry.uncompressed_bytes <= 0 or
            type(entry.steps) is not int or entry.steps <= 0 or
            len(content) != entry.uncompressed_bytes or
            hashlib.sha256(content).hexdigest() != entry.sha256):
        raise ValueError('SQL trajectory content hash or length mismatch')


def _decode_content(entry: CacheEntry, content: bytes, *, codec: str) -> bytes:
    if (type(entry.compressed_bytes) is not int or entry.compressed_bytes <= 0 or
            type(entry.uncompressed_bytes) is not int or entry.uncompressed_bytes <= 0 or
            len(content) != entry.compressed_bytes):
        raise ValueError('SQL trajectory compressed or uncompressed length mismatch')
    if codec == 'raw':  # Only selected for a legacy table without codec/size columns.
        raw = content
    elif codec == 'zlib':
        decoder = zlib.decompressobj()
        try:
            raw = decoder.decompress(content, entry.uncompressed_bytes + 1)
        except (zlib.error, OverflowError) as error:
            raise ValueError(f'invalid SQL trajectory zlib content: {error}') from error
        if len(raw) > entry.uncompressed_bytes or decoder.unconsumed_tail:
            raise ValueError('oversized SQL trajectory zlib content')
        if not decoder.eof or decoder.unused_data:
            raise ValueError('truncated or trailing SQL trajectory zlib content')
    else:
        raise ValueError('unknown SQL trajectory codec')
    if len(raw) != entry.uncompressed_bytes:
        raise ValueError('SQL trajectory uncompressed length mismatch')
    return raw


def _blob_columns(connection: sqlite3.Connection) -> set[str]:
    return {row[1] for row in connection.execute('PRAGMA table_info(trajectory_blobs)')}


def _schema(connection: sqlite3.Connection) -> None:
    columns = _blob_columns(connection)
    if columns and not {'codec', 'uncompressed_bytes'} <= columns:
        raise ValueError('legacy SQL trajectory schema is read-only; explicit migration required')
    connection.execute('CREATE TABLE IF NOT EXISTS trajectory_blobs ('
                       'identity TEXT PRIMARY KEY NOT NULL, run_hash TEXT NOT NULL, '
                       'sha256 TEXT NOT NULL, bytes INTEGER NOT NULL, '
                       'uncompressed_bytes INTEGER NOT NULL, steps INTEGER NOT NULL, '
                       'codec TEXT NOT NULL, content BLOB NOT NULL)')
    connection.execute('CREATE TABLE IF NOT EXISTS trajectory_vocabularies ('
                       'fingerprint TEXT PRIMARY KEY NOT NULL, content BLOB NOT NULL)')


def persist_staged_trajectory(connection: sqlite3.Connection, entry: CacheEntry,
                              content: bytes) -> None:
    """Write a staged blob directly, leaving commit/rollback to the caller."""
    if entry.storage != 'sqlite':
        raise ValueError('SQL trajectory requires sqlite storage')
    if (len(content) != entry.compressed_bytes or not content or
            entry.uncompressed_bytes <= 0 or entry.steps <= 0):
        raise ValueError('SQL trajectory content length mismatch')
    if entry.vocabulary_fingerprint is not None:
        raise ValueError('persist requires an unbound SQL trajectory')
    _schema(connection)
    connection.execute('INSERT OR REPLACE INTO trajectory_blobs '
                       '(identity,run_hash,sha256,bytes,uncompressed_bytes,steps,codec,content) '
                       'VALUES (?,?,?,?,?,?,?,?)',
                       (entry.identity, entry.run_hash, entry.sha256, len(content),
                        entry.uncompressed_bytes, entry.steps, 'zlib', content))


def register_vocabulary(connection: sqlite3.Connection, vocabulary: Vocabulary) -> None:
    """Bind a global vocabulary without reading or rewriting any source blob."""
    _schema(connection)
    connection.execute('INSERT OR REPLACE INTO trajectory_vocabularies '
                       '(fingerprint,content) VALUES (?,?)',
                       (vocabulary.fingerprint(), _json(asdict(vocabulary))))


def _load_sql_entry(directory: Path, entry: CacheEntry, *, verify: bool = False
                    ) -> tuple[bytes, Vocabulary | None]:
    try:
        database = (directory / DATABASE_NAME).resolve().as_uri() + '?mode=ro'
        with closing(sqlite3.connect(database, uri=True, timeout=30)) as connection, connection:
            connection.execute('BEGIN')
            columns = _blob_columns(connection)
            compressed = {'codec', 'uncompressed_bytes'} <= columns
            if not compressed and columns & {'codec', 'uncompressed_bytes'}:
                raise ValueError('incomplete SQL trajectory codec schema')
            extra = ',codec,uncompressed_bytes' if compressed else ''
            row = connection.execute('SELECT run_hash,sha256,bytes,steps,content'
                                     + extra + ' FROM trajectory_blobs WHERE identity=?',
                                     (entry.identity,)).fetchone()
            if row is None or row[:4] != (entry.run_hash, entry.sha256, entry.compressed_bytes,
                                         entry.steps) or not isinstance(row[4], bytes) or any(
                    type(row[index]) is not int for index in (2, 3)):
                raise ValueError('SQL trajectory identity or metadata mismatch')
            if compressed and (row[5] != 'zlib' or type(row[6]) is not int or
                               row[6] != entry.uncompressed_bytes):
                raise ValueError('SQL trajectory codec or uncompressed metadata mismatch')
            content = _decode_content(entry, row[4], codec='zlib' if compressed else 'raw')
            if verify:
                _verify_content(entry, content)
            vocabulary = None
            if entry.vocabulary_fingerprint is not None:
                record = connection.execute('SELECT content FROM trajectory_vocabularies '
                                            'WHERE fingerprint=?',
                                            (entry.vocabulary_fingerprint,)).fetchone()
                if record is None or not isinstance(record[0], bytes):
                    raise ValueError('missing SQL trajectory vocabulary')
                vocabulary = _vocabulary(json.loads(record[0]))
                if vocabulary.fingerprint() != entry.vocabulary_fingerprint:
                    raise ValueError('SQL trajectory vocabulary fingerprint mismatch')
            return content, vocabulary
    except (sqlite3.Error, OSError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f'trajectory {entry.run_hash}: invalid SQL cache: {error}') from error


def verify_sql_entry(directory: Path, entry: CacheEntry) -> None:
    """Explicitly verify raw SHA as well as lengths, identity and vocabulary binding."""
    _load_sql_entry(directory, entry, verify=True)


def read_sql_records(directory: Path, entry: CacheEntry) -> Iterator[dict[str, object]]:
    """Yield remapped records for the shared external semantic decoder."""
    if entry.vocabulary_fingerprint is None:
        raise ValueError('SQL trajectory is not finalized: missing global vocabulary binding')
    content, vocabulary = _load_sql_entry(directory, entry)
    assert vocabulary is not None
    consumed = 0
    try:
        with BytesIO(content) as source:
            def line() -> bytes:
                nonlocal consumed
                raw = source.readline(min(MAX_STAGE_LINE_BYTES,
                                          entry.uncompressed_bytes - consumed) + 1)
                consumed += len(raw)
                if (not raw.endswith(b'\n') or len(raw) > MAX_STAGE_LINE_BYTES or
                        consumed > entry.uncompressed_bytes):
                    raise ValueError('truncated or oversized staged trajectory record')
                return raw

            header = _object(json.loads(line()))
            local = _vocabulary(header.pop('vocabulary'))
            if header != dict(format=STAGING_SCHEMA, identity=entry.identity,
                              run_hash=entry.run_hash, steps=entry.steps):
                raise ValueError('staged trajectory header mismatch')
            categories, relations = _remapping(local, vocabulary)
            local_fingerprint = local.fingerprint()
            fingerprint = vocabulary.fingerprint()
            for _ in range(entry.steps):
                raw = line()
                if not raw.startswith(b'{"action":') or not raw.endswith(b'}\n'):
                    raise ValueError('invalid staged raw record frame')
                record = _object(json.loads(raw))
                record['prepared'] = _remap(_object(json.loads(line())), categories, relations,
                                             local_fingerprint, fingerprint)
                yield record
            if (_object(json.loads(line())) != dict(complete=entry.steps) or source.read(1) or
                    consumed != entry.uncompressed_bytes):
                raise ValueError('incomplete or oversized staged trajectory')
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise ValueError(f'trajectory {entry.run_hash}: invalid SQL trajectory frames: {error}') from error
