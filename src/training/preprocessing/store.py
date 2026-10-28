"""Transactional index for prepared trajectories, provenance and terminal failures."""

import json
import sqlite3
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from training.data.cache import CacheEntry, preprocessing_version

DATABASE_NAME = 'preprocessing.sqlite3'
FORMAT = 'autospire-prepared-training-v1'
_SCHEMA = 1
SOURCE_VALIDATION_VERSION = 'retained-source-admission-v1'
VALIDATION_VERSION = 'prepared-training-validation-v1'


def source_validation_version() -> str:
    """Bump when source admission or retained-record validation semantics change."""
    return SOURCE_VALIDATION_VERSION


def versions() -> dict[str, Any]:
    """Declared compatibility versions, independent of implementation source."""
    return dict(preprocessing=preprocessing_version(),
                source_validation=source_validation_version(), validation=VALIDATION_VERSION)


def _is_sha256(value: object) -> bool:
    return (isinstance(value, str) and len(value) == 64 and
            all(character in '0123456789abcdef' for character in value))


def compatible_versions(saved: object, current: dict[str, Any]) -> bool:
    """Read existing finalized snapshots while moving to declared versions.

    The SHA fields in the original format described implementation provenance.
    They map only to these first declared versions; future semantic bumps still
    invalidate both old snapshots and newly generated data. Action structure v1
    is also readable as v2 with conservative unknown selection order; that
    explicit pair never authorizes a later action schema or other input change.
    """
    if not isinstance(saved, dict):
        return False
    old = dict(saved)
    inputs = old.get('preprocessing')
    if not isinstance(inputs, dict):
        return False
    inputs = dict(inputs)
    if 'implementation' in inputs:
        if not _is_sha256(inputs.pop('implementation')):
            return False
    if _is_sha256(inputs.get('reference_layout')):
        inputs['reference_layout'] = 'scene-reference-order-v1'
    current_inputs = current.get('preprocessing')
    if (isinstance(current_inputs, dict)
            and inputs.get('actions') == 'autospire-action-structure-v1'
            and current_inputs.get('actions') == 'autospire-action-structure-v2'):
        # The v2 reader validates v1 payloads and supplies unknown order. Do not
        # replace this literal pair with a general current-version upgrade.
        inputs['actions'] = 'autospire-action-structure-v2'
    old['preprocessing'] = inputs
    for key, initial in (('validation', 'prepared-training-validation-v1'),
                         ('source_validation', 'retained-source-admission-v1')):
        if _is_sha256(old.get(key)) or (key == 'source_validation' and key not in old):
            old[key] = initial
    return old == current


def encode(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


@contextmanager
def connect(output: Path, *, readonly: bool = True) -> Iterator[sqlite3.Connection]:
    database = output / DATABASE_NAME
    try:
        with closing(sqlite3.connect(database.resolve().as_uri() +
                                    ('?mode=ro' if readonly else '?mode=rw'),
                                    uri=True, timeout=30)) as connection, connection:
            if connection.execute('PRAGMA user_version').fetchone()[0] != _SCHEMA:
                raise ValueError('unsupported preprocessing SQL schema; rebuild the dataset')
            yield connection
    except sqlite3.Error as exc:
        raise ValueError(f'cannot access preprocessing database {database}: {exc}') from exc


def initialize(output: Path) -> None:
    # Caller holds the directory lock. A transaction also makes crash recovery safe.
    with closing(sqlite3.connect(output / DATABASE_NAME)) as connection, connection:
        if connection.execute('PRAGMA user_version').fetchone()[0] not in (0, _SCHEMA):
            raise ValueError('unsupported preprocessing SQL schema; rebuild the dataset')
        connection.execute('CREATE TABLE IF NOT EXISTS metadata '
                           '(key TEXT PRIMARY KEY NOT NULL, value TEXT NOT NULL)')
        connection.execute('CREATE TABLE IF NOT EXISTS trajectories ('
                           'run_hash TEXT PRIMARY KEY NOT NULL, identity TEXT NOT NULL, '
                           'row TEXT NOT NULL, provenance TEXT NOT NULL, '
                           'state TEXT NOT NULL, entry TEXT, error TEXT, reused INTEGER NOT NULL)')
        connection.execute(f'PRAGMA user_version = {_SCHEMA}')


def metadata(connection: sqlite3.Connection) -> dict[str, Any]:
    return {key: json.loads(value) for key, value in connection.execute('SELECT key,value FROM metadata')}


def set_metadata(connection: sqlite3.Connection, data: dict[str, Any]) -> None:
    connection.executemany('INSERT INTO metadata(key,value) VALUES (?,?) '
                           'ON CONFLICT(key) DO UPDATE SET value=excluded.value',
                           [(key, encode(value)) for key, value in data.items()])


def records(connection: sqlite3.Connection) -> list[dict[str, Any]]:
    return [dict(run_hash=key, identity=identity, row=json.loads(row),
                 provenance=json.loads(provenance), state=state,
                 entry=None if entry is None else json.loads(entry), error=error, reused=bool(reused))
            for key, identity, row, provenance, state, entry, error, reused in connection.execute(
                'SELECT run_hash,identity,row,provenance,state,entry,error,reused '
                'FROM trajectories ORDER BY run_hash')]


def admission_cache(output: Path, expected_versions: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Read successful evidence only from a finalized, content-checked SQL snapshot."""
    from training.preprocessing.loading import index_fingerprint

    if not (output / DATABASE_NAME).exists():
        return {}
    with connect(output) as connection:
        connection.execute('BEGIN')
        meta = metadata(connection)
        if (meta.get('format') != FORMAT or not compatible_versions(meta.get('versions'), expected_versions)
                or not meta.get('complete') or not meta.get('finalized')):
            return {}
        items = records(connection)
        if meta.get('index_fingerprint') != index_fingerprint(items):
            raise ValueError('prepared SQL index content changed; rebuild in a new directory')
    return {item['run_hash']: item for item in items if item['state'] == 'succeeded'}


def put(connection: sqlite3.Connection, item: dict[str, Any]) -> None:
    """Publish a success and its complete provenance/CacheEntry in one transaction."""
    connection.execute('INSERT OR REPLACE INTO trajectories VALUES (?,?,?,?,?,?,?,?)', (
        item['run_hash'], item['identity'], encode(item['row']), encode(item['provenance']),
        item['state'], None if item.get('entry') is None else encode(item['entry']),
        item.get('error'), int(item.get('reused', False))))


def summary(items: Sequence[dict[str, Any]]) -> dict[str, int]:
    """Compute counters without allocating report rows or copying provenance."""
    counts = Counter(item['state'] for item in items)
    return dict(sources=len(items), total=len(items), eligible=counts['pending'] +
                counts['succeeded'] + counts['failed'], succeeded=counts['succeeded'],
                failed=counts['failed'], pending=counts['pending'],
                completed=counts['succeeded'] + counts['failed'],
                unpublished=counts['unpublished'], excluded=counts['excluded'],
                reused=sum(bool(item.get('reused')) for item in items),
                steps=sum(item['entry']['steps'] for item in items if item.get('entry') is not None))


def report(meta: dict[str, Any], items: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rows = [dict(item['row'], status=item['state'], error=item.get('error'),
                 reason=item['row'].get('exclusion_reason'),
                 identity=item['identity'], provenance=item['provenance'],
                 reused=item.get('reused', False),
                 steps=0 if item.get('entry') is None else item['entry']['steps']) for item in items]
    return dict(format=FORMAT, complete=bool(meta.get('complete')), phase=meta.get('phase', 'checking'),
                output=meta.get('output'), fingerprint=meta.get('identity'), rows=rows,
                summary=summary(items))


def status(output: Path) -> dict[str, Any]:
    """Read one SQL snapshot without starting replay or accessing original sources."""
    with connect(output) as connection:
        connection.execute('BEGIN')
        meta, items = metadata(connection), records(connection)
    if meta.get('format') != FORMAT:
        raise ValueError('invalid prepared training index; rebuild the dataset')
    return report(meta, items)


def entry_from_item(item: dict[str, Any]) -> CacheEntry:
    # to_dict() contains tuples before publication; its wire contract is JSON arrays.
    entry = CacheEntry.from_dict(json.loads(encode(item['entry'])))
    # item.identity pins source admission; the shard identity also pins vocabulary packing.
    if entry.run_hash != item['run_hash']:
        raise ValueError('prepared trajectory identity mismatch; rebuild the dataset')
    return entry
