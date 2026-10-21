"""Store batch JSON artifacts behind their existing logical filesystem paths.

Logical batch paths are SQL-only, including for missing records or databases.
Worker IPC and explicitly exported JSON remain ordinary files.
"""

import hashlib
import json
import os
import sqlite3
import tempfile
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Any

from replay.snapshot import atomic_json

DATABASE_NAME = 'replay.sqlite3'
_SCHEMA_VERSION = 1
_ROOT_FILES = frozenset({'run.json', 'status.json', 'regression.json'})
_IPC_FILES = frozenset({'package.json', 'job.json', 'result.json'})


def _location(path: Path) -> tuple[Path, str] | None:
    path = path.resolve()
    if path.suffix != '.json' or path.name in _IPC_FILES:
        return None
    # Root artifacts take precedence even when the batch directory itself has
    # a reserved name. Package keys cannot collide with root or IPC filenames.
    if path.name in _ROOT_FILES:
        return path.parent, path.name
    if path.parent.name in {'.candidates', 'initialization-history'}:
        output = path.parent.parent
    elif len(path.parents) >= 3 and path.parent.parent.name == 'packages':
        output = path.parents[2]
    else:
        return None
    return output, path.relative_to(output).as_posix()


@contextmanager
def _connection(database: Path, *, readonly: bool = False) -> Iterator[sqlite3.Connection]:
    # Each operation owns and closes its connection; no connection crosses threads.
    uri = database.resolve().as_uri() + ('?mode=ro' if readonly else '?mode=rw')
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=30)) as connection, connection:
            yield connection
    except sqlite3.Error as exc:
        raise ValueError(f'cannot access replay artifact database {database}: {exc}') from exc


def _validate(connection: sqlite3.Connection) -> None:
    version = connection.execute('PRAGMA user_version').fetchone()[0]
    if version != _SCHEMA_VERSION:
        raise ValueError(f'unsupported replay artifact schema version: {version}')
    columns = connection.execute('PRAGMA table_info(artifacts)').fetchall()
    if [(row[1], row[2], row[3], row[5]) for row in columns] != [
        ('path', 'TEXT', 1, 1), ('content', 'BLOB', 1, 0),
    ]:
        raise ValueError('invalid replay artifact schema: expected artifacts(path, content)')


def read_bytes(path: Path) -> bytes:
    """Read stored JSON bytes without creating a database."""
    location = _location(path)
    if location is not None:
        output, key = location
        database = output / DATABASE_NAME
        if not database.exists():
            raise FileNotFoundError(f'replay artifact database missing: {database}')
        with _connection(database, readonly=True) as connection:
            _validate(connection)
            row = connection.execute('SELECT content FROM artifacts WHERE path = ?', (key,)).fetchone()
        if row is None:
            raise FileNotFoundError(f'replay artifact missing from {database}: {key}')
        content = row[0]
        if not isinstance(content, bytes):
            raise ValueError(f'invalid replay artifact bytes in {database}: {key}')
        return content
    return path.read_bytes()


def read_json(path: Path) -> Any:
    """Read a logical batch artifact, or an ordinary JSON file."""
    return json.loads(read_bytes(path))


def exists(path: Path) -> bool:
    """Check SQL storage for batch artifacts and filesystem storage for other paths."""
    location = _location(path)
    if location is not None:
        output, key = location
        database = output / DATABASE_NAME
        if not database.exists():
            return False
        with _connection(database, readonly=True) as connection:
            _validate(connection)
            return connection.execute('SELECT 1 FROM artifacts WHERE path = ?', (key,)).fetchone() is not None
    return path.exists()


def content_hash(path: Path) -> str:
    """Hash exactly the bytes returned by read_bytes."""
    return hashlib.sha256(read_bytes(path)).hexdigest()


def write_json(path: Path, value: Any) -> None:
    """Publish a batch artifact transactionally; preserve ordinary JSON IPC writes."""
    location = _location(path)
    if location is None:
        atomic_json(path, value)
        return
    # Serialize before initialization so invalid values cannot change batch storage.
    content = (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')
    output, key = location
    _initialize_database(output)
    with _connection(output / DATABASE_NAME) as connection:
        connection.execute('BEGIN IMMEDIATE')
        _validate(connection)
        connection.execute('INSERT INTO artifacts(path, content) VALUES (?, ?) '
                           'ON CONFLICT(path) DO UPDATE SET content = excluded.content', (key, content))


def _initialize_database(output: Path) -> None:
    """Publish a complete schema atomically, without replacing concurrent writers."""
    database = output / DATABASE_NAME
    if database.exists():
        return  # The writer validates under its transaction before changing data.
    output.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix='.replay-init-', suffix='.sqlite3', dir=output)
    os.close(descriptor)
    temporary = Path(name)
    try:
        with _connection(temporary) as connection:
            connection.execute('BEGIN IMMEDIATE')
            connection.execute('CREATE TABLE artifacts ('
                               'path TEXT NOT NULL PRIMARY KEY, content BLOB NOT NULL)')
            connection.execute(f'PRAGMA user_version = {_SCHEMA_VERSION}')
        try:
            os.link(temporary, database)
        except FileExistsError:
            pass  # Another writer published first; use its authoritative database.
    finally:
        temporary.unlink(missing_ok=True)
