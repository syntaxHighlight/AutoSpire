"""SQL authority, schema and concurrent publication contracts for batch artifacts."""

import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from replay.artifacts import (
    DATABASE_NAME,
    content_hash,
    exists,
    read_bytes,
    read_json,
    write_json,
)


@pytest.mark.parametrize('relative', [
    'run.json', 'status.json', 'regression.json', 'packages/source/key.json',
    '.candidates/0123456789abcdef0123456789abcdef.json', 'initialization-history/hash.json',
])
def test_logical_paths_share_one_database(tmp_path: Path, relative: str) -> None:
    path = tmp_path / relative
    value = {'中文': [1, None, True], 'nested': {'key': 'value'}}
    write_json(path, value)
    assert (tmp_path / DATABASE_NAME).is_file()
    assert not path.exists()
    assert exists(path)
    assert read_json(path) == value
    assert content_hash(path) == hashlib.sha256(read_bytes(path)).hexdigest()
    assert read_bytes(path) == (json.dumps(value, ensure_ascii=False, sort_keys=True) + '\n').encode()
    assert list(tmp_path.rglob(DATABASE_NAME)) == [tmp_path / DATABASE_NAME]


@pytest.mark.parametrize('relative', [
    'ir-worker-123/package.json', 'exports/standalone.json',
    'packages/source/nested/key.json', '.candidates/nested/key.json',
    'initialization-history/nested/key.json', 'packages/key.json',
])
def test_ordinary_json_files_keep_exact_bytes(tmp_path: Path, relative: str) -> None:
    path = tmp_path / relative
    write_json(path, {'worker': True})
    assert path.is_file()
    assert exists(path)
    assert read_json(path) == {'worker': True}
    original = b'{ "exported": true }\n\n'
    path.write_bytes(original)
    assert read_bytes(path) == original
    assert content_hash(path) == hashlib.sha256(original).hexdigest()
    assert not list(tmp_path.rglob(DATABASE_NAME))


@pytest.mark.parametrize('relative', ['run.json', 'status.json', 'packages/source/key.json'])
def test_missing_database_never_reads_old_json(tmp_path: Path, relative: str) -> None:
    path = tmp_path / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('{"obsolete": true}')
    assert not exists(path)
    for operation in (read_bytes, read_json, content_hash):
        with pytest.raises(FileNotFoundError, match='database missing'):
            operation(path)
    assert not (tmp_path / DATABASE_NAME).exists()
    missing = tmp_path / 'missing/run.json'
    assert not exists(missing)
    with pytest.raises(FileNotFoundError):
        read_bytes(missing)
    assert not missing.parent.exists()


def test_new_writes_do_not_import_obsolete_json(tmp_path: Path) -> None:
    (tmp_path / 'run.json').write_text('broken old json')
    write_json(tmp_path / 'regression.json', {'audit': True})
    assert read_json(tmp_path / 'regression.json') == {'audit': True}
    assert not exists(tmp_path / 'run.json')
    with pytest.raises(FileNotFoundError, match='missing from'):
        read_json(tmp_path / 'run.json')


def test_existing_database_never_resurrects_missing_records(tmp_path: Path) -> None:
    path = tmp_path / 'packages/source/key.json'
    write_json(path, {'generation': 'sql'})
    path.parent.mkdir(parents=True)
    path.write_text('{"stale": true}')
    with sqlite3.connect(tmp_path / DATABASE_NAME) as connection:
        connection.execute('DELETE FROM artifacts WHERE path = ?', ('packages/source/key.json',))
    assert path.exists()
    assert not exists(path)
    for operation in (read_bytes, read_json, content_hash):
        with pytest.raises(FileNotFoundError, match='missing from'):
            operation(path)
    write_json(tmp_path / 'status.json', {'rows': []})
    assert not exists(path)


def test_invalid_write_preserves_previous_record(tmp_path: Path) -> None:
    path = tmp_path / 'status.json'
    write_json(path, {'generation': 'committed'})
    with pytest.raises(ValueError):
        write_json(path, {'invalid': float('nan')})
    assert read_json(path) == {'generation': 'committed'}


def test_failed_sql_publication_rolls_back(tmp_path: Path) -> None:
    path = tmp_path / 'status.json'
    write_json(path, {'generation': 'committed'})
    with sqlite3.connect(tmp_path / DATABASE_NAME) as connection:
        connection.execute("CREATE TRIGGER reject_update BEFORE UPDATE ON artifacts "
                           "BEGIN SELECT RAISE(ABORT, 'injected failure'); END")
    with pytest.raises(ValueError, match='injected failure'):
        write_json(path, {'generation': 'unpublished'})
    assert read_json(path) == {'generation': 'committed'}


@pytest.mark.parametrize('version', [0, 2, 999])
def test_all_access_rejects_unknown_schema(tmp_path: Path, version: int) -> None:
    path = tmp_path / 'run.json'
    path.write_text('{"obsolete": true}')
    with sqlite3.connect(tmp_path / DATABASE_NAME) as connection:
        connection.execute(f'PRAGMA user_version = {version}')
    for operation in (read_bytes, read_json, content_hash, exists):
        with pytest.raises(ValueError, match='schema version'):
            operation(path)
    with pytest.raises(ValueError, match='schema version'):
        write_json(path, {})
    assert path.read_text() == '{"obsolete": true}'


def test_schema_shape_is_validated(tmp_path: Path) -> None:
    with sqlite3.connect(tmp_path / DATABASE_NAME) as connection:
        connection.execute('PRAGMA user_version = 1')
    with pytest.raises(ValueError, match='invalid replay artifact schema'):
        read_json(tmp_path / 'run.json')


def test_concurrent_initializers_readers_and_writers(tmp_path: Path) -> None:
    def publish(index: int) -> None:
        path = tmp_path / 'packages' / str(index) / 'key.json'
        write_json(path, {'index': index, 'payload': list(range(100))})
        write_json(tmp_path / 'status.json', {'latest': index})
        assert exists(path)
        assert read_json(path)['index'] == index
        assert isinstance(read_json(tmp_path / 'status.json')['latest'], int)

    with ThreadPoolExecutor(max_workers=12) as pool:
        list(pool.map(publish, range(64)))
    with sqlite3.connect(tmp_path / DATABASE_NAME) as connection:
        assert connection.execute('SELECT count(*) FROM artifacts').fetchone()[0] == 65
        assert connection.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
    assert not list(tmp_path.glob('.replay-init-*'))
    assert not list(tmp_path.glob('packages/**/*.json'))


def test_corrupt_database_raises_friendly_error_without_file_fallback(tmp_path: Path) -> None:
    path = tmp_path / 'run.json'
    path.write_text('{"obsolete": true}')
    (tmp_path / DATABASE_NAME).write_bytes(b'not a sqlite database')
    for operation in (read_bytes, read_json, content_hash, exists):
        with pytest.raises(ValueError, match='cannot access replay artifact database'):
            operation(path)
    with pytest.raises(ValueError, match='cannot access replay artifact database'):
        write_json(path, {})
    assert (tmp_path / DATABASE_NAME).read_bytes() == b'not a sqlite database'


@pytest.mark.parametrize('output_name', ['packages', '.candidates', 'initialization-history'])
def test_reserved_directory_names_do_not_change_batch_root(
    tmp_path: Path, output_name: str,
) -> None:
    output = tmp_path / output_name
    key = 'a' * 64 + '.json'
    relatives = [
        'run.json', 'status.json', 'regression.json',
        f'packages/packages/{key}', f'.candidates/{key}', f'initialization-history/{key}',
    ]
    # Routing depends on the supported layout, including before any DB exists.
    for relative in relatives:
        path = output / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"stale": true}')
        assert not exists(path)
        with pytest.raises(FileNotFoundError, match='database missing'):
            read_json(path)
    for relative in relatives:
        path = output / relative
        write_json(path, {'path': relative})
        assert exists(path)
        assert read_json(path) == {'path': relative}
        assert path.read_text() == '{"stale": true}'
    assert list(tmp_path.rglob(DATABASE_NAME)) == [output / DATABASE_NAME]
    with sqlite3.connect(output / DATABASE_NAME) as connection:
        stored = {row[0] for row in connection.execute('SELECT path FROM artifacts')}
    assert stored == set(relatives)


@pytest.mark.parametrize('basename', ['package.json', 'job.json', 'result.json'])
@pytest.mark.parametrize('has_database', [False, True])
def test_worker_ipc_under_output_named_packages_remains_files(
    tmp_path: Path, basename: str, has_database: bool,
) -> None:
    output = tmp_path / 'packages'
    if has_database:
        write_json(output / 'run.json', {'format': 'batch'})
    path = output / 'ir-worker-123' / basename
    assert not exists(path)
    with pytest.raises(FileNotFoundError):
        read_bytes(path)
    write_json(path, {'ipc': True})
    assert path.is_file()
    assert exists(path)
    assert read_json(path) == {'ipc': True}
    assert read_bytes(path) == path.read_bytes()
    assert content_hash(path) == hashlib.sha256(path.read_bytes()).hexdigest()
    if has_database:
        with sqlite3.connect(output / DATABASE_NAME) as connection:
            assert connection.execute('SELECT path FROM artifacts').fetchall() == [('run.json',)]
    else:
        assert not list(tmp_path.rglob(DATABASE_NAME))
