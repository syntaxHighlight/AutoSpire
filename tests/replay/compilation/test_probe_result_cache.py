"""Bounded SQLite final-result persistence, independent of native row storage."""

import gzip
import hashlib
import json
import random
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest

from replay.compilation import probe_cache as backend
from replay.compilation.probe_cache import ProbeCache


def evidence() -> dict[str, Any]:
    return dict(origin='inferred', selected=['RELIC1_EPOCH'],
                candidates=[[], ['RELIC1_EPOCH']], observed_ancients={1: 'NEOW', 2: 'ANCIENT'},
                nested={'object': {'tuple': (1, 'two')}}, probe_count=31)


def test_cold_load_and_disabled_cache_do_not_create_files(tmp_path: Path) -> None:
    directory = tmp_path / 'missing'
    cache = ProbeCache(directory, {})
    assert cache.directory == directory
    assert cache.load_result({'source': 'a'}) is None
    assert not directory.exists()
    disabled = ProbeCache(None, {})
    assert not disabled.save_result({}, [], evidence())
    assert disabled.load_result({}) is None


def test_roundtrip_keeps_full_evidence_types_and_caller_ownership(tmp_path: Path) -> None:
    expected = evidence()
    binding = {'source': 'a', 'implementation': 'v1', 'start': {'seed': 's'}}
    cache = ProbeCache(tmp_path, {'engine': 'e', 'environment': 'v'})
    assert cache.save_result(binding, ['RELIC1_EPOCH'], expected)
    expected['candidates'].clear()
    restored = ProbeCache(tmp_path, cache.identity).load_result(binding)
    assert restored == (['RELIC1_EPOCH'], evidence())
    assert restored is not None
    restored[1]['candidates'].clear()
    assert cache.load_result(binding) == (['RELIC1_EPOCH'], evidence())
    assert [p.name for p in tmp_path.iterdir()] == [backend.RESULT_DATABASE]
    with sqlite3.connect(tmp_path / backend.RESULT_DATABASE) as connection:
        assert connection.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall() == [
            ('results',)]


@pytest.mark.parametrize('field', ['source', 'implementation', 'start', 'engine', 'environment'])
def test_every_binding_and_backend_identity_part_changes_the_key(tmp_path: Path, field: str) -> None:
    binding: dict[str, Any] = dict(source='a', implementation='v1', start={'seed': 's'})
    identity = dict(engine='e', environment='v')
    assert ProbeCache(tmp_path, identity).save_result(binding, [], evidence())
    if field in identity:
        identity[field] = 'changed'
    else:
        binding[field] = 'changed'
    assert ProbeCache(tmp_path, identity).load_result(binding) is None


@pytest.mark.parametrize('damage', ['gzip', 'hash', 'key', 'shape', 'oversize', 'database'])
def test_corrupt_result_is_a_miss(tmp_path: Path, damage: str) -> None:
    cache = ProbeCache(tmp_path, {})
    assert cache.save_result({}, [], evidence())
    path = tmp_path / backend.RESULT_DATABASE
    if damage == 'database':
        path.write_bytes(b'not sqlite')
        assert cache.load_result({}) is None
        assert not cache.save_result({}, [], evidence())
        return
    with sqlite3.connect(path) as connection:
        payload, = connection.execute('SELECT payload FROM results').fetchone()
        data = json.loads(gzip.decompress(payload))
        if damage == 'gzip':
            connection.execute('UPDATE results SET payload=?', (b'broken',))
        elif damage == 'hash':
            connection.execute('UPDATE results SET sha256=?', ('0' * 64,))
        else:
            if damage == 'key':
                data['key'] = 'another binding'
            elif damage == 'shape':
                data['locked'] = [42]
            else:
                data['padding'] = 'a' * (backend.MAX_RESULT_JSON_BYTES + 1)
            raw = json.dumps(data).encode()
            connection.execute('UPDATE results SET payload=?,sha256=?',
                               (gzip.compress(raw), hashlib.sha256(raw).hexdigest()))
    assert cache.load_result({}) is None
    assert cache.save_result({}, [], evidence())
    assert cache.load_result({}) == ([], evidence())


def test_entry_limit_evicts_oldest_write_not_oldest_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(backend, 'MAX_RESULT_ENTRIES', 3)
    cache = ProbeCache(tmp_path, {})
    for index in range(3):
        assert cache.save_result({'source': index}, [], evidence())
    assert cache.load_result({'source': 0}) is not None
    assert cache.save_result({'source': 1}, [], evidence())
    assert cache.save_result({'source': 3}, [], evidence())
    assert cache.load_result({'source': 0}) is None
    assert all(cache.load_result({'source': i}) is not None for i in (1, 2, 3))


def test_compressed_byte_limit_evicts_oldest_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(backend, 'MAX_RESULT_BYTES', 4096)
    cache = ProbeCache(tmp_path, {})
    noise = random.Random(4).randbytes(2000).hex()
    for index in range(20):
        assert cache.save_result({'source': index}, [], {**evidence(), 'noise': noise})
    assert cache.load_result({'source': 0}) is None
    assert cache.load_result({'source': 19}) is not None
    with sqlite3.connect(tmp_path / backend.RESULT_DATABASE) as connection:
        count, size = connection.execute('SELECT count(*),sum(length(payload)) FROM results').fetchone()
    assert count < 20 and size <= 4096


@pytest.mark.parametrize('bad', ['oversize', 'fallback', 'error', 'origin', 'none', 'nan'])
def test_unsuccessful_or_unbounded_results_do_not_create_a_database(tmp_path: Path, bad: str) -> None:
    result = evidence()
    locked: list[str] | None = []
    if bad == 'oversize':
        result['padding'] = 'a' * backend.MAX_RESULT_JSON_BYTES
    elif bad == 'fallback':
        result['opening_probe_fallback'] = 'unsupported engine'
    elif bad == 'error':
        result['error'] = 'native failed'
    elif bad == 'origin':
        result['origin'] = 'default'
    elif bad == 'none':
        locked = None
    else:
        result['number'] = float('nan')
    assert not ProbeCache(tmp_path, {}).save_result({}, locked, result)
    assert list(tmp_path.iterdir()) == []


def test_concurrent_results_are_atomic_and_capacity_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(backend, 'MAX_RESULT_ENTRIES', 8)
    def write(index: int) -> bool:
        return ProbeCache(tmp_path, {}).save_result({'source': index % 12}, [], evidence())
    with ThreadPoolExecutor(max_workers=6) as pool:
        assert all(pool.map(write, range(48)))
    with sqlite3.connect(tmp_path / backend.RESULT_DATABASE) as connection:
        assert connection.execute('PRAGMA integrity_check').fetchone() == ('ok',)
        keys = connection.execute('SELECT count(*) FROM results').fetchone()[0]
    assert keys == 8
    assert sum(ProbeCache(tmp_path, {}).load_result({'source': i}) is not None
               for i in range(12)) == 8


def test_legacy_rows_are_never_read_written_or_migrated(tmp_path: Path) -> None:
    legacy = tmp_path / 'v2' / 'rows'
    legacy.mkdir(parents=True)
    old = legacy / 'old.json'
    old.write_bytes(b'legacy unchanged')
    cache = ProbeCache(tmp_path, {})
    assert cache.load_result({}) is None
    assert cache.save_result({}, [], evidence())
    assert old.read_bytes() == b'legacy unchanged'
    assert list(legacy.iterdir()) == [old]


def test_default_limits_and_physical_pages_are_reused(tmp_path: Path) -> None:
    assert backend.MAX_RESULT_ENTRIES == 8192
    assert backend.MAX_RESULT_BYTES == 16 * 1024 * 1024
    assert backend.MAX_RESULT_JSON_BYTES == 256 * 1024
    cache = ProbeCache(tmp_path, {})
    large = {**evidence(), 'noise': random.Random(7).randbytes(100_000).hex()}
    for index in range(340):
        assert cache.save_result({'source': index}, [], large)
    path = tmp_path / backend.RESULT_DATABASE
    first_size = path.stat().st_size
    for index in range(340, 440):
        assert cache.save_result({'source': index}, [], large)
    with sqlite3.connect(path) as connection:
        size = connection.execute('SELECT sum(length(payload)) FROM results').fetchone()[0]
        pages = connection.execute('PRAGMA page_count').fetchone()[0]
        free_pages = connection.execute('PRAGMA freelist_count').fetchone()[0]
    final_size = path.stat().st_size
    assert size <= backend.MAX_RESULT_BYTES
    assert final_size <= 20 * 1024 * 1024
    assert final_size <= first_size + 256 * 1024
    print(f'payload={size} physical={final_size} first={first_size} pages={pages} free={free_pages}')
