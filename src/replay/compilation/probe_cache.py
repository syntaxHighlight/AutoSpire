"""Transient native probe rows and bounded, content-bound inference results."""

import gzip
import hashlib
import json
import sqlite3
import zlib
from collections.abc import Callable
from contextlib import closing
from copy import deepcopy
from pathlib import Path
from typing import Any

from game.wire import ProtocolError
from replay.playback.verification import digest

RESULT_DATABASE = 'initialization-results-v1.sqlite3'
MAX_RESULT_ENTRIES = 8192
MAX_RESULT_BYTES = 16 * 1024 * 1024
MAX_RESULT_JSON_BYTES = 256 * 1024


def _pack(value: object) -> object:
    """Preserve integer evidence keys (notably observed_ancients) through JSON."""
    if isinstance(value, dict):
        pairs = []
        for key, item in value.items():
            if type(key) not in (str, int):
                raise ValueError('unsupported result mapping key')
            pairs.append([key, _pack(item)])
        return {'object': pairs}
    if isinstance(value, tuple):
        return {'tuple': [_pack(item) for item in value]}
    if isinstance(value, list):
        return [_pack(item) for item in value]
    if value is None or type(value) in (str, int, float, bool):
        return value
    raise ValueError('unsupported result value')


def _unpack(value: object) -> object:
    if isinstance(value, dict):
        if set(value) == {'tuple'} and isinstance(value['tuple'], list):
            return tuple(_unpack(item) for item in value['tuple'])
        if set(value) != {'object'} or not isinstance(value['object'], list):
            raise ValueError('invalid result mapping')
        result: dict[str | int, object] = {}
        for pair in value['object']:
            if (not isinstance(pair, list) or len(pair) != 2 or
                    type(pair[0]) not in (str, int) or pair[0] in result):
                raise ValueError('invalid result mapping entry')
            result[pair[0]] = _unpack(pair[1])
        return result
    if isinstance(value, list):
        return [_unpack(item) for item in value]
    return value


def _successful(locked: object, evidence: object) -> bool:
    return (isinstance(locked, list) and all(isinstance(key, str) for key in locked)
            and len(set(locked)) == len(locked) and isinstance(evidence, dict)
            and all(isinstance(key, str) for key in evidence)
            and evidence.get('origin') == 'inferred' and not evidence.get('error')
            and not any(key.endswith('_fallback') for key in evidence))


def _strings(value: Any) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _valid(response: Any, candidates: list[list[str]], projection: str | None) -> bool:
    if (not isinstance(response, dict) or response.get('type') != 'replay_initialization_candidates'
            or type(response.get('version')) is not int
            or response['version'] != (1 if projection is None else 2)
            or response.get('projection') != projection
            or not isinstance(response.get('rows'), list)
            or len(response['rows']) != len(candidates)
            or not isinstance(response.get('content_support', {}), dict)):
        return False
    for row, ids in zip(response['rows'], candidates):
        if (not isinstance(row, dict) or row.get('locked_epochs') != ids
                or row.get('opening_relics') is not None and not _strings(row['opening_relics'])
                or row.get('opening_options') is not None and not _strings(row['opening_options'])):
            return False
        if projection == 'opening_v1':
            continue
        if (not _strings(row.get('relics')) or not isinstance(row.get('acts'), list)
                or type(row.get('before_rooms')) is not int or type(row.get('after_rooms')) is not int
                or not isinstance(row.get('relic_positions', {}), dict)
                or any(type(v) is not int for v in row.get('relic_positions', {}).values())):
            return False
        for act in row['acts']:
            if (not isinstance(act, dict) or not isinstance(act.get('ancient'), str)
                    or not _strings(act.get('normal_encounters'))
                    or not _strings(act.get('elite_encounters'))):
                return False
    return True


class ProbeCache:
    def __init__(self, directory: Path | None, identity: dict[str, str]) -> None:
        self.directory = directory
        self.identity = dict(identity)
        # Raw rows are inference-local only. Never read/write/migrate legacy v2.
        self._memory: dict[tuple[str, str], dict[str, Any]] = {}

    def _read(self, group: str, key: str) -> dict[str, Any]:
        value = self._memory[(group, key)]
        if not isinstance(value, dict):
            raise ValueError('invalid probe cache object')
        return value

    def _write(self, group: str, key: str, value: dict[str, Any]) -> None:
        self._memory[(group, key)] = deepcopy(value)

    def load_result(self, binding: dict[str, Any]
                    ) -> tuple[list[str] | None, dict[str, Any]] | None:
        """A missing, incompatible or damaged optional cache is always a miss."""
        if self.directory is None:
            return None
        path = self.directory / RESULT_DATABASE
        try:
            key = digest(dict(identity=self.identity, binding=binding))
            if not path.is_file():
                return None
            with closing(sqlite3.connect(path.resolve().as_uri() + '?mode=ro',
                                         uri=True, timeout=30)) as connection:
                if connection.execute('PRAGMA user_version').fetchone()[0] != 1:
                    return None
                row = connection.execute(
                    'SELECT sha256,payload FROM results WHERE key=? AND length(payload)<=?',
                    (key, MAX_RESULT_BYTES)).fetchone()
            if row is None or not isinstance(row[1], bytes):
                return None
            stream = zlib.decompressobj(wbits=31)
            raw = stream.decompress(row[1], MAX_RESULT_JSON_BYTES + 1)
            if (len(raw) > MAX_RESULT_JSON_BYTES or not stream.eof or stream.unused_data
                    or hashlib.sha256(raw).hexdigest() != row[0]):
                return None
            data = json.loads(raw)
            if not isinstance(data, dict) or data.get('key') != key:
                return None
            locked, evidence = data['locked'], _unpack(data['evidence'])
            if not _successful(locked, evidence):
                return None
            if not isinstance(locked, list) or not isinstance(evidence, dict):
                return None
            return locked, evidence
        except (OSError, sqlite3.Error, ValueError, TypeError, KeyError, zlib.error,
                RecursionError):
            return None

    def save_result(self, binding: dict[str, Any], locked: list[str] | None,
                    evidence: dict[str, Any]) -> bool:
        """Atomically publish a successful result and evict oldest writes."""
        if self.directory is None or not _successful(locked, evidence):
            return False
        try:
            key = digest(dict(identity=self.identity, binding=binding))
            raw = json.dumps(dict(key=key, locked=locked, evidence=_pack(evidence)),
                             separators=(',', ':'), allow_nan=False).encode()
            if len(raw) > MAX_RESULT_JSON_BYTES:
                return False
            payload = gzip.compress(raw, mtime=0)
            if MAX_RESULT_ENTRIES < 1 or len(payload) > MAX_RESULT_BYTES:
                return False
            self.directory.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.directory / RESULT_DATABASE,
                                         timeout=30)) as connection, connection:
                connection.execute('BEGIN IMMEDIATE')
                version = connection.execute('PRAGMA user_version').fetchone()[0]
                if version not in (0, 1):
                    return False
                connection.execute('CREATE TABLE IF NOT EXISTS results ('
                    'written INTEGER PRIMARY KEY, key TEXT NOT NULL UNIQUE, '
                    'sha256 TEXT NOT NULL, payload BLOB NOT NULL)')
                connection.execute('PRAGMA user_version=1')
                connection.execute('INSERT OR REPLACE INTO results(key,sha256,payload) '
                    'VALUES (?,?,?)', (key, hashlib.sha256(raw).hexdigest(), payload))
                size = 0
                for count, (written, length) in enumerate(connection.execute(
                        'SELECT written,length(payload) FROM results ORDER BY written DESC')):
                    if count >= MAX_RESULT_ENTRIES or size + length > MAX_RESULT_BYTES:
                        connection.execute('DELETE FROM results WHERE written<=?', (written,))
                        break
                    size += length
            return True
        except (OSError, sqlite3.Error, ValueError, TypeError, RecursionError):
            return False

    def request(self, command: dict[str, Any],
                fetch: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
        if (set(command) - {'opening_choice', 'projection'} != {'cmd', 'character', 'seed', 'ascension', 'first_act',
                             'candidates', 'relic_targets'}
                or command['cmd'] != 'replay_initialization_probe'
                or command.get('opening_choice') not in (None, 'LARGE_CAPSULE', 'INITIAL_OPTIONS')):
            raise ProtocolError('unsupported cached probe request')
        projection = command.get('projection')
        if (projection not in (None, 'base_v1', 'opening_v1')
                or projection == 'base_v1' and 'opening_choice' in command
                or projection == 'opening_v1' and (command.get('opening_choice') is None or command['relic_targets'])):
            raise ProtocolError('invalid cached probe projection')
        opening_field = 'opening_options' if command.get('opening_choice') == 'INITIAL_OPTIONS' else 'opening_relics'
        candidates = command['candidates']
        if (not isinstance(candidates, list) or not 1 <= len(candidates) <= 768
                or any(not _strings(ids) or len(set(ids)) != len(ids) for ids in candidates)
                or not _strings(command['relic_targets'])):
            raise ProtocolError('invalid cached probe candidates')
        candidates = [sorted(ids) for ids in candidates]
        context = {k: v for k, v in command.items() if k != 'candidates'}
        context['relic_targets'] = sorted(command['relic_targets'])
        keys = [digest(dict(version=2, identity=self.identity, context=context, locked_epochs=ids))
                for ids in candidates]
        found: dict[str, dict[str, Any]] = {}
        references: dict[str, str | None] = {}
        supports: dict[str, dict[str, Any]] = {}
        for key, ids in zip(keys, candidates):
            try:
                entry = self._read('rows', key)
                response, reference = entry['response'], entry['support']
                if reference is not None:
                    if (not isinstance(reference, str) or len(reference) != 64
                            or any(c not in '0123456789abcdef' for c in reference)):
                        continue
                    if reference not in supports:
                        block = self._read('support', reference)
                        if digest(block) != reference:
                            continue
                        supports[reference] = block
                if (entry['key'] == key and entry['sha256'] == digest(
                        dict(response=response, support=reference))
                        and _valid(response, [ids], projection)
                        and ('opening_choice' not in command or _strings(response['rows'][0].get(opening_field)))):
                    found[key], references[key] = response, reference
            except (OSError, ValueError, KeyError, TypeError):
                pass
        # The support table is generated once per native request, independently
        # of its candidate rows. Never combine inconsistent blocks for one context.
        if len(set(references.values())) > 1:
            found.clear()
            references.clear()
        missing = {key: ids for key, ids in zip(keys, candidates) if key not in found}
        if missing:
            response = fetch(dict(context, candidates=list(missing.values())))
            if (not _valid(response, list(missing.values()), projection)
                    or 'opening_choice' in command and any(
                        not _strings(row.get(opening_field)) for row in response['rows'])):
                raise ProtocolError('invalid native probe response for cache')
            reference = digest(response['content_support']) if 'content_support' in response else None
            if references and any(ref != reference for ref in references.values()):
                raise ProtocolError('native probe content support changed within one identity')
            if reference is not None:
                supports[reference] = response['content_support']
                self._write('support', reference, response['content_support'])
            header = {k: v for k, v in response.items() if k not in {'rows', 'content_support'}}
            for key, row in zip(missing, response['rows']):
                single = dict(header, rows=[row])
                payload = dict(response=single, support=reference)
                self._write('rows', key, dict(key=key, sha256=digest(payload), **payload))
                found[key], references[key] = single, reference
        result = dict(found[keys[0]], rows=[found[key]['rows'][0] for key in keys])
        reference = references[keys[0]]
        if reference is not None:
            result['content_support'] = supports[reference]
        return deepcopy(result)
