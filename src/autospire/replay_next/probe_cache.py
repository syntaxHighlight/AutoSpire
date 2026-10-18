"""Content-checked raw native probe rows, independent of source interpretation."""

import json
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

from autospire.game.wire import ProtocolError
from autospire.replay_next.artifacts import atomic_json
from autospire.replay_next.verification import digest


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
        self.directory = directory / 'v2' if directory is not None else None
        self.identity = dict(identity)
        # An inference without a disk cache still reuses raw candidate rows.
        self._memory: dict[tuple[str, str], dict[str, Any]] = {}

    def _read(self, group: str, key: str) -> dict[str, Any]:
        value = (self._memory[(group, key)] if self.directory is None
                 else json.loads((self.directory / group / (key + '.json')).read_text()))
        if not isinstance(value, dict):
            raise ValueError('invalid probe cache object')
        return value

    def _write(self, group: str, key: str, value: dict[str, Any]) -> None:
        if self.directory is None:
            self._memory[(group, key)] = deepcopy(value)
        else:
            atomic_json(self.directory / group / (key + '.json'), value)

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
