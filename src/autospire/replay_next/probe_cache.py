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


def _valid(response: Any, candidates: list[list[str]]) -> bool:
    if (not isinstance(response, dict) or response.get('type') != 'replay_initialization_candidates'
            or type(response.get('version')) is not int or response['version'] != 1
            or not isinstance(response.get('rows'), list)
            or len(response['rows']) != len(candidates)
            or not isinstance(response.get('content_support', {}), dict)):
        return False
    for row, ids in zip(response['rows'], candidates):
        if (not isinstance(row, dict) or row.get('locked_epochs') != ids
                or row.get('opening_relics') is not None and not _strings(row['opening_relics'])
                or row.get('opening_options') is not None and not _strings(row['opening_options'])
                or not _strings(row.get('relics')) or not isinstance(row.get('acts'), list)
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
    def __init__(self, directory: Path, identity: dict[str, str]) -> None:
        self.directory = directory
        self.identity = dict(identity)

    def request(self, command: dict[str, Any],
                fetch: Callable[[dict[str, Any]], dict[str, Any]]) -> dict[str, Any]:
        if (set(command) - {'opening_choice'} != {'cmd', 'character', 'seed', 'ascension', 'first_act',
                             'candidates', 'relic_targets'}
                or command['cmd'] != 'replay_initialization_probe'
                or command.get('opening_choice') not in {None, 'LARGE_CAPSULE', 'INITIAL_OPTIONS'}):
            raise ProtocolError('unsupported cached probe request')
        opening_field = 'opening_options' if command.get('opening_choice') == 'INITIAL_OPTIONS' else 'opening_relics'
        candidates = command['candidates']
        if (not isinstance(candidates, list) or not 1 <= len(candidates) <= 768
                or any(not _strings(ids) or len(set(ids)) != len(ids) for ids in candidates)
                or not _strings(command['relic_targets'])):
            raise ProtocolError('invalid cached probe candidates')
        candidates = [sorted(ids) for ids in candidates]
        context = {k: v for k, v in command.items() if k != 'candidates'}
        context['relic_targets'] = sorted(command['relic_targets'])
        keys = [digest(dict(version=1, identity=self.identity, context=context, locked_epochs=ids))
                for ids in candidates]
        found: dict[str, dict[str, Any]] = {}
        for key, ids in zip(keys, candidates):
            try:
                entry = json.loads((self.directory / (key+'.json')).read_text())
                response = entry['response']
                if (entry['key'] == key and entry['sha256'] == digest(response)
                        and _valid(response, [ids])
                        and ('opening_choice' not in command or _strings(response['rows'][0].get(opening_field)))):
                    found[key] = response
            except (OSError, ValueError, KeyError, TypeError):
                pass
        # A single engine/context has one raw content-support projection. Do not
        # combine inconsistent entries even when each individual record is valid.
        if len({digest(row.get('content_support', {})) for row in found.values()}) > 1:
            found.clear()
        missing = {key: ids for key, ids in zip(keys, candidates) if key not in found}
        if missing:
            response = fetch(dict(context, candidates=list(missing.values())))
            if (not _valid(response, list(missing.values()))
                    or 'opening_choice' in command and any(
                        not _strings(row.get(opening_field)) for row in response['rows'])):
                raise ProtocolError('invalid native probe response for cache')
            for key, row in zip(missing, response['rows']):
                single = dict(response, rows=[row])
                atomic_json(self.directory / (key+'.json'),
                            dict(key=key, sha256=digest(single), response=single))
                found[key] = single
        support = found[keys[0]].get('content_support', {})
        if any(row.get('content_support', {}) != support for row in found.values()):
            raise ProtocolError('native probe content support changed within one identity')
        result = dict(found[keys[0]], rows=[found[key]['rows'][0] for key in keys])
        return deepcopy(result)
