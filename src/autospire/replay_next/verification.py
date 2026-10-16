"""Acceptance observes actual wire results; it never selects playback commands."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from autospire.replay_next.execution import replay_program, visible
from autospire.replay_next.host import ReplayEngineHost


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def canonical_state(frame: dict[str, Any]) -> dict[str, Any]:
    raw = visible(frame)
    extension = raw['autospire']
    extension['revision'] = '<revision>'
    names: dict[str, str] = {}
    prompt = extension.get('prompt') or {}
    candidates = {c['ref']: c['index'] for c in prompt.get('candidates', [])}

    def without_refs(value: Any) -> Any:
        if isinstance(value, dict):
            return {k: without_refs(v) for k, v in value.items() if k != 'ref'}
        if isinstance(value, list):
            return [without_refs(v) for v in value]
        return value

    for choice in extension.get('choices', []):
        if (choice.get('context', '').startswith('EVENT.TRIAL:')
                and choice.get('kind', '').startswith('TRIAL.pages.')):
            (choice.get('stats') or {}).pop('entrantnumber', None)
    for collection in ('cards', 'enemies', 'relics', 'potions', 'effects', 'pets', 'orbs',
                       'choices', 'rewards', 'map'):
        items = extension.get(collection) or []
        if collection == 'cards':
            draw = iter(sorted((c for c in items if c['zone'] == 'draw'),
                               key=lambda c: (json.dumps(without_refs(c), sort_keys=True),
                                              candidates.get(c['ref'], -1))))
            items = [next(draw) if c['zone'] == 'draw' else c for c in items]
            extension[collection] = items
        for index, item in enumerate(items):
            ref = item['ref']
            if ref in names:
                raise ValueError('aliased public reference')
            names[ref] = f'{collection}:{index}'
            for attachment in ('enchantment', 'affliction'):
                if item.get(attachment):
                    names[item[attachment]['ref']] = f'{collection}:{index}:{attachment}'
    for collection in ('candidates', 'alternatives'):
        for index, item in enumerate(prompt.get(collection) or []):
            if item['ref'] not in names:
                names[item['ref']] = f'prompt:{collection}:{index}'

    def rename(value: Any) -> Any:
        if isinstance(value, dict):
            return {rename(k): rename(v) for k, v in value.items()}
        if isinstance(value, list):
            return [rename(v) for v in value]
        if isinstance(value, str):
            if value in names:
                return names[value]
            prefix = value
            while ':' in prefix:
                prefix = prefix.rsplit(':', 1)[0]
                if prefix in names:
                    return names[prefix] + value[len(prefix):]
        return value

    result: dict[str, Any] = rename(raw)
    # Legal commands form a set; their wire enumeration may follow opaque refs.
    result['autospire']['legal_actions'] = sorted(
        result['autospire'].get('legal_actions', []), key=lambda a: json.dumps(a, sort_keys=True))
    return result


class ReplayMismatch(ValueError):
    """Independent native results differ from the construction transcript."""


def save_identity(frame: dict[str, Any], operation: str) -> dict[str, Any]:
    evidence = frame.get('replay_evidence', {})
    keys = (('reconstruction_checkpoint', 'checkpoint') if operation == 'capture'
            else ('restored_reconstruction_checkpoint', 'restored_checkpoint'))
    cap = next((evidence[key] for key in keys if evidence.get(key)), None)
    if cap is None or not isinstance(cap.get('saved_projection'), dict):
        raise ValueError('missing native saved content for independent acceptance')
    saved = deepcopy(cap['saved_projection'])
    # Native wall-clock metadata differs between fresh executions; RNG and all
    # gameplay content remain included, independently of the public observation.
    for key in ('save_time', 'start_time', 'run_time'):
        saved.pop(key, None)
    return dict(content=digest(saved), protocol={key: cap[key] for key in
                ('stage', 'build_sha256', 'epoch', 'old_epoch') if key in cap})


class Transcript:
    def __init__(self, *, cache_adjacent: bool = False) -> None:
        self.digest = digest([])
        self.positions: list[str] = []
        self.cache_adjacent = cache_adjacent
        self._frame: dict[str, Any] | None = None
        self._state: dict[str, Any] | None = None

    def _canonical(self, frame: dict[str, Any]) -> dict[str, Any]:
        # Executor replaces wire frames; its consumers treat them as read-only.
        # A strong reference prevents id reuse, and only the adjacent frame lives here.
        if self.cache_adjacent and frame is self._frame:
            assert self._state is not None
            return self._state
        state = canonical_state(frame)
        if self.cache_adjacent:
            self._frame, self._state = frame, state
        return state

    def observe(self, instruction: dict[str, Any], before: dict[str, Any],
                after: dict[str, Any], record: dict[str, Any]) -> None:
        command = {k: v for k, v in instruction.items() if k != 'metadata'}
        scope: dict[str, Any] = {k: record[k] for k in ('kind', 'parent', 'continuity', 'executed', 'completed', 'completed_combats')
                 if k in record}
        if instruction["op"] in {"capture", "restore"}:
            scope["save"] = save_identity(after, instruction["op"])
        if instruction['op'] == 'restore':
            self._frame = self._state = None
        self.digest = digest([self.digest, command, self._canonical(before),
                              self._canonical(after), scope])
        if instruction['op'] == 'restore':
            self._frame = self._state = None
        self.positions.append(self.digest)


def verify_program(program: dict[str, Any], engine: Path, *, timeout: float = 30,
                   expected_digest: str | None = None,
                   retain_observations: bool = False,
                   host: ReplayEngineHost | None = None,
                   cache_adjacent: bool = False) -> dict[str, Any]:
    transcript = Transcript(cache_adjacent=cache_adjacent)
    result = replay_program(program, engine, timeout=timeout,
                            retain_observations=retain_observations, observer=transcript.observe,
                            **(dict(host=host) if host is not None else {}))
    if expected_digest is not None and transcript.digest != expected_digest:
        raise ReplayMismatch('independent replay result mismatch')
    return dict(result, digest=transcript.digest)
