"""Acceptance observes actual wire results; it never selects playback commands."""

import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

from autospire.replay_next.execution import replay_program, visible
from autospire.replay_next.host import ReplayEngineHost


def digest(value: Any) -> str:
    return hashlib.sha256(_json_bytes(value)).hexdigest()


def _json_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _array_digest(*parts: bytes) -> str:
    """Hash the original JSON array, reusing already encoded elements verbatim."""
    result = hashlib.sha256(b'[')
    for index, part in enumerate(parts):
        if index:
            result.update(b',')
        result.update(part)
    result.update(b']')
    return result.hexdigest()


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


def save_identity(frame: dict[str, Any], operation: str, *, reload_offset: int = 0,
                  effective_path: bool = False) -> dict[str, Any]:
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
    if effective_path:
        # Pinned native Player discovery lists feed save/history and game-over
        # discovery UI, not generation. Removed attempts must not survive here.
        # Actual inventory, UnlockState and discovered_epochs stay compared.
        for player in saved.get('players', []):
            for key in ('discovered_cards', 'discovered_relics', 'discovered_potions', 'discovered_enemies'):
                player.pop(key, None)
    if 'num_reloads' in saved:
        saved['num_reloads'] -= reload_offset
    return dict(content=digest(saved), protocol={key: cap[key] for key in
                ('stage', 'build_sha256', 'epoch', 'old_epoch') if key in cap})


class Transcript:
    def __init__(self, *, cache_adjacent: bool = False, collect_steps: bool = False) -> None:
        self.digest = digest([])
        self.positions: list[str] = []
        self.steps: list[str] = []
        self.collect_steps = collect_steps
        self._capture_continuities: dict[str, int] = {}
        self.cache_adjacent = cache_adjacent
        self._frame: dict[str, Any] | None = None
        self._state: bytes | None = None

    def _canonical(self, frame: dict[str, Any]) -> bytes:
        # Executor replaces wire frames; its consumers treat them as read-only.
        # A strong reference prevents id reuse, and only the adjacent frame lives here.
        if self.cache_adjacent and frame is self._frame:
            assert self._state is not None
            return self._state
        state = _json_bytes(canonical_state(frame))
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
        before_state, after_state = self._canonical(before), self._canonical(after)
        command_bytes = _json_bytes(command)
        self.digest = _array_digest(_json_bytes(self.digest), command_bytes,
                                    before_state, after_state, _json_bytes(scope))
        if instruction['op'] == 'restore':
            self._frame = self._state = None
        self.positions.append(self.digest)
        if not self.collect_steps:
            return
        # Projection comparison tolerates changed ordinals/epochs, not gameplay.
        # Restore's discarded input state is intentionally outside the kept path.
        stable_scope: dict[str, Any] = {k: record[k] for k in
                        ('kind', 'executed', 'completed', 'completed_combats') if k in record}
        if instruction['op'] in {'capture', 'restore'}:
            if instruction['op'] == 'capture':
                self._capture_continuities[instruction['name']] = record['continuity']
            saved = save_identity(after, instruction['op'],
                                  reload_offset=self._capture_continuities.get(instruction['name'], 0),
                                  effective_path=True)
            stable_scope['save'] = dict(content=saved['content'], protocol={
                k: v for k, v in saved['protocol'].items() if k not in {'epoch', 'old_epoch'}})
        self.steps.append(_array_digest(command_bytes,
            b'null' if instruction['op'] == 'restore' else before_state,
            after_state, _json_bytes(stable_scope)))


def verify_program(program: dict[str, Any], engine: Path, *, timeout: float = 30,
                   expected_digest: str | None = None,
                   expected_steps: list[str] | None = None,
                   retain_observations: bool = False,
                   host: ReplayEngineHost | None = None,
                   cache_adjacent: bool = False, replay_wire_profile: str = 'full') -> dict[str, Any]:
    transcript = Transcript(cache_adjacent=cache_adjacent, collect_steps=expected_steps is not None)
    result = replay_program(program, engine, timeout=timeout,
                            retain_observations=retain_observations, observer=transcript.observe,
                            replay_wire_profile=replay_wire_profile,
                            **(dict(host=host) if host is not None else {}))
    if expected_digest is not None and transcript.digest != expected_digest:
        raise ReplayMismatch('independent replay result mismatch')
    if expected_steps is not None and transcript.steps != expected_steps:
        index = next((i for i, (old, new) in enumerate(zip(expected_steps, transcript.steps))
                      if old != new), min(len(expected_steps), len(transcript.steps)))
        raise ReplayMismatch(f'pruned replay retained-step mismatch at instruction {index}')
    return dict(result, digest=transcript.digest)
