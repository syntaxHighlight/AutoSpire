"""Bounded source initialization inference, separate from action-object fallback."""

from itertools import product
from pathlib import Path
from typing import Any

from autospire.game.engine import EngineClient
from autospire.game.wire import ProtocolError
from autospire.replay_next.recovery import is_reload


def _groups(character: str, first_act: str) -> dict[tuple[int, ...], list[list[str]]]:
    names = [f'RELIC{i}_EPOCH' for i in range(1, 6)] + [
        'EVENT1_EPOCH', 'EVENT2_EPOCH', 'EVENT3_EPOCH',
        f'{character.upper()}3_EPOCH', f'{character.upper()}6_EPOCH']
    groups: dict[tuple[int, ...], list[list[str]]] = {}
    for bits in product((0, 1), repeat=10):
        r1, r2, r3, r4, r5, e1, e2, e3, c3, c6 = bits
        if r4 > r3 or r5 > r4 or e1 > r4 or e2 > r5 or e3 > r5:
            continue
        signature = (194 + 6 * sum(bits[:5]) + 3 * (c3 + c6),
                     e1 if first_act == 'UNDERDOCKS' else 0, e3, e2)
        groups.setdefault(signature, []).append(sorted(n for n, bit in zip(names, bits) if not bit))
    for members in groups.values():
        members.sort(key=lambda ids: (len(ids), ids))
    return groups


def _source_evidence(logs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], set[str], dict[int, str]]:
    rooms: list[dict[str, Any]] = []
    relics: set[str] = set()
    ancients: dict[int, str] = {}
    seen: set[tuple[Any, ...]] = set()
    room_kind = None
    # Reloads can consume or restore queues. Only the uninterrupted opening is
    # usable as a direct projection of initialization, never deduplicate a whole run.
    for index, event in enumerate(logs):
        if is_reload(event, index):
            break
        if event['t'] in {'resume', 'replay_resume', 'gap', 'console'}:
            break
        if event['t'] == 'room' and event.get('depth') == 1:
            room_kind = event.get('room_type')
            key = (event.get('act'), event.get('floor'), room_kind, event.get('id'))
            if key in seen:
                continue
            seen.add(key)
            if room_kind in {'monster', 'elite'}:
                rooms.append(event)
            if event.get('point_type') == 'ancient' and isinstance(event.get('id'), str):
                ancients[event['act']] = event['id']
        if (event['t'] == 'resolve' and event.get('reward_kind') == 'RelicReward'
                and room_kind in {'monster', 'elite'} and isinstance(event.get('id'), str)):
            relics.add(event['id'])
    return rooms, relics, ancients


def _prefix(row: dict[str, Any], rooms: list[dict[str, Any]]) -> int:
    cursors: dict[tuple[int, str], int] = {}
    for index, room in enumerate(rooms):
        act = room['act'] - 1
        field = 'normal_encounters' if room['room_type'] == 'monster' else 'elite_encounters'
        key = (act, field)
        cursor = cursors.get(key, 0)
        if act < 0 or act >= len(row['acts']):
            return index
        queue = row['acts'][act][field]
        if cursor >= len(queue) or queue[cursor].rsplit('.', 1)[-1] != room['id']:
            return index
        cursors[key] = cursor + 1
    return len(rooms)


def infer_initialization(logs: list[dict[str, Any]], start: dict[str, Any], engine: Path,
                         *, timeout: float) -> tuple[list[str] | None, dict[str, Any]]:
    """Select one concrete input, retaining ambiguity and assumptions in provenance.

    A mismatch ranks construction candidates; it is not a room validation gate.
    No candidate changes RNG state or generated encounters. Failure to improve the
    default leaves the ordinary all-unlocked compilation available.
    """
    header = logs[0]
    evidence: dict[str, Any] = dict(version=1, origin='default', mode='infer',
        assumptions=['Neow revealed', 'other epochs revealed', 'all encounters seen', 'not first run'],
        ascension=start['ascension'], candidates=[], probe_count=0)
    rooms, relics, ancients = _source_evidence(logs)
    if (header.get('game_mode') != 'standard' or header.get('player_count') != 1
            or header.get('modifiers') or ancients.get(1) != 'NEOW' or not rooms):
        evidence['reason'] = 'unsupported_or_incomplete_initialization_context'
        return None, evidence
    groups = _groups(start['character'], start['first_act'])
    representatives = [members[0] for members in groups.values()]
    context = {key: start[key] for key in ('character', 'seed', 'ascension', 'first_act')}
    client = EngineClient(engine, timeout=timeout, allow_debug=True)
    try:
        def probe(candidates: list[list[str]]) -> list[dict[str, Any]]:
            response = client.request(dict(cmd='replay_initialization_probe', **context, candidates=candidates))
            if response.get('type') != 'replay_initialization_candidates' or response.get('version') != 1:
                raise ProtocolError('unsupported initialization probe response')
            rows = response['rows']
            if len(rows) != len(candidates) or any(row['locked_epochs'] != ids for row, ids in zip(rows, candidates)):
                raise ProtocolError('initialization probe candidate identity mismatch')
            evidence['probe_count'] += len(rows)
            return rows  # type: ignore[no-any-return]

        rows = probe(representatives)
        scores = [_prefix(row, rooms) for row in rows]
        default = next(row for row in rows if not row['locked_epochs'])
        best = max(scores)
        evidence.update(equivalence_classes=len(groups), observed_combats=len(rooms),
                        default_prefix=_prefix(default, rooms), matched_prefix=best)
        if best <= evidence['default_prefix']:
            evidence['reason'] = 'no_strict_improvement_over_default'
            return None, evidence
        members = [ids for members, score in zip(groups.values(), scores) if score == best for ids in members]
        expanded = sorted({tuple(sorted(ids + extra)) for ids in members
                           for extra in ([], ['DARV_EPOCH'], ['OROBAS_EPOCH'], ['DARV_EPOCH', 'OROBAS_EPOCH'])},
                          key=lambda ids: (len(ids), ids))
        concrete = probe([list(ids) for ids in expanded])
        required = relics & set(default['relics'])
        survivors = [row for row in concrete if required <= set(row['relics']) and all(
            1 <= act <= len(row['acts']) and row['acts'][act - 1]['ancient'] == 'EVENT.' + ancient
            for act, ancient in ancients.items())]
        evidence.update(required_reward_relics=sorted(required), observed_ancients=ancients,
                        candidates=[row['locked_epochs'] for row in survivors])
        if not survivors:
            evidence['reason'] = 'no_concrete_candidate_supports_source_evidence'
            return None, evidence
        selected = survivors[0]['locked_epochs']
        evidence.update(origin='inferred', selected=selected,
                        reason='source_evidence_then_fewest_locked_epochs', ambiguous=len(survivors) > 1)
        return selected, evidence
    finally:
        client.close()
