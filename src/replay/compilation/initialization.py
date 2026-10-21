"""Bounded source initialization inference, separate from action-object fallback."""

from collections.abc import Callable, Iterator
from itertools import product
from pathlib import Path
from typing import Any

from game.engine import EngineClient, EngineError
from game.wire import ProtocolError
from replay.compilation.preparation import SourcePreparation
from replay.compilation.probe_cache import ProbeCache
from replay.compilation.recovery import SourceRecovery, is_reload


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


def _continuous_events(logs: list[dict[str, Any]]) -> Iterator[tuple[int, dict[str, Any]]]:
    recovery = SourceRecovery(logs)
    opening: int | None = None
    opening_only = True
    opening_bootstrap = False
    # A save owned by the original Neow visit still has untouched encounter
    # queues. All other reloads end this projection; never deduplicate a whole run.
    for index, event in enumerate(logs):
        if is_reload(event, index):
            intent = recovery.intents[index]
            if (not opening_only or opening is None or intent.error or intent.point is None
                    or intent.point.room_index != opening
                    or intent.point.mode not in {'room', 'event'}):
                break
            opening_bootstrap = True
            continue
        if event['t'] == 'resume' and opening_bootstrap:
            continue  # Header reload bootstrap, already owned by SourceRecovery.
        if event['t'] in {'resume', 'replay_resume', 'gap', 'console'}:
            break
        if event['t'] in {'combat_start', 'room_exit'}:
            opening_only = False
        if event['t'] == 'room':
            opening_bootstrap = False
            if (opening is None and opening_only and event.get('id') == 'NEOW'
                    and event.get('act') == 1 and event.get('depth') == 1
                    and event.get('kind') == 'event' and event.get('point_type') == 'ancient'):
                opening = index
            if opening is None or not recovery.same_room(logs[opening], event):
                opening_only = False
        yield index, event


def _source_evidence(logs: list[dict[str, Any]], *,
                     opening_treasures: list[dict[str, Any]] | None = None) -> tuple[list[dict[str, Any]], set[str], dict[int, str]]:
    rooms: list[dict[str, Any]] = []
    relics: set[str] = set()
    ancients: dict[int, str] = {}
    seen: set[tuple[Any, ...]] = set()
    room_kind = None
    treasure_offer: dict[str, Any] | None = None
    simple_opening = True
    treasure_visits = 0
    for index, event in _continuous_events(logs):
        if event['t'] == 'room':
            treasure_offer = None
        if event['t'] == 'room' and event.get('depth') == 1:
            room_kind = event.get('room_type')
            treasure_visits += room_kind == 'treasure'
            if room_kind not in {'monster', 'treasure'} and event.get('id') != 'NEOW':
                simple_opening = False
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
        if (event['t'] == 'decision' and event.get('decision_type') == 'relic_reward'
                or event['t'] == 'resolve' and event.get('reward_kind') == 'RelicReward'):
            simple_opening = False
        if (room_kind == 'treasure' and event['t'] == 'decision'
                and event.get('decision_type') == 'treasure'):
            treasure_offer = event
        if (treasure_offer is not None and event['t'] == 'outcome'
                and event.get('decision_type') == 'treasure' and event.get('outcome') == 'select'
                and all(event.get(k) == treasure_offer.get(k) for k in ('act', 'floor', 'decision_id'))):
            selected = event.get('selected_option_indices')
            options = [o for o in treasure_offer.get('options', []) if o.get('option_kind') == 'relic'
                       and o.get('option_index') in (selected if isinstance(selected, list) else [])]
            if (isinstance(selected, list) and len(selected) == 1 and len(options) == 1
                    and isinstance(options[0].get('option_id'), str)
                    and event.get('option_id', options[0]['option_id']) == options[0]['option_id']):
                relics.add(options[0]['option_id'])
                if opening_treasures is not None and simple_opening and treasure_visits == 1:
                    opening_treasures.append(dict(index=index, id=options[0]['option_id']))
            treasure_offer = None
    return rooms, relics, ancients


def _neow_options(logs: list[dict[str, Any]]) -> dict[str, Any] | None:
    """A complete first-visit offer, before any reload or player choice."""
    for index, event in enumerate(logs):
        if index and event['t'] in {'header', 'remap', 'resume', 'gap', 'console', 'room_exit', 'outcome'}:
            return None
        if event['t'] == 'decision' and event.get('event_id') == 'NEOW':
            options = event.get('options', [])
            if (event.get('act') != 1 or event.get('floor') != 1 or len(options) != 3
                    or [o.get('option_index') for o in options] != [0, 1, 2]
                    or any(o.get('selectable') is not True or not isinstance(o.get('option_id'), str)
                           for o in options)):
                return None
            return dict(index=index, options=[o['option_id'] for o in options])
    return None


def _availability(character: str) -> list[list[str]]:
    # Normal reveal history is a chain; current character is a hard lower bound.
    characters = ['IRONCLAD', 'SILENT', 'REGENT', 'NECROBINDER', 'DEFECT']
    return [sorted(f'{c}{i}_EPOCH' for c in characters[count:] for i in range(1, 8))
            for count in range(5, characters.index(character.upper()), -1)]


def _opening_evidence(logs: list[dict[str, Any]], preparation: SourcePreparation) -> dict[str, Any] | None:
    """Only the complete automatic grant of an uninterrupted Large Capsule choice."""
    room = {}
    for index, event in enumerate(logs):
        if index and event['t'] in {'header', 'remap', 'resume', 'gap', 'console', 'room_exit'}:
            return None
        if event['t'] == 'room':
            room = event
            if room.get('id') != 'NEOW' or room.get('depth') != 1:
                return None
        if event['t'] != 'outcome' or event.get('outcome') != 'chosen':
            continue
        decision = preparation.decision(index)
        option = 'NEOW.pages.INITIAL.options.LARGE_CAPSULE'
        if (room.get('id') != 'NEOW' or decision is None or event.get('option_id') != option
                or any(event.get(k) != 1 for k in ('act', 'floor'))):
            return None
        offer = logs[decision.offer]
        if (offer.get('event_id') != 'NEOW' or not any(
                o.get('option_id') == option and o.get('option_index') == event.get('option_index')
                and o.get('selectable') is True for o in offer.get('options', []))):
            return None
        grants = []
        for row in logs[index + 1:]:
            if row['t'] == 'event_proceed':
                break
            if (row['t'] not in {'relic', 'acquire', 'upgrade', 'deck'}
                    or any(row.get(k) != event.get(k) for k in ('act', 'floor'))):
                return None
            if row['t'] == 'relic':
                if row.get('decision_id') != event.get('decision_id') or not isinstance(row.get('id'), str):
                    return None
                grants.append(row['id'])
        else:
            return None
        if len(grants) == 3 and grants[0] == 'LARGE_CAPSULE':
            return dict(index=index, choice='LARGE_CAPSULE', relics=grants)
        return None
    return None


def _content_evidence(logs: list[dict[str, Any]], preparation: SourcePreparation) -> list[dict[str, Any]]:
    """Only owned normal-generation receipts; special hooks remain unproven."""
    observed: list[dict[str, Any]] = []
    room: dict[str, Any] = {}
    for index, event in _continuous_events(logs):
        if event['t'] == 'room':
            room = event
        if (room.get('depth') != 1
                or any(room.get(k) != event.get(k) for k in ('act', 'floor'))):
            continue
        domain = None
        if (event['t'] == 'buy' and room.get('kind') == 'merchant'
                and event.get('kind') in {'card', 'potion'}
                and preparation.purchase_offer(index) is not None):
            domain = event['kind']
        elif room.get('room_type') in {'monster', 'elite'}:
            binding = preparation.acquisitions.get(index)
            if (event['t'] == 'acquire' and binding is not None and binding.kind == 'reward'
                    and logs[binding.anchor].get('source') == 'reward'):
                domain = 'card'
            elif event['t'] == 'resolve' and event.get('reward_kind') == 'PotionReward':
                domain = 'potion'
        if domain and isinstance(event.get('id'), str):
            observed.append(dict(index=index, domain=domain, id=event['id']))
    return observed


def _support_hints(support: dict[str, Any], observed: list[dict[str, Any]]) -> dict[str, Any]:
    hints = {}
    for domain in ('card', 'potion'):
        rows = support.get(domain, [])
        if not rows:
            continue
        default = next(row for row in rows if not row['locked_epochs'])
        required = {o['id'] for o in observed if o['domain'] == domain} & set(default['ids'])
        hints[domain] = [dict(locked_epochs=row['locked_epochs'], missing_ids=sorted(required-set(row['ids'])))
                         for row in rows]
    return hints


def rank_content_candidates(candidates: list[tuple[str, ...]], support: dict[str, Any]) -> list[tuple[str, ...]]:
    """Prefer normal-pool support; retain every candidate for special-hook/prefix fallback."""
    def missing(candidate: tuple[str, ...]) -> int:
        count = 0
        for rows in support.values():
            nodes = {node for row in rows for node in row['locked_epochs']}
            projection = set(candidate) & nodes
            count += sum(len(row['missing_ids']) for row in rows if set(row['locked_epochs']) == projection)
        return count
    return sorted(candidates, key=missing)


def rank_treasure_candidates(candidates: list[tuple[str, ...]], positions: list[dict[str, Any]],
                             character: str) -> list[tuple[str, ...]]:
    """Opening shared-bag order is a retry hint, never an actual-grant prediction."""
    prefix = character.upper()
    independent = ({prefix + str(i) + '_EPOCH' for i in (2, 4, 5, 7)} | {'POTION1_EPOCH', 'POTION2_EPOCH'}
                   | {f'COLORLESS{i}_EPOCH' for i in range(1, 6)})
    ranks = {frozenset(row['locked_epochs']): row['position'] for row in positions if row['position'] >= 0}
    return sorted(candidates, key=lambda c: ranks.get(frozenset(c)-independent, float('inf')))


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
                         *, timeout: float, preparation: SourcePreparation | None = None,
                         probe_cache: ProbeCache | None = None,
                         before_probe: Callable[[], None] | None = None) -> tuple[list[str] | None, dict[str, Any]]:
    """Reuse a complete inference, never persist speculative native candidate rows."""
    from replay.playback.verification import digest
    from replay.runtime import CODE, source_files
    from replay.snapshot import file_hash

    binding = None
    if probe_cache is not None and probe_cache.directory is not None:
        binding = dict(source=digest(logs), start=start,
                       implementation=digest({name: file_hash(path) for name, path in
                                              source_files(CODE['compiler']).items()}))
        found = probe_cache.load_result(binding)
        if found is not None:
            return found
    # Native rows are scoped to this inference even when a caller reuses its cache object.
    rows = ProbeCache(None, {} if probe_cache is None else probe_cache.identity)
    locked, evidence = _infer_initialization(
        logs, start, engine, timeout=timeout, preparation=preparation,
        probe_cache=rows, before_probe=before_probe)
    if (binding is not None and probe_cache is not None and locked is not None
            and evidence.get('origin') == 'inferred'
            and not any(key.endswith('_fallback') for key in evidence)):
        probe_cache.save_result(binding, locked, evidence)
    return locked, evidence


def _infer_initialization(logs: list[dict[str, Any]], start: dict[str, Any], engine: Path,
                          *, timeout: float, preparation: SourcePreparation | None = None,
                          probe_cache: ProbeCache | None = None,
                          before_probe: Callable[[], None] | None = None
                          ) -> tuple[list[str] | None, dict[str, Any]]:
    """Select one concrete input, retaining ambiguity and assumptions in provenance.

    A mismatch ranks construction candidates; it is not a room validation gate.
    No candidate changes RNG state or generated encounters. Without informative
    encounter or actual opening-grant evidence, all-unlocked stays first.
    """
    header = logs[0]
    evidence: dict[str, Any] = dict(version=1, origin='default', mode='infer',
        assumptions=['Neow revealed', 'unlisted epochs revealed', 'all encounters seen', 'not first run'],
        ascension=start['ascension'], candidates=[], probe_count=0)
    treasures: list[dict[str, Any]] = []
    rooms, relics, ancients = _source_evidence(logs, opening_treasures=treasures)
    if (header.get('game_mode') != 'standard' or header.get('player_count') != 1
            or header.get('modifiers') or ancients.get(1) != 'NEOW' or not rooms):
        evidence['reason'] = 'unsupported_or_incomplete_initialization_context'
        return None, evidence
    groups = _groups(start['character'], start['first_act'])
    representatives = [members[0] for members in groups.values()]
    context = {key: start[key] for key in ('character', 'seed', 'ascension', 'first_act')}
    client: EngineClient | None = None
    support: dict[str, Any] = {}
    cache = probe_cache if probe_cache is not None else ProbeCache(None, {})
    try:
        def fetch(command: dict[str, Any]) -> dict[str, Any]:
            nonlocal client
            if client is None:
                if before_probe is not None:
                    before_probe()
                client = EngineClient(engine, timeout=timeout, allow_debug=True)
            return client.request(command)

        def probe(candidates: list[list[str]]) -> list[dict[str, Any]]:
            command = dict(cmd='replay_initialization_probe', **context, candidates=candidates,
                           relic_targets=[t['id'] for t in treasures], projection='base_v1')
            response = cache.request(command, fetch)
            if response.get('type') != 'replay_initialization_candidates' or response.get('version') != 2:
                raise ProtocolError('unsupported initialization probe response')
            rows = response['rows']
            if len(rows) != len(candidates) or any(row['locked_epochs'] != ids for row, ids in zip(rows, candidates)):
                raise ProtocolError('initialization probe candidate identity mismatch')
            evidence['probe_count'] += len(rows)
            support.update(response.get('content_support', {}))
            return rows  # type: ignore[no-any-return]

        rows = probe(representatives)
        scores = [_prefix(row, rooms) for row in rows]
        default = next(row for row in rows if not row['locked_epochs'])
        best = max(scores)
        evidence.update(equivalence_classes=len(groups), observed_combats=len(rooms),
                        default_prefix=_prefix(default, rooms), matched_prefix=best)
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
        if not survivors and best > evidence['default_prefix']:
            evidence['reason'] = 'no_concrete_candidate_supports_source_evidence'
            return None, evidence
        neow = _neow_options(logs)
        if neow and survivors:
            # Pinned Neow eligibility depends on character availability and the
            # current character's card pool (Scroll Boxes). The encounter frontier
            # varies neither card unlocks nor player count, so one native probe
            # per availability suffix is sufficient; no random-output bisection.
            availability = _availability(start['character'])
            command = dict(cmd='replay_initialization_probe', **context,
                           candidates=availability, relic_targets=[], opening_choice='INITIAL_OPTIONS',
                           projection='opening_v1')
            response = cache.request(command, fetch)
            rows = response.get('rows', [])
            if (response.get('type') != 'replay_initialization_candidates' or response.get('version') != 2
                    or len(rows) != len(availability) or any(
                        row.get('locked_epochs') != ids or not isinstance(row.get('opening_options'), list)
                        for row, ids in zip(rows, availability))):
                raise ProtocolError('Neow options probe candidate identity mismatch')
            matches = [row['locked_epochs'] for row in rows if row['opening_options'] == neow['options']]
            evidence.update(neow_observation=neow, neow_probe_count=len(rows), neow_matches=matches,
                            availability_assumption='normal_character_reveal_chain')
            if matches:
                survivors = [dict(row, locked_epochs=sorted(set(row['locked_epochs']) | set(extra)))
                             for row in survivors for extra in matches]
                survivors.sort(key=lambda row: (len(row['locked_epochs']), row['locked_epochs']))
                evidence['candidates'] = [row['locked_epochs'] for row in survivors]
            else:
                evidence['neow_probe_fallback'] = 'no_matching_native_opening_options'
        opening = _opening_evidence(logs, preparation or SourcePreparation(logs))
        if opening and survivors:
            evidence['opening_observation'] = opening
            command = dict(cmd='replay_initialization_probe', **context,
                           candidates=[row['locked_epochs'] for row in survivors],
                           relic_targets=[], opening_choice=opening['choice'], projection='opening_v1')
            try:
                rows = []
                for offset in range(0, len(survivors), 128):
                    batch = survivors[offset:offset + 128]
                    request = dict(command, candidates=[row['locked_epochs'] for row in batch])
                    response = cache.request(request, fetch)
                    received = response['rows']
                    if (response.get('type') != 'replay_initialization_candidates'
                            or response.get('version') != 2
                            or any(not isinstance(row.get('opening_relics'), list) for row in received)
                            or len(received) != len(batch) or any(
                            row['locked_epochs'] != old['locked_epochs'] for row, old in zip(received, batch))):
                        raise ProtocolError('opening probe candidate identity mismatch')
                    rows.extend(received)
                matches = [row for row in rows if row.get('opening_relics') == opening['relics']]
                evidence['opening_probe_count'] = len(rows)
                evidence['opening_matches'] = [row['locked_epochs'] for row in matches]
                if matches:
                    matching_ids = {tuple(row['locked_epochs']) for row in matches}
                    survivors = [row for row in survivors if tuple(row['locked_epochs']) in matching_ids]
                    evidence['candidates'] = [row['locked_epochs'] for row in survivors]
                else:
                    evidence['opening_probe_fallback'] = 'no_matching_native_opening'
            except EngineError as exc:
                # A nested selection/unsupported engine cannot certify a grant.
                # Discard the entire probe process; retain the encounter frontier.
                evidence['opening_probe_fallback'] = str(exc).splitlines()[0]
        default_first = best == evidence['default_prefix'] and (
            not evidence.get('opening_matches') or [] in evidence['opening_matches']) and (
            not evidence.get('neow_matches') or [] in evidence['neow_matches'])
        selected = [] if default_first else survivors[0]['locked_epochs']
        evidence['content_observations'] = _content_evidence(logs, preparation or SourcePreparation(logs))
        evidence['content_support'] = _support_hints(support, evidence['content_observations'])
        if treasures:
            evidence['opening_treasure_hint'] = treasures[0]
            evidence['treasure_positions'] = [dict(locked_epochs=row['locked_epochs'],
                position=row.get('relic_positions', {}).get(treasures[0]['id'], -1)) for row in survivors]
        evidence.update(origin='inferred', selected=selected,
                        reason=('default_with_content_alternatives' if default_first
                                else 'source_evidence_then_fewest_locked_epochs'), ambiguous=len(survivors) > 1)
        return selected, evidence
    finally:
        if client is not None:
            client.close()


def content_candidates(locked: tuple[str, ...], domain: str, character: str,
                       members: list[list[str]]) -> list[tuple[str, ...]]:
    """Vary only a generation dependency implicated by a missing consumed object.

    Relics revisit concrete survivors of opening evidence: tied event inputs
    remain hypotheses and can change shared pool consumption. Card/potion groups
    do not affect encounter initialization in the pinned native version.
    """
    prefix = character.upper()
    if domain == 'relic':
        independent = {prefix + str(i) + '_EPOCH' for i in (2, 4, 5, 7)} | {
            'POTION1_EPOCH', 'POTION2_EPOCH'} | {f'COLORLESS{i}_EPOCH' for i in range(1, 6)}
        candidates = {tuple(sorted(set(member) | (set(locked) & independent)))
                      for member in members}
        return sorted(candidates - {locked}, key=lambda ids: (len(ids), ids))
    if domain == 'encounter':
        nodes = {f'EVENT{i}_EPOCH' for i in range(1, 4)}
        subsets = [set(member) & nodes for member in members
                   if set(member) - nodes == set(locked) - nodes - {
                       prefix + '2_EPOCH', prefix + '5_EPOCH', prefix + '7_EPOCH',
                       prefix + '4_EPOCH', 'POTION1_EPOCH', 'POTION2_EPOCH'} - {
                           f'COLORLESS{i}_EPOCH' for i in range(1, 6)}]
    elif domain == 'colorless':
        names = [f'COLORLESS{i}_EPOCH' for i in range(1, 6)]
        nodes = set(names)
        subsets = [{n for n, bit in zip(names, bits) if bit} for bits in product((0, 1), repeat=5)]
    elif domain in {'card', 'potion'}:
        names = ([prefix + str(i) + '_EPOCH' for i in (2, 5, 7)] if domain == 'card'
                 else [prefix + '4_EPOCH', 'POTION1_EPOCH', 'POTION2_EPOCH'])
        nodes = set(names)
        subsets = [{n for n, bit in zip(names, bits) if bit} for bits in product((0, 1), repeat=3)]
    else:
        return []
    candidates = {tuple(sorted((set(locked) - nodes) | subset)) for subset in subsets}
    return sorted(candidates - {locked}, key=lambda ids: (len(ids), ids))
