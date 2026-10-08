"""Bind early creature effects to one future manual play's native hook boundary."""
from copy import deepcopy
from dataclasses import dataclass

from autospire.game.actions import ActionSpace

# The native play marker currently orders only this history. Draw, HP and
# other streams need their own hook-time cursor before they may cross a play.
_PREFIX = {'power', 'hit', 'move'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class LegacyPreplay:
    command: tuple
    trace: tuple
    source_index: int
    completion_index: int
    room_sequence: int
    revision: str
    combat_ref: str
    player_ref: str
    round_number: int
    played_cursor: int
    creature_cursor: int


def plan_legacy_preplay(logs, index, *, recorder_version, state, room, cards, enemies):
    evidence = state.get('replay_evidence', {})
    if (recorder_version != 6 or state.get('decision') != 'combat_play'
            or type(evidence.get('card_play_creature_order_version')) is not int
            or evidence['card_play_creature_order_version'] != 1
            or logs[index].get('t') not in {'power', 'hit', 'move'}):
        return None
    end = index
    while end < len(logs) and logs[end].get('t') in _PREFIX:
        end += 1
    if end == len(logs) or logs[end].get('t') != 'play':
        return None
    play = logs[end]
    if play.get('auto') is not False or type(play.get('play_index')) is not int or play['play_index'] != 0:
        return None
    trace = logs[index:end + 1]
    _require(room is not None and room.get('kind') == 'combat' and type(room.get('s')) is int
             and type(state.get('round')) is int and type(play.get('turn')) is int
             and play['turn'] == state['round'], 'preplay source round mismatch')
    _require(all(type(e.get('s')) is int and e['s'] == trace[0]['s'] + i
                 and all(type(e.get(k)) is int and e[k] == room.get(k) for k in ('act', 'floor'))
                 for i, e in enumerate(trace)), 'preplay source order mismatch')
    _require(type(play.get('c')) is int and play['c'] in cards, 'preplay card lacks prior identity')
    matches = [c for c in state['autospire']['cards'] if c['ref'] == cards[play['c']] and c['zone'] == 'hand']
    _require(len(matches) == 1 and matches[0]['kind'] == 'CARD.' + str(play.get('id'))
             and type(play.get('up')) is int and matches[0]['upgrade'] == play['up'],
             'preplay card identity mismatch')
    prefix = ('play_card', matches[0]['ref'])
    if 'target_cid' in play:
        cid = play['target_cid']
        _require(type(cid) is int and cid in enemies, 'preplay target lacks prior identity')
        target = [e for e in state['autospire']['enemies'] if e['ref'] == enemies[cid]]
        _require(len(target) == 1 and target[0]['kind'] == 'MONSTER.' + str(play.get('target')),
                 'preplay target identity mismatch')
        prefix += (target[0]['ref'],)
    _require(all(type(play.get(k)) is int and play[k] >= 0 for k in ('cost_paid', 'stars_paid'))
             and type(play.get('play_count')) is int and play['play_count'] > 0,
             'preplay source payment or count missing')
    space = ActionSpace.from_response(state)
    space.command(prefix, revision=space.revision)
    _require(all(isinstance(evidence.get(k), str) and evidence[k]
                 for k in ('creature_combat_ref', 'energy_player_ref'))
             and all(isinstance(evidence.get(k), list) for k in ('played_cards', 'creature_events')),
             'preplay missing native domain')
    return LegacyPreplay(prefix, tuple(deepcopy(trace)), index, end, room['s'], space.revision,
                          evidence['creature_combat_ref'], evidence['energy_player_ref'], state['round'],
                          len(evidence['played_cards']), len(evidence['creature_events']))


def validate_legacy_preplay(plan, before, after, ledger):
    old, new = before.get('replay_evidence', {}), after.get('replay_evidence', {})
    _require(type(new.get('card_play_creature_order_version')) is int
             and old.get('card_play_creature_order_version') == new['card_play_creature_order_version'] == 1
             and plan.revision == before['autospire']['revision']
             and plan.combat_ref == ledger.combat_ref and plan.player_ref == ledger.player_ref
             and plan.creature_cursor == ledger.cursor == len(ledger.rows)
             and ledger.opening_bound and ledger.rows == old.get('creature_events'),
             'preplay stale native input boundary')
    entries = new.get('played_cards')
    _require(isinstance(entries, list) and isinstance(old.get('played_cards'), list)
             and len(old['played_cards']) == plan.played_cursor
             and entries[:plan.played_cursor] == old['played_cards']
             and len(entries) > plan.played_cursor, 'preplay missing first native play')
    native = entries[plan.played_cursor]
    source = plan.trace[-1]
    _require(native.get('ref') == plan.command[1] and native.get('kind') == 'CARD.' + source['id']
             and type(native.get('upgrade')) is int and native['upgrade'] == source['up']
             and native.get('auto') is False and type(native.get('play_index')) is int
             and native['play_index'] == 0
             and all(type(native.get(k)) is int and native[k] == source[k]
                     for k in ('play_count', 'cost_paid', 'stars_paid'))
             and native.get('target') == (plan.command[2] if len(plan.command) == 3 else None)
             and native.get('combat_ref') == plan.combat_ref, 'preplay first native play mismatch')
    boundary = native.get('creature_cursor')
    preview = deepcopy(ledger)
    preview.observe(new)
    _require(type(boundary) is int and plan.creature_cursor < boundary <= len(preview.rows),
             'preplay invalid hook boundary')
    for event in plan.trace[:-1]:
        if event['t'] in {'hit', 'power', 'move'}:
            preview.consume(event)
    _require(preview.cursor == boundary
             and all(type(row.get('round')) is int and row['round'] == plan.round_number
                     for row in preview.rows[plan.creature_cursor:boundary]),
             'preplay source effects cross native play hook')
    return boundary
