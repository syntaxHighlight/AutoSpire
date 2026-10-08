"""Bind one real potion-use prefix to immutable, epoch-specific history cursors."""
from copy import deepcopy
from typing import Any

CURSOR_HISTORIES = {
    'creature_cursor': 'creature_events', 'play_cursor': 'played_cards',
    'draw_cursor': 'drawn_cards', 'generated_cursor': 'generated_cards',
    'departure_cursor': 'card_departures', 'flush_cursor': 'hand_flushes',
    'selection_cursor': 'selections', 'hp_cursor': 'player_hp_changes',
    'player_damage_cursor': 'player_damage_received', 'gold_cursor': 'gold_changes',
    'energy_cursor': 'energy_changes',
}
_BLOCKED_AUTO_FIELDS = ('blocked_auto_history_version', 'blocked_auto_combat_ref',
                       'blocked_auto_player_ref', 'blocked_auto_events', 'pending_blocked_auto')


def marker_cursor_histories(marker):
    """Select the complete vector carried by a validated native marker."""
    histories = dict(CURSOR_HISTORIES)
    if 'turn_end_card_cursor' in marker:
        histories['turn_end_card_cursor'] = 'turn_end_card_events'
    if 'blocked_auto_cursor' in marker:
        histories['blocked_auto_cursor'] = 'blocked_auto_events'
    return histories


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _same_json(left: Any, right: Any) -> bool:
    """JSON evidence equality must distinguish bool, integer and float values."""
    if type(left) is not type(right):
        return False
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(_same_json(left[k], right[k]) for k in left)
    if isinstance(left, list):
        return len(left) == len(right) and all(_same_json(a, b) for a, b in zip(left, right))
    return left == right


def validate_native_potion_use(before, after, *, potion_ref, potion_kind, target_ref):
    """Return a frozen marker, or None only when both engines lack capability.

    This proves the native boundary. Source consumers must still reach its
    cursor vector at potion_used, rather than treating the whole command's
    final histories as that boundary.
    """
    old, new = before.get('replay_evidence', {}), after.get('replay_evidence', {})
    if 'potion_use_history_version' not in old and 'potion_use_history_version' not in new:
        _require(not any(key in evidence for evidence in (old, new) for key in _BLOCKED_AUTO_FIELDS),
                 'potion marker missing blocked-auto capability')
        return None
    _require(type(old.get('potion_use_history_version')) is int
             and type(new.get('potion_use_history_version')) is int
             and old['potion_use_history_version'] == new['potion_use_history_version']
             and old['potion_use_history_version'] in {1, 2, 3},
             'potion marker capability changed')
    if old['potion_use_history_version'] < 3:
        _require(not any(key in evidence for evidence in (old, new) for key in _BLOCKED_AUTO_FIELDS),
                 'potion marker unexpected blocked-auto capability')
    if old['potion_use_history_version'] == 1:
        _require(not any(key in evidence for evidence in (old, new) for key in (
            'turn_end_card_history_version', 'turn_end_card_combat_ref',
            'turn_end_card_player_ref', 'turn_end_card_events', 'pending_turn_end_cards')),
            'potion marker unexpected turn-end card capability')
    for key in ('potion_use_owner_ref', 'potion_use_player_ref', 'potion_use_run_ref'):
        _require(isinstance(old.get(key), str) and bool(old[key]) and old[key] == new.get(key),
                 'potion marker owner epoch changed')
    a, b = old.get('potion_uses'), new.get('potion_uses')
    _require(isinstance(a, list) and isinstance(b, list) and _same_json(b[:len(a)], a) and len(b) == len(a) + 1,
             'potion marker history mismatch')
    row = b[-1]
    _require(isinstance(row, dict)
             and all(key in row for key in ('combat_ref', 'round', 'target_ref', 'target_kind')),
             'potion marker missing nullable evidence')
    _require(isinstance(row, dict) and type(row.get('cursor')) is int and row['cursor'] == len(a)
             and row.get('stage') == 'after_potion_used_prefix'
             and row.get('potion_ref') == potion_ref and row.get('potion_kind') == potion_kind
             and row.get('owner_ref') == old['potion_use_owner_ref']
             and row.get('player_ref') == old['potion_use_player_ref'] == old.get('energy_player_ref')
             and row.get('run_ref') == row.get('owner_run_ref') == old['potion_use_run_ref']
             and row.get('target_ref') == target_ref, 'potion marker input identity mismatch')
    if target_ref is None:
        _require(row.get('target_kind') is None, 'potion marker target mismatch')
    elif target_ref == row['player_ref']:
        _require(isinstance(row.get('player_kind'), str)
                 and row['player_kind'] == row.get('target_kind'), 'potion marker player target mismatch')
    else:
        targets = [e for e in before['autospire']['enemies'] if e['ref'] == target_ref]
        _require(len(targets) == 1 and targets[0]['kind'] == row.get('target_kind'),
                 'potion marker enemy target mismatch')
    combat = old.get('creature_combat_ref')
    locations = [event for event in new.get('creature_events', [])
                 if event.get('combat_ref') == combat]
    # A potion can be the first creature-effect-free action in a combat.
    # The native energy journal still provides an independent location anchor.
    locations += [event for event in new.get('energy_changes', [])
                  if event.get('combat_ref') == combat
                  and event.get('player_ref') == row['player_ref']]
    _require(isinstance(combat, str) and bool(combat)
             and new.get('creature_combat_ref') == combat
             and row.get('creature_combat_ref') == row.get('history_combat_ref') == combat
             and row.get('combat_ref') in {None, combat}
             and type(before.get('round')) is int
             and type(row.get('history_round')) is int and row['history_round'] == before['round']
             and (row.get('round') is None if row.get('combat_ref') is None
                  else type(row.get('round')) is int and row['round'] == before['round'])
             and type(row.get('act')) is int and row['act'] == before['context'].get('act')
             and type(row.get('act_floor')) is int
             and row['act_floor'] == before['context'].get('floor')
             and type(row.get('floor')) is int and row['floor'] >= row['act_floor']
             and bool(locations)
             and all(type(event.get('floor')) is int and event['floor'] == row['floor']
                     and type(event.get('act')) is int and event['act'] == row['act']
                     for event in locations),
             'potion marker combat domain mismatch')
    if old['potion_use_history_version'] >= 2:
        _require(all(type(ev.get('turn_end_card_history_version')) is int
                     and ev['turn_end_card_history_version'] == 4
                     and ev.get('turn_end_card_combat_ref') == combat
                     and ev.get('turn_end_card_player_ref') == row['player_ref']
                     and ev.get('pending_turn_end_cards') == [] for ev in (old, new))
                 and old['turn_end_card_history_version'] == new['turn_end_card_history_version']
                 and row.get('turn_end_card_combat_ref') == combat
                 and type(row.get('turn_end_card_cursor')) is int,
                 'potion marker turn-end card domain mismatch')
    else:
        _require('turn_end_card_cursor' not in row and 'turn_end_card_combat_ref' not in row,
                 'potion marker unexpected turn-end card capability')
    if old['potion_use_history_version'] == 3:
        # A lethal potion may supply null combat to the hook. Its independently
        # established history epoch still owns the captured journal cursor.
        _require(all(type(ev.get('blocked_auto_history_version')) is int
                     and ev['blocked_auto_history_version'] == 2
                     and ev.get('blocked_auto_combat_ref') == combat
                     and ev.get('blocked_auto_player_ref') == row['player_ref']
                     and ev.get('pending_blocked_auto') == [] for ev in (old, new))
                 and row.get('blocked_auto_combat_ref') == combat
                 and type(row.get('blocked_auto_cursor')) is int
                 and row.get('blocked_auto_pending') == [],
                 'potion marker blocked-auto domain mismatch')
    else:
        _require(not any(key in row for key in (
            'blocked_auto_cursor', 'blocked_auto_combat_ref', 'blocked_auto_pending')),
                 'potion marker unexpected blocked-auto capability')
    for cursor, history in marker_cursor_histories(row).items():
        first, last = old.get(history), new.get(history)
        _require(isinstance(first, list) and isinstance(last, list)
                 and _same_json(last[:len(first)], first) and type(row.get(cursor)) is int
                 and len(first) <= row[cursor] <= len(last), 'potion marker history cursor mismatch: ' + cursor)
    return deepcopy(row)


def require_potion_marker_cursors(marker, cursors):
    """At the source completion, every supported stream must reach its marker."""
    _require(all(type(cursors.get(key)) is int and cursors[key] == marker.get(key)
                 for key in marker_cursor_histories(marker)), 'source potion completion cursor mismatch')


def validate_simple_player_potion_marker(before, after, *, potion_ref, potion_kind):
    """Keep existing simple adapters strict while accepting the new evidence."""
    marker = validate_native_potion_use(before, after, potion_ref=potion_ref, potion_kind=potion_kind,
        target_ref=before.get('replay_evidence', {}).get('energy_player_ref'))
    if marker is None:
        return False
    # These adapters already require all effects to be in their bounded source
    # window. Broader after-used reactions belong to the effect-potion adapter.
    require_potion_marker_cursors(marker, {
        key: len(after['replay_evidence'][history])
        for key, history in marker_cursor_histories(marker).items()})
    return True
