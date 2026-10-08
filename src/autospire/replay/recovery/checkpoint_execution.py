"""Private execution certificates for source-driven, engine-owned checkpoint loads.

Plans describe source positions. Certificates here are issued by a live consumer
session, and never authorize source setters or pre-consuming restored histories.
"""

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal

from autospire.replay.evidence.blocked_auto import _same
from autospire.replay.evidence.opening_rng import validate_opening_rng
from autospire.replay.evidence.player_healing import prove_max_hp_change, prove_player_heal
from autospire.replay.evidence.potion_marker import CURSOR_HISTORIES
from autospire.replay.recovery.checkpoint import (
    validate_restored_checkpoint,
    validate_saved_checkpoint,
)
from autospire.replay.recovery.checkpoint_plan import CombatRestartPlan, ReloadLineage

HISTORIES = {**CURSOR_HISTORIES, 'turn_end_card_cursor': 'turn_end_card_events',
             'blocked_auto_cursor': 'blocked_auto_events'}
PENDING = ('pending_energy_sets', 'pending_turn_end_cards', 'pending_blocked_auto',
           'pending_creature_death_transitions')
CAPABILITIES = {'creature_history_version': {1, 2, 3}, 'energy_history_version': {1},
    'gold_history_version': {1}, 'player_hp_history_version': {1}, 'player_damage_history_version': {1},
    'player_heal_history_version': {1}, 'player_max_hp_history_version': {1},
    'hand_flush_version': {1}, 'card_departure_version': {1}, 'card_payment_version': {1},
    'turn_end_card_history_version': {4}, 'blocked_auto_history_version': {2},
    'potion_use_history_version': {1, 2, 3}, 'opening_rng_history_version': {1}, 'checkpoint_version': {1}}


def require(ok, message):
    if not ok:
        raise ValueError('checkpoint execution: ' + message)


def frozen(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


@dataclass(frozen=True)
class EntryProof:
    source_sha256: str
    lineage: ReloadLineage
    opening_json: str
    saved: object
    cursors: tuple
    seed_json: str
    map_source_index: int
    map_action_ordinal: int
    noncombat_projection: str


@dataclass(frozen=True)
class InterruptedCommandTail:
    source_sha256: str
    lineage: ReloadLineage
    exit_index: int
    input_index: int
    action_ordinal: int
    action: tuple
    before_json: str
    after_json: str
    consumed: tuple
    residual: tuple
    source_hp: int
    pending_sample_sequences: tuple


@dataclass(frozen=True)
class CheckpointEpochSeed:
    lineage: ReloadLineage
    validation: object
    resources_json: str
    header_json: str
    deck_json: str


@dataclass(frozen=True)
class StartupProof:
    source_sha256: str
    response_json: str
    heal_json: str
    player_ref: str
    max_hp: int


@dataclass(frozen=True)
class BoundResourceInput:
    index: int
    sequence: int
    action: tuple
    before_json: str
    after_json: str
    source_json: str | None = None
    following_json: str | None = None


class ResourceConsumption:
    """Checkpoint-only source-position FIFO, supplementary to original consumers.

    replay_v6_hp normalizes recorder destinations/adjacent damage; replay_energy
    proves explicit anchors and reversible translations. Neither supplies a
    run-wide acceptance cursor. This certificate supplies that missing position
    for entry, commit and interrupted-tail checks. All source callbacks still
    pass the original converter; unsupported clamped Heal requests stay unread.
    No state setter, action inference or native restore lives in this ledger.
    """

    def __init__(self, state, *, player_kind, startup=None):
        self.player_kind = player_kind
        self.hp = state['player']['hp']
        self.maximum = state['player']['max_hp']
        self.player = state['replay_evidence'].get('energy_player_ref')
        self.cursors = dict(hp_cursor=0, player_damage_cursor=0, energy_cursor=0)
        self.rows = {key: [] for key in self.cursors}
        self.heal_callback = None
        self.last_action = None
        self.actual_input = None
        self.consumed_rest_heals = set()
        self.startup = startup
        self.observe(state)
        if startup is None:
            require(not self.rows['hp_cursor'] and not self.rows['player_damage_cursor'],
                    'unproved fresh resource history origin')
        else:
            require(type(startup) is StartupProof and startup.response_json == frozen(state)
                    and startup.player_ref == self.player and startup.max_hp == self.maximum,
                    'foreign startup resource proof')
            # Only the direct, unrecorded Neow reset is initialization. The
            # following Heal stays unread until the exact initial source row.
            self.hp = 0
            self.cursors['hp_cursor'] = 1

    def bind_input(self, record, *, source=None, following=None):
        self.actual_input = BoundResourceInput(record['index'], record['sequence'], record['action'],
            frozen(record['before']), frozen(record['after']),
            frozen(source) if source is not None else None,
            frozen(following) if following is not None else None)

    def event_max_hp_heal_request(self, source, row, state):
        """Bind a native MaxHP write and Heal to the actual recorded event input."""
        proof = self.actual_input
        if proof is None or proof.source_json is None:
            return None
        supplied = json.loads(proof.source_json)
        before, after = json.loads(proof.before_json), json.loads(proof.after_json)
        if supplied.get('t') != 'outcome' or supplied.get('decision_type') != 'event':
            return None
        original = {k: v for k, v in source.items() if k not in {'dst', 'replay_hp_origin'}}
        require(proof.following_json is not None and frozen(original) == proof.following_json
                and supplied.get('outcome') == 'chosen'
                and type(supplied.get('decision_id')) is int and supplied['decision_id'] > 0
                and all(type(v) is int for v in (proof.index, proof.sequence, supplied.get('s'), source.get('s')))
                and proof.index == proof.sequence == supplied['s'] == source['s'] - 1
                and len(proof.action) == 2 and proof.action[0] == 'choose_option'
                and before['decision'] == 'event_choice' and after['decision'] == 'map_select'
                and frozen(state) == proof.after_json, 'event Heal lacks its frozen actual source input')
        choices = [choice for choice in before['autospire'].get('choices') or []
                   if choice.get('ref') == proof.action[1]]
        require(len(choices) == 1 and choices[0].get('kind') == supplied.get('option_id')
                and type(choices[0].get('context')) is str
                and type(row.get('room_kind')) is str and row['room_kind'].startswith('EVENT.')
                and choices[0]['context'].startswith(row.get('room_kind', '') + ':')
                and choices[0].get('action') == 'choose_option' and choices[0].get('enabled') is True,
                'event Heal caller mismatch')
        heal = prove_player_heal(before, after, source, player_kind=self.player_kind, exact=True)
        maximum = prove_max_hp_change(before, after, heal, maximum=self.maximum)
        old, new = before['replay_evidence'], after['replay_evidence']
        require(old.get('energy_combat_ref') is None and new.get('energy_combat_ref') is None
                and old.get('energy_player_ref') == new.get('energy_player_ref') == self.player == heal['player_ref']
                and type(old.get('energy_pcs_ref')) is str and old['energy_pcs_ref']
                and old['energy_pcs_ref'] == new.get('energy_pcs_ref')
                and before.get('round') is None and after.get('round') is None
                and heal.get('round') is None and heal.get('room_type') == 'Event'
                and before['context'].get('room_type') == 'Event'
                and after['context'].get('room_type') == 'Map'
                and all(type(supplied.get(k)) is int and supplied[k] == source[k] == heal[k]
                        for k in ('act', 'floor'))
                and all(type(frame['context'].get(k)) is int and frame['context'][k] == heal[n]
                        for frame in (before, after) for k, n in (('act', 'act'), ('floor', 'act_floor')))
                and len(old['player_hp_changes']) == self.cursors['hp_cursor']
                and _same(new['player_hp_changes'][-1], row)
                and before['player']['hp'] == self.hp == row['before']
                and heal['after'] == row['after'] == after['player']['hp'],
                'unproved noncombat event Heal closure')
        return maximum

    def rest_heal_request(self, source, row, state):
        proof = self.actual_input
        if proof is None:
            return False
        before, after = json.loads(proof.before_json), json.loads(proof.after_json)
        if before['decision'] != 'rest_site':
            return False
        require(type(source.get('s')) is int and proof.sequence == proof.index == source['s']
                and len(proof.action) == 2 and proof.action[0] == 'choose_option'
                and frozen(state) == proof.after_json and after['decision'] == 'map_select',
                'rest Heal lacks its actual input')
        choices = [choice for choice in before['autospire'].get('choices') or []
                   if choice.get('ref') == proof.action[1]]
        require(len(choices) == 1 and choices[0].get('kind') == 'HEAL'
                and choices[0].get('action') == 'choose_option'
                and choices[0].get('context') == 'rest_site' and choices[0].get('enabled') is True,
                'rest Heal caller mismatch')
        heal = prove_player_heal(before, after, source, player_kind=self.player_kind,
                                 maximum=self.maximum, exact=True)
        require((proof.index, proof.before_json, heal['cursor']) not in self.consumed_rest_heals,
                'reused rest Heal request')
        require((heal['write_cursor'] is None and row is None)
                or (row is not None and heal['write_cursor'] is not None
                    and heal['after'] == row['after']), 'rest Heal owned write mismatch')
        old, new = before['replay_evidence'], after['replay_evidence']
        require(old.get('energy_combat_ref') is None and new.get('energy_combat_ref') is None
                and old.get('energy_player_ref') == new.get('energy_player_ref') == self.player
                and heal.get('round') is None and heal.get('room_type') == 'RestSite'
                and type(before['context'].get('act')) is int and before['context']['act'] == source['act']
                and type(before['context'].get('floor')) is int and type(heal.get('act_floor')) is int
                and before['context']['floor'] == heal['act_floor']
                and before['player']['hp'] == heal['before'] == self.hp
                and before['player']['max_hp'] == after['player']['max_hp'] == self.maximum
                and len(old['player_hp_changes']) == self.cursors['hp_cursor']
                and len(new['player_hp_changes']) == len(old['player_hp_changes']) + int(heal['write_cursor'] is not None)
                and (row is None or _same(new['player_hp_changes'][-1], row)),
                'unproved noncombat rest Heal closure')
        return heal

    def observe(self, state):
        ev = state.get('replay_evidence', {})
        require(ev.get('energy_player_ref') == self.player, 'resource player changed')
        for key, previous in self.rows.items():
            rows = ev.get(HISTORIES[key])
            require(type(rows) is list and len(rows) >= len(previous)
                    and _same(rows[:len(previous)], previous), 'resource history prefix changed: ' + key)
            require(all(type(row) is dict and type(row.get('cursor')) is int and row['cursor'] == i
                        and row.get('player_ref') == self.player and row.get('player_kind') == self.player_kind
                        for i, row in enumerate(rows)), 'resource history identity changed: ' + key)
            for row in rows:
                require(all(type(row.get(k)) is int and row[k] >= 1 for k in ('act', 'floor', 'act_floor'))
                        and (row.get('round') is None or type(row['round']) is int and row['round'] >= 1),
                        'resource history location type: ' + key)
                if key in {'hp_cursor', 'energy_cursor'}:
                    require(all(type(row.get(k)) is int for k in ('before', 'after', 'delta'))
                            and min(row['before'], row['after']) >= 0
                            and row['delta'] == row['after'] - row['before'],
                            'resource write arithmetic: ' + key)
                else:
                    require(row.get('receiver_ref') == self.player and row.get('receiver_kind') == self.player_kind
                            and all(type(row.get(k)) is int and row[k] >= 0 for k in
                                    ('unblocked_damage', 'blocked_damage', 'overkill_damage', 'hp_cursor'))
                            and all(type(row.get(k)) is bool for k in
                                    ('was_target_killed', 'was_fully_blocked', 'was_block_broken')),
                            'player damage receipt type')
                if key == 'energy_cursor':
                    require(row.get('operation') in {'reset_energy', 'assignment', 'gain_energy', 'lose_energy'}
                            and (row.get('operation') == 'reset_energy' and row.get('requested') is None
                                 or type(row.get('requested')) is str), 'energy operation type')
                    require(all(type(row.get(k)) is str and row[k] for k in ('pcs_ref', 'combat_ref')),
                            'energy receipt domain')
            self.rows[key] = deepcopy(rows)

    def idle(self, state):
        self.observe(state)
        require(self.startup is None and self.heal_callback is None
                and all(self.cursors[k] == len(v) for k, v in self.rows.items()),
                'unconsumed resource history')
        require(type(state['player']['hp']) is int and self.hp == state['player']['hp']
                and self.maximum == state['player']['max_hp'], 'resource HP boundary mismatch')

    def consume_potion_energy_input(self, proof, state):
        """Consume only the independently proved write of this actual input."""
        from autospire.replay.evidence.effect_potion import PotionEnergyInput
        require(type(proof) is PotionEnergyInput and self.actual_input is not None,
                'missing actual potion energy input')
        record = self.actual_input
        require(record.index == proof.completion_index and record.sequence == proof.completion_sequence
                and record.action == proof.command and record.before_json == proof.before_json
                and record.after_json == proof.after_json and frozen(state) == proof.after_json,
                'foreign actual potion energy input')
        self.observe(state)
        cursor = self.cursors['energy_cursor']
        require(cursor == proof.start_cursor and proof.end_cursor == cursor + 1
                and len(self.rows['energy_cursor']) == proof.end_cursor
                and frozen(self.rows['energy_cursor'][cursor]) == proof.row_json,
                'reused or unconsumed potion energy input')
        before = json.loads(record.before_json)
        candidates = [p for p in before['autospire']['potions'] if p['kind'] == 'POTION.CURE_ALL']
        row = self.rows['energy_cursor'][cursor]
        require(proof.potion_kind == 'POTION.CURE_ALL' and len(candidates) == 1
                and proof.potion_ref == candidates[0]['ref'] and record.action == ('use_potion', proof.potion_ref)
                and type(proof.requested) is int and proof.requested > 0
                and row['operation'] == 'gain_energy' and row['delta'] == proof.requested,
                'changed potion energy request')
        self.cursors['energy_cursor'] = proof.end_cursor

    def consume(self, source, state, *, enemies, card_ref=None):
        self.observe(state)
        event = source.get('t')
        if event == 'max_hp' and source.get('dst') in (None, 'player', self.player_kind.split('.', 1)[1]):
            require(type(source.get('max_hp')) is int and source['max_hp'] == state['player']['max_hp'],
                    'maximum HP source mismatch')
            self.maximum = source['max_hp']
        if event == 'hp' and source.get('dst') == 'player':
            require(type(source.get('hp')) is int and 'dst_cid' not in source, 'source HP type/identity')
            if self.startup is not None:
                original = {k: v for k, v in source.items() if k not in {'dst', 'replay_hp_origin'}}
                require(frozen(original) == self.startup.heal_json and self.cursors['hp_cursor'] == 1,
                        'initial Neow Heal source changed')
                row = self.rows['hp_cursor'][1]
                require(source.get('src') == 'heal' and source['d'] == source['hp'] == row['after']
                        and row['before'] == 0 and row['delta'] == source['d'], 'initial Neow Heal mismatch')
                self.hp = row['after']
                self.cursors['hp_cursor'] = 2
                self.startup = None
                return
            if self.heal_callback is not None:
                require(all(type(source.get(k)) is int for k in ('s', 'd', 'act', 'floor'))
                        and source['s'] == self.heal_callback[0] and source['d'] == self.heal_callback[1]
                        and (source['act'], source['floor']) == self.heal_callback[2:]
                        and source.get('src') is None and source['hp'] == self.hp,
                        'healing callback mismatch')
                self.heal_callback = None
                return
            if 'd' not in source or source.get('d') == 0:
                require(source['hp'] == self.hp, 'unproved source HP snapshot')
                return
            cursor = self.cursors['hp_cursor']
            if source.get('src') == 'heal':
                row = self.rows['hp_cursor'][cursor] if cursor < len(self.rows['hp_cursor']) else None
                rest = self.rest_heal_request(source, row, state)
                if rest:
                    self.consumed_rest_heals.add((self.actual_input.index, self.actual_input.before_json, rest['cursor']))
                    self.hp = rest['after']
                    self.cursors['hp_cursor'] += int(rest['write_cursor'] is not None)
                    return
            require(cursor < len(self.rows['hp_cursor']), 'source HP write absent')
            row = self.rows['hp_cursor'][cursor]
            require(all(type(row.get(k)) is int for k in ('before', 'after', 'delta'))
                    and row['before'] == self.hp and row['delta'] == row['after'] - row['before']
                    and all(type(source.get(k)) is int and source[k] == row.get(k) for k in ('act', 'floor')),
                    'source HP write domain mismatch')
            delta = source.get('d')
            require(type(delta) is int and delta != 0, 'source HP delta type')
            if source.get('src') == 'heal':
                event_maximum = self.event_max_hp_heal_request(source, row, state)
                if event_maximum is not None:
                    # No cursor or resource state changes until the entire
                    # actual-input certificate and source callback have passed.
                    self.hp, self.maximum, self.cursors['hp_cursor'] = row['after'], event_maximum, cursor + 1
                    return
                require(type(row.get('round')) is int and row['round'] > 0
                            and delta > 0 and source['hp'] == self.hp + delta
                            and source['hp'] == row['after'] and delta == row['delta'],
                            'unproved source healing request or clamp')
                self.heal_callback = (source['s'] + 1, delta, source['act'], source['floor'])
            else:
                require(source['hp'] == row['after'] and delta == row['delta'], 'source HP write mismatch')
            self.hp = row['after']
            self.cursors['hp_cursor'] += 1
        if event == 'hit' and source.get('dst') in ('player', self.player_kind.split('.', 1)[1]):
            cursor = self.cursors['player_damage_cursor']
            require(cursor < len(self.rows['player_damage_cursor']), 'source player damage absent')
            row = self.rows['player_damage_cursor'][cursor]
            dealer = enemies.get(source.get('src_cid')) if 'src_cid' in source else self.player
            require(row.get('dealer_ref') == dealer and row.get('receiver_ref') == self.player
                    and type(source.get('dmg')) is int and source['dmg'] == row.get('unblocked_damage')
                    and type(source.get('blocked')) is int and source['blocked'] == row.get('blocked_damage')
                    and type(source.get('killed')) is bool and source['killed'] is row.get('was_target_killed')
                    and type(row.get('hp_cursor')) is int and row['hp_cursor'] == self.cursors['hp_cursor']
                    and all(type(source.get(k)) is int and source[k] == row.get(k) for k in ('act', 'floor')),
                    'source player damage mismatch')
            require((source.get('card') is None and row.get('card_ref') is None)
                    or row.get('card_kind') == 'CARD.' + str(source.get('card')), 'source damage card mismatch')
            self.cursors['player_damage_cursor'] += 1
        if event == 'turn' and source.get('side') == 'player':
            cursor = self.cursors['energy_cursor']
            rows = self.rows['energy_cursor'][cursor:cursor + 2]
            ev = state['replay_evidence']
            require(len(rows) == 2 and rows[0].get('operation') == 'reset_energy'
                    and rows[1].get('operation') == 'assignment'
                    # reset_energy is a Prefix receipt, not a zero assignment.
                    # The following actual setter carries the write itself.
                    and rows[0].get('before') == rows[0].get('after') == rows[1].get('before')
                    and rows[0].get('delta') == 0 and rows[0].get('requested') is None
                    and type(rows[1].get('after')) is int and rows[1]['after'] > 0
                    and type(state.get('max_energy')) is int and rows[1]['after'] == state['max_energy']
                    and rows[1].get('requested') == str(rows[1]['after'])
                    and rows[1].get('delta') == rows[1]['after'] - rows[1]['before']
                    and all(row.get('pcs_ref') == ev.get('energy_pcs_ref')
                            and row.get('combat_ref') == ev.get('energy_combat_ref') for row in rows)
                    and all(type(source.get(k)) is int and source[k] == row.get(k)
                            for row in rows for k in ('act', 'floor'))
                    and all(type(source.get('n')) is int and source['n'] == row.get('round') for row in rows)
                    and type(state.get('round')) is int and state['round'] == source['n'],
                    'unproved opening/turn energy reset')
            previous = self.rows['energy_cursor'][cursor - 1] if cursor else None
            require(previous is not None and previous['pcs_ref'] == rows[0]['pcs_ref']
                    and previous['after'] == rows[0]['before']
                    or (previous is None or previous['pcs_ref'] != rows[0]['pcs_ref']) and rows[0]['before'] == 0,
                    'unproved reset energy starting balance')
            self.cursors['energy_cursor'] += 2
        if event == 'play':
            paid = source.get('cost_paid')
            require(type(paid) is int and paid >= 0, 'source payment type')
            if paid:
                cursor = self.cursors['energy_cursor']
                require(cursor < len(self.rows['energy_cursor']), 'source payment energy absent')
                row = self.rows['energy_cursor'][cursor]
                require(row.get('operation') == 'lose_energy' and row.get('requested') == str(paid)
                        and type(row.get('before')) is int and row.get('after') == max(0, row['before'] - paid)
                        and row.get('delta') == row['after'] - row['before']
                        and all(type(source.get(k)) is int and source[k] == row.get(k) for k in ('act', 'floor')),
                        'source payment energy mismatch')
                self.cursors['energy_cursor'] += 1
            self.last_action = (source.get('id'), card_ref)
        if event == 'power' and source.get('id') == 'BORROWED_TIME_POWER':
            # This source callback must bind the actual Borrowed Time card and
            # its observable energy stat; unrelated gain/loss writes stay unread.
            require(self.last_action is not None and self.last_action[0] == 'BORROWED_TIME',
                    'Borrowed Time energy lacks actual card')
            card = next((card for card in state['autospire']['cards'] if card['ref'] == self.last_action[1]), None)
            supplied = (card.get('stats') or {}).get('energy') if card is not None else None
            amount = Decimal(supplied) if type(supplied) in (int, str) else Decimal('NaN')
            cursor = self.cursors['energy_cursor']
            require(amount.is_finite() and amount == int(amount) and amount > 0
                    and cursor < len(self.rows['energy_cursor']),
                    'unsupported Borrowed Time energy stat')
            amount = int(amount)
            row = self.rows['energy_cursor'][cursor]
            require(row.get('operation') == 'gain_energy' and row.get('requested') == str(amount)
                    and row.get('delta') == amount and row.get('after') == row.get('before', -amount) + amount,
                    'Borrowed Time energy mismatch')
            self.cursors['energy_cursor'] += 1


class CheckpointExecution:
    """One fresh process owns its proofs, native IDs, ordinals and epoch seeds."""

    def __init__(self, plan, *, build_sha256, target, recover, validated_tails=()):
        require(type(plan) is CombatRestartPlan and type(target) is ReloadLineage,
                'immutable plan and lineage required')
        require(target in (*plan.earlier_reloads, plan.restart), 'foreign lineage')
        self.plan, self.build_sha256, self.target, self.recover = plan, build_sha256, target, recover
        self.validated_tails = tuple(validated_tails)
        self.entries = {}
        self.tail = None
        self.controls = []
        self.actions = []
        self.map_actions = []
        self.loads = []
        self.openings = {}
        self.resources = None
        self.epochs = []
        self.last_input = None
        self.client = None
        self.startup = None

    def prove_startup(self, state):
        """Pinned Neow closure from the unique first start_run return only."""
        ev = state['replay_evidence']
        if ev.get('player_hp_changes') == []:
            return None
        require(self.client is not None and self.client.current is state and not self.actions
                and not self.loads and self.startup is None, 'not the unique fresh start_run response')
        rows = [self.plan.row(i) for i in range(6)]
        header, deck, map_row, heal, room, act = rows
        require([r['t'] for r in rows] == ['header', 'deck', 'map', 'hp', 'room', 'act']
                and header['replay_version'] == 6 and header['ascension'] == 10
                and map_row.get('ancient') == room.get('id') == 'NEOW'
                and map_row.get('ancient_coord') == room.get('coord') == '3,0'
                and room.get('kind') == 'event' and act.get('name') in {'UNDERDOCKS', 'OVERGROWTH'},
                'unsupported startup source stage')
        require(all(type(r.get('s')) is int and r['s'] == i for i, r in enumerate(rows))
                and all(type(r.get('act')) is int and r['act'] == 1 for r in rows)
                and all(type(r.get('floor')) is int and r['floor'] == (0 if i < 4 else 1)
                        for i, r in enumerate(rows)), 'startup source position changed')
        maximum, player = header.get('starting_max_hp'), ev.get('energy_player_ref')
        hp_rows = ev.get('player_hp_changes')
        require(type(maximum) is int and maximum > 0 and type(player) is str and player
                and state['player']['max_hp'] == maximum and type(hp_rows) is list and len(hp_rows) == 2
                and ev.get('player_hp_history_version') == 1 and ev.get('player_damage_received') == [],
                'unsupported startup resource writes')
        amount = maximum * 4 // 5
        for i, row in enumerate(hp_rows):
            require(type(row) is dict and type(row.get('cursor')) is int and row['cursor'] == i
                    and row.get('player_ref') == player and row.get('player_kind') == 'CHARACTER.' + header['character']
                    and all(type(row.get(k)) is int and row[k] == v for k, v in
                            (('act', 1), ('floor', 1), ('act_floor', 1),
                             ('before', maximum if i == 0 else 0), ('after', 0 if i == 0 else amount),
                             ('delta', -maximum if i == 0 else amount)))
                    and row.get('round') is None and row.get('room_type') == 'Event'
                    and row.get('room_kind') == 'EVENT.NEOW', 'startup Neow write mismatch')
        require(type(heal.get('d')) is int and type(heal.get('hp')) is int
                and not heal.keys() - {'t', 's', 'ms', 'act', 'floor', 'd', 'hp', 'src'}
                and heal['d'] == heal['hp'] == amount and heal.get('src') == 'heal'
                and 'dst' not in heal and 'dst_cid' not in heal
                and state['player']['hp'] == amount and state['decision'] == 'event_choice'
                and all(type(state['context'].get(k)) is int and state['context'][k] == 1 for k in ('act', 'floor')),
                'startup Neow Heal assertion mismatch')
        proof = StartupProof(self.plan.source_sha256, frozen(state), frozen(heal), player, maximum)
        self.startup = proof
        return proof

    def lineage_at_entry(self, index):
        return next((r for r in (*self.plan.earlier_reloads, self.plan.restart)
                     if r.original_first_input_index == index and r.resume_index <= self.target.resume_index), None)

    def record_input(self, index, sequence, action, before, after):
        record = dict(index=index, sequence=sequence, action=tuple(action), ordinal=len(self.actions) + 1,
                      before=deepcopy(before), after=deepcopy(after))
        self.last_input = record
        if self.resources is not None:
            source = self.plan.row(index)
            following = (self.plan.row(index + 1)
                         if source.get('t') == 'outcome' and source.get('decision_type') == 'event' else None)
            self.resources.bind_input(record, source=source, following=following)
        self.actions.append({k: record[k] for k in ('index', 'sequence', 'action', 'ordinal')})
        self.actions[-1].update(before_sha256=hashlib.sha256(frozen(before).encode()).hexdigest(),
                                after_sha256=hashlib.sha256(frozen(after).encode()).hexdigest())
        if action[0] == 'select_map_node':
            self.map_actions.append(record)

    def prove_entry(self, lineage, index, state, cursors, *, resources, noncombat=()):
        require(index == lineage.original_first_input_index and lineage.resume_index not in self.entries,
                'wrong or repeated EntryProof position')
        require(tuple(self.loads) == tuple(r.resume_index for r in self.plan.earlier_reloads
                                          if r.resume_index < lineage.resume_index), 'earlier native load not executed')
        opening = self.openings.get(lineage.original_combat_start_index)
        require(opening is not None and opening.combat_ref == state['replay_evidence'].get('creature_combat_ref'),
                'missing original opening RNG proof')
        require(self.map_actions and self.map_actions[-1]['index'] <= lineage.original_room_index,
                'missing actual map entrance')
        action = self.map_actions[-1]
        require(action['index'] >= max((r.resumed_room_index for r in self.plan.earlier_reloads
                                       if r.resume_index < lineage.resume_index), default=0), 'stale map entrance')
        saved = validate_saved_checkpoint(self.plan.row(lineage.saved_header_index), self.plan.row(lineage.resume_index),
            self.plan.row(lineage.resumed_room_index), state['replay_evidence'], expected_build_sha256=self.build_sha256,
            expected_capture_action_ordinal=len(self.map_actions), expected_reload_count=lineage.expected_reload_count)
        player = saved.capture.saved_projection['players'][0]
        before = action['before']
        require(all(type(before['player'].get(k)) is int and before['player'][k] == player[n]
                    for k, n in (('hp', 'current_hp'), ('max_hp', 'max_hp'), ('gold', 'gold'))),
                'pre-room resource seed differs from actual map input')
        require(resources['hp'] == state['player']['hp'] and resources['gold'] == state['player']['gold'],
                'unproved entry source resources')
        evidence = state['replay_evidence']
        require(cursors.keys() == HISTORIES.keys()
                and all(type(cursors[k]) is int and type(evidence.get(history)) is list
                        and cursors[k] == len(evidence[history]) for k, history in HISTORIES.items()),
                'original entrance has unread native history')
        require(all(type(evidence.get(k)) is list and evidence[k] == [] for k in PENDING),
                'original entrance has pending native task')
        proof = EntryProof(self.plan.source_sha256, lineage, frozen(opening.__dict__), saved,
                           tuple(cursors.items()), frozen(player), action['index'], len(self.map_actions),
                           sample_projection(noncombat, ascension=self.plan.row(0)['ascension']))
        self.entries[lineage.resume_index] = proof
        return proof

    def should_restore(self, lineage):
        return lineage.resume_index < self.target.resume_index or self.recover

    def entry_audit(self):
        return [dict(resume_index=index, original_room_index=proof.lineage.original_room_index,
            first_input_index=proof.lineage.original_first_input_index,
            map_source_index=proof.map_source_index, map_action_ordinal=proof.map_action_ordinal,
            checkpoint_id=proof.saved.capture.checkpoint_id, epoch=proof.saved.capture.epoch,
            save_sha256=proof.saved.capture.save_sha256, schema_version=proof.saved.capture.schema_version,
            saved_rng_counters=proof.saved.rng_counters, consumed=proof.cursors,
            noncombat_projection=proof.noncombat_projection,
            opening_sha256=hashlib.sha256(proof.opening_json.encode()).hexdigest(),
            source_seed_sha256=hashlib.sha256(proof.seed_json.encode()).hexdigest())
            for index, proof in self.entries.items()]

    def restore(self, proof, client, state):
        require(type(proof) is EntryProof and self.entries.get(proof.lineage.resume_index) is proof,
                'foreign or fabricated EntryProof')
        require(any(type(tail) is InterruptedCommandTail and tail.source_sha256 == self.plan.source_sha256
                    and tail.lineage == proof.lineage for tail in self.validated_tails), 'unvalidated abandoned source')
        require(proof.lineage.resume_index not in self.loads, 'duplicate native load')
        require(client is self.client and client.current is state, 'checkpoint client or current response changed')
        cap = proof.saved.capture
        after = client.restore_replay_checkpoint(cap.checkpoint_id, expected_epoch=cap.epoch)
        restored = validate_restored_checkpoint(proof.saved, state, after)
        old, new = state['replay_evidence'], after['replay_evidence']
        require(all(type(old.get(k)) is int and old[k] in versions
                    and _same(old[k], new.get(k)) for k, versions in CAPABILITIES.items()),
                'restored evidence capability changed')
        require(all(type(new.get(history)) is list for history in HISTORIES.values())
                and all(type(new.get(k)) is list and new[k] == [] for k in PENDING),
                'restored evidence stream missing or pending')
        require(new.get('player_heals') == [] and new.get('player_max_hp_changes') == [],
                'restored healing operation journal not fresh')
        seed = CheckpointEpochSeed(proof.lineage, restored, proof.seed_json,
            proof.saved.header_json, frozen(self.plan.row(proof.lineage.saved_deck_index)))
        self.loads.append(proof.lineage.resume_index)
        self.controls.append(dict(operation='restore_replay_checkpoint', resume_index=proof.lineage.resume_index,
            checkpoint_id=cap.checkpoint_id, epoch=restored.epoch, native_reload_count=restored.native_reload_count))
        self.epochs.append(seed)
        return seed, after

    def prove_opening(self, index, state, source, player_kind):
        if any(index in (r.original_combat_start_index, r.resumed_combat_start_index)
               for r in (*self.plan.earlier_reloads, self.plan.restart)):
            self.openings[index] = validate_opening_rng(state, source, player_kind=player_kind)

    def finish_tail(self, index, state, consumed, *, source_hp, pending_samples, windows_idle, source_deck):
        r = self.target
        require(not self.recover and index == r.exit_index and r.resume_index in self.entries,
                'wrong interrupted boundary or missing entry')
        require(windows_idle and self.resources.heal_callback is None, 'unproved pending source window')
        require(self.actions and self.actions[-1]['index'] == r.last_input_index, 'last actual source input mismatch')
        action = self.last_input
        require(r.interrupted_end_turn_index is None or (action['action'] == ('end_turn',)
                and action['index'] == r.interrupted_end_turn_index), 'missing actual interrupted end_turn')
        before, after, current = (action['before']['replay_evidence'], action['after']['replay_evidence'],
                                  state['replay_evidence'])
        require(_same(after, current), 'evidence changed after final actual input')
        require(all(type(before.get(key)) is int and before[key] in versions
                    and _same(before.get(key), after.get(key)) for key, versions in CAPABILITIES.items()),
                'capability changed during interrupted input')
        require(all(type(before.get(key)) is str and before[key] and _same(before[key], after.get(key))
                    for key in ('energy_player_ref', 'energy_pcs_ref', 'energy_combat_ref', 'creature_combat_ref',
                                'potion_use_owner_ref', 'potion_use_player_ref', 'potion_use_run_ref')),
                'native domain changed during interrupted input')
        require(all(type(current.get(k)) is list and current[k] == [] for k in PENDING),
                'pending native task at interrupted boundary')
        require(_same(before.get('potion_uses'), after.get('potion_uses'))
                and after.get('pending_selection_cause') is None,
                'unconsumed potion or selection during interrupted input')
        require(consumed.keys() == HISTORIES.keys(), 'incomplete interrupted stream vector')
        residual = []
        for key, history in HISTORIES.items():
            a, b = before.get(history), after.get(history)
            c = consumed.get(key)
            require(type(a) is list and type(b) is list and _same(b[:len(a)], a)
                    and type(c) is int and len(a) <= c <= len(b), 'unbound stream suffix: ' + history)
            if c != len(b):
                require(r.interrupted_end_turn_index is not None and key in {
                    'creature_cursor', 'draw_cursor', 'generated_cursor', 'hp_cursor', 'player_damage_cursor',
                    'energy_cursor'}, 'unsupported interrupted suffix: ' + history)
                residual.append((key, c, len(b)))
        exit = self.plan.row(index)
        require(not exit.keys() - {'t', 's', 'ms', 'terminal_reason', 'run_time', 'floors', 'is_game_over',
                                   'hp', 'max_hp', 'final_deck', 'final_relics', 'capture_status'},
                'unsupported interrupted end assertion')
        require(exit.get('terminal_reason') == 'left_run' and exit.get('is_game_over') is False
                and exit.get('capture_status') == 'complete', 'incomplete interrupted capture')
        require(type(source_hp) is int and source_hp == self.resources.hp == exit.get('hp'),
                'unproved interrupted source-position HP')
        require(type(exit.get('max_hp')) is int and exit['max_hp'] == self.resources.maximum
                == state['player']['max_hp'], 'interrupted maximum HP mismatch')
        deck = [card for card in action['before']['autospire']['cards'] if card['zone'] == 'deck']
        require(type(source_deck) is list and _same(source_deck, exit.get('final_deck')),
                'interrupted source deck identity changed')
        require(all(type(card.get('up', 0)) is int and type(card.get('c')) is int
                    and not card.keys() - {'c', 'id', 'up'} for card in exit['final_deck'])
                and [(card.get('kind'), card.get('upgrade')) for card in deck]
                == [('CARD.' + card['id'], card.get('up', 0)) for card in exit['final_deck']],
                'unproved interrupted permanent deck')
        require([relic['kind'] for relic in action['before']['autospire']['relics']]
                == ['RELIC.' + relic for relic in exit['final_relics']], 'unproved interrupted relics')
        require(_same(deck, [card for card in state['autospire']['cards'] if card['zone'] == 'deck'])
                and _same(action['before']['autospire']['relics'], state['autospire']['relics']),
                'interrupted unproved permanent resource change')
        tail = InterruptedCommandTail(self.plan.source_sha256, r, index, action['index'], action['ordinal'],
            action['action'], frozen(before), frozen(after), tuple(consumed.items()), tuple(residual), source_hp,
            tuple(sample['sequence'] for sample in pending_samples))
        self.tail = tail
        return tail


def sample_projection(samples, *, ascension):
    """Compare full model graphs using public physical order, never GUID sorting."""
    from autospire.game.actions import ActionSpace
    from autospire.game.observation import ObservationAdapter
    result = []
    for sample in samples:
        raw = sample['observation']
        observation = ObservationAdapter(game_build='24724944', ascension=ascension).encode(raw)
        extension = raw['autospire']
        space = ActionSpace.from_response(raw)
        selection_indices = space.selection.candidates if space.selection is not None else {}
        names = {name: name for name in ('context', 'player', 'prompt', 'terminal')}
        for collection in ('cards', 'enemies', 'relics', 'potions', 'effects', 'pets', 'orbs', 'choices', 'rewards', 'map'):
            items = list(extension.get(collection) or [])
            if collection == 'cards':
                # Native intentionally hides draw order by sorting opaque refs.
                # Its visible multiset, including every property, is the model
                # information; deck/hand/discard and selectors retain order.
                def visible(value):
                    if type(value) is dict:
                        return {k: visible(v) for k, v in value.items() if k != 'ref'}
                    if type(value) is list:
                        return [visible(v) for v in value]
                    return value
                draw = iter(sorted((item for item in items if item['zone'] == 'draw'),
                                   key=lambda item: (frozen(visible(item)), selection_indices.get(item['ref'], -1))))
                items = [next(draw) if item['zone'] == 'draw' else item for item in items]
            for i, item in enumerate(items):
                require(item['ref'] not in names, 'aliased public model reference')
                names[item['ref']] = f'{collection}:{i}'
                if collection == 'cards':
                    for kind in ('enchantment', 'affliction'):
                        effect = item.get(kind)
                        if effect is not None:
                            require(effect['ref'] not in names, 'aliased card effect reference')
                            names[effect['ref']] = f'{collection}:{i}:{kind}'
        prompt = extension.get('prompt') or {}
        if prompt.get('kind') == 'bundle_select':
            for i, item in enumerate(prompt['candidates']):
                require(item['ref'] not in names, 'aliased bundle reference')
                names[item['ref']] = f'bundle:{i}'
        for i, alternative in enumerate(prompt.get('alternatives') or []):
            require(alternative['ref'] not in names, 'aliased reward alternative reference')
            names[alternative['ref']] = f'alternative:{i}'

        def name(ref):
            if ref in names:
                return names[ref]
            prefixes = [key for key in names if ref.startswith(key + ':')]
            require(bool(prefixes), 'unbound public model reference')
            prefix = max(prefixes, key=len)
            return names[prefix] + ref[len(prefix):]

        entities = sorted((name(entity.ref), entity.entity_type, entity.categories,
                     {k: (str(v.value), str(v.status)) for k, v in entity.numbers.items()})
                    for entity in observation.entities)
        relations = sorted((name(r.source), r.kind, name(r.target)) for r in observation.relations)
        action = [names.get(token, token) for token in sample['action']]
        commands = sorted((tuple(names.get(token, token) for token in tokens), command)
                          for tokens, command in space.commands.items())
        selection = None if space.selection is None else (
            sorted((names[ref], index) for ref, index in space.selection.candidates.items()),
            space.selection.minimum, space.selection.maximum, space.selection.cancelable)
        decoded = space.command(tuple(sample['action']), revision=space.revision)
        result.append((sample['sequence'], entities, relations, action,
                       commands, selection, space.terminal, decoded,
                       {k: v for k, v in sample.items() if k not in {'observation', 'action'}}))
    return hashlib.sha256(frozen(result).encode()).hexdigest()
