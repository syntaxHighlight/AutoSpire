"""Consume exact native turn-end transfers at a verified source flush boundary."""

from copy import deepcopy
from dataclasses import dataclass


def _require(ok, message):
    if not ok:
        raise ValueError('turn-end cards: ' + message)


def _same_json(left, right):
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(_same_json(left[key], right[key]) for key in left)
    if type(left) is list:
        return len(left) == len(right) and all(_same_json(a, b) for a, b in zip(left, right))
    return left == right


TERMINAL_AUXILIARY_KEYS = ('gold_history_version', 'gold_changes', 'energy_history_version',
    'energy_changes', 'energy_player_ref', 'energy_pcs_ref', 'pending_energy_sets',
    'creature_history_version', 'creature_combat_ref', 'creature_events',
    'creature_death_transition_version', 'pending_creature_death_transitions', 'player_damage_received')


_IDENTITY = ('operation_id', 'ordinal', 'card_ref', 'card_kind', 'upgrade',
             'card_owner_ref', 'player_ref', 'player_kind', 'pcs_ref', 'combat_ref',
             'act', 'floor', 'act_floor', 'round')
_DETAILS = ('destination', 'index', 'receipt_cursor', 'result_success',
            'result_old_pile', 'result_target_pile', 'position', 'skip_visuals')
_DIAGNOSTICS = _IDENTITY + _DETAILS + ('cursor', 'stage', 'error',
    'caused_by_ethereal', 'cancellation_reason', 'native_is_ending')
_COMPLETION = ('first_cursor', 'disposition', 'target_pile', 'play_cancelled')


@dataclass(frozen=True)
class TurnEndTransfer:
    operation_id: int
    ordinal: int
    card_id: int
    card_ref: str
    first_cursor: int
    last_cursor: int
    target_pile: str = 'Discard'
    caused_by_ethereal: bool = False


@dataclass(frozen=True)
class TurnEndCancellation:
    operation_id: int
    ordinal: int
    card_id: int
    card_ref: str
    first_cursor: int
    last_cursor: int
    play_cancelled: bool


class TurnEndCardTimeline:
    """A combat-owned cursor; observation alone never consumes an operation.

    The caller supplies a source-verified end-turn/flush and the hand before
    subsequent draws. Callback effects still belong to their existing ledgers.
    No final card pile is consulted or used to infer a missing movement.
    """

    def __init__(self, *, combat_ref, player_ref, player_kind, pcs_ref, act, floor, act_floor):
        _require(all(type(v) is str and v for v in (combat_ref, player_ref, player_kind, pcs_ref)),
                 'missing owner domain')
        _require(all(type(v) is int and v > 0 for v in (act, floor, act_floor))
                 and floor >= act_floor, 'invalid location')
        self.domain = dict(combat_ref=combat_ref, player_ref=player_ref, player_kind=player_kind, pcs_ref=pcs_ref,
                           act=act, floor=floor, act_floor=act_floor)
        self.cursor = 0
        self._rows = []
        self._operation_id = 0
        self._last_round = 0
        self._flush_index = -1
        self._version = None
        self._pending = []
        self._terminal_pending = None

    def observe(self, evidence, *, allow_terminal_cancellation=False):
        _require(type(evidence.get('turn_end_card_history_version')) is int
                 and evidence['turn_end_card_history_version'] == 4,
                 'unsupported capability')
        version = evidence['turn_end_card_history_version']
        _require(self._version is None or version == self._version, 'capability changed')
        _require(evidence.get('turn_end_card_combat_ref') == self.domain['combat_ref']
                 and evidence.get('creature_combat_ref') == self.domain['combat_ref']
                 and evidence.get('turn_end_card_player_ref') == self.domain['player_ref']
                 and evidence.get('energy_player_ref') == self.domain['player_ref'],
                 'owner epoch changed')
        pending = evidence.get('pending_turn_end_cards')
        _require(type(pending) is list and all(type(row) is dict for row in pending),
                 'pending or faulted operation')
        if self._terminal_pending is not None:
            _require(pending == self._terminal_pending
                     and all(type(row.get('operation_id')) is int for row in pending),
                     'terminal pending disposition changed')
        elif pending:
            _require(allow_terminal_cancellation
                     and all(type(row) is dict and set(row) == {'operation_id', 'status'}
                             and type(row['operation_id']) is int and row['operation_id'] > 0
                             and row['status'] == 'ending_cancelled' for row in pending)
                     and len({row['operation_id'] for row in pending}) == len(pending),
                     'pending or faulted operation')
        rows = evidence.get('turn_end_card_events')
        _require(type(rows) is list and len(rows) >= len(self._rows)
                 and all(type(row) is dict and row.keys() == old.keys()
                         and all(type(row[key]) is type(value) and row[key] == value
                                 for key, value in old.items())
                         for row, old in zip(rows, self._rows)), 'history prefix changed')
        completed = set()
        for cursor, row in enumerate(rows):
            _require(type(row) is dict and set(row) == set(_DIAGNOSTICS)
                     | (set(_COMPLETION) if row.get('stage') == 'operation_completed' else set()),
                     'unsupported row fields')
            _require(type(row['cursor']) is int and row['cursor'] == cursor,
                     'noncontiguous history')
            _require(all(type(row[key]) is type(value) and row[key] == value
                         for key, value in self.domain.items())
                     and row['card_owner_ref'] == self.domain['player_ref'], 'row domain mismatch')
            _require(type(row['operation_id']) is int and row['operation_id'] > 0
                     and type(row['stage']) is str and row['stage'] and row['stage'] != 'fault'
                     and row['error'] is None,
                     'failed or unknown stage')
            _require(row['operation_id'] not in completed, 'operation extended after completion')
            if row['stage'] == 'operation_completed':
                _require(type(row['first_cursor']) is int and 0 <= row['first_cursor'] < cursor
                         and type(row['caused_by_ethereal']) is bool
                         and type(row['play_cancelled']) is bool,
                         'invalid native completion')
                _require(row['disposition'] in ('transferred', 'ending_cancelled'),
                         'unsupported native disposition')
                if row['disposition'] == 'transferred':
                    _require(type(row['target_pile']) is str and row['target_pile']
                             and row['play_cancelled'] is False, 'invalid transfer completion')
                else:
                    _require(row['target_pile'] is None and row['caused_by_ethereal'] is False,
                             'invalid cancellation completion')
                completed.add(row['operation_id'])
        _require(self._terminal_pending is None or len(rows) == len(self._rows),
                 'terminal history extended')
        self._rows = deepcopy(rows)
        self._pending = deepcopy(pending)
        self._version = version

    def consume_flush(self, flush, *, source_round, previous_hand, card_refs, before_cards, flush_index=None):
        """Atomically return the hand after complete transfers before this flush.

        Prefix length comes from the actual AfterFlush hook. Rows belonging to
        a later native boundary remain unconsumed, even if already observed.
        """
        end = flush.get('turn_end_card_cursor')
        # Extra player turns can share a combat round. Only a distinct, next
        # native AfterFlush receipt may authorize that case, never a replayed
        # receipt or an unchanged journal cursor alone.
        indexed = flush_index is not None
        _require(not indexed or (type(flush_index) is int and flush_index == self._flush_index + 1),
                 'flush index mismatch')
        _require(type(source_round) is int and source_round > 0
                 and (source_round >= self._last_round if indexed else source_round > self._last_round)
                 and type(flush.get('round')) is int and flush['round'] == source_round,
                 'flush round mismatch')
        _require(type(end) is int and self.cursor <= end <= len(self._rows), 'invalid flush cursor')
        _require(not self._pending and self._terminal_pending is None, 'terminal cancellation at ordinary flush')
        proofs, cancellations, last_id = self._parse_operations(end, source_round=source_round,
            previous_hand=previous_hand, card_refs=card_refs, before_cards=before_cards)
        _require(not cancellations, 'terminal cancellation at ordinary flush')
        moved = {proof.card_ref for proof in proofs}
        remaining = [cid for cid in previous_hand if card_refs[cid] not in moved]
        self.cursor, self._operation_id, self._last_round = end, last_id, source_round
        self._flush_index += 1
        return remaining, proofs

    def _parse_operations(self, end, *, source_round, previous_hand, card_refs, before_cards,
                          allow_cancellation=False):
        _require(len(set(previous_hand)) == len(previous_hand)
                 and all(type(cid) is int and cid in card_refs for cid in previous_hand),
                 'invalid source hand')
        refs = {card_refs[cid]: cid for cid in previous_hand}
        _require(len(refs) == len(previous_hand), 'aliased source hand')
        operations, used_refs = {}, set()
        last_id = self._operation_id
        for row in self._rows[self.cursor:end]:
            op_id = row['operation_id']
            _require(type(row['ordinal']) is int and row['ordinal'] >= 0
                     and type(row['round']) is int and row['round'] == source_round,
                     'operation identity or round mismatch')
            if op_id not in operations:
                _require(row['stage'] == 'authorized' and op_id == last_id + 1
                         and row['ordinal'] == len(operations), 'operation order mismatch')
                ref = row['card_ref']
                _require(type(ref) is str and ref in refs and ref not in used_refs,
                         'operation card absent or duplicated in source hand')
                card = before_cards.get(ref)
                _require(type(card) is dict and row['card_kind'] == card.get('kind')
                         and type(row['upgrade']) is int and type(card.get('upgrade')) is int
                         and row['upgrade'] == card.get('upgrade'), 'operation card metadata mismatch')
                operations[op_id] = [row, None]
                used_refs.add(ref)
                last_id = op_id
            first, completion = operations[op_id]
            _require(completion is None and all(type(row[k]) is type(first[k])
                                               and row[k] == first[k] for k in _IDENTITY),
                     'operation identity changed or extended after completion')
            if row['stage'] == 'operation_completed':
                _require(row['first_cursor'] == first['cursor'], 'completion authorization cursor mismatch')
                operations[op_id][1] = row
        _require(all(completion is not None for _, completion in operations.values()),
                 'flush splits incomplete operation')
        proofs, cancellations = [], []
        for op_id, (first, completion) in operations.items():
            shared = (op_id, first['ordinal'], refs[first['card_ref']], first['card_ref'],
                      first['cursor'], completion['cursor'])
            if completion['disposition'] == 'transferred':
                proofs.append(TurnEndTransfer(*shared, completion['target_pile'],
                                              completion['caused_by_ethereal']))
            else:
                _require(allow_cancellation, 'terminal cancellation at ordinary flush')
                cancellations.append(TurnEndCancellation(*shared, completion['play_cancelled']))
        return tuple(proofs), tuple(cancellations), last_id

    def consume_terminal(self, *, source_end, native_state, source_round, previous_hand, card_refs, before_cards,
                         input_action, input_start_cursor, damage_validated, input_evidence,
                         gold_consumed=False, creature_consumed=False):
        """Seal a death boundary; cancelled requests never become transfers.

        The caller must first bind and execute the real end-turn input and
        validate its recorded damage/HP callbacks with their existing ledgers.
        Other source streams and final inventory still require their own closure.
        """
        _require(self._version == 4 and self._terminal_pending is None,
                 'unsupported or repeated terminal disposition')
        _require(type(input_action) is tuple and input_action == ('end_turn',)
                 and type(input_start_cursor) is int and input_start_cursor == self.cursor
                 and damage_validated is True, 'unbound or unvalidated terminal input')
        _require(source_end.get('t') == 'end' and source_end.get('terminal_reason') == 'death'
                 and source_end.get('is_game_over') is True and source_end.get('capture_status') == 'complete'
                 and type(source_end.get('hp')) is int and source_end['hp'] == 0,
                 'missing complete source death')
        _require(native_state.get('decision') == 'game_over' and native_state.get('victory') is False
                 and type(native_state.get('player', {}).get('hp')) is int
                 and native_state['player']['hp'] == 0, 'missing native death')
        _require(type(source_round) is int and source_round > 0 and source_round >= self._last_round,
                 'terminal round mismatch')
        # The ending state must carry this very journal and owner epoch.
        # A detached game_over snapshot is not an input completion receipt.
        self.observe(native_state.get('replay_evidence', {}), allow_terminal_cancellation=True)
        self._validate_terminal_auxiliary(input_evidence, native_state['replay_evidence'], source_round,
                                          gold_consumed=gold_consumed, creature_consumed=creature_consumed)
        proofs, cancellations, last_id = self._parse_operations(len(self._rows), source_round=source_round,
            previous_hand=previous_hand, card_refs=card_refs, before_cards=before_cards, allow_cancellation=True)
        _require(bool(cancellations) and self._pending == [
            {'operation_id': p.operation_id, 'status': 'ending_cancelled'} for p in cancellations],
            'terminal pending does not match cancelled operations')
        self.cursor, self._operation_id, self._last_round = len(self._rows), last_id, source_round
        self._terminal_pending = deepcopy(self._pending)
        return proofs, cancellations

    def _validate_terminal_auxiliary(self, before, after, source_round, *, gold_consumed, creature_consumed):
        """Close streams without consumers, allowing only verified damage projection.

        The v7 terminal damage adapter already checks each player DamageResult
        against the source. Its duplicate creature hit can be proved from that
        very result; other creature effects need their own source consumer.
        """
        _require(type(before) is dict, 'missing terminal input histories')
        for key in ('pending_energy_sets', 'pending_creature_death_transitions'):
            _require(all(key not in evidence or type(evidence[key]) is list and evidence[key] == []
                         for evidence in (before, after)), 'pending terminal ' + key)
        for key in TERMINAL_AUXILIARY_KEYS:
            if key in ('creature_events', 'player_damage_received'):
                continue
            if key == 'energy_pcs_ref' and before.get(key) == self.domain['pcs_ref'] and after.get(key) is None:
                # Native game_over detaches the public energy PCS pointer.
                # The bound turn-end journal retains this exact input PCS;
                # its energy history must still remain wholly unchanged.
                _require(key in before and key in after, 'terminal energy PCS disappeared')
                continue
            if key == 'gold_changes' and gold_consumed is True:
                continue
            if key in ('creature_death_transition_version', 'pending_creature_death_transitions') and creature_consumed is True:
                continue
            _require((key in before) == (key in after)
                     and (key not in before or _same_json(before[key], after[key])),
                     'unconsumed terminal ' + key)
        for key in ('gold_changes', 'creature_events', 'player_damage_received'):
            _require((key in before) == (key in after), 'terminal history capability changed: ' + key)
            if key in before:
                _require(type(before[key]) is list and type(after[key]) is list
                         and _same_json(before[key], after[key][:len(before[key])]),
                         'terminal history prefix changed: ' + key)
        if 'creature_events' not in before or creature_consumed is True:
            return
        start = len(before['creature_events'])
        added = after['creature_events'][start:]
        if not added:
            return
        _require(type(before.get('creature_history_version')) is int
                 and before['creature_history_version'] == 3
                 and 'player_damage_received' in before, 'unsupported terminal creature effects')
        damage = after['player_damage_received'][len(before['player_damage_received']):]
        _require(len(added) == len(damage) and bool(damage), 'unconsumed terminal creature effects')
        shared = ('unblocked_damage', 'blocked_damage', 'overkill_damage', 'was_block_broken',
            'was_fully_blocked', 'was_target_killed', 'props', 'receiver_ref', 'player_ref', 'player_kind',
            'act', 'floor', 'act_floor', 'room_type', 'room_kind', 'round',
            'card_ref', 'card_kind', 'card_upgrade', 'card_owner_ref')
        for offset, (row, result) in enumerate(zip(added, damage)):
            _require(type(row) is dict and type(result) is dict and all(key in result for key in shared)
                     and result.get('dealer_ref') == result.get('receiver_ref') == self.domain['player_ref']
                     and result.get('dealer_kind') == result.get('receiver_kind') == self.domain['player_kind']
                     and result.get('dealer_slot') is None and type(result.get('was_target_killed')) is bool
                     and all(type(result.get(key)) is int and result[key] >= 0 for key in (
                         'unblocked_damage', 'blocked_damage', 'overkill_damage', 'card_upgrade'))
                     and all(type(result.get(key)) is bool for key in ('was_block_broken', 'was_fully_blocked'))
                     and type(result.get('props')) is str and type(result.get('card_ref')) is str
                     and result.get('card_owner_ref') == self.domain['player_ref']
                     and all(type(result.get(key)) is type(value) and result[key] == value
                             for key, value in {**self.domain, 'round': source_round}.items()
                             if key not in ('pcs_ref', 'combat_ref')),
                     'terminal creature damage owner mismatch')
            expected = {key: result[key] for key in shared}
            expected.update(cursor=start + offset, event='hit', combat_ref=self.domain['combat_ref'],
                            pcs_ref=self.domain['pcs_ref'], side='player', result_props=result['props'])
            for actor in ('actor', 'target'):
                expected.update({actor + '_ref': self.domain['player_ref'], actor + '_kind': self.domain['player_kind'],
                    actor + '_slot': None, actor + '_is_player': True, actor + '_is_enemy': False,
                    actor + '_is_pet': False, actor + '_is_alive': not result['was_target_killed'],
                    actor + '_side': 'player'})
            _require(_same_json(row, expected), 'unconsumed terminal creature damage projection')

    def require_idle(self):
        _require(self.cursor == len(self._rows), 'unconsumed native operations')
