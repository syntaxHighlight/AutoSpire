"""Consume exact native turn-end transfers at a verified source flush boundary."""

from copy import deepcopy
from dataclasses import dataclass


def _require(ok, message):
    if not ok:
        raise ValueError('turn-end cards: ' + message)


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

    def observe(self, evidence):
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
        _require(not pending, 'pending or faulted operation')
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
        _require(not self._pending, 'terminal cancellation at ordinary flush')
        proofs, last_id = self._parse_operations(end, source_round=source_round,
            previous_hand=previous_hand, card_refs=card_refs, before_cards=before_cards)
        moved = {proof.card_ref for proof in proofs}
        remaining = [cid for cid in previous_hand if card_refs[cid] not in moved]
        self.cursor, self._operation_id, self._last_round = end, last_id, source_round
        self._flush_index += 1
        return remaining, proofs

    def _parse_operations(self, end, *, source_round, previous_hand, card_refs, before_cards):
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
        proofs = []
        for op_id, (first, completion) in operations.items():
            shared = (op_id, first['ordinal'], refs[first['card_ref']], first['card_ref'],
                      first['cursor'], completion['cursor'])
            _require(completion['disposition'] == 'transferred', 'terminal cancellation at ordinary flush')
            proofs.append(TurnEndTransfer(*shared, completion['target_pile'],
                                          completion['caused_by_ethereal']))
        return tuple(proofs), last_id

    def require_idle(self):
        _require(self.cursor == len(self._rows), 'unconsumed native operations')
