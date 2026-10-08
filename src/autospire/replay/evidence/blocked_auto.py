"""Source-owned receipts for automatic plays rejected by a native model."""
import json
import re
from copy import deepcopy
from dataclasses import dataclass


def _require(condition, message):
    if not condition:
        raise ValueError('blocked auto: ' + message)


def _same(left, right):
    if type(left) is not type(right):
        return False
    if type(left) is dict:
        return left.keys() == right.keys() and all(_same(left[k], right[k]) for k in left)
    if type(left) is list:
        return len(left) == len(right) and all(_same(a, b) for a, b in zip(left, right))
    return left == right


FIELDS = ('blocked_auto_history_version', 'blocked_auto_combat_ref', 'blocked_auto_player_ref',
          'blocked_auto_events', 'pending_blocked_auto')
_IDENTITY = ('operation_id', 'card_ref', 'card_kind', 'upgrade', 'card_owner_ref',
    'player_ref', 'player_kind', 'pcs_ref', 'combat_ref', 'act', 'floor', 'act_floor', 'round',
    'initial_pile', 'auto_type', 'should_play', 'preventer_ref', 'preventer_kind', 'target_ref', 'target_kind')
_DETAILS = ('destination', 'index', 'receipt_cursor', 'result_success', 'result_old_pile',
            'result_target_pile', 'position', 'skip_visuals')
_COMPLETION = ('first_cursor', 'completed', 'target_pile')


@dataclass(frozen=True)
class BlockedAutoInput:
    action: tuple
    source_index: int
    source_sequence: int
    source_json: str
    submitted_index: int
    submitted_sequence: int
    room_sequence: int
    round: int
    start_cursor: int
    card_refs: tuple
    hand_json: str
    hand_ids: tuple
    target_refs: tuple
    draw_start: int
    draw_prefix_json: str
    departure_start: int
    pending_discards: tuple
    source_receipts: tuple


@dataclass(frozen=True)
class BlockedAutoTransfer:
    operation_id: int
    card_id: int
    card_ref: str
    first_cursor: int
    last_cursor: int
    preventer_ref: str
    preventer_kind: str
    auto_type: str
    initial_pile: str
    target_pile: str


class BlockedAutoTimeline:
    """Independent combat cursor; neither observation nor final piles consume it."""

    def __init__(self, *, combat_ref, player_ref, player_kind, pcs_ref, act, floor, act_floor):
        _require(all(type(v) is str and v for v in (combat_ref, player_ref, player_kind, pcs_ref)), 'missing owner')
        _require(all(type(v) is int and v > 0 for v in (act, floor, act_floor)) and floor >= act_floor,
                 'invalid location')
        self.domain = dict(combat_ref=combat_ref, player_ref=player_ref, player_kind=player_kind,
                           pcs_ref=pcs_ref, act=act, floor=floor, act_floor=act_floor)
        self.cursor = 0
        self.rows = []
        self.pending = []
        self._operation_id = 0
        self._input = None
        self._input_end = None
        self._source_index = -1
        self._source_sequence = -1
        self._flush_index = -1

    def observe(self, evidence):
        _require(type(evidence.get('blocked_auto_history_version')) is int
                 and evidence['blocked_auto_history_version'] == 2, 'unsupported capability')
        _require(evidence.get('blocked_auto_combat_ref') == evidence.get('creature_combat_ref')
                 == self.domain['combat_ref'] and evidence.get('blocked_auto_player_ref')
                 == evidence.get('energy_player_ref') == self.domain['player_ref'], 'owner epoch changed')
        pending = evidence.get('pending_blocked_auto')
        _require(type(pending) is list and all(type(p) is dict and set(p) == {'operation_id', 'status'}
                 and type(p['operation_id']) is int and p['operation_id'] > 0
                 and p['status'] in ('blocked', 'to_play_completed', 'awaiting_helper', 'failed') for p in pending)
                 and len({p['operation_id'] for p in pending}) == len(pending), 'invalid pending disposition')
        rows = evidence.get('blocked_auto_events')
        _require(type(rows) is list and len(rows) >= len(self.rows) and _same(rows[:len(self.rows)], self.rows),
                 'history prefix changed')
        completed_operations = set()
        for cursor, row in enumerate(rows):
            _require(type(row) is dict and set(row) == set(_IDENTITY + _DETAILS + _COMPLETION) | {'cursor', 'stage', 'error'},
                     'unsupported row fields')
            _require(type(row['cursor']) is int and row['cursor'] == cursor
                     and type(row['stage']) is str and bool(row['stage'])
                     and row['stage'] != 'fault' and row['error'] is None, 'faulted or unordered history')
            _require(all(type(row[k]) is type(v) and row[k] == v for k, v in self.domain.items())
                     and row['card_owner_ref'] == self.domain['player_ref'], 'row domain mismatch')
            if row['stage'] == 'outer_completed':
                _require(row['completed'] is True and type(row['first_cursor']) is int
                         and 0 <= row['first_cursor'] < cursor
                         and all(row[k] is None for k in _DETAILS)
                         and type(row['target_pile']) is str
                         and re.fullmatch(r'[A-Z][A-Za-z0-9_]*', row['target_pile']) is not None,
                         'invalid frozen completion receipt')
                _require(type(row['operation_id']) is int and row['operation_id'] > 0
                         and row['operation_id'] not in completed_operations,
                         'duplicate or invalid original outer completion')
                completed_operations.add(row['operation_id'])
            else:
                _require(all(row[k] is None for k in _COMPLETION),
                         'completion claimed outside original outer task')
        self.rows, self.pending = deepcopy(rows), deepcopy(pending)
        if hasattr(self, '_draw_rows'):
            draws = evidence.get('drawn_cards', [])
            _require(type(draws) is list and len(draws) >= len(self._draw_rows)
                     and _same(draws[:len(self._draw_rows)], self._draw_rows), 'actual draw history prefix changed')

    def require_idle(self):
        _require(self.pending == [], 'pending or failed operation')
        _require(self.cursor == len(self.rows), 'unconsumed operations')

    def freeze_input(self, state, *, action, source_index, source_event, submitted_index,
                     submitted_sequence, room_sequence, previous_hand, card_refs, pending_discards=(), source_receipts=()):
        self.observe(state.get('replay_evidence', {}))
        self.require_idle()
        _require(state['replay_evidence'].get('energy_pcs_ref') == self.domain['pcs_ref']
                 and all(type(state.get('context', {}).get(key)) is int
                         and state['context'][key] == self.domain[domain_key]
                         for key, domain_key in (('act', 'act'), ('floor', 'act_floor'))),
                 'actual input domain mismatch')
        _require(type(action) is tuple and bool(action) and all(type(t) is str and t for t in action),
                 'invalid actual input')
        _require(type(source_index) is int and source_index >= 0
                 and type(submitted_index) is int and submitted_index <= source_index
                 and type(source_event.get('s')) is int and type(submitted_sequence) is int
                 and submitted_sequence <= source_event['s'] and type(room_sequence) is int
                 and type(state.get('round')) is int and state['round'] > 0, 'invalid input source binding')
        _require(all(type(source_event.get(key)) is int and source_event[key] == self.domain[key]
                     for key in ('act', 'floor')), 'input source location mismatch')
        cards = {card['ref']: card for card in state['autospire']['cards']}
        hand = {ref: card for ref, card in cards.items() if card['zone'] == 'hand'}
        # Source departures can precede the real input that finishes their native
        # movement, so expected_hand is deliberately a subset. An unbound native
        # card never acquires a source CID from its final pile.
        _require(len(set(previous_hand)) == len(previous_hand)
                 and all(type(cid) is int and cid in card_refs and card_refs[cid] in hand for cid in previous_hand)
                 and len({card_refs[cid] for cid in previous_hand}) == len(previous_hand), 'input hand binding mismatch')
        proof = BlockedAutoInput(action, source_index, source_event['s'], json.dumps(source_event, sort_keys=True),
            submitted_index, submitted_sequence, room_sequence, state['round'], self.cursor,
            tuple((cid, ref) for cid, ref in card_refs.items() if ref in cards), json.dumps(cards, sort_keys=True),
            tuple(previous_hand), tuple((entry['ref'], entry['kind'])
                for entry in (state['autospire'].get('enemies') or []))
                + ((self.domain['player_ref'], self.domain['player_kind']),),
            len(state['replay_evidence'].get('drawn_cards', [])),
            json.dumps(state['replay_evidence'].get('drawn_cards', []), sort_keys=True),
            len(state['replay_evidence'].get('card_departures', [])), tuple(pending_discards), tuple(source_receipts))
        self._input, self._input_end = proof, None
        return proof

    def bind_after_input(self, evidence, proof):
        _require(type(proof) is BlockedAutoInput and proof == self._input and self._input_end is None,
                 'unknown or repeated actual input')
        self.observe(evidence)
        draws = evidence.get('drawn_cards', [])
        _require(type(draws) is list and _same(draws[:proof.draw_start], json.loads(proof.draw_prefix_json)),
                 'actual input draw prefix changed')
        self._draw_rows = deepcopy(draws)
        self._input_end = len(self.rows)

    def consume_source(self, source, event_index, proof, *, ceiling=None, departure=None, draw=None):
        _require(proof == self._input and self._input_end is not None
                 and type(event_index) is int and event_index >= proof.submitted_index
                 and event_index > self._source_index and type(source.get('s')) is int
                 and source['s'] >= proof.submitted_sequence and source['s'] > self._source_sequence,
                 'unbound or repeated source callback')
        _require(self.pending == [], 'original helper not completed')
        _require(source.get('t') == 'play_blocked' and source.get('reason') == 'blocked'
                 and type(source.get('c')) is int and source['c'] > 0
                 and type(source.get('up')) is int and source['up'] >= 0
                 and type(source.get('id')) is str and bool(source['id'])
                 and type(source.get('preventer')) is str and bool(source['preventer'])
                 and type(source.get('auto_type')) is str and bool(source['auto_type'])
                 and all(type(source.get(k)) is int and source[k] == self.domain[k] for k in ('act', 'floor')),
                 'source blocked identity mismatch')
        _require(not any(key in source for key in ('target', 'target_cid', 'target_ref'))
                 and ('src' not in source or source['src'] == 'player'), 'unsupported source actor or target')
        limit = self._input_end if ceiling is None else ceiling
        _require(type(limit) is int and self.cursor < limit <= self._input_end,
                 'completion beyond input or marker ceiling')
        first = self.rows[self.cursor]
        _require(first['stage'] == 'blocked', 'missing blocked operation entry')
        completed = next((row for row in self.rows[self.cursor:limit]
                          if row['stage'] == 'outer_completed'), None)
        _require(completed is not None and completed['completed'] is True
                 and completed['first_cursor'] == self.cursor,
                 'missing original outer task completion within input or marker ceiling')
        chain = self.rows[self.cursor:completed['cursor'] + 1]
        refs, hand = dict(proof.card_refs), json.loads(proof.hand_json)
        ref = refs.get(source['c'])
        drawn = False
        def source_receipt(record, event):
            row = record.get('source_event')
            frozen = dict(proof.source_receipts).get(record.get('source_index'))
            return (type(row) is dict and frozen is not None and _same(row, json.loads(frozen))
                    and row.get('t') == event and type(row.get('s')) is int and row['s'] == record.get('sequence')
                    and type(row.get('c')) is int and row['c'] == source['c'] and row.get('id') == source['id']
                    and ('up' not in row or (type(row['up']) is int and row['up'] == source['up']))
                    and all(type(row.get(k)) is int and row[k] == self.domain[k] for k in ('act', 'floor')))
        if draw is not None:
            _require(type(draw) is dict and type(draw.get('native_cursor')) is int
                     and proof.draw_start <= draw['native_cursor'] < len(self._draw_rows)
                     and _same(draw.get('native_row'), self._draw_rows[draw['native_cursor']])
                     and type(draw.get('source_index')) is int
                     and proof.submitted_index <= draw['source_index'] < event_index
                     and type(draw.get('sequence')) is int
                     and proof.submitted_sequence <= draw['sequence'] < source['s']
                     and type(draw.get('card_id')) is int and draw['card_id'] == source['c']
                     and draw.get('source_event', {}).get('t') == 'draw'
                     and type(draw['source_event'].get('c')) is int and draw['source_event']['c'] == source['c']
                     and draw['source_event'].get('id') == source['id']
                     and type(draw['source_event'].get('s')) is int
                     and draw['source_event']['s'] == draw['sequence']
                     and all(type(draw['source_event'].get(k)) is int
                             and draw['source_event'][k] == self.domain[k] for k in ('act', 'floor'))
                     and draw.get('native_row', {}).get('kind') == 'CARD.' + source['id']
                     and draw.get('origin') == 'native_draw_fifo' and source_receipt(draw, 'draw'),
                     'missing same-input source draw receipt')
            drawn_ref = draw['native_row'].get('ref')
            _require(type(drawn_ref) is str and bool(drawn_ref)
                     and (ref is None or ref == drawn_ref), 'draw changed frozen source instance')
            ref, drawn = drawn_ref, True
        card = hand.get(ref)
        _require(card is not None and first['card_ref'] == ref and first['card_kind'] == card.get('kind')
                 == 'CARD.' + source['id'] and type(card.get('upgrade')) is int
                 and type(first['upgrade']) is int and first['upgrade'] == card['upgrade'] == source['up']
                 and type(first['round']) is int and first['round'] == proof.round
                 and type(first['operation_id']) is int and first['operation_id'] == self._operation_id + 1
                 and first['initial_pile'] in ('Hand', 'Discard') and first['should_play'] is False
                 and type(first['preventer_ref']) is str and bool(first['preventer_ref'])
                 and type(first['preventer_kind']) is str
                 and re.fullmatch(r'[A-Z][A-Z0-9_]*\.[A-Z][A-Z0-9_]*', first['preventer_kind']) is not None
                 and first['preventer_kind'].split('.', 1)[1] == source['preventer']
                 and first['auto_type'] == source['auto_type'], 'native blocked input mismatch')
        if first['initial_pile'] == 'Discard':
            _require(source['auto_type'] == 'slydiscard' and type(departure) is dict
                     and departure.get('event') == 'discard' and type(departure.get('card_id')) is int
                     and departure['card_id'] == source['c']
                     and type(departure.get('source_index')) is int
                     and departure['source_index'] < event_index
                     and type(departure.get('sequence')) is int
                     and departure['sequence'] < source['s']
                     and type(departure.get('native_cursor')) is int
                     and departure['native_cursor'] >= proof.departure_start
                     and departure.get('origin') == 'native_card_departure'
                     and source_receipt(departure, 'discard')
                     and (card.get('zone') == 'hand' or drawn)
                     and ((proof.submitted_index <= departure['source_index']
                           and proof.submitted_sequence <= departure['sequence'])
                          or (departure['source_index'], json.dumps(departure.get('source_event'), sort_keys=True))
                          in proof.pending_discards), 'missing same-input source discard receipt')
        else:
            _require(((card.get('zone') == 'hand' and source['c'] in proof.hand_ids) or drawn),
                     'initial hand binding mismatch')
        _require((first['target_ref'] is None and first['target_kind'] is None)
                 or (all(type(first[k]) is str and first[k] for k in ('target_ref', 'target_kind'))
                     and dict(proof.target_refs).get(first['target_ref']) == first['target_kind']),
                 'malformed supplied target')
        # Internal movement stages are diagnostic. The simulator has already
        # verified original Tasks, direct writes and results before issuing this
        # immutable outer-completion receipt; Python owns identity and time only.
        for row in chain:
            _require(all(type(row[k]) is type(first[k]) and row[k] == first[k] for k in _IDENTITY),
                     'operation identity changed')
        transfer = BlockedAutoTransfer(first['operation_id'], source['c'], ref, first['cursor'], completed['cursor'],
                                      first['preventer_ref'], first['preventer_kind'], first['auto_type'],
                                      first['initial_pile'], completed['target_pile'])
        self.cursor = completed['cursor'] + 1
        self._operation_id, self._source_index, self._source_sequence = first['operation_id'], event_index, source['s']
        return transfer

    def require_flush_boundary(self, flush, *, source_round, flush_index):
        _require(type(flush_index) is int and flush_index == self._flush_index + 1
                 and type(source_round) is int and source_round > 0
                 and type(flush.get('round')) is int and flush['round'] == source_round
                 and type(flush.get('blocked_auto_cursor')) is int
                 and flush['blocked_auto_cursor'] == self.cursor, 'flush cursor or round mismatch')
        _require(type(flush.get('blocked_auto_pending')) is list and flush['blocked_auto_pending'] == [],
                 'original helper incomplete at flush capture')
        _require(self.pending == [], 'pending operation before flush')
        _require(all(row['round'] == source_round for row in self.rows[
            self._input.start_cursor if self._input is not None else self.cursor:self.cursor]),
            'blocked completion crossed flush round')
        self._flush_index = flush_index
