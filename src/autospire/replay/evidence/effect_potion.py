"""Plan omitted potion inputs without consuming their recorded effect histories.

The converter must require idle histories before input, consume every source row
normally, and prove the native AfterPotionUsed marker before accepting completion.
The integrated EffectPotionWindow retains the actual command until ordinary
source consumers prove its complete marker and any later callback suffix.
Planning and creature preview alone never authorize completion.
"""
import json
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal

from autospire.replay.evidence.energy import validate_energy_translation
from autospire.replay.evidence.potion_input import resolve_potion_input, validate_potion_removal
from autospire.replay.evidence.potion_marker import (
    _same_json,
    marker_cursor_histories,
    require_potion_marker_cursors,
    validate_native_potion_use,
)

_ANCHORS = {
    'FIRE_POTION': ('hit', None),
    'EXPLOSIVE_AMPOULE': ('hit', None),
    'WEAK_POTION': ('power', 'WEAK_POWER'),
    'VULNERABLE_POTION': ('power', 'VULNERABLE_POWER'),
    'POISON_POTION': ('power', 'POISON_POWER'),
    'POTION_OF_BINDING': ('power', 'WEAK_POWER'),
}
# These draw-first, non-selection potions share the same real marker protocol.
# Their resource side effects receive no exemption from ordinary consumption.
_DRAW_POTIONS = {'SWIFT_POTION', 'CLARITY', 'SNECKO_OIL', 'CURE_ALL'}

_EFFECT_ROWS = {'hit', 'power', 'move', 'spawn', 'hp', 'max_hp', 'block', 'draw',
                'generate', 'exhaust', 'discard', 'energy', 'death', 'combat_end', 'play_blocked', 'shuffle'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


@dataclass(frozen=True)
class LegacyEffectPotion:
    potion_ref: str
    potion_kind: str
    potion_index: int
    command: tuple
    trace: tuple
    revision: str
    domain: tuple
    native_start_cursor: int
    source_index: int
    completion_index: int
    room_sequence: int
    target_ref: str | None = None


def plan_legacy_effect_potion(logs, index, *, recorder_version, state, room,
                              expected_potions, bindings):
    if recorder_version != 6 or state.get('decision') != 'combat_play':
        return None
    if logs[index].get('t') not in {'hit', 'power', 'draw', 'shuffle'}:
        return None
    end = index
    while end < len(logs) and logs[end].get('t') in _EFFECT_ROWS:
        end += 1
    if end == len(logs) or logs[end].get('t') != 'potion_used':
        return None
    kind = logs[end].get('id')
    draw_start = logs[index].get('t') in {'draw', 'shuffle'}
    if kind not in (_DRAW_POTIONS if draw_start else _ANCHORS):
        return None
    trace = logs[index:end + 1]
    first = trace[0]
    _require(room is not None and room.get('kind') == 'combat' and type(room.get('s')) is int
             and all(type(room.get(k)) is int for k in ('act', 'floor'))
             and type(state.get('round')) is int
             and all(type(state.get('context', {}).get(k)) is int for k in ('act', 'floor'))
             and state['context']['act'] == room.get('act'),
             'legacy effect potion outside combat')
    _require(all(type(e.get('s')) is int and e['s'] == first['s'] + i
                 and all(type(e.get(k)) is int and e[k] == room.get(k) for k in ('act', 'floor'))
                 and ('turn' not in e or type(e['turn']) is int and e['turn'] == state['round'])
                 for i, e in enumerate(trace)), 'legacy effect potion source order mismatch')
    for event in trace:
        if event['t'] == 'shuffle' and 'order_c' in event:
            order = event['order_c']
            _require(type(order) is list and all(type(cid) is int and cid > 0 for cid in order)
                     and type(event.get('n_draw')) is int and event['n_draw'] == len(order)
                     and len(set(order)) == len(order),
                     'legacy effect potion ordered shuffle source mismatch')
    if draw_start:
        _require(any(e['t'] == 'draw' for e in trace) and all(type(e.get('c')) is int and e['c'] > 0
                     and isinstance(e.get('id'), str) and bool(e['id'])
                     and ('turn_start' not in e or e['turn_start'] is False)
                     for e in trace if e['t'] == 'draw'),
                 'legacy effect potion draw source anchor mismatch')
    else:
        event, power = _ANCHORS[kind]
        _require(first.get('t') == event and first.get('src') == 'player'
                 and first.get('src_cid') is None and first.get('card') is None
                 and (event == 'hit' or first.get('id') == power),
                 'legacy effect potion source anchor mismatch')
    target_ref = None
    command_target = None
    if draw_start:
        target_ref = state.get('replay_evidence', {}).get('energy_player_ref')
        _require(isinstance(target_ref, str) and bool(target_ref),
                 'legacy effect potion missing player target')
    elif kind not in {'EXPLOSIVE_AMPOULE', 'POTION_OF_BINDING'}:
        cid = first.get('dst_cid' if event == 'hit' else 'tgt_cid')
        _require(type(cid) is int and cid > 0 and cid in bindings,
                 'legacy effect potion target lacks prior identity')
        enemies = [e for e in state['autospire']['enemies'] if e['ref'] == bindings[cid]]
        _require(len(enemies) == 1
                 and first.get('dst' if event == 'hit' else 'tgt') == enemies[0]['kind'].split('.', 1)[1],
                 'legacy effect potion target mismatch')
        command_target = target_ref = enemies[0]['ref']
    _require(not any(k in trace[-1] for k in ('target', 'target_cid', 'target_ref')),
             'unsupported legacy effect potion completion target')
    potion = resolve_potion_input(state, kind='POTION.' + kind, expected_potions=expected_potions,
                                 target_ref=command_target, target_type='AnyPlayer' if draw_start else None,
                                 label='legacy effect potion')
    evidence = state.get('replay_evidence', {})
    _require(type(evidence.get('creature_history_version')) is int
             and evidence['creature_history_version'] in {1, 2, 3}
             and all(isinstance(evidence.get(k), str) and evidence[k]
                     for k in ('creature_combat_ref', 'energy_player_ref'))
             and isinstance(evidence.get('creature_events'), list),
             'legacy effect potion lacks native domain')
    if evidence['creature_history_version'] == 3:
        _require(type(evidence.get('creature_death_transition_version')) is int
                 and evidence['creature_death_transition_version'] == 1
                 and evidence.get('pending_creature_death_transitions') == [],
                 'legacy effect potion missing or busy transition domain')
    domain = (evidence['creature_history_version'], evidence['creature_combat_ref'],
              evidence['energy_player_ref'], state['round'], room['act'], room['floor'])
    return LegacyEffectPotion(potion.ref, potion.kind, potion.index, potion.command, tuple(deepcopy(trace)),
                              potion.revision, domain, len(evidence['creature_events']), index, end, room['s'], target_ref)



@dataclass(frozen=True)
class PotionEnergyInput:
    """One actual CureAll request, independent of absent v6 energy callbacks."""
    potion_ref: str
    potion_kind: str
    command: tuple
    source_index: int
    completion_index: int
    completion_sequence: int
    before_json: str
    after_json: str
    row_json: str
    start_cursor: int
    end_cursor: int
    requested: int

    def provenance(self):
        return dict(origin='native_input_proved', potion_ref=self.potion_ref,
            potion_kind=self.potion_kind, source_index=self.source_index,
            completion_index=self.completion_index, completion_sequence=self.completion_sequence,
            start_cursor=self.start_cursor, end_cursor=self.end_cursor,
            requested=self.requested, row=json.loads(self.row_json))


def _frozen(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def prove_effect_potion_energy(plan, before, after, marker):
    """Only the actual CureAll visible request authorizes a missing energy row.

    Fixed sts2 CureAll.OnUse awaits GainEnergy(DynamicVars.Energy) before Draw.
    The captured real response contains exactly one gain_energy, no assignment.
    All other additive writes, including a net-zero pair, remain unsupported.
    """
    if plan.potion_kind != 'POTION.CURE_ALL':
        return None
    _require(plan.trace[0]['t'] in {'draw', 'shuffle'} and plan.command == ('use_potion', plan.potion_ref)
             and plan.revision == before['autospire']['revision'],
             'CureAll energy input identity mismatch')
    instances = [p for p in before['autospire']['potions'] if p['kind'] == plan.potion_kind]
    _require(len(instances) == 1 and instances[0]['ref'] == plan.potion_ref
             and type(instances[0].get('index')) is int and instances[0]['index'] == plan.potion_index
             and instances[0].get('target_type') == 'AnyPlayer',
             'CureAll energy instance mismatch')
    public = [p for p in before['player']['potions'] if type(p.get('index')) is int
              and p['index'] == plan.potion_index]
    _require(len(public) == 1 and public[0].get('target_type') == 'AnyPlayer',
             'CureAll energy visible request missing')
    value = public[0].get('vars', {}).get('Energy')
    _require(type(value) in (int, str), 'CureAll energy request type')
    amount = Decimal(value)
    _require(amount.is_finite() and amount == int(amount) and amount > 0,
             'CureAll energy request unsupported')
    old, new = before['replay_evidence'], after['replay_evidence']
    _require(all(type(ev.get('energy_history_version')) is int and ev['energy_history_version'] == 1
                 for ev in (old, new))
             and _same_json(new['energy_changes'][:len(old['energy_changes'])], old['energy_changes'])
             and len(new['energy_changes']) == len(old['energy_changes']) + 1,
             'CureAll energy history mismatch')
    player = old.get('energy_player_ref')
    _require(marker.get('target_ref') == plan.target_ref == player
             and marker.get('pcs_ref') == old.get('energy_pcs_ref')
             and all(type(after.get(k)) is int and after[k] == before.get(k) for k in ('round', 'max_energy'))
             and _same_json(before.get('context'), after.get('context')),
             'CureAll energy request domain mismatch')
    row = new['energy_changes'][-1]
    _require(type(row.get('act_floor')) is int and row['act_floor'] == before['context']['floor']
             and row.get('operation') == 'gain_energy' and type(row.get('requested')) is str
             and Decimal(row['requested']) == amount
             and type(row.get('delta')) is int and row['delta'] == int(amount)
             and type(marker.get('energy_cursor')) is int
             and marker['energy_cursor'] == len(old['energy_changes']) + 1,
             'CureAll energy request receipt mismatch')
    # The current PCS already has consumed opening reset/assignment receipts.
    # Its actor kind is independent of this input's new marker and gain row.
    prior = [entry for entry in old['energy_changes']
             if entry.get('player_ref') == player and entry.get('pcs_ref') == old['energy_pcs_ref']
             and entry.get('combat_ref') == old['energy_combat_ref']]
    _require(bool(prior), 'CureAll energy missing prior actor domain')
    kind = prior[-1].get('player_kind')
    _require(isinstance(kind, str) and kind.startswith('CHARACTER.')
             and all(entry.get('player_kind') == kind for entry in prior)
             and marker.get('player_kind') == kind, 'CureAll energy player kind changed')
    validate_energy_translation(before, after, character=kind.split('.', 1)[1],
                                act=plan.domain[-2], floor=plan.domain[-1])
    return PotionEnergyInput(plan.potion_ref, plan.potion_kind, plan.command, plan.source_index,
        plan.completion_index, plan.trace[-1]['s'], _frozen(before), _frozen(after), _frozen(row),
        len(old['energy_changes']), len(old['energy_changes']) + 1, int(amount))

def preview_legacy_effect_potion(plan, before, after, ledger, *, native_boundary=None):
    """Preview exact creature FIFO; other histories remain caller obligations."""
    _require(ledger.opening_bound, 'legacy effect potion lacks opening baseline')
    evidence = before.get('replay_evidence', {})
    _require(plan.revision == before['autospire']['revision']
             and plan.domain == (evidence.get('creature_history_version'), ledger.combat_ref,
                                 ledger.player_ref, before.get('round'), ledger.act, ledger.floor)
             and plan.native_start_cursor == len(ledger.rows),
             'legacy effect potion stale input domain')
    preview = deepcopy(ledger)
    preview.require_idle()
    _require(_same_json(ledger.rows, before.get('replay_evidence', {}).get('creature_events')),
             'legacy effect potion stale creature boundary')
    preview.observe(after.get('replay_evidence', {}))
    if native_boundary is not None:
        _require(type(native_boundary) is int
                 and plan.native_start_cursor <= native_boundary <= len(preview.rows),
                 'legacy effect potion invalid completion boundary')
        # Only this read-only clone is restricted to the proved hook prefix.
        # Later native callbacks remain untouched for ordinary source consumers.
        preview.rows = preview.rows[:native_boundary]
    for source in plan.trace[:-1]:
        if source['t'] in {'hit', 'power', 'move'}:
            preview.consume(source)
        elif source['t'] == 'spawn':
            preview.drain_spawns()
            candidates = [row for ref, row in preview.spawns.items()
                          if ref not in preview.recorded_spawns
                          and row['cursor'] > preview.last_source_event_cursor
                          and row['target_kind'] == 'MONSTER.' + str(source.get('id'))
                          and row.get('target_slot') == source.get('slot')]
            _require(len(candidates) == 1, 'legacy effect potion ambiguous spawn evidence')
            row = candidates[0]
            preview.consume_spawn(source, {'ref': row['target_ref'], 'kind': row['target_kind'],
                'slot': row.get('target_slot'), 'hp': row['hp'], 'max_hp': row['max_hp']})
        elif source['t'] in {'hp', 'max_hp'} and source.get('dst_cid') is not None:
            preview.drain_spawns()
            preview.validate_source_hp(source)
    if native_boundary is not None:
        preview.require_idle()
    # AfterPotionUsed hooks can append further effects after the recorder's
    # completion row. Leave them for normal source consumption and the next
    # input/commit boundary; this return value is only the matched prefix.
    _require(all(type(row.get('round')) is int and row['round'] == plan.domain[3]
                 for row in preview.rows[plan.native_start_cursor:preview.cursor]),
             'legacy effect potion callback round mismatch')
    # An implicit spawn may be checked by the ordinary source spawn consumer;
    # it does not justify skipping that consumer or inventing a target binding.
    validate_potion_removal(before, after, potion_ref=plan.potion_ref,
                           potion_kind=plan.potion_kind, potion_index=plan.potion_index,
                           label='legacy effect potion')
    _require(_same_json(before.get('context'), after.get('context')), 'legacy effect potion crossed room')
    return preview.cursor


def bind_legacy_effect_completion(plan, before, after, ledger):
    """Bind the source effect window to the real potion completion prefix."""
    marker = validate_native_potion_use(before, after, potion_ref=plan.potion_ref,
        potion_kind=plan.potion_kind, target_ref=plan.target_ref)
    _require(marker is not None, 'legacy effect potion missing completion capability')
    _require(all(type(marker.get(key)) is int and marker[key] == value
                 for key, value in zip(('act', 'floor'), plan.domain[-2:])),
             'legacy effect potion marker source room mismatch')
    if plan.trace[0]['t'] in {'draw', 'shuffle'}:
        old = before['replay_evidence']['drawn_cards']
        rows = after['replay_evidence']['drawn_cards'][len(old):marker['draw_cursor']]
        sources = [event for event in plan.trace[:-1] if event['t'] == 'draw']
        _require(len(rows) == len(sources) and all(
            isinstance(row, dict) and isinstance(row.get('ref'), str) and bool(row['ref'])
            and row.get('kind') == 'CARD.' + source['id'] and row.get('turn_start') is False
            for source, row in zip(sources, rows)),
            'legacy effect potion draw completion boundary mismatch')
    cursor = preview_legacy_effect_potion(plan, before, after, ledger,
                                        native_boundary=marker['creature_cursor'])
    _require(cursor == marker['creature_cursor'], 'legacy effect potion completion boundary mismatch')
    return marker


class EffectPotionWindow:
    """Retain an action until both its used prefix and later effects are read.

    Cursor advancement is supplied by the converter's ordinary, verified
    source consumers. This class never interprets a final history length as
    consumption, and never consumes HP/damage/energy on the caller's behalf.
    """

    def __init__(self, plan, before, after, ledger, live_cursors):
        _require(not any(event.get('t') == 'energy'
                         or (event.get('t') in {'hp', 'max_hp'} and event.get('dst_cid') is None)
                         for event in plan.trace[:-1]),
                 'effect potion unproved source resource event')
        marker = bind_legacy_effect_completion(plan, before, after, ledger)
        _require(all(type(row.get('round')) is int and row['round'] == plan.domain[3]
                     for row in after['replay_evidence']['creature_events'][plan.native_start_cursor:]),
                 'effect potion callback round mismatch')
        self.plan = plan
        self._histories = marker_cursor_histories(marker)
        self._marker = tuple((key, marker[key]) for key in self._histories)
        self._end = tuple((key, len(after['replay_evidence'][history]))
                          for key, history in self._histories.items())
        start = {key: len(before['replay_evidence'][history])
                 for key, history in self._histories.items()}
        local = {'hp_cursor', 'player_damage_cursor', 'energy_cursor'}
        self.energy_input = prove_effect_potion_energy(plan, before, after, marker)
        _require(set(live_cursors) == set(self._histories) - local
                 and all(type(value) is int and value == start[key]
                         for key, value in live_cursors.items()),
                 'effect potion prior histories not consumed')
        # The current source adapter has no pre-used resource consumer. Its
        # absence is proved from the native prefix, not from equal net balances.
        _require(all(marker[key] == (self.energy_input.end_cursor
                        if key == 'energy_cursor' and self.energy_input is not None else start[key])
                     for key in local),
                 'effect potion unproved pre-used resource change')
        if self.energy_input is not None:
            # This cursor denotes the independent actual-input proof above,
            # never a simulated source energy callback or an after-length skip.
            start['energy_cursor'] = self.energy_input.end_cursor
        self._cursors = tuple(start.items())
        self._next_index = plan.source_index
        self._last_sequence = plan.trace[0]['s'] - 1
        self.used = False

    @property
    def cursors(self):
        return dict(self._cursors)

    @property
    def marker_cursors(self):
        return dict(self._marker)

    @property
    def end_cursors(self):
        return dict(self._end)

    def consume_source(self, event, index, cursors):
        """Call after normal source consumers, with their proven full vector."""
        _require(type(index) is int and index == self._next_index
                 and type(event.get('s')) is int and event['s'] == self._last_sequence + 1
                 and all(type(event.get(key)) is int and event[key] == value
                         for key, value in zip(('act', 'floor'), self.plan.domain[-2:])),
                 'effect potion source window changed')
        if not self.used:
            offset = index - self.plan.source_index
            _require(0 <= offset < len(self.plan.trace) and _same_json(event, self.plan.trace[offset]),
                     'effect potion source trace changed')
        else:
            _require(event.get('t') in _EFFECT_ROWS,
                     'effect potion input before suffix drained')
        old = self.cursors
        limit = self.end_cursors if self.used else self.marker_cursors
        _require(set(cursors) == set(self._histories)
                 and all(type(cursors[key]) is int and old[key] <= cursors[key] <= limit[key]
                         for key in self._histories),
                 'effect potion consumption crossed boundary')
        if event.get('t') == 'potion_used':
            require_potion_marker_cursors(self.marker_cursors, cursors)
            self.used = True
        self._cursors = tuple(cursors.items())
        self._next_index += 1
        self._last_sequence = event['s']

    def require_drained(self):
        _require(self.used and self.cursors == self.end_cursors,
                 'effect potion source effects remain unconsumed')
