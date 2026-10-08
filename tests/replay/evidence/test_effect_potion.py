"""Effect-potion planning previews callbacks without accepting completion."""
from collections import Counter
from copy import deepcopy

import pytest

from autospire.replay.evidence.creatures import CreatureTimeline
from autospire.replay.evidence.effect_potion import (
    plan_legacy_effect_potion,
    preview_legacy_effect_potion,
)
from tests.replay.evidence.test_power_potion import power_fixture


def fixture(kind='FIRE_POTION'):
    before, _, room, _ = power_fixture()
    enemy = before['autospire']['enemies'][0]
    ref, name = enemy['ref'], enemy['kind'].split('.', 1)[1]
    before['autospire']['potions'][0]['kind'] = 'POTION.' + kind
    before['replay_evidence'].update(creature_events=[], creature_history_version=2)
    command = ['use_potion', 'potion']
    args = {'potion_index': 0}
    if kind not in {'EXPLOSIVE_AMPOULE', 'POTION_OF_BINDING'}:
        command.append(ref)
        args['target_index'] = enemy['index']
    before['autospire']['legal_actions'] = [{'tokens': command,
        'command': {'cmd': 'action', 'action': 'use_potion', 'args': args}}]
    source = {'s': 10, 'act': 1, 'floor': 1, 'src': 'player'}
    native = {'cursor': 0, 'combat_ref': 'combat', 'player_ref': 'player', 'act': 1, 'floor': 1,
              'actor_ref': 'player', 'actor_kind': 'CHARACTER.IRONCLAD', 'actor_is_player': True,
              'target_ref': ref, 'target_kind': enemy['kind'], 'target_is_player': False,
              'target_is_enemy': True, 'round': before['round']}
    powers = {'WEAK_POTION': 'WEAK_POWER', 'VULNERABLE_POTION': 'VULNERABLE_POWER',
              'POISON_POTION': 'POISON_POWER', 'POTION_OF_BINDING': 'WEAK_POWER'}
    if kind in powers:
        source.update(t='power', tgt=name, tgt_cid=1, id=powers[kind], n=3)
        native.update(event='power', power_kind='POWER.' + powers[kind], n=3)
    else:
        source.update(t='hit', dst=name, dst_cid=1, dmg=3, blocked=0, killed=False)
        native.update(event='hit', receiver_ref=ref, unblocked_damage=3, blocked_damage=0,
                      was_target_killed=False, card_kind=None)
    trace = [source, {'t': 'potion_used', 's': 11, 'act': 1, 'floor': 1, 'id': kind}]
    after = deepcopy(before)
    after['autospire']['potions'] = []
    after['replay_evidence']['creature_events'] = [native]
    ledger = CreatureTimeline('combat', 'player', 1, 1)
    ledger.observe(before['replay_evidence'])
    ledger.bind_opening([{'cid': 1, 'id': name, 'hp': 20, 'max_hp': 20}],
                        [{'ref': ref, 'kind': enemy['kind'], 'hp': 20, 'max_hp': 20}], opening_cursor=0)
    return before, after, room, trace, ledger


def plan(before, room, trace, ledger):
    return plan_legacy_effect_potion(trace, 0, recorder_version=6, state=before, room=room,
        expected_potions=Counter([trace[-1]['id']]), bindings=ledger.bindings)


@pytest.mark.parametrize('fault', [None, 'missing', 'pending', 'boolean'])
def test_v3_planner_requires_idle_explicit_transition_capability(fault):
    before, _, room, trace, ledger = fixture()
    ev = before['replay_evidence']
    ev.update(creature_history_version=3, creature_death_transition_version=1,
              pending_creature_death_transitions=[])
    if fault == 'missing':
        ev.pop('creature_death_transition_version')
    elif fault == 'pending':
        ev['pending_creature_death_transitions'] = ['pending']
    elif fault == 'boolean':
        ev['creature_death_transition_version'] = True
    if fault:
        with pytest.raises(ValueError, match='transition domain'):
            plan(before, room, trace, ledger)
    else:
        assert plan(before, room, trace, ledger).domain[0] == 3


@pytest.mark.parametrize('kind', ['FIRE_POTION', 'EXPLOSIVE_AMPOULE', 'WEAK_POTION',
                                  'VULNERABLE_POTION', 'POISON_POTION', 'POTION_OF_BINDING'])
def test_effect_preview_preserves_live_ledger_and_source(kind):
    before, after, room, trace, ledger = fixture(kind)
    saved = deepcopy((before, after, trace, ledger.__dict__))
    proof = plan(before, room, trace, ledger)
    assert preview_legacy_effect_potion(proof, before, after, ledger) == 1
    assert (before, after, trace, ledger.__dict__) == saved


@pytest.mark.parametrize('fault', ['unbound', 'target_kind', 'duplicate_potion', 'sequence', 'room', 'input'])
def test_ambiguous_source_input_is_not_inferred(fault):
    before, _, room, trace, ledger = fixture()
    if fault == 'unbound':
        ledger.bindings.clear()
    elif fault == 'target_kind':
        trace[0]['dst'] = 'OTHER'
    elif fault == 'duplicate_potion':
        before['autospire']['potions'].append(deepcopy(before['autospire']['potions'][0]))
    elif fault == 'sequence':
        trace[-1]['s'] += 1
    elif fault == 'room':
        trace[-1]['floor'] += 1
    else:
        trace.insert(1, {'t': 'play'})
        assert plan(before, room, trace, ledger) is None
        return
    with pytest.raises(ValueError):
        plan(before, room, trace, ledger)


@pytest.mark.parametrize('fault', ['damage', 'prefix', 'domain', 'inventory', 'revision', 'assignment'])
def test_post_input_contradictions_do_not_consume_live_history(fault):
    before, after, room, trace, ledger = fixture()
    proof = plan(before, room, trace, ledger)
    if fault == 'damage':
        after['replay_evidence']['creature_events'][0]['unblocked_damage'] += 1
    elif fault == 'prefix':
        ledger.rows.append({'event': 'power'})
    elif fault == 'domain':
        after['replay_evidence']['creature_combat_ref'] = 'other'
    elif fault == 'inventory':
        after['autospire']['potions'] = deepcopy(before['autospire']['potions'])
    elif fault == 'revision':
        before['autospire']['revision'] = 'other'
    else:
        after['replay_evidence']['creature_events'][0]['event'] = 'hp_assignment'
    old = deepcopy(ledger.__dict__)
    with pytest.raises(ValueError):
        preview_legacy_effect_potion(proof, before, after, ledger)
    assert ledger.__dict__ == old


def test_preview_cursor_is_not_a_potion_completion_proof():
    before, after, room, trace, ledger = fixture()
    proof = plan(before, room, trace, ledger)
    after['replay_evidence']['creature_events'].append({
        **after['replay_evidence']['creature_events'][0], 'cursor': 1})
    assert preview_legacy_effect_potion(proof, before, after, ledger) == 1
    assert len(after['replay_evidence']['creature_events']) == 2
    assert ledger.cursor == 0  # Caller still needs a native completion marker.


def test_trace_is_frozen_against_later_source_mutation():
    before, _, room, trace, ledger = fixture()
    proof = plan(before, room, trace, ledger)
    trace[0]['dmg'] = 999
    assert proof.trace[0]['dmg'] == 3


@pytest.mark.parametrize('value', [None, True, '1', 999])
def test_matched_callbacks_require_exact_input_round(value):
    before, after, room, trace, ledger = fixture()
    proof = plan(before, room, trace, ledger)
    if value is None:
        after['replay_evidence']['creature_events'][0].pop('round')
    else:
        after['replay_evidence']['creature_events'][0]['round'] = value
    with pytest.raises(ValueError, match='round mismatch'):
        preview_legacy_effect_potion(proof, before, after, ledger)
    assert ledger.cursor == 0


def marker_fixture():
    from tests.replay.evidence.test_potion_marker import fixture as with_marker
    before, after = with_marker()
    _, _, room, trace, _ = fixture()
    enemy = before['autospire']['enemies'][0]
    # Both fixtures use the same checked-in observation; bind this instance.
    ledger = CreatureTimeline('combat', 'player', 1, 1)
    ledger.observe(before['replay_evidence'])
    ledger.bind_opening([{'cid': 1, 'id': enemy['kind'].split('.')[1], 'hp': 20, 'max_hp': 20}],
                        [{'ref': enemy['ref'], 'kind': enemy['kind'], 'hp': 20, 'max_hp': 20}], opening_cursor=0)
    return before, after, room, trace, ledger


def test_bound_completion_excludes_real_post_used_callbacks():
    from autospire.replay.evidence.effect_potion import bind_legacy_effect_completion
    before, after, room, trace, ledger = marker_fixture()
    proof = plan(before, room, trace, ledger)
    after['replay_evidence']['creature_events'].append({
        **after['replay_evidence']['creature_events'][0], 'cursor': 1})
    marker = bind_legacy_effect_completion(proof, before, after, ledger)
    assert marker['creature_cursor'] == 1
    assert ledger.cursor == 0


def test_source_used_cannot_be_moved_before_native_final_hit():
    from autospire.replay.evidence.effect_potion import bind_legacy_effect_completion
    before, after, room, trace, ledger = marker_fixture()
    proof = plan(before, room, trace, ledger)
    after['replay_evidence']['creature_events'].append({
        **after['replay_evidence']['creature_events'][0], 'cursor': 1})
    after['replay_evidence']['potion_uses'][0]['creature_cursor'] = 2
    with pytest.raises(ValueError, match='unmatched native creature event'):
        bind_legacy_effect_completion(proof, before, after, ledger)


def test_source_pre_used_effect_cannot_consume_native_post_used_hit():
    from autospire.replay.evidence.effect_potion import bind_legacy_effect_completion
    before, after, room, trace, ledger = marker_fixture()
    proof = plan(before, room, trace, ledger)
    after['replay_evidence']['potion_uses'][0]['creature_cursor'] = 0
    with pytest.raises(ValueError, match='absent from native history'):
        bind_legacy_effect_completion(proof, before, after, ledger)


def draw_fixture(kind='SWIFT_POTION', *, shuffle=False):
    """One self-targeted actual use, ordered draw receipts, full v3 marker."""
    from tests.replay.evidence.test_potion_marker import fixture as with_marker
    before, _ = with_marker()
    _, _, room, _, _ = fixture()
    ev = before['replay_evidence']
    ev.update(potion_use_history_version=3, turn_end_card_history_version=4,
        turn_end_card_combat_ref='combat', turn_end_card_player_ref='player',
        turn_end_card_events=[], pending_turn_end_cards=[], blocked_auto_history_version=2,
        blocked_auto_combat_ref='combat', blocked_auto_player_ref='player',
        blocked_auto_events=[], pending_blocked_auto=[], pending_energy_sets=[],
        energy_combat_ref='combat', energy_pcs_ref='pcs',
        energy_changes=[dict(cursor=0, player_ref='player', player_kind='CHARACTER.IRONCLAD',
            pcs_ref='pcs', combat_ref='combat', act=1, floor=1, act_floor=1, round=before['round'],
            operation='assignment', requested='3', before=0, after=3, delta=3)])
    before['autospire']['potions'][0].update(kind='POTION.' + kind, target_type='AnyPlayer')
    before['autospire']['legal_actions'] = [dict(tokens=['use_potion', 'potion'],
        command=dict(cmd='action', action='use_potion', args=dict(potion_index=0)))]
    after = deepcopy(before)
    after['autospire']['potions'] = []
    # Native CardPileCmd.Draw may draw fewer than its request due to pile/hand
    # limits; only actual source/native FIFO counts authorize consumption.
    draw_cards = [c for c in after['autospire']['cards'] if c['zone'] == 'draw'][:2]
    trace = []
    for i, card in enumerate(draw_cards):
        card.update(zone='hand', index=len(after['hand']))
        after['hand'].append({**after['hand'][0], 'index': card['index'], 'id': card['kind']})
        after['replay_evidence']['drawn_cards'].append(dict(ref=card['ref'], kind=card['kind'], turn_start=False))
        trace.append(dict(t='draw', c=100 + i, id=card['kind'].split('.', 1)[1], act=1, floor=1))
    if shuffle:
        trace.insert(1, dict(t='shuffle', act=1, floor=1))
    if kind == 'CLARITY':
        trace.append(dict(t='power', src='player', tgt='IRONCLAD', id='CLARITY_POWER', n=3, act=1, floor=1))
        after['replay_evidence']['creature_events'].append(dict(event='power', cursor=0, combat_ref='combat',
            player_ref='player', act=1, floor=1, round=before['round'], actor_ref='player',
            actor_kind='CHARACTER.IRONCLAD', actor_is_player=True, target_ref='player', target_is_player=True,
            target_kind='CHARACTER.IRONCLAD', target_is_enemy=False, power_kind='POWER.CLARITY_POWER', n=3))
    if kind == 'CURE_ALL':
        before['replay_evidence']['energy_history_version'] = 1
        after['replay_evidence']['energy_history_version'] = 1
        before['player']['potions'] = [dict(index=0, target_type='AnyPlayer', vars=dict(Energy=1, Cards=2))]
        after['player']['potions'] = []
        after['energy'] = before['energy'] + 1
        row = deepcopy(before['replay_evidence']['energy_changes'][-1])
        row.update(cursor=1, operation='gain_energy', requested='1', before=before['energy'],
                   after=after['energy'], delta=1)
        after['replay_evidence']['energy_changes'].append(row)
    if kind == 'SNECKO_OIL':
        for card in after['autospire']['cards']:
            if card['zone'] == 'hand':
                card['cost'] = 2
    trace.append(dict(t='potion_used', id=kind, act=1, floor=1))
    for i, event in enumerate(trace):
        event['s'] = 10 + i
    from autospire.replay.evidence.potion_marker import CURSOR_HISTORIES
    histories = {**CURSOR_HISTORIES, 'turn_end_card_cursor': 'turn_end_card_events',
                 'blocked_auto_cursor': 'blocked_auto_events'}
    after['replay_evidence']['potion_uses'] = [dict(cursor=0, stage='after_potion_used_prefix',
        potion_ref='potion', potion_kind='POTION.' + kind, owner_ref='owner', player_ref='player',
        player_kind='CHARACTER.IRONCLAD', run_ref='run', owner_run_ref='run', target_ref='player',
        target_kind='CHARACTER.IRONCLAD', combat_ref='combat', history_combat_ref='combat',
        creature_combat_ref='combat', act=1, floor=1, act_floor=1, round=before['round'],
        history_round=before['round'], pcs_ref='pcs', turn_end_card_combat_ref='combat', blocked_auto_combat_ref='combat',
        blocked_auto_pending=[], **{key: len(after['replay_evidence'][history]) for key, history in histories.items()})]
    ledger = CreatureTimeline('combat', 'player', 1, 1)
    ledger.observe(before['replay_evidence'])
    enemy = before['autospire']['enemies'][0]
    ledger.bind_opening([dict(cid=1, id=enemy['kind'].split('.', 1)[1], hp=20, max_hp=20)],
        [dict(ref=enemy['ref'], kind=enemy['kind'], hp=20, max_hp=20)], opening_cursor=0)
    return before, after, room, trace, ledger


@pytest.mark.parametrize('kind', ['SWIFT_POTION', 'CLARITY', 'SNECKO_OIL', 'CURE_ALL'])
def test_draw_first_plan_binds_actual_self_target_and_marker_without_advancing(kind):
    from autospire.replay.evidence.effect_potion import bind_legacy_effect_completion
    before, after, room, trace, ledger = draw_fixture(kind)
    proof = plan(before, room, trace, ledger)
    marker = bind_legacy_effect_completion(proof, before, after, ledger)
    assert proof.command == ('use_potion', 'potion') and proof.target_ref == 'player'
    assert marker['draw_cursor'] == len(after['replay_evidence']['drawn_cards'])
    assert ledger.cursor == 0


@pytest.mark.parametrize('fault', ['bool_c', 'bool_seq', 'float_floor', 'foreign_room', 'duplicate_instance',
    'manual', 'selection', 'explicit_start', 'missing_used', 'unsupported_kind', 'target',
    'early_marker', 'late_marker', 'turn_draw', 'wrong_draw'])
def test_draw_first_source_and_marker_contradictions_never_authorize_consumption(fault):
    from autospire.replay.evidence.effect_potion import bind_legacy_effect_completion
    before, after, room, trace, ledger = draw_fixture()
    if fault == 'bool_c':
        trace[0]['c'] = True
    elif fault == 'bool_seq':
        trace[0]['s'] = True
    elif fault == 'float_floor':
        trace[0]['floor'] = 1.0
    elif fault == 'foreign_room':
        trace[-1]['floor'] = 999
    elif fault == 'duplicate_instance':
        before['autospire']['potions'].append({**before['autospire']['potions'][0], 'index': 1, 'ref': 'other'})
    elif fault in {'manual', 'selection', 'explicit_start'}:
        trace.insert(1, dict(t={'manual': 'play', 'selection': 'decision', 'explicit_start': 'potion_start'}[fault]))
    elif fault == 'missing_used':
        trace.pop()
    elif fault == 'unsupported_kind':
        trace[-1]['id'] = 'GAMBLERS_BREW'
    elif fault == 'target':
        before['autospire']['potions'][0]['target_type'] = 'AnyEnemy'
    elif fault in {'early_marker', 'late_marker'}:
        after['replay_evidence']['potion_uses'][0]['draw_cursor'] += (-1 if fault == 'early_marker' else 1)
        if fault == 'late_marker':
            after['replay_evidence']['drawn_cards'].append(deepcopy(after['replay_evidence']['drawn_cards'][-1]))
    elif fault == 'turn_draw':
        after['replay_evidence']['drawn_cards'][-1]['turn_start'] = True
    else:
        after['replay_evidence']['drawn_cards'][-1]['kind'] = 'CARD.OTHER'
    try:
        proof = plan(before, room, trace, ledger)
        if proof is not None:
            with pytest.raises(ValueError):
                bind_legacy_effect_completion(proof, before, after, ledger)
    except ValueError:
        pass
    assert ledger.cursor == 0


def real_cure_all():
    import json
    from pathlib import Path
    data = json.loads((Path(__file__).parents[2] / 'fixtures/replay/checkpoint-execution-draw-cure-all.json').read_text())
    before, after = data['actual_input']['before'], data['actual_input']['after']
    # Test-only capability mock over an empty historical v1 stream. The checked-in
    # native capture and its hash remain untouched; native v2 is tested by the harness.
    for frame in (before, after):
        evidence = frame['replay_evidence']
        assert evidence['blocked_auto_history_version'] == 1
        assert evidence['blocked_auto_events'] == [] and evidence['pending_blocked_auto'] == []
        evidence['blocked_auto_history_version'] = 2
        assert evidence['turn_end_card_events'] == [] and evidence['pending_turn_end_cards'] == []
        evidence['turn_end_card_history_version'] = 4
    trace, room = data['source_window'], data['room']
    proof = plan_legacy_effect_potion(trace, 0, recorder_version=6, state=before, room=room,
        expected_potions=Counter(p['kind'].split('.', 1)[1] for p in before['autospire']['potions']), bindings={})
    return before, after, proof


@pytest.mark.parametrize('fault', [None, 'visible_request', 'bool_request', 'wrong_requested', 'wrong_player',
    'wrong_pcs', 'wrong_combat', 'wrong_round', 'wrong_act_floor', 'bool_location', 'extra_net_zero',
    'early_marker', 'late_marker', 'prefix_type', 'capability', 'wrong_balance', 'wrong_instance',
    'joint_actor_kind', 'missing_prior_actor'])
def test_cure_all_captured_request_has_one_strict_energy_receipt(fault):
    from autospire.replay.evidence.effect_potion import prove_effect_potion_energy
    from autospire.replay.evidence.potion_marker import validate_native_potion_use
    before, after, proof = real_cure_all()
    old, new = before['replay_evidence'], after['replay_evidence']
    row, marker = new['energy_changes'][-1], new['potion_uses'][-1]
    if fault == 'visible_request':
        before['player']['potions'][0]['vars']['Energy'] = 999
    elif fault == 'bool_request':
        before['player']['potions'][0]['vars']['Energy'] = True
    elif fault == 'wrong_requested':
        row['requested'] = '999'
    elif fault in {'wrong_player', 'wrong_pcs', 'wrong_combat'}:
        row[{'wrong_player': 'player_ref', 'wrong_pcs': 'pcs_ref', 'wrong_combat': 'combat_ref'}[fault]] = 'foreign'
    elif fault == 'wrong_round':
        row['round'] += 1
    elif fault == 'wrong_act_floor':
        row['act_floor'] += 1
    elif fault == 'bool_location':
        row['act'] = True
    elif fault == 'extra_net_zero':
        new['energy_changes'].extend([dict(row, cursor=63, before=2, after=3, delta=1),
                                     dict(row, cursor=64, operation='lose_energy', before=3, after=2, delta=-1)])
        marker['energy_cursor'] += 2
    elif fault == 'early_marker':
        marker['energy_cursor'] -= 1
    elif fault == 'late_marker':
        marker['energy_cursor'] += 1
    elif fault == 'prefix_type':
        new['energy_changes'][0]['act'] = float(old['energy_changes'][0]['act'])
    elif fault == 'capability':
        new['energy_history_version'] = True
    elif fault == 'wrong_balance':
        row['after'] += 1
    elif fault == 'wrong_instance':
        before['autospire']['potions'][0]['ref'] = 'other'
    elif fault == 'joint_actor_kind':
        marker.update(player_kind='CHARACTER.SILENT', target_kind='CHARACTER.SILENT')
        row['player_kind'] = 'CHARACTER.SILENT'
    elif fault == 'missing_prior_actor':
        for entry in old['energy_changes']:
            if entry['pcs_ref'] == old['energy_pcs_ref']:
                entry['pcs_ref'] = 'foreign'
        new['energy_changes'][:-1] = deepcopy(old['energy_changes'])
    if fault:
        with pytest.raises((ValueError, ArithmeticError)):
            marker = validate_native_potion_use(before, after, potion_ref=proof.potion_ref,
                potion_kind=proof.potion_kind, target_ref=proof.target_ref)
            prove_effect_potion_energy(proof, before, after, marker)
    else:
        marker = validate_native_potion_use(before, after, potion_ref=proof.potion_ref,
            potion_kind=proof.potion_kind, target_ref=proof.target_ref)
        energy = prove_effect_potion_energy(proof, before, after, marker)
        assert (energy.start_cursor, energy.end_cursor, energy.requested) == (62, 63, 1)
        assert energy.provenance()['origin'] == 'native_input_proved'


@pytest.mark.parametrize('kind', ['SWIFT_POTION', 'CLARITY', 'SNECKO_OIL', 'CURE_ALL'])
def test_leading_shuffle_is_frozen_as_the_first_actual_potion_effect(kind):
    before, after, room, trace, ledger = draw_fixture(kind)
    trace.insert(0, dict(t='shuffle', s=9, act=1, floor=1))
    proof = plan(before, room, trace, ledger)
    assert proof.trace[0]['t'] == 'shuffle' and proof.source_index == 0
    from autospire.replay.evidence.effect_potion import bind_legacy_effect_completion
    bind_legacy_effect_completion(proof, before, after, ledger)


def test_glowwater_prior_exhaust_and_block_cannot_be_skipped_by_draw_inference():
    import json
    from pathlib import Path
    data = json.loads((Path(__file__).parents[2] / 'fixtures/replay/checkpoint-execution-draw-glowwater-source.json').read_text())
    trace = data['source_window']
    assert [e['t'] for e in trace[:10]] == ['exhaust', 'block'] * 5
    before, _, room, _, ledger = draw_fixture()
    before['autospire']['potions'][0]['kind'] = 'POTION.GLOWWATER_POTION'
    for event in trace:
        event['floor'] = room['floor']
    for start in (0, 10):
        assert plan_legacy_effect_potion(trace, start, recorder_version=6, state=before, room=room,
            expected_potions=Counter(['GLOWWATER_POTION']), bindings=ledger.bindings) is None
    assert ledger.cursor == 0


@pytest.mark.parametrize('key,value', [('act', True), ('act', 1.0), ('floor', True), ('floor', 1.0)])
def test_draw_input_room_anchor_is_typed_independently_of_effect_rows(key, value):
    before, _, room, trace, ledger = draw_fixture()
    room[key] = value
    with pytest.raises(ValueError, match='outside combat'):
        plan(before, room, trace, ledger)
    assert ledger.cursor == 0


@pytest.mark.parametrize('fault', ['bool_count', 'float_count', 'bool_card', 'duplicate_card'])
def test_leading_ordered_shuffle_cannot_use_json_numeric_aliases(fault):
    before, _, room, trace, ledger = draw_fixture()
    shuffle = dict(t='shuffle', s=9, act=1, floor=1, order_c=[1], n_draw=1)
    trace.insert(0, shuffle)
    if fault == 'bool_count':
        shuffle['n_draw'] = True
    elif fault == 'float_count':
        shuffle['n_draw'] = 1.0
    elif fault == 'bool_card':
        shuffle['order_c'] = [True]
    else:
        shuffle.update(order_c=[1, 1], n_draw=2)
    with pytest.raises(ValueError, match='ordered shuffle source'):
        plan(before, room, trace, ledger)
    assert ledger.cursor == 0
