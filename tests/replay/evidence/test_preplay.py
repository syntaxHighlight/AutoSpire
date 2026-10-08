"""A manual play may follow its effects in the recorder, but not in native proof."""
from copy import deepcopy

import pytest

from autospire.replay.evidence.preplay import plan_legacy_preplay, validate_legacy_preplay
from tests.replay.evidence.test_effect_potion import fixture as effect_fixture


def fixture():
    before, after, room, _, ledger = effect_fixture()
    card = next(c for c in before['autospire']['cards'] if c['zone'] == 'hand')
    enemy = before['autospire']['enemies'][0]
    card.update(kind='CARD.ANGER', upgrade=0)
    command = ['play_card', card['ref'], enemy['ref']]
    before['autospire']['legal_actions'] = [{'tokens': command,
        'command': {'cmd': 'action', 'action': 'play_card', 'args': {'card_index': card['index'],
                                                                    'target_index': enemy['index']}}}]
    before['replay_evidence'].update(card_play_creature_order_version=1, played_cards=[])
    after = deepcopy(before)
    power = {'t': 'power', 's': 10, 'act': 1, 'floor': 1, 'src': 'effect', 'tgt': 'IRONCLAD',
             'id': 'ONE_TWO_PUNCH_POWER', 'n': -1}
    play = {'t': 'play', 's': 11, 'act': 1, 'floor': 1, 'c': 10, 'id': 'ANGER', 'up': 0,
            'auto': False, 'play_index': 0, 'play_count': 2, 'cost_paid': 1, 'stars_paid': 0,
            'turn': before['round'], 'target_cid': 1, 'target': enemy['kind'].split('.', 1)[1]}
    native_power = {'event': 'power', 'cursor': 0, 'combat_ref': 'combat', 'player_ref': 'player',
                    'act': 1, 'floor': 1, 'round': before['round'], 'actor_ref': None,
                    'target_ref': 'player', 'target_kind': 'CHARACTER.IRONCLAD', 'target_is_player': True,
                    'power_kind': 'POWER.ONE_TWO_PUNCH_POWER', 'n': -1}
    after['replay_evidence']['creature_events'] = [native_power]
    native_play = {'ref': card['ref'], 'kind': 'CARD.ANGER', 'upgrade': 0, 'auto': False,
                   'play_index': 0, 'play_count': 2, 'cost_paid': 1, 'stars_paid': 0,
                   'target': enemy['ref'], 'combat_ref': 'combat', 'creature_cursor': 1}
    after['replay_evidence']['played_cards'] = [native_play, {**native_play, 'play_index': 1}]
    return before, after, room, [power, play], ledger, {10: card['ref']}


def plan(before, room, trace, ledger, cards):
    return plan_legacy_preplay(trace, 0, recorder_version=6, state=before, room=room,
                               cards=cards, enemies=ledger.bindings)


def test_actual_first_play_boundary_proves_effect_prefix_without_consuming_it():
    before, after, room, trace, ledger, cards = fixture()
    saved = deepcopy((before, after, trace, ledger.__dict__))
    proof = plan(before, room, trace, ledger, cards)
    assert validate_legacy_preplay(proof, before, after, ledger) == 1
    assert (before, after, trace, ledger.__dict__) == saved
    assert proof.command[0] == 'play_card'
    assert proof.trace[-1]['cost_paid'] == 1  # Repeat rows don't create a second payment.


@pytest.mark.parametrize('fault', ['auto', 'repeat', 'old_engine', 'v7', 'selection_before'])
def test_only_explicit_first_manual_play_can_authorize_input(fault):
    before, _, room, trace, ledger, cards = fixture()
    if fault == 'auto':
        trace[-1]['auto'] = True
    elif fault == 'repeat':
        trace[-1]['play_index'] = 1
    elif fault == 'old_engine':
        before['replay_evidence'].pop('card_play_creature_order_version')
    elif fault == 'selection_before':
        trace.insert(1, {'t': 'pick'})
    else:
        assert plan_legacy_preplay(trace, 0, recorder_version=7, state=before, room=room,
                                   cards=cards, enemies=ledger.bindings) is None
        return
    assert plan(before, room, trace, ledger, cards) is None


@pytest.mark.parametrize('fault', ['unknown_card', 'unknown_target', 'target_kind', 'upgrade', 'round', 'sequence'])
def test_future_play_does_not_invent_input_identity(fault):
    before, _, room, trace, ledger, cards = fixture()
    if fault == 'unknown_card':
        cards.clear()
    elif fault == 'unknown_target':
        ledger.bindings.clear()
    elif fault == 'target_kind':
        trace[-1]['target'] = 'OTHER'
    elif fault == 'upgrade':
        trace[-1]['up'] = 1
    elif fault == 'round':
        trace[-1]['turn'] += 1
    else:
        trace[-1]['s'] += 1
    with pytest.raises(ValueError):
        plan(before, room, trace, ledger, cards)


@pytest.mark.parametrize('fault', ['missing_play', 'auto_first', 'repeat_first', 'combat', 'upgrade',
                                  'payment', 'cursor_none', 'cursor_early', 'cursor_late', 'row_round', 'target'])
def test_native_must_prove_prefix_before_the_exact_first_manual_hook(fault):
    before, after, room, trace, ledger, cards = fixture()
    proof = plan(before, room, trace, ledger, cards)
    row = after['replay_evidence']['played_cards'][0]
    if fault == 'missing_play':
        after['replay_evidence']['played_cards'] = []
    elif fault == 'auto_first':
        row['auto'] = True
    elif fault == 'repeat_first':
        row['play_index'] = 1
    elif fault == 'combat':
        row['combat_ref'] = 'other'
    elif fault == 'upgrade':
        row['upgrade'] = 1
    elif fault == 'payment':
        row['cost_paid'] = 2
    elif fault.startswith('cursor_'):
        row['creature_cursor'] = {'cursor_none': None, 'cursor_early': 0, 'cursor_late': 2}[fault]
    elif fault == 'row_round':
        after['replay_evidence']['creature_events'][0]['round'] += 1
    else:
        row['target'] = 'other'
    with pytest.raises(ValueError):
        validate_legacy_preplay(proof, before, after, ledger)
    assert ledger.cursor == 0


@pytest.mark.parametrize('kind', ['draw', 'generate', 'discard', 'exhaust', 'block', 'hp', 'spawn'])
def test_unordered_other_history_cannot_cross_manual_play_hook(kind):
    before, _, room, trace, ledger, cards = fixture()
    trace.insert(1, {'t': kind, 's': 11, 'act': 1, 'floor': 1})
    trace[-1]['s'] = 12
    assert plan(before, room, trace, ledger, cards) is None
