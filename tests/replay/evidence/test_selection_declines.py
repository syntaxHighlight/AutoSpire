"""Unsubmitted UI declines require closed source receipts and matching native surfaces."""

from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import pytest

from autospire.game.actions import ActionSpace
from autospire.replay.evidence.source_cards import (
    closed_deck_selection_decline,
    validate_declined_deck_offer,
)
from autospire.replay.execution.card_history import CardHistoryExecution
from autospire.replay.execution.card_selection import consume_selection
from autospire.replay.execution.input_order import InputOrder
from autospire.replay.execution.noncombat_inputs import NoncombatInputs


def fixture(phase='rest_site'):
    kind = 'upgrade' if phase == 'rest_site' else 'remove'
    rows = [dict(t='decision', s=10, act=1, floor=5, decision_id=4,
                 decision_type='deck_select_' + kind, source='deck_select', select_kind=kind,
                 decline_available=True, min_select=1, max_select=1, n_presented=2, n_selectable=2,
                 options=[dict(option_index=i, option_kind=kind, option_id='STRIKE',
                               instance_id=i+1, up=0, presented=True, selectable=True)
                          for i in range(2)]),
            dict(t='pick', s=11, act=1, floor=5, selector='human', n_picked=0, cards=[]),
            dict(t='outcome', s=12, act=1, floor=5, decision_id=4,
                 decision_type='deck_select_' + kind, outcome='decline',
                 n_selected=0, selected_option_indices=[])]
    cards = [dict(ref=f'card-{i}', kind='CARD.STRIKE', upgrade=0, zone='deck', index=None)
             for i in range(2)]
    choices = [dict(ref='smith', kind='SMITH', action='choose_option', context='rest_site',
                    argument='option_index', index=1, enabled=True)] if phase == 'rest_site' else []
    rewards = [dict(ref='removal', kind='card_removal', index=0, enabled=True)] if not choices else []
    prefix = ['choose_option', 'smith'] if choices else ['take_reward', 'removal']
    args = {'option_index': 1} if choices else {'reward_index': 0}
    state = dict(decision=phase, replay_evidence={'selections': []}, autospire=dict(
        schema='autospire-observation-v1', revision='r', cards=cards, potions=[], enemies=[],
        choices=choices, rewards=rewards, prompt=None,
        legal_actions=[dict(tokens=prefix, command=dict(cmd='action', action=prefix[0], args=args))],
    ))

    def check(ok, message):
        if not ok:
            raise ValueError(message)

    idle = SimpleNamespace(require_idle=lambda run: None, require_drained=lambda run: None)
    run = SimpleNamespace(
        logs=rows, index=1, e=rows[1], seq=11, t='pick', state=state,
        checks=Counter(), check=check, validated_selection_declines=[], recorder_version=7,
        current_room={'kind': 'restsite' if choices else 'combat'}, cm={}, expected_hand=[],
        selection_cursor=0, played_cursor=0, drawn_cursor=0, generated_cursor=0,
        spawned_cursor=0, departure_cursor=0, flush_cursor=0,
        passive_turn=SimpleNamespace(pending=None), preplay=SimpleNamespace(pending=None),
        passive_hp=idle, blocked_auto=idle, turn_end_cards=SimpleNamespace(
            available=False, require_idle=lambda run: None),
        effect_potion=SimpleNamespace(pending=None), creature_enabled=False,
        resources=SimpleNamespace(gold_ledger=None, removal_cost=None),
        potions=SimpleNamespace(selection_plan=None, selection_parent=None),
        event_choice=None, started_rest=None, selection_offers={},
        deck=SimpleNamespace(bindings={}, bind_deck_selection=lambda run: None,
                             uses_permanent_deck_ledger=lambda run: False),
        inputs=SimpleNamespace(last_action_combat=False, last_action_prefix=None),
    )
    submitted = []

    def act(actual, tokens, *, source_input, **kwargs):
        space = ActionSpace.from_response(actual.state)
        space.command(tokens, revision=space.revision)
        actual.input_order.mark_submitted(source_input, at_index=actual.index)
        submitted.append(tokens)
        actual.state['decision'] = phase
        actual.state['autospire']['prompt'] = None
        actual.state['autospire']['legal_actions'] = []
        actual.state['replay_evidence']['selections'].append([])

    run.inputs.act = act
    run.consume_pick = lambda event, **kwargs: CardHistoryExecution.consume_pick(run, event, **kwargs)
    run.input_order = InputOrder(rows)
    run.noncombat_inputs = NoncombatInputs(rows, run.input_order)
    return run, submitted


@pytest.mark.parametrize('phase', ['rest_site', 'reward_screen'])
def test_closed_unsubmitted_decline_consumes_source_without_native_action_or_history(phase):
    run, submitted = fixture(phase)
    original = deepcopy(run.logs)
    assert consume_selection(run) is True
    run.noncombat_inputs.after_source(run)
    run.input_order.require_idle()
    assert submitted == [] and run.input_order.audit() == [] and run.selection_cursor == 0
    assert run.state['replay_evidence']['selections'] == [] and run.logs == original
    assert run.checks['closed_selection_decline'] == 1
    assert run.validated_selection_declines == [dict(
        offer_index=0, pick_index=1, decline_index=2, offer_sequence=10, pick_sequence=11,
        decline_sequence=12, decision_id=4, decision_type=run.logs[0]['decision_type'],
        origin='closed_unsubmitted_deck_selection_decline',
    )]
    with pytest.raises(ValueError, match='duplicate declined selection source'):
        consume_selection(run)


@pytest.mark.parametrize('fault', ['missing_outcome', 'other_id', 'other_type', 'other_scope',
                                  'non_decline', 'tagged_pick', 'nonempty', 'intervening',
                                  'decline_unavailable', 'bool_count', 'sequence_alias'])
def test_unclosed_or_unrelated_source_cannot_supply_decline_receipt(fault):
    run, _ = fixture()
    rows = run.logs
    if fault == 'missing_outcome':
        rows.pop()
    elif fault == 'other_id':
        rows[2]['decision_id'] = 5
    elif fault == 'other_type':
        rows[2]['decision_type'] = 'deck_select_remove'
    elif fault == 'other_scope':
        rows[2]['floor'] = 6
    elif fault == 'non_decline':
        rows[2]['outcome'] = 'select'
    elif fault == 'tagged_pick':
        rows[1]['decision_id'] = 4
    elif fault == 'nonempty':
        rows[1]['cards'] = [{'c': 1}]
    elif fault == 'intervening':
        rows.insert(2, dict(t='power', s=12, act=1, floor=5))
    elif fault == 'decline_unavailable':
        rows[0]['decline_available'] = False
    elif fault == 'bool_count':
        rows[1]['n_picked'] = False
    elif fault == 'sequence_alias':
        rows[2]['s'] = rows[1]['s']
    assert closed_deck_selection_decline(rows, 1) is None


@pytest.mark.parametrize('fault', ['kind', 'upgrade', 'count', 'cid', 'ref', 'availability'])
def test_declined_offer_still_requires_real_native_deck_cards(fault):
    run, submitted = fixture()
    options = run.logs[0]['options']
    if fault == 'kind':
        options[0]['option_id'] = 'BASH'
    elif fault == 'upgrade':
        options[0]['up'] = 1
    elif fault == 'count':
        run.state['autospire']['cards'].pop()
    elif fault == 'cid':
        options[1]['instance_id'] = options[0]['instance_id']
    elif fault == 'ref':
        run.deck.bindings = {1: 'foreign'}
    elif fault == 'availability':
        options[0]['selectable'] = False
    with pytest.raises(ValueError, match='declined deck selection:'):
        consume_selection(run)
    assert submitted == [] and run.validated_selection_declines == []


@pytest.mark.parametrize('fault', ['no_parent', 'pending_cause', 'missing_history'])
def test_decline_does_not_hide_missing_native_surface_or_pending_evidence(fault):
    run, submitted = fixture('reward_screen')
    if fault == 'no_parent':
        run.state['autospire']['rewards'] = []
        run.state['autospire']['legal_actions'] = []
    elif fault == 'pending_cause':
        run.state['replay_evidence']['pending_selection_cause'] = 'prior-input'
    else:
        del run.state['replay_evidence']['selections']
    with pytest.raises(ValueError):
        consume_selection(run)
    assert submitted == [] and run.validated_selection_declines == []


def test_unread_native_selection_is_consumed_by_existing_history_rules():
    run, submitted = fixture()
    run.state['replay_evidence']['selections'] = [[]]
    assert consume_selection(run) is True
    assert run.selection_cursor == 1 and run.checks['native_selection'] == 1
    assert submitted == [] and run.validated_selection_declines == []


def test_real_native_cancel_prompt_still_submits_and_consumes_selection():
    run, submitted = fixture()
    run.state['decision'] = 'card_select'
    run.state['autospire']['legal_actions'] = []
    run.state['autospire']['prompt'] = dict(
        kind='card_select', min_select=1, max_select=1, cancelable=True,
        candidates=[dict(ref=card['ref'], index=i)
                    for i, card in enumerate(run.state['autospire']['cards'])],
    )
    run.started_rest = 'smith'
    assert consume_selection(run) is True
    assert submitted == [('select_cards', 'finish')]
    assert run.selection_cursor == 1 and run.state['replay_evidence']['selections'] == [[]]
    assert run.checks['cancelled_selection'] == 1 and run.validated_selection_declines == []


def test_filtered_declined_offer_can_match_a_subset_of_native_deck():
    run, _ = fixture()
    native = run.state['autospire']['cards']
    native.append(dict(ref='upgraded', kind='CARD.STRIKE', upgrade=1, zone='deck'))
    validate_declined_deck_offer(run.logs[0], native, {})
