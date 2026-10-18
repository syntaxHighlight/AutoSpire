"""Causal attribution counterexamples; positive coverage comes from the cohort."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from autospire.replay_next.alignment import SourceAlignment
from autospire.replay_next.candidates import BindingError, CompilationError
from autospire.replay_next.compilation.actions import SourceActions
from autospire.replay_next.compiler import SourceCompiler
from autospire.replay_next.preparation import ParentAction, SourcePreparation


@pytest.mark.parametrize('pending_rewards', [False, True])
def test_rest_completion_ignores_exit_control_with_same_argument_index(pending_rewards):
    submitted, completed = [], []
    event = dict(option_index=0, option='heal')
    offer = dict(decision_type='rest', options=[
        dict(option_index=0, option_id='heal', selectable=True)])
    frame = dict(decision='rest_site', autospire=dict(choices=[
        dict(action='choose_option', kind='HEAL', index=0, enabled=True),
        dict(action='leave_room', kind='leave_room', index=0, enabled=True)]))
    session = SimpleNamespace(
        logs=[offer, event], at=dict(index=1), plan={}, act_starts={1: 0}, consumed=set(),
        executor=SimpleNamespace(frame=dict(decision='reward_screen', context=dict(act=1, floor=1)) if pending_rewards else frame),
        alignment=SimpleNamespace(preparation=SourcePreparation([]),
            decision=lambda _: SimpleNamespace(offer=0), acknowledged=lambda _: False,
            complete=lambda *args: completed.append(args)))

    def action(name, **args):
        submitted.append((name, args))
        if name == 'leave_rewards':
            session.executor.frame = frame

    session.action = action
    session.close_rewards = lambda: SourceCompiler.close_rewards(session)
    SourceActions(session).submit_rest(event, 1)
    expected = [('leave_rewards', {})] if pending_rewards else []
    assert submitted == expected + [('choose_option', dict(option_index=0))]
    assert completed == [(1, 0)]


def test_rest_entry_effect_does_not_submit_a_cancelled_preview():
    rows = [dict(t='decision', decision_type='rest', decision_id=70),
            dict(t='hp', delta=6),
            dict(t='decision', decision_type='deck_select_upgrade', decision_id=71, source='deck_select'),
            dict(t='pick', cards=[], n_picked=0),
            dict(t='outcome', decision_type='deck_select_upgrade', decision_id=71, outcome='decline'),
            dict(t='decision', decision_type='deck_select_upgrade', decision_id=72, source='deck_select'),
            dict(t='pick', cards=[dict(c=10)], n_picked=1),
            dict(t='upgrade', c=10), dict(t='rest', decision_id=70, option='SMITH')]
    assert SourcePreparation(rows).parents == {6: [ParentAction('rest', 8)]}


def test_completed_selection_precedes_new_prompt_and_cannot_cross_inputs_or_restore():
    alignment = SourceAlignment([])
    card = dict(ref='a', kind='CARD.LEAP', upgrade=0)
    before = dict(decision='combat_play', replay_evidence={'selections': []})
    after = dict(decision='card_select', autospire={'prompt': {'kind': 'card_select'}},
                 replay_evidence={'selections': [[card], []]})
    alignment.before_action()
    alignment.record_action('play_card', before, after, 10)
    pick = dict(cards=[dict(c=1, id='LEAP', up=0)])
    # An unrelated new prompt must not hide a conflicting earlier completion.
    with pytest.raises(CompilationError, match='identity'):
        alignment.confirm_selection(pick, {1: 'another-instance'})
    assert alignment.confirm_selection(pick, {1: 'a'}) == {1: 'a'}
    with pytest.raises(CompilationError, match='count or identity'):
        alignment.confirm_selection(pick, {1: 'a'})  # Cannot consume the same receipt twice.
    assert alignment.confirm_selection(dict(cards=[]), {}) == {}
    alignment.before_action()
    alignment.record_action('play_card', before, after, 20)
    alignment.reset()
    assert alignment.confirm_selection(pick, {}) is None
    alignment.before_action()
    with pytest.raises(CompilationError, match='history changed'):
        alignment.record_action('play_card', after, before, 21)


def test_opening_selection_waits_for_its_room_confirmation():
    alignment = SourceAlignment([])
    card = dict(ref='opening-card', kind='CARD.DEFEND_SILENT', upgrade=0)
    before = dict(decision='map_select', replay_evidence=dict(selections=[]))
    after = dict(decision='combat_play', context=dict(act=3, floor=4),
                 replay_evidence=dict(selections=[[card]]))
    alignment.record_action('select_map_node', before, after, 10)
    alignment.boundary(opening=(3, 4))  # Room telemetry.
    alignment.boundary(opening=(3, 4))  # Combat-start telemetry.
    assert alignment.confirm_selection(dict(cards=[dict(c=541, id='DEFEND_SILENT', up=0)]),
                                       {541: 'opening-card'}) == {541: 'opening-card'}
    alignment.before_action()
    alignment.boundary()
    alignment.reset()
    assert alignment.selection_entry is None


@pytest.mark.parametrize('exit_floor', [4])
def test_delayed_previous_room_exit_cannot_validate_current_opening_choices(exit_floor):
    alignment = SourceAlignment([])
    receipt = [dict(ref='opening-card', kind='CARD.DEFEND_SILENT', upgrade=0)]
    alignment.selections.append(receipt)
    session = SourceCompiler.__new__(SourceCompiler)
    session.__dict__.update(
        logs=[dict(t='room_exit', s=10, act=3, floor=exit_floor)], consumed=set(), attempt=0, skip_until=0,
        crystal_choice=None, search_capture=None,
        budget=SimpleNamespace(check=lambda: None), source_recovery=SimpleNamespace(intents={}),
        executor=SimpleNamespace(frame=dict(context=dict(act=3, floor=5))),
        room_position=lambda event: (event['act'], event['floor']), alignment=alignment)
    if exit_floor == 5:
        with pytest.raises(CompilationError, match='before boundary'):
            SourceCompiler.run(session)
    else:
        SourceCompiler.run(session)
    assert list(alignment.selections) == [receipt]


def test_late_cancel_keeps_its_source_identity_across_room_exit_but_not_restore():
    offer = dict(t='decision', act=1, floor=4, decision_id=9,
                 decision_type='deck_select_remove', source='deck_select', decline_available=True)
    pick = dict(t='pick', act=1, floor=4, selector='human', n_picked=0, cards=[])
    outcome = dict(t='outcome', act=1, floor=4, decision_id=9,
                   decision_type='deck_select_remove', outcome='decline',
                   n_selected=0, selected_option_indices=[])
    rows = [offer, pick, dict(t='buy'), dict(t='room_exit'), outcome,
            dict(t='header'), deepcopy(offer), deepcopy(pick), deepcopy(outcome)]
    alignment = SourceAlignment(rows)
    assert alignment.decline(1) is not None
    alignment.complete(1)
    alignment.boundary()
    assert alignment.acknowledged(4)
    assert not alignment.acknowledged(8)  # Same numeric decision ID, different attempt.
    alignment.reset()
    assert not alignment.acknowledged(4)
    alignment.complete(7)
    assert alignment.acknowledged(8)


@pytest.mark.parametrize('conflict', [False, True])
def test_selected_receipt_after_reload_belongs_to_the_discarded_choice(conflict):
    rows = [dict(t='decision', act=1, floor=4, decision_id=9, source='deck_select',
                 decision_type='deck_select_transform'),
            dict(t='pick', act=1, floor=4, decision_id=9, selector='human', n_picked=1,
                 cards=[dict(c=10, id='STRIKE', option_index=1)]),
            dict(t='remap', act=1, floor=4, in_process=True),
            dict(t='outcome', act=1, floor=4, decision_id=9, decision_type='deck_select_transform',
                 outcome='select', n_selected=1, selected_option_indices=[0 if conflict else 1])]
    alignment = SourceAlignment(rows)
    if not conflict:
        with pytest.raises(CompilationError, match='completed reload'):
            alignment.acknowledged(3)
    alignment.reset(2)
    assert alignment.acknowledged(3) is not conflict
    assert not alignment.completed  # No new choice was submitted after restoration.


def test_potion_effect_requires_the_parent_window_and_original_slot():
    alignment = SourceAlignment([])
    removed = dict(ref='removed', kind='POTION.FOCUS_POTION', index=0)
    retained = dict(ref='retained', kind='POTION.STRENGTH_POTION', index=1)
    before = dict(decision='event_choice', autospire={'potions': [removed, retained]})
    after = dict(decision='map_select', autospire={'potions': [dict(retained, index=0)]})
    event = dict(id='FOCUS_POTION', potion_index=0)
    alignment.record_action('choose_option', before, after, 1)
    for conflict in (dict(event, potion_index=1), dict(event, id='STRENGTH_POTION')):
        with pytest.raises(BindingError, match='parent effect'):
            alignment.confirm_potion(conflict)
    assert alignment.confirm_potion(event)
    assert not alignment.confirm_potion(event)
    for close in (alignment.before_action, alignment.boundary, alignment.reset):
        alignment.record_action('choose_option', before, after, 2)
        close()
        assert not alignment.confirm_potion(event)
    alignment.record_action('discard_potion', before, after, 3)
    assert not alignment.confirm_potion(event)


def test_automatic_potion_is_telemetry_even_when_still_present_but_never_a_manual_use():
    from types import SimpleNamespace

    from autospire.replay_next.compilation.actions import SourceActions

    alignment = SourceAlignment([])
    automatic = dict(ref='fairy', kind='POTION.FAIRY_IN_A_BOTTLE', index=1, usage='Automatic')
    manual = dict(ref='manual', kind='POTION.STRENGTH_POTION', index=0, usage='CombatOnly')
    before = dict(decision='combat_play', autospire=dict(potions=[manual, automatic]))
    event = dict(t='potion_start', id='FAIRY_IN_A_BOTTLE', potion_index=1)
    for remaining in ([], [dict(automatic, index=0)]):
        after = dict(decision='combat_play', autospire=dict(potions=remaining))
        alignment.record_action('end_turn', before, after, 10)
        assert alignment.is_automatic_potion(event)
        assert not alignment.is_automatic_potion(dict(event, potion_index=0))
        assert not alignment.is_automatic_potion(dict(event, id='STRENGTH_POTION', potion_index=0))
        # No executor or action method: automatic telemetry must not invoke either.
        SourceActions(SimpleNamespace(alignment=alignment)).potion(event)
        for close in (alignment.before_action, alignment.boundary, alignment.reset):
            alignment.record_action('end_turn', before, after, 10)
            close()
            assert not alignment.is_automatic_potion(event)
