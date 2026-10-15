"""Reload normalization must preserve provenance before an engine is involved."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

from autospire.replay_next.alignment import SourceAlignment
from autospire.replay_next.budget import Budget, BudgetExceeded
from autospire.replay_next.candidates import BindingError, CompilationError
from autospire.replay_next.compiler import SourceCompiler
from autospire.replay_next.recovery import SourceRecovery


def room(**updates):
    return dict(t='room', act=1, floor=3, kind='event', room_type='event',
                depth=1, point_type='unknown', coord='2,2', id='CRYSTAL_SPHERE') | updates


def source(*rows):
    return [dict(t='header'), dict(t='act', act=1, floor=1), *rows]


def test_completed_ancient_reload_owns_completion_instead_of_entrance():
    ancient = room(id='PAEL', point_type='ancient')
    logs = source(ancient, dict(t='event_proceed', act=1, floor=3, event_id='PAEL'),
                  dict(t='header', act=1, floor=3), ancient,
                  dict(t='header', act=1, floor=3), ancient,
                  dict(t='event_proceed', act=1, floor=3, event_id='PAEL'))
    plan = SourceRecovery(logs)
    point = plan.intents[4].require_point()
    assert point.mode == 'event' and point.index == 3 and point.room_index == 2
    assert plan.intents[6].require_point() == point
    assert plan.abandoned == [(4, 4), (4, 6)]
    assert plan.room(point)['kind'] == 'EVENT.PAEL'
    assert not plan.needs_rewards


@pytest.mark.parametrize('change', [dict(point_type='unknown'), dict(id='OTHER'), dict(floor=4)])
def test_unrelated_proceed_cannot_claim_a_completed_ancient_save(change):
    ancient = room(id='PAEL', point_type='ancient') | change
    plan = SourceRecovery(source(ancient,
        dict(t='event_proceed', act=1, floor=3, event_id='PAEL'),
        dict(t='header', act=ancient['act'], floor=ancient['floor']), ancient))
    assert plan.intents[4].require_point().mode == 'room'


def test_repeated_room_reload_reuses_ancestor_save_and_retains_raw_rows():
    logs = source(room(), dict(t='outcome'), dict(t='header', act=1, floor=3),
                  dict(t='decision', decision_type='event'), room(),
                  dict(t='remap', in_process=True, act=1, floor=3), room())
    before = deepcopy(logs)
    plan = SourceRecovery(logs)
    first = plan.intents[4].require_point()
    second = plan.intents[7].require_point()
    assert first == second
    assert first.index == 2 and first.mode == 'room'
    assert plan.room(first) == dict(act=1, floor=2, kind='EVENT.CRYSTAL_SPHERE',
                                    depth=1, coord=dict(col=2, row=2))
    assert plan.abandoned == [(2, 4), (2, 7)]
    assert logs == before


@pytest.mark.parametrize('mutation', [dict(coord='3,2'), dict(id='OTHER'), dict(depth=2),
                                     dict(kind='merchant'), dict(floor=4)])
def test_same_floor_does_not_establish_room_identity(mutation):
    plan = SourceRecovery(source(room(), dict(t='header', act=1, floor=3), room(**mutation)))
    with pytest.raises(ValueError, match='different or unspecified room'):
        plan.intents[3].require_point()
    assert not plan.captures


def test_event_card_reward_is_not_a_finished_combat_save():
    plan = SourceRecovery(source(room(), dict(t='header', act=1, floor=3),
                                 dict(t='decision', decision_type='card_reward'), room()))
    assert plan.intents[3].require_point().mode == 'room'
    assert not plan.needs_rewards


def test_nested_combat_reload_returns_to_its_parent_event_save():
    parent = room(id='BATTLEWORN_DUMMY')
    child = room(kind='combat', room_type='monster', depth=2, id='DUMMY_ENCOUNTER')
    reload = dict(t='remap', in_process=True, act=1, floor=3)
    logs = source(parent, child, reload, dict(t='decision', decision_type='event'),
                  parent, child, reload, parent)
    plan = SourceRecovery(logs)
    first = plan.intents[4].require_point()
    assert first.index == 2 and first.mode == 'room'
    assert plan.intents[8].require_point() == first
    assert plan.room(first)['kind'] == 'EVENT.BATTLEWORN_DUMMY'
    assert plan.abandoned == [(2, 4), (2, 8)]


@pytest.mark.parametrize('change', [dict(coord='3,2'), dict(floor=4), dict(depth=1)])
def test_unrelated_combat_cannot_borrow_an_earlier_event_save(change):
    parent = room(id='BATTLEWORN_DUMMY')
    child = room(kind='combat', room_type='monster', depth=2, id='DUMMY_ENCOUNTER') | change
    plan = SourceRecovery(source(parent, child, dict(t='remap', in_process=True, act=1, floor=3), parent))
    with pytest.raises(ValueError, match='unsupported_recovery'):
        plan.intents[4].require_point()


def test_exited_parent_event_cannot_own_a_later_nested_combat():
    parent = room(id='BATTLEWORN_DUMMY')
    child = room(kind='combat', room_type='monster', depth=2, id='DUMMY_ENCOUNTER')
    plan = SourceRecovery(source(parent, dict(t='room_exit', act=1, floor=3, depth=1), child,
                                 dict(t='remap', in_process=True, act=1, floor=3), parent))
    with pytest.raises(ValueError, match='different or unspecified room'):
        plan.intents[5].require_point()


def test_room_and_reward_points_in_one_visit_do_not_overwrite_each_other():
    combat = room(kind='combat', room_type='monster', id='SLIMES_WEAK')
    plan = SourceRecovery(source(combat, dict(t='header', act=1, floor=3), combat,
                                 dict(t='combat_end'), dict(t='header', act=1, floor=3),
                                 dict(t='decision', decision_type='card_reward'),
                                 dict(t='header', act=1, floor=3),
                                 dict(t='decision', decision_type='card_reward')))
    assert plan.intents[3].require_point().index == 2
    assert plan.intents[6].require_point().index == 5
    assert plan.intents[8].require_point() == plan.intents[6].require_point()
    assert set(plan.captures) == {2, 5}
    assert plan.needs_rewards


def test_missing_combat_end_does_not_invent_reward_save():
    plan = SourceRecovery(source(room(kind='combat'), dict(t='header', act=1, floor=3),
                                 dict(t='decision', decision_type='card_reward')))
    with pytest.raises(ValueError, match='lacks finished combat'):
        plan.intents[3].require_point()


def test_ongoing_combat_after_restart_cannot_borrow_a_later_reward_phase():
    plan = SourceRecovery(source(room(kind='combat'), dict(t='header', act=1, floor=3),
                                 dict(t='resume'), dict(t='remap'), dict(t='deck'),
                                 dict(t='potion_used'), dict(t='end_turn'),
                                 dict(t='decision', decision_type='card_reward')))
    with pytest.raises(ValueError, match='ongoing combat resume'):
        plan.intents[3].require_point()
    assert not plan.captures
    assert not plan.abandoned  # Cannot discard a fight without a usable restore.


@pytest.mark.parametrize('kind', ['enchant', 'upgrade'])
def test_reward_generation_effects_before_offer_reuse_finished_combat_save(kind):
    logs = source(room(kind='combat'), dict(t='combat_end'),
                  dict(t='remap', in_process=True, act=1, floor=3), dict(t='deck'),
                  dict(t=kind, c=12, id='TAUNT', act=1, floor=3),
                  dict(t='decision', decision_type='card_reward', act=1, floor=3,
                       options=[dict(instance_id=12, option_id='TAUNT')]))
    before = deepcopy(logs)
    plan = SourceRecovery(logs)
    point = plan.intents[4].require_point()
    assert point.index == 3 and point.mode == 'reward'
    assert logs == before

    for change in (dict(c=13), dict(id='OTHER'), dict(floor=4), dict(t='play')):
        changed = deepcopy(logs)
        changed[6].update(change)
        with pytest.raises(ValueError, match='ongoing combat resume'):
            SourceRecovery(changed).intents[4].require_point()


def test_in_process_boundary_separates_decision_identity():
    offer = dict(t='decision', act=1, floor=3, decision_id=7, decision_type='event')
    rows = [offer, dict(t='remap', in_process=True), offer,
            dict(t='outcome', act=1, floor=3, decision_id=7, decision_type='event')]
    alignment = SourceAlignment(rows)
    resumed, original = alignment.decision(3), alignment.decision(0)
    assert resumed is not None and resumed.offer == 2
    assert original is not None and original.outcome is None


def test_event_opening_offer_emitted_just_before_remap_belongs_to_reloaded_room():
    offer = dict(t='decision', act=1, floor=3, decision_id=7, decision_type='event',
                 source='event', event_id='BATTLEWORN_DUMMY')
    rows = [offer, dict(t='remap', in_process=True, act=1, floor=3),
            dict(t='deck'), room(id='BATTLEWORN_DUMMY'),
            dict(t='outcome', act=1, floor=3, decision_id=7, decision_type='event')]
    before = deepcopy(rows)
    alignment = SourceAlignment(rows)
    decision = alignment.decision(4)
    assert decision is not None and decision.offer == 0
    assert rows == before
    for position, change in ((1, dict(t='header')), (3, dict(id='OTHER')),
                             (3, dict(floor=4)), (2, dict(t='play'))):
        changed = deepcopy(rows)
        changed[position].update(change)
        assert SourceAlignment(changed).decision(4) is None


def test_saved_expectations_do_not_read_ready_phase_effects():
    header = dict(t='header', act=1, floor=3, starting_max_hp=70,
                  starting_relics=['RING_OF_THE_SNAKE'],
                  starting_deck=[dict(id='STRIKE_SILENT', up=0, c=12)])
    rows = source(room(), header, dict(t='resume', hp=70, gold=99),
                  dict(t='hp', hp=56), room())
    plan = SourceRecovery(rows)
    expected, evidence = plan.saved_expectations(3)
    assert expected['hp'] == 70 and evidence['hp'] == 4
    assert expected['deck'] == [['CARD.STRIKE_SILENT', 0, '', 0]]
    assert evidence['deck'] == 3


def test_postload_remap_does_not_invent_saved_resources():
    rows = source(room(), dict(t='remap', in_process=True, act=1, floor=3, hp=56), room())
    plan = SourceRecovery(rows)
    assert plan.intents[3].require_point().mode == 'room'
    assert plan.saved_expectations(3) == ({}, {})


def test_late_decline_belongs_to_retired_prompt_only_after_reload():
    rows = [dict(t='decision', act=2, floor=20, decision_id=41, source='deck_select',
                 decision_type='deck_select_enchant', decline_available=False),
            dict(t='remap', in_process=True, act=2, floor=20),
            dict(t='decision', act=2, floor=20, decision_id=42, decision_type='event'),
            dict(t='outcome', act=2, floor=20, decision_id=41, decision_type='deck_select_enchant',
                 outcome='decline', n_selected=0, selected_option_indices=[])]
    alignment = SourceAlignment(rows)
    with pytest.raises(ValueError, match='requires its completed reload'):
        alignment.acknowledged(3)
    alignment.reset(1)
    assert alignment.acknowledged(3)
    decision = alignment.decision(2)
    assert decision is not None and decision.outcome is None
    changed = deepcopy(rows)
    changed[3]['decision_id'] = 999
    wrong = SourceAlignment(changed)
    wrong.reset(1)
    assert not wrong.acknowledged(3)


def test_unbound_abandoned_suffix_can_resume_only_at_its_owned_reload():
    rows = source(room(), dict(t='outcome'), dict(t='header', act=1, floor=3), room())
    rows[0].update(starting_max_hp=70, starting_relics=[], s=0)
    rows[4]['s'] = 4
    executor = SimpleNamespace(start={"replay_reconstruction": True}, failed=False, client=SimpleNamespace(current={}))
    compiler = SourceCompiler(rows, executor, Budget())
    compiler.at = dict(index=3, sequence=3, attempt=0)
    failure = BindingError('unbound reward in abandoned attempt')
    assert compiler.abandoned_resume(failure) is None  # No native save captured yet.
    compiler.bookmarks[2] = dict(name='entrance')
    assert compiler.abandoned_resume(failure) == 4
    assert compiler.discarded_attempts[0]['reason'] == str(failure)
    assert compiler.abandoned_resume(ValueError('illegal native action')) is None
    assert compiler.abandoned_resume(CompilationError('invalid candidate indices: play')) is None
    assert compiler.abandoned_resume(BudgetExceeded('budget exhausted')) is None
    executor.failed = True
    assert compiler.abandoned_resume(failure) is None
    executor.failed_load = False
    compiler.recovery = False
    assert compiler.abandoned_resume(failure) is None
    compiler.recovery = True
    compiler.at['index'] = 4
    assert compiler.abandoned_resume(failure) is None
    compiler.at['index'] = 5
    assert compiler.abandoned_resume(failure) is None  # Retained branch has no next reload.


@pytest.mark.parametrize('reject_restore', [False, True])
def test_restore_removes_only_choices_after_its_saved_prefix(reject_restore):
    from autospire.replay_next.candidates import ChoiceRequired
    rows = source(room(), dict(t='outcome'), dict(t='header', act=1, floor=3), room())
    for index, row in enumerate(rows):
        row['s'] = index
    rows[0].update(starting_max_hp=70, starting_relics=[])
    executor = SimpleNamespace(parent=None, frame={'decision': 'event_choice'},
                               execute=lambda _: None, result=lambda: {})
    compiler = SourceCompiler(rows, executor, Budget())
    point = compiler.source_recovery.intents[4].require_point()
    native_room = compiler.source_recovery.room(point)
    executor.frame['replay_evidence'] = dict(checkpoint_epoch=1, reconstruction_checkpoint=dict(
        stage='pre_room', epoch=1, entry_act=native_room['act'],
        entry_act_floor=native_room['floor'], coord=native_room['coord']))
    prior = ChoiceRequired('before', 1, [0, 1])
    discarded = ChoiceRequired('discarded', 3, [0, 1])
    compiler.choices = [prior]
    compiler.at = dict(index=2, sequence=2, attempt=0)
    compiler.capture(point)
    compiler.choices.append(discarded)
    if reject_restore:
        def reject(_):
            raise ValueError('load failed')
        executor.execute = reject
        with pytest.raises(ValueError, match='load failed'):
            compiler.restore(4, rows[4])
        assert compiler.choices == [prior, discarded]
    else:
        compiler.restore(4, rows[4])
        assert compiler.choices == [prior]


@pytest.mark.parametrize('saved_relics,mode', [(['LOOMING_FRUIT'], 'event'), ([], 'room')])
def test_ancient_reward_saved_before_missing_proceed(saved_relics, mode):
    ancient = room(id='NONUPEIPE', point_type='ancient')
    offer = dict(t='decision', decision_id=1, decision_type='event', event_id='NONUPEIPE',
                 options=[dict(option_index=2, option_id='fruit', grants_relic='LOOMING_FRUIT')])
    chosen = dict(t='outcome', decision_id=1, decision_type='event', outcome='chosen',
                  option_index=2, option_id='fruit')
    logs = source(offer, ancient, chosen, dict(t='end'),
                  dict(t='header', act=1, floor=3, starting_relics=saved_relics),
                  dict(t='resume'), ancient,
                  dict(t='event_proceed', act=1, floor=3, event_id='NONUPEIPE'))
    plan = SourceRecovery(logs)
    point = plan.intents[6].require_point()
    assert point.mode == mode
    assert point.index == (4 if mode == 'event' else 3)
