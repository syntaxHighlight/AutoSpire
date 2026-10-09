"""Missing terminal inputs require exact native effects, never a relaxed result gate."""

from copy import deepcopy

import pytest

from autospire.replay.execution.combat import CombatExecution
from autospire.replay.validation.statistics import stop_category
from tests.replay.execution.test_combat_inputs import at, run_for


def terminal_run():
    rows = [{'t': 'header', 's': 0},
            {'t': 'orb_passive', 's': 1, 'id': 'LIGHTNING_ORB', 'val': 3},
            {'t': 'hit', 's': 2, 'src': 'player', 'dst': 'TARGET', 'dst_cid': 1,
             'dmg': 3, 'blocked': 0, 'killed': True},
            {'t': 'death', 's': 3, 'tgt': 'TARGET', 'tgt_cid': 1,
             'killed_by': 'LIGHTNING_ORB', 'removal_prevented': False},
            {'t': 'combat_end', 's': 4, 'result': 'victory', 'rounds': 1}]
    for row in rows[1:]:
        row.update(act=1, floor=1)
    run, scheduler, submissions, _ = run_for(rows)
    run.recorder_version = 7
    run.current_room = {'act': 1, 'floor': 1}
    run.em = {1: 'enemy'}
    run.state.update(player={'hp': 10, 'max_hp': 20}, autospire={
        'orbs': [{'position': 0, 'kind': 'ORB.LIGHTNING_ORB', 'passive': 3}]})
    evidence = run.state['replay_evidence']
    evidence.update(creature_history_version=3, creature_events=[],
                    creature_combat_ref='combat', energy_player_ref='player')
    native = {'event': 'hit', 'cursor': 0, 'round': 1, 'side': 'player',
              'act': 1, 'floor': 1, 'player_ref': 'player',
              'actor_ref': 'player', 'actor_is_player': True, 'actor_kind': 'CHARACTER.DEFECT',
              'target_ref': 'enemy', 'target_is_player': False, 'target_kind': 'MONSTER.TARGET',
              'receiver_ref': 'enemy', 'unblocked_damage': 3, 'blocked_damage': 0,
              'was_target_killed': True, 'card_kind': None}

    def submit(run, prefix, *, source_input, **options):
        ordinal = scheduler.order.mark_submitted(source_input, at_index=run.index)
        submissions.append((source_input.source_index, ordinal, prefix, options['action_origin']))
        run.state['decision'] = 'reward_screen'
        evidence['creature_events'].append(deepcopy(native))

    run.inputs.act = submit
    return run, scheduler, submissions, native


def test_terminal_passives_submit_once_and_finish_only_at_combat_end():
    run, scheduler, submissions, _ = terminal_run()
    assert scheduler._submit_terminal_orbs(run)
    assert submissions == [(1, 0, ('end_turn',), 'inferred_terminal_orb_passives')]
    scheduler.after_source(run)
    assert scheduler.active and not scheduler.order.audit()[0]['source_consumed']
    at(run, 2)
    scheduler.submit_due(run)
    assert len(submissions) == 1
    at(run, 4)
    scheduler.after_source(run)
    assert scheduler.order.audit()[0]['effects_complete']


def test_equal_passive_hit_from_an_earlier_round_does_not_block_new_input():
    run, scheduler, submissions, native = terminal_run()
    run.state['replay_evidence']['creature_events'] = [native | {'round': 0}]
    # The fake native appends through its captured evidence dictionary.
    assert scheduler._submit_terminal_orbs(run)
    assert len(submissions) == 1


@pytest.mark.parametrize('fault', ['explicit_input', 'epoch', 'selection', 'already_won',
                                 'prior_native_effect', 'unread_play', 'wrong_orb', 'missing_domain'])
def test_unproved_cause_cannot_authorize_terminal_input(fault):
    run, scheduler, submissions, native = terminal_run()
    if fault == 'explicit_input':
        scheduler.logs[2]['t'] = 'end_turn'
    elif fault == 'epoch':
        scheduler.order._scopes[2] = ('other', None, None, None)
    elif fault == 'selection':
        run.state['decision'] = 'card_select'
    elif fault == 'already_won':
        run.state['decision'] = 'reward_screen'
    elif fault == 'prior_native_effect':
        run.state['replay_evidence']['creature_events'] = [native]
    elif fault == 'unread_play':
        run.state['replay_evidence']['played_cards'] = ['unconsumed']
    elif fault == 'missing_domain':
        run.state['replay_evidence'].pop('creature_combat_ref')
    else:
        run.state['autospire']['orbs'][0]['passive'] = 5
    assert not scheduler._submit_terminal_orbs(run)
    assert not submissions


@pytest.mark.parametrize('fault', ['extra', 'damage', 'target', 'domain', 'phase', 'hp'])
def test_actual_terminal_submission_rejects_unmatched_native_effects(fault):
    run, scheduler, _, native = terminal_run()
    original = run.inputs.act

    def submit(*args, **kwargs):
        original(*args, **kwargs)
        if fault == 'extra':
            run.state['replay_evidence']['creature_events'].append(deepcopy(native))
        elif fault == 'damage':
            run.state['replay_evidence']['creature_events'][-1]['unblocked_damage'] = 4
        elif fault == 'target':
            run.state['replay_evidence']['creature_events'][-1]['target_ref'] = 'other'
        elif fault == 'domain':
            run.state['replay_evidence']['creature_combat_ref'] = 'other'
        elif fault == 'phase':
            run.state['decision'] = 'combat_play'
        else:
            run.state['player']['hp'] += 1

    run.inputs.act = submit
    with pytest.raises(ValueError):
        scheduler._submit_terminal_orbs(run)


def test_alive_run_manager_teardown_is_classified_without_committing_combat():
    run, _, _, _ = terminal_run()
    run.logs[-2] = {'t': 'death', 's': 3, 'tgt': 'player',
                    'killed_by': 'RUN_MANAGER', 'removal_prevented': False}
    run.logs[-1]['result'] = 'loss'
    run.logs.append({'t': 'end', 's': 5, 'terminal_reason': 'left_run',
                     'capture_status': 'complete', 'is_game_over': False, 'hp': 10, 'max_hp': 20})
    at(run, 4)
    run.check_v6_history = lambda **kwargs: None
    run.resources.unresolved_turn_energy = False
    run.combat_finished = False
    with pytest.raises(ValueError, match='incomplete combat recording exit'):
        CombatExecution.apply_combat_end(run)
    assert not run.combat_finished
    assert stop_category({'error': 'incomplete combat recording exit'}) == 'nonterminal_recording'


@pytest.mark.parametrize('fault', ['true_game_over', 'dead', 'hp_mismatch', 'not_left_run',
                                 'other_death', 'prevented_death', 'later_source'])
def test_teardown_classification_does_not_accept_a_real_or_unproved_loss(fault):
    run, _, _, _ = terminal_run()
    run.logs[-2] = {'t': 'death', 's': 3, 'tgt': 'player',
                    'killed_by': 'RUN_MANAGER', 'removal_prevented': False}
    run.logs[-1]['result'] = 'loss'
    end = {'t': 'end', 's': 5, 'terminal_reason': 'left_run',
           'capture_status': 'complete', 'is_game_over': False, 'hp': 10, 'max_hp': 20}
    run.logs.append(end)
    if fault == 'true_game_over':
        end['is_game_over'] = True
    elif fault == 'dead':
        end['hp'] = 0
    elif fault == 'hp_mismatch':
        end['hp'] = 9
    elif fault == 'not_left_run':
        end['terminal_reason'] = 'death'
    elif fault == 'other_death':
        run.logs[-3]['killed_by'] = 'attack'
    elif fault == 'prevented_death':
        run.logs[-3]['removal_prevented'] = True
    else:
        run.logs.append({'t': 'header', 's': 6})
    at(run, 4)
    run.check_v6_history = lambda **kwargs: None
    run.resources.unresolved_turn_energy = False
    run.combat_finished = False
    with pytest.raises(ValueError, match='combat result mismatch'):
        CombatExecution.apply_combat_end(run)
    assert not run.combat_finished
