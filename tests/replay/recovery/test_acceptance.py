"""Search and recovery share proof preservation; EOF does not promote recording proof."""

from copy import deepcopy

import pytest

from autospire.replay.recovery.acceptance import (
    assess_candidate,
    bind_recording_completion,
    execution_complete,
)
from autospire.replay.recovery.recovery_session import select_execution
from tests.replay.recovery.test_projection import opening


def label():
    return {'sequence': 27, 'observation': opening(), 'action': ['end_turn']}


def test_failed_retry_still_checks_validated_prefix():
    sample = label()
    changed = deepcopy(sample)
    changed['observation']['autospire']['state']['player']['gold'] += 1
    assessment = assess_candidate(({'completed_combats': 1}, [sample]),
                                  ({'success': False, 'completed_combats': 1}, [changed]),
                                  ascension=10)
    assert assessment.preservation_error == 'validated prefix differs'
    assert not assessment.complete


def test_eof_is_search_complete_but_not_a_stronger_recording_proof():
    previous = ({'success': False}, [])
    candidate = ({'source_complete': True}, [])
    assessment = assess_candidate(previous, candidate, ascension=0)
    assert assessment.complete and not assessment.improves
    assert not bind_recording_completion(candidate, [{'t': 'end', 's': 1}])[0]['recording_complete']
    protected = assess_candidate(({'recording_complete': True}, []), candidate, ascension=0)
    assert protected.preservation_error == 'validated result regressed'
    result, _ = select_execution(previous, candidate, ascension=0)
    assert not result.get('source_complete')


@pytest.mark.parametrize('marker', ['restart_error', 'input_search_incomplete',
                                  'input_search_budget_exhausted'])
def test_aborted_false_success_cannot_be_promoted_even_with_more_samples(marker):
    sample = label()
    previous = ({'completed_combats': 0}, [])
    candidate = ({'success': True, 'completed_combats': 1, marker: 'incomplete'}, [sample])
    assessment = assess_candidate(previous, candidate, ascension=10)
    assert not assessment.complete and not assessment.improves
    assert not execution_complete(candidate[0])
    assert not bind_recording_completion(candidate, [{'t': 'end', 's': 1}])[0]['recording_complete']
    result, samples = select_execution(previous, candidate, ascension=10)
    assert samples is previous[1] and not result.get('success')


def test_source_contradiction_can_extend_verified_partial_prefix():
    sample = label()
    previous = ({'success': False, 'completed_combats': 0}, [])
    candidate = ({'success': False, 'completed_combats': 1, 'error': 'source disagrees'}, [sample])
    assessment = assess_candidate(previous, candidate, ascension=10)
    assert not assessment.complete and assessment.improves and not assessment.preservation_error
    result, samples = select_execution(previous, candidate, ascension=10)
    assert samples is candidate[1] and result['recovery_strategy']['selected'] == 'native_checkpoint'


def test_unsupported_later_restart_can_extend_verified_partial_prefix():
    sample = label()
    previous = ({'success': False, 'completed_combats': 0}, [])
    candidate = ({'success': False, 'completed_combats': 1,
                  'restart_error': 'later restart unsupported'}, [sample])
    assessment = assess_candidate(previous, candidate, ascension=10)
    assert not assessment.complete and assessment.improves and not assessment.preservation_error
    result, samples = select_execution(previous, candidate, ascension=10)
    assert samples is candidate[1]
    assert result['recovery_strategy']['selected'] == 'native_checkpoint'
    assert not result['success'] and result['restart_error'] == 'later restart unsupported'


@pytest.mark.parametrize('marker', ['input_search_incomplete', 'input_search_budget_exhausted'])
def test_later_execution_interrupt_keeps_longer_committed_prefix(marker):
    sample = label()
    previous = ({'success': False, 'completed_combats': 0}, [])
    candidate = ({'success': False, 'completed_combats': 1, marker: 'later failure'}, [sample])
    assessment = assess_candidate(previous, candidate, ascension=10)
    assert assessment.improves and not assessment.complete
    assert assessment.preservation_error is None
    result, samples = select_execution(previous, candidate, ascension=10)
    assert samples is candidate[1] and result['completed_combats'] == 1
    assert result['recovery_strategy']['selected'] == 'native_checkpoint'
    assert not result['success'] and not execution_complete(result)


def test_completed_victory_cannot_be_replaced_by_another_terminal_outcome():
    previous = ({'success': True, 'victory': True}, [])
    candidate = ({'success': True, 'victory': False, 'completed_combats': 1}, [])
    assert assess_candidate(previous, candidate, ascension=0).preservation_error
    result, _ = select_execution(previous, candidate, ascension=0)
    assert result['victory'] is True


def test_checked_exit_must_match_whole_source_for_recording_completion():
    sample = label()
    result = {'error': 'not terminal', 'last_sequence': 30,
              'recording_end': {'origin': 'checked_recording_exit_v1', 'sequence': 30}}
    end = {'t': 'end', 's': 30, 'terminal_reason': 'left_run',
           'capture_status': 'complete', 'is_game_over': False}
    assert bind_recording_completion((result, [sample]), [end])[0]['recording_complete']
    assert not bind_recording_completion((result, [sample]), [end | {'s': 31}])[0][
        'recording_complete']


@pytest.mark.parametrize('change,field', [
    ('resume', 'replay_resume_sequence'), ('model', 'observation.entities'),
    ('action', 'action'), ('scope', 'sample_scope'), ('missing', 'sequence'),
])
def test_prefix_mismatch_identifies_first_source_sample_and_field(change, field):
    sample = label()
    later = {**deepcopy(sample), 'sequence': 30}
    changed = deepcopy(later)
    if change == 'resume':
        changed['replay_resume_sequence'] = 9
    elif change == 'model':
        changed['observation']['autospire']['state']['player']['gold'] += 1
    elif change == 'action':
        changed['action'] = next(a['tokens'] for a in
                                 changed['observation']['autospire']['legal_actions']
                                 if a['tokens'][0] == 'play_card')
    elif change == 'scope':
        changed['sample_scope'] = 'noncombat'
    else:
        changed['sequence'] = 31
    assessment = assess_candidate(({}, [sample, later]), ({}, [sample, changed]), ascension=10)
    assert assessment.preservation_error == 'validated prefix differs'
    assert assessment.prefix_difference == {'sequence': 30, 'occurrence': 0, 'field': field}
