"""Search sees the same proven restart scope at every reconstruction exit."""

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from autospire.replay.execution import reconstruction
from autospire.replay.recovery.input_search import (
    InputAmbiguity,
    SearchBudget,
    resolve_input,
    run_search,
)
from tests.replay.recovery.test_projection import opening


@pytest.mark.parametrize('first_branch_fails', [False, True])
def test_search_preserves_restart_scope_when_abandoned_branch_stops_early(monkeypatch,
                                                                       first_branch_fails):
    first, second, canonical = ['first'], ['second'], ['canonical']
    branches = [(first, dict(resume_sequence=9, discard_from_sequence=5, exit_sequence=8)),
                (second, dict(resume_sequence=21, discard_from_sequence=18, exit_sequence=20))]
    identity = SimpleNamespace(schedule=[])
    monkeypatch.setattr(reconstruction.restart_planning, '_replay_restart_plan',
                        lambda logs: (branches, canonical, [identity, identity], identity))
    sample = dict(sequence=15, observation=opening(), action=['end_turn'])
    executions = []

    def segment(logs, engine):
        result = dict(success=False, actions=[], completed_combats=1)
        if logs is first:
            return {**result, 'last_sequence': 8 if not first_branch_fails else 7,
                    'error': 'not terminal'}, []
        samples = [deepcopy(sample)]
        if logs is second:
            try:
                choice = resolve_input('potion', [0, 1], key=lambda x: x, message='ambiguous')
            except InputAmbiguity as error:
                return {**result, 'last_sequence': 18, 'error': str(error),
                        'input_ambiguity': error.as_dict()}, samples
            return {**result, 'last_sequence': 20 if choice == 0 else 19,
                    'error': 'not terminal' if choice == 0 else 'source contradiction'}, samples
        return {**result, 'success': True, 'last_sequence': 30}, samples

    monkeypatch.setattr(reconstruction.segment_execution, '_convert_segment', segment)

    def factory():
        execution = reconstruction.reconstruct([], Path('unused'))
        executions.append(execution)
        return execution

    result, samples = run_search(factory, SearchBudget(8), 'reconstruction', ascension=10)
    if first_branch_fails:
        assert 'input_search' not in result
        assert 'restarts' not in result
        assert samples == []
        return
    assert result['input_search']['status'] == 'feasible'
    assert len(executions) == 2
    for summary, labels in executions:
        assert labels[0]['replay_resume_sequence'] == 9
        assert summary['restarts'][0]['resume_sequence'] == 9
    assert len(executions[0][0]['restarts']) == 1
    assert len(result['restarts']) == 2
