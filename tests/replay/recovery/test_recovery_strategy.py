"""Unified recovery preserves one complete, independently validated execution."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

import autospire.replay.execution.recovery_source as execution_recovery_source
import autospire.replay.execution.restart_planning as execution_restart_planning
import autospire.replay.execution.reward_recovery as execution_reward_recovery
import autospire.replay.execution.segment as execution_segment
import autospire.replay.recovery.projection as projection
from autospire.replay.recovery.recovery_session import bind_recording_completion, select_execution


def execution(sequences, *, success=False, victory=False, combats=1):
    return ({'samples': len(sequences), 'success': success, 'victory': victory,
             'completed_combats': combats, 'actions': ['owned-history']},
            [{'sequence': seq, 'value': str(seq), 'replay_resume_sequence': 5} for seq in sequences])


@pytest.fixture(autouse=True)
def model_projection(monkeypatch):
    monkeypatch.setattr(projection, 'sample_projection', lambda samples, **kw:
                        json.dumps([s['value'] for s in samples]))


@pytest.mark.parametrize('fault', ['missing', 'changed', 'resume', 'scope', 'duplicate', 'fewer_combats', 'terminal'])
def test_candidate_cannot_replace_validated_samples_or_terminal(fault):
    old = execution([10, 10, 20])
    new = execution([10, 10, 20, 30], combats=2)
    if fault == 'missing':
        new[1][2]['sequence'] = 21
    elif fault == 'changed':
        new[1][0]['value'] = 'different-model-or-action'
    elif fault == 'resume':
        new[1][0]['replay_resume_sequence'] = 8
    elif fault == 'scope':
        new[1][0]['sample_scope'] = 'noncombat'
    elif fault == 'duplicate':
        new[1][1]['sequence'] = 11
    elif fault == 'fewer_combats':
        new[0]['completed_combats'] = 0
    else:
        old[0].update(success=True, victory=True)
        new[0].update(success=True, victory=False)
    original = deepcopy(old)
    result, samples = select_execution(old, new, ascension=0)
    assert result['recovery_strategy']['selected'] == 'reconstruction'
    assert samples is old[1] and result['actions'] is old[0]['actions']
    assert old == original


def test_matching_extension_returns_native_whole_result_and_never_splices():
    old = execution([10, 10, 20])
    new = execution([10, 10, 20, 30], success=True, victory=True, combats=2)
    result, samples = select_execution(old, new, ascension=0)
    assert result['recovery_strategy']['selected'] == 'native_checkpoint'
    assert samples is new[1] and result['actions'] is new[0]['actions']
    assert result['recovery_strategy']['samples_spliced'] is False


def test_candidate_cannot_reorder_validated_parent_and_child_inputs():
    old = execution([30, 20])
    new = execution([20, 30, 40], combats=2)
    result, samples = select_execution(old, new, ascension=0)
    assert samples is old[1]
    assert result['recovery_strategy']['reason'] == 'native_prefix_differs'


@pytest.mark.parametrize('candidate', [None, execution([]), execution([10])])
def test_failed_or_unneeded_native_keeps_original(candidate):
    old = execution([10, 20])
    result, samples = select_execution(old, candidate, ascension=0)
    assert samples is old[1]
    assert result['recovery_strategy']['selected'] == 'reconstruction'


@pytest.mark.parametrize('kind', ['event', 'merchant', 'restsite', 'combat'])
@pytest.mark.parametrize('terminal', [False, True])
def test_unified_entry_reuses_ordinary_planner_and_executor(monkeypatch, kind, terminal):
    import autospire.replay.execution.converter as converter
    logs = [{'s': 0, 't': 'header', 'ascension': 0}, {'s': 1, 't': 'room', 'kind': kind},
            {'s': 2, 't': 'remap', 'in_process': True}]
    calls = []
    def plan(rows):
        calls.append('ordinary_plan')
        return [], rows, [], type('Identity', (), {'schedule': []})()
    def segment(*args, **kw):
        calls.append('ordinary_execute')
        return execution([10, 20], success=terminal)
    def native(*args, **kw):
        calls.append('native_execute')
        return execution([])
    monkeypatch.setattr(execution_recovery_source, 'admit_replay', lambda *a, **kw: SimpleNamespace(reason=None))
    monkeypatch.setattr(execution_restart_planning, '_replay_restart_plan', plan)
    monkeypatch.setattr(execution_segment, '_convert_segment', segment)
    monkeypatch.setattr(execution_reward_recovery, 'convert_reward_checkpoint_replay', native)
    result, samples = converter.convert(logs, Path('unused'), recovery_raw=json.dumps(logs[0]).encode() + b'\n' + b'\n'.join(json.dumps(r).encode() for r in logs[1:]))
    assert calls == ['ordinary_plan', 'ordinary_execute'] + ([] if terminal else ['native_execute'])
    assert len(samples) == 2 and result['recovery_strategy']['selected'] == 'reconstruction'


def test_uncomparable_candidate_keeps_validated_ordinary(monkeypatch):
    def invalid(*args, **kwargs):
        raise ValueError('malformed candidate observation')
    monkeypatch.setattr(projection, 'sample_projection', invalid)
    old = execution([10])
    result, samples = select_execution(old, execution([10, 20]), ascension=0)
    assert samples is old[1]
    assert result['recovery_strategy']['reason'].startswith('native_prefix_not_comparable')


@pytest.mark.parametrize('fault', ['raw', 'admission'])
def test_source_rejected_before_either_execution(monkeypatch, fault):
    import autospire.replay.execution.converter as converter
    logs = [{'s': 0, 't': 'header', 'ascension': 0}]
    monkeypatch.setattr(execution_recovery_source, 'admit_replay', lambda *a, **kw: SimpleNamespace(reason='declared_gameplay_mod'))
    monkeypatch.setattr(execution_restart_planning, '_replay_restart_plan', lambda *a: pytest.fail('engine planning before admission'))
    monkeypatch.setattr(execution_reward_recovery, 'convert_reward_checkpoint_replay', lambda *a, **kw: pytest.fail('native before admission'))
    raw = b'{}' if fault == 'raw' else json.dumps(logs[0]).encode()
    result, samples = converter.convert(logs, Path('unused'), recovery_raw=raw)
    assert samples == [] and not result['success']
    assert ('raw source rows changed' if fault == 'raw' else 'declared_gameplay_mod') in result['error']


@pytest.mark.parametrize('limit,resumes', [(1, 1), (1, 2), (8, 2)])
def test_unified_entry_attempts_only_one_session_with_shared_budget(monkeypatch, limit, resumes):
    import autospire.replay.execution.converter as converter
    logs = [{'s': 0, 't': 'header', 'ascension': 0}, {'s': 1, 't': 'room', 'kind': 'combat'}]
    logs.extend({'s': i + 2, 't': 'resume'} for i in range(resumes))
    raw = b'\n'.join(json.dumps(row).encode() for row in logs)
    calls, persisted = [], []
    monkeypatch.setattr(execution_recovery_source, 'admit_replay', lambda *a, **kw: SimpleNamespace(reason=None))
    monkeypatch.setattr(execution_restart_planning, '_replay_restart_plan', lambda rows:
                        ([], rows, [], SimpleNamespace(schedule=[])))
    monkeypatch.setattr(execution_segment, '_convert_segment', lambda *a, **kw: execution([10]))
    def native(*args, **kwargs):
        calls.append(kwargs)
        assert args[:2] == (raw, logs)
        return execution([])
    monkeypatch.setattr(execution_reward_recovery, 'convert_reward_checkpoint_replay', native)
    result, samples = converter.convert(logs, Path('unused'), recovery_raw=raw,
        reload_limit=limit, recovery_baseline_sink=persisted.append)
    assert len(calls) == 1 and calls[0]['reload_limit'] == limit
    assert result['recovery_strategy']['selected'] == 'reconstruction'
    assert len(samples) == 1 and len(persisted) == 1
    assert persisted[0][1] == samples


def test_default_entry_only_reconstructs(monkeypatch):
    import autospire.replay.execution.converter as converter
    import autospire.replay.execution.reconstruction as reconstruction
    expected = execution([10])
    monkeypatch.setattr(reconstruction, 'reconstruct', lambda *a, **kw: expected)
    monkeypatch.setattr(execution_reward_recovery, 'convert_reward_checkpoint_replay',
                        lambda *a, **kw: pytest.fail('default must only reconstruct'))
    assert converter.convert([{'t': 'header', 's': 0}], Path('unused')) is expected


@pytest.mark.parametrize('fault', [None, 'restart', 'earlier_end', 'empty'])
def test_full_recording_is_a_source_bound_strategy_improvement(fault):
    logs = [dict(t='end', s=11, terminal_reason='left_run', capture_status='complete', is_game_over=False)]
    old = execution([10])
    new = execution([10])
    new[0].update(error='not terminal', last_sequence=11,
                  recording_end=dict(sequence=11, decision='map_select', origin='checked_recording_exit_v1'))
    if fault == 'restart':
        new[0]['restart_error'] = 'room identity changed'
    elif fault == 'earlier_end':
        logs[-1]['s'] = 12
    elif fault == 'empty':
        new[1].clear()
    new = bind_recording_completion(new, logs)
    result, _ = select_execution(old, new, ascension=0)
    assert (result['recovery_strategy']['selected'] == 'native_checkpoint') is (fault is None)
    if fault is None:
        assert result['recording_complete'] and not result['success']
        # A longer partial prefix may not replace a fully checked recording.
        protected, _ = select_execution(new, execution([10, 12]), ascension=0)
        assert protected['recording_complete']


@pytest.mark.parametrize('completion', ['source_complete', 'recording_end'])
def test_complete_recording_path_does_not_start_another_recovery_strategy(monkeypatch, completion):
    from autospire.replay.execution import recovery_selection

    logs = [{'t': 'header', 's': 0, 'ascension': 0}, {'t': 'resume', 's': 1},
            {'t': 'end', 's': 2}]
    ordinary = ({'success': False, completion: True}, [])
    monkeypatch.setattr(recovery_selection.recovery_source, 'validate_recovery_source',
                        lambda *a, **kw: logs)
    monkeypatch.setattr(recovery_selection.reconstruction, 'reconstruct', lambda *a, **kw: ordinary)
    monkeypatch.setattr(recovery_selection.reward_recovery, 'convert_reward_checkpoint_replay',
                        lambda *a, **kw: pytest.fail('already validated through source end'))
    result, samples = recovery_selection.convert_recovery_session(
        logs, Path('unused'), unlock_profile='all', include_noncombat=True,
        recovery_raw=b'', allow_unknown_environment=False, listed_build=None,
        reload_limit=8, recovery_baseline_sink=None,
    )
    assert result[completion] and samples == []
