"""Unified recovery preserves one complete, independently validated execution."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

import autospire.replay.execution.combat_recovery as execution_combat_recovery
import autospire.replay.execution.recovery_source as execution_recovery_source
import autospire.replay.execution.restart_planning as execution_restart_planning
import autospire.replay.execution.reward_recovery as execution_reward_recovery
import autospire.replay.execution.segment as execution_segment
import autospire.replay.recovery.checkpoint_execution as projection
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
    result, samples = converter.convert(logs, Path('unused'), reward_checkpoint_raw=json.dumps(logs[0]).encode() + b'\n' + b'\n'.join(json.dumps(r).encode() for r in logs[1:]),
                                        recovery_session=True)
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
    result, samples = converter.convert(logs, Path('unused'), reward_checkpoint_raw=raw, recovery_session=True)
    assert samples == [] and not result['success']
    assert ('raw source rows changed' if fault == 'raw' else 'declared_gameplay_mod') in result['error']


def test_legacy_native_result_remains_whole_when_later_strategy_is_shorter():
    old = execution([10])
    legacy = execution([10, 20], combats=2)
    best = select_execution(old, legacy, ascension=0, candidate_strategy='legacy_in_process')
    final, samples = select_execution(best, execution([10]), ascension=0)
    assert final['recovery_strategy']['selected'] == 'legacy_in_process'
    assert samples is legacy[1]
    assert [row['strategy'] for row in final['recovery_strategy']['attempts']] == [
        'reconstruction', 'legacy_in_process', 'native_checkpoint']


@pytest.mark.parametrize('candidate_success,limit,resumes', [(True, 1, 1), (False, 1, 1), (True, 1, 2)])
def test_unified_entry_reuses_interrupted_combat_executor_with_independent_budget(
        monkeypatch, candidate_success, limit, resumes):
    import autospire.replay.execution.converter as converter
    logs = [{'s': 0, 't': 'header', 'ascension': 0}, {'s': 1, 't': 'room', 'kind': 'combat'}]
    logs.extend({'s': i + 2, 't': 'resume'} for i in range(resumes))
    raw = b'\n'.join(json.dumps(row).encode() for row in logs)
    calls, persisted = [], []
    monkeypatch.setattr(execution_recovery_source, 'admit_replay', lambda *a, **kw: SimpleNamespace(reason=None))
    monkeypatch.setattr(execution_restart_planning, '_replay_restart_plan', lambda rows:
                        ([], rows, [], SimpleNamespace(schedule=[])))
    monkeypatch.setattr(execution_segment, '_convert_segment', lambda *a, **kw: execution([10]))
    def combat(*args, **kwargs):
        calls.append('combat')
        assert args[0] == raw and args[1] == logs
        return execution([10, 20], success=candidate_success, combats=2)
    def native(*args, **kwargs):
        calls.append('native')
        assert kwargs['checkpoint_reload_limit'] == limit
        return execution([])
    monkeypatch.setattr(execution_combat_recovery, 'convert_checkpoint_replay', combat)
    monkeypatch.setattr(execution_reward_recovery, 'convert_reward_checkpoint_replay', native)
    result, samples = converter.convert(logs, Path('unused'), reward_checkpoint_raw=raw,
        recovery_session=True, checkpoint_reload_limit=limit, recovery_baseline_sink=persisted.append)
    attempted = resumes <= limit
    assert calls == (['combat'] if attempted else []) + ([] if attempted and candidate_success else ['native'])
    assert result['recovery_strategy']['selected'] == ('legacy_combat_checkpoint' if attempted else 'reconstruction')
    assert len(samples) == (2 if attempted else 1)
    assert len(persisted) == (2 if attempted else 1)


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
