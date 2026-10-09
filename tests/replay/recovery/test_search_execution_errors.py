"""Native outer catches and strategy wrappers preserve incomplete execution types."""

import json
from pathlib import Path

import pytest

from autospire.game.engine import EngineError
from autospire.game.wire import ProtocolError
from autospire.replay.execution import reward_recovery
from autospire.replay.recovery.input_search import (
    InputAmbiguity,
    SearchBudget,
    mark_execution_error,
    resolve_input,
    run_search,
)


@pytest.mark.parametrize('failure', [EngineError('timeout'), ProtocolError('wire'),
                                   OSError('missing engine'), RuntimeError('bug'),
                                   KeyError('missing field'), TypeError('unexpected shape'),
                                   IndexError('unexpected position')])
def test_native_outer_error_is_not_candidate_contradiction(monkeypatch, failure):
    rows = [{'t': 'header', 's': 0, 'ascension': 0}]
    raw = json.dumps(rows[0]).encode()
    monkeypatch.setattr(reward_recovery.recovery_source, 'validate_recovery_source',
                        lambda *a, **kw: rows)
    monkeypatch.setattr(reward_recovery.artifacts, 'engine_fingerprint',
                        lambda engine: {'sts2.dll': 'fixture'})

    def fail_segment(*args, **kwargs):
        raise failure

    monkeypatch.setattr(reward_recovery.segment_execution, '_convert_segment', fail_segment)
    result, samples = reward_recovery.convert_reward_checkpoint_replay(raw, rows, Path('unused'))
    assert result['input_search_incomplete']['type'] == type(failure).__name__
    assert samples == [] and not result['success']


def test_context_preserves_error_even_when_wrapper_drops_result_marker():
    def factory():
        try:
            choice = resolve_input('site', [0, 1], key=lambda value: value, message='ambiguous')
        except InputAmbiguity as request:
            return {'input_ambiguity': request.as_dict()}, []
        if choice == 0:
            try:
                raise EngineError('timeout')
            except EngineError as error:
                mark_execution_error(error)
                return {'success': False, 'error': str(error)}, []
        return {'success': True}, []

    result, samples = run_search(factory, SearchBudget(), 'native')
    assert result['input_search']['status'] == 'execution_error'
    assert result['input_search']['execution_error']['type'] == 'EngineError'
    assert samples == []


def test_plain_source_constraint_remains_prunable_and_baseline_error_has_typed_marker(monkeypatch):
    assert mark_execution_error(ValueError('source disagrees')) is None
    assert mark_execution_error(json.JSONDecodeError('native json', '', 0))['type'] == 'JSONDecodeError'
    rows = [{'t': 'header', 's': 0}]
    monkeypatch.setattr(reward_recovery.recovery_source, 'validate_recovery_source',
                        lambda *a, **kw: (_ for _ in ()).throw(OSError('raw unavailable')))
    result, _ = reward_recovery.convert_reward_checkpoint_replay(b'', rows, Path('unused'))
    assert result['input_search_incomplete']['type'] == 'OSError'
