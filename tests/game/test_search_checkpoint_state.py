"""A real native entrance and Python prefix resume as one paired snapshot."""

import os
from pathlib import Path

import pytest

from autospire.replay_next.budget import Budget
from autospire.replay_next.compilation.session import SourceCompiler
from autospire.replay_next.execution import Executor
from autospire.replay_next.search_state import BranchState
from autospire.replay_next.verification import digest


@pytest.mark.integration
@pytest.mark.parametrize('wire_profile', ['full', 'compact_v1'])
def test_native_resume_keeps_the_full_python_prefix_and_transcript(wire_profile: str) -> None:
    configured = os.environ.get('AUTOSPIRE_ENGINE')
    if not configured:
        pytest.skip('requires pinned native engine')
    engine = Path(configured)
    start = dict(cmd='start_run', character='Ironclad', seed='XLWMFZGUB1P7', ascension=8,
                 first_act='UNDERDOCKS', unlock_profile='all', replay_checkpoints=True,
                 replay_evidence=True, replay_reconstruction=True, replay_reward_checkpoints=False)
    logs = [dict(t='header', s=0, act=1, floor=0), dict(t='act', s=1, act=1, floor=0)]
    budget = Budget()
    source = SourceCompiler(logs, Executor(engine, start, retain_observations=False,
                                          replay_wire_profile=wire_profile), budget,
                            cache_adjacent=True)
    action = dict(op='action', action='play_card', args={'card_index': 2})
    identity = digest(dict(source=logs, start=start, fixture='paired-search-state-v1'))
    try:
        source.emit(dict(op='action', action='choose_option', args={'option_index': 2}))
        source.emit(dict(op='action', action='select_map_node', args={'col': 5, 'row': 1}))
        source.commit_prefix()
        state = BranchState.capture(source, 2, identity=identity)
        prefix = source.transcript.digest
        captured = source.executor.capture_search_checkpoint(source_sha256=digest(logs),
            prefix_sha256=prefix, execution_identity=identity)
        assert captured['supported'] is True
        source.emit(action)
        source.commit_prefix()
        expected = source.transcript.digest
        expected_instructions = list(source.instructions)
    finally:
        source.executor.close()
    for _ in range(2):
        restored = SourceCompiler(logs, Executor(engine, start, retain_observations=False,
                                                replay_wire_profile=wire_profile), budget,
                                  cache_adjacent=True)
        try:
            references = restored.executor.import_search_checkpoint(captured['payload'],
                source_sha256=digest(logs), prefix_sha256=prefix, execution_identity=identity)
            assert state.restore(restored, identity=identity, references=references) == 2
            assert restored.executor.result()['actions'] == 2
            restored.emit(action)
            restored.commit_prefix()
            assert restored.instructions == expected_instructions
            assert restored.transcript.digest == expected
            assert restored.executor.result()['actions'] == 3
            assert budget.used == 0
            assert budget.reloads == 0
        finally:
            restored.executor.close()
