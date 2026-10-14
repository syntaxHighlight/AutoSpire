"""The portable program is the public playback seam; no source or model is needed."""

import os
from pathlib import Path

import pytest

from autospire.replay_next.execution import replay_program


def opening_program():
    return {
        'format': 'autospire-replay-ir-v5',
        'start': dict(cmd='start_run', character='Ironclad', seed='XLWMFZGUB1P7',
                      ascension=8, first_act='UNDERDOCKS', unlock_profile='all',
                      replay_checkpoints=True, replay_evidence=True,
                      replay_reconstruction=True, replay_reward_checkpoints=False),
        'instructions': [
            dict(op='action', action='choose_option', args={'option_index': 2}),
            dict(op='action', action='select_map_node', args={'col': 5, 'row': 1}),
        ],
    }


@pytest.mark.integration
def test_explicit_program_returns_native_results_without_source_metadata():
    engine = os.environ.get('AUTOSPIRE_ENGINE')
    if not engine:
        pytest.skip('requires pinned native engine')
    result = replay_program(opening_program(), Path(engine))
    assert result['actions'] == 2
    records = result['records']
    assert [r['completed'] for r in records] == [True, True]
    assert records[0]['observation']['decision'] == 'event_choice'
    assert records[0]['after']['decision'] == 'map_select'
    assert records[1]['after']['decision'] == 'combat_play'
    assert records[1]['parent'] is None
    assert not any('supervised' in r for r in records)


@pytest.mark.integration
def test_logical_save_restores_the_native_room_without_source_expectations():
    engine = os.environ.get('AUTOSPIRE_ENGINE')
    if not engine:
        pytest.skip('requires pinned native engine')
    program = opening_program()
    program['instructions'] += [
        dict(op='capture', name='room-1', mode='room'),
        dict(op='action', action='play_card', args={'card_index': 2}),
        dict(op='restore', name='room-1'),
        dict(op='action', action='play_card', args={'card_index': 2}),
    ]
    result = replay_program(program, Path(engine))
    records = result['records']
    assert records[3]['abandoned'] is True
    assert records[5]['continuity'] == 1
    assert records[5]['parent'] is None
    assert records[3]['observation']['player'] == records[5]['observation']['player']
    assert records[3]['after']['energy'] == records[5]['after']['energy']


def test_missing_logical_save_is_rejected_before_starting_an_engine():
    program = opening_program()
    program['instructions'] = [dict(op='restore', name='never-captured')]
    with pytest.raises(ValueError, match='missing or abandoned logical save'):
        replay_program(program, Path('/no-engine-needed'))


@pytest.mark.integration
def test_nested_choice_replays_without_source_search_or_model_imports(tmp_path):
    import json
    import subprocess
    import sys

    engine = os.environ.get('AUTOSPIRE_ENGINE')
    if not engine:
        pytest.skip('requires pinned native engine')
    fixture = Path(__file__).parents[1] / 'fixtures/replay/ir-v5-nested.json'
    script = '''
import importlib.abc, json, sys
from pathlib import Path
class ForbiddenDependencies(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.startswith(("autospire.game.automatic", "autospire.game.observation",
                                "autospire.policy", "autospire.encoding", "autospire.training",
                                "autospire.replay_next.compiler", "autospire.replay_next.candidates",
                                "autospire.replay_next.projection")):
            raise AssertionError("playback dependency: " + fullname)
sys.meta_path.insert(0, ForbiddenDependencies())
from autospire.replay_next.execution import replay_program
r = replay_program(json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2]))
print(json.dumps(r))
'''
    child = subprocess.run([sys.executable, '-c', script, str(fixture.resolve()), engine],
                           cwd=tmp_path, capture_output=True, text=True, timeout=45, check=True)
    result = json.loads(child.stdout)
    parent, choice = result['records'][-2:]
    assert parent['command']['action'] == 'choose_option'
    assert parent['completed'] is False
    assert choice['parent'] == parent['order']
    assert choice['completed'] is True
    assert choice['after']['decision'] == 'map_select'


@pytest.mark.integration
def test_independent_acceptance_compares_actual_results():
    from autospire.replay_next.verification import verify_program

    engine = os.environ.get('AUTOSPIRE_ENGINE')
    if not engine:
        pytest.skip('requires pinned native engine')
    program = opening_program()
    first = verify_program(program, Path(engine))
    second = verify_program(program, Path(engine), expected_digest=first['digest'])
    assert first['digest'] == second['digest']
    with pytest.raises(ValueError, match='independent replay result mismatch'):
        verify_program(program, Path(engine), expected_digest='0' * 64)


@pytest.mark.integration
def test_native_rejection_is_distinct_from_transport_failure():
    from autospire.game.engine import ActionRejected

    engine = os.environ.get('AUTOSPIRE_ENGINE')
    if not engine:
        pytest.skip('requires pinned native engine')
    program = opening_program()
    program['instructions'][0]['args']['option_index'] = 999
    with pytest.raises(ActionRejected):
        replay_program(program, Path(engine))


@pytest.mark.parametrize('instruction', [
    dict(op='action', action='play_card', args={'card_ref': 'session-local-guid'}),
    dict(op='action', action='play_card', args={'card_index': -1}),
    dict(op='action', action='select_cards', args={'indices': 'ref:1'}),
    dict(op='action', action='advance', args={}),
])
def test_nonportable_command_arguments_are_rejected_at_load(instruction):
    program = opening_program()
    program['instructions'] = [instruction]
    with pytest.raises(ValueError):
        replay_program(program, Path('/no-engine-needed'))
