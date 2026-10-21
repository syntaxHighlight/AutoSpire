"""Execution totals retain all commands, but only retained-path combats."""

import sys
from pathlib import Path
from typing import Any

import pytest

from replay.playback.execution import replay_program

ENGINE = '''
import json, sys
epoch, combats = 1, 0
restored = None
def frame(executed=False):
    cap = dict(id=str(combats), stage='pre_room', epoch=epoch,
               save_sha256=str(combats), build_sha256='build')
    return dict(type='decision', decision='map_select', player={}, context={},
        autospire=dict(schema='autospire-observation-v2', revision='r',
            state=dict(type='decision', decision='map_select', player={}, context={}),
            cards=[], enemies=[], legal_actions=[]),
        replay_evidence=dict(checkpoint_epoch=epoch, reconstruction_checkpoint=cap,
                             restored_reconstruction_checkpoint=restored),
        replay_operation=dict(executed=executed, completed=True, finished_combats=combats))
print(json.dumps(dict(type='ready', replay_execution_version=1)), flush=True)
for line in sys.stdin:
    command = json.loads(line)
    if command['cmd'] == 'quit': break
    if command['cmd'] == 'replay_action': combats += 1
    elif command['cmd'] == 'reload_reconstruction_checkpoint':
        epoch += 1
        combats = int(command['checkpoint_id'])
        restored = dict(id=str(combats), stage='pre_room', save_sha256=str(combats),
                        build_sha256='build', old_epoch=epoch-1, epoch=epoch)
    print(json.dumps(frame(command['cmd']=='replay_action')), flush=True)
'''


def test_repeated_restores_count_commands_once_and_discard_combats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    entry = tmp_path / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    entry.parent.mkdir(parents=True)
    entry.write_text(ENGINE)
    monkeypatch.setenv('AUTOSPIRE_DOTNET', sys.executable)
    action = dict(op='action', action='choose_option', args={'option_index': 0})
    automatic = dict(action, metadata={'origin': 'automatic'})
    program = dict(format='autospire-replay-ir-v5', start=dict(
        cmd='start_run', character='Ironclad', seed='statistics', ascension=0,
        first_act='UNDERDOCKS', unlock_profile='all', replay_checkpoints=True,
        replay_evidence=True, replay_reconstruction=True, replay_reward_checkpoints=False),
        instructions=[dict(op='capture', name='root', mode='room'), action, automatic,
                      dict(op='capture', name='inner', mode='room'), action,
                      dict(op='restore', name='inner'), automatic,
                      dict(op='restore', name='root'), action,
                      dict(op='restore', name='root'), automatic])
    result = replay_program(program, tmp_path, retain_observations=False)
    assert result['actions'] == 6
    assert result['automatic_actions'] == 3
    assert result['external_actions'] == 3
    assert result['completed_combats'] == 1
    assert result['operation_completed'] is True
    assert result['records'][-1]['continuity'] == 3


def test_package_execution_skips_transcript_but_explicit_audit_compares_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from replay.package import make_package
    from replay.playback import package as playback
    from replay.playback import verification
    from replay.snapshot import atomic_json

    entry = tmp_path / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll'
    entry.parent.mkdir(parents=True)
    entry.write_text(ENGINE)
    monkeypatch.setenv('AUTOSPIRE_DOTNET', sys.executable)
    program = dict(format='autospire-replay-ir-v5', start=dict(
        cmd='start_run', character='Ironclad', seed='package', ascension=0,
        first_act='UNDERDOCKS', unlock_profile='all', replay_checkpoints=True,
        replay_evidence=True, replay_reconstruction=True, replay_reward_checkpoints=False),
        instructions=[dict(op='action', action='choose_option', args={'option_index': 0})])
    result = verification.verify_program(program, tmp_path)
    result.update(program=program, validation=dict(structure=True, native_actions=True,
                                                   independent_replay=False))
    package = make_package(result, {}, 'test')
    package['verification']['digest'] = 'different historical state'
    path = tmp_path / 'package.json'
    atomic_json(path, package)
    monkeypatch.setattr(playback, 'identities', lambda engine: {})

    def forbidden_state(frame: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError('ordinary execution computed an audit state')

    with monkeypatch.context() as ordinary:
        ordinary.setattr(verification, 'canonical_state', forbidden_state)
        replayed = playback.replay_package(path, tmp_path, retain_observations=False)
    assert replayed['actions'] == 1
    assert replayed['replay_status'] == 'completed'
    assert replayed['verification_status'] == 'not_run'
    assert 'digest' not in replayed
    assert 'observation' not in replayed['records'][0]
    with pytest.raises(ValueError, match='independent playback digest mismatch'):
        playback.audit_package(path, tmp_path)
