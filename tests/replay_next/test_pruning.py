import pytest

from autospire.replay_next.pruning import retained_positions


def test_nested_and_repeated_restores_discard_only_superseded_paths():
    instructions = [
        dict(op='action'), dict(op='capture', name='outer'), dict(op='action'),
        dict(op='capture', name='inner'), dict(op='action'),
        dict(op='restore', name='inner'), dict(op='action'),
        dict(op='restore', name='outer'), dict(op='action'),
        dict(op='restore', name='outer'), dict(op='action'),
    ]
    assert retained_positions(instructions) == [0, 1, 9, 10]


def test_unrestored_path_is_unchanged():
    assert retained_positions([dict(op='action'), dict(op='capture', name='x'),
                               dict(op='action')]) == [0, 1, 2]


@pytest.mark.integration
def test_native_pruned_path_matches_retained_results():
    import os
    from pathlib import Path

    from test_execution_v5 import opening_program

    from autospire.replay_next.execution import replay_program
    from autospire.replay_next.verification import ReplayMismatch, Transcript, verify_program

    engine = os.environ.get('AUTOSPIRE_ENGINE')
    if not engine:
        pytest.skip('requires pinned native engine')
    program = opening_program()
    program['instructions'] += [
        dict(op='capture', name='room', mode='room'),
        dict(op='action', action='play_card', args={'card_index': 2}),
        dict(op='restore', name='room'),
        dict(op='action', action='play_card', args={'card_index': 2}),
        dict(op='restore', name='room'),
        dict(op='action', action='play_card', args={'card_index': 2}),
    ]
    transcript = Transcript(collect_steps=True)
    replay_program(program, Path(engine), observer=transcript.observe)
    positions = retained_positions(program['instructions'])
    program['instructions'] = [program['instructions'][i] for i in positions]
    expected = [transcript.steps[i] for i in positions]
    result = verify_program(program, Path(engine), expected_steps=expected)
    assert result['actions'] == 3
    assert not any(r.get('abandoned') for r in result['records'] if r['kind'] == 'action')
    with pytest.raises(ReplayMismatch):
        verify_program(program, Path(engine), expected_steps=['wrong', *expected[1:]])


def test_saved_reload_accounting_is_relative_but_gameplay_is_not_ignored():
    from autospire.replay_next.verification import save_identity

    def frame(reloads, gold=20):
        return dict(replay_evidence=dict(reconstruction_checkpoint=dict(
            stage='pre_room', build_sha256='build', epoch=reloads + 1,
            saved_projection=dict(num_reloads=reloads, gold=gold))))

    original = save_identity(frame(3), 'capture', reload_offset=3)
    pruned = save_identity(frame(2), 'capture', reload_offset=2)
    assert original['content'] == pruned['content']
    assert original['content'] != save_identity(frame(2), 'capture', reload_offset=1)['content']
    assert original['content'] != save_identity(frame(2, gold=21), 'capture', reload_offset=2)['content']


def test_effective_save_excludes_discovery_history_but_keeps_inventory_and_unlocks():
    from autospire.replay_next.verification import save_identity

    def frame(discovered, inventory='POTION.A', epochs=()):
        return dict(replay_evidence=dict(reconstruction_checkpoint=dict(
            stage='pre_room', build_sha256='build', saved_projection=dict(players=[dict(
                discovered_potions=discovered, potions=[inventory], unlock_state=list(epochs))]))))

    original, pruned = frame(['POTION.A', 'POTION.B']), frame(['POTION.A'])
    assert save_identity(original, 'capture')['content'] != save_identity(pruned, 'capture')['content']
    expected = save_identity(original, 'capture', effective_path=True)['content']
    assert expected == save_identity(pruned, 'capture', effective_path=True)['content']
    assert expected != save_identity(frame([], inventory='POTION.B'), 'capture', effective_path=True)['content']
    assert expected != save_identity(frame([], epochs=['EPOCH']), 'capture', effective_path=True)['content']


def test_source_skip_requires_an_actual_owned_native_save():
    from types import SimpleNamespace

    from autospire.replay_next.candidates import CompilationError
    from autospire.replay_next.compilation.session import SourceCompiler
    from autospire.replay_next.recovery import RecoveryPoint

    compiler = SourceCompiler.__new__(SourceCompiler)
    compiler.recovery = True
    compiler.skip_until = 0
    compiler.executor = SimpleNamespace(frame={'replay_evidence': {}})
    compiler.source_recovery = SimpleNamespace(room=lambda point: {})
    with pytest.raises(CompilationError, match='no owned native room bookmark'):
        compiler.capture(RecoveryPoint(3, 'room', 3))
    assert compiler.skip_until == 0
