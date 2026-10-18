"""Search resume is a distinct private operation, never a source reload."""

import json
from pathlib import Path
from typing import Any

import pytest

from autospire.game.engine import EngineClient
from autospire.game.wire import ProtocolError


@pytest.mark.parametrize('field', ['source_sha256', 'prefix_sha256', 'execution_identity'])
def test_search_capture_rejects_missing_identity_before_transport(field: str) -> None:
    client = object.__new__(EngineClient)
    client.allow_replay_reconstruction = True
    client._replay_reconstruction_started = True
    client._replay_search_checkpoint_version = 1
    identity = dict(source_sha256='a' * 64, prefix_sha256='b' * 64, execution_identity='c' * 64)
    identity[field] = ''
    with pytest.raises(ProtocolError, match='identity'):
        client.capture_search_checkpoint(**identity)


def test_search_capture_old_capability_is_explicit_miss() -> None:
    client = object.__new__(EngineClient)
    client.allow_replay_reconstruction = True
    client._replay_reconstruction_started = True
    client._replay_search_checkpoint_version = None
    result = client.capture_search_checkpoint(source_sha256='a' * 64,
        prefix_sha256='b' * 64, execution_identity='c' * 64)
    assert result['supported'] is False
    assert result['reason'] == 'capability_unavailable'


def opening() -> dict[str, Any]:
    return dict(cmd='start_run', character='Ironclad', seed='XLWMFZGUB1P7', ascension=8,
                first_act='UNDERDOCKS', unlock_profile='all', replay_checkpoints=True,
                replay_evidence=True, replay_reconstruction=True, replay_reward_checkpoints=False)


def enter(client: EngineClient) -> dict[str, Any]:
    client.request(opening())
    client.request(dict(cmd='replay_action', action='choose_option', args={'option_index': 2}))
    return client.request(dict(cmd='replay_action', action='select_map_node', args={'col': 5, 'row': 1}))


@pytest.mark.integration
def test_search_import_preserves_room_suffix_without_source_reload() -> None:
    import os

    from autospire.replay_next.verification import canonical_state, digest, save_identity

    configured = os.environ.get('AUTOSPIRE_ENGINE')
    if not configured:
        pytest.skip('requires pinned native engine')
    engine = Path(configured)
    identity = dict(source_sha256='a' * 64, prefix_sha256='b' * 64, execution_identity='c' * 64)
    with EngineClient(engine, allow_replay_checkpoints=True, allow_replay_reconstruction=True) as source:
        entrance = enter(source)
        checkpoint = source.capture_search_checkpoint(**identity)
        assert checkpoint['supported'] is True
        snapshot = json.loads(json.loads(checkpoint['payload'])['Data'])
        points = json.loads(snapshot['LiveSave'])['acts'][0]['saved_map']['points']
        assert any(point.get('can_modify') is True for point in points)
        assert any('can_modify' not in point for point in points)
        assert source.current is entrance
        again = source.capture_search_checkpoint(**identity)
        assert again['supported'] is True
        after = source.request(dict(cmd='replay_action', action='play_card', args={'card_index': 2}))
        assert source.capture_search_checkpoint(**identity)['supported'] is False
        suffix = [(dict(cmd='replay_action', action='play_card', args={'card_index': 2}), after)]
        for _ in range(60):
            if after.get('decision') != 'combat_play':
                break
            card = next((card for card in after['hand'] if card['can_play']), None)
            if card is None:
                command = dict(cmd='replay_action', action='end_turn', args={})
            else:
                args = {'card_index': card['index']}
                if card['target_type'] == 'AnyEnemy':
                    args['target_index'] = next(enemy['index'] for enemy in after['enemies']
                                                if enemy.get('hp', 0) > 0)
                command = dict(cmd='replay_action', action='play_card', args=args)
            after = source.request(command)
            suffix.append((command, after))
        assert after.get('decision') != 'combat_play', 'suffix must complete the actual combat'
    for _ in range(2):
        with EngineClient(engine, allow_replay_checkpoints=True, allow_replay_reconstruction=True) as resumed:
            resumed.request(opening())
            restored = resumed.import_search_checkpoint(checkpoint['payload'], **identity)
            assert canonical_state(restored) == canonical_state(entrance)
            assert save_identity(restored, 'capture') == save_identity(entrance, 'capture')
            assert resumed.last_search_restore is not None
            assert resumed.last_search_restore['reference_map']
            assert resumed.last_search_restore['native_reload_count'] == 0
            assert resumed.last_search_restore['source_restore_count'] == 0
            recaptured = resumed.capture_search_checkpoint(**identity)
            assert recaptured['supported'] is True
            restored_snapshot = json.loads(json.loads(recaptured['payload'])['Data'])
            assert restored_snapshot['LiveSave'] == snapshot['LiveSave']
            for command, expected in suffix:
                continued = resumed.request(command)
                assert digest(canonical_state(continued)) == digest(canonical_state(expected))
                assert continued['replay_operation'] == expected['replay_operation']


@pytest.mark.integration
def test_search_import_rejects_identity_and_corrupt_payload() -> None:
    import os

    from autospire.game.engine import EngineError

    configured = os.environ.get('AUTOSPIRE_ENGINE')
    if not configured:
        pytest.skip('requires pinned native engine')
    engine = Path(configured)
    identity = dict(source_sha256='a' * 64, prefix_sha256='b' * 64, execution_identity='c' * 64)
    with EngineClient(engine, allow_replay_checkpoints=True, allow_replay_reconstruction=True) as source:
        enter(source)
        checkpoint = source.capture_search_checkpoint(**identity)
    for mismatch in ['source_sha256', 'prefix_sha256', 'execution_identity', 'start', 'payload']:
        with EngineClient(engine, allow_replay_checkpoints=True, allow_replay_reconstruction=True) as resumed:
            start = opening()
            supplied = dict(identity)
            payload = checkpoint['payload']
            if mismatch == 'start':
                start['ascension'] = 9
            elif mismatch == 'payload':
                envelope = json.loads(payload)
                envelope['Data'] += ' '
                payload = json.dumps(envelope)
            else:
                supplied[mismatch] = 'd' * 64
            resumed.request(start)
            with pytest.raises(EngineError, match='identity mismatch|digest mismatch'):
                resumed.import_search_checkpoint(payload, **supplied)
