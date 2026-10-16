import io
import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient, EngineError
from autospire.game.wire import ProtocolError


@pytest.fixture
def client():
    # Exercise the real serialized request path without launching a native process.
    value = object.__new__(EngineClient)
    value.allow_debug = False
    value.allow_replay_checkpoints = True
    value.allow_replay_reconstruction = False
    value.allow_replay_session_reuse = False
    value._replay_session_id = None
    value._replay_evidence_profiles = []
    value._run_started = False
    value._replay_checkpoints_started = False
    value._replay_reconstruction_started = False
    value.current = None
    value._lock = threading.RLock()
    value._process = SimpleNamespace(stdin=io.StringIO())
    value._receive = Mock(return_value={"decision": "map_select"})
    value.close = Mock(side_effect=lambda: setattr(value, "current", None))
    return value


def start(client):
    return client.request({"cmd": "start_run", "replay_evidence": True, "replay_checkpoints": True})


@pytest.mark.parametrize("debug", [False, True])
def test_debug_does_not_enable_replay_control(client, debug):
    client.allow_debug = debug
    client.allow_replay_checkpoints = False
    with pytest.raises(ProtocolError, match="first-start"):
        start(client)
    with pytest.raises(ProtocolError, match="not enabled"):
        client.restore_replay_checkpoint("opaque", expected_epoch=1)
    assert client._process.stdin.getvalue() == ""


@pytest.mark.parametrize("evidence", [None, False, 1, "true"])
def test_checkpoint_start_requires_private_evidence(client, evidence):
    with pytest.raises(ProtocolError, match="first-start"):
        client.request(
            {"cmd": "start_run", "replay_evidence": evidence, "replay_checkpoints": True}
        )
    assert client._process.stdin.getvalue() == ""


def test_cannot_enable_checkpoints_after_an_ordinary_start(client):
    client.request({"cmd": "start_run"})
    with pytest.raises(ProtocolError, match="first-start"):
        start(client)
    assert len(client._process.stdin.getvalue().splitlines()) == 1


@pytest.mark.parametrize("flag", [1, "true", None])
def test_checkpoint_flag_requires_boolean(client, flag):
    with pytest.raises(ProtocolError, match="boolean"):
        client.request({"cmd": "start_run", "replay_checkpoints": flag})
    assert client._process.stdin.getvalue() == ""


def test_constructor_permission_does_not_replace_native_enablement(client):
    with pytest.raises(ProtocolError, match="not enabled"):
        client.restore_replay_checkpoint("opaque", expected_epoch=1)
    client.request({"cmd": "start_run", "replay_evidence": True})
    with pytest.raises(ProtocolError, match="not enabled"):
        client.restore_replay_checkpoint("opaque", expected_epoch=1)
    assert len(client._process.stdin.getvalue().splitlines()) == 1


def test_checkpoint_session_cannot_start_another_run(client):
    start(client)
    with pytest.raises(ProtocolError, match="another run"):
        client.request({"cmd": "start_run"})


@pytest.mark.parametrize("epoch", [True, False, 0, -1, 1.0, "1", None, 2**31])
def test_restore_rejects_invalid_epoch_without_touching_current(client, epoch):
    state = start(client)
    with pytest.raises(ProtocolError, match="native integer"):
        client.restore_replay_checkpoint("opaque", expected_epoch=epoch)
    assert client.current is state
    assert len(client._process.stdin.getvalue().splitlines()) == 1


@pytest.mark.parametrize("checkpoint_id", [None, 1, ""])
def test_restore_rejects_invalid_id(client, checkpoint_id):
    start(client)
    with pytest.raises(ProtocolError, match="nonempty string"):
        client.restore_replay_checkpoint(checkpoint_id, expected_epoch=1)


def test_restore_rejects_save_injection_even_in_debug_mode(client):
    start(client)
    client.allow_debug = True
    with pytest.raises(ProtocolError, match="arguments"):
        client.request(
            {
                "cmd": "restore_replay_checkpoint",
                "checkpoint_id": "opaque",
                "expected_epoch": 1,
                "save_json": {},
            }
        )
    assert len(client._process.stdin.getvalue().splitlines()) == 1


def test_restore_invalidates_current_during_transport_and_installs_new_decision(client):
    start(client)
    restored = {"decision": "combat_play"}

    def receive():
        assert client.current is None
        return restored

    client._receive.side_effect = receive
    assert client.restore_replay_checkpoint("opaque", expected_epoch=1) is restored
    assert client.current is restored
    assert json.loads(client._process.stdin.getvalue().splitlines()[-1]) == {
        "cmd": "restore_replay_checkpoint",
        "checkpoint_id": "opaque",
        "expected_epoch": 1,
    }


def test_failed_restore_closes_client_and_does_not_resurrect_old_decision(client):
    start(client)
    client._receive.side_effect = EngineError("restore failed")
    with pytest.raises(EngineError, match="restore failed"):
        client.restore_replay_checkpoint("opaque", expected_epoch=1)
    client.close.assert_called_once()
    assert client.current is None


def reconstruction_start(client):
    return client.request({"cmd": "start_run", "replay_evidence": True,
                           "replay_checkpoints": True, "replay_reconstruction": True})


def test_native_handoff_is_private_and_preserves_current_until_loaded(client):
    with pytest.raises(ProtocolError, match='not enabled'):
        client.import_reconstruction_reload('opaque')
    client.allow_replay_reconstruction = True
    before = reconstruction_start(client)
    client._receive.return_value = dict(type='reconstruction_transfer', payload='opaque')
    assert client.reload_reconstruction_checkpoint('owned', expected_epoch=1)['payload'] == 'opaque'
    assert client.current is before
    client._receive.return_value = dict(decision='event_choice')
    result = client.import_reconstruction_reload('opaque')
    assert client.current is result


@pytest.mark.parametrize("debug", [False, True])
def test_reconstruction_requires_separate_permission(client, debug):
    client.allow_debug = debug
    with pytest.raises(ProtocolError, match="reconstruction"):
        reconstruction_start(client)
    assert client._process.stdin.getvalue() == ""


@pytest.mark.parametrize("flag", [1, None, "true"])
def test_reconstruction_flag_is_typed(client, flag):
    client.allow_replay_reconstruction = True
    with pytest.raises(ProtocolError, match="boolean"):
        client.request({"cmd": "start_run", "replay_evidence": True,
                        "replay_checkpoints": True, "replay_reconstruction": flag})


@pytest.mark.parametrize("change", [{"replay_checkpoints": False},
                                   {"replay_evidence": False}])
def test_reconstruction_start_requires_isolated_checkpoint_mode(client, change):
    client.allow_replay_reconstruction = True
    with pytest.raises(ProtocolError):
        client.request({"cmd": "start_run", "replay_evidence": True,
                        "replay_checkpoints": True, "replay_reconstruction": True, **change})
    assert client._process.stdin.getvalue() == ""


def test_reconstruction_and_recovery_restore_channels_cannot_mix(client):
    client.allow_replay_reconstruction = True
    reconstruction_start(client)
    with pytest.raises(ProtocolError, match="reconstruction"):
        client.restore_replay_checkpoint("owned", expected_epoch=1)
    restored = {"decision": "combat_play"}
    client._receive.return_value = restored
    assert client.restore_reconstruction_checkpoint("owned", expected_epoch=1) is restored
    assert client.current is restored
    assert json.loads(client._process.stdin.getvalue().splitlines()[-1]) == {
        "cmd": "restore_reconstruction_checkpoint", "checkpoint_id": "owned", "expected_epoch": 1,
    }


def test_reconstruction_restore_rejects_ordinary_checkpoint_session(client):
    client.allow_replay_reconstruction = True
    start(client)
    with pytest.raises(ProtocolError, match="not enabled"):
        client.restore_reconstruction_checkpoint("owned", expected_epoch=1)


@pytest.mark.parametrize("change", [{"expected_epoch": True}, {"checkpoint_id": ""},
                                   {"save_json": {}}, {"native_reload_count": 99}])
def test_reconstruction_restore_rejects_unowned_state_arguments(client, change):
    client.allow_replay_reconstruction = True
    reconstruction_start(client)
    current = client.current
    with pytest.raises(ProtocolError):
        client.request({"cmd": "restore_reconstruction_checkpoint", "checkpoint_id": "owned",
                        "expected_epoch": 1, **change})
    assert client.current is current
    assert len(client._process.stdin.getvalue().splitlines()) == 1


@pytest.mark.parametrize("reconstruction", [False, True])
@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="checkpoint engine required")
def test_native_restore_replaces_revision_without_a_policy_action(reconstruction):
    with EngineClient(
        Path(os.environ["AUTOSPIRE_ENGINE"]), allow_replay_checkpoints=True,
        allow_replay_reconstruction=reconstruction,
    ) as client:
        state = client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "restart-save-roundtrip-1",
                "replay_evidence": True,
                "replay_checkpoints": True,
                **({"replay_reconstruction": True} if reconstruction else {}),
            }
        )
        space = ActionSpace.from_response(state)
        option = next(
            tokens
            for tokens, command in space.commands.items()
            if command.get("args", {}).get("option_index") == 1
        )
        state = client.submit(option, revision=space.revision)
        space = ActionSpace.from_response(state)
        node = next(tokens for tokens in space.commands if tokens[0] == "select_map_node")
        before = client.submit(node, revision=space.revision)
        old_space = ActionSpace.from_response(before)
        checkpoint = before["replay_evidence"]["checkpoint"]
        restore = (client.restore_reconstruction_checkpoint if reconstruction
                   else client.restore_replay_checkpoint)
        after = restore(
            checkpoint["id"], expected_epoch=checkpoint["epoch"]
        )
        receipt_key = "restored_reconstruction_checkpoint" if reconstruction else "restored_checkpoint"
        assert after["replay_evidence"][receipt_key]["epoch"] == 2
        assert after["replay_evidence"]["played_cards"] == []
        assert after["decision"] == "combat_play"
        assert ActionSpace.from_response(after).revision != old_space.revision
        with pytest.raises(ProtocolError):
            client.submit(("end_turn",), revision=old_space.revision)
        if reconstruction:
            second = restore(checkpoint["id"], expected_epoch=2)
            assert second["replay_evidence"][receipt_key]["native_reload_count"] == 2


def test_reconstruction_can_include_finished_combat_saves(client):
    client.allow_replay_reconstruction = True
    client.request({'cmd': 'start_run', 'replay_evidence': True,
                    'replay_checkpoints': True, 'replay_reconstruction': True,
                    'replay_reward_checkpoints': True})
    assert client._replay_reconstruction_started


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get('AUTOSPIRE_ENGINE'), reason='checkpoint engine required')
def test_startup_save_precedes_neow_effects_and_is_reusable():
    with EngineClient(Path(os.environ['AUTOSPIRE_ENGINE']), allow_replay_checkpoints=True,
                      allow_replay_reconstruction=True) as client:
        before = client.request(dict(cmd='start_run', character='Silent', seed='F4QRRBR22EUG',
                                     ascension=10, first_act='OVERGROWTH', unlock_profile='all',
                                     replay_evidence=True, replay_checkpoints=True,
                                     replay_reconstruction=True))
        cap = before['replay_evidence']['reconstruction_checkpoint']
        assert cap['entry_room_kind'] == 'EVENT.NEOW'
        assert cap['saved_projection']['players'][0]['current_hp'] == 70
        assert before['player']['hp'] == 56
        for epoch in (1, 2):
            after = client.reload_reconstruction_checkpoint(cap['id'], expected_epoch=epoch)
            assert after['decision'] == 'event_choice'
            assert after['player']['hp'] == 56  # One opening penalty on each fresh load.
            assert after['replay_evidence']['restored_reconstruction_checkpoint']['native_reload_count'] == epoch
