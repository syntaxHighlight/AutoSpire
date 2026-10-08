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
    value._run_started = False
    value._replay_checkpoints_started = False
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


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="checkpoint engine required")
def test_native_restore_replaces_revision_without_a_policy_action():
    with EngineClient(
        Path(os.environ["AUTOSPIRE_ENGINE"]), allow_replay_checkpoints=True
    ) as client:
        state = client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "restart-save-roundtrip-1",
                "replay_evidence": True,
                "replay_checkpoints": True,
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
        after = client.restore_replay_checkpoint(
            checkpoint["id"], expected_epoch=checkpoint["epoch"]
        )
        assert after["replay_evidence"]["restored_checkpoint"]["epoch"] == 2
        assert after["replay_evidence"]["played_cards"] == []
        assert after["decision"] == "combat_play"
        assert ActionSpace.from_response(after).revision != old_space.revision
        with pytest.raises(ProtocolError):
            client.submit(("end_turn",), revision=old_space.revision)
