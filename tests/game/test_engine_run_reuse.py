"""Exercise the real client protocol without starting an engine process."""

import io
import json
from pathlib import Path

import pytest

from autospire.game.engine import EngineClient, EngineError
from autospire.game.wire import ProtocolError


class RequestBuffer(io.StringIO):
    def __init__(self) -> None:
        super().__init__()
        self.commands: list[dict[str, object]] = []

    def write(self, text: str) -> int:
        self.commands.append(json.loads(text))
        return super().write(text)


class FixtureProcess:
    def __init__(self, version: object = 1) -> None:
        ready: dict[str, object] = {"type": "ready"}
        if version is not None:
            ready["run_reuse_version"] = version
        self.stdin = RequestBuffer()
        self.stdout = io.StringIO("\n".join(json.dumps(row) for row in [
            ready,
            {"type": "decision", "decision": "map_select"},
            {"type": "decision", "decision": "game_over", "victory": False},
            {"type": "decision", "decision": "map_select"},
        ]) + "\n")
        self.stderr = io.StringIO()
        self.closed = False

    def wait(self, timeout: float | None = None) -> int:
        self.closed = True
        return 0

    def kill(self) -> None:
        self.closed = True


def install_process(monkeypatch: pytest.MonkeyPatch, process: FixtureProcess) -> None:
    def launch(*args: object, **kwargs: object) -> FixtureProcess:
        return process

    monkeypatch.setattr("autospire.game.engine.subprocess.Popen", launch)


@pytest.mark.parametrize("version", [None, 0, 2, True, "1"])
def test_reuse_requires_exact_native_capability(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, version: object
) -> None:
    process = FixtureProcess(version)
    install_process(monkeypatch, process)
    with pytest.raises(EngineError, match="run reuse version 1"):
        EngineClient(tmp_path, allow_run_reuse=True)
    assert process.closed
    assert process.stdin.commands == []


def test_fresh_client_keeps_legacy_handshake(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    process = FixtureProcess(None)
    install_process(monkeypatch, process)
    with EngineClient(tmp_path) as client:
        client.request({"cmd": "start_run", "seed": "fresh"})
    assert process.stdin.commands == [{"cmd": "start_run", "seed": "fresh"}]


def test_reuse_requires_completed_game_and_updates_same_transport(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    process = FixtureProcess()
    install_process(monkeypatch, process)
    with EngineClient(tmp_path, allow_run_reuse=True) as client:
        restart = {"cmd": "start_run", "seed": "next", "reuse_completed_run": True}
        with pytest.raises(ProtocolError, match="completed game"):
            client.request(restart)
        client.request({"cmd": "start_run", "seed": "first"})
        before = client.current
        with pytest.raises(ProtocolError, match="completed game"):
            client.request(restart)
        assert client.current is before
        # Publish the fixture's next terminal response through the real receive path.
        client.request({"cmd": "start_run", "seed": "terminal-fixture"})
        assert client.current is not None and client.current["decision"] == "game_over"
        state = client.request(restart)
        assert state["decision"] == "map_select"
        assert len(process.stdin.commands) == 3
        assert process.stdin.commands[-1] == restart
        assert not process.closed


@pytest.mark.parametrize("flag", [1, "true", None])
def test_reuse_flag_is_typed_before_sending(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flag: object
) -> None:
    process = FixtureProcess()
    install_process(monkeypatch, process)
    with EngineClient(tmp_path, allow_run_reuse=True) as client:
        with pytest.raises(ProtocolError, match="boolean startup flag"):
            client.request({"cmd": "start_run", "reuse_completed_run": flag})
        assert process.stdin.commands == []


def test_reuse_flag_is_only_valid_on_startup(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    process = FixtureProcess()
    install_process(monkeypatch, process)
    with EngineClient(tmp_path, allow_run_reuse=True) as client:
        with pytest.raises(ProtocolError, match="boolean startup flag"):
            client.request({"cmd": "get_map", "reuse_completed_run": False})
        assert process.stdin.commands == []


def test_reuse_requires_client_opt_in(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    process = FixtureProcess()
    install_process(monkeypatch, process)
    with EngineClient(tmp_path) as client:
        with pytest.raises(ProtocolError, match="not enabled"):
            client.request({"cmd": "start_run", "reuse_completed_run": True})
        assert process.stdin.commands == []


@pytest.mark.parametrize("control", [
    "replay_checkpoints", "replay_reconstruction", "replay_evidence",
    "replay_reward_checkpoints", "replay_initialization_diagnostics",
    "diagnostic_locked_epoch_mask", "diagnostic_locked_card_epoch_mask",
])
def test_reuse_cannot_cross_private_replay_controls(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, control: str
) -> None:
    process = FixtureProcess()
    install_process(monkeypatch, process)
    with EngineClient(tmp_path, allow_run_reuse=True) as client:
        client.request({"cmd": "start_run"})
        client.request({"cmd": "start_run"})
        before = client.current
        with pytest.raises(ProtocolError, match="private replay controls"):
            client.request({"cmd": "start_run", "reuse_completed_run": True, control: False})
        assert client.current is before
        assert len(process.stdin.commands) == 2


def test_constructor_cannot_combine_reuse_and_checkpoint_permission(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="checkpoint client"):
        EngineClient(tmp_path, allow_run_reuse=True, allow_replay_checkpoints=True)


def test_false_flag_preserves_fresh_startup_without_capability(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    process = FixtureProcess(None)
    install_process(monkeypatch, process)
    with EngineClient(tmp_path) as client:
        client.request({"cmd": "start_run", "reuse_completed_run": False})
    assert process.stdin.commands == [{"cmd": "start_run", "reuse_completed_run": False}]


def test_native_reuse_failure_closes_client_and_keeps_original_cause(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    process = FixtureProcess()
    process.stdout = io.StringIO("\n".join(json.dumps(row) for row in [
        {"type": "ready", "run_reuse_version": 1},
        {"type": "decision", "decision": "game_over", "victory": True},
        {"type": "error", "message": "owned native action is pending"},
    ]) + "\n")
    install_process(monkeypatch, process)
    client = EngineClient(tmp_path, allow_run_reuse=True)
    client.request({"cmd": "start_run"})
    with pytest.raises(EngineError, match="owned native action is pending"):
        client.request({"cmd": "start_run", "seed": "next", "reuse_completed_run": True})
    assert process.closed
    assert client.current is None
    assert len(process.stdin.commands) == 2
    with pytest.raises(ProtocolError, match="completed game"):
        client.request({"cmd": "start_run", "seed": "same", "reuse_completed_run": True})
    assert len(process.stdin.commands) == 2
