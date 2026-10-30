"""Automatic protocol requests are revision checked before touching stdin."""

import io
import json
from pathlib import Path
from typing import Any

import pytest

from game.engine import EngineClient
from game.wire import ProtocolError


class Process:
    def __init__(self, version: object) -> None:
        self.stdin = io.StringIO()
        frame = dict(type="decision", decision="map_select", autospire=dict(
            schema="autospire-observation-v1", revision="current", cards=[], potions=[],
            action_ir_schema="autospire-action-ir-v1",
            enemies=[], legal_actions=[],
        ))
        self.stdout = io.StringIO("\n".join(json.dumps(row) for row in [
            dict(type="ready", automatic_advance_version=version), frame,
            dict(frame, automatic=dict(version=1, steps=[], stop="external")),
        ]) + "\n")
        self.stderr = io.StringIO()

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def kill(self) -> None:
        pass


def install(monkeypatch: pytest.MonkeyPatch, version: object = 1) -> Process:
    process = Process(version)

    def launch(*args: object, **kwargs: object) -> Process:
        return process

    monkeypatch.setattr("game.engine.subprocess.Popen", launch)
    return process


@pytest.mark.parametrize("version", [None, True, "1", 0, 2])
def test_unsupported_capability_rejects_advance_locally(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, version: object,
) -> None:
    process = install(monkeypatch, version)
    with EngineClient(tmp_path) as client:
        frame = client.request(dict(cmd="start_run"))
        sent = process.stdin.getvalue()
        with pytest.raises(ProtocolError, match="support automatic"):
            client.request(dict(cmd="advance", version=1, revision="current", max_steps=1))
        assert process.stdin.getvalue() == sent
        assert client.current is frame


@pytest.mark.parametrize("patch", [dict(version=True), dict(version=2), dict(max_steps=True),
                                   dict(max_steps=0), dict(max_steps=33), dict(unknown=1),
                                   dict(revision="previous")])
def test_illegal_or_stale_requests_do_not_mutate_the_current_frame(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, patch: dict[str, Any],
) -> None:
    process = install(monkeypatch)
    with EngineClient(tmp_path) as client:
        frame = client.request(dict(cmd="start_run"))
        sent = process.stdin.getvalue()
        with pytest.raises(ProtocolError):
            client.request(dict(cmd="advance", version=1, revision="current", max_steps=1) | patch)
        assert process.stdin.getvalue() == sent
        assert client.current is frame


def test_supported_request_is_forwarded_once(monkeypatch: pytest.MonkeyPatch,
                                             tmp_path: Path) -> None:
    process = install(monkeypatch)
    with EngineClient(tmp_path) as client:
        client.request(dict(cmd="start_run"))
        command = dict(cmd="advance", version=1, revision="current", max_steps=1)
        result = client.request(command)
        assert result["automatic"]["steps"] == []
        assert [json.loads(line) for line in process.stdin.getvalue().splitlines()] == [
            dict(cmd="start_run"), command,
        ]
