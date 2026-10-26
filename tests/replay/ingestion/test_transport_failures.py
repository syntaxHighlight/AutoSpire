"""Curl failure diagnostics without network or environment-dependent stderr."""

import gzip
import io
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import pytest

from replay.ingestion import acquisition, journal


@dataclass(frozen=True)
class Response:
    code: int
    headers: bytes | None = b""
    body: bytes = b""


class FailedCurl:
    def __init__(self, response: Response) -> None:
        self.returncode = response.code
        self.stdout = io.BytesIO(response.body)

    def wait(self, timeout: float | None = None) -> int:
        return self.returncode

    def poll(self) -> int:
        return self.returncode

    def terminate(self) -> None:
        self.returncode = -15


def fake_curl(monkeypatch: pytest.MonkeyPatch, responses: list[Response]) -> list[list[str]]:
    commands: list[list[str]] = []
    remaining = iter(responses)

    def start(command: list[str], *, stdout: int, stderr: IO[bytes], stdin: int) -> FailedCurl:
        assert stdout == subprocess.PIPE
        commands.append(command)
        response = next(remaining)
        if response.headers is not None:
            Path(command[command.index("-D") + 1]).write_bytes(response.headers)
        stderr.write(b"curl: proxy https://user:secret@example.invalid transport failure\n")
        return FailedCurl(response)

    monkeypatch.setattr(subprocess, "Popen", start)
    return commands


def transport(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> acquisition.Client:
    result = acquisition.Client(tmp_path)
    monkeypatch.setattr(result, "wait_for_slot", lambda: None)
    return result


def test_curl_failure_without_headers_reports_safe_transport_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    commands = fake_curl(monkeypatch, [Response(60)])
    client = transport(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="curl_60_peer_certificate_verification_failed") as raised:
        client.request("/api/replays")
    assert "secret" not in str(raised.value)
    assert client.snapshot()["active"] == 0
    assert len(commands) == 1


@pytest.mark.parametrize("headers", [None, b"", b"HTTP/1.1 200 Connection established\r\n\r\n"])
def test_missing_origin_response_preserves_transport_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, headers: bytes | None
) -> None:
    commands = fake_curl(monkeypatch, [Response(60, headers)])
    with pytest.raises(ValueError, match="^curl_60_peer_certificate_verification_failed$"):
        transport(tmp_path, monkeypatch).request("/api/replays")
    assert "--suppress-connect-headers" in commands[0]


@pytest.mark.parametrize("headers", [None, b"", b"HTTP/1.1 200 Connection established\r\n\r\n"])
def test_successful_curl_without_origin_headers_is_rejected(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, headers: bytes | None
) -> None:
    fake_curl(monkeypatch, [Response(0, headers)])
    with pytest.raises(ValueError, match="^missing_http_headers$"):
        transport(tmp_path, monkeypatch).request("/api/replays")


@pytest.mark.parametrize("code", [5, 6, 7, 18, 28, 35, 52, 55, 56])
def test_transient_curl_failures_retry_at_most_three_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    commands = fake_curl(monkeypatch, [Response(code)] * 3)
    client = transport(tmp_path, monkeypatch)
    delays: list[int] = []
    monkeypatch.setattr(client, "defer", delays.append)
    with pytest.raises(ValueError, match=rf"^curl_{code}_.+_retry_budget_exhausted$") as raised:
        client.request("/api/replays")
    assert len(commands) == 3
    assert delays == [1, 2]
    assert "secret" not in str(raised.value)


def test_partial_transfer_retry_keeps_byte_accounting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    headers = b"HTTP/1.1 200 OK\r\n\r\n"
    commands = fake_curl(monkeypatch, [Response(18, headers, b"part"), Response(0, headers, b"ok")])
    client = transport(tmp_path, monkeypatch)
    delays: list[int] = []
    monkeypatch.setattr(client, "defer", delays.append)
    body, _, _, early = client.request("/api/replays")
    assert body == b"ok"
    assert not early
    assert client.body_bytes == 6
    assert len(commands) == 2
    assert delays == [1]


@pytest.mark.parametrize("status,delay", [(429, 120), (503, 7)])
def test_empty_error_response_preserves_retry_after_despite_curl_timeout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, status: int, delay: int
) -> None:
    error_headers = f"HTTP/1.1 {status} Busy\r\nRetry-After: {delay}\r\n\r\n".encode()
    commands = fake_curl(
        monkeypatch,
        [Response(28, error_headers), Response(0, b"HTTP/1.1 200 OK\r\n\r\n", b"ok")],
    )
    client = transport(tmp_path, monkeypatch)
    delays: list[float] = []
    monkeypatch.setattr(client, "defer", delays.append)
    assert client.request("/api/replays")[0] == b"ok"
    assert delays == [delay]
    assert len(commands) == 2


def test_http_error_behavior_survives_transport_diagnostic_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_curl(monkeypatch, [Response(0, b"HTTP/1.1 404 Not Found\r\n\r\n", b"gone")])
    with pytest.raises(ValueError, match="^http_404_curl_0$") as raised:
        transport(tmp_path, monkeypatch).request("/api/replays")
    assert getattr(raised.value, "body_bytes") == 4


@pytest.mark.parametrize("damage", ["none", "gzip", "transport"])
def test_invalid_json_archive_still_requires_complete_transfer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    raw = (
        b'{"t":"header","build_id":"v0.111.0","replay_version":7,"player_count":1}\n'
        + bytes(8669)
        + b'\n{"t":"end"}\n'
    )
    body = gzip.compress(raw)
    if damage == "gzip":
        body = body[:-4]
    response = Response(18 if damage == "transport" else 0, b"HTTP/1.1 200 OK\r\n\r\n", body)
    fake_curl(monkeypatch, [response] * 3)
    client = acquisition.Client(tmp_path, journal_factory=journal.ArchiveJournal)
    monkeypatch.setattr(client, "wait_for_slot", lambda: None)
    monkeypatch.setattr(client, "defer", lambda delay: None)
    if damage != "none":
        reason = "incomplete_or_multistream_gzip" if damage == "gzip" else "partial_file"
        with pytest.raises(ValueError, match=reason):
            client.request("/api/runs/example/replay", journal=True, listed_build="v0.111.0")
        return
    received, checker, _, early = client.request(
        "/api/runs/example/replay", journal=True, listed_build="v0.111.0"
    )
    assert received == body
    assert not early
    assert checker.size == len(raw)
    assert checker.screening["reason"] == "invalid_journal_json"


def test_proxy_and_informational_headers_do_not_override_final_response(tmp_path: Path) -> None:
    path = tmp_path / "headers"
    path.write_bytes(
        b"HTTP/1.1 200 Connection established\r\n\r\n"
        b"HTTP/1.1 100 Continue\r\n\r\n"
        b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n\r\n"
    )
    assert acquisition.response_headers(path) == (200, {"content-type": "application/json"})
