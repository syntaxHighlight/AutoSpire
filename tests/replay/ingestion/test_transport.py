"""Exercise real curl against a local HTTP server, never the upstream service."""

import gzip
import hashlib
import json
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from autospire.replay.ingestion import acquisition, journal


def payload():
    return (
        json.dumps(dict(t="header", build_id="v0.111.0", replay_version=7, player_count=1)).encode()
        + b'\n{"t":"end"}\n'
    )


@contextmanager
def server(monkeypatch, responses):
    remaining = iter(responses)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            status, headers, body = next(remaining)
            self.send_response(status)
            for key, value in headers.items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=http.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    monkeypatch.setattr(acquisition, "BASE", f"http://127.0.0.1:{http.server_port}")
    try:
        yield
    finally:
        http.shutdown()
        http.server_close()
        thread.join()


def client(tmp_path, monkeypatch):
    result = acquisition.Client(tmp_path, journal_factory=journal.ArchiveJournal)
    monkeypatch.setattr(result, "wait_for_slot", lambda: None)
    return result


@pytest.mark.parametrize("compressed", [False, True])
def test_real_transfer_preserves_original_content_and_counts_retry_bytes(
    tmp_path, monkeypatch, compressed
):
    raw = payload()
    body = gzip.compress(raw) if compressed else raw
    transport = client(tmp_path, monkeypatch)
    with server(monkeypatch, [(429, {"Retry-After": "0"}, b"busy"), (200, {}, body)]):
        received, scanner, _, early = transport.request("/replay", True, "v0.111.0")
    assert received == body
    assert not early
    assert scanner.digest.hexdigest() == hashlib.sha256(raw).hexdigest()
    assert scanner.size == len(raw)
    assert scanner.response_body_bytes_read == len(body) + 4


@pytest.mark.parametrize("damage", ["truncated", "multistream"])
def test_invalid_gzip_never_completes(tmp_path, monkeypatch, damage):
    body = gzip.compress(payload())
    body = body[:-4] if damage == "truncated" else body + gzip.compress(b"suffix")
    transport = client(tmp_path, monkeypatch)
    with server(monkeypatch, [(200, {}, body)]):
        with pytest.raises(ValueError, match="incomplete_or_multistream_gzip") as raised:
            transport.request("/replay", True, "v0.111.0")
    assert raised.value.body_bytes == len(body)


def test_removed_source_has_stable_status_and_bounded_error_body(tmp_path, monkeypatch):
    transport = client(tmp_path, monkeypatch)
    with server(monkeypatch, [(404, {}, b"gone")]):
        with pytest.raises(ValueError, match="http_404_curl_0") as raised:
            transport.request("/replay", True, "v0.111.0")
    assert raised.value.body_bytes == 4


def test_exhausted_retries_count_all_consumed_bodies(tmp_path, monkeypatch):
    transport = client(tmp_path, monkeypatch)
    with server(monkeypatch, [(503, {"Retry-After": "0"}, b"busy")] * 3):
        with pytest.raises(ValueError, match="retry_budget_exhausted") as raised:
            transport.request("/replay", True, "v0.111.0")
    assert raised.value.body_bytes == 12
