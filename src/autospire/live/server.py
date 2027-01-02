"""Localhost HTTP spectator and decision server with same-origin CSRF enforcement."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from autospire.live.controller import LivePlayController

_MAX_POST_BYTES = 4 * 1024 * 1024
_REQUEST_TIMEOUT_SECONDS = 15.0
SPECTATOR_HTML = Path(__file__).with_name("spectator.html").read_text(encoding="utf-8")


def make_play_server(controller: LivePlayController, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    allowed_hosts = {"127.0.0.1", "localhost", "::1", host}

    class Handler(BaseHTTPRequestHandler):
        def setup(self) -> None:
            super().setup()
            self.request.settimeout(_REQUEST_TIMEOUT_SECONDS)

        def log_message(self, format: str, *args: Any) -> None:
            del format, args

        def _origin_allowed(self) -> bool:
            origin = self.headers.get("Origin")
            if not origin:
                return True
            parsed = urlparse(origin)
            if parsed.scheme not in ("http", "https") or parsed.hostname not in allowed_hosts:
                return False
            server_port = server.server_port
            if parsed.port is None:
                return (parsed.scheme == "http" and server_port == 80) or (
                    parsed.scheme == "https" and server_port == 443
                )
            return parsed.port == server_port

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            if self.path == "/":
                raw = SPECTATOR_HTML.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
                return
            if self.path == "/state":
                self._send_json(200, controller.status())
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._origin_allowed():
                self._send_json(403, {"error": "forbidden origin"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "invalid Content-Length"})
                return
            if length < 0:
                self._send_json(400, {"error": "negative Content-Length"})
                return
            if length > _MAX_POST_BYTES:
                self._send_json(413, {"error": "payload too large"})
                return
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8"))
                if not isinstance(body, dict):
                    raise ValueError("JSON body must be an object")
                if self.path == "/decide":
                    self._send_json(200, controller.decide(body))
                    return
                if self.path == "/control":
                    self._send_json(200, controller.control(body))
                    return
                self._send_json(404, {"error": "not found"})
            except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                self._send_json(400, {"error": str(exc)})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server
