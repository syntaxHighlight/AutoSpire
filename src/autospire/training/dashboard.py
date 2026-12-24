"""Lightweight zero-dependency local web dashboard for live events and archived benchmarks."""

from __future__ import annotations

import json
import os
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from autospire.training.run_metrics import DASHBOARD_CONFIG_PATH, RunCache

_DEFAULT_ROOT = Path(".local/runs/train")
_UI_HTML_PATH = Path(__file__).with_name("dashboard_ui.html")


class RunStore:
    """Thread-safe incremental reader for all experiment events.jsonl files under a root."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self._lock = threading.Lock()
        self._runs: dict[str, RunCache] = {}

    def _discover(self) -> dict[str, Path]:
        discovered: dict[str, Path] = {}

        def add(directory: Path, run_id: str) -> bool:
            for name in ("events.jsonl", "benchmark.json"):
                source = directory / name
                if source.is_file():
                    discovered[run_id] = source
                    return True
            return False

        if add(self.root, self.root.name):
            return discovered
        try:
            entries = sorted(self.root.iterdir())
        except OSError:
            return discovered
        for entry in entries:
            if entry.is_dir() and not add(entry, entry.name):
                for side in ("base", "cand"):
                    add(entry / side, f"{entry.name}/{side}")
        return discovered

    def list_runs(self) -> list[dict[str, Any]]:
        now = time.time()
        with self._lock:
            discovered = self._discover()
            for stale in set(self._runs) - set(discovered):
                del self._runs[stale]
            for run_id, path in discovered.items():
                cache = self._runs.get(run_id)
                if cache is None or cache.path != path:
                    cache = RunCache(run_id=run_id, path=path)
                    self._runs[run_id] = cache
                cache.refresh()
            rows = [cache.summary_payload(now) for cache in self._runs.values()]
        rows.sort(key=lambda r: (r["updated_at"], r["id"]), reverse=True)
        return rows

    def get_series(self, run_ids: list[str], *, max_points: int | None = 1500) -> dict[str, Any]:
        with self._lock:
            discovered = self._discover()
            result: dict[str, Any] = {}
            for run_id in run_ids:
                path = discovered.get(run_id)
                if path is None:
                    continue
                cache = self._runs.get(run_id)
                if cache is None or cache.path != path:
                    cache = RunCache(run_id=run_id, path=path)
                    self._runs[run_id] = cache
                if cache.refresh():
                    result[run_id] = cache.series_payload(max_points=max_points)
            return result

    def get_model_preview(self, run_id: str) -> bytes | None:
        from autospire.training.dashboard_publish import render_model_graph_bytes

        with self._lock:
            discovered = self._discover()
            path = discovered.get(run_id)
            if path is None:
                return None
            cache = self._runs.get(run_id)
            if cache is None or cache.path != path:
                cache = RunCache(run_id=run_id, path=path)
                self._runs[run_id] = cache
            cache.refresh()
            model_cfg = cache.model_configuration
            config = dict(cache.config)
            run_dir = path.parent
        reflected_path = run_dir / "model-graph.json"
        if reflected_path.is_file():
            try:
                return reflected_path.read_bytes()
            except OSError:
                pass
        if model_cfg is None:
            model_json = run_dir / "checkpoints" / "model.json"
            if model_json.is_file():
                try:
                    loaded = json.loads(model_json.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        model_cfg = loaded
                except (OSError, ValueError):
                    model_cfg = None
        if model_cfg is None:
            return None
        vocab_sizes: tuple[int, int] | None = None
        ckpt_dir = run_dir / "checkpoints"
        if ckpt_dir.is_dir():
            rounds = sorted(
                (p for p in ckpt_dir.iterdir() if p.is_dir() and p.name.startswith("round-")),
                key=lambda p: int(p.name[6:]) if p.name[6:].isdigit() else -1,
                reverse=True,
            )
            for rdir in rounds:
                manifest_path = rdir / "checkpoint.json"
                if manifest_path.is_file():
                    try:
                        from autospire.representation.preview import preview_vocabulary_sizes

                        vocab_sizes = preview_vocabulary_sizes(rdir, include_critic=True)
                        break
                    except (OSError, ValueError):
                        pass
        if vocab_sizes is None:
            ts = config.get("vocabulary_size")
            mc = config.get("critic_move_count")
            if type(ts) is int and ts >= 1 and type(mc) is int and mc >= 0:
                vocab_sizes = (ts, mc)
        try:
            return render_model_graph_bytes(model_cfg, run_id, vocabulary_sizes=vocab_sizes)
        except ValueError:
            return None


class _DashboardServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], store: RunStore) -> None:
        self.store = store
        super().__init__(server_address, _DashboardHandler)


def dispatch_get(store: RunStore, raw_path: str) -> tuple[HTTPStatus, str, bytes]:
    parsed = urlparse(raw_path)
    if parsed.path in ("/", "/index.html"):
        return HTTPStatus.OK, "text/html; charset=utf-8", _UI_HTML_PATH.read_bytes()
    if parsed.path == "/dashboard-config.json":
        return HTTPStatus.OK, "application/json; charset=utf-8", DASHBOARD_CONFIG_PATH.read_bytes()
    if parsed.path == "/api/runs":
        payload = {"root": str(store.root), "server_time": time.time(), "runs": store.list_runs()}
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return HTTPStatus.OK, "application/json; charset=utf-8", body
    if parsed.path == "/api/series":
        qs = parse_qs(parsed.query)
        raw_runs = qs.get("runs", [""])[0]
        run_ids = [item.strip() for item in raw_runs.split(",") if item.strip()]
        max_points: int | None = 1500
        if "max_points" in qs:
            try:
                mp = int(qs["max_points"][0])
                max_points = max(100, min(mp, 10_000)) if mp > 0 else None
            except ValueError:
                max_points = 1500
        payload = {"series": store.get_series(run_ids, max_points=max_points)}
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return HTTPStatus.OK, "application/json; charset=utf-8", body
    if parsed.path.startswith("/api/model-preview/") and parsed.path.endswith(".json"):
        run_id = unquote(parsed.path[len("/api/model-preview/"):-len(".json")])
        preview = store.get_model_preview(run_id) if run_id and ".." not in run_id else None
        if preview is None:
            body = json.dumps({"error": "Model preview not available"}, separators=(",", ":"), allow_nan=False).encode("utf-8")
            return HTTPStatus.NOT_FOUND, "application/json; charset=utf-8", body
        return HTTPStatus.OK, "application/json; charset=utf-8", preview
    if parsed.path == "/api/checkpoints" or parsed.path == "/api/checkpoint-file":
        body = json.dumps(
            {"error": "Checkpoint download is available on S3/R2 dashboard deployments"},
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return HTTPStatus.NOT_FOUND, "application/json; charset=utf-8", body
    body = json.dumps({"error": "Not found"}, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return HTTPStatus.NOT_FOUND, "application/json; charset=utf-8", body


class _DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

    def do_HEAD(self) -> None:
        assert isinstance(self.server, _DashboardServer)
        status, content_type, payload = dispatch_get(self.server.store, self.path)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def do_GET(self) -> None:
        assert isinstance(self.server, _DashboardServer)
        status, content_type, payload = dispatch_get(self.server.store, self.path)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)


def create_dashboard_server(
    root: Path | None = None, *, host: str = "127.0.0.1", port: int = 7860,
) -> _DashboardServer:
    resolved = (root or Path(os.environ.get("AUTOSPIRE_RUNS_DIR") or _DEFAULT_ROOT)).resolve()
    return _DashboardServer((host, port), RunStore(resolved))


def serve_dashboard(
    root: Path | None = None, *, host: str = "127.0.0.1", port: int = 7860, open_browser: bool = False,
) -> None:
    server = create_dashboard_server(root, host=host, port=port)
    actual_host, actual_port = server.server_address[:2]
    display_host = "127.0.0.1" if actual_host == "0.0.0.0" else actual_host
    url = f"http://{display_host}:{actual_port}/"
    print(f"AutoSpire Dashboard: {url} (dir={server.store.root})", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    finally:
        server.server_close()
