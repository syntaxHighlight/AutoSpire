"""S3/R2 dashboard snapshot publisher for live training runs and archived benchmarks."""

from __future__ import annotations

import gzip
import json
import sys
import threading
import time
import zlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from autospire.storage import S3Backend, StorageError, dashboard_run_key
from autospire.training import DASHBOARD_EVENT_TYPES
from autospire.training.run_metrics import RunCache


def resolve_model_preview_inputs(
    run_dir: Path,
    model_configuration: dict[str, Any] | None,
    config: Mapping[str, Any],
) -> tuple[dict[str, Any], tuple[int, int] | None] | None:
    """Resolve model configuration and vocabulary dimensions from cache, checkpoints, or config."""
    model_cfg = model_configuration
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
    return model_cfg, vocab_sizes


def render_model_graph_bytes(
    model_configuration: dict[str, Any],
    title: str,
    *,
    vocabulary_sizes: tuple[int, int] | None = None,
) -> bytes:
    """Render a structured model architecture JSON graph from a model configuration dictionary."""
    from autospire.config import ModelConfig
    from autospire.representation.preview import render_model_preview

    config = ModelConfig.from_json(model_configuration)
    return render_model_preview(config, title, training=True, vocabulary_sizes=vocabulary_sizes).encode("utf-8")


def publish_model_preview_from_remote(backend: S3Backend, experiment: str) -> bool:
    """Render and upload dashboard/models/<key>.json from an experiment's S3 checkpoints."""
    raw_model = backend.read_bytes_optional(f"experiments/{experiment}/checkpoints/model.json")
    if raw_model is None:
        return False
    model_cfg = json.loads(raw_model.decode("utf-8"))
    if not isinstance(model_cfg, dict):
        return False
    vocab_sizes: tuple[int, int] | None = None
    prefixes = backend.list_prefixes(f"experiments/{experiment}/checkpoints")
    ckpt_rounds: list[tuple[int, str]] = []
    for round_dir in prefixes:
        if round_dir.startswith("round-") and round_dir[6:].isdigit():
            ckpt_rounds.append((int(round_dir[6:]), f"experiments/{experiment}/checkpoints/{round_dir}/checkpoint.json"))
    if ckpt_rounds:
        ckpt_rounds.sort(reverse=True)
        for _, ckpt_key in ckpt_rounds:
            raw_ckpt = backend.read_bytes_optional(ckpt_key)
            if raw_ckpt is None:
                continue
            manifest = json.loads(raw_ckpt.decode("utf-8"))
            vocab = manifest.get("vocabulary") if isinstance(manifest, dict) else None
            if isinstance(vocab, dict):
                ts = vocab.get("tableSize")
                mc = vocab.get("criticMoveCount")
                if type(ts) is int and ts >= 1 and type(mc) is int and mc >= 0:
                    vocab_sizes = (ts, mc)
                    break
    payload = render_model_graph_bytes(model_cfg, experiment, vocabulary_sizes=vocab_sizes)
    key = dashboard_run_key(experiment)
    backend.upload_bytes(payload, f"dashboard/models/{key}.json")
    return True


def publish_benchmark_snapshot(backend: S3Backend, name: str, directory: Path) -> None:
    """Publish a compact dashboard snapshot for an archived benchmark directory."""
    source = directory / "events.jsonl"
    if not source.is_file():
        source = directory / "benchmark.json"
    if not source.is_file():
        return
    key = dashboard_run_key("bench", name)
    cache = RunCache(run_id=key, path=source)
    if not cache.refresh():
        return
    now = time.time()
    summary = cache.summary_payload(now)
    summary["name"] = f"bench/{name}"
    summary["path"] = backend.target(f"bench/{name}")
    series = cache.series_payload(max_points=None)
    backend.upload_json(series, f"dashboard/runs/{key}.json.gz", gzip_compress=True)
    backend.upload_json(summary, f"dashboard/meta/{key}.json")


class DashboardPublisher:
    """Non-blocking background publisher that mirrors compact columnar dashboard snapshots to S3/R2."""

    def __init__(
        self,
        backend: S3Backend,
        experiment: str,
        run_id: str,
        directory: Path,
        *,
        display_path: str | None = None,
        every_rounds: int = 32,
        max_interval_seconds: float = 180.0,
        debounce_seconds: float = 2.0,
        seed_existing: bool = True,
    ) -> None:
        self.backend = backend
        self.experiment = experiment
        self.run_id = run_id
        self.key = dashboard_run_key(experiment) if experiment else dashboard_run_key("", run_id)
        self.directory = directory
        self.display_path = display_path
        self.every_rounds = max(0, int(every_rounds))
        self.max_interval_seconds = max(0.0, float(max_interval_seconds))
        self.debounce_seconds = max(0.0, float(debounce_seconds))
        self.seed_existing = seed_existing
        self._lock = threading.Lock()
        self._wakeup = threading.Event()
        self._stop = False
        self._dirty = False
        self._force = False
        self._force_deadline: float | None = None
        self._force_first_at: float | None = None
        self._last_publish_monotonic: float = 0.0
        self._model_preview_uploaded: bool = False
        self._last_published_stamp: tuple[int, int, int, tuple[tuple[str, tuple[int, int, int]], ...]] | None = None
        self._thread: threading.Thread | None = None
        self._cache: RunCache | None = None

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, name="dashboard-publisher", daemon=True)
        self._thread.start()

    def notify_event(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind not in DASHBOARD_EVENT_TYPES:
            return
        if kind == "rloo_round_committed":
            step = event.get("round")
            by_round = self.every_rounds > 0 and type(step) is int and step > 0 and step % self.every_rounds == 0
            by_time = (
                self.max_interval_seconds > 0.0
                and self._last_publish_monotonic > 0.0
                and (time.monotonic() - self._last_publish_monotonic) >= self.max_interval_seconds
            )
            if by_round or by_time:
                self.notify(force=False)
        else:
            self.notify(force=True)

    def notify(self, *, force: bool = False) -> None:
        now = time.monotonic()
        with self._lock:
            self._dirty = True
            if force:
                self._force = True
                if self.debounce_seconds > 0.0:
                    if self._force_first_at is None:
                        self._force_first_at = now
                    self._force_deadline = min(
                        now + self.debounce_seconds,
                        self._force_first_at + self.debounce_seconds * 5.0,
                    )
                else:
                    self._force_deadline = now
        self._wakeup.set()

    def close(self) -> None:
        with self._lock:
            self._stop = True
            self._dirty = True
            self._force = True
            self._force_deadline = None
            self._force_first_at = None
        self._wakeup.set()
        if self._thread is not None:
            self._thread.join(timeout=60.0)
            self._thread = None
        else:
            try:
                self._publish_once()
            except (OSError, StorageError, ValueError) as error:
                print(f"[storage] dashboard snapshot upload failed: {error}", file=sys.stderr, flush=True)

    def _loop(self) -> None:
        while True:
            self._wakeup.clear()
            with self._lock:
                stopping = self._stop
                dirty = self._dirty
                force = self._force
                force_deadline = self._force_deadline
            now = time.monotonic()
            should_publish = False
            wait_timeout: float | None = None
            if stopping:
                should_publish = dirty
            elif not dirty:
                wait_timeout = None
            elif force:
                if force_deadline is None or now >= force_deadline:
                    should_publish = True
                else:
                    wait_timeout = max(0.01, force_deadline - now)
            else:
                should_publish = True

            if not should_publish:
                if stopping:
                    return
                self._wakeup.wait(timeout=wait_timeout)
                continue

            with self._lock:
                self._dirty = False
                self._force = False
                self._force_deadline = None
                self._force_first_at = None
            try:
                self._publish_once()
            except (OSError, StorageError, ValueError) as error:
                print(f"[storage] dashboard snapshot upload failed: {error}", file=sys.stderr, flush=True)
            if stopping:
                return

    def _publish_once(self) -> None:
        events_path = self.directory / "events.jsonl"
        if not events_path.is_file():
            return
        if self._cache is None:
            cache = RunCache(run_id=self.key, path=events_path)
            run_key = f"dashboard/runs/{self.key}.json.gz"
            if self.seed_existing and self.experiment and (raw_gz := self.backend.read_bytes_optional(run_key)) is not None:
                prior_meta: Any = None
                meta_key = f"dashboard/meta/{self.key}.json"
                raw_meta = self.backend.read_bytes_optional(meta_key)
                try:
                    prior_series = json.loads(gzip.decompress(raw_gz).decode("utf-8"))
                    if raw_meta is not None:
                        prior_meta = json.loads(raw_meta.decode("utf-8"))
                    if isinstance(prior_series, dict):
                        cache.seed_from_snapshot(prior_series, prior_meta if isinstance(prior_meta, dict) else None)
                except (ValueError, KeyError, TypeError, gzip.BadGzipFile, zlib.error, EOFError):
                    pass
            self._cache = cache
        if not self._cache.refresh():
            return
        stamp = (
            self._cache.dev,
            self._cache.ino,
            self._cache.offset,
            tuple(sorted(self._cache.archive_stats.items())),
        )
        if stamp == self._last_published_stamp:
            if not self._model_preview_uploaded:
                self._try_upload_model_preview()
            return
        now = time.time()
        summary = self._cache.summary_payload(now)
        summary["name"] = self.experiment or self.run_id
        summary["experiment"] = self.experiment
        summary["path"] = self.display_path or self.backend.target(f"experiments/{self.experiment}/runs/{self.run_id}")
        summary["dashboard_every_rounds"] = self.every_rounds
        summary["dashboard_max_interval_s"] = self.max_interval_seconds
        series = self._cache.series_payload(max_points=None)
        self.backend.upload_json(series, f"dashboard/runs/{self.key}.json.gz", gzip_compress=True)
        self.backend.upload_json(summary, f"dashboard/meta/{self.key}.json")
        self._last_publish_monotonic = time.monotonic()
        self._last_published_stamp = stamp
        if not self._model_preview_uploaded:
            self._try_upload_model_preview()

    def _try_upload_model_preview(self) -> None:
        if self._cache is None:
            return
        reflected_path = self.directory / "model-graph.json"
        if reflected_path.is_file():
            try:
                self.backend.upload_bytes(reflected_path.read_bytes(), f"dashboard/models/{self.key}.json")
                self._model_preview_uploaded = True
                return
            except (OSError, StorageError):
                pass
        resolved = resolve_model_preview_inputs(
            self.directory, self._cache.model_configuration, self._cache.config,
        )
        if resolved is None:
            return
        model_cfg, vocab_sizes = resolved
        try:
            payload = render_model_graph_bytes(
                model_cfg, self.experiment or self.run_id, vocabulary_sizes=vocab_sizes,
            )
            self.backend.upload_bytes(payload, f"dashboard/models/{self.key}.json")
            self._model_preview_uploaded = True
        except (OSError, StorageError, ValueError):
            pass
