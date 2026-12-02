"""Publish committed RLOO metrics to local Trackio storage."""

from __future__ import annotations

import hashlib
import os
import sys
from contextlib import redirect_stdout
from contextvars import copy_context
from math import isfinite
from pathlib import Path
from queue import Full, Queue, ShutDown
from sqlite3 import Error as SQLiteError
from threading import Event, Thread
from types import TracebackType
from typing import Protocol, Self, cast
from warnings import catch_warnings, filterwarnings

from autospire.json_types import JSONObject, JSONValue
from autospire.runtime import require_free_threaded_runtime

_PROJECT = "autospire"
_EVENTS = ("rloo_started", "rloo_round_committed", "rloo_evaluation")
_CONFIG_FIELDS = (
    "experiment_id", "rounds", "completed_rounds", "groups_per_round", "group_size", "rollout_concurrency",
    "history_architecture", "optimizer", "training_seed", "learning_rate", "character", "ascension",
)
_OPTIONAL_CONFIG_FIELDS = (
    "critic_move_vocabulary_id", "critic_move_count", "critic_value_weight", "critic_credit_weight",
    "combat_lambda", "between_combat_lambda", "critic_warmup_rounds", "critic_value_reduction",
    "combat_credit_weight", "between_combat_credit_weight",
    "learning_rate_schedule", "warmup_updates", "decay_updates", "min_learning_rate_ratio", "muon_learning_rate",
    "max_grad_norm",
)
_REMOTE_VARIABLES = (
    "TRACKIO_SPACE_ID", "TRACKIO_SERVER_URL", "TRACKIO_WEBHOOK_URL",
    "TRACKIO_BUCKET_ID", "TRACKIO_DATASET_ID", "TRACKIO_WRITE_TOKEN",
)


class _Run(Protocol):
    def log(self, metrics: dict[str, int | float], *, step: int) -> None: ...

    def finish(self) -> None: ...


class TrainingTracking:
    def __init__(self) -> None:
        self._run: _Run | None = None
        self._writer: Thread | None = None
        self._points: Queue[tuple[int, dict[str, int | float]]] = Queue(maxsize=32)
        self._failed = Event()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        if self._writer is not None:
            self._points.shutdown()
            self._writer.join(timeout=5)
            if self._writer.is_alive():
                _report("local tracking timed out while delivering metrics")
                return
            assert self._run is not None
            try:
                with redirect_stdout(sys.stderr):
                    self._run.finish()
            except (OSError, SQLiteError) as error:
                _report(f"could not finish the local run: {error}")

    def handle(self, event: JSONValue) -> None:
        if self._failed.is_set() or not isinstance(event, dict) or (kind := event.get("type")) not in _EVENTS:
            return
        try:
            if kind == "rloo_started":
                with redirect_stdout(sys.stderr), catch_warnings():
                    filterwarnings("default", module=r"trackio(\.|$)")
                    # Trackio also registers an atexit handler for its context's active run.
                    self._run = copy_context().run(_start_run, event)
                self._writer = Thread(target=self._write, args=(self._run,), name="trackio-metrics", daemon=True)
                self._writer.start()
            elif self._run is not None:
                metrics = _round_metrics(event) if kind == "rloo_round_committed" else _evaluation_metrics(event)
                self._points.put_nowait((cast(int, event["round"]), metrics))
        except Full:
            self._failed.set()
            _report("local tracking queue is full. Further metrics are available in events.jsonl.")
        except (ImportError, OSError, SQLiteError) as error:
            self._failed.set()
            _report(f"local tracking stopped: {error}")

    def _write(self, run: _Run) -> None:
        # Trackio can briefly hold its run lock while flushing SQLite. Keep it off the trainer.
        with catch_warnings():
            # Trackio prints warnings to stdout if a warning is promoted to an exception.
            filterwarnings("default", module=r"trackio(\.|$)")
            try:
                while True:
                    step, metrics = self._points.get()
                    run.log(metrics, step=step)
            except ShutDown:
                return
            except (OSError, SQLiteError) as error:
                self._failed.set()
                _report(f"local tracking stopped: {error}")


def _start_run(event: JSONObject) -> _Run:
    # Trackio reads the storage directory during import and remote destinations during init.
    os.environ["TRACKIO_DIR"] = os.environ.get("TRACKIO_DIR") or str(Path.cwd() / ".local/trackio")
    os.environ["TRACKIO_STORAGE_MODE"] = "sqlite"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    os.environ["HF_TOKEN_PATH"] = os.devnull
    for key in (*_REMOTE_VARIABLES, "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(key, None)
    for key in tuple(os.environ):
        if key.startswith("HF_OIDC_"):
            del os.environ[key]
    try:
        import trackio
    finally:
        require_free_threaded_runtime()

    directory = Path(cast(str, event["experiment_dir"])).resolve()
    identity = os.fsencode(directory) + b"\0" + cast(str, event["experiment_id"]).encode()
    run_hash = hashlib.sha256(identity).hexdigest()[:10]
    return trackio.init(
        project=_PROJECT, name=f"{directory.name}-{run_hash}", resume="allow",
        config={
            **{key: event[key] for key in _CONFIG_FIELDS},
            **{key: event[key] for key in _OPTIONAL_CONFIG_FIELDS if key in event},
        },
        auto_log_cpu=False, auto_log_gpu=False, embed=False,
    )


def _report(message: str) -> None:
    print(f"Trackio: {message}", file=sys.stderr)


def _scalars(event: dict[str, object], group: str, *keys: str) -> dict[str, int | float]:
    return {
        f"{group}/{key}": value for key in keys
        if type(value := event.get(key)) is int or (isinstance(value, float) and isfinite(value))
    }


def _outcome_rates(metrics: dict[str, int | float], group: str, valid_key: str) -> None:
    valid_runs = metrics.get(f"{group}/{valid_key}", 0)
    if valid_runs > 0 and (wins := metrics.get(f"{group}/wins")) is not None:
        metrics[f"{group}/win_rate"] = wins / valid_runs
    known_progress = metrics.get(f"{group}/known_scores", valid_runs)
    if known_progress > 0 and (boss_wins := metrics.get(f"{group}/act1_boss_wins")) is not None:
        metrics[f"{group}/act1_boss_win_rate"] = boss_wins / known_progress


def _round_metrics(event: dict[str, object]) -> dict[str, int | float]:
    summary = event["summary"]
    assert isinstance(summary, dict)
    metrics = (
        _scalars(summary, "train", "policy_loss", "difference_loss", "mean_within_group_score_sd",
                 "mean_abs_advantage", "nonzero_advantage_fraction", "policy_active_decision_fraction",
                 "gradient_norm", "clip_scale", "learning_rate", "adamw_learning_rate",
                 "critic_value_loss", "critic_explained_variance", "critic_decisions",
                 "critic_combat_value_loss", "critic_combat_explained_variance", "critic_combat_decisions",
                 "critic_between_combat_value_loss", "critic_between_combat_explained_variance",
                 "critic_between_combat_decisions")
        | _scalars(summary, "rollout", "planned_runs", "valid_runs", "wins", "act1_boss_wins", "mean_progress",
                   "eligible_groups", "tied_groups", "min_valid_group_size")
        | _scalars(summary, "system", "capture_seconds", "update_seconds")
        | _scalars(event, "system", "committed_policy_decisions", "committed_policy_decisions_per_second",
                   "round_wall_seconds", "checkpoint_wall_seconds", "round_peak_mlx_active_bytes",
                   "peak_mlx_active_bytes", "mlx_active_bytes", "mlx_cache_bytes")
    )
    _outcome_rates(metrics, "rollout", "valid_runs")
    return metrics


def _evaluation_metrics(event: dict[str, object]) -> dict[str, int | float]:
    metrics = _scalars(event, "eval", "attempts", "verified_terminal_runs", "known_scores", "wins", "act1_boss_wins",
                       "mean_remaining_progress")
    _outcome_rates(metrics, "eval", "verified_terminal_runs")
    return metrics
