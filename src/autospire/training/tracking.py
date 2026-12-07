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
from autospire.training._labels import character_label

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
    "learning_rate_schedule", "warmup_updates", "decay_updates", "min_learning_rate_ratio",
    "max_grad_norm", "max_policy_lag", "rollout_characters",
)
_REMOTE_VARIABLES = (
    "TRACKIO_SPACE_ID", "TRACKIO_SERVER_URL", "TRACKIO_WEBHOOK_URL",
    "TRACKIO_BUCKET_ID", "TRACKIO_DATASET_ID", "TRACKIO_WRITE_TOKEN",
)

type _Metrics = dict[str, int | float]


class _Run(Protocol):
    def log(self, metrics: _Metrics, *, step: int) -> None: ...

    def log_system(self, metrics: _Metrics) -> None: ...

    def finish(self) -> None: ...


class TrainingTracking:
    def __init__(self) -> None:
        self._run: _Run | None = None
        self._writer: Thread | None = None
        self._points: Queue[tuple[int, _Metrics, _Metrics]] = Queue(maxsize=32)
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
                if kind == "rloo_round_committed":
                    metrics, system_metrics = _round_metrics(event)
                else:
                    metrics, system_metrics = _evaluation_metrics(event), {}
                self._points.put_nowait((cast(int, event["round"]), metrics, system_metrics))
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
                    step, metrics, system_metrics = self._points.get()
                    run.log(metrics, step=step)
                    if system_metrics:
                        run.log_system(system_metrics)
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


def _numeric_fields(event: dict[str, object], *keys: str) -> _Metrics:
    return {
        key: value for key in keys
        if type(value := event.get(key)) is int or (isinstance(value, float) and isfinite(value))
    }


def _scalars(event: dict[str, object], group: str, *keys: str) -> _Metrics:
    return {f"{group}/{key}": value for key, value in _numeric_fields(event, *keys).items()}


def _progress_charts(
    event: dict[str, object], group: str, *, valid_key: str = "valid_runs", total_key: str = "planned_runs",
) -> _Metrics:
    series = ""
    if isinstance(character := event.get("character"), str):
        group = f"{group}/{character_label(character)}"
        ascension = event.get("ascension")
        if ascension is None:
            ascension = event.get("target_ascension")
        if ascension is not None:
            series = f"A{ascension} "
    labels = {
        "mean_floors_reached": "平均层数", "max_floors_reached": "最高层数",
        "wins": "通关局数", "act1_boss_wins": "首幕首领胜场", valid_key: "有效局数", total_key: "计划局数",
    }
    values = _numeric_fields(event, *labels)
    metrics = {f"{group}/{series}{labels[key]}": value for key, value in values.items()}
    if (valid := values.get(valid_key, 0)) > 0 and (wins := values.get("wins")) is not None:
        metrics[f"{group}/{series}通关率"] = wins / valid
    return metrics


def _outcome_rates(metrics: _Metrics, group: str, valid_key: str) -> None:
    valid_runs = metrics.get(f"{group}/{valid_key}", 0)
    if valid_runs > 0 and (wins := metrics.get(f"{group}/wins")) is not None:
        metrics[f"{group}/win_rate"] = wins / valid_runs
    known_progress = metrics.get(f"{group}/known_scores", valid_runs)
    if known_progress > 0 and (boss_wins := metrics.get(f"{group}/act1_boss_wins")) is not None:
        metrics[f"{group}/act1_boss_win_rate"] = boss_wins / known_progress


def _round_metrics(event: dict[str, object]) -> tuple[_Metrics, _Metrics]:
    summary = event["summary"]
    assert isinstance(summary, dict)
    metrics = (
        _scalars(summary, "train", "policy_loss", "difference_loss",
                 "difference_grad_cos", "difference_grad_conflict_fraction",
                 "difference_grad_raw_ratio", "difference_grad_effective_ratio",
                 "mean_within_group_score_sd",
                 "mean_abs_advantage", "nonzero_advantage_fraction", "policy_active_decision_fraction",
                 "gradient_norm", "clip_scale", "learning_rate", "adamw_learning_rate",
                 "critic_value_loss", "critic_explained_variance", "critic_decisions",
                 "critic_combat_value_loss", "critic_combat_survival_loss", "critic_combat_explained_variance", "critic_combat_decisions",
                 "critic_between_combat_value_loss", "critic_between_combat_explained_variance",
                 "critic_between_combat_decisions")
        | _scalars(summary, "rollout", "planned_runs", "valid_runs", "wins", "act1_boss_wins", "mean_progress",
                   "eligible_groups", "tied_groups", "min_valid_group_size")
        | _progress_charts(summary, "训练进度")
    )
    _outcome_rates(metrics, "rollout", "valid_runs")
    for opening in cast(list[dict[str, object]], summary.get("by_opening", [])):
        metrics.update(_progress_charts(opening, "分角色训练"))
    system_metrics = (
        _scalars(summary, "system", "capture_seconds", "update_seconds")
        | _scalars(event, "system", "committed_policy_decisions", "committed_policy_decisions_per_second",
                   "round_wall_seconds", "commit_interval_seconds", "capture_update_overlap_seconds",
                   "checkpoint_wall_seconds", "round_peak_mlx_active_bytes",
                   "behavior_optimizer_updates", "optimizer_updates", "policy_lag",
                   "peak_mlx_active_bytes", "mlx_active_bytes", "mlx_cache_bytes")
    )
    return metrics, system_metrics


def _evaluation_metrics(event: dict[str, object]) -> _Metrics:
    group = "eval"
    if (character := event.get("character")) is not None:
        group = f"{group}/{character}"
        ascension = event.get("ascension")
        if ascension is None:
            ascension = event.get("target_ascension")
        if ascension is not None:
            group = f"{group}/A{ascension}"
    metrics = _scalars(event, group, "attempts", "verified_terminal_runs", "known_scores", "wins", "act1_boss_wins",
                       "mean_remaining_progress")
    _outcome_rates(metrics, group, "verified_terminal_runs")
    metrics.update(_progress_charts(event, "留出评估", valid_key="verified_terminal_runs", total_key="attempts"))
    return metrics
