"""Incremental run metrics ingestion and compact columnar series cache for dashboard and S3 snapshots."""

from __future__ import annotations

import contextlib
import json
import threading
import time
from bisect import bisect_left
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from math import isfinite
from pathlib import Path
from typing import Any

from autospire.training import DASHBOARD_EVENT_TYPES, character_label

_GIB = float(1024**3)
_ACTIVE_WINDOW_SECONDS = 900.0
DASHBOARD_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs/dashboard.json"


@lru_cache(maxsize=1)
def _default_dashboard_config() -> dict[str, Any]:
    return json.loads(DASHBOARD_CONFIG_PATH.read_text(encoding="utf-8"))


_METRICS_CFG = _default_dashboard_config()["metrics"]
_GPU_FIELDS: tuple[str, ...] = tuple(_METRICS_CFG["gpu"])
_OPTIMIZATION_FIELDS: tuple[tuple[str, str], ...] = tuple((src, dst) for src, dst in _METRICS_CFG["optimization"])
_CRITIC_FIELDS: tuple[tuple[str, str], ...] = tuple((src, dst) for src, dst in _METRICS_CFG["critic"])
_SIGNAL_FIELDS: tuple[tuple[str, str], ...] = tuple((src, dst) for src, dst in _METRICS_CFG["signal"])
_BOOTSTRAP_FIELDS: tuple[tuple[str, str], ...] = tuple((src, dst) for src, dst in _METRICS_CFG.get("bootstrap", ()))
_NAMESPACE_RULES: tuple[tuple[str, tuple[str, ...]], ...] = tuple(
    (rule["namespace"], tuple(rule["keywords"])) for rule in _METRICS_CFG["namespace_rules"]
)

# Byte markers checked before json.loads so ~83% of lines (rloo_group) are skipped cheaply.
_INTERESTING_EVENT_MARKERS = tuple(dict.fromkeys(f'"{kind}"'.encode() for kind in DASHBOARD_EVENT_TYPES))

_HANDLED_SUMMARY_KEYS = frozenset({
    "mean_floors_reached", "max_floors_reached", "mean_return",
    "mean_native_progress", "valid_runs", "planned_runs",
    "wins", "act1_boss_wins", "act2_boss_wins", "eligible_groups", "tied_groups", "terminal_runs", "budget_exhausted",
    "capture_seconds", "update_seconds", "cpu_utilization", "gpu", "credit_diagnostics", "by_opening",
    "did_update", "optimizer_updates", "round",
    *(src for src, _ in (*_OPTIMIZATION_FIELDS, *_CRITIC_FIELDS, *_SIGNAL_FIELDS, *_BOOTSTRAP_FIELDS)),
})

_IGNORED_STARTED_KEYS = frozenset({
    "type", "timestamp", "experiment", "run_id", "learner_session", "model_configuration",
    "vocabulary", "started_at", "device", "checkpoint", "restored_from", "resumed_from",
    "completed_rounds", "completed_updates", "policy_id", "mode", "commit", "adjustment_note",
})

_NON_DIFF_CONFIG_KEYS = frozenset({
    "experiment_dir", "elapsed_seconds", "optimizer_updates", "critic_move_vocabulary_id",
})


def _diff_configs(previous: dict[str, Any] | None, current: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute sorted parameter diff entries between consecutive training segments."""
    if not previous:
        return []
    changes: list[dict[str, Any]] = []
    for key in sorted(set(previous) | set(current)):
        if key in _NON_DIFF_CONFIG_KEYS:
            continue
        before = previous.get(key)
        after = current.get(key)
        if before != after:
            changes.append({"key": key, "before": before, "after": after})
    return changes


def _infer_metric_namespace(key: str) -> str:
    lower = key.lower()
    for namespace, keywords in _NAMESPACE_RULES:
        if any(tok in lower for tok in keywords):
            return namespace
    return "extra"


def _extract_model_scale(model_cfg: object) -> dict[str, Any]:
    if not isinstance(model_cfg, dict):
        return {}
    from autospire.config import _expand_layer_letters, parse_scene_schedule

    out: dict[str, Any] = {}
    width = model_cfg.get("width")
    heads = model_cfg.get("heads")
    layers: int | None = None
    scene_layers = model_cfg.get("sceneLayers")
    if isinstance(scene_layers, str) and scene_layers.strip():
        try:
            actor_layers = parse_scene_schedule(scene_layers)
            layers = len(actor_layers)
        except ValueError:
            layers = None
    if layers is not None:
        out["model_layers"] = layers
    if type(width) is int and width > 0:
        out["model_width"] = width
    if type(heads) is int and heads > 0:
        out["model_heads"] = heads
    experts = model_cfg.get("characterExperts")
    if isinstance(experts, dict) and isinstance(experts.get("layers"), str):
        with contextlib.suppress(ValueError):
            out["model_moe_layers"] = len(
                _expand_layer_letters(experts["layers"], field_name="characterExperts.layers")
            )
    scene_experts = model_cfg.get("sceneExperts")
    if isinstance(scene_experts, dict) and isinstance(scene_experts.get("layers"), str):
        with contextlib.suppress(ValueError):
            out["model_scene_moe_layers"] = len(
                _expand_layer_letters(scene_experts["layers"], field_name="sceneExperts.layers")
            )
    critic = model_cfg.get("critic")
    if isinstance(critic, dict) and type(critic.get("layers")) is int and critic["layers"] > 0:
        out["model_critic_layers"] = critic["layers"]
    parts = []
    if layers is not None:
        parts.append(f"L{layers}")
    if "model_width" in out:
        parts.append(f"D{out['model_width']}")
    if "model_heads" in out:
        parts.append(f"H{out['model_heads']}")
    if parts:
        out["model_spec"] = "·".join(parts)
    return out


def _finite(value: object) -> float | None:
    if type(value) is int:
        return float(value)
    if isinstance(value, float) and isfinite(value):
        return value
    return None


def _is_finite_number(value: object) -> bool:
    return type(value) is int or (isinstance(value, float) and isfinite(value))


def _sanitize_config_scalar(value: object) -> tuple[bool, str | int | float | bool | None]:
    if isinstance(value, (bool, str)) or type(value) is int:
        return True, value
    if isinstance(value, float):
        finite_val = _finite(value)
        return (finite_val is not None), finite_val
    return False, None


def _sanitize_config_list(items: list[Any]) -> list[str | int | float | bool] | None:
    sanitized: list[str | int | float | bool] = []
    for item in items:
        ok, clean = _sanitize_config_scalar(item)
        if not ok or clean is None:
            return None
        sanitized.append(clean)
    return sanitized


def _downsample_indices(length: int, max_points: int | None, values: Sequence[float | None] | None = None) -> list[int]:
    if max_points is None or max_points < 2 or length <= max_points:
        return list(range(length))
    if values is not None and len(values) == length:
        finite_pts: list[tuple[int, float]] = []
        for i, v in enumerate(values):
            fv = _finite(v)
            if fv is not None:
                finite_pts.append((i, fv))
        if len(finite_pts) > max_points:
            if max_points == 2:
                return [finite_pts[0][0], finite_pts[-1][0]]
            # Largest-Triangle-Three-Buckets (LTTB) preserves peaks and trend shape.
            selected: list[int] = [finite_pts[0][0]]
            bucket_size = (len(finite_pts) - 2) / (max_points - 2)
            a_idx, a_val = finite_pts[0]
            for bucket in range(max_points - 2):
                start = int(bucket * bucket_size) + 1
                end = min(int((bucket + 1) * bucket_size) + 1, len(finite_pts) - 1)
                next_start = end
                next_end = min(int((bucket + 2) * bucket_size) + 1, len(finite_pts))
                if next_start < next_end:
                    avg_x = sum(p[0] for p in finite_pts[next_start:next_end]) / (next_end - next_start)
                    avg_y = sum(p[1] for p in finite_pts[next_start:next_end]) / (next_end - next_start)
                else:
                    avg_x, avg_y = finite_pts[-1]
                best_area = -1.0
                best_i, best_v = finite_pts[start]
                for idx, val in finite_pts[start:end]:
                    area = abs((a_idx - avg_x) * (val - a_val) - (a_idx - idx) * (avg_y - a_val))
                    if area > best_area:
                        best_area = area
                        best_i, best_v = idx, val
                if best_i != selected[-1]:
                    selected.append(best_i)
                a_idx, a_val = best_i, best_v
            last_finite_idx = finite_pts[-1][0]
            if selected[-1] != last_finite_idx:
                selected.append(last_finite_idx)
            return selected
    step = (length - 1) / (max_points - 1)
    indices = [round(i * step) for i in range(max_points - 1)]
    indices.append(length - 1)
    # Deduplicate while preserving order
    deduped: list[int] = []
    last = -1
    for idx in indices:
        if idx != last:
            deduped.append(idx)
            last = idx
    return deduped


def _round_base_endpoints(
    length: int,
    max_points: int,
    primary_values: Sequence[float | None] | None,
) -> tuple[int, int]:
    if primary_values is not None and len(primary_values) == length:
        first_idx: int | None = None
        last_idx = -1
        finite_count = 0
        for i, v in enumerate(primary_values):
            if _is_finite_number(v):
                if first_idx is None:
                    first_idx = i
                last_idx = i
                finite_count += 1
        if finite_count > max_points and first_idx is not None:
            return first_idx, last_idx
    return 0, length - 1


def _downsample_round_indices(
    length: int,
    max_points: int | None,
    round_metrics: Mapping[str, Sequence[float | None]],
    train_chars: Mapping[str, Mapping[str, Sequence[float | None]]] | None = None,
) -> list[int]:
    if max_points is None or max_points < 2 or length <= max_points:
        return list(range(length))
    primary = round_metrics.get("core/mean_floors")
    base_first, base_last = _round_base_endpoints(length, max_points, primary)
    pinned: set[int] = {base_first, base_last}
    pin_budget = max_points - len(pinned)

    # Keep first/last valid points of sparse series within the point budget.
    # Sparser series (fewer finite points) take priority, breaking ties deterministically
    # by group (round_metrics before train_chars) and column name.
    columns: list[tuple[int, int, str, int, int]] = []

    def _scan_column(group_order: int, name: str, values: Sequence[float | None]) -> None:
        limit = min(len(values), length)
        first_idx: int | None = None
        last_idx = -1
        count = 0
        for i in range(limit):
            if _is_finite_number(values[i]):
                if first_idx is None:
                    first_idx = i
                last_idx = i
                count += 1
        if count > 0 and first_idx is not None:
            columns.append((count, group_order, name, first_idx, last_idx))

    for key in sorted(round_metrics):
        _scan_column(0, key, round_metrics[key])
    if train_chars is not None:
        for field_name in sorted(train_chars):
            bag = train_chars[field_name]
            for char_name in sorted(bag):
                _scan_column(1, f"{field_name}/{char_name}", bag[char_name])

    columns.sort()
    extra_pins: list[int] = []
    # Tier 1: retain the latest valid point for each series so late-stage metrics survive.
    for _, _, _, _, last_idx in columns:
        if len(extra_pins) >= pin_budget:
            break
        if last_idx not in pinned:
            pinned.add(last_idx)
            extra_pins.append(last_idx)
    # Tier 2: retain the earliest valid point while budget remains.
    for _, _, _, first_idx, _ in columns:
        if len(extra_pins) >= pin_budget:
            break
        if first_idx not in pinned:
            pinned.add(first_idx)
            extra_pins.append(first_idx)

    remaining = max_points - len(extra_pins)
    base_indices = _downsample_indices(length, remaining, primary)
    if not extra_pins:
        return base_indices
    return sorted(set(base_indices) | set(extra_pins))


_CURRICULUM_FIELDS = (
    "next_ascension", "attempts", "win_rate", "forced_by_win_rate", "passed",
    "consecutive_passes", "promoted", "in_backoff", "peak_eval_win_rate", "promoted_round",
    "plateau_state", "plateau_stagnant_evals", "plateau_adapter_reset",
    "reasons", "cascade",
)
_TRAIN_CHAR_FIELDS = ("floors", "win_rate", "boss_rate", "boss2_rate", "share")
_CHAR_EVAL_FIELDS = (
    "valid", "wins", "boss_wins", "boss2_wins", "known",
    "mean_floors", "max_floors", "progress", "ascension",
    "attempts", "budget_exhausted",
)


def _append_aligned(store: dict[str, list[float | None]], key: str, value: float | None, index: int) -> None:
    series = store.get(key)
    if series is None:
        series = [None] * index
        store[key] = series
    elif len(series) < index:
        series.extend([None] * (index - len(series)))
    series.append(value)


@dataclass
class _CharEvalEntry:
    valid: float | None = None
    wins: float | None = None
    boss_wins: float | None = None
    boss2_wins: float | None = None
    known: float | None = None
    mean_floors: float | None = None
    max_floors: float | None = None
    progress: float | None = None
    ascension: float | None = None
    attempts: float | None = None
    budget_exhausted: float | None = None


@dataclass
class RunCache:
    run_id: str
    path: Path
    dev: int = 0
    ino: int = 0
    offset: int = 0
    mtime: float = 0.0
    size: int = 0
    config: dict[str, Any] = field(default_factory=dict)
    model_configuration: dict[str, Any] | None = None
    round_steps: list[int] = field(default_factory=list)
    round_elapsed: list[float | None] = field(default_factory=list)
    round_metrics: dict[str, list[float | None]] = field(default_factory=dict)
    train_chars: dict[str, dict[str, list[float | None]]] = field(
        default_factory=lambda: {k: {} for k in _TRAIN_CHAR_FIELDS}
    )
    eval_char_entries: dict[int, dict[str | None, _CharEvalEntry]] = field(default_factory=dict)
    eval_mean_win_rates: dict[int, float | None] = field(default_factory=dict)
    # An empty table marks a curriculum evaluation while its promotion decisions are pending.
    eval_curriculum: dict[int, dict[str, dict[str, Any]]] = field(default_factory=dict)
    latest_kpi: dict[str, Any] = field(default_factory=dict)
    adjustments: list[dict[str, Any]] = field(default_factory=list)

    synced_round: int | None = None
    completed: bool = False
    completed_round: int | None = None
    benchmark: dict[str, Any] = field(default_factory=dict)
    gpu: dict[str, float | None] = field(default_factory=dict)
    archive_stats: dict[str, tuple[int, int, int]] = field(default_factory=dict)

    def reset(self, dev: int, ino: int) -> None:
        self.dev = dev
        self.ino = ino
        self.offset = 0
        self.synced_round = None
        self.completed = False
        self.completed_round = None
        self.config.clear()
        self.model_configuration = None
        self.round_steps.clear()
        self.round_elapsed.clear()
        self.round_metrics.clear()
        for store in self.train_chars.values():
            store.clear()
        self.eval_char_entries.clear()
        self.eval_mean_win_rates.clear()
        self.eval_curriculum.clear()
        self.latest_kpi.clear()
        self.adjustments.clear()

    def _refresh_archive(self, name: str) -> None:
        path = self.path.with_name(name)
        try:
            stat = path.stat()
            stamp = stat.st_ino, stat.st_size, stat.st_mtime_ns
            if self.archive_stats.get(name) == stamp:
                return
            data = json.loads(path.read_bytes())
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        self.archive_stats[name] = stamp
        if name == "gpu-summary.json":
            window = data.get("window")
            if isinstance(window, dict):
                self.gpu = {k: _finite(window.get(k)) for k in _GPU_FIELDS}
            return

        self.benchmark = {
            k: _finite(data.get(k)) for k in (
                "warmup_rounds", "measured_rounds", "drain_rounds", "committed_policy_decisions_per_second",
                "capture_decisions_per_second", "update_decisions_per_second",
            )
        }
        self.benchmark["opening_sha256"] = data.get("opening_sha256")
        config = data.get("configuration")
        if isinstance(config, dict):
            self.benchmark["group_size"] = _finite(config.get("group_size"))
            self.benchmark["groups_per_round"] = _finite(config.get("groups_per_round"))
        # Online events are richer and authoritative when both files are present.
        if self.path.name == "benchmark.json":
            self.reset(stat.st_dev, stat.st_ino)
            if isinstance(config, dict):
                self._ingest_started(config)
            rows = data.get("rounds")
            if isinstance(rows, list):
                for row in rows:
                    if isinstance(row, dict):
                        self._ingest_round({**row, "summary": row, "round_peak_device_active_bytes": row.get("round_peak_active_bytes")})
            evaluations = data.get("evaluations")
            if isinstance(evaluations, list):
                for event in evaluations:
                    if isinstance(event, dict):
                        self._ingest_evaluation(event)

    def seed_from_snapshot(self, series: dict[str, Any], meta: dict[str, Any] | None = None) -> None:
        """Restore historical series from a prior S3 dashboard snapshot before reading resumed events."""
        try:
            info = self.path.stat()
            self.dev, self.ino, self.offset = info.st_dev, info.st_ino, 0
        except OSError:
            pass
        r_steps = series.get("round_steps")
        if isinstance(r_steps, list):
            self.round_steps = [int(s) for s in r_steps]
            r_elapsed = series.get("round_elapsed")
            if isinstance(r_elapsed, list) and len(r_elapsed) == len(self.round_steps):
                self.round_elapsed = [_finite(v) for v in r_elapsed]
            else:
                self.round_elapsed = [None] * len(self.round_steps)
        r_metrics = series.get("round_metrics")
        if isinstance(r_metrics, dict):
            self.round_metrics = {str(k): list(v) for k, v in r_metrics.items() if isinstance(v, list)}
        t_chars = series.get("train_chars")
        if isinstance(t_chars, dict):
            for field_name in _TRAIN_CHAR_FIELDS:
                bag = t_chars.get(field_name)
                if isinstance(bag, dict):
                    self.train_chars[field_name] = {
                        str(ch): list(vals) for ch, vals in bag.items() if isinstance(vals, list)
                    }
        restored_entries: dict[int, dict[str | None, _CharEvalEntry]] = {}
        e_steps = series.get("eval_steps")
        if isinstance(e_steps, list):
            for s in e_steps:
                with contextlib.suppress(TypeError, ValueError):
                    restored_entries[int(s)] = {}
        e_entries = series.get("eval_char_entries")
        if isinstance(e_entries, dict):
            for raw_step, pairs in e_entries.items():
                try:
                    step_int = int(raw_step)
                except (TypeError, ValueError):
                    continue
                if not isinstance(pairs, list):
                    continue
                step_map: dict[str | None, _CharEvalEntry] = {}
                for item in pairs:
                    if not isinstance(item, list) or len(item) != 2 or not isinstance(item[1], dict):
                        continue
                    label, fields = item[0], item[1]
                    if label is not None and not isinstance(label, str):
                        continue
                    step_map[label] = _CharEvalEntry(**{f: _finite(fields.get(f)) for f in _CHAR_EVAL_FIELDS})
                if step_map:
                    restored_entries[step_int] = step_map
        self.eval_char_entries = restored_entries
        self.eval_mean_win_rates.clear()
        self.eval_curriculum.clear()
        curriculum = series.get("eval_curriculum")
        if isinstance(curriculum, dict):
            for step in restored_entries:
                rows = curriculum.get(str(step))
                if isinstance(rows, dict):
                    self.eval_curriculum[step] = {
                        label: row for label, row in rows.items() if isinstance(row, dict)
                    }
        eval_metrics = series.get("eval_metrics")
        if isinstance(e_steps, list) and isinstance(eval_metrics, dict):
            for key in ("eval/mean_win_rate", "eval/curriculum_mean_win_rate"):
                rates = eval_metrics.get(key)
                if isinstance(rates, list) and len(rates) == len(e_steps):
                    for step, rate in zip(e_steps, rates, strict=True):
                        if type(step) is int and (number := _finite(rate)) is not None:
                            self.eval_mean_win_rates[step] = number
        cfg = series.get("config")
        if isinstance(cfg, dict):
            self.config = dict(cfg)
        raw_adj = series.get("adjustments")
        if isinstance(raw_adj, list):
            self.adjustments = [dict(item) for item in raw_adj if isinstance(item, dict)]
        self.completed = False
        self.completed_round = None
        if isinstance(meta, dict):
            synced = meta.get("synced_round")
            if type(synced) is int:
                self.synced_round = synced
            if isinstance(meta.get("completed"), bool):
                self.completed = meta["completed"]
            completed_round = meta.get("completed_round")
            if type(completed_round) is int and completed_round >= 0:
                self.completed_round = completed_round
        self._rebuild_latest_kpi()

    def refresh(self) -> bool:
        try:
            info = self.path.stat()
        except OSError:
            return False
        self.mtime = info.st_mtime
        self.size = info.st_size
        self._refresh_archive("gpu-summary.json")
        self._refresh_archive("benchmark.json")
        if self.path.name == "benchmark.json":
            return bool(self.benchmark)
        if info.st_dev != self.dev or info.st_ino != self.ino or info.st_size < self.offset:
            self.reset(info.st_dev, info.st_ino)
        if info.st_size == self.offset:
            return True
        with self.path.open("rb") as stream:
            stream.seek(self.offset)
            while True:
                line = stream.readline()
                if not line or not line.endswith(b"\n"):
                    break
                self.offset += len(line)
                if not any(marker in line for marker in _INTERESTING_EVENT_MARKERS):
                    continue
                try:
                    event = json.loads(line)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    continue
                if isinstance(event, dict):
                    self._ingest(event)
        return True

    def _ingest(self, event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind in ("rloo_started", "bootstrap_started"):
            self._ingest_started(event)
        elif kind == "rloo_round_committed":
            self._ingest_round(event)
        elif kind == "bootstrap_epoch_committed":
            self._ingest_bootstrap_epoch(event)
        elif kind == "rloo_checkpoint_synced" and type(event.get("round")) is int:
            self.synced_round = event["round"]
        elif kind in ("rloo_completed", "bootstrap_completed"):
            self._ingest_completed(event)
        elif kind in ("rloo_evaluation", "rloo_evaluation_restored"):
            self._ingest_evaluation(event)
        elif kind == "rloo_evaluation_summary" and type(event.get("round")) is int:
            step = event["round"]
            self.eval_char_entries.setdefault(step, {})
            if event.get("panel") == "curriculum":
                self.eval_curriculum.setdefault(step, {})
            self.eval_mean_win_rates[step] = _finite(event.get("mean_win_rate")) if event.get("greedy") else None
        elif kind == "rloo_curriculum" and type(event.get("round")) is int:
            rows = event.get("characters")
            if isinstance(rows, list):
                self.eval_curriculum[event["round"]] = {
                    character_label(row["character"]): {key: row.get(key) for key in _CURRICULUM_FIELDS}
                    for row in rows if isinstance(row, dict) and isinstance(row.get("character"), str)
                }

    def _ingest_completed(self, event: dict[str, Any]) -> None:
        self.completed = True
        raw_round = event.get("round")
        if type(raw_round) is not int:
            raw_round = event.get("epoch")
        if type(raw_round) is int and raw_round >= 0:
            self.completed_round = raw_round

    def _ingest_started(self, event: dict[str, Any]) -> None:
        self.completed = False
        self.completed_round = None
        completed = event.get("completed_rounds")
        start_round = completed if type(completed) is int and completed >= 0 else 0
        if type(completed) is int and completed >= 0:
            self._truncate_from_step(completed + 1)
            self.adjustments = [
                entry for entry in self.adjustments
                if not (type(entry.get("round")) is int and entry["round"] >= start_round)
            ]
        raw_model_cfg = event.get("model_configuration")
        if isinstance(raw_model_cfg, dict):
            self.model_configuration = dict(raw_model_cfg)
        segment_config: dict[str, Any] = _extract_model_scale(
            raw_model_cfg if isinstance(raw_model_cfg, dict) else self.model_configuration
        )
        def _sanitize_nested(val: Any, depth: int = 0) -> tuple[bool, Any]:
            ok_s, clean_s = _sanitize_config_scalar(val)
            if ok_s and clean_s is not None:
                return True, clean_s
            if isinstance(val, list):
                clean_l = _sanitize_config_list(val)
                return (clean_l is not None), clean_l
            if depth < 2 and isinstance(val, dict) and val and all(isinstance(k, str) for k in val):
                out_d: dict[str, Any] = {}
                for k, v in val.items():
                    ok_v, clean_v = _sanitize_nested(v, depth + 1)
                    if not ok_v:
                        return False, None
                    out_d[k] = clean_v
                return True, out_d
            return False, None

        for key, value in event.items():
            if key in _IGNORED_STARTED_KEYS or value is None:
                continue
            ok_val, clean_val = _sanitize_nested(value, 0)
            if ok_val:
                segment_config[key] = clean_val
        if event.get("type") == "bootstrap_started" and "rounds" not in segment_config:
            epochs_val = segment_config.get("epochs")
            if type(epochs_val) is int and epochs_val > 0:
                segment_config["rounds"] = epochs_val
        self.config = dict(segment_config)
        snapshot_cfg = {k: v for k, v in sorted(segment_config.items()) if k not in _NON_DIFF_CONFIG_KEYS}
        if snapshot_cfg:
            prev_cfg = self.adjustments[-1].get("config") if self.adjustments else None
            changes = _diff_configs(prev_cfg if isinstance(prev_cfg, dict) else None, snapshot_cfg)
            raw_mode = event.get("mode")
            default_mode = "bootstrap" if event.get("type") == "bootstrap_started" else ("resume" if start_round > 0 else "train")
            mode = raw_mode if isinstance(raw_mode, str) and raw_mode else default_mode
            raw_note = event.get("adjustment_note")
            note = raw_note.strip() if isinstance(raw_note, str) and raw_note.strip() else None
            self.adjustments.append({
                "round": start_round,
                "optimizer_updates": event.get("optimizer_updates") if type(event.get("optimizer_updates")) is int else None,
                "timestamp": event.get("timestamp") if isinstance(event.get("timestamp"), str) else None,
                "mode": mode,
                "run_id": event.get("run_id") if isinstance(event.get("run_id"), str) else None,
                "commit": event.get("commit") if isinstance(event.get("commit"), str) else None,
                "note": note,
                "changes": changes,
                "config": snapshot_cfg,
            })

    def _rebuild_latest_kpi(self) -> None:
        if not self.round_steps:
            self.latest_kpi.clear()
            return
        idx = len(self.round_steps) - 1

        def _metric_at(key: str) -> float | None:
            vals = self.round_metrics.get(key)
            return vals[idx] if isinstance(vals, list) and idx < len(vals) else None

        self.latest_kpi = {
            "round": self.round_steps[idx],
            "terminal_runs": _metric_at("sys/terminal_runs"),
            "mean_floors": _metric_at("core/mean_floors"),
            "max_floors": _metric_at("core/max_floors"),
            "win_rate": _metric_at("core/win_rate"),
            "act1_boss_win_rate": _metric_at("core/act1_boss_win_rate"),
            "act2_boss_win_rate": _metric_at("core/act2_boss_win_rate"),
            "throughput_dec_s": _metric_at("sys/throughput_dec_s"),
            "gpu_peak_gib": _metric_at("sys/gpu_peak_gib"),
            "critic_ev": _metric_at("critic/explained_variance"),
            "round_interval_s": _metric_at("sys/round_interval_s"),
            "elapsed_seconds": self.round_elapsed[idx] if idx < len(self.round_elapsed) else None,
        }
        bs_kl = _metric_at("bootstrap/policy_kl")
        if bs_kl is not None:
            self.latest_kpi["bootstrap_policy_kl"] = bs_kl
        bs_critic_bce = _metric_at("bootstrap/critic_bce")
        if bs_critic_bce is not None:
            self.latest_kpi["bootstrap_critic_bce"] = bs_critic_bce
        bs_critic_ev = _metric_at("bootstrap/critic_ev")
        if bs_critic_ev is not None:
            self.latest_kpi["bootstrap_critic_ev"] = bs_critic_ev

    @staticmethod
    def _char_eval_summary(step: int, entry: _CharEvalEntry) -> dict[str, Any]:
        win_rate = entry.wins / entry.valid if (entry.valid is not None and entry.valid > 0 and entry.wins is not None) else None
        boss_rate = (
            entry.boss_wins / entry.known
            if (entry.known is not None and entry.known > 0 and entry.boss_wins is not None)
            else None
        )
        boss2_rate = (
            entry.boss2_wins / entry.known
            if (entry.known is not None and entry.known > 0 and entry.boss2_wins is not None)
            else None
        )
        return {
            "round": step,
            "mean_floors": entry.mean_floors,
            "max_floors": entry.max_floors,
            "win_rate": win_rate,
            "boss_rate": boss_rate,
            "boss2_rate": boss2_rate,
            "ascension": int(entry.ascension) if entry.ascension is not None else 0,
            "wins": int(entry.wins) if entry.wins is not None else 0,
            "valid_runs": int(entry.valid) if entry.valid is not None else 0,
        }

    @property
    def eval_steps(self) -> list[int]:
        return sorted(self.eval_char_entries)

    @property
    def eval_metrics(self) -> dict[str, list[float | None]]:
        steps = self.eval_steps
        out: dict[str, list[float | None]] = {
            "eval/mean_win_rate": [self.eval_mean_win_rates.get(step) if step not in self.eval_curriculum else None for step in steps],
            "eval/mean_floors": [],
            "eval/act1_boss_win_rate": [], "eval/act2_boss_win_rate": [],
            "eval/mean_progress": [],
            "eval/outcome_win_rate": [],
            "eval/outcome_defeat_rate": [],
            "eval/outcome_budget_rate": [],
            "eval/outcome_error_rate": [],
        }
        if self.eval_curriculum:
            out["eval/curriculum_mean_win_rate"] = [
                self.eval_mean_win_rates.get(step) if step in self.eval_curriculum else None for step in steps
            ]
        for step in steps:
            valid = wins = boss_wins = boss_denom = boss2_wins = boss2_denom = 0.0
            total_attempts = total_budget = 0.0
            floor_sum = floor_weight = progress_sum = progress_weight = 0.0
            has_wins = False
            for entry in self.eval_char_entries[step].values():
                v = entry.valid if (entry.valid is not None and entry.valid > 0) else 0.0
                b = entry.budget_exhausted if (entry.budget_exhausted is not None and entry.budget_exhausted > 0) else 0.0
                att = entry.attempts if (entry.attempts is not None and entry.attempts > 0) else max(v + b, v)
                if att > 0:
                    total_attempts += att
                    total_budget += b
                if v > 0:
                    valid += v
                    if entry.wins is not None:
                        wins += entry.wins
                        has_wins = True
                if entry.known is not None and entry.known > 0:
                    if entry.mean_floors is not None:
                        floor_weight += entry.known
                        floor_sum += entry.mean_floors * entry.known
                    if entry.progress is not None:
                        progress_weight += entry.known
                        progress_sum += entry.progress * entry.known
                    if entry.boss_wins is not None:
                        boss_denom += entry.known
                        boss_wins += entry.boss_wins
                    if entry.boss2_wins is not None:
                        boss2_denom += entry.known
                        boss2_wins += entry.boss2_wins
            out["eval/mean_floors"].append(floor_sum / floor_weight if floor_weight > 0 else None)
            out["eval/act1_boss_win_rate"].append(boss_wins / boss_denom if boss_denom > 0 else None)
            out["eval/act2_boss_win_rate"].append(boss2_wins / boss2_denom if boss2_denom > 0 else None)
            out["eval/mean_progress"].append(progress_sum / progress_weight if progress_weight > 0 else None)
            if total_attempts > 0 and has_wins:
                defeats = max(0.0, valid - wins)
                errors = max(0.0, total_attempts - valid - total_budget)
                out["eval/outcome_win_rate"].append(wins / total_attempts)
                out["eval/outcome_defeat_rate"].append(defeats / total_attempts)
                out["eval/outcome_budget_rate"].append(total_budget / total_attempts)
                out["eval/outcome_error_rate"].append(errors / total_attempts)
            else:
                out["eval/outcome_win_rate"].append(None)
                out["eval/outcome_defeat_rate"].append(None)
                out["eval/outcome_budget_rate"].append(None)
                out["eval/outcome_error_rate"].append(None)
        return out

    def _build_eval_char_views(self) -> tuple[dict[str, dict[str, list[Any]]], dict[str, dict[str, Any]]]:
        char_series: dict[str, dict[str, list[Any]]] = {}
        latest_by_char: dict[str, dict[str, Any]] = {}
        for step in self.eval_steps:
            for label, entry in self.eval_char_entries[step].items():
                if label is None:
                    continue
                summary = self._char_eval_summary(step, entry)
                cs = char_series.setdefault(
                    label, {"steps": [], "floors": [], "win_rate": [], "boss_rate": [], "boss2_rate": [], "ascension": []},
                )
                cs["steps"].append(step)
                cs["floors"].append(entry.mean_floors)
                cs["win_rate"].append(summary["win_rate"])
                cs["boss_rate"].append(summary["boss_rate"])
                cs["boss2_rate"].append(summary["boss2_rate"])
                cs["ascension"].append(entry.ascension)
                if step in self.eval_curriculum:
                    summary["curriculum"] = self.eval_curriculum[step].get(label)
                latest_by_char[label] = summary
        return char_series, latest_by_char

    def _truncate_from_step(self, cutoff_step: int) -> None:
        self.completed = False
        self.completed_round = None
        cut = bisect_left(self.round_steps, cutoff_step)
        if cut < len(self.round_steps):
            del self.round_steps[cut:]
            del self.round_elapsed[cut:]
            for series in self.round_metrics.values():
                del series[cut:]
            for store in self.train_chars.values():
                for series in store.values():
                    del series[cut:]
            if self.synced_round is not None and self.synced_round >= cutoff_step:
                self.synced_round = None
            self._rebuild_latest_kpi()
        for step in [s for s in self.eval_char_entries if s >= cutoff_step]:
            del self.eval_char_entries[step]
            self.eval_mean_win_rates.pop(step, None)
            self.eval_curriculum.pop(step, None)

    def _ingest_round(self, event: dict[str, Any]) -> None:
        step = event.get("round")
        summary = event.get("summary")
        if type(step) is not int or not isinstance(summary, dict):
            return
        self.completed = False
        self.completed_round = None
        if self.round_steps and step <= self.round_steps[-1]:
            self._truncate_from_step(step)
        idx = len(self.round_steps)
        self.round_steps.append(step)
        self.round_elapsed.append(_finite(event.get("elapsed_seconds")))

        values: dict[str, float | None] = {}
        values["core/mean_floors"] = _finite(summary.get("mean_floors_reached"))
        values["core/max_floors"] = _finite(summary.get("max_floors_reached"))
        values["core/mean_native_progress"] = _finite(summary.get("mean_native_progress"))
        values["core/mean_return"] = _finite(summary.get("mean_return"))

        valid = _finite(summary.get("valid_runs"))
        wins: float | None = None
        if valid is not None and valid > 0:
            wins = _finite(summary.get("wins"))
            boss = _finite(summary.get("act1_boss_wins"))
            boss2 = _finite(summary.get("act2_boss_wins"))
            values["core/win_rate"] = wins / valid if wins is not None else None
            values["core/act1_boss_win_rate"] = boss / valid if boss is not None else None
            values["core/act2_boss_win_rate"] = boss2 / valid if boss2 is not None else None

        for src, dst in (*_OPTIMIZATION_FIELDS, *_CRITIC_FIELDS, *_SIGNAL_FIELDS):
            value = summary.get(src)
            values[dst] = float(value) if src == "kl_early_stop" and isinstance(value, bool) else _finite(value)

        buckets = summary.get("credit_diagnostics")
        if isinstance(buckets, dict):
            for bucket, metrics in buckets.items():
                if isinstance(metrics, dict):
                    for name, metric in metrics.items():
                        values[f"credit/{bucket}/{name}"] = _finite(metric)

        eligible = _finite(event.get("eligible_groups", summary.get("eligible_groups")))
        tied = _finite(summary.get("tied_groups"))
        if eligible is not None and eligible > 0 and tied is not None:
            values["signal/tied_groups"] = tied / eligible

        terminal_runs = _finite(summary.get("terminal_runs"))
        budget_exhausted = _finite(summary.get("budget_exhausted"))
        planned_runs = _finite(summary.get("planned_runs"))
        values["sys/terminal_runs"] = terminal_runs
        if terminal_runs is not None:
            r_budget = budget_exhausted if budget_exhausted is not None else 0.0
            denom = planned_runs if (planned_runs is not None and planned_runs > 0) else (terminal_runs + r_budget)
            if denom > 0:
                r_wins = wins if (valid is not None and valid > 0 and wins is not None) else 0.0
                r_defeats = max(0.0, terminal_runs - r_wins)
                r_errors = max(0.0, denom - terminal_runs - r_budget)
                values["core/outcome_win_rate"] = r_wins / denom
                values["core/outcome_defeat_rate"] = r_defeats / denom
                values["core/outcome_budget_rate"] = r_budget / denom
                values["core/outcome_error_rate"] = r_errors / denom
        values["sys/decisions"] = _finite(event.get("committed_policy_decisions"))
        values["sys/throughput_dec_s"] = _finite(event.get("committed_policy_decisions_per_second"))
        values["sys/round_interval_s"] = _finite(event.get("commit_interval_seconds"))
        values["sys/capture_s"] = _finite(summary.get("capture_seconds"))
        values["sys/update_s"] = _finite(summary.get("update_seconds"))
        gpu = summary.get("gpu")
        if isinstance(gpu, dict):
            for field_name in _GPU_FIELDS:
                values[f"sys/{field_name}"] = _finite(gpu.get(field_name))
            for field_name, raw_val in gpu.items():
                if field_name == "samples" or field_name in _GPU_FIELDS:
                    continue
                if (val := _finite(raw_val)) is not None:
                    values[f"sys/gpu.{field_name}"] = val
        values["sys/utilization.cpu"] = _finite(summary.get("cpu_utilization"))
        for field_name, raw_val in summary.items():
            if field_name in _HANDLED_SUMMARY_KEYS:
                continue
            if (val := _finite(raw_val)) is not None:
                values[f"{_infer_metric_namespace(field_name)}/{field_name}"] = val
        peak_b = _finite(event.get("round_peak_device_active_bytes"))
        active_b = _finite(event.get("device_active_bytes"))
        values["sys/gpu_peak_gib"] = peak_b / _GIB if peak_b is not None else None
        values["sys/gpu_active_gib"] = active_b / _GIB if active_b is not None else None

        # Append all seen keys so all round series stay aligned with round_steps
        for key in set(self.round_metrics) | set(values):
            _append_aligned(self.round_metrics, key, values.get(key), idx)

        # Per-character rollout aggregation (fixed cardinality across A0-A10)
        openings = summary.get("by_opening")
        char_vals: dict[str, dict[str, float | None]] = {k: {} for k in _TRAIN_CHAR_FIELDS}
        if isinstance(openings, list):
            by_char: dict[str, list[float]] = {}
            for opening in openings:
                if not isinstance(opening, dict):
                    continue
                char_raw = opening.get("character")
                ov = _finite(opening.get("valid_runs"))
                if not isinstance(char_raw, str) or ov is None or ov <= 0:
                    continue
                label = character_label(char_raw)
                # [valid, wins, boss_wins, boss2_wins, boss2_weight, floor_weight, floor_sum]
                b = by_char.setdefault(label, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                b[0] += ov
                if (ow := _finite(opening.get("wins"))) is not None:
                    b[1] += ow
                if (ob := _finite(opening.get("act1_boss_wins"))) is not None:
                    b[2] += ob
                if (ob2 := _finite(opening.get("act2_boss_wins"))) is not None:
                    b[3] += ob2
                    b[4] += ov
                if (of := _finite(opening.get("mean_floors_reached"))) is not None:
                    b[5] += ov
                    b[6] += of * ov
            total_char_valid = sum(b[0] for b in by_char.values())
            for label, (cv, cw, cb, cb2, cb2w, fw, fs) in by_char.items():
                char_vals["floors"][label] = fs / fw if fw > 0 else None
                char_vals["win_rate"][label] = cw / cv
                char_vals["boss_rate"][label] = cb / cv
                char_vals["boss2_rate"][label] = cb2 / cb2w if cb2w > 0 else None
                char_vals["share"][label] = cv / total_char_valid if total_char_valid > 0 else None

        for field_name in _TRAIN_CHAR_FIELDS:
            store = self.train_chars[field_name]
            vals = char_vals[field_name]
            for label in set(store) | set(vals):
                _append_aligned(store, label, vals.get(label), idx)

        self._rebuild_latest_kpi()

    def _ingest_bootstrap_epoch(self, event: dict[str, Any]) -> None:
        raw_step = event.get("round")
        if type(raw_step) is not int:
            raw_step = event.get("epoch")
        if type(raw_step) is not int:
            return
        self.completed = False
        self.completed_round = None
        if self.round_steps and raw_step <= self.round_steps[-1]:
            self._truncate_from_step(raw_step)
        idx = len(self.round_steps)
        self.round_steps.append(raw_step)
        self.round_elapsed.append(_finite(event.get("elapsed_seconds")))

        summary = event.get("summary")
        src_map = summary if isinstance(summary, dict) else {}
        values: dict[str, float | None] = {}
        for src, dst in _BOOTSTRAP_FIELDS:
            raw = src_map.get(src) if src in src_map else event.get(src)
            if (val := _finite(raw)) is not None:
                values[dst] = val
        for src, dst in _OPTIMIZATION_FIELDS:
            raw = src_map.get(src) if src in src_map else event.get(src)
            if (val := _finite(raw)) is not None:
                values[dst] = val
        for event_key, dst in (
            ("committed_policy_decisions", "sys/decisions"),
            ("committed_policy_decisions_per_second", "sys/throughput_dec_s"),
            ("commit_interval_seconds", "sys/round_interval_s"),
        ):
            if (val := _finite(event.get(event_key))) is not None:
                values[dst] = val
        if (val := _finite(src_map.get("update_seconds"))) is not None:
            values["sys/update_s"] = val
        for field_name, raw_val in src_map.items():
            if field_name in _HANDLED_SUMMARY_KEYS:
                continue
            if (val := _finite(raw_val)) is not None:
                values[f"{_infer_metric_namespace(field_name)}/{field_name}"] = val
        for key in set(self.round_metrics) | set(values):
            _append_aligned(self.round_metrics, key, values.get(key), idx)
        for store in self.train_chars.values():
            for label in list(store):
                _append_aligned(store, label, None, idx)
        self._rebuild_latest_kpi()

    def _ingest_evaluation(self, event: dict[str, Any]) -> None:
        step = event.get("round")
        if type(step) is not int:
            return
        valid = _finite(event.get("verified_terminal_runs"))
        known = _finite(event.get("known_scores"))
        character = event.get("character")
        label = character_label(character) if isinstance(character, str) else None
        ascension = _finite(event.get("ascension"))
        if event.get("panel") == "curriculum":
            self.eval_curriculum.setdefault(step, {})
        self.eval_char_entries.setdefault(step, {})[label] = _CharEvalEntry(
            valid=valid,
            wins=_finite(event.get("wins")),
            boss_wins=_finite(event.get("act1_boss_wins")),
            boss2_wins=_finite(event.get("act2_boss_wins")),
            known=known if known is not None else valid,
            mean_floors=_finite(event.get("mean_floors_reached")),
            max_floors=_finite(event.get("max_floors_reached")),
            progress=_finite(event.get("mean_remaining_progress")),
            ascension=ascension if ascension is not None else _finite(event.get("target_ascension")),
            attempts=_finite(event.get("attempts")),
            budget_exhausted=_finite(event.get("budget_exhausted")),
        )

    def summary_payload(self, now: float) -> dict[str, Any]:
        eval_steps = self.eval_steps
        eval_metrics = self.eval_metrics
        _, latest_eval_by_char = self._build_eval_char_views()
        latest_round = (
            self.round_steps[-1]
            if self.round_steps
            else (eval_steps[-1] if eval_steps else (self.completed_round or 0))
        )
        target_rounds = self.config.get("rounds")
        completed = not self.benchmark and self.completed
        return {
            "id": self.run_id,
            "name": self.run_id,
            "path": str(self.path.parent),
            "latest_round": latest_round,
            "synced_round": self.synced_round,
            "completed_round": self.completed_round,
            "benchmark": self.benchmark,
            "gpu": self.gpu,
            "round_count": len(self.round_steps),
            "eval_count": len(eval_steps),
            "target_rounds": target_rounds,
            "completed": completed,
            "active": not self.benchmark and not completed and (now - self.mtime) <= _ACTIVE_WINDOW_SECONDS,
            "updated_at": self.mtime,
            "file_bytes": self.size,
            "config": dict(self.config),
            "kpi": dict(self.latest_kpi),
            "latest_eval": {
                "round": eval_steps[-1],
                "mean_win_rate": eval_metrics["eval/mean_win_rate"][-1],
                **({
                    "panel": "curriculum",
                    "curriculum_mean_win_rate": eval_metrics["eval/curriculum_mean_win_rate"][-1],
                } if eval_steps[-1] in self.eval_curriculum else {}),
                "mean_floors": eval_metrics["eval/mean_floors"][-1] if eval_metrics.get("eval/mean_floors") else None,
            } if eval_steps else None,
            "latest_eval_by_char": latest_eval_by_char,
            "adjustment_count": len(self.adjustments),
        }

    def series_payload(self, *, max_points: int | None = 1500) -> dict[str, Any]:
        r_idx = _downsample_round_indices(len(self.round_steps), max_points, self.round_metrics, self.train_chars)
        eval_steps = self.eval_steps
        eval_metrics = self.eval_metrics
        eval_char_series, latest_eval_by_char = self._build_eval_char_views()
        e_idx = _downsample_indices(len(eval_steps), max_points)
        eval_chars: dict[str, dict[str, Any]] = {}
        for char_name, cs in eval_char_series.items():
            ci = _downsample_indices(len(cs["steps"]), max_points)
            eval_chars[char_name] = {k: [vals[i] if i < len(vals) else None for i in ci] for k, vals in cs.items()}
        return {
            "id": self.run_id,
            "round_steps": [self.round_steps[i] for i in r_idx],
            "round_elapsed": [self.round_elapsed[i] if i < len(self.round_elapsed) else None for i in r_idx],
            "round_metrics": {
                key: [vals[i] if i < len(vals) else None for i in r_idx]
                for key, vals in self.round_metrics.items()
            },
            "train_chars": {
                field_name: {
                    c: [vals[i] if i < len(vals) else None for i in r_idx]
                    for c, vals in store.items()
                }
                for field_name, store in self.train_chars.items()
            },
            "eval_steps": [eval_steps[i] for i in e_idx],
            "eval_metrics": {
                key: [vals[i] if i < len(vals) else None for i in e_idx]
                for key, vals in eval_metrics.items()
            },
            "eval_chars": eval_chars,
            "eval_curriculum": {str(step): rows for step, rows in self.eval_curriculum.items()},
            "eval_char_entries": {
                str(step): [[label, asdict(entry)] for label, entry in entries.items()]
                for step, entries in self.eval_char_entries.items()
            },
            "latest_eval_by_char": latest_eval_by_char,
            "kpi": dict(self.latest_kpi),
            "config": dict(self.config),
            "adjustments": list(self.adjustments),
        }


class RunStore:
    """Thread-safe incremental reader for experiment events.jsonl and benchmark.json files under a root."""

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

