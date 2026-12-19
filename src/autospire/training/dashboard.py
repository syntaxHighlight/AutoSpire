"""Lightweight zero-dependency local web dashboard for live events and archived benchmarks."""

from __future__ import annotations

import json
import os
import threading
import time
import webbrowser
from bisect import bisect_left
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from math import isfinite
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from autospire.training._labels import character_label

_GPU_FIELDS = ("utilization.gpu", "memory.used", "power.draw")
_GIB = float(1024**3)
_DEFAULT_ROOT = Path(".local/runs/train")
_ACTIVE_WINDOW_SECONDS = 120.0
_UI_HTML_PATH = Path(__file__).with_name("dashboard_ui.html")

_CONFIG_FIELDS = (
    "rounds", "groups_per_round", "group_size", "rollout_concurrency",
    "optimizer", "training_seed", "learning_rate", "character",
    "ascension", "rollout_characters", "critic_move_count", "critic_bins",
    "critic_value_weight", "difference_weight", "difference_grad_cap", "scene_encoder_ema_decay",
    "max_grad_norm", "critic_max_grad_norm", "critic_trunk_grad_scale", "critic_hl_gauss_sigma_ratio",
    "combat_lambda", "policy_reduction", "advantage_norm_floor",
    "combat_entropy_weight", "between_combat_entropy_weight", "logit_softcap",
)

# Byte markers checked before json.loads so ~83% of lines (rloo_group) are skipped cheaply.
_INTERESTING_EVENT_MARKERS = (
    b'"rloo_started"',
    b'"rloo_round_committed"',
    b'"rloo_evaluation"',
    b'"rloo_checkpoint_synced"',
)

_OPTIMIZATION_FIELDS = (
    ("policy_loss", "opt/policy_loss"),
    ("difference_loss", "opt/difference_loss"),
    ("actor_gradient_norm", "opt/actor_gradient_norm"),
    ("actor_gradient_clip_scale", "opt/actor_gradient_clip_scale"),
    ("critic_gradient_norm", "opt/critic_gradient_norm"),
    ("critic_gradient_clip_scale", "opt/critic_gradient_clip_scale"),
    ("critic_trunk_grad_cos", "opt/critic_trunk_grad_cos"),
    ("critic_trunk_grad_ratio", "opt/critic_trunk_grad_ratio"),
    ("difference_grad_cos", "opt/difference_grad_cos"),
    ("difference_grad_conflict_fraction", "opt/difference_grad_conflict"),
    ("difference_grad_raw_ratio", "opt/difference_grad_raw_ratio"),
    ("difference_grad_effective_ratio", "opt/difference_grad_effective_ratio"),
    ("learning_rate", "opt/learning_rate"),
)
_CRITIC_FIELDS = (
    ("critic_value_loss", "critic/value_loss"),
    ("critic_combat_value_loss", "critic/combat_value_loss"),
    ("critic_between_combat_value_loss", "critic/between_combat_value_loss"),
    ("critic_explained_variance", "critic/explained_variance"),
    ("critic_combat_explained_variance", "critic/combat_explained_variance"),
    ("critic_between_combat_explained_variance", "critic/between_combat_explained_variance"),
)
_SIGNAL_FIELDS = (
    ("combat_entropy", "signal/combat_entropy"),
    ("between_combat_entropy", "signal/between_combat_entropy"),
    ("combat_mean_prob", "signal/combat_mean_prob"),
    ("between_combat_mean_prob", "signal/between_combat_mean_prob"),
    ("mean_within_group_score_sd", "signal/within_group_sd"),
    ("mean_abs_advantage", "signal/mean_abs_advantage"),
    ("nonzero_advantage_fraction", "signal/nonzero_advantage_fraction"),
)


def _finite(value: object) -> float | None:
    if type(value) is int:
        return float(value)
    if isinstance(value, float) and isfinite(value):
        return value
    return None


def _downsample_indices(length: int, max_points: int | None, values: list[float | None] | None = None) -> list[int]:
    if max_points is None or max_points < 2 or length <= max_points:
        return list(range(length))
    if values is not None and len(values) == length:
        finite_pts = [(i, v) for i, v in enumerate(values) if v is not None]
        if len(finite_pts) > max_points:
            # Largest-Triangle-Three-Buckets (LTTB) preserves peaks and trend shape.
            selected: list[int] = [0]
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
            if selected[-1] != length - 1:
                selected.append(length - 1)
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


@dataclass
class _CharEvalEntry:
    valid: float | None = None
    wins: float | None = None
    boss_wins: float | None = None
    boss_denom: float | None = None
    mean_floors: float | None = None
    max_floors: float | None = None
    progress: float | None = None
    ascension: float | None = None


@dataclass
class _RunCache:
    run_id: str
    path: Path
    dev: int = 0
    ino: int = 0
    offset: int = 0
    mtime: float = 0.0
    size: int = 0
    config: dict[str, Any] = field(default_factory=dict)
    round_steps: list[int] = field(default_factory=list)
    round_elapsed: list[float | None] = field(default_factory=list)
    round_metrics: dict[str, list[float | None]] = field(default_factory=dict)
    train_char_floors: dict[str, list[float | None]] = field(default_factory=dict)
    train_char_wins: dict[str, list[float | None]] = field(default_factory=dict)
    train_char_boss: dict[str, list[float | None]] = field(default_factory=dict)
    eval_steps: list[int] = field(default_factory=list)
    eval_step_index: dict[int, int] = field(default_factory=dict)
    eval_metrics: dict[str, list[float | None]] = field(default_factory=dict)
    eval_char_entries: dict[int, dict[str, _CharEvalEntry]] = field(default_factory=dict)
    eval_char_series: dict[str, dict[str, Any]] = field(default_factory=dict)
    latest_eval_by_char: dict[str, dict[str, Any]] = field(default_factory=dict)
    latest_kpi: dict[str, Any] = field(default_factory=dict)

    synced_round: int | None = None
    benchmark: dict[str, Any] = field(default_factory=dict)
    gpu: dict[str, float | None] = field(default_factory=dict)
    archive_stats: dict[str, tuple[int, int, int]] = field(default_factory=dict)

    def reset(self, dev: int, ino: int) -> None:
        self.dev = dev
        self.ino = ino
        self.offset = 0
        self.synced_round = None
        self.config.clear()
        self.round_steps.clear()
        self.round_elapsed.clear()
        self.round_metrics.clear()
        self.train_char_floors.clear()
        self.train_char_wins.clear()
        self.train_char_boss.clear()
        self.eval_steps.clear()
        self.eval_step_index.clear()
        self.eval_metrics.clear()
        self.eval_char_entries.clear()
        self.eval_char_series.clear()
        self.latest_eval_by_char.clear()
        self.latest_kpi.clear()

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
                "measured_rounds", "committed_policy_decisions_per_second",
                "capture_decisions_per_second", "update_decisions_per_second",
            )
        }
        self.benchmark["opening_sha256"] = data.get("opening_sha256")
        # Online events are richer and authoritative when both files are present.
        if self.path.name == "benchmark.json":
            self.reset(stat.st_dev, stat.st_ino)
            if isinstance(data.get("configuration"), dict):
                self._ingest_started(data["configuration"])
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
        if kind == "rloo_started":
            self._ingest_started(event)
        elif kind == "rloo_round_committed":
            self._ingest_round(event)
        elif kind == "rloo_checkpoint_synced" and type(event.get("round")) is int:
            self.synced_round = event["round"]
        elif kind == "rloo_evaluation":
            self._ingest_evaluation(event)

    def _ingest_started(self, event: dict[str, Any]) -> None:
        completed = event.get("completed_rounds")
        if type(completed) is int and completed >= 0:
            self._truncate_from_step(completed + 1)
        for key in _CONFIG_FIELDS:
            if key in event:
                self.config[key] = event[key]

    def _rebuild_latest_kpi(self) -> None:
        if not self.round_steps:
            self.latest_kpi.clear()
            return
        idx = len(self.round_steps) - 1
        self.latest_kpi = {
            "round": self.round_steps[idx],
            "terminal_runs": self.round_metrics.get("sys/terminal_runs", [None] * (idx + 1))[idx],
            "mean_floors": self.round_metrics.get("core/mean_floors", [None] * (idx + 1))[idx],
            "max_floors": self.round_metrics.get("core/max_floors", [None] * (idx + 1))[idx],
            "win_rate": self.round_metrics.get("core/win_rate", [None] * (idx + 1))[idx],
            "act1_boss_win_rate": self.round_metrics.get("core/act1_boss_win_rate", [None] * (idx + 1))[idx],
            "throughput_dec_s": self.round_metrics.get("sys/throughput_dec_s", [None] * (idx + 1))[idx],
            "gpu_peak_gib": self.round_metrics.get("sys/gpu_peak_gib", [None] * (idx + 1))[idx],
            "critic_ev": self.round_metrics.get("critic/explained_variance", [None] * (idx + 1))[idx],
            "difference_loss": self.round_metrics.get("opt/difference_loss", [None] * (idx + 1))[idx],
            "elapsed_seconds": self.round_elapsed[idx],
        }

    @staticmethod
    def _char_eval_summary(step: int, entry: _CharEvalEntry) -> dict[str, Any]:
        win_rate = entry.wins / entry.valid if (entry.valid is not None and entry.valid > 0 and entry.wins is not None) else None
        boss_rate = (
            entry.boss_wins / entry.boss_denom
            if (entry.boss_denom is not None and entry.boss_denom > 0 and entry.boss_wins is not None)
            else None
        )
        return {
            "round": step,
            "mean_floors": entry.mean_floors,
            "max_floors": entry.max_floors,
            "win_rate": win_rate,
            "boss_rate": boss_rate,
            "ascension": int(entry.ascension) if entry.ascension is not None else 0,
            "wins": int(entry.wins) if entry.wins is not None else 0,
            "valid_runs": int(entry.valid) if entry.valid is not None else 0,
        }

    def _truncate_evals_from(self, cutoff_step: int) -> None:
        ecut = bisect_left(self.eval_steps, cutoff_step)
        if ecut < len(self.eval_steps):
            for removed_step in self.eval_steps[ecut:]:
                self.eval_step_index.pop(removed_step, None)
                self.eval_char_entries.pop(removed_step, None)
            del self.eval_steps[ecut:]
            for series in self.eval_metrics.values():
                del series[ecut:]

        for label, cs in list(self.eval_char_series.items()):
            ccut = bisect_left(cs["steps"], cutoff_step)
            if ccut < len(cs["steps"]):
                for field_name in ("steps", "floors", "win_rate", "boss_rate", "ascension"):
                    del cs[field_name][ccut:]
            if not cs["steps"]:
                del self.eval_char_series[label]
                self.latest_eval_by_char.pop(label, None)
            elif label in self.latest_eval_by_char and self.latest_eval_by_char[label]["round"] >= cutoff_step:
                last_step = cs["steps"][-1]
                entry = self.eval_char_entries.get(last_step, {}).get(label)
                if entry is not None:
                    self.latest_eval_by_char[label] = self._char_eval_summary(last_step, entry)
                else:
                    self.latest_eval_by_char.pop(label, None)

    def _truncate_from_step(self, cutoff_step: int) -> None:
        cut = bisect_left(self.round_steps, cutoff_step)
        if cut < len(self.round_steps):
            del self.round_steps[cut:]
            del self.round_elapsed[cut:]
            for series in self.round_metrics.values():
                del series[cut:]
            for store in (self.train_char_floors, self.train_char_wins, self.train_char_boss):
                for series in store.values():
                    del series[cut:]
            if self.synced_round is not None and self.synced_round >= cutoff_step:
                self.synced_round = None
            self._rebuild_latest_kpi()
        self._truncate_evals_from(cutoff_step)

    def _append_round_metric(self, key: str, value: float | None, index: int) -> None:
        series = self.round_metrics.get(key)
        if series is None:
            series = [None] * index
            self.round_metrics[key] = series
        elif len(series) < index:
            series.extend([None] * (index - len(series)))
        series.append(value)

    def _append_char_train(
        self, store: dict[str, list[float | None]], char_name: str, value: float | None, index: int,
    ) -> None:
        series = store.get(char_name)
        if series is None:
            series = [None] * index
            store[char_name] = series
        elif len(series) < index:
            series.extend([None] * (index - len(series)))
        series.append(value)

    def _ingest_round(self, event: dict[str, Any]) -> None:
        step = event.get("round")
        summary = event.get("summary")
        if type(step) is not int or not isinstance(summary, dict):
            return
        if self.round_steps and step <= self.round_steps[-1]:
            self._truncate_from_step(step)
        idx = len(self.round_steps)
        self.round_steps.append(step)
        self.round_elapsed.append(_finite(event.get("elapsed_seconds")))

        values: dict[str, float | None] = {}
        values["core/mean_floors"] = _finite(summary.get("mean_floors_reached"))
        values["core/max_floors"] = _finite(summary.get("max_floors_reached"))
        values["core/mean_progress"] = _finite(summary.get("mean_progress"))

        valid = _finite(summary.get("valid_runs"))
        if valid is not None and valid > 0:
            wins = _finite(summary.get("wins"))
            boss = _finite(summary.get("act1_boss_wins"))
            values["core/win_rate"] = wins / valid if wins is not None else None
            values["core/act1_boss_win_rate"] = boss / valid if boss is not None else None

        for src, dst in (*_OPTIMIZATION_FIELDS, *_CRITIC_FIELDS, *_SIGNAL_FIELDS):
            values[dst] = _finite(summary.get(src))

        buckets = summary.get("credit_diagnostics")
        if isinstance(buckets, dict):
            for bucket, metrics in buckets.items():
                if isinstance(metrics, dict):
                    for name, metric in metrics.items():
                        if isinstance(metric, dict):
                            for field_name, value in metric.items():
                                values[f"{bucket}/{name}/{field_name}"] = _finite(value)
                        else:
                            values[f"credit/{bucket}/{name}"] = _finite(metric)

        eligible = _finite(event.get("eligible_groups", summary.get("eligible_groups")))
        tied = _finite(summary.get("tied_groups"))
        if eligible is not None and eligible > 0 and tied is not None:
            values["signal/tied_groups"] = tied / eligible

        values["sys/terminal_runs"] = _finite(summary.get("terminal_runs"))
        values["sys/budget_exhausted"] = _finite(summary.get("budget_exhausted"))
        values["sys/decisions"] = _finite(event.get("committed_policy_decisions"))
        values["sys/throughput_dec_s"] = _finite(event.get("committed_policy_decisions_per_second"))
        values["sys/round_interval_s"] = _finite(event.get("commit_interval_seconds"))
        values["sys/capture_s"] = _finite(summary.get("capture_seconds"))
        values["sys/update_s"] = _finite(summary.get("update_seconds"))
        gpu = summary.get("gpu")
        if isinstance(gpu, dict):
            for field_name in _GPU_FIELDS:
                values[f"sys/{field_name}"] = _finite(gpu.get(field_name))
        peak_b = _finite(event.get("round_peak_device_active_bytes"))
        active_b = _finite(event.get("device_active_bytes"))
        values["sys/gpu_peak_gib"] = peak_b / _GIB if peak_b is not None else None
        values["sys/gpu_active_gib"] = active_b / _GIB if active_b is not None else None

        # Append all seen keys so all round series stay aligned with round_steps
        for key in set(self.round_metrics) | set(values):
            self._append_round_metric(key, values.get(key), idx)

        # Per-character rollout aggregation (fixed cardinality across A0-A10)
        openings = summary.get("by_opening")
        char_floors: dict[str, float | None] = {}
        char_wins: dict[str, float | None] = {}
        char_boss: dict[str, float | None] = {}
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
                # [valid, wins, boss_wins, floor_weight, floor_sum]
                b = by_char.setdefault(label, [0.0, 0.0, 0.0, 0.0, 0.0])
                b[0] += ov
                if (ow := _finite(opening.get("wins"))) is not None:
                    b[1] += ow
                if (ob := _finite(opening.get("act1_boss_wins"))) is not None:
                    b[2] += ob
                if (of := _finite(opening.get("mean_floors_reached"))) is not None:
                    b[3] += ov
                    b[4] += of * ov
            for label, (cv, cw, cb, fw, fs) in by_char.items():
                char_floors[label] = fs / fw if fw > 0 else None
                char_wins[label] = cw / cv
                char_boss[label] = cb / cv

        for store, vals in (
            (self.train_char_floors, char_floors),
            (self.train_char_wins, char_wins),
            (self.train_char_boss, char_boss),
        ):
            for label in set(store) | set(vals):
                self._append_char_train(store, label, vals.get(label), idx)

        self.latest_kpi = {
            "round": step,
            "terminal_runs": values.get("sys/terminal_runs"),
            "mean_floors": values.get("core/mean_floors"),
            "max_floors": values.get("core/max_floors"),
            "win_rate": values.get("core/win_rate"),
            "act1_boss_win_rate": values.get("core/act1_boss_win_rate"),
            "throughput_dec_s": values.get("sys/throughput_dec_s"),
            "gpu_peak_gib": values.get("sys/gpu_peak_gib"),
            "critic_ev": values.get("critic/explained_variance"),
            "difference_loss": values.get("opt/difference_loss"),
            "elapsed_seconds": _finite(event.get("elapsed_seconds")),
        }

    def _ensure_eval_slot(self, step: int) -> int:
        slot = self.eval_step_index.get(step)
        if slot is not None:
            return slot
        slot = len(self.eval_steps)
        self.eval_steps.append(step)
        self.eval_step_index[step] = slot
        for series in self.eval_metrics.values():
            series.append(None)
        return slot

    def _set_eval_metric(self, key: str, slot: int, value: float | None) -> None:
        series = self.eval_metrics.get(key)
        if series is None:
            series = [None] * len(self.eval_steps)
            self.eval_metrics[key] = series
        elif len(series) < len(self.eval_steps):
            series.extend([None] * (len(self.eval_steps) - len(series)))
        series[slot] = value

    def _recompute_eval_aggregate(self, step: int, slot: int) -> None:
        valid = 0.0
        wins = 0.0
        has_wins = False
        boss_wins = 0.0
        boss_denom = 0.0
        floor_sum = 0.0
        floor_weight = 0.0
        progress_sum = 0.0
        progress_weight = 0.0
        for entry in self.eval_char_entries.get(step, {}).values():
            if entry.valid is not None and entry.valid > 0:
                valid += entry.valid
                if entry.wins is not None:
                    wins += entry.wins
                    has_wins = True
                if entry.mean_floors is not None:
                    floor_weight += entry.valid
                    floor_sum += entry.mean_floors * entry.valid
                if entry.progress is not None:
                    progress_weight += entry.valid
                    progress_sum += entry.progress * entry.valid
            if entry.boss_denom is not None and entry.boss_denom > 0 and entry.boss_wins is not None:
                boss_denom += entry.boss_denom
                boss_wins += entry.boss_wins

        self._set_eval_metric("eval/win_rate", slot, wins / valid if (valid > 0 and has_wins) else None)
        self._set_eval_metric("eval/mean_floors", slot, floor_sum / floor_weight if floor_weight > 0 else None)
        self._set_eval_metric("eval/act1_boss_win_rate", slot, boss_wins / boss_denom if boss_denom > 0 else None)
        self._set_eval_metric("eval/mean_progress", slot, progress_sum / progress_weight if progress_weight > 0 else None)

    def _ingest_evaluation(self, event: dict[str, Any]) -> None:
        step = event.get("round")
        if type(step) is not int:
            return
        if self.eval_steps and step < self.eval_steps[-1]:
            self._truncate_evals_from(step + 1)
        slot = self._ensure_eval_slot(step)
        valid = _finite(event.get("verified_terminal_runs"))
        wins = _finite(event.get("wins"))
        boss = _finite(event.get("act1_boss_wins"))
        known = _finite(event.get("known_scores"))
        boss_denom = known if known is not None else valid
        mean_floors = _finite(event.get("mean_floors_reached"))
        max_floors = _finite(event.get("max_floors_reached"))
        progress = _finite(event.get("mean_remaining_progress"))
        character = event.get("character")

        if isinstance(character, str):
            label = character_label(character)
            ascension = _finite(event.get("ascension"))
            if ascension is None:
                ascension = _finite(event.get("target_ascension"))
            entry = _CharEvalEntry(
                valid=valid,
                wins=wins,
                boss_wins=boss,
                boss_denom=boss_denom,
                mean_floors=mean_floors,
                max_floors=max_floors,
                progress=progress,
                ascension=ascension,
            )
            self.eval_char_entries.setdefault(step, {})[label] = entry
            summary = self._char_eval_summary(step, entry)
            self.latest_eval_by_char[label] = summary

            cs = self.eval_char_series.setdefault(
                label, {"steps": [], "floors": [], "win_rate": [], "boss_rate": [], "ascension": []},
            )
            if cs["steps"] and cs["steps"][-1] == step:
                cs["floors"][-1] = mean_floors
                cs["win_rate"][-1] = summary["win_rate"]
                cs["boss_rate"][-1] = summary["boss_rate"]
                cs["ascension"][-1] = ascension
            else:
                if cs["steps"] and step < cs["steps"][-1]:
                    ccut = bisect_left(cs["steps"], step)
                    for field_name in ("steps", "floors", "win_rate", "boss_rate", "ascension"):
                        del cs[field_name][ccut:]
                cs["steps"].append(step)
                cs["floors"].append(mean_floors)
                cs["win_rate"].append(summary["win_rate"])
                cs["boss_rate"].append(summary["boss_rate"])
                cs["ascension"].append(ascension)

            self._recompute_eval_aggregate(step, slot)
            return

        # Direct aggregate evaluation event (single-character runs)
        if valid is not None and valid > 0 and wins is not None:
            self._set_eval_metric("eval/win_rate", slot, wins / valid)
        if mean_floors is not None:
            self._set_eval_metric("eval/mean_floors", slot, mean_floors)
        if boss_denom is not None and boss_denom > 0 and boss is not None:
            self._set_eval_metric("eval/act1_boss_win_rate", slot, boss / boss_denom)
        if progress is not None:
            self._set_eval_metric("eval/mean_progress", slot, progress)

    def summary_payload(self, now: float) -> dict[str, Any]:
        return {
            "id": self.run_id,
            "name": self.run_id,
            "path": str(self.path.parent),
            "latest_round": self.round_steps[-1] if self.round_steps else (self.eval_steps[-1] if self.eval_steps else 0),
            "synced_round": self.synced_round,
            "benchmark": self.benchmark,
            "gpu": self.gpu,
            "round_count": len(self.round_steps),
            "eval_count": len(self.eval_steps),
            "target_rounds": self.config.get("rounds"),
            "active": not self.benchmark and (now - self.mtime) <= _ACTIVE_WINDOW_SECONDS,
            "updated_at": self.mtime,
            "file_bytes": self.size,
            "config": self.config,
            "kpi": self.latest_kpi,
            "latest_eval_by_char": self.latest_eval_by_char,
        }

    def series_payload(self, *, max_points: int | None = 1500) -> dict[str, Any]:
        guide = self.round_metrics.get("core/mean_floors")
        r_idx = _downsample_indices(len(self.round_steps), max_points, guide)
        r_steps = [self.round_steps[i] for i in r_idx]
        r_metrics = {
            key: [vals[i] for i in r_idx]
            for key, vals in self.round_metrics.items()
        }
        train_chars = {
            "floors": {c: [vals[i] for i in r_idx] for c, vals in self.train_char_floors.items()},
            "win_rate": {c: [vals[i] for i in r_idx] for c, vals in self.train_char_wins.items()},
            "boss_rate": {c: [vals[i] for i in r_idx] for c, vals in self.train_char_boss.items()},
        }
        e_idx = _downsample_indices(len(self.eval_steps), max_points)
        e_steps = [self.eval_steps[i] for i in e_idx]
        e_metrics = {
            key: [vals[i] for i in e_idx]
            for key, vals in self.eval_metrics.items()
        }
        eval_chars: dict[str, dict[str, Any]] = {}
        for char_name, cs in self.eval_char_series.items():
            ci = _downsample_indices(len(cs["steps"]), max_points)
            eval_chars[char_name] = {
                "steps": [cs["steps"][i] for i in ci],
                "floors": [cs["floors"][i] for i in ci],
                "win_rate": [cs["win_rate"][i] for i in ci],
                "boss_rate": [cs["boss_rate"][i] for i in ci],
                "ascension": [cs["ascension"][i] for i in ci],
            }
        return {
            "id": self.run_id,
            "round_steps": r_steps,
            "round_metrics": r_metrics,
            "train_chars": train_chars,
            "eval_steps": e_steps,
            "eval_metrics": e_metrics,
            "eval_chars": eval_chars,
            "latest_eval_by_char": self.latest_eval_by_char,
            "kpi": self.latest_kpi,
            "config": self.config,
        }


class RunStore:
    """Thread-safe incremental reader for all experiment events.jsonl files under a root."""

    def __init__(self, root: Path) -> None:
        self.root = root.resolve()
        self._lock = threading.Lock()
        self._runs: dict[str, _RunCache] = {}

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
                    cache = _RunCache(run_id=run_id, path=path)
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
                    cache = _RunCache(run_id=run_id, path=path)
                    self._runs[run_id] = cache
                if cache.refresh():
                    result[run_id] = cache.series_payload(max_points=max_points)
            return result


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
    if parsed.path == "/api/runs":
        payload = {"root": str(store.root), "server_time": time.time(), "runs": store.list_runs()}
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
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
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        return HTTPStatus.OK, "application/json; charset=utf-8", body
    body = json.dumps({"error": "Not found"}, separators=(",", ":")).encode("utf-8")
    return HTTPStatus.NOT_FOUND, "application/json; charset=utf-8", body


class _DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        return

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
