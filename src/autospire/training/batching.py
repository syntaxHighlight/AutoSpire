"""Packed recipe training shapes, online empirical memory calibration, and O(N) greedy batch planning."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import ceil
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray

from autospire.json_types import JSONObject
from autospire.representation.planning import WORK_COLUMN, Column, RecipeDecisionWork, work_columns
from autospire.training.batch_planning import BatchCandidate

type Count = int | Column
type StageName = Literal["actor", "critic", "history"]

_MIN_OBSERVATION_BYTES = 16 << 20


def critic_feature_columns(columns: Column) -> tuple[Column, Column, Column]:
    tokens = columns[WORK_COLUMN.critic_tokens]
    return tokens, columns[WORK_COLUMN.critic_pool_records], tokens * tokens


def joint_feature_columns(columns: Column) -> tuple[Column, ...]:
    """Keep the sweep and the observed batch totals in the same order as their priors."""
    return (
        columns[WORK_COLUMN.scene_rows],
        columns[WORK_COLUMN.successor_rows],
        columns[WORK_COLUMN.scene_pairs] + columns[WORK_COLUMN.successor_pairs],
        columns[WORK_COLUMN.root_score_bytes],
        *critic_feature_columns(columns),
    )


def _workspace(weights: Sequence[float], features: Sequence[Column]) -> NDArray[np.float64]:
    workspace = np.zeros_like(features[0], dtype=np.float64)
    for weight, column in zip(weights, features, strict=True):
        workspace += weight * column
    return workspace


class OnlineStageModel:
    """Prior-anchored Bayesian Ridge RLS estimator with asymmetric upper-envelope margin."""

    def __init__(
        self, prior: Sequence[float], *, decay: float = 0.92, anchor: float = 2.0,
        min_scale: float = 0.25, max_scale: float = 3.0,
        min_margin: float = 1.12, max_margin: float = 2.0,
        min_signal_bytes: int = _MIN_OBSERVATION_BYTES,
    ) -> None:
        self._prior = np.asarray(prior, dtype=np.float64)
        dims = len(self._prior)
        self._decay = decay
        self._anchor_info = anchor * np.eye(dims, dtype=np.float64)
        self._anchor_rhs = anchor * np.ones(dims, dtype=np.float64)
        self._info = self._anchor_info.copy()
        self._rhs = self._anchor_rhs.copy()
        self._theta = np.ones(dims, dtype=np.float64)
        self._min_scale = min_scale
        self._max_scale = max_scale
        self._min_margin = min_margin
        self._max_margin = max_margin
        self._min_signal_bytes = min_signal_bytes
        self.margin = max(min_margin, 1.15)
        self.observations = 0

    def weights(self) -> tuple[float, ...]:
        return tuple(float(self.margin * t * p) for t, p in zip(self._theta, self._prior, strict=True))

    def predict_bytes(self, features: Sequence[float]) -> int:
        u = self._prior * np.asarray(features, dtype=np.float64)
        return int(ceil(float(np.dot(self._theta, u)) * self.margin))

    def observe(self, features: Sequence[float], observed_bytes: int) -> None:
        u = self._prior * np.asarray(features, dtype=np.float64)
        prior_total = float(u.sum())
        if prior_total < self._min_signal_bytes:
            return
        actual = max(0.0, float(observed_bytes))
        raw_pred = max(1.0, float(np.dot(self._theta, u)))
        ratio = actual / raw_pred
        if ratio > self.margin:
            self.margin = min(self._max_margin, max(self.margin, ratio * 1.05))
        else:
            target = max(self._min_margin, ratio * self._min_margin)
            self.margin = max(self._min_margin, 0.90 * self.margin + 0.10 * target)
        z = u / prior_total
        t = min(actual / prior_total, self._max_scale * 1.5)
        self._info = self._decay * self._info + (1.0 - self._decay) * self._anchor_info + np.outer(z, z)
        self._rhs = self._decay * self._rhs + (1.0 - self._decay) * self._anchor_rhs + z * t
        self._theta = np.clip(np.linalg.solve(self._info, self._rhs), self._min_scale, self._max_scale)
        self.observations += 1

    def brake(self, factor: float = 1.15) -> None:
        self.margin = min(self._max_margin, self.margin * factor)

    def summary(self) -> JSONObject:
        return {
            "observations": self.observations,
            "margin": round(self.margin, 4),
            "theta": [round(float(v), 4) for v in self._theta],
        }


class MemoryCalibrator:
    """Closed-loop per-stage empirical memory model with allocator-retry pressure brake."""

    def __init__(
        self, actor_prior: Sequence[float], critic_prior: Sequence[float], history_prior: Sequence[float],
    ) -> None:
        # Joint batches have a dense, repeatable mix of scene, successor and
        # Critic rows. Let measured peaks displace the cold-start prior faster.
        self.actor = OnlineStageModel(actor_prior, anchor=0.25, min_margin=1.06)
        self.critic = OnlineStageModel(critic_prior)
        self.history = OnlineStageModel(history_prior)
        self.alloc_retries = 0
        self.pressure_events = 0

    def history_headroom(self, budget: int, required: int) -> int:
        """Bound resident VJP graphs without displacing a required singleton."""
        if not self.history.observations or self.pressure_events:
            return 0
        # Keep at least four fifths of the working budget for joint batches.
        # A large frozen phase or singleton can reduce this allowance to zero.
        return max(0, min(budget // 5, budget - required))

    def stage(self, name: StageName) -> OnlineStageModel:
        if name == "actor":
            return self.actor
        if name == "critic":
            return self.critic
        return self.history

    def observe(
        self, stage: StageName, features: Sequence[float], *, base_bytes: int, peak_bytes: int,
        retries_delta: int = 0, total_vram_bytes: int = 0, update_weights: bool = True,
    ) -> None:
        if update_weights:
            self.stage(stage).observe(features, max(0, peak_bytes - base_bytes))
        high_water = total_vram_bytes > 0 and peak_bytes > int(total_vram_bytes * 0.90)
        if retries_delta > 0 or high_water:
            self.alloc_retries += max(0, retries_delta)
            self.pressure_events += 1
            self.actor.brake()
            self.critic.brake()
            self.history.brake()

    def summary(self) -> JSONObject:
        return {
            "alloc_retries": self.alloc_retries,
            "pressure_events": self.pressure_events,
            "actor": self.actor.summary(),
            "critic": self.critic.summary(),
            "history": self.history.summary(),
        }


@dataclass(frozen=True, slots=True)
class RecipeTrainingMemory:
    active_bytes: int
    gradient_bytes: int
    width: int
    heads: int
    scene_layers: int
    scene_hidden: int
    scene_compute_bytes: int
    history_slots: int
    history_layers: int
    history_pool_pads_keys: bool
    successor_layers: int = 0
    critic_layers: int = 0
    critic_feed_forward: int = 0
    history_width: int | None = None
    triton_attention: bool = False
    calibrator: MemoryCalibrator | None = None

    @property
    def step_base(self) -> int:
        return self.active_bytes + 2 * self.gradient_bytes

    def _layer_bytes(self, hidden: int) -> int:
        # Two saved pre-norm residuals now follow the projection dtype on
        # the fused CUDA path. Keep the FP32 estimate for reference kernels.
        residual = self.scene_compute_bytes if self.triton_attention else 4
        return (8 + 2 * residual) * self.width + self.scene_compute_bytes * (6 * self.width + 4 * hidden) + 4 * self.heads

    def actor_prior(self) -> tuple[float, float, float, float]:
        per_layer = self._layer_bytes(self.scene_hidden)
        w_scene = float(max(1, self.scene_layers) * per_layer + 32 * self.width)
        w_succ = float(max(1, self.successor_layers) * per_layer + 48 * self.width)
        w_pair = 0.0 if self.triton_attention else float(16 * self.heads * max(1, self.scene_layers))
        # Candidate scoring is already expressed in bytes.
        return (w_scene, w_succ, w_pair, 1.0)

    def critic_prior(self) -> tuple[float, float, float]:
        ffn = self.critic_feed_forward or self.scene_hidden
        per_layer = self._layer_bytes(ffn)
        w_token = float(max(1, self.critic_layers) * per_layer + 48 * self.width)
        w_record = float(48 * self.width)
        w_pair = 0.0 if self.triton_attention else float(16 * self.heads * max(1, self.critic_layers))
        return (w_token, w_record, w_pair)

    def history_prior(self) -> tuple[float, float, float]:
        hw = self.history_width or self.width
        w_row = float(48 * self.width + 16 * hw)
        w_cell = float(max(1, self.history_layers) * 48 * hw + 16 * self.width)
        return (w_row, w_cell, float(2 * 4 * hw))

    def make_calibrator(self) -> MemoryCalibrator:
        return MemoryCalibrator(self.actor_prior() + self.critic_prior(), self.critic_prior(), self.history_prior())

    def _joint_workspace(self, columns: Column) -> NDArray[np.float64]:
        # Both heads retain activations until the same backward. The frozen
        # estimate uses a separate calibration and never prices this graph.
        weights = (self.calibrator.actor.weights() if self.calibrator is not None
                   else self.actor_prior() + self.critic_prior())
        return _workspace(weights, joint_feature_columns(columns))

    def history_resident_bytes[T: (int, Column)](self, episodes: T, longest: T) -> T:
        return cast(T, 8 * episodes * (longest + 1) * self.history_slots * self.width)

    def history_layout_bytes(self, rows: int, steps: int, pool_rows: int) -> int:
        return 64 * rows + 96 * pool_rows + (64 + 8 * self.history_slots) * steps

    def history_features[T: (int, Column)](
        self, episodes: T, longest: T, rows: T, steps: T, pool_length: T, *, pool_rows: T,
    ) -> tuple[T, T, T]:
        # Uniform pools slice the original tensors. Ragged CPU pools gather
        # both K and V into full [steps, longest pool, history width] FP32 buffers.
        keys = steps * pool_length if self.history_pool_pads_keys else pool_rows
        return cast(tuple[T, T, T], (rows + pool_rows, episodes * self.history_slots * longest, keys * (keys > pool_rows)))

    def history_peak[T: (int, Column)](
        self, episodes: T, longest: T, rows: T, steps: T, pool_length: T, *,
        pool_rows: T,
    ) -> tuple[T, T]:
        w_row, w_cell, w_key = self.calibrator.history.weights() if self.calibrator is not None else self.history_prior()
        records, scan_cells, gathered_keys = self.history_features(
            episodes, longest, rows, steps, pool_length, pool_rows=pool_rows,
        )
        resident = self.history_resident_bytes(episodes, longest)
        raw_ws = w_row * records + w_cell * scan_cells + w_key * gathered_keys
        if isinstance(raw_ws, np.ndarray):
            workspace: Count = np.ceil(raw_ws).astype(np.int64)
        else:
            workspace = int(ceil(float(raw_ws)))
        peak = self.step_base + resident + workspace
        attention_keys = pool_length * steps if self.history_pool_pads_keys else pool_rows
        work = 2 * self.history_layers * scan_cells + attention_keys * self.history_slots // 32
        return cast(tuple[T, T], (peak, work))

    def singleton_peaks(self, shapes: Column) -> Column:
        workspace = np.maximum(self._joint_workspace(shapes), self.critic_workspace(shapes))
        return self.step_base + np.ceil(workspace).astype(np.int64)

    def critic_workspace(self, columns: Column) -> NDArray[np.float64]:
        weights = self.calibrator.critic.weights() if self.calibrator is not None else self.critic_prior()
        return _workspace(weights, critic_feature_columns(columns))

    def plan_scenes(
        self, shapes: Sequence[RecipeDecisionWork] | Column, *, resident_bytes: int, budget_bytes: int,
    ) -> tuple[BatchCandidate, ...] | None:
        return self._sweep(shapes, resident_bytes, budget_bytes, actor=True)

    def plan_critic(
        self, shapes: Sequence[RecipeDecisionWork] | Column, *, resident_bytes: int, budget_bytes: int,
    ) -> tuple[BatchCandidate, ...] | None:
        return self._sweep(shapes, resident_bytes, budget_bytes, actor=False)

    def _sweep(
        self, shapes: Sequence[RecipeDecisionWork] | Column, resident: int, budget: int, *, actor: bool,
    ) -> tuple[BatchCandidate, ...] | None:
        """Vectorized O(N) greedy cut over calibrated monotonic workspace sums."""
        columns = shapes if isinstance(shapes, np.ndarray) else work_columns(shapes)
        if not columns.size:
            return ()
        size = columns.shape[1]
        base = self.step_base + resident
        per_step = self._joint_workspace(columns) if actor else self.critic_workspace(columns)
        batches: list[BatchCandidate] = []
        start, span = 0, 128 if actor else 1024
        while start < size:
            stop = min(size, start + span)
            peaks = base + np.ceil(np.cumsum(per_step[start:stop])).astype(np.int64)
            width = int(peaks.searchsorted(budget, side="right"))
            if width == 0:
                return None
            if width == span and stop < size:
                span *= 2
                continue
            start += width
            batches.append(BatchCandidate(start, int(peaks[width - 1]), 0))
            span = width + max(1, width // 4)
        return tuple(batches)

    def optimizer_peak(self, *, muon: bool) -> int:
        return self.active_bytes + (10 if muon else 6) * self.gradient_bytes
