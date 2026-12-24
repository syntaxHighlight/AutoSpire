"""Packed recipe training shapes, online empirical memory calibration, and O(N) greedy batch planning."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from math import ceil
from typing import Literal

import numpy as np
from numpy.typing import NDArray

from autospire.json_types import JSONObject
from autospire.representation.planning import WORK_COLUMN, Column, RecipeDecisionWork, work_columns

type StageName = Literal["actor", "critic"]

_MIN_OBSERVATION_BYTES = 16 << 20


@dataclass(frozen=True, slots=True)
class BatchCandidate:
    stop: int
    peak_bytes: int
    cost: int


def plan_batches(
    candidates: Sequence[Iterable[BatchCandidate]], budget_bytes: int,
) -> tuple[BatchCandidate, ...] | None:
    """Minimize total cost, then dispatches, then prefer longer earlier batches."""
    size = len(candidates)
    ranks: list[tuple[int, int, int] | None] = [None] * size + [(0, 0, 0)]
    selected: list[BatchCandidate | None] = [None] * size

    for start in range(size - 1, -1, -1):
        best = None
        for batch in candidates[start]:
            suffix = ranks[batch.stop]
            if batch.peak_bytes > budget_bytes or suffix is None:
                continue
            rank = (batch.cost + suffix[0], 1 + suffix[1], -batch.stop)
            if best is None or rank < best:
                best = rank
                selected[start] = batch
        ranks[start] = best

    if ranks[0] is None:
        return None
    result = []
    start = 0
    while start < size:
        batch = selected[start]
        assert batch is not None
        result.append(batch)
        start = batch.stop
    return tuple(result)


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
        self, actor_prior: Sequence[float], critic_prior: Sequence[float],
    ) -> None:
        # Joint batches have a dense, repeatable mix of scene, successor and
        # Critic rows. Let measured peaks displace the cold-start prior faster.
        self.actor = OnlineStageModel(actor_prior, anchor=0.25, min_margin=1.10)
        self.critic = OnlineStageModel(critic_prior)
        self.alloc_retries = 0
        self.pressure_events = 0
        self._pressure_cooldown = 0
        self._sample_ticks: dict[StageName, int] = {"actor": 0, "critic": 0}

    def should_sample(self, stage: StageName) -> bool:
        """Sample every batch during warmup or pressure cooldown, then every 8th batch."""
        model = self.stage(stage)
        if model.observations < 32 or self._pressure_cooldown > 0:
            return True
        tick = self._sample_ticks[stage] + 1
        self._sample_ticks[stage] = tick
        return (tick & 7) == 0

    def stage(self, name: StageName) -> OnlineStageModel:
        if name == "actor":
            return self.actor
        return self.critic

    def observe(
        self, stage: StageName, features: Sequence[float], *, base_bytes: int, peak_bytes: int,
        retries_delta: int = 0, total_vram_bytes: int = 0, device_used_bytes: int = 0,
        update_weights: bool = True,
    ) -> None:
        if update_weights:
            self.stage(stage).observe(features, max(0, peak_bytes - base_bytes))
        high_water = total_vram_bytes > 0 and peak_bytes > int(total_vram_bytes * 0.90)
        if retries_delta > 0 or high_water:
            self.alloc_retries += max(0, retries_delta)
            self.pressure_events += 1
            self._pressure_cooldown = 8
            self.actor.brake()
            self.critic.brake()
        elif self._pressure_cooldown > 0:
            self._pressure_cooldown -= 1

    def summary(self) -> JSONObject:
        return {
            "alloc_retries": self.alloc_retries,
            "pressure_events": self.pressure_events,
            "actor": self.actor.summary(),
            "critic": self.critic.summary(),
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
    successor_layers: int = 0
    critic_layers: int = 0
    critic_feed_forward: int = 0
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

    def make_calibrator(self) -> MemoryCalibrator:
        return MemoryCalibrator(self.actor_prior() + self.critic_prior(), self.critic_prior())

    def _joint_workspace(self, columns: Column) -> NDArray[np.float64]:
        # Both heads retain activations until the same backward. The frozen
        # estimate uses a separate calibration and never prices this graph.
        weights = (self.calibrator.actor.weights() if self.calibrator is not None
                   else self.actor_prior() + self.critic_prior())
        return _workspace(weights, joint_feature_columns(columns))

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
