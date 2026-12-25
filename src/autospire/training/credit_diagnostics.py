"""Phase-specific raw advantages and full-run Critic diagnostics."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import sqrt

import numpy as np
from numpy.typing import NDArray

from autospire.json_types import JSONObject
from autospire.training.critic_credit import PROGRESS_BUCKET_EDGES, PROGRESS_BUCKET_LABELS
from autospire.training.rloo_math import PreparedEpisode, RLOOStep, explained_variance_from_moments

_PROGRESS_EDGES = np.array(PROGRESS_BUCKET_EDGES, dtype=np.float64)
_OPTIMAL_BETA_MIN_SAMPLES = 16
_OPTIMAL_BETA_MIN_VAR = 1e-8


def _fraction(total: float, count: float) -> float | None:
    return total / count if count else None


@dataclass(slots=True)
class _Moments:
    mean: float = 0.0
    centered_sq: float = 0.0

    def merge_array(self, values: np.ndarray, prev_count: int) -> None:
        m = int(values.size)
        if m == 0:
            return
        batch_mean = float(values.mean())
        batch_sq = float(np.square(values - batch_mean).sum())
        if prev_count == 0:
            self.mean = batch_mean
            self.centered_sq = batch_sq
            return
        total = prev_count + m
        delta = batch_mean - self.mean
        self.mean += delta * (m / total)
        self.centered_sq += batch_sq + delta * delta * (prev_count * m / total)


@dataclass(slots=True)
class _Phase:
    critic_count: int = 0
    prediction: _Moments = field(default_factory=_Moments)
    target: _Moments = field(default_factory=_Moments)
    error: float = 0.0
    abs_error: float = 0.0

    count: int = 0
    advantage_sq: float = 0.0

    def add_batch(
        self, predictions: np.ndarray, targets: np.ndarray, choices: np.ndarray, advantages: np.ndarray,
    ) -> None:
        m = int(predictions.size)
        if m == 0:
            return
        prev = self.critic_count
        self.critic_count = prev + m
        self.prediction.merge_array(predictions, prev)
        self.target.merge_array(targets, prev)
        diff = predictions - targets
        self.error += float(diff.sum())
        self.abs_error += float(np.abs(diff).sum())
        if choices.any():
            chosen_adv = advantages[choices]
            self.count += int(chosen_adv.size)
            self.advantage_sq += float(np.square(chosen_adv).sum())

    def summary(self) -> JSONObject:
        n, k = self.count, self.critic_count
        return {
            "decision_count": n,
            "advantage_rms": sqrt(self.advantage_sq / n) if n else None,
            "critic_count": k,
            "critic_prediction_mean": self.prediction.mean if k else None,
            "critic_prediction_std": sqrt(self.prediction.centered_sq / k) if k else None,
            "critic_target_mean": self.target.mean if k else None,
            "critic_target_std": sqrt(self.target.centered_sq / k) if k else None,
            "critic_bias": _fraction(self.error, k),
            "critic_mae": _fraction(self.abs_error, k),
        }


@dataclass(slots=True)
class _Progress:
    count: int = 0
    target: _Moments = field(default_factory=_Moments)
    residual: _Moments = field(default_factory=_Moments)
    beta_count: int = 0
    res_mean: float = 0.0
    ctrl_mean: float = 0.0
    cov_sum: float = 0.0
    ctrl_var_sum: float = 0.0

    def add_batch(self, targets: np.ndarray, predictions: np.ndarray) -> None:
        m = int(targets.size)
        if m == 0:
            return
        prev = self.count
        self.count = prev + m
        self.target.merge_array(targets, prev)
        self.residual.merge_array(targets - predictions, prev)

    def add_beta_batch(self, residuals: np.ndarray, controls: np.ndarray) -> None:
        m = int(residuals.size)
        if m == 0:
            return
        mu_r = float(residuals.mean())
        mu_c = float(controls.mean())
        dr = residuals - mu_r
        dc = controls - mu_c
        batch_cov = float((dr * dc).sum())
        batch_var = float((dc * dc).sum())
        prev = self.beta_count
        if prev == 0:
            self.beta_count = m
            self.res_mean = mu_r
            self.ctrl_mean = mu_c
            self.cov_sum = batch_cov
            self.ctrl_var_sum = batch_var
            return
        total = prev + m
        delta_r = mu_r - self.res_mean
        delta_c = mu_c - self.ctrl_mean
        self.res_mean += delta_r * (m / total)
        self.ctrl_mean += delta_c * (m / total)
        scale = prev * m / total
        self.cov_sum += batch_cov + delta_r * delta_c * scale
        self.ctrl_var_sum += batch_var + delta_c * delta_c * scale
        self.beta_count = total

    def summary(self) -> JSONObject:
        ev = explained_variance_from_moments(self.target.centered_sq, self.residual.centered_sq, self.count)
        optimal_beta: float | None = None
        if self.beta_count >= _OPTIMAL_BETA_MIN_SAMPLES and self.ctrl_var_sum > _OPTIMAL_BETA_MIN_VAR * self.beta_count:
            optimal_beta = min(max(self.cov_sum / self.ctrl_var_sum, 0.0), 1.0)
        return {
            "critic_count": self.count,
            "critic_explained_variance": ev,
            "optimal_beta": optimal_beta,
        }


class CreditDiagnostics:
    def __init__(self) -> None:
        self._progress = [_Progress() for _ in range(4)]
        self._combat = _Phase()
        self._between = _Phase()

    def add[Step: RLOOStep](
        self,
        episode: PreparedEpisode[Step],
        values: Sequence[float] | NDArray[np.floating],
        advantages: Sequence[float] | NDArray[np.floating],
    ) -> None:
        data = episode.critic
        if data is None or not data.credit:
            return
        n = len(data.credit)
        vals = np.asarray(values, dtype=np.float64)
        self.add_arrays(
            values=vals,
            advantages=np.asarray(advantages, dtype=np.float64),
            scores=np.fromiter((step.score_before for step in data.credit), dtype=np.float64, count=n),
            in_combat=np.fromiter((step.in_combat for step in data.credit), dtype=np.bool_, count=n),
            choices=np.asarray(episode.choices, dtype=np.bool_),
            targets=data.terminal_y,
            control_variate=np.full(n, data.mean_other_y - float(vals[0]), dtype=np.float64),
        )

    def add_arrays(
        self,
        *,
        values: NDArray[np.floating],
        advantages: NDArray[np.floating],
        scores: NDArray[np.floating],
        in_combat: NDArray[np.bool_],
        choices: NDArray[np.bool_],
        targets: NDArray[np.floating] | float,
        control_variate: NDArray[np.floating] | None = None,
    ) -> None:
        n = int(values.size)
        if n == 0:
            return
        vals = np.asarray(values, dtype=np.float64)
        advs = np.asarray(advantages, dtype=np.float64)
        target_arr = (
            np.full(n, targets, dtype=np.float64)
            if isinstance(targets, (int, float))
            else np.asarray(targets, dtype=np.float64)
        )
        ctrl_arr = np.asarray(control_variate, dtype=np.float64) if control_variate is not None else None
        between = ~in_combat
        between_choices = between & choices
        buckets = np.searchsorted(_PROGRESS_EDGES, scores, side="right")
        for idx, bucket in enumerate(self._progress):
            mask = buckets == idx
            if bool(mask.any()):
                bucket.add_batch(target_arr[mask], vals[mask])
                if ctrl_arr is not None:
                    beta_mask = mask & between_choices
                    if bool(beta_mask.any()):
                        bucket.add_beta_batch(target_arr[beta_mask] - vals[beta_mask], ctrl_arr[beta_mask])
        if bool(in_combat.any()):
            self._combat.add_batch(vals[in_combat], target_arr[in_combat], choices[in_combat], advs[in_combat])
        if bool(between.any()):
            self._between.add_batch(vals[between], target_arr[between], choices[between], advs[between])

    def summary(self) -> JSONObject:
        if not (self._combat.critic_count or self._between.critic_count):
            return {}
        return {
            "by_progress": dict(zip(
                PROGRESS_BUCKET_LABELS, (bucket.summary() for bucket in self._progress), strict=True,
            )),
            "combat": self._combat.summary(),
            "between_combat": self._between.summary(),
        }
