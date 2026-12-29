"""Phase-specific raw advantages and full-run Critic diagnostics."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt

import numpy as np
from numpy.typing import NDArray

from autospire.json_types import JSONObject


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


class CreditDiagnostics:
    def __init__(self) -> None:
        self._combat = _Phase()
        self._between = _Phase()

    def add_arrays(
        self,
        *,
        values: NDArray[np.floating],
        advantages: NDArray[np.floating],
        in_combat: NDArray[np.bool_],
        choices: NDArray[np.bool_],
        targets: NDArray[np.floating] | float,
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
        between = ~in_combat
        if bool(in_combat.any()):
            self._combat.add_batch(vals[in_combat], target_arr[in_combat], choices[in_combat], advs[in_combat])
        if bool(between.any()):
            self._between.add_batch(vals[between], target_arr[between], choices[between], advs[between])

    def summary(self) -> JSONObject:
        if not (self._combat.critic_count or self._between.critic_count):
            return {}
        return {
            "combat": self._combat.summary(),
            "between_combat": self._between.summary(),
        }
