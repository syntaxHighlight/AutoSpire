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
    squared_error: float = 0.0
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
        self.squared_error += float(np.square(diff).sum())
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

    def act_summary(self) -> JSONObject:
        k = self.critic_count
        ev: float | None = None
        if k and self.target.centered_sq > k * 1e-24:
            residual_centered_sq = max(0.0, self.squared_error - self.error * self.error / k)
            ev = 1.0 - residual_centered_sq / self.target.centered_sq
        return {
            "critic_count": k,
            "critic_bias": _fraction(self.error, k),
            "critic_brier": _fraction(self.squared_error, k),
            "critic_explained_variance": ev,
        }


class CreditDiagnostics:
    def __init__(self) -> None:
        self._combat = _Phase()
        self._between = _Phase()
        self._acts: tuple[_Phase, _Phase, _Phase] = (_Phase(), _Phase(), _Phase())
        self._exit_jump_sum = 0.0
        self._exit_jump_abs_sum = 0.0
        self._exit_jump_count = 0
        self._cv_n = 0
        self._cv_sum_x = 0.0
        self._cv_sum_y = 0.0
        self._cv_sum_xx = 0.0
        self._cv_sum_yy = 0.0
        self._cv_sum_xy = 0.0

    def add_arrays(
        self,
        *,
        values: NDArray[np.floating],
        advantages: NDArray[np.floating],
        in_combat: NDArray[np.bool_],
        choices: NDArray[np.bool_],
        targets: NDArray[np.floating] | float,
        acts: NDArray[np.integer] | None = None,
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
        if acts is not None and acts.size == n:
            act_arr = np.asarray(acts, dtype=np.int32)
            # Native frames use 1-based act indices (1, 2, 3+); ignore <= 0 unknown sentinel.
            for act_num, phase in enumerate(self._acts, 1):
                mask = (act_arr >= 3) if act_num == 3 else (act_arr == act_num)
                if bool(mask.any()):
                    phase.add_batch(vals[mask], target_arr[mask], choices[mask], advs[mask])

    def add_combat_exit_jumps(self, jumps: NDArray[np.floating]) -> None:
        if jumps.size == 0:
            return
        arr = np.asarray(jumps, dtype=np.float64)
        self._exit_jump_sum += float(arr.sum())
        self._exit_jump_abs_sum += float(np.abs(arr).sum())
        self._exit_jump_count += int(arr.size)

    def add_between_control_variate(
        self, residuals: NDArray[np.floating], control: NDArray[np.floating],
    ) -> None:
        if residuals.size == 0:
            return
        x = np.asarray(residuals, dtype=np.float64)
        y = np.asarray(control, dtype=np.float64)
        self._cv_n += int(x.size)
        self._cv_sum_x += float(x.sum())
        self._cv_sum_y += float(y.sum())
        self._cv_sum_xx += float(np.dot(x, x))
        self._cv_sum_yy += float(np.dot(y, y))
        self._cv_sum_xy += float(np.dot(x, y))

    @property
    def combat_exit_value_jump(self) -> float | None:
        return _fraction(self._exit_jump_sum, self._exit_jump_count)

    @property
    def between_control_variate_corr(self) -> float | None:
        n = self._cv_n
        if n < 2:
            return None
        cov = self._cv_sum_xy - self._cv_sum_x * self._cv_sum_y / n
        vx = max(0.0, self._cv_sum_xx - self._cv_sum_x * self._cv_sum_x / n)
        vy = max(0.0, self._cv_sum_yy - self._cv_sum_y * self._cv_sum_y / n)
        denom = sqrt(vx * vy)
        if denom <= 1e-12:
            return None
        return max(-1.0, min(1.0, cov / denom))

    def summary(self) -> JSONObject:
        if not (self._combat.critic_count or self._between.critic_count):
            return {}
        out: JSONObject = {
            "combat": self._combat.summary(),
            "between_combat": self._between.summary(),
        }
        for idx, phase in enumerate(self._acts, 1):
            if phase.critic_count:
                out[f"act{idx}"] = phase.act_summary()
        return out
