"""GAE credit statistics from the frozen, already host-resident Critic pass."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import sqrt

from autospire.json_types import JSONObject
from autospire.training.critic_credit import CriticCreditResult
from autospire.training.rloo_math import PreparedEpisode, RLOOStep


def _fraction(total: float, count: float) -> float | None:
    return total / count if count else None


@dataclass(slots=True)
class _Moments:
    mean: float = 0.0
    centered_sq: float = 0.0

    def add(self, value: float, count: int) -> None:
        delta = value - self.mean
        self.mean += delta / count
        self.centered_sq += delta * (value - self.mean)


@dataclass(slots=True)
class _Phase:
    critic_count: int = 0
    prediction: _Moments = field(default_factory=_Moments)
    target: _Moments = field(default_factory=_Moments)
    error: float = 0.0
    abs_error: float = 0.0

    count: int = 0
    gae_sq: float = 0.0

    def add(self, prediction: float, target: float, choice: bool, advantage: float) -> None:
        self.critic_count += 1
        self.prediction.add(prediction, self.critic_count)
        self.target.add(target, self.critic_count)
        self.error += prediction - target
        self.abs_error += abs(prediction - target)
        if choice:
            self.count += 1
            self.gae_sq += advantage * advantage

    def summary(self) -> JSONObject:
        n, k = self.count, self.critic_count
        return {
            "decision_count": n,
            "gae_rms": sqrt(self.gae_sq / n) if n else None,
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

    def add(self, target: float, prediction: float) -> None:
        self.count += 1
        self.target.add(target, self.count)
        self.residual.add(target - prediction, self.count)

    def summary(self) -> JSONObject:
        ev = None
        if self.target.centered_sq > self.count * 1e-24:
            ev = 1 - self.residual.centered_sq / self.target.centered_sq
        return {"critic_count": self.count, "critic_explained_variance": ev}


class CreditDiagnostics:
    def __init__(self) -> None:
        self._progress = [_Progress() for _ in range(4)]
        self._combat = _Phase()
        self._between = _Phase()

    def add[Step: RLOOStep](
        self, episode: PreparedEpisode[Step], values: Sequence[float], plan: CriticCreditResult,
    ) -> None:
        data = episode.critic
        if data is None:
            return
        for i, step in enumerate(data.credit):
            progress = self._progress[bisect_right((0.05, 0.15, 0.50), step.score_before)]
            progress.add(data.mc_targets[i], values[i])
            phase = self._combat if step.in_combat else self._between
            phase.add(values[i], data.mc_targets[i], episode.choices[i], plan.advantages[i])

    def summary(self) -> JSONObject:
        if not (self._combat.critic_count or self._between.critic_count):
            return {}
        return {
            "by_progress": dict(zip(
                ("0-5%", "5-15%", "15-50%", "50%+"), (bucket.summary() for bucket in self._progress), strict=True,
            )),
            "combat": self._combat.summary(),
            "between_combat": self._between.summary(),
        }
