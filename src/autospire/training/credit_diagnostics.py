"""Round-wide credit statistics from the frozen, already host-resident critic pass."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, field
from math import sqrt

from autospire.json_types import JSONObject
from autospire.training.critic_credit import CriticCreditResult
from autospire.training.rloo_math import PreparedEpisode, RLOOOptions, RLOOStep


def _fraction(total: float, count: float) -> float | None:
    return total / count if count else None


@dataclass(slots=True)
class _Moments:
    mean: float = 0.0
    centered_sq: float = 0.0
    sq: float = 0.0

    def add(self, value: float, count: int) -> float:
        """Welford update. Return the old-mean offset for paired covariance."""
        delta = value - self.mean
        self.mean += delta / count
        self.centered_sq += delta * (value - self.mean)
        self.sq += value * value
        return delta

    def corr(self, other: _Moments, centered_product: float) -> float | None:
        denom = sqrt(self.centered_sq * other.centered_sq)
        return min(1.0, max(-1.0, centered_product / denom)) if denom else None


@dataclass(slots=True)
class _Phase:
    critic_count: int = 0
    prediction: _Moments = field(default_factory=_Moments)
    target: _Moments = field(default_factory=_Moments)
    error: float = 0.0
    abs_error: float = 0.0

    count: int = 0
    rloo: _Moments = field(default_factory=_Moments)
    mc: _Moments = field(default_factory=_Moments)
    gae: _Moments = field(default_factory=_Moments)
    rloo_gae: float = 0.0
    mc_gae: float = 0.0
    rloo_mc: float = 0.0
    mixed_sq: float = 0.0
    bootstrap_sq: float = 0.0
    rloo_pairs: int = 0
    rloo_conflicts: int = 0
    mixed_pairs: int = 0
    mixed_conflicts: int = 0
    gae_mass: float = 0.0
    reversed_mass: float = 0.0
    mixed_mass: float = 0.0
    tied_count: int = 0
    tied_gae_sq: float = 0.0
    tied_mixed_mass: float = 0.0

    def add(self, prediction: float, target: float, choice: bool, r: float, g: float, a: float, tied: bool) -> None:
        # The value loss and EV include forced steps. Policy credit never does.
        self.critic_count += 1
        self.prediction.add(prediction, self.critic_count)
        self.target.add(target, self.critic_count)
        m = target - prediction
        self.error -= m
        self.abs_error += abs(m)
        if not choice:
            return

        self.count += 1
        dr = self.rloo.add(r, self.count)
        dm = self.mc.add(m, self.count)
        self.gae.add(g, self.count)
        self.rloo_gae += dr * (g - self.gae.mean)
        self.mc_gae += dm * (g - self.gae.mean)
        self.rloo_mc += dr * (m - self.mc.mean)
        self.mixed_sq += a * a
        self.bootstrap_sq += (g - m) * (g - m)
        self.mixed_mass += abs(a)
        if g:
            self.gae_mass += abs(g)
            if r:
                self.rloo_pairs += 1
                self.rloo_conflicts += (r < 0) != (g < 0)
            if a:
                self.mixed_pairs += 1
                if (a < 0) != (g < 0):
                    self.mixed_conflicts += 1
                    self.reversed_mass += abs(g)
        if tied:
            self.tied_count += 1
            self.tied_gae_sq += g * g
            self.tied_mixed_mass += abs(a)

    def summary(self, weight: float) -> JSONObject:
        n, k = self.count, self.critic_count
        return {
            "decision_count": n,
            "effective_credit_weight": weight,
            "rloo_rms": sqrt(self.rloo.sq / n) if n else None,
            "mc_rms": sqrt(self.mc.sq / n) if n else None,
            "gae_rms": sqrt(self.gae.sq / n) if n else None,
            "mixed_rms": sqrt(self.mixed_sq / n) if n else None,
            "bootstrap_delta_rms": sqrt(self.bootstrap_sq / n) if n else None,
            "rloo_gae_rms_ratio": sqrt(self.rloo.sq / self.gae.sq) if self.gae.sq else None,
            "rloo_gae_corr": self.rloo.corr(self.gae, self.rloo_gae),
            "mc_gae_corr": self.mc.corr(self.gae, self.mc_gae),
            "rloo_mc_corr": self.rloo.corr(self.mc, self.rloo_mc),
            "rloo_gae_conflict_fraction": _fraction(self.rloo_conflicts, self.rloo_pairs),
            "mixed_gae_conflict_fraction": _fraction(self.mixed_conflicts, self.mixed_pairs),
            "gae_reversed_mass_fraction": _fraction(self.reversed_mass, self.gae_mass),
            "tied_decision_count": self.tied_count,
            "tied_gae_rms": sqrt(self.tied_gae_sq / self.tied_count) if self.tied_count else None,
            "tied_mixed_abs_mass_fraction": _fraction(self.tied_mixed_mass, self.mixed_mass),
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


@dataclass(slots=True)
class _Length:
    count: int = 0
    rloo_sq: float = 0.0
    mc_sq: float = 0.0
    gae_sq: float = 0.0
    mixed_sq: float = 0.0

    def add(self, r: float, m: float, g: float, a: float) -> None:
        self.count += 1
        self.rloo_sq += r * r
        self.mc_sq += m * m
        self.gae_sq += g * g
        self.mixed_sq += a * a

    def summary(self) -> JSONObject:
        return {
            "decision_count": self.count,
            "rloo_rms": sqrt(self.rloo_sq / self.count) if self.count else None,
            "mc_rms": sqrt(self.mc_sq / self.count) if self.count else None,
            "gae_rms": sqrt(self.gae_sq / self.count) if self.count else None,
            "mixed_rms": sqrt(self.mixed_sq / self.count) if self.count else None,
        }


class CreditDiagnostics:
    def __init__(self) -> None:
        self._progress = [_Progress() for _ in range(4)]
        self._length = [_Length() for _ in range(4)]
        self._combat = _Phase()
        self._between = _Phase()
        self._weights: tuple[float, float] | None = None

    def add[Step: RLOOStep](
        self, episode: PreparedEpisode[Step], values: Sequence[float], plan: CriticCreditResult, options: RLOOOptions,
    ) -> None:
        data = episode.critic
        if data is None:
            return
        self._weights = options.critic_credit_weights
        length = self._length[bisect_left((128, 256, 512), len(data.credit))]
        for i, step in enumerate(data.credit):
            progress = self._progress[bisect_right((0.05, 0.15, 0.50), step.score_before)]
            progress.add(data.mc_targets[i], values[i])
            phase = self._combat if step.in_combat else self._between
            # During warmup a tie can have all choices masked out for the actor.
            choice = episode.choices[i] if episode.policy_signal else episode.steps[i].has_choice
            if choice:
                length.add(episode.advantage, data.mc_targets[i] - values[i], plan.gae[i], plan.advantages[i])
            phase.add(values[i], data.mc_targets[i], choice, episode.advantage, plan.gae[i],
                      plan.advantages[i], episode.tied_group)

    def summary(self) -> JSONObject:
        if self._weights is None:
            return {}
        return {
            "by_progress": dict(zip(
                ("0-5%", "5-15%", "15-50%", "50%+"), (bucket.summary() for bucket in self._progress), strict=True,
            )),
            "by_length": dict(zip(
                ("1-128", "129-256", "257-512", "513+"), (bucket.summary() for bucket in self._length), strict=True,
            )),
            "combat": self._combat.summary(self._weights[0]),
            "between_combat": self._between.summary(self._weights[1]),
        }
