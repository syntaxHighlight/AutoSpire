"""Run-weighted calibration of the frozen sampling Critic, in original RLOO group order."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from autospire.config import integer, real
from autospire.engine import RunTarget
from autospire.json_types import JSONObject

if TYPE_CHECKING:
    from autospire.representation.recipe_steps import RecipeStep
    from autospire.training.rloo_math import Rollout


@dataclass(frozen=True, slots=True)
class CriticMoments:
    """Sums of the within-run means of (prediction - outcome) and its square."""

    runs: int = 0
    wins: int = 0
    error_sum: float = 0.0
    squared_error_sum: float = 0.0

    def __add__(self, other: CriticMoments) -> CriticMoments:
        return CriticMoments(
            self.runs + other.runs,
            self.wins + other.wins,
            self.error_sum + other.error_sum,
            self.squared_error_sum + other.squared_error_sum,
        )

    @property
    def _target_centered_sq(self) -> float:
        # Compute the constant predictor after pooling groups over the whole window.
        return self.wins * (self.runs - self.wins) / self.runs if self.runs else 0.0

    @property
    def ev(self) -> float | None:
        denominator = self._target_centered_sq
        if not denominator:
            return None
        residual = self.squared_error_sum - self.error_sum**2 / self.runs
        return 1 - max(0.0, residual) / denominator

    @property
    def bss(self) -> float | None:
        denominator = self._target_centered_sq
        return 1 - self.squared_error_sum / denominator if denominator else None

    def to_json(self) -> JSONObject:
        return {
            "runs": self.runs, "wins": self.wins,
            "error_sum": self.error_sum, "squared_error_sum": self.squared_error_sum,
        }

    @classmethod
    def from_json(cls, fields: JSONObject) -> CriticMoments:
        runs = integer(fields, "runs", minimum=0)
        wins = integer(fields, "wins", minimum=0)
        error = real(fields, "error_sum", minimum=-wins)
        squared = real(fields, "squared_error_sum")
        if wins > runs:
            raise ValueError("Invalid curriculum Critic win count")
        # Errors have opposite signs on wins and losses. Cauchy-Schwarz also
        # bounds the squared sum, allowing for rounding across many groups.
        if error > runs - wins or squared > runs or error**2 > squared * runs * (1 + 1e-12):
            raise ValueError("Invalid curriculum Critic residual moments")
        return cls(runs, wins, error, squared)


@dataclass(frozen=True, slots=True)
class CurriculumObservation:
    target: RunTarget
    wins: int
    verified: int
    critic: CriticMoments


def collect_observations(
    groups: Sequence[Sequence[Rollout[RecipeStep]]],
    probabilities: NDArray[np.floating],
) -> tuple[CurriculumObservation, ...]:
    """Consume the frozen vector in round order, independently of minibatch partitioning."""
    observations = []
    cursor = 0
    for group in groups:
        first = group[0]
        assert first.character is not None and first.ascension is not None
        target = RunTarget(first.character, first.ascension)
        wins = verified = critic_runs = critic_wins = 0
        error_sum = squared_error_sum = 0.0
        for run in group:
            count = len(run.steps)
            if run.fork is not None:
                cursor += count
                continue
            verified += 1
            wins += int(run.reward)
            if not count:
                continue
            # Every settled state is supervised, including forced steps. A run with
            # no states still counts toward the win rate but cannot assess the Critic.
            values = probabilities[cursor:cursor + count]
            cursor += count
            errors = values - 1.0 if run.reward else values
            error_sum += float(errors.sum()) / count
            squared_error_sum += float(np.dot(errors, errors)) / count
            critic_runs += 1
            critic_wins += int(run.reward)
        observations.append(CurriculumObservation(
            target, wins, verified, CriticMoments(critic_runs, critic_wins, error_sum, squared_error_sum),
        ))
    assert cursor == len(probabilities)
    return tuple(observations)
