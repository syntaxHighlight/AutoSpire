"""Native run outcomes and scoring shared by rollout collection."""

from __future__ import annotations

from dataclasses import dataclass

from autospire.json_types import JSONObject, JSONValue

MAX_SAFE_COUNT = 2**53 - 1


@dataclass(frozen=True, slots=True)
class NativeMilestones:
    floors_by_act: tuple[int, int, int]
    bosses_by_act: tuple[int, int, int]

    @property
    def value(self) -> JSONObject:
        return {"floors_by_act": list(self.floors_by_act), "bosses_by_act": list(self.bosses_by_act)}


class LiveArchiveError(ValueError):
    """A rollout trajectory violates the current scoring or qualification contract."""


def _string(value: JSONValue, name: str) -> str:
    if not isinstance(value, str) or not value:
        raise LiveArchiveError(f"{name} must be a nonempty string")
    return value


def _count(value: JSONValue, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LiveArchiveError(f"{name} must be a nonnegative safe integer")
    if not 0 <= value <= MAX_SAFE_COUNT or int(value) != value:
        raise LiveArchiveError(f"{name} must be a nonnegative safe integer")
    return int(value)


@dataclass(frozen=True, slots=True)
class ArchiveOutcome:
    result: str
    source: str

    @property
    def victory_score(self) -> int:
        return int(self.result == "victory")

    def to_json(self) -> JSONObject:
        return {"result": self.result, "outcome_source": self.source}


ACT_PROGRESS_WEIGHTS = (1.0, 1.5, 2.0)
PROGRESS_MAX_POINTS_STANDARD = 115.0
PROGRESS_MAX_POINTS_ASCENSION_10 = 137.0


def native_score(progress: NativeMilestones | None, ascension: int) -> float | None:
    if progress is None:
        return None
    if any(count > limit for count, limit in zip(
        progress.bosses_by_act, (1, 1, 2 if ascension == 10 else 1), strict=True,
    )):
        raise LiveArchiveError("progress exceeds the available native boss victories")
    return native_progress_score(progress, ascension)


def native_progress_score(progress: NativeMilestones, ascension: int = 0) -> float:
    """Smooth, cliff-free floor and boss progress in [0, 1] with gentle act weights."""
    points = sum(
        weight * (floors + 10 * bosses)
        for weight, floors, bosses in zip(
            ACT_PROGRESS_WEIGHTS, progress.floors_by_act, progress.bosses_by_act, strict=True,
        )
    )
    max_points = PROGRESS_MAX_POINTS_ASCENSION_10 if ascension == 10 else PROGRESS_MAX_POINTS_STANDARD
    return min(points / max_points, 1.0)


def composite_return(
    progress_score: float,
    victory: int | bool,
    decisions: int,
    decision_budget: int,
    *,
    victory_weight: float = 0.25,
    efficiency_penalty: float = 0.03,
) -> float:
    """Combine smooth progress, binary victory bonus, and gentle decision-efficiency factor."""
    base = (1.0 - victory_weight) * progress_score + victory_weight * float(bool(victory))
    if efficiency_penalty <= 0.0 or decision_budget <= 0:
        return base
    ratio = min(max(decisions, 0) / decision_budget, 1.0)
    return base * (1.0 - efficiency_penalty * ratio)


def act_progress_scores(progress: NativeMilestones, ascension: int = 0) -> tuple[float, float, float]:
    """Per-act normalized progress in [0, 1] for short-horizon Critic supervision."""
    floors = progress.floors_by_act
    bosses = progress.bosses_by_act
    act3_max = 36 if ascension == 10 else 25
    return (
        min((floors[0] + 10 * bosses[0]) / 26, 1.0),
        min((floors[1] + 10 * bosses[1]) / 26, 1.0),
        min((floors[2] + 10 * bosses[2]) / act3_max, 1.0),
    )
