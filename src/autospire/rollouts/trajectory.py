"""Native run outcomes and scoring shared by rollout collection."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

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


class ArchiveScoreTarget(StrEnum):
    REMAINING_PROGRESS = "remaining-progress-v1"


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


def native_score(
    target: ArchiveScoreTarget | str, outcome: ArchiveOutcome, progress: NativeMilestones | None, ascension: int,
) -> float | None:
    ArchiveScoreTarget(target)
    if progress is None:
        return None
    if any(count > limit for count, limit in zip(
        progress.bosses_by_act, (1, 1, 2 if ascension == 10 else 1), strict=True,
    )):
        raise LiveArchiveError("progress exceeds the available native boss victories")
    return native_progress_score(progress)


def native_progress_score(progress: NativeMilestones) -> float:
    points = sum(
        act * (floors + 10 * bosses)
        for act, (floors, bosses) in enumerate(zip(progress.floors_by_act, progress.bosses_by_act, strict=True), 1)
    )
    return points / 191
