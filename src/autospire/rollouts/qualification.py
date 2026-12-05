"""GRPO precommitment and independent qualification of original slots."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field

from autospire.engine import GAME_BUILD
from autospire.identity import content_id
from autospire.json_types import JSONObject
from autospire.rollouts.trajectory import (
    FRESH_PROCESS,
    ArchiveOutcome,
    ArchiveScoreTarget,
    LiveArchiveError,
    LiveArchiveIdentity,
    _count,
    _string,
)


def online_policy_seed(base: int, lane: int, episode: int, seed: str, revision: int) -> int:
    payload = f"{base}:{lane}:{episode}:{revision}:{seed}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


@dataclass(frozen=True, slots=True)
class GrpoSlot:
    group_slot: int
    run_id: str
    policy_seed: int

    def __post_init__(self) -> None:
        _count(self.group_slot, "group slot")
        _string(self.run_id, "run ID")
        if type(self.policy_seed) is not int or not 0 <= self.policy_seed < 2**64:
            raise LiveArchiveError("policy seed must be an unsigned 64-bit integer")

    def seed(self, revision: int) -> int:
        return online_policy_seed(self.policy_seed, self.group_slot, 0, "", revision)

    def to_json(self) -> JSONObject:
        return {"group_slot": self.group_slot, "run_id": self.run_id, "policy_seed": str(self.policy_seed)}


@dataclass(frozen=True, slots=True)
class GrpoGroupPlan:
    start: LiveArchiveIdentity
    catalog_id: str
    slots: tuple[GrpoSlot, ...]
    score_target: ArchiveScoreTarget = ArchiveScoreTarget.REMAINING_PROGRESS
    plan_id: str = field(init=False)
    publication_id: str = field(init=False)
    policy_id: str = field(init=False)

    def __post_init__(self) -> None:
        policy_id = self.start.policy_id
        if (
            self.start.startup != FRESH_PROCESS or policy_id is None or len(self.slots) < 2
            or any(slot.group_slot != index for index, slot in enumerate(self.slots))
            or len({slot.run_id for slot in self.slots}) != len(self.slots)
            or len({slot.policy_seed for slot in self.slots}) != len(self.slots)
        ):
            raise LiveArchiveError("GRPO requires at least two distinct preallocated native runs and policy streams")
        object.__setattr__(self, "policy_id", policy_id)
        object.__setattr__(self, "score_target", ArchiveScoreTarget(self.score_target))
        object.__setattr__(self, "publication_id", self.start.publication_id(self.catalog_id))
        object.__setattr__(self, "plan_id", content_id("grpo_group_plan", self._body()))

    @classmethod
    def create(
        cls, start: LiveArchiveIdentity, catalog_id: str, *, group_size: int, policy_seed: int,
        score_target: ArchiveScoreTarget = ArchiveScoreTarget.REMAINING_PROGRESS,
    ) -> GrpoGroupPlan:
        if type(policy_seed) is not int or not 0 <= policy_seed < 2**64:
            raise LiveArchiveError("base policy seed must be an unsigned 64-bit integer")
        slots = tuple(
            GrpoSlot(index, str(uuid.uuid4()).upper(), online_policy_seed(policy_seed, index + 1, 0, start.seed, 0))
            for index in range(group_size)
        )
        return cls(start, catalog_id, slots, score_target)

    @property
    def start_id(self) -> str:
        return self.start.start_id

    def _body(self) -> JSONObject:
        start = self.start.start_fields()
        start.update({"start_id": self.start_id, "game_build": GAME_BUILD})
        return {
            "type": "grpo_group_plan", "version": 1, "start": start,
            "catalog_id": self.catalog_id, "publication_id": self.publication_id,
            "crystal_cache_sha256": self.start.crystal_cache_sha256, "policy_id": self.policy_id,
            "score_target": self.score_target.value, "slots": [slot.to_json() for slot in self.slots],
        }

    def to_json(self) -> JSONObject:
        return {**self._body(), "plan_id": self.plan_id}


@dataclass(frozen=True, slots=True)
class GrpoSlotReport:
    plan_id: str
    slot: GrpoSlot
    stop: str
    steps: int | None
    policy_decisions: int | None
    outcome: ArchiveOutcome | None
    score: float | None
    failure_code: str | None = None
    detail: str | None = None

    def to_json(self) -> JSONObject:
        return {
            "group_slot": self.slot.group_slot, "run_id": self.slot.run_id, "stop": self.stop,
            "steps": self.steps, "policy_decisions": self.policy_decisions,
            "outcome": self.outcome.to_json() if self.outcome is not None else None,
            "score": self.score, "failure_code": self.failure_code, "detail": self.detail,
        }


def qualified_scores(plan: GrpoGroupPlan, reports: Sequence[GrpoSlotReport]) -> tuple[float, ...] | None:
    """Seal the original ordered plan and return scores for its valid members."""
    if len(reports) != len(plan.slots) or any(
        report.plan_id != plan.plan_id or report.slot != slot
        for slot, report in zip(plan.slots, reports, strict=True)
    ):
        raise LiveArchiveError("qualification requires one report for every original GRPO slot in order")
    scores = tuple(report.score for report in reports if report.score is not None and report.failure_code is None)
    return scores if len(scores) >= 2 else None
