"""Plan same-seed groups and qualify their original slots in order."""

from __future__ import annotations

import hashlib
import uuid
from collections.abc import Sequence
from dataclasses import dataclass

from autospire.engine import EffectiveStart
from autospire.json_types import JSONObject
from autospire.rollouts.trajectory import (
    ArchiveOutcome,
    LiveArchiveError,
    _count,
    _string,
)


def online_policy_seed(base: int, lane: int, episode: int, seed: str, revision: int) -> int:
    payload = f"{base}:{lane}:{episode}:{revision}:{seed}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


@dataclass(frozen=True, slots=True)
class GroupSlot:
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


@dataclass(frozen=True, slots=True)
class GroupPlan:
    start: EffectiveStart
    policy_id: str
    slots: tuple[GroupSlot, ...]
    restart_prefix: tuple[int, ...] = ()
    restart_bookmark_id: int | None = None

    def __post_init__(self) -> None:
        if (
            not self.policy_id.strip()
            or len(self.slots) < 1
            or any(slot.group_slot != index for index, slot in enumerate(self.slots))
            or len({slot.run_id for slot in self.slots}) != len(self.slots)
            or len({slot.policy_seed for slot in self.slots}) != len(self.slots)
        ):
            raise LiveArchiveError("A fixed group requires at least one distinct preallocated native run and policy stream")

    @property
    def is_restart(self) -> bool:
        return bool(self.restart_prefix)

    @classmethod
    def create(
        cls, start: EffectiveStart, *, policy_id: str, group_size: int, policy_seed: int,
        restart_prefix: tuple[int, ...] = (),
        restart_bookmark_id: int | None = None,
    ) -> GroupPlan:
        if type(policy_seed) is not int or not 0 <= policy_seed < 2**64:
            raise LiveArchiveError("base policy seed must be an unsigned 64-bit integer")
        slots = tuple(
            GroupSlot(
                index, str(uuid.uuid4()).upper(),
                online_policy_seed(policy_seed, index + 1, 0, start.seed, 0),
            )
            for index in range(group_size)
        )
        return cls(
            start, policy_id, slots,
            restart_prefix=tuple(restart_prefix),
            restart_bookmark_id=restart_bookmark_id,
        )


@dataclass(frozen=True, slots=True)
class SinglePlan:
    """Single-slot rollout plan for evaluation, diagnostics, and benchmarks."""

    start: EffectiveStart
    policy_id: str
    slots: tuple[GroupSlot, ...]


@dataclass(frozen=True, slots=True)
class SlotReport:
    slot: GroupSlot
    stop: str
    steps: int | None
    policy_decisions: int | None
    outcome: ArchiveOutcome | None
    score: float | None
    failure_code: str | None = None
    detail: str | None = None

    @property
    def qualified(self) -> bool:
        return self.stop == "terminal" and self.failure_code is None and self.score is not None

    def to_json(self) -> JSONObject:
        return {
            "group_slot": self.slot.group_slot, "run_id": self.slot.run_id, "stop": self.stop,
            "steps": self.steps, "policy_decisions": self.policy_decisions,
            "outcome": self.outcome.to_json() if self.outcome is not None else None,
            "score": self.score, "failure_code": self.failure_code, "detail": self.detail,
        }


def qualified_scores(plan: GroupPlan, reports: Sequence[SlotReport]) -> tuple[float, ...] | None:
    """Seal the original ordered plan and return scores for its valid members."""
    if len(reports) != len(plan.slots) or any(
        report.slot != slot for slot, report in zip(plan.slots, reports, strict=True)
    ):
        raise LiveArchiveError("qualification requires one report for every original group slot in order")
    scores = tuple(report.score for report in reports if report.qualified and report.score is not None)
    return scores if len(scores) >= 1 else None
