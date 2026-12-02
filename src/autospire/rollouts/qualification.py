"""GRPO precommitment and independent qualification of original slots."""

from __future__ import annotations

import hashlib
import math
import uuid
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from autospire.identity import content_id
from autospire.json_types import JSONObject, JSONValue
from autospire.rollouts.trajectory import (
    FRESH_PROCESS,
    GAME_BUILD,
    ArchiveOutcome,
    ArchiveScoreTarget,
    GrpoArchiveSlot,
    LiveArchiveError,
    LiveArchiveIdentity,
    TrajectoryResult,
    VerifiedLiveRun,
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

    def archive_slot(self, slot: GrpoSlot) -> GrpoArchiveSlot:
        if slot.group_slot >= len(self.slots) or self.slots[slot.group_slot] != slot:
            raise LiveArchiveError("slot is outside its GRPO plan")
        return GrpoArchiveSlot(self.plan_id, slot.group_slot)

    def identity(self, slot: GrpoSlot, *, startup: str) -> LiveArchiveIdentity:
        return replace(self.start, run_id=slot.run_id, startup=startup, grpo_slot=self.archive_slot(slot))

    def check(self, run: VerifiedLiveRun, slot: GrpoSlot) -> None:
        identity = run.identity
        if (
            identity.run_id != slot.run_id or identity.grpo_slot != self.archive_slot(slot)
            or identity.start_id != self.start_id or identity.policy_id != self.policy_id
            or run.initial.catalog_id != self.catalog_id or run.initial.publication_id != self.publication_id
        ):
            raise LiveArchiveError("run disagrees with its precommitted GRPO slot, start, publication and policy")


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


@dataclass(frozen=True, slots=True)
class GrpoGroup:
    plan_id: str
    runs: tuple[VerifiedLiveRun, ...]
    scores: tuple[float, ...]

    @property
    def run_ids(self) -> tuple[str, ...]:
        return tuple(run.identity.run_id for run in self.runs)

    def to_json(self) -> JSONObject:
        return {
            "type": "grpo_group", "plan_id": self.plan_id,
            "run_ids": list(self.run_ids), "scores": list(self.scores),
        }


@dataclass(frozen=True, slots=True)
class GrpoQualification:
    group: GrpoGroup | None
    complete_runs: tuple[VerifiedLiveRun, ...]
    slots: tuple[GrpoSlotReport, ...]


@dataclass(frozen=True, slots=True)
class BoundSlotResult(TrajectoryResult):
    """The collector's settlement for an already bound, original live slot."""

    plan_id: str
    slot: GrpoSlot
    stop: str
    failure: str | None
    steps: int | None
    policy_decisions: int | None
    missing_behavior: bool


def _summary_count(counts: JSONValue, key: str) -> int | None:
    if not isinstance(counts, dict) or key not in counts:
        return None
    return _count(counts[key], f"reported {key}")


def _qualified_score(
    plan: GrpoGroupPlan, run: VerifiedLiveRun, missing_behavior: bool,
) -> tuple[float | None, str | None, str | None]:
    if missing_behavior:
        return None, "missing_behavior_probability", None
    try:
        score = run.score(plan.score_target)
        if score is None:
            return None, "unknown_score", None
        if not math.isfinite(score):
            raise LiveArchiveError("nonfinite GRPO score")
    except LiveArchiveError as error:
        return None, "invalid_score", str(error)
    return score, None, None


def qualify_slot(
    plan: GrpoGroupPlan, slot: GrpoSlot, result: TrajectoryResult,
) -> tuple[GrpoSlotReport, VerifiedLiveRun | None]:
    """Return the compact report and any independently eligible auxiliary trajectory."""
    live = result if isinstance(result, BoundSlotResult) else None
    if live is not None:
        stop = live.stop
        raw_failure = live.failure
        mismatched = live.plan_id != plan.plan_id or live.slot != slot
        failed = raw_failure is not None
    else:
        summary = result.summary
        expected_slot = plan.archive_slot(slot).to_json()
        raw_stop = summary.get("stop")
        stop = raw_stop if isinstance(raw_stop, str) else "unknown"
        raw_failure = summary.get("failure")
        mismatched = summary.get("run_id") != slot.run_id or summary.get("grpo_slot") != expected_slot
        failed = summary.get("failed") is True or raw_failure is not None
    run = result.run
    score: float | None = None
    failure_code: str | None = None
    detail: str | None = None
    if mismatched:
        run = None
        failure_code = "slot_mismatch"
        detail = "reported run or slot disagrees with the precommitted GRPO plan"
    elif stop != "terminal" or failed:
        run = None
        failure_code = "collection_failure"
        detail = raw_failure if isinstance(raw_failure, str) else stop
    elif run is None:
        failure_code = "invalid_receipt"
        detail = "in-memory run lacks a verified terminal"
    elif live is None:
        try:
            plan.check(run, slot)
        except LiveArchiveError as error:
            run = None
            failure_code = "slot_mismatch"
            detail = str(error)
    if run is not None:
        missing_behavior = live.missing_behavior if live is not None else any(
            decision.behavior is None or decision.behavior.policy_id != plan.policy_id
            for decision in run.policy_decisions
        )
        score, failure_code, detail = _qualified_score(plan, run, missing_behavior)
    if live is not None:
        steps, decisions = live.steps, live.policy_decisions
    elif run is not None:
        steps, decisions = len(run.transitions), len(run.policy_decisions)
    else:
        counts = result.summary.get("counts")
        steps, decisions = _summary_count(counts, "trusted_successors"), _summary_count(counts, "substantive")
    return GrpoSlotReport(
        plan.plan_id, slot, stop, steps, decisions,
        run.outcome if run is not None else None, score, failure_code, detail,
    ), run


def qualified_scores(plan: GrpoGroupPlan, reports: Sequence[GrpoSlotReport]) -> tuple[float, ...] | None:
    """Seal the original ordered plan and return scores for its valid members."""
    if len(reports) != len(plan.slots) or any(
        report.plan_id != plan.plan_id or report.slot != slot
        for slot, report in zip(plan.slots, reports, strict=True)
    ):
        raise LiveArchiveError("qualification requires one report for every original GRPO slot in order")
    scores = tuple(report.score for report in reports if report.score is not None and report.failure_code is None)
    return scores if len(scores) >= 2 else None


def qualify_group(plan: GrpoGroupPlan, results: Sequence[TrajectoryResult]) -> GrpoQualification:
    if len(results) != len(plan.slots):
        raise LiveArchiveError("qualification requires one outcome for every original GRPO slot")
    outcomes = tuple(qualify_slot(plan, slot, result) for slot, result in zip(plan.slots, results, strict=True))
    reports = tuple(report for report, _ in outcomes)
    complete = tuple(run for _, run in outcomes if run is not None)
    scores = qualified_scores(plan, reports)
    group = None
    if scores is not None:
        members = tuple(run for report, run in outcomes if report.score is not None and run is not None)
        group = GrpoGroup(plan.plan_id, members, scores)
    return GrpoQualification(group, complete, reports)
