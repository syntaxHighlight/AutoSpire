"""Bound chronological same-client reward loads without sharing a step's cursors or save."""
import json
from typing import Any, cast

from autospire.replay.recovery.recovery_session import RecoveryHandoff
from autospire.replay.recovery.reward_checkpoint_execution import (
    RewardCheckpointExecution,
    frozen,
    require,
)
from autospire.replay.recovery.reward_restart_plan import RewardRestartPlan


def validate_reload_limit(value: Any) -> int:
    require(type(value) is int and value >= 1, "reload limit must be a positive integer")
    return cast(int, value)


class RewardCheckpointChain:
    """Keep successful chronological owners, handing off only at validated ready."""

    def __init__(self, plans: list[RewardRestartPlan], raw: bytes, *, build_sha256: str,
                 reload_limit: int = 1, handoff: RecoveryHandoff | None = None):
        self.reload_limit = validate_reload_limit(reload_limit)
        require(bool(plans), "missing reward chain plan")
        self.raw, self.build_sha256 = raw, build_sha256
        self.plans = tuple(sorted(plans, key=lambda p: p.resume_index))
        require(not self.plans[0].earlier_resume_indices or handoff is not None, "reward chain lacks initial resume")
        require(len({p.resume_index for p in self.plans}) == len(self.plans), "duplicate reward chain resume")
        self.steps = [RewardCheckpointExecution(self.plans[0], raw, build_sha256=build_sha256, _handoff=handoff)]
        self.handoffs: list[dict[str, Any]] = []
        self.blocked: str | None = None

    @property
    def pending(self) -> RewardCheckpointExecution:
        return self.steps[-1]

    def advance(self, previous: RewardCheckpointExecution, client: Any) -> RewardCheckpointExecution:
        """Create the next owner at ready; the caller still seeds from previous."""
        require(previous is self.pending and previous.client is client and previous.epoch is not None
                and previous.loads[-1]["status"] == "validated_ready", "reward chain lacks successful prior owner")
        assert previous.epoch is not None
        require(frozen(client.current) == frozen(previous.epoch.validation.ready_state),
                "reward chain ready frame changed")
        if len(self.steps) >= self.reload_limit:
            return previous
        successful = tuple(step.plan.resume_index for step in self.steps)
        next_resumes = [i for i in range(previous.plan.resume_index + 1, len(previous.plan.source_rows_json))
                        if previous.plan.row(i)["t"] == "resume"]
        if not next_resumes:
            return previous
        candidates = [p for p in self.plans if p.resume_index == next_resumes[0]]
        if len(candidates) != 1:
            self.blocked = "next chronological resume lacks supported reward plan"
            return previous
        plan = candidates[0]
        require(plan.earlier_resume_indices == successful, "reward chain resume prefix is not contiguous")
        require(previous.raw == self.raw and previous.build_sha256 == self.build_sha256
                and previous._handoff is not None and previous._handoff.predecessor is previous
                and previous._handoff.resume_indices == successful, "reward chain handoff identity changed")
        assert previous._handoff is not None
        previous._handoff.require_current(client)
        try:
            following = RewardCheckpointExecution(plan, self.raw, build_sha256=self.build_sha256,
                                                  _handoff=previous._handoff)
        except (ValueError, KeyError, TypeError) as exc:
            # No new step/input/load exists yet. Keep the already validated
            # incoming epoch and its ordinary continuation, without skipping
            # this chronological boundary or retrying an attempted restore.
            self.blocked = "next reward owner unavailable: " + str(exc)
            return previous
        self.steps.append(following)
        self.handoffs.append({"previous_resume_sequence": previous.plan.resume["s"],
                              "next_resume_sequence": plan.resume["s"],
                              "incoming_epoch": previous.epoch.validation.epoch,
                              "capture_ordinal_high_water": following._ordinal,
                              "committed_combat_offset": following.committed_combat_offset,
                              "start_source_sequence": previous.plan.new_offer["s"]})
        return following

    def audit(self) -> dict[str, Any]:
        steps = [step.audit() for step in self.steps]
        value = dict(steps[0])
        value.update(reload_limit=self.reload_limit, steps=steps, handoffs=self.handoffs,
                     blocked=self.blocked,
                     actual_inputs=[v for step in steps for v in step["actual_inputs"]],
                     executed_reloads=[v for step in steps for v in step["executed_reloads"]])
        return cast(dict[str, Any], json.loads(frozen(value)))


def retain_committed_prefix(following: dict[str, Any], following_samples: list[dict[str, Any]], *,
                            actions: list[dict[str, Any]], samples: list[dict[str, Any]],
                            completed_combats: int) -> list[dict[str, Any]]:
    """Fold one ordinary segment once, even when the later load/segment failed.

    The offset used by the next owner's entry proof never enters output counts.
    """
    following["actions"] = actions + following.get("actions", [])
    following["completed_combats"] += completed_combats
    merged = samples + following_samples
    following["samples"] = len(merged)
    return merged
