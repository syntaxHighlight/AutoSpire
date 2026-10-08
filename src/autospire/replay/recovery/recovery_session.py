"""Same-session ownership and budgets shared by chronological reload adapters."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Callable, cast


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError("recovery session: " + message)


def frozen(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def reload_budget(value: Any) -> int:
    require(type(value) is int and value > 0, "reload budget must be a positive integer")
    return int(value)


def bind_recording_completion(
    execution: tuple[dict[str, Any], list[dict[str, Any]]], logs: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Bind a segment's checked exit to the entire admitted source before selection."""
    result, samples = execution
    result = dict(result)
    proof = result.get("recording_end") or {}
    end = logs[-1] if logs else {}
    result["recording_complete"] = bool(
        result.get("success")
        or (
            samples
            and proof.get("origin") == "checked_recording_exit_v1"
            and not result.get("restart_error")
            and result.get("error") == "not terminal"
            and proof.get("sequence") == result.get("last_sequence") == end.get("s")
            and end.get("t") == "end"
            and end.get("terminal_reason") == "left_run"
            and end.get("capture_status") == "complete"
            and end.get("is_game_over") is False
        )
    )
    return result, samples


def select_execution(
    ordinary: tuple[dict[str, Any], list[dict[str, Any]]],
    native: tuple[dict[str, Any], list[dict[str, Any]]] | None,
    *,
    ascension: int,
    candidate_strategy: str = "native_checkpoint",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Choose one verified execution; never splice states or labels across runs."""
    from collections import defaultdict

    from autospire.replay.recovery.checkpoint_execution import sample_projection

    project = cast(Callable[..., str], sample_projection)

    previous, old_samples = ordinary
    prior_audit = previous.get("recovery_strategy", {})
    selected, reason = prior_audit.get("selected", "reconstruction"), "native_not_needed"
    use_candidate = False
    if native is not None:
        candidate, new_samples = native
        reason = "native_does_not_extend_validated_result"
        eligible = (
            len(new_samples) >= len(old_samples)
            and candidate.get("completed_combats", 0) >= previous.get("completed_combats", 0)
            and (
                not previous.get("recording_complete")
                or candidate.get("recording_complete")
                or candidate.get("success")
            )
            and (
                not previous.get("success")
                or candidate.get("success")
                and candidate.get("victory") == previous.get("victory")
            )
        )
        improvement = (
            len(new_samples) > len(old_samples)
            or candidate.get("completed_combats", 0) > previous.get("completed_combats", 0)
            or candidate.get("success")
            and not previous.get("success")
            or candidate.get("recording_complete")
            and not previous.get("recording_complete")
        )
        if eligible and improvement:
            grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
            offsets: dict[int, int] = defaultdict(int)
            for sample in new_samples:
                grouped[sample["sequence"]].append(sample)
            reason = "native_prefix_differs"
            for old in old_samples:
                sequence = old["sequence"]
                ordinal = offsets[sequence]
                offsets[sequence] += 1
                matches = grouped[sequence]
                if ordinal >= len(matches):
                    break
                new = matches[ordinal]
                try:
                    equal = not any(
                        old.get(k) != new.get(k) for k in ("sample_scope", "replay_resume_sequence")
                    ) and project([old], ascension=ascension) == project([new], ascension=ascension)
                except (ValueError, TypeError, KeyError, IndexError) as exc:
                    reason = "native_prefix_not_comparable: " + str(exc)
                    break
                if not equal:
                    break
            else:
                selected, reason = candidate_strategy, "validated_prefix_preserved"
                use_candidate = True
    result, samples = native if use_candidate and native is not None else ordinary
    result = dict(result)
    result["recovery_strategy"] = {
        "selected": selected,
        "reason": reason,
        "samples_spliced": False,
        "attempts": [
            *prior_audit.get("attempts", []),
            *[
                {
                    "strategy": name,
                    "samples": len(rows),
                    "completed_combats": summary.get("completed_combats", 0),
                    "success": bool(summary.get("success")),
                    "recording_complete": bool(summary.get("recording_complete")),
                    "last_sequence": summary.get("last_sequence"),
                    "error": summary.get("error"),
                    "restart_error": summary.get("restart_error"),
                }
                for name, (summary, rows) in [
                    *([] if prior_audit else [("reconstruction", ordinary)]),
                    *([(candidate_strategy, native)] if native is not None else []),
                ]
            ],
        ],
    }
    return result, samples


@dataclass(frozen=True)
class RecoveryHandoff:
    """Frozen proven predecessor; adapter type never selects the next resume."""

    raw: bytes
    build_sha256: str
    client: Any
    state_json: str
    capture_json: str | None
    resume_indices: tuple[int, ...]
    start_sequence: int
    completed_combats: int = 0
    predecessor: Any = None

    @property
    def state(self) -> dict[str, Any]:
        return cast(dict[str, Any], json.loads(self.state_json))

    @property
    def capture(self) -> dict[str, Any] | None:
        return json.loads(self.capture_json) if self.capture_json is not None else None

    @property
    def receipt(self) -> dict[str, Any] | None:
        return cast(dict[str, Any] | None, self.state["replay_evidence"].get("restored_checkpoint"))

    def require_current(self, client: Any) -> None:
        require(
            client is self.client and frozen(client.current) == self.state_json,
            "predecessor frame/client changed",
        )
        if self.resume_indices:
            from autospire.replay.recovery.in_process_checkpoint import (
                ExternalCombatCheckpointExecution,
            )
            from autospire.replay.recovery.reward_checkpoint_execution import (
                RewardCheckpointExecution,
            )

            owner = self.predecessor
            require(
                isinstance(owner, (RewardCheckpointExecution, ExternalCombatCheckpointExecution))
                and (owner.client if isinstance(owner, RewardCheckpointExecution) else owner.lifecycle.client) is client
                and (owner.epoch if isinstance(owner, RewardCheckpointExecution) else owner.lifecycle.epoch) is not None
                and owner.raw == self.raw
                and owner.build_sha256 == self.build_sha256,
                "handoff lacks owned validated predecessor",
            )
            if isinstance(owner, RewardCheckpointExecution):
                assert owner.epoch is not None
                require(
                    owner.loads[-1]["status"] == "validated_ready"
                    and self.state_json == frozen(owner.epoch.validation.ready_state)
                    and self.capture_json == frozen(owner.epoch.validation.saved.capture.metadata)
                    and self.resume_indices
                    == (*owner.plan.earlier_resume_indices, owner.plan.resume_index)
                    and self.start_sequence == owner.plan.new_offer["s"],
                    "reward handoff proof changed",
                )
            else:
                require(
                    owner.lifecycle.loads[-1]["status"] == "validated_opening"
                    and self.state_json == owner.lifecycle.epoch.state_json
                    and self.capture_json == frozen(owner.lifecycle.capture)
                    and self.resume_indices
                    == (*owner.handoff.resume_indices, owner.indices[owner.resume_sequence])
                    and self.start_sequence == owner.lifecycle.epoch.start_source_sequence,
                    "combat handoff proof changed",
                )
        else:
            require(
                self.predecessor is None and self.capture_json is None and self.receipt is None,
                "initial session impersonates a restored predecessor",
            )

    @property
    def source_sha256(self) -> str:
        return hashlib.sha256(self.raw).hexdigest()

    @classmethod
    def reward(cls, owner: Any, *, completed_combats: int | None = None) -> RecoveryHandoff:
        require(
            owner.epoch is not None and owner.loads[-1]["status"] == "validated_ready",
            "reward predecessor is not validated",
        )
        ready = owner.epoch.validation
        value = cls(
            owner.raw,
            owner.build_sha256,
            owner.client,
            frozen(ready.ready_state),
            frozen(ready.saved.capture.metadata),
            (*owner.plan.earlier_resume_indices, owner.plan.resume_index),
            owner.plan.new_offer["s"],
            owner.entry["completed_combats"] if completed_combats is None else completed_combats,
            owner,
        )
        value.require_current(owner.client)
        return value

    @classmethod
    def combat(cls, owner: Any, *, completed_combats: int) -> RecoveryHandoff:
        require(
            owner.lifecycle.epoch is not None and owner.lifecycle.loads[-1]["status"] == "validated_opening",
            "combat predecessor is not validated",
        )
        value = cls(
            owner.raw,
            owner.build_sha256,
            owner.lifecycle.client,
            owner.lifecycle.epoch.state_json,
            frozen(owner.lifecycle.capture),
            (*owner.handoff.resume_indices, owner.indices[owner.resume_sequence]),
            owner.lifecycle.epoch.start_source_sequence,
            completed_combats,
            owner,
        )
        value.require_current(owner.lifecycle.client)
        return value


class RecoverySession:
    """Reserve each chronological restore once across all adapter types."""

    def __init__(self, raw: bytes, build_sha256: str, *, limit: int, unified: bool = False):
        self.raw, self.build_sha256, self.limit = raw, build_sha256, reload_budget(limit)
        rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        self.resumes = tuple(row["s"] for row in rows if row.get("t") == "resume")
        self.attempts: list[dict[str, Any]] = []
        self.owners: list[Any] = []
        self.reason: str | None = None
        self.chain: Any = None
        self.plans: list[Any] = []
        self.unified = unified
        self.completed_combats = 0

    def reserve(self, owner: Any, sequence: int, client: Any) -> None:
        require(len(self.attempts) < self.limit, "shared reload budget exhausted")
        require(
            len(self.attempts) < len(self.resumes) and sequence == self.resumes[len(self.attempts)],
            "restore skipped earliest source resume",
        )
        if self.attempts:
            from autospire.replay.recovery.in_process_checkpoint import (
                ExternalCombatCheckpointExecution,
            )
            previous = self.attempts[-1]["owner"]
            loads = (previous.lifecycle.loads if isinstance(previous, ExternalCombatCheckpointExecution)
                     else previous.loads)
            require(loads and loads[-1]["status"] in {"validated_ready", "validated_opening"},
                    "prior restore was not validated; session cannot retry")
        require(getattr(owner, "raw", None) == self.raw, "restore source changed")
        require(
            all(a["resume_sequence"] < sequence and a["client"] is client for a in self.attempts),
            "duplicate, reordered or foreign-client restore",
        )
        require(owner.build_sha256 == self.build_sha256, "restore build changed")
        self.attempts.append({"resume_sequence": sequence, "client": client, "owner": owner})

    @property
    def exhausted(self) -> bool:
        return len(self.attempts) >= self.limit

    def next_owner(self, client, handoff):
        from . import in_process_checkpoint as in_process
        from . import reward_checkpoint_chain as reward_chain
        from . import reward_checkpoint_execution as reward_execution

        """Arm exactly the next source resume; unsupported grammar never skips it."""
        if self.exhausted:
            self.reason = "shared reload budget exhausted"
            return None
        rows = [json.loads(line) for line in handoff.raw.splitlines() if line.strip()]
        last = handoff.resume_indices[-1] if handoff.resume_indices else -1
        next_index = next(
            (i for i, row in enumerate(rows) if i > last and row.get("t") == "resume"), None
        )
        if next_index is None:
            return None
        plan = next((p for p in self.plans if p.resume_index == next_index), None)
        try:
            if plan is not None and (
                self.unified
                or self.chain is None
                or len(self.chain.steps) < self.chain.reload_limit
            ):
                if self.chain is None:
                    self.chain = reward_chain.RewardCheckpointChain(
                        [p for p in self.plans if p.resume_index >= next_index],
                        handoff.raw,
                        build_sha256=handoff.build_sha256,
                        reload_limit=self.limit,
                        handoff=handoff,
                    )
                    owner = self.chain.pending
                else:
                    owner = reward_execution.RewardCheckpointExecution(
                        plan, handoff.raw, build_sha256=handoff.build_sha256, _handoff=handoff
                    )
                    self.chain.steps.append(owner)
                return owner
            if plan is not None:
                self.reason = "reward reload budget exhausted"
                return None
            owner = in_process.ExternalCombatCheckpointExecution(handoff, client)
            self.owners.append(owner)
            return owner
        except (ValueError, KeyError, TypeError) as exc:
            self.reason = str(exc)
            return None


def discarded_combat_sample_receipt(owner, *, committed, pending, noncombat, room, combat_finished):
    """Prove that replacing this attempt cannot publish any of its labels."""
    from .in_process_checkpoint import require as check

    start, end = owner.original_room["s"], owner.boundary_sequence
    check(
        not combat_finished
        and room is not None
        and all(
            room.get(k) == owner.original_room.get(k) for k in ("s", "act", "floor", "kind", "id")
        ),
        "discarded attempt is not the active unfinished combat",
    )
    check(
        all(type(sample.get("sequence")) is int for sample in [*committed, *pending, *noncombat]),
        "discarded attempt has unpositioned samples",
    )
    check(
        not any(start < sample["sequence"] < end for sample in committed),
        "discarded attempt already has committed samples",
    )
    check(
        all(
            start < sample["sequence"] < end and sample.get("sample_scope") != "noncombat"
            for sample in pending
        ),
        "discarded attempt includes foreign pending samples",
    )
    check(
        all(sample["sequence"] <= owner.entry_input_sequence for sample in noncombat),
        "discarded attempt includes unverified noncombat labels",
    )
    return {
        "entry_room_sequence": start,
        "boundary_sequence": end,
        "sample_sequences": [sample["sequence"] for sample in pending],
        "committed_samples": 0,
    }
