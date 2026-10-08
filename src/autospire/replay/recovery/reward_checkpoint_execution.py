"""Execute an owned reward restart after the original source branch is consumed.

The source planner and saved/ready validators deliberately do not prove this
execution. This session binds published captures to actual submitted inputs and
seals the old branch before permitting one opaque, same-client restore. It never
sets game resources, consumes an unowned journal, or cancels the original offer.
"""

import hashlib
import json
from dataclasses import dataclass
from typing import Any, cast

from autospire.game.actions import ActionSpace
from autospire.game.wire import decision_response
from autospire.replay.recovery.recovery_session import RecoveryHandoff
from autospire.replay.recovery.reward_branch import OriginalRewardBranch, require_resource_evidence
from autospire.replay.recovery.reward_branch_source import RewardBranchSource
from autospire.replay.recovery.reward_checkpoint import (
    ReadyRewardCheckpointValidation,
    SavedRewardCheckpointValidation,
    validate_restored_reward_checkpoint,
    validate_saved_reward_checkpoint,
)
from autospire.replay.recovery.reward_combat_retirement import prove_combat_retirement
from autospire.replay.recovery.reward_restart_plan import RewardRestartPlan


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError("reward checkpoint execution: " + message)


def frozen(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


JOURNALS = (
    "creature_events",
    "played_cards",
    "drawn_cards",
    "generated_cards",
    "selections",
    "card_departures",
    "hand_flushes",
    "spawned_enemies",
    "player_hp_changes",
    "player_damage_received",
    "player_heals",
    "player_max_hp_changes",
    "energy_changes",
    "gold_changes",
    "turn_end_card_events",
    "blocked_auto_events",
    "potion_uses",
)


@dataclass(frozen=True, slots=True)
class RewardEpoch:
    validation: ReadyRewardCheckpointValidation
    header_json: str
    resources_json: str
    resume_source_sequence: int
    start_source_sequence: int


@dataclass(frozen=True, slots=True)
class _RewardHandoff:
    previous: "RewardCheckpointExecution"
    resumes: tuple[int, ...]


class RewardCheckpointExecution:
    """One raw-source session, one original branch and at most one owned load."""

    def __init__(
        self,
        plan: RewardRestartPlan,
        raw: bytes,
        *,
        build_sha256: str,
        _handoff: "_RewardHandoff | RecoveryHandoff | None" = None,
    ):
        require(type(plan) is RewardRestartPlan, "foreign source plan")
        plan.require_source(raw)
        require(
            not plan.earlier_resume_indices or type(_handoff) in {_RewardHandoff, RecoveryHandoff},
            "earlier reward reload execution unsupported",
        )
        require(
            plan.restored_callbacks.start == plan.restored_callbacks.stop,
            "restored reward callbacks require independent native consumption",
        )
        self._branch_source = RewardBranchSource.prove(plan)
        self.plan, self.raw, self.build_sha256 = plan, raw, build_sha256
        self._source_indices = {plan.row(i)["s"]: i for i in range(len(plan.source_rows_json))}
        require(
            len(self._source_indices) == len(plan.source_rows_json), "duplicate raw source sequence"
        )
        self.client: Any = None
        self.saved: SavedRewardCheckpointValidation | None = None
        self._branch: OriginalRewardBranch | None = None
        self.epoch: RewardEpoch | None = None
        self._last_source = -1
        self._capture: str | None = None
        self._ordinal = 0
        self._capture_input: dict[str, Any] | None = None
        self.actions: list[dict[str, Any]] = []
        self.loads: list[dict[str, Any]] = []
        self.archived_labels: list[dict[str, Any]] = []
        self.entry: dict[str, Any] | None = None
        self._cleanup_receipt: dict[str, Any] | None = None
        self._native_epoch: int | None = None
        self._handoff: _RewardHandoff | None = None
        self._prior_ready: ReadyRewardCheckpointValidation | RecoveryHandoff | None = None
        self.committed_combat_offset = 0
        self._adopt_handoff(_handoff)

    def _adopt_handoff(self, _handoff: _RewardHandoff | RecoveryHandoff | None) -> None:
        plan, raw, build_sha256 = self.plan, self.raw, self.build_sha256
        if isinstance(_handoff, RecoveryHandoff):
            _handoff.require_current(_handoff.client)
            require(
                _handoff.raw == raw
                and _handoff.build_sha256 == build_sha256
                and plan.earlier_resume_indices == _handoff.resume_indices,
                "invalid chronological session handoff",
            )
            self._prior_ready = _handoff
            self.client = _handoff.client
            self._native_epoch = _handoff.state["replay_evidence"]["checkpoint_epoch"]
            self._ordinal = (_handoff.capture or {}).get("capture_action_ordinal", 0)
            self._last_source = (
                next(
                    i
                    for i, row in enumerate(plan.source_rows_json)
                    if json.loads(row)["s"] == _handoff.start_sequence
                )
                - 1
            )
            self.committed_combat_offset = _handoff.completed_combats
        elif _handoff is not None:
            assert isinstance(_handoff, _RewardHandoff)
            previous = _handoff.previous
            require(
                previous._handoff is _handoff
                and previous.epoch is not None
                and previous.loads[-1]["status"] == "validated_ready"
                and previous.raw == raw
                and previous.build_sha256 == build_sha256
                and plan.earlier_resume_indices == _handoff.resumes
                and previous._last_source == previous.plan.new_offer_index - 1
                and frozen(previous.client.current)
                == frozen(previous.epoch.validation.ready_state),
                "invalid same-session reward handoff",
            )
            require(previous.entry is not None, "handoff lacks committed combat prefix")
            assert previous.entry is not None and previous.epoch is not None
            self._prior_ready = previous.epoch.validation
            self.client = previous.client
            self._native_epoch = previous.epoch.validation.epoch
            self._ordinal = previous._ordinal
            self._last_source = previous.plan.new_offer_index - 1
            self.committed_combat_offset = previous.entry["completed_combats"]

    def source_index(self, sequence: int) -> int:
        require(type(sequence) is int, "source sequence must be an integer")
        require(sequence in self._source_indices, "unknown raw source sequence")
        return self._source_indices[sequence]

    def completed_source(self, sequence: int) -> None:
        index = self.source_index(sequence)
        require(index == self._last_source + 1, "source consumer skipped or reordered a row")
        self._last_source = index

    def observe_start(self, state: dict[str, Any], client: Any) -> None:
        require(self.client is None and self.epoch is None, "session already started")
        require_resource_evidence(state)
        require(
            state["replay_evidence"].get("checkpoint_version") == 2
            and type(state["replay_evidence"].get("checkpoint_version")) is int,
            "missing native reward checkpoint capability",
        )
        require(state["replay_evidence"].get("checkpoint") is None, "startup already has a capture")
        self.client = client
        self._native_epoch = state["replay_evidence"].get("checkpoint_epoch")

    def record_input(
        self, sequence: int, tokens: tuple[str, ...], before: dict[str, Any], after: dict[str, Any]
    ) -> None:
        before, after = decision_response(before), decision_response(after)
        index = self.source_index(sequence)
        space = ActionSpace.from_response(before)
        command = space.command(tokens, revision=space.revision)
        space.validate_command(command)
        record = {
            "source_index": index,
            "source_sequence": sequence,
            "tokens": list(tokens),
            "command": command,
            "before_revision": space.revision,
            "after_revision": after["autospire"]["revision"],
        }
        ev = after.get("replay_evidence", {})
        if self._native_epoch is not None and self.epoch is None:
            require(
                type(ev.get("checkpoint_epoch")) is int
                and ev["checkpoint_epoch"] == self._native_epoch
                and type(before["replay_evidence"].get("checkpoint_epoch")) is int
                and before["replay_evidence"]["checkpoint_epoch"] == self._native_epoch,
                "native reward epoch changed",
            )
        if self.epoch is None:
            self._observe_capture(index, tokens, before, after, record)
        if self.saved is not None and self.epoch is None:
            require(self._branch is not None, "missing original reward branch")
            assert self._branch is not None
            self._branch.record_input(index, tokens, before, after, record)
        self.actions.append(record)

    def _observe_capture(
        self,
        index: int,
        tokens: tuple[str, ...],
        before: dict[str, Any],
        after: dict[str, Any],
        record: dict[str, Any],
    ) -> None:
        ev = after.get("replay_evidence", {})
        require(
            type(ev.get("checkpoint_version")) is int and ev["checkpoint_version"] == 2,
            "native checkpoint capability changed",
        )
        descriptor = ev.get("checkpoint")
        if descriptor is not None:
            require(type(descriptor) is dict, "invalid capture")
            if self._native_epoch is not None:
                require(
                    type(descriptor.get("epoch")) is int
                    and descriptor["epoch"] == self._native_epoch,
                    "published capture epoch changed",
                )
            encoded = frozen(descriptor)
            if encoded != self._capture:
                require(
                    self._capture_input is None and self.saved is None,
                    "owned target capture changed before restore",
                )
                ordinal = descriptor.get("capture_action_ordinal")
                require(
                    type(ordinal) is int and ordinal > self._ordinal,
                    "capture ordinal is not monotonic",
                )
                require(
                    descriptor.get("stage") in {"pre_room", "pre_finished_combat"},
                    "unsupported published capture",
                )
                if descriptor["stage"] == "pre_finished_combat":
                    self._bind_finished_capture(
                        index, tokens, before, after, record, descriptor, ordinal
                    )
                self._capture, self._ordinal = encoded, ordinal
        elif self._capture is not None:
            require(
                self._capture_input is None and self.saved is None,
                "capture disappeared before owned restore",
            )
            # Entering another room may retire an earlier checkpoint. It
            # is not the target reward save and owns no restore obligation.
            # Keep the ordinal high-water mark across that retirement.
            self._capture = None

    def _bind_finished_capture(
        self,
        index: int,
        tokens: tuple[str, ...],
        before: dict[str, Any],
        after: dict[str, Any],
        record: dict[str, Any],
        descriptor: dict[str, Any],
        ordinal: int,
    ) -> None:
        require(
            type(before.get("round")) is int
            and before["round"] > 0
            and after.get("decision") == "reward_screen"
            and descriptor.get("combat_ref") == before["replay_evidence"].get("energy_combat_ref")
            and descriptor.get("player_creature_ref")
            == before["replay_evidence"].get("energy_player_ref"),
            "finished capture is not bound to the original combat-ending input",
        )
        if self.plan.combat_start_index < index <= self.plan.combat_end_index:
            source = self.plan.row(index)
            context = before.get("context", {})
            # Recorder/capture floors are global; the decision
            # context uses the floor within the current act.
            require(
                all(
                    type(source.get(k)) is int
                    and type(descriptor.get(k)) is int
                    and source[k] == descriptor[k] == self.plan.completed_combat_end.get(k)
                    for k in ("act", "floor")
                )
                and type(context.get("act")) is int
                and context["act"] == source["act"]
                and type(context.get("floor")) is int
                and type(descriptor.get("act_floor")) is int
                and context["floor"] == descriptor["act_floor"],
                "original finished capture source location mismatch",
            )
            require(
                (
                    tokens[0] == "end_turn"
                    and source["t"] == "end_turn"
                    and source.get("side") == "player"
                    and type(source.get("n")) is int
                    and source["n"] == before["round"]
                )
                or (
                    tokens[0] == "play_card"
                    and source["t"] == "play"
                    and source.get("auto", False) is False
                )
                or (tokens[0] == "use_potion" and source["t"] in {"potion_start", "potion_used"})
                or (tokens[0] == "select_cards" and source["t"] == "pick"),
                "original finished capture command lacks its source input",
            )
            self._capture_input = {
                **record,
                "capture_action_ordinal": ordinal,
                "checkpoint_id": descriptor.get("id"),
                "combat_end_sequence": self.plan.completed_combat_end["s"],
            }
            self._cleanup_receipt = prove_combat_retirement(self.plan, before, after, record)

    def enter(
        self,
        state: dict[str, Any],
        *,
        pending_samples: list[dict[str, Any]],
        completed_combats: int,
    ) -> None:
        require(
            self.saved is None and self._last_source == self.plan.old_offer_index - 1,
            "original entry source prefix not consumed",
        )
        require(
            not pending_samples and type(completed_combats) is int and completed_combats > 0,
            "completed combat was not checked and committed before reward entry",
        )
        expected_combats = sum(
            self.plan.row(i)["t"] == "combat_end" for i in range(self.plan.old_offer_index)
        )
        require(completed_combats == expected_combats, "original combat commit count changed")
        require(self._capture_input is not None, "missing actual combat-ending capture input")
        assert self._capture_input is not None
        value = validate_saved_reward_checkpoint(
            self.plan,
            self.raw,
            state,
            expected_build_sha256=self.build_sha256,
            expected_capture_action_ordinal=self._ordinal,
            prior_ready=self._prior_ready,
        )
        require(
            value.capture.checkpoint_id == self._capture_input["checkpoint_id"],
            "wrong captured combat",
        )
        branch = OriginalRewardBranch(
            self._branch_source, value, retirement_proven=self._cleanup_receipt is not None
        )
        self.saved, self._branch = value, branch
        self.entry = {
            "sequence": self.plan.old_offer["s"],
            "completed_combats": completed_combats,
            "pending_samples": 0,
            "capture_input": self._capture_input,
        }

    def seal_branch(
        self,
        state: dict[str, Any],
        *,
        windows_idle: bool,
        cursors: dict[str, int],
        pending_samples: list[dict[str, Any]],
        noncombat: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        require(
            self.saved is not None
            and self.epoch is None
            and self._branch is not None
            and not self._branch.is_sealed,
            "missing or repeated original branch seal",
        )
        require(
            self._last_source == self.plan.exit_index - 1
            and windows_idle is True
            and not pending_samples,
            "original branch has unconsumed source or pending obligations",
        )
        assert self._branch is not None
        preserved: list[dict[str, Any]] = []
        archived: list[dict[str, Any]] = []
        for label in noncombat:
            index = self.source_index(label["sequence"])
            (
                archived if self.plan.old_offer_index <= index < self.plan.exit_index else preserved
            ).append(label)
        archived_labels = json.loads(frozen(archived))
        self._branch.seal(state, cursors=cursors)
        self.archived_labels = archived_labels
        return preserved, archived

    def restore(self, client: Any, state: dict[str, Any]) -> RewardEpoch:
        require(
            client is self.client
            and self._branch is not None
            and self._branch.matches_seal(state)
            and self.saved is not None
            and self.epoch is None
            and not self.loads,
            "restore lacks same-client sealed original branch",
        )
        assert self.saved is not None
        cap = self.saved.capture
        # Record the actual attempted opaque control before sending. A failed
        # restore poisons this session; it cannot be retried after native teardown.
        self.loads.append(
            {
                "source_exit_sequence": self.plan.row(self.plan.exit_index)["s"],
                "checkpoint_id": cap.checkpoint_id,
                "expected_epoch": cap.epoch,
                "capture_action_ordinal": cap.action_ordinal,
                "status": "attempted",
                "command": {
                    "cmd": "restore_replay_checkpoint",
                    "checkpoint_id": cap.checkpoint_id,
                    "expected_epoch": cap.epoch,
                },
            }
        )
        after = client.restore_replay_checkpoint(cap.checkpoint_id, expected_epoch=cap.epoch)
        ready = validate_restored_reward_checkpoint(self.saved, state, after)
        require_resource_evidence(after)
        ev = after["replay_evidence"]
        for key in JOURNALS:
            require(
                key in ev and type(ev[key]) is list and not ev[key],
                "fresh epoch has unknown history " + key,
            )
        epoch = RewardEpoch(
            ready,
            frozen(self.plan.saved_header),
            frozen(self.saved.saved_player),
            self.plan.resume["s"],
            self.plan.new_offer["s"],
        )
        self.epoch = epoch
        self._native_epoch = ready.epoch
        self._handoff = _RewardHandoff(
            self, (*self.plan.earlier_resume_indices, self.plan.resume_index)
        )
        self._last_source = self.plan.new_offer_index - 1
        self.loads[-1].update(
            status="validated_ready",
            new_epoch=ready.epoch,
            new_revision=ready.revision,
            saved_sha256=cap.save_sha256,
        )
        return epoch

    def audit(self) -> dict[str, Any]:
        value = {
            "enabled": True,
            "source_sha256": hashlib.sha256(self.raw).hexdigest(),
            "entry": self.entry,
            "actual_inputs": self.actions,
            "executed_reloads": self.loads,
            "projection_cleanup_receipt": self._cleanup_receipt,
            "archived_reward_labels": self.archived_labels,
            "resume_source_sequence": self.plan.resume["s"],
            "source_remap_exact": self.plan.row(self.plan.remap_index)["exact"],
            "source_remap_ambiguous": self.plan.row(self.plan.remap_index).get("ambiguous", 0),
            "source_ranges": {
                "old_offer": self.plan.old_offer["s"],
                "exit": self.plan.row(self.plan.exit_index)["s"],
                "new_offer": self.plan.new_offer["s"],
            },
            "saved": None
            if self.saved is None
            else {
                "checkpoint_id": self.saved.capture.checkpoint_id,
                "save_sha256": self.saved.capture.save_sha256,
                "source_potions_verified": self.saved.snapshot.source_potions_verified,
                "source_lineage": self.saved.source_lineage_audit,
                "source_card_ids": list(self.saved.snapshot.source_card_ids),
                "rng_counters": dict(self.saved.snapshot.rng_counters),
                "saved_projection_sha256": hashlib.sha256(
                    frozen(self.saved.capture.saved_projection).encode()
                ).hexdigest(),
            },
            "ready": None
            if self.epoch is None
            else {
                "epoch": self.epoch.validation.epoch,
                "revision": self.epoch.validation.revision,
                "player_ref": self.epoch.validation.player_ref,
                "player_creature_ref": self.epoch.validation.player_creature_ref,
                "run_ref": self.epoch.validation.run_ref,
                "room_ref": self.epoch.validation.room_ref,
                "reward_refs": list(self.epoch.validation.reward_refs),
                "ready_projection_sha256": hashlib.sha256(
                    frozen(self.epoch.validation.ready_projection).encode()
                ).hexdigest(),
            },
        }
        value.update(
            self._branch.audit()
            if self._branch is not None
            else {
                "original_reward_inputs": [],
                "original_gold_write_receipts": [],
                "sealed_original_state_sha256": None,
            }
        )
        return cast(dict[str, Any], json.loads(frozen(value)))  # no mutable internal proof escapes
