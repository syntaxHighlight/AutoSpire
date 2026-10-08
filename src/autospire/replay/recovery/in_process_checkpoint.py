"""One engine-owned in-process room restart after a reward checkpoint recovery.

This owner binds a real map action, exact source remap and saved projection.
It does not infer an equivalent state, edit source rows or drain old consumers.
The converter must seal its normal input boundary before calling restore.
"""

import hashlib
import json
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from autospire.game.actions import ActionSpace
from autospire.replay.recovery.checkpoint import _deck, _source_rng
from autospire.replay.recovery.checkpoint_lifecycle import (
    InProcessEpoch,
    PreRoomEntryContext,
    PreRoomLifecycle,
)
from autospire.replay.recovery.recovery_session import RecoveryHandoff
from autospire.replay.recovery.saved_snapshot import (
    SavedSourceSnapshotProof,
    prove_saved_source_snapshot,
    validate_saved_projection,
)


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError("in-process checkpoint: " + message)


def frozen(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


@dataclass(frozen=True, slots=True)
class AbandonedPowerTail:
    state_json: str
    cursor: int
    native_count: int
    audit_json: str


class InProcessCheckpointExecution:
    """First exact in-process restart only; failed restores cannot be retried."""

    def __init__(self, raw: bytes, *, after_sequence: int, build_sha256: str):
        self.raw_sha256 = hashlib.sha256(raw).hexdigest()
        self.rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        require(bool(self.rows) and all(type(row.get("s")) is int for row in self.rows)
                and len({row["s"] for row in self.rows}) == len(self.rows), "duplicate source sequence")
        self.indices = {row["s"]: i for i, row in enumerate(self.rows)}
        targets = [row for row in self.rows if row["s"] > after_sequence
                   and row.get("t") == "remap" and row.get("in_process") is True]
        require(bool(targets), "no later in-process restart")
        self.target = targets[0]
        index = self.indices[self.target["s"]]
        require(self.target.get("exact") is True, "inexact remap")
        require(index + 4 < len(self.rows), "truncated restart")
        self.deck, self.room = self.rows[index + 1:index + 3]
        require(self.deck["t"] == "deck" and self.room["t"] == "room" and self.room.get("kind") == "combat", "unsupported restart shape")
        self.opening: dict[str, Any] = next((r for r in self.rows[index + 3:] if r["t"] in {"combat_start", "room", "remap", "end"}), {})
        require(self.opening.get("t") == "combat_start", "missing resumed opening")
        previous = [row for row in self.rows[:index] if row["t"] == "room"]
        require(bool(previous), "missing original room")
        self.original_room = previous[-1]
        require(self.original_room["s"] > after_sequence and all(self.original_room.get(k) == self.room.get(k)
                == self.target.get(k) for k in ("act", "floor")), "restart room location differs")
        require(all(self.original_room.get(k) == self.room.get(k) for k in ("kind", "id", "coord")), "restart room differs")
        require(self.room.get("id") == self.opening.get("encounter"), "restart encounter differs")
        mapping = self.target.get("cards")
        require(isinstance(mapping, list) and all(isinstance(p, dict) and set(p) == {"from", "to"}
                and all(type(p[k]) is int and p[k] > 0 for k in ("from", "to")) for p in mapping), "invalid remap")
        require(len({p["from"] for p in mapping}) == len({p["to"] for p in mapping}) == len(mapping), "ambiguous remap")
        self.old_by_new = {p["to"]: p["from"] for p in mapping}
        require({c["c"] for c in self.deck["cards"]} == set(self.old_by_new) and
                len(self.deck["cards"]) == len(mapping), "remap is not full ordered deck")
        self.original_deck = [{**c, "c": self.old_by_new[c["c"]]} for c in self.deck["cards"]]
        self.entry_input_sequence = self.original_room["s"]
        self.boundary_sequence = self.target["s"]
        self.resume_sequence = self.target["s"]
        self.build_sha256 = build_sha256
        self.lifecycle = PreRoomLifecycle(
            PreRoomEntryContext(frozen(self.rows), frozen(self.original_room), frozen(self.room),
                                frozen(self.opening), frozen(self.target), frozen(self.original_deck),
                                frozen(self.epoch_header()), self.entry_input_sequence, self.resume_sequence,
                                self.build_sha256, self.raw_sha256),
            validate_source_save=self.validate_source_save,
            validate_permanent_bindings=self.validate_permanent_bindings,
            validate_restored_boundary=self.validate_restored_boundary,
        )
        self.tail: AbandonedPowerTail | None = None


    def record_input(self, sequence: int, tokens: tuple[str, ...], before: dict[str, Any], after: dict[str, Any]) -> None:
        self.lifecycle.record_input(sequence, tokens, before, after)

    def validate_source_save(self, cap: dict[str, Any]) -> None:
        saved = cap["saved_projection"]
        player = saved["players"][0]
        _source_rng(self.target["rng_state"], saved, player)
        _deck(self.deck["cards"], player["deck"])

    def epoch_header(self) -> dict[str, Any]:
        return {**self.rows[0], "s": self.target["s"], "starting_deck": self.deck["cards"]}

    def enter(self, state: dict[str, Any], noncombat: list[dict[str, Any]], bindings: dict[int, str],
              ordered_bindings: dict[int, str], client: Any, *, source_deck: list[dict[str, Any]],
              source_deck_sequence: int) -> None:
        self.lifecycle.enter(state, noncombat, bindings, ordered_bindings, client,
                             source_deck=source_deck, source_deck_sequence=source_deck_sequence)

    def validate_permanent_bindings(self, state: dict[str, Any], bindings: dict[int, str],
                                    ordered_bindings: dict[int, str]) -> None:
        require(set(ordered_bindings) == set(self.old_by_new.values()) and
                all(ordered_bindings.get(cid) == ref for cid, ref in bindings.items()), "original permanent bindings changed")

    @property
    def retired_source_ids(self) -> frozenset[int]:
        return frozenset(self.old_by_new.values())

    def prove_abandoned_power_tail(self, state: dict[str, Any], ledger: Any, *, windows_idle: bool) -> AbandonedPowerTail | None:
        require(self.lifecycle.capture is not None and self.lifecycle.noncombat_json is not None and not self.lifecycle.loads and windows_idle,
                "abandoned tail lacks owned idle source boundary")
        rows = state["replay_evidence"]["creature_events"]
        if ledger.cursor == len(rows):
            return None
        require(self.lifecycle.last_input is not None and self.lifecycle.last_input["tokens"] == ("end_turn",),
                "tail lacks actual final end_turn")
        assert self.lifecycle.last_input is not None
        last = self.lifecycle.last_input
        source = self.rows[self.indices[last["sequence"]]]
        require(source.get("t") == "end_turn" and source.get("side") == "player", "tail input is not source end_turn")
        before, after = json.loads(last["before_json"]), json.loads(last["after_json"])
        require(frozen(state) == last["after_json"], "state changed after final actual input")
        old, new = before["replay_evidence"], after["replay_evidence"]
        require(old.get("creature_combat_ref") == new.get("creature_combat_ref") == ledger.combat_ref
                and old.get("energy_player_ref") == new.get("energy_player_ref") == ledger.player_ref,
                "abandoned tail foreign domain")
        previous = old["creature_events"]
        require(type(ledger.cursor) is int and len(previous) <= ledger.cursor == len(rows) - 1
                and rows[:len(previous)] == previous and ledger.rows == rows,
                "tail is not a single new append-only event")
        start, stop = self.indices[last["sequence"]], self.indices[self.target["s"]]
        turns = [r for r in self.rows[start + 1:stop] if r.get("t") == "turn" and r.get("side") == "player"]
        require(bool(turns), "tail has no final source player turn")
        turn = turns[-1]
        require(before.get("round") == source.get("n") and after.get("round") == turn.get("n") == source["n"] + 1
                and all(r.get("t") == "map" for r in self.rows[self.indices[turn["s"]] + 1:stop]),
                "tail is not at player turn immediately before reload")
        require(not any((r.get("t") in {"pick", "potion_start", "potion_used", "outcome"}
                        or r.get("t") == "play" and r.get("auto") is not True
                        or r.get("t") == "end_turn" and r.get("side") == "player")
                        for r in self.rows[start + 1:stop]), "source has a later old input")
        row = rows[ledger.cursor]
        require(row.get("event") == "power" and row.get("cursor") == ledger.cursor
                and row.get("combat_ref") == ledger.combat_ref and row.get("player_ref") == ledger.player_ref
                and row.get("actor_ref") == ledger.player_ref and row.get("actor_is_player") is True
                and row.get("target_ref") in ledger.bindings.values() and row.get("target_ref") in ledger.hp
                and row.get("target_is_enemy") is True
                and row.get("target_kind") == ledger.kinds[row["target_ref"]]
                and row.get("round") == turn["n"] and row.get("side") == "player"
                and all(row.get(k) == self.room[k] for k in ("act", "floor")),
                "unsupported abandoned non-HP power suffix")
        entities, stats = state["autospire"]["enemies"], state["enemies"]
        require(len(entities) == len(stats) and all(
                entity["ref"] in ledger.bindings.values() and entity["ref"] in ledger.hp
                and entity["kind"] == ledger.kinds[entity["ref"]]
                and current["hp"] == ledger.hp[entity["ref"]]
                for entity, current in zip(entities, stats, strict=True)), "unaccounted enemy HP in abandoned tail")
        require(not ledger.pending_death_transitions and not ledger.unanchored_damage
                and all(new.get(k) == [] for k in ("pending_energy_sets", "pending_turn_end_cards",
                    "pending_blocked_auto", "pending_creature_death_transitions")), "pending native task in abandoned tail")
        audit = {"status": "unverified_source_abandoned_tail", "source_input": source,
                 "command": last["command"], "source_player_turn": turn["s"],
                 "before_response_sha256": hashlib.sha256(last["before_json"].encode()).hexdigest(),
                 "after_response_sha256": hashlib.sha256(last["after_json"].encode()).hexdigest(),
                 "before_native_count": len(previous), "original_cursor": ledger.cursor,
                 "native_count": len(rows), "complete_tail": deepcopy(row)}
        tail = AbandonedPowerTail(frozen(state), ledger.cursor, len(rows), frozen(audit))
        self.tail = tail
        return tail

    def restore(self, client: Any, state: dict[str, Any], *, noncombat: list[dict[str, Any]],
                discarded_pending: int, windows_idle: bool) -> InProcessEpoch:
        tail = (self.tail.state_json, self.tail.audit_json) if self.tail is not None else None
        return self.lifecycle.restore(client, state, noncombat=noncombat,
                                      discarded_pending=discarded_pending, windows_idle=windows_idle,
                                      abandoned_tail=tail)

    def validate_restored_boundary(self, before: dict[str, Any], after: dict[str, Any]) -> None:
        pass

    def audit(self) -> dict[str, Any]:
        return self.lifecycle.audit()


class ExternalCombatCheckpointExecution:
    """One external combat reload, armed by a validated same-client restore.

    The abandoned combat is isolated from committed training samples. Its
    remaining callbacks are archived without native consumption claims.
    No native history cursor is advanced.
    """

    def __init__(self, chain: Any, client: Any):
        from autospire.replay.recovery.reward_checkpoint import _pending_gate
        from autospire.replay.recovery.reward_checkpoint_chain import RewardCheckpointChain

        handoff: RecoveryHandoff
        if isinstance(chain, RewardCheckpointChain):
            require(all(step.raw == chain.raw and step.build_sha256 == chain.build_sha256
                        and step.client is client and step.epoch is not None
                        and step.loads[-1]["status"] == "validated_ready" for step in chain.steps),
                    "external reward prefix changed")
            handoff = RecoveryHandoff.reward(chain.pending)
        elif isinstance(chain, ExternalCombatCheckpointExecution):
            handoff = RecoveryHandoff.combat(chain, completed_combats=chain.handoff.completed_combats)
        else:
            require(type(chain) is RecoveryHandoff, "external reload lacks validated prior owner")
            handoff = chain
        handoff.require_current(client)
        self.handoff: RecoveryHandoff = handoff
        raw, build, source_sha = handoff.raw, handoff.build_sha256, handoff.source_sha256
        state, receipt, capture = handoff.state, handoff.receipt, handoff.capture
        _pending_gate(state["replay_evidence"])
        if handoff.resume_indices:
            require(receipt is not None and capture is not None
                    and type(receipt.get("epoch")) is int and receipt["epoch"] >= 2
                    and receipt["epoch"] == state["replay_evidence"].get("checkpoint_epoch")
                    and type(receipt.get("native_reload_count")) is int and receipt["native_reload_count"] >= 1
                    and capture.get("build_sha256") == build,
                    "external reload prior receipt changed")
        else:
            require(receipt is None and capture is None
                    and state["replay_evidence"].get("checkpoint_epoch") == 1
                    and state["replay_evidence"].get("checkpoint") is None,
                    "initial recovery session is not a fresh checkpoint run")
        source_rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        after_sequence = source_rows[handoff.resume_indices[-1]]["s"] if handoff.resume_indices else -1
        start_sequence = handoff.start_sequence
        resumes = [source_rows[i]["s"] for i in handoff.resume_indices]
        self.raw = raw
        self.raw_sha256 = hashlib.sha256(raw).hexdigest()
        require(self.raw_sha256 == source_sha, "external source changed")
        self.rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
        require(all(type(row.get("s")) is int for row in self.rows)
                and len({row["s"] for row in self.rows}) == len(self.rows), "duplicate source sequence")
        self.indices = {row["s"]: i for i, row in enumerate(self.rows)}
        candidates = [r for r in self.rows if r["s"] > after_sequence and r.get("t") == "resume"]
        require(bool(candidates), "no next chronological external resume")
        self.resume = candidates[0]
        ri = self.indices[self.resume["s"]]
        require(ri >= 2 and ri + 4 < len(self.rows), "truncated external reload")
        self.exit, self.header = self.rows[ri - 2:ri]
        self.target, self.deck, self.room = self.rows[ri + 1:ri + 4]
        require(self.exit.get("t") == "end" and self.exit.get("terminal_reason") == "left_run"
                and self.exit.get("is_game_over") is False and self.exit.get("capture_status") == "complete"
                and self.header.get("t") == "header" and self.header.get("replay_version") == 7
                and self.target.get("t") == "remap" and "in_process" not in self.target
                and self.target.get("exact") is True and self.deck.get("t") == "deck"
                and self.room.get("t") == "room" and self.room.get("kind") == "combat",
                "unsupported external reload shape")
        require(not any(r.get("t") in {"header", "end", "remap"}
                        for r in self.rows[self.indices[start_sequence] + 1:ri - 2]),
                "external reload skipped earlier source boundary")
        prior_rooms = [r for r in self.rows[:ri - 2] if r.get("t") == "room"]
        require(bool(prior_rooms), "missing external original room")
        self.original_room = prior_rooms[-1]
        require(self.original_room["s"] > after_sequence
                and all(self.original_room.get(k) == self.room.get(k)
                        for k in ("kind", "id", "coord", "depth", "room_type", "point_type"))
                and self.room.get("depth") == 1
                and all(r.get(k) == self.room.get(k) for r in (self.header, self.resume, self.target, self.deck)
                        for k in ("act", "floor")), "external reload room differs")
        oi = self.indices[self.original_room["s"]]
        require(oi >= 1, "missing source room departure")
        departure = self.rows[oi - 1]
        require(departure.get("t") == "room_exit" and departure.get("act") == self.room["act"]
                and departure.get("floor") == self.room["floor"] - 1,
                "external reload lacks adjacent source departure")
        decision, outcome = self.rows[oi - 3:oi - 1] if oi >= 3 else ({}, {})
        if outcome.get("t") == "outcome" and outcome.get("decision_type") == "map_node":
            require(decision.get("t") == "decision" and decision.get("decision_type") == "map_node"
                    and outcome.get("outcome") == "chosen"
                    and outcome.get("decision_id") == decision.get("decision_id")
                    and outcome.get("option_id") == self.room["coord"]
                    and all(r.get("act") == self.room["act"] and r.get("floor") == self.room["floor"] - 1
                            for r in (decision, outcome)), "external source map choice differs")
            choices = [o for o in decision.get("options", [])
                       if o.get("option_index") == outcome.get("option_index")]
            require(len(choices) == 1 and choices[0].get("option_id") == self.room["coord"]
                    and choices[0].get("option_kind") == "map_node"
                    and choices[0].get("presented") is True and choices[0].get("selectable") is True,
                    "external source map choice differs")
            self.entry_input_sequence = outcome["s"]
        else:
            # Older recorder paths omit the map choice. The room coordinate
            # identifies the source input; record_input must still own the
            # actual legal select_map_node command and newly produced save.
            require(not any(r.get("decision_type") == "map_node" for r in (decision, outcome)),
                    "external source has incomplete map choice")
            self.entry_input_sequence = self.original_room["s"]
        self.boundary_sequence, self.resume_sequence = self.exit["s"], self.resume["s"]
        self.opening = next((r for r in self.rows[ri + 4:]
                             if r.get("t") in {"combat_start", "room", "remap", "end", "resume"}), {})
        require(self.opening.get("t") == "combat_start" and self.opening.get("encounter") == self.room["id"]
                and self.opening.get("combat_id") == self.resume.get("combat_id")
                == f'{self.room["act"]}.{self.room["floor"]}:{self.room["id"]}',
                "external resumed opening differs")
        mapping = self.target.get("cards")
        require(isinstance(mapping, list) and all(isinstance(p, dict) and set(p) == {"from", "to"}
                and all(type(p[k]) is int and p[k] > 0 for k in ("from", "to")) for p in mapping), "invalid remap")
        require(len({p["from"] for p in mapping}) == len({p["to"] for p in mapping}) == len(mapping), "ambiguous remap")
        self.old_by_new = {p["to"]: p["from"] for p in mapping}
        require({c["c"] for c in self.deck["cards"]} == set(self.old_by_new)
                and len(self.deck["cards"]) == len(mapping)
                and frozen(self.deck["cards"]) == frozen(self.header.get("starting_deck")), "remap is not full ordered deck")
        self.original_deck = [{**c, "c": self.old_by_new[c["c"]]} for c in self.deck["cards"]]
        require(frozen(self.exit.get("final_deck")) == frozen(self.original_deck), "external final deck differs")
        self.build_sha256 = build
        self.lifecycle = PreRoomLifecycle(
            PreRoomEntryContext(frozen(self.rows), frozen(self.original_room), frozen(self.room),
                                frozen(self.opening), frozen(self.target), frozen(self.original_deck),
                                frozen(self.epoch_header()), self.entry_input_sequence, self.resume_sequence,
                                self.build_sha256, self.raw_sha256),
            client=client,
            validate_source_save=self.validate_source_save,
            validate_permanent_bindings=self.validate_permanent_bindings,
            validate_restored_boundary=self.validate_restored_boundary,
        )
        self.saved_snapshot: SavedSourceSnapshotProof | None = None
        self.teardown: dict[str, Any] | None = None
        self.actual_inputs: list[dict[str, Any]] = []
        self.permanent_bindings: dict[str, Any] | None = None
        self._retired_source_ids = frozenset(self.old_by_new.values())
        self.prior_ready_json = frozen(state)
        self.prior_receipt_json = frozen(receipt)
        self.prior_capture = capture
        self.armed = {"successful_reward_resumes": resumes,
                      "successful_resumes": resumes, "start_source_sequence": start_sequence,
                      "epoch": state["replay_evidence"]["checkpoint_epoch"],
                      "native_reload_count": receipt["native_reload_count"] if receipt is not None else 0,
                      "prior_capture_action_ordinal": (self.prior_capture or {}).get("capture_action_ordinal", 0),
                      "prior_save_generation": (self.prior_capture or {}).get("save_generation", 0),
                      "ready_sha256": hashlib.sha256(self.prior_ready_json.encode()).hexdigest()}

    def record_input(self, sequence: int, tokens: tuple[str, ...], before: dict[str, Any], after: dict[str, Any]) -> None:
        space = ActionSpace.from_response(before)
        command = space.command(tokens, revision=space.revision)
        self.actual_inputs.append({"source_sequence": sequence, "tokens": list(tokens),
            "command": command,
            "before_revision": space.revision, "after_revision": after["autospire"]["revision"]})
        if self.lifecycle.epoch is not None:
            return
        if self.lifecycle.is_entry_map_input(sequence, command):
            old, new = before["replay_evidence"], after["replay_evidence"]
            cap = new.get("checkpoint") or {}
            require(self.lifecycle.client is not None and frozen(self.lifecycle.client.current) == frozen(after)
                    and old.get("checkpoint_epoch") == new.get("checkpoint_epoch") == self.armed["epoch"]
                    and frozen(old.get("restored_checkpoint")) == frozen(new.get("restored_checkpoint"))
                    == self.prior_receipt_json
                    and type(cap.get("capture_action_ordinal")) is int
                    and cap["capture_action_ordinal"] > self.armed["prior_capture_action_ordinal"]
                    and type(cap.get("save_generation")) is int
                    and cap["save_generation"] > old.get("checkpoint_save_generation", -1)
                    >= self.armed["prior_save_generation"], "external map capture lacks owned reward handoff")
        if self.lifecycle.is_entry_map_input(sequence, command):
            from autospire.replay.recovery.reward_checkpoint import _pending_gate
            _pending_gate(after["replay_evidence"])
        self.lifecycle.record_input(sequence, tokens, before, after)

    def enter(self, state: dict[str, Any], noncombat: list[dict[str, Any]], bindings: dict[int, str],
              ordered_bindings: dict[int, str], client: Any, *, source_deck: list[dict[str, Any]],
              source_deck_sequence: int) -> None:
        self.lifecycle.enter(state, noncombat, bindings, ordered_bindings, client,
                             source_deck=source_deck, source_deck_sequence=source_deck_sequence)

    def validate_source_save(self, cap: dict[str, Any]) -> None:
        saved, _ = validate_saved_projection(cap["saved_projection"])
        require(cap.get("point_type") == self.room.get("point_type", "").capitalize()
                and saved.get("current_act_index") == self.room["act"] - 1,
                "external save map type or act differs")
        h, resume, initial = self.header, self.resume, self.rows[0]
        require(all(h.get(k) == initial.get(k) for k in ("seed", "character", "ascension", "replay_version",
                    "run_schema_version", "build_id", "build_id_full", "game_mode", "modifiers", "player_count"))
                and h.get("run_schema_version") == 9
                and h.get("game_mode") == "standard" and h.get("modifiers") == []
                and h.get("player_count") == 1, "external source run differs")
        header_fields = {"t", "s", "ms", "floor", "act", "replay_version", "run_schema_version", "seed",
            "build_id", "build_id_full", "mod_version", "character", "ascension", "starting_max_hp",
            "game_mode", "modifiers", "start_time", "platform_type", "player_count", "reloads", "starting_deck",
            "starting_relics", "rng_state", "mods", "potions", "relics", "harmony_owners", "full_console"}
        resume_fields = {"t", "s", "ms", "floor", "act", "reloads", "combat_id", "wall_clock", "run_time",
                         "hp", "gold", "deck_size", "rng_state", "potions", "relics"}
        require(not h.keys() - header_fields and not resume.keys() - resume_fields,
                "unsupported external source snapshot fields")
        self.saved_snapshot = prove_saved_source_snapshot(
            h, resume, self.deck["cards"], saved, version=7,
            expected_reload_count=self.armed["native_reload_count"] + 1,
            source_potions=h.get("potions"),
        )

    def epoch_header(self) -> dict[str, Any]:
        return deepcopy(self.header)

    def validate_permanent_bindings(self, state: dict[str, Any], bindings: dict[int, str],
                                    ordered_bindings: dict[int, str]) -> None:
        active = set(self.old_by_new.values())
        native = [c for c in state["autospire"]["cards"] if c.get("zone") == "deck"]
        require(set(ordered_bindings) == set(bindings) | active
                and all(type(cid) is int and cid > 0 and isinstance(ref, str) and bool(ref)
                        for cid, ref in ordered_bindings.items())
                and len(set(ordered_bindings.values())) == len(ordered_bindings)
                and all(ordered_bindings.get(cid) == ref for cid, ref in bindings.items()),
                "external permanent history bindings changed")
        require(len(native) == len(self.original_deck)
                and all(ordered_bindings[c["c"]] == n["ref"]
                        for c, n in zip(self.original_deck, native, strict=True)),
                "external active deck bindings changed")
        live_refs = {c["ref"] for c in native}
        tombstones = {cid: ref for cid, ref in bindings.items() if cid not in active}
        require(all(ref not in live_refs for ref in tombstones.values()),
                "external retired binding impersonates live deck")
        receipts = []
        for cid, ref in sorted(tombstones.items()):
            removals = [r for r in self.rows if self.armed["start_source_sequence"] < r["s"]
                        < self.original_room["s"] and r.get("t") == "remove" and r.get("c") == cid]
            require(len(removals) == 1, "external tombstone lacks owned source removal")
            removal = removals[0]
            index = self.indices[removal["s"]]
            pick = self.rows[index - 1]
            require(pick.get("t") == "pick" and pick.get("selector") == "human"
                    and pick.get("decision_id") == removal.get("decision_id")
                    and pick.get("decision_type") == "deck_select_remove"
                    and any(c.get("c") == cid and c.get("id") == removal.get("id") for c in pick.get("cards", [])),
                    "external tombstone source selection differs")
            inputs = [i for i in self.actual_inputs if i["source_sequence"] == pick["s"]
                      and i["tokens"][0] == "select_cards" and ref in i["tokens"][1:-1]]
            selections = [c for group in state["replay_evidence"].get("selections", []) for c in group
                          if c.get("ref") == ref and c.get("kind") == "CARD." + removal["id"]]
            require(len(inputs) == len(selections) == 1, "external tombstone lacks actual removal input")
            receipts.append({"source_cid": cid, "native_ref": ref, "source_remove_sequence": removal["s"],
                             "actual_pick_sequence": pick["s"], "native_selection": deepcopy(selections[0])})
        self._retired_source_ids = frozenset(ordered_bindings)
        self.permanent_bindings = {"active_source_ids": [c["c"] for c in self.original_deck],
                                   "preserved_tombstones": receipts,
                                   "retired_source_ids_after_restore": sorted(self._retired_source_ids)}

    @property
    def retired_source_ids(self) -> frozenset[int]:
        return self._retired_source_ids

    def prove_source_teardown(self, state: dict[str, Any], *, windows_idle: bool,
                              abandoned_attempt: dict[str, Any]) -> None:
        """Seal an entire discarded combat without claiming its callbacks were consumed.

        The converter owns sample commitment and supplies its isolation receipt.
        Source callbacks are retained verbatim; only input and lifecycle boundaries
        must be accounted for before the save can replace this stable native frame.
        """
        from autospire.replay.recovery.reward_checkpoint import _pending_gate

        require(self.lifecycle.capture is not None and self.lifecycle.noncombat_json is not None and windows_idle
                and self.lifecycle.last_input is not None and not self.lifecycle.loads, "external teardown lacks idle owned input")
        assert self.lifecycle.last_input is not None and self.lifecycle.entry_json is not None
        last = self.lifecycle.last_input
        require(frozen(state) == last["after_json"] and state.get("decision") == "combat_play"
                and type(state.get("player", {}).get("hp")) is int and state["player"]["hp"] > 0,
                "external teardown frame changed or is terminal")
        _pending_gate(state["replay_evidence"])
        sequences = abandoned_attempt.get("sample_sequences")
        require(set(abandoned_attempt) == {"entry_room_sequence", "boundary_sequence", "sample_sequences", "committed_samples"}
                and abandoned_attempt.get("entry_room_sequence") == self.original_room["s"]
                and abandoned_attempt.get("boundary_sequence") == self.boundary_sequence
                and type(abandoned_attempt.get("committed_samples")) is int
                and abandoned_attempt["committed_samples"] == 0
                and isinstance(sequences, list)
                and all(type(seq) is int and self.original_room["s"] < seq < self.boundary_sequence
                        and seq in self.indices for seq in sequences),
                "external discarded combat lacks complete sample isolation")
        require(self.exit.get("floors") == self.room["floor"], "external exit floor differs")
        suffix = self.rows[self.indices[last["sequence"]] + 1:self.indices[self.boundary_sequence]]
        # These records belong to an attempt excluded from training. Unknown
        # effects can be archived too: none of them establish restored state or
        # advance a native consumer. Source input and lifecycle transitions must
        # still be executed or rejected rather than silently skipped.
        boundaries = {"pick", "decision", "outcome", "potion_start", "potion_used", "potion_dropped",
                      "room", "room_exit", "combat_start", "combat_end", "header", "resume", "remap", "end",
                      "act", "replay_pause", "replay_resume", "gap", "buy", "rest", "resolve",
                      "console", "console_command", "control"}
        require(all(isinstance(row.get("t"), str) and row["t"] not in boundaries
                    and (row["t"] != "play" or row.get("auto") is True)
                    and (row["t"] != "end_turn" or row.get("side") == "enemy")
                    and all(key not in row or row[key] == self.room[key] for key in ("act", "floor"))
                    for row in suffix), "external abandoned suffix contains an input or lifecycle boundary")
        self.teardown = {"status": "unverified_source_abandoned_attempt", "source_exit_sequence": self.boundary_sequence,
                         "last_input_sequence": last["sequence"], "command": last["command"],
                         "state_sha256": hashlib.sha256(frozen(state).encode()).hexdigest(),
                         "sample_isolation": deepcopy(abandoned_attempt),
                         "records": [{"source": deepcopy(row), "native_event_consumed": False} for row in suffix]}

    def restore(self, client: Any, state: dict[str, Any], *, noncombat: list[dict[str, Any]],
                discarded_pending: int, windows_idle: bool) -> InProcessEpoch:
        require(client is self.lifecycle.client and self.teardown is not None
                and self.teardown["state_sha256"] == hashlib.sha256(frozen(state).encode()).hexdigest()
                and type(discarded_pending) is int and discarded_pending >= 0
                and discarded_pending == len(self.teardown["sample_isolation"]["sample_sequences"])
                and self.lifecycle.capture is not None
                and state["replay_evidence"].get("checkpoint_save_generation") == self.lifecycle.capture["save_generation"],
                "external restore lacks owned discarded attempt")
        epoch = self.lifecycle.restore(client, state, noncombat=noncombat,
                                discarded_pending=discarded_pending, windows_idle=windows_idle)
        self.lifecycle.loads[-1].update(source_exit_sequence=self.boundary_sequence, resume_source_sequence=self.resume_sequence,
                             source_remap_sequence=self.target["s"], source_teardown=deepcopy(self.teardown))
        return epoch

    def validate_restored_boundary(self, before: dict[str, Any], after: dict[str, Any]) -> None:
        from autospire.replay.recovery.reward_checkpoint import _object_refs, _pending_gate

        _pending_gate(after["replay_evidence"])
        old, new = before["autospire"], after["autospire"]
        require(isinstance(old.get("map"), list) and bool(old["map"])
                and frozen(old["map"]) == frozen(new.get("map")),
                "external restored map structure differs")
        # MapRef is a stable coordinate identifier, not an object-instance ID.
        # Exclude exactly this field; every other present/future field retains
        # the native identity gate. Prefix-based filtering would hide aliases.
        map_refs = _object_refs(old["map"])
        old_refs = _object_refs({k: v for k, v in old.items() if k != "map"})
        new_refs = _object_refs({k: v for k, v in new.items() if k != "map"})
        require(map_refs.isdisjoint(old_refs | new_refs), "external object reference aliases map coordinate")
        require(old_refs.isdisjoint(new_refs),
                "external restore reused old object reference")

    def audit(self) -> dict[str, Any]:
        return {**self.lifecycle.audit(), "mode": "external_combat", "armed_reward_prefix": deepcopy(self.armed),
                "boundary_source_sequence": self.boundary_sequence, "resume_source_sequence": self.resume_sequence,
                "remap_source_sequence": self.target["s"], "source_teardown": deepcopy(self.teardown),
                "actual_inputs": deepcopy(self.actual_inputs), "permanent_bindings": deepcopy(self.permanent_bindings)}
