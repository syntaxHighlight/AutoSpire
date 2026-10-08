"""Blocked-auto source/native reconciliation owned by one replay attempt.

The simulator owns transfer outcomes. This tracker binds independently recorded
source receipts to the native journal and owns its active/retired combat epochs.
"""

import json
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import autospire.replay.evidence.blocked_auto as blocked_auto_adapter
from autospire.replay.evidence.source_turns import auto_play_turn_end, source_combat_round


@dataclass(eq=False)
class BlockedAutoTracking:
    available: bool = False
    timeline: blocked_auto_adapter.BlockedAutoTimeline | None = None
    input: blocked_auto_adapter.BlockedAutoInput | None = None
    retired_evidence: dict[str, dict[str, Any]] = field(default_factory=dict)
    transfers: list[dict[str, Any]] = field(default_factory=list)
    validated_draws: list[dict[str, Any]] = field(default_factory=list)
    roomless_combat: dict[str, Any] | None = None
    roomless_input: dict[str, Any] | None = None

    def observe(self, run):
        evidence = run.state.get("replay_evidence", {})
        if "blocked_auto_history_version" not in evidence:
            run.check(
                not self.available
                and not any(key in evidence for key in blocked_auto_adapter.FIELDS),
                "blocked-auto capability disappeared or unversioned",
            )
            return
        run.check(
            type(evidence["blocked_auto_history_version"]) is int
            and evidence["blocked_auto_history_version"] == 2,
            "unsupported blocked-auto capability",
        )
        self.available = True
        combat = evidence.get("blocked_auto_combat_ref")
        run.check(
            combat == evidence.get("creature_combat_ref")
            and evidence.get("blocked_auto_player_ref") == evidence.get("energy_player_ref"),
            "blocked-auto owner mismatch",
        )
        if combat in self.retired_evidence:
            run.check(
                blocked_auto_adapter._same(
                    {key: evidence.get(key) for key in blocked_auto_adapter.FIELDS},
                    self.retired_evidence[combat],
                ),
                "retired blocked-auto history changed",
            )
        elif self.timeline is not None:
            self.timeline.observe(evidence)
        else:
            run.check(
                type(evidence.get("blocked_auto_events")) is list
                and evidence["blocked_auto_events"] == []
                and type(evidence.get("pending_blocked_auto")) is list
                and evidence["pending_blocked_auto"] == [],
                "unbound blocked-auto operations",
            )

    def require_idle(self, run):
        self.observe(run)
        if self.timeline is not None:
            self.timeline.require_idle()

    def retire(self, run):
        self.require_idle(run)
        if self.timeline is not None:
            evidence = run.state["replay_evidence"]
            self.retired_evidence[self.timeline.domain["combat_ref"]] = deepcopy(
                {key: evidence.get(key) for key in blocked_auto_adapter.FIELDS}
            )
            self.timeline, self.input = None, None
        self.roomless_combat = None
        self.roomless_input = None

    def roomless_domain(self, run):
        evidence = run.state.get("replay_evidence", {})
        return {
            key: deepcopy(evidence.get(key))
            for key in (
                *blocked_auto_adapter.FIELDS,
                "creature_combat_ref",
                "energy_player_ref",
                "energy_pcs_ref",
            )
        }

    def freeze_input(self, run, prefix, action_sequence, source):
        if not self.available or "round" not in run.state:
            return None
        evidence = run.state["replay_evidence"]
        if run.current_room is None:
            # Some v7 sources omit the first room row and retain floor=0.
            # A validated combat_start can bind an empty journal, but cannot
            # authorize a transfer or manufacture a source/native floor mapping.
            anchor = self.roomless_combat
            matches = [
                (i, event) for i, event in enumerate(run.logs) if event.get("s") == action_sequence
            ]
            run.check(
                run.recorder_version == 7
                and self.timeline is None
                and anchor is not None
                and run.index >= anchor["index"]
                and len(matches) == 1
                and matches[0][0] >= anchor["index"]
                and type(action_sequence) is int
                and type(source.get("s")) is int
                and blocked_auto_adapter._same(run.logs[anchor["index"]], anchor["event"])
                and (
                    blocked_auto_adapter._same(matches[0][1], source)
                    or blocked_auto_adapter._same(run.logs[run.index], source)
                )
                and all(
                    type(row.get(k)) is int and row[k] == anchor["event"].get(k)
                    for row in (source, matches[0][1])
                    for k in ("act", "floor")
                ),
                "blocked-auto input missing validated source combat",
            )
            domain = self.roomless_domain(run)
            run.check(
                blocked_auto_adapter._same(domain, anchor["domain"])
                and all(
                    type(domain.get(k)) is str and domain[k]
                    for k in (
                        "blocked_auto_combat_ref",
                        "blocked_auto_player_ref",
                        "energy_pcs_ref",
                    )
                )
                and type(run.state.get("round")) is int
                and run.state["round"] > 0
                and all(
                    type(run.state.get("context", {}).get(k)) is int and run.state["context"][k] > 0
                    for k in ("act", "floor")
                )
                and run.state["context"]["act"] == anchor["event"]["act"],
                "blocked-auto roomless combat domain changed",
            )
            self.observe(run)
            return dict(
                roomless_empty=domain,
                context=deepcopy(run.state["context"]),
                action=tuple(prefix),
                round=run.state["round"],
            )
        if self.timeline is None:
            self.timeline = blocked_auto_adapter.BlockedAutoTimeline(
                combat_ref=evidence.get("blocked_auto_combat_ref"),
                player_ref=evidence.get("blocked_auto_player_ref"),
                player_kind="CHARACTER." + run.h["character"],
                pcs_ref=evidence.get("energy_pcs_ref"),
                act=run.current_room.get("act"),
                floor=run.current_room.get("floor"),
                act_floor=run.state["context"].get("floor"),
            )
        matches = [
            (i, event) for i, event in enumerate(run.logs) if event.get("s") == action_sequence
        ]
        run.check(
            len(matches) == 1
            and all(
                type(source.get(k)) is int and source[k] == run.current_room.get(k)
                for k in ("act", "floor")
            ),
            "blocked-auto actual input source mismatch",
        )
        return self.timeline.freeze_input(
            run.state,
            action=tuple(prefix),
            source_index=matches[0][0],
            source_event=matches[0][1],
            submitted_index=run.index,
            submitted_sequence=run.seq,
            room_sequence=run.current_room["s"],
            previous_hand=list(run.expected_hand),
            card_refs=run.cm,
            pending_discards=tuple(
                (
                    next(i for i, row in enumerate(run.logs) if row is source),
                    json.dumps(source, sort_keys=True),
                )
                for source in run.pending_departures
                if source["t"] == "discard"
            ),
            source_receipts=tuple(
                (i, json.dumps(row, sort_keys=True))
                for i, row in enumerate(run.logs)
                if row.get("t") in {"draw", "discard"}
                and (i >= run.index or any(row is prior for prior in run.pending_departures))
            ),
        )

    def bind_after_input(self, run, proof):
        if type(proof) is dict:
            self.input = None
            self.observe(run)
            run.check(
                blocked_auto_adapter._same(self.roomless_domain(run), proof["roomless_empty"])
                and (
                    "round" not in run.state
                    or blocked_auto_adapter._same(run.state.get("context"), proof["context"])
                ),
                "blocked-auto roomless input changed journal or domain",
            )
            self.roomless_input = proof
            run.checks["native_roomless_empty_blocked_auto_input"] += 1
        elif proof is not None:
            self.roomless_input = None
            self.timeline.bind_after_input(run.state.get("replay_evidence", {}), proof)
            self.input = proof
        else:
            self.roomless_input = None
            self.input = None
            self.observe(run)

    def require_flush(self, run, native, *, source_round, timeline):
        if timeline is not None:
            timeline.require_flush_boundary(
                native, source_round=source_round, flush_index=run.flush_cursor
            )
            return
        proof = self.roomless_input
        run.check(
            self.roomless_combat is not None
            and proof is not None
            and proof["action"] == ("end_turn",)
            and type(source_round) is int
            and type(native.get("round")) is int
            and native["round"] == source_round == proof["round"]
            and blocked_auto_adapter._same(self.roomless_domain(run), proof["roomless_empty"])
            and type(native.get("blocked_auto_cursor")) is int
            and native["blocked_auto_cursor"] == 0
            and type(native.get("blocked_auto_pending")) is list
            and native["blocked_auto_pending"] == [],
            "unbound or nonempty roomless blocked-auto flush",
        )

    def consume_source(self, run, source):
        # Older bundles did not expose rejected auto transfers. Preserve their
        # existing source path; any advertised stream must be read independently.
        if not self.available:
            run.checks["legacy_play_blocked"] += 1
            return
        if source.get("reason") in {"unplayable", "no_target"}:
            run.check(
                "preventer" not in source and "auto_type" not in source,
                "unsupported non-model blocked source",
            )
            # This legacy source shape authorizes no hand movement. Any native
            # blocked transfer remains unread and blocks the next boundary.
            run.checks["source_non_model_play_rejected"] += 1
            return
        run.check(self.available, "recorded blocked auto lacks native capability")
        self.observe(run)
        if self.timeline is None or self.timeline.cursor == len(self.timeline.rows):
            boundary = auto_play_turn_end(run.logs, run.index)
            completion = next(
                (event for event in run.logs[run.index + 1 :] if event.get("s") == boundary), None
            )
            run.check(
                run.state.get("decision") == "combat_play"
                and run.inputs.submitted_turn_end is None
                and run.effect_potion.pending is None
                and run.passive_turn.pending is None
                and completion is not None
                and completion.get("side") == "player"
                and source_combat_round(completion, run.recorder_version) == run.state.get("round"),
                "blocked auto missing actual input or explicit end turn",
            )
            run.inputs.act(
                run,
                ("end_turn",),
                source_sequence=boundary,
                source_event=completion,
                action_origin="blocked_auto_before_recorded_end_turn",
            )
            run.inputs.submitted_turn_end = boundary
        run.check(
            self.timeline is not None
            and self.input is not None
            and self.input.room_sequence == run.current_room.get("s"),
            "blocked-auto source input hand missing",
        )
        evidence = run.state["replay_evidence"]
        future_flushes = evidence.get("hand_flushes", [])[run.flush_cursor :]
        ceiling = future_flushes[0].get("blocked_auto_cursor") if future_flushes else None
        if run.effect_potion.pending is not None and not run.effect_potion.pending["window"].used:
            marker_ceiling = run.effect_potion.pending["window"].marker_cursors[
                "blocked_auto_cursor"
            ]
            run.check(ceiling is None or type(ceiling) is int, "invalid blocked-auto flush ceiling")
            ceiling = marker_ceiling if ceiling is None else min(ceiling, marker_ceiling)
        departures = [
            row
            for row in run.validated_departures
            if row["card_id"] == source.get("c")
            and row["event"] == "discard"
            and row["source_index"] < run.index
        ]
        draws = [
            row
            for row in self.validated_draws
            if row["card_id"] == source.get("c")
            and self.input.submitted_index <= row["source_index"] < run.index
        ]
        preview = deepcopy(self.timeline)
        transfer = preview.consume_source(
            source,
            run.index,
            self.input,
            ceiling=ceiling,
            departure=departures[-1] if departures else None,
            draw=draws[-1] if draws else None,
        )
        run.check(
            run.cm.get(transfer.card_id) == transfer.card_ref,
            "blocked-auto source mapping changed",
        )
        if transfer.initial_pile == "Hand":
            run.check(
                transfer.card_id in run.expected_hand, "blocked-auto source card already left hand"
            )
            run.expected_hand.remove(transfer.card_id)
        else:
            run.check(
                transfer.card_id not in run.expected_hand,
                "source discard did not remove blocked card",
            )
        self.timeline = preview
        self.transfers.append(
            {
                **vars(transfer),
                "source_index": run.index,
                "source_event": deepcopy(source),
                "source_sequence": source["s"],
                "input_source_index": self.input.source_index,
                "input_source_sequence": self.input.source_sequence,
                "input_submitted_index": self.input.submitted_index,
                "submitted_sequence": self.input.submitted_sequence,
                "input_action": list(self.input.action),
                "round": self.input.round,
                "input_start_cursor": self.input.start_cursor,
                "input_card_metadata": json.loads(self.input.hand_json)[transfer.card_ref],
                "source_draw_proof": deepcopy(draws[-1]) if draws else None,
                "source_departure_proof": (
                    deepcopy(departures[-1]) if transfer.initial_pile == "Discard" else None
                ),
                "room_sequence": self.input.room_sequence,
                "combat_ref": self.timeline.domain["combat_ref"],
                "origin": "native_blocked_auto_transfer",
            }
        )
        run.checks["native_blocked_auto_transfer"] += 1
