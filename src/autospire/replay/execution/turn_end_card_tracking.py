"""Turn-end card evidence lifecycle owned by one replay attempt.

The simulator emits operations; this tracker freezes source input, checks the
completion/flush partitions, and commits native cursor and source hand together.
"""

import collections
import json
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import autospire.replay.evidence.turn_end_cards as turn_end_card_adapter
from autospire.replay.evidence.source_cards import native_retained_hand, retained_hand
from autospire.replay.evidence.source_turns import auto_play_turn_end, source_combat_round


@dataclass(eq=False)
class TurnEndCardTracking:
    available: bool = False
    version: int | None = None
    timeline: turn_end_card_adapter.TurnEndCardTimeline | None = None
    pending_input: dict[str, Any] | None = None
    retired_evidence: dict[str, dict[str, Any]] = field(default_factory=dict)
    transfers: list[dict[str, Any]] = field(default_factory=list)
    terminal_dispositions: list[dict[str, Any]] = field(default_factory=list)

    def observe(self, run):
        evidence = run.state.get("replay_evidence", {})
        if "turn_end_card_history_version" not in evidence:
            run.check(not self.available, "turn-end card capability disappeared")
            return
        run.check(
            type(evidence["turn_end_card_history_version"]) is int
            and evidence["turn_end_card_history_version"] == 4,
            "unsupported turn-end card capability",
        )
        run.check(
            self.version is None or self.version == evidence["turn_end_card_history_version"],
            "turn-end card capability changed",
        )
        self.version = evidence["turn_end_card_history_version"]
        self.available = True
        run.check(
            isinstance(evidence.get("turn_end_card_events"), list),
            "pending or missing turn-end card history",
        )
        combat = evidence.get("turn_end_card_combat_ref")
        if combat in self.retired_evidence:
            run.check(
                all(
                    json.dumps(evidence.get(k), sort_keys=True) == json.dumps(v, sort_keys=True)
                    for k, v in self.retired_evidence[combat].items()
                ),
                "retired turn-end card history changed",
            )
            return
        if self.timeline is not None:
            run.check(
                combat == self.timeline.domain["combat_ref"],
                "turn-end card epoch changed before source boundary",
            )
            proof = self.pending_input
            completion = proof.get("completion_event", {}) if proof is not None else {}
            terminal_window = (
                proof is not None
                and proof.get("input_action") == ("end_turn",)
                and proof.get("completion_index") == len(run.logs) - 1
                and completion.get("t") == "end"
                and completion.get("terminal_reason") == "death"
                and completion.get("capture_status") == "complete"
                and completion.get("is_game_over") is True
                and type(completion.get("hp")) is int
                and completion["hp"] == 0
                and run.state.get("decision") == "game_over"
                and run.state.get("victory") is False
                and type(run.state.get("player", {}).get("hp")) is int
                and run.state["player"]["hp"] == 0
            )
            self.timeline.observe(evidence, allow_terminal_cancellation=terminal_window)
        else:
            run.check(
                evidence["turn_end_card_events"] == []
                and evidence.get("pending_turn_end_cards") == [],
                "unbound native turn-end card operations",
            )

    def require_idle(self, run):
        run.blocked_auto.require_idle(run)
        self.observe(run)
        run.check(self.pending_input is None, "missing source turn-end card completion")
        if self.timeline is not None:
            self.timeline.require_idle()

    def retire(self, run):
        self.require_idle(run)
        if self.timeline is not None:
            evidence = run.state["replay_evidence"]
            self.retired_evidence[self.timeline.domain["combat_ref"]] = deepcopy(
                {
                    k: evidence.get(k)
                    for k in (
                        "turn_end_card_history_version",
                        "turn_end_card_combat_ref",
                        "turn_end_card_player_ref",
                        "turn_end_card_events",
                        "pending_turn_end_cards",
                    )
                }
            )
            self.timeline = None

    def bind_input(self, run, action_sequence):
        if not self.available:
            return
        # v6 records ordinary turn-end exhaustion before end_turn. Those
        # already removed source cards remain unproved until this actual
        # input produces the independent departure history. Freeze their
        # bound instances too, without restoring them to expected_hand.
        source_hand = list(run.expected_hand)
        native_hand = {card["ref"]: card for card in run.cards("hand")}
        for departure in run.pending_departures:
            cid = departure.get("c")
            card = native_hand.get(run.cm.get(cid))
            run.check(
                cid not in source_hand
                and card is not None
                and card["kind"] == "CARD." + departure.get("id", "")
                and ("up" not in departure or card["upgrade"] == departure["up"])
                and (
                    run.current_room is None
                    or all(
                        type(departure.get(k)) is int and departure[k] == run.current_room.get(k)
                        for k in ("act", "floor")
                    )
                ),
                "turn-end card pending departure input mismatch",
            )
            source_hand.append(cid)
        run.check(
            collections.Counter(run.cm[cid] for cid in source_hand)
            == collections.Counter(card["ref"] for card in run.cards("hand")),
            "turn-end card input hand mismatch",
        )
        evidence = run.state["replay_evidence"]
        combat = evidence.get("turn_end_card_combat_ref")
        run.check(
            isinstance(combat, str)
            and bool(combat)
            and combat == evidence.get("creature_combat_ref")
            and evidence.get("turn_end_card_player_ref") == evidence.get("energy_player_ref"),
            "turn-end card input owner mismatch",
        )
        # Empty journals remain compatible with debug fixtures without a real
        # source room. Such inputs cannot authorize any implicit card transfer.
        if self.timeline is None and run.current_room is not None:
            self.timeline = turn_end_card_adapter.TurnEndCardTimeline(
                combat_ref=combat,
                player_ref=evidence["energy_player_ref"],
                player_kind="CHARACTER." + run.h["character"],
                pcs_ref=evidence.get("energy_pcs_ref"),
                act=run.current_room.get("act"),
                floor=run.current_room.get("floor"),
                act_floor=run.state["context"].get("floor"),
            )
            self.timeline.observe(evidence)
        run.check(type(run.state.get("round")) is int, "turn-end card input round missing")
        source = next(
            (event for event in run.logs[run.index :] if event.get("s") == action_sequence), None
        )
        completion = action_sequence if source and source.get("t") == "end_turn" else None
        if completion is None:
            completion = auto_play_turn_end(run.logs, run.index)
        if completion is None:
            # Existing terminal inference owns its source effects. Empty card
            # history can finish there; a nonempty journal still needs a flush.
            source = next(
                (
                    event
                    for event in run.logs[run.index :]
                    if event.get("t") in {"combat_end", "end", "replay_pause", "room", "header"}
                ),
                None,
            )
            run.check(
                source is not None and source.get("t") in {"combat_end", "end"},
                "turn-end card source completion missing",
            )
            completion = source["s"]
        matches = [
            (i, row)
            for i, row in enumerate(run.logs[run.index :], start=run.index)
            if row.get("s") == completion
        ]
        run.check(len(matches) == 1, "ambiguous turn-end card source completion")
        completion_index, completion_event = matches[0]
        if run.current_room is not None:
            run.check(
                all(
                    type(run.e.get(k)) is int and run.e[k] == run.current_room.get(k)
                    for k in ("act", "floor")
                ),
                "turn-end card input source location mismatch",
            )
            if completion_event["t"] != "end":
                run.check(
                    all(
                        type(completion_event.get(k)) is int
                        and completion_event[k] == run.current_room.get(k)
                        for k in ("act", "floor")
                    ),
                    "turn-end card completion source location mismatch",
                )
        self.pending_input = {
            "source_sequence": completion,
            "submitted_sequence": run.seq,
            "completion_index": completion_index,
            "completion_event": deepcopy(completion_event),
            "room_sequence": run.current_room["s"] if run.current_room is not None else None,
            "round": run.state["round"],
            "combat_ref": combat,
            "hand": source_hand,
            "cards": deepcopy(native_hand),
            "input_cards": deepcopy(
                {card["ref"]: card for card in run.state["autospire"]["cards"]}
            ),
            "flush_cards": deepcopy(native_hand),
            "draw_start_cursor": run.drawn_cursor,
            "source_index": run.index,
            "closed": False,
            "input_action": ("end_turn",),
            "input_start_cursor": self.timeline.cursor if self.timeline is not None else 0,
            "terminal_input_evidence": deepcopy(
                {
                    key: evidence[key]
                    for key in turn_end_card_adapter.TERMINAL_AUXILIARY_KEYS
                    if key in evidence
                }
            ),
            "departure_start_cursor": run.departure_cursor,
            "pending_departure_sources": [
                {
                    "source_index": next(
                        i for i, candidate in enumerate(run.logs) if candidate is row
                    ),
                    "source_event": deepcopy(row),
                }
                for row in run.pending_departures
            ],
        }

    def guard_source(self, run, event):
        proof = self.pending_input
        if proof is None:
            return
        run.check(
            (run.current_room["s"] if run.current_room is not None else None)
            == proof["room_sequence"],
            "turn-end card source room changed",
        )
        if run.current_room is not None:
            final_completion = (
                event.get("t") == "end"
                and run.index == proof["completion_index"] == len(run.logs) - 1
                and json.dumps(event, sort_keys=True)
                == json.dumps(proof["completion_event"], sort_keys=True)
            )
            # Recorder end snapshots may omit combat location. Only this exact
            # frozen final completion inherits the still-bound room; explicit
            # location fields retain their strict native/source assertion.
            run.check(
                all(
                    (final_completion and k not in event)
                    or (type(event.get(k)) is int and event[k] == run.current_room.get(k))
                    for k in ("act", "floor")
                ),
                "turn-end card source location changed",
            )
        if not proof["closed"] and event["t"] in {"draw", "shuffle", "transform"}:
            affected = (
                {event.get("c")}
                if event["t"] == "draw"
                else set(event.get("order_c", []))
                if event["t"] == "shuffle"
                else {event.get("from_c"), event.get("to_c")}
            )
            operations = run.state["replay_evidence"].get("turn_end_card_events", [])
            start_cursor = self.timeline.cursor if self.timeline is not None else 0
            moved = {
                row["card_ref"]
                for row in operations[start_cursor:]
                if row.get("stage") == "authorized" and row.get("round") == proof["round"]
            }
            run.check(
                not any(run.cm.get(cid) in moved for cid in affected),
                "turn-end card redrawn or recycled before source completion",
            )

    def consume_flush(self, run, native, *, source_round, source_flush=None):
        proof = self.pending_input
        run.check(
            proof is not None and not proof["closed"] and proof["round"] == source_round,
            "unbound source turn-end card flush",
        )
        self.observe(run)
        run.blocked_auto.observe(run)
        blocked_preview = deepcopy(run.blocked_auto.timeline)
        if run.blocked_auto.available:
            run.blocked_auto.require_flush(
                run, native, source_round=source_round, timeline=blocked_preview
            )
        preview = deepcopy(self.timeline)
        prior_hand = list(run.expected_hand)
        matched_exhausts = {}
        if self.version == 4 and preview is not None:
            evidence = run.state["replay_evidence"]
            candidates = [
                row
                for row in evidence["turn_end_card_events"][
                    preview.cursor : native["turn_end_card_cursor"]
                ]
                if row["stage"] == "operation_completed" and row["target_pile"] == "Exhaust"
            ]
            for row in candidates:
                matches = [cid for cid in proof["hand"] if run.cm.get(cid) == row["card_ref"]]
                run.check(
                    len(matches) == 1 and matches[0] not in prior_hand,
                    "turn-end exhaust missing source departure",
                )
                cid = matches[0]
                departures = [
                    entry
                    for entry in run.validated_departures
                    if entry["card_id"] == cid
                    and entry["event"] == "exhaust"
                    and proof["departure_start_cursor"]
                    <= entry["native_cursor"]
                    < native["departure_cursor"]
                    and (
                        any(
                            entry["source_index"] == prior["source_index"]
                            and json.dumps(entry["source_event"], sort_keys=True)
                            == json.dumps(prior["source_event"], sort_keys=True)
                            for prior in proof["pending_departure_sources"]
                        )
                        or proof["source_index"] <= entry["source_index"] <= run.index
                    )
                ]
                run.check(
                    len(departures) == 1 and cid not in matched_exhausts,
                    "ambiguous turn-end exhaust source proof",
                )
                source = departures[0]["source_event"]
                run.check(
                    json.dumps(run.logs[departures[0]["source_index"]], sort_keys=True)
                    == json.dumps(source, sort_keys=True)
                    and source.get("ethereal") is True,
                    "turn-end exhaust source cause mismatch",
                )
                departure = evidence["card_departures"][departures[0]["native_cursor"]]
                run.check(
                    departure.get("ref") == row["card_ref"] and departure.get("event") == "exhaust",
                    "turn-end exhaust native departure mismatch",
                )
                matched_exhausts[cid] = departures[0]["native_cursor"]
                prior_hand.append(cid)
        if preview is None:
            run.check(native.get("turn_end_card_cursor") == 0, "unbound turn-end card flush cursor")
            remaining, transfers = prior_hand, ()
        else:
            remaining, transfers = preview.consume_flush(
                native,
                source_round=source_round,
                flush_index=run.flush_cursor,
                previous_hand=prior_hand,
                card_refs=run.cm,
                before_cards=proof["cards"],
            )
            run.check(
                all(p.card_id in proof["hand"] for p in transfers),
                "turn-end card absent from frozen input hand",
            )
        run.check(
            {p.card_id for p in transfers if p.caused_by_ethereal} == set(matched_exhausts),
            "unmatched turn-end exhaust proof",
        )
        retained = native_retained_hand(
            native, remaining, run.cm, proof.get("flush_cards", proof["cards"])
        )
        if source_flush is not None:
            run.check(
                retained_hand(source_flush, remaining, run.cm) == retained,
                "source/native turn-end flush retained mismatch",
            )
            run.check(
                {run.cm[cid] for cid in source_flush["flushed_c"]}
                == {card["ref"] for card in native["flushed"]},
                "source/native turn-end flush discarded mismatch",
            )
        returned = proof.get("non_draw_returns", [])
        partition_refs = {card["ref"] for key in ("flushed", "retained") for card in native[key]}
        transfer_refs = {transfer.card_ref for transfer in transfers}
        for item in returned:
            run.check(
                run.cm.get(item["cid"]) == item["ref"]
                and sum(ref == item["ref"] for ref in run.cm.values()) == 1
                and item["cid"] not in proof["hand"]
                and item["cid"] not in remaining
                and item["ref"] not in partition_refs | transfer_refs,
                "non-draw return overlaps turn-end flush",
            )
        run.check(
            len({item["cid"] for item in returned}) == len(returned), "duplicate post-flush return"
        )
        # Commit journal and hand together, only after both native and source
        # partitions pass. A final snapshot may already contain redrawn refs.
        self.timeline = preview
        run.blocked_auto.timeline = blocked_preview
        run.expected_hand = retained + [item["cid"] for item in returned]
        run.checks["native_post_flush_return"] += len(returned)
        run.flush_cursor += 1
        proof["closed"] = True
        for transfer in transfers:
            self.transfers.append(
                {
                    "source_sequence": run.seq,
                    "completion_sequence": proof["source_sequence"],
                    "submitted_sequence": proof["submitted_sequence"],
                    "room_sequence": proof["room_sequence"],
                    "round": source_round,
                    "combat_ref": proof["combat_ref"],
                    "operation_id": transfer.operation_id,
                    "ordinal": transfer.ordinal,
                    "card_id": transfer.card_id,
                    "card_ref": transfer.card_ref,
                    "first_cursor": transfer.first_cursor,
                    "last_cursor": transfer.last_cursor,
                    **(
                        {
                            "target_pile": "Exhaust",
                            "caused_by_ethereal": True,
                            "departure_cursor": matched_exhausts[transfer.card_id],
                        }
                        if transfer.caused_by_ethereal
                        else {}
                    ),
                    "origin": "native_turn_end_card_transfer",
                }
            )
        run.checks["native_turn_end_card_transfer"] += len(transfers)
        if proof.get("completed"):
            self.pending_input = None

    def finish_source(self, run, event, event_index=None):
        proof = self.pending_input
        if proof is None or event["s"] != proof["source_sequence"]:
            return
        run.blocked_auto.require_idle(run)
        run.check(
            (run.index if event_index is None else event_index) == proof["completion_index"]
            and json.dumps(event, sort_keys=True)
            == json.dumps(proof["completion_event"], sort_keys=True),
            "turn-end card source completion changed",
        )
        if event["t"] == "end_turn":
            run.check(
                event.get("side") == "player"
                and source_combat_round(event, run.recorder_version) == proof["round"],
                "turn-end card source round mismatch",
            )
        if run.recorder_version == 7 and event["t"] == "end_turn" and not proof["closed"]:
            proof["completed"] = True
            return
        if (
            not proof["closed"]
            and event["t"] == "end"
            and run.state.get("replay_evidence", {}).get("pending_turn_end_cards")
        ):
            run.check(
                run.index == len(run.logs) - 1 and proof.get("terminal_damage_validated") is True,
                "unvalidated terminal turn-end damage",
            )
            self.observe(run)
            run.check(self.timeline is not None, "unbound terminal turn-end journal")
            run.resources.gold_boundary(run)
            run.creature_boundary()
            preview = deepcopy(self.timeline)
            transfers, cancellations = preview.consume_terminal(
                source_end=event,
                native_state=run.state,
                source_round=proof["round"],
                previous_hand=proof["hand"],
                card_refs=run.cm,
                before_cards=proof["cards"],
                input_action=proof["input_action"],
                input_start_cursor=proof["input_start_cursor"],
                damage_validated=proof["terminal_damage_validated"],
                input_evidence=proof["terminal_input_evidence"],
                gold_consumed=run.resources.gold_ledger is not None,
                creature_consumed=run.creature_enabled and run.creature_ledger is not None,
            )
            run.check(
                all(not transfer.caused_by_ethereal for transfer in transfers),
                "terminal turn-end exhaust requires source departure proof",
            )
            # This disposition closes only the turn-end journal. Existing
            # terminal callback and inventory checks still govern export.
            self.timeline = preview
            proof["closed"] = True
            run.checks["native_terminal_turn_end_transfer"] += len(transfers)
            run.checks["native_terminal_turn_end_cancellation"] += len(cancellations)
            self.terminal_dispositions.append(
                {
                    "completion_sequence": proof["source_sequence"],
                    "submitted_sequence": proof["submitted_sequence"],
                    "room_sequence": proof["room_sequence"],
                    "source_index": proof["source_index"],
                    "completion_index": proof["completion_index"],
                    "round": proof["round"],
                    "combat_ref": proof["combat_ref"],
                    "input_action": list(proof["input_action"]),
                    "input_start_cursor": proof["input_start_cursor"],
                    "final_cursor": preview.cursor,
                    "transfers": [vars(transfer) for transfer in transfers],
                    "cancellations": [vars(cancellation) for cancellation in cancellations],
                    "origin": "native_terminal_turn_end_disposition",
                }
            )
        if not proof["closed"]:
            self.observe(run)
            run.check(
                run.state["replay_evidence"].get("turn_end_card_events") == []
                or (
                    self.timeline is not None
                    and self.timeline.cursor
                    == len(run.state["replay_evidence"]["turn_end_card_events"])
                ),
                "turn-end card source completion lacks native flush",
            )
        self.pending_input = None
