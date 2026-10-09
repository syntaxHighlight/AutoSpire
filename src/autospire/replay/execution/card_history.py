"""Card departure and hand-flush boundaries for replay execution."""

import collections
from copy import deepcopy

import autospire.replay.evidence.deck_identity as deck_identity_adapter
from autospire.replay.evidence.source_cards import native_retained_hand, track_selected_combat_cards


class CardHistoryExecution:
    def consume_pick(self, event, *, combat=None, bindings=None):
        choices = self.state.get("replay_evidence", {}).get("selections")
        if choices is None:
            return
        self.check(
            self.selection_cursor < len(choices), "recorded selection absent from native history"
        )
        selected = choices[self.selection_cursor]
        self.check(
            len(selected) == event["n_picked"] == len(event["cards"]),
            "native selection count mismatch",
        )
        if combat is None:
            combat = "round" in self.state
        self.check(bindings is None or not combat, 'permanent selection bindings used in combat')
        permanent = self.deck.uses_permanent_deck_ledger(self) and not combat
        identity = bindings if bindings is not None else self.deck.bindings if permanent else self.cm
        for card, actual in zip(event["cards"], selected):
            if permanent:
                deck_identity_adapter.require_live_cid(card["c"], self.deck.retired)
            self.check(
                actual["kind"] == "CARD." + card["id"] and actual["upgrade"] == card.get("up", 0),
                "native selection metadata mismatch",
            )
            self.check(
                (bindings is None and card["c"] not in identity)
                or identity.get(card["c"]) == actual["ref"],
                "native selection identity mismatch",
            )
            if self.event_choice is not None:
                self.check(
                    self.event_choice.selected_refs.get(card["c"], actual["ref"]) == actual["ref"],
                    "native event selection identity mismatch",
                )
                self.event_choice.selected_refs[card["c"]] = actual["ref"]
        self.selection_cursor += 1
        if "round" in self.state:
            track_selected_combat_cards(
                [(c["c"], actual) for c, actual in zip(event["cards"], selected)],
                self.state["autospire"]["cards"],
                self.cm,
                self.expected_hand,
            )
        self.checks["native_selection"] += 1

    def consume_play(self, event):
        entries = self.state.get("replay_evidence", {}).get("played_cards")
        if entries is None:
            self.check(self.recorder_version != 6, "missing native card payment evidence")
            self.check(
                not event.get("auto") and event.get("play_index", 0) == 0,
                "automatic play without native history",
            )
            return
        self.check(self.played_cursor < len(entries), "recorded play absent from native history")
        native = entries[self.played_cursor]
        self.check(
            native["kind"] == "CARD." + event["id"]
            and native["auto"] == event.get("auto", False)
            and native["play_index"] == event.get("play_index", 0)
            and native["play_count"] == event.get("play_count", 1),
            "native play mismatch",
        )
        self.check(
            (event["c"] not in self.cm or self.cm[event["c"]] == native["ref"])
            and all(cid == event["c"] or ref != native["ref"] for cid, ref in self.cm.items()),
            "native play identity mismatch",
        )
        if "target_cid" in event:
            self.check(
                self.em.get(event["target_cid"]) == native["target"], "native play target mismatch"
            )
        if "result_pile" in event and "result_pile" in native:
            self.check(
                event["result_pile"] == native["result_pile"], "native play destination mismatch"
            )
        # v6 omitted energy telemetry, but recorded actual CardPlay payments.
        # Compare the independent native resources even for auto/repeated plays;
        # card display costs and net energy deltas cannot prove actual payment.
        for resource in ("cost_paid", "stars_paid"):
            if self.recorder_version == 6 or (resource in event and resource in native):
                self.check(
                    type(event.get(resource)) is int
                    and event[resource] >= 0
                    and type(native.get(resource)) is int
                    and native[resource] >= 0,
                    "missing native or recorded card payment evidence",
                )
                self.check(
                    event[resource] == native[resource], "native card payment mismatch: " + resource
                )
                self.checks["native_" + resource] += 1
        self.cm[event["c"]] = native["ref"]
        self.played_cursor += 1
        self.checks["native_card_play"] += 1
        return native.get("result_pile")

    def hand_matches(self):
        return collections.Counter(c["ref"] for c in self.cards("hand")) == collections.Counter(
            self.cm[cid] for cid in self.expected_hand
        )

    def check_flush_hand(self):
        if self.pending_flush_checkpoint and "round" in self.state:
            self.check(self.hand_matches(), "post-flush hand mismatch")
            self.checks["post_flush_hand"] += 1
            self.pending_flush_checkpoint = False
            self.awaiting_flush_check = False

    def consume_departures(self):
        entries = self.state.get("replay_evidence", {}).get("card_departures", [])
        while self.pending_departures and self.departure_cursor < len(entries):
            event = self.pending_departures[0]
            native = entries[self.departure_cursor]
            self.check(
                event.get("c") in self.cm
                and native.get("ref") == self.cm[event["c"]]
                and native.get("event") == event["t"]
                and native.get("kind") == "CARD." + event["id"]
                and ("up" not in event or native.get("upgrade") == event["up"]),
                "native card departure mismatch",
            )
            self.validated_departures.append(
                {
                    "sequence": event["s"],
                    "card_id": event["c"],
                    "event": event["t"],
                    "source_index": next(
                        i for i, candidate in enumerate(self.logs) if candidate is event
                    ),
                    "source_event": deepcopy(event),
                    "native_cursor": self.departure_cursor,
                    "origin": "native_card_departure",
                }
            )
            self.departure_cursor += 1
            self.pending_departures.pop(0)
            self.checks["native_card_departure"] += 1

    def check_v6_history(self, *, allow_pending_departures=False, defer_effect_hp=False):
        self.turn_end_cards.require_idle(self)
        if self.recorder_version != 6:
            return
        if not defer_effect_hp:
            self.passive_hp.require_idle(self)
        self.consume_departures()
        self.check(
            not self.pending_departures or allow_pending_departures,
            "unvalidated native card departure",
        )
        evidence = self.state.get("replay_evidence", {})
        self.check(
            self.departure_cursor == len(evidence.get("card_departures", [])),
            "unmatched native card departure",
        )
        self.check(
            self.flush_cursor == len(evidence.get("hand_flushes", [])),
            "unmatched native hand flush",
        )

    def recover_legacy_flush(self, event):
        evidence = self.state.get("replay_evidence", {})
        self.check(evidence.get("hand_flush_version") == 1, "missing native hand flush evidence")
        self.consume_departures()
        self.check(not self.pending_departures, "unvalidated native card departure")
        entries = evidence.get("hand_flushes", [])
        if self.flush_cursor == len(entries) and self.state["decision"] in {
            "reward_screen",
            "game_over",
        }:
            # Victory can interrupt turn end before hand flushing. There is no
            # next hand to reconstruct, and no made-up flush partition.
            self.turn_end_cards.finish_source(self, event)
            self.turn_end_cards.require_idle(self)
            self.checks["v6_terminal_before_flush"] += 1
            return
        self.check(len(entries) == self.flush_cursor + 1, "missing or ambiguous native hand flush")
        native = entries[self.flush_cursor]
        self.check(
            type(event.get("n")) is int and native.get("round") == event["n"],
            "native flush round mismatch",
        )
        self.check(
            native.get("departure_cursor") == self.departure_cursor
            and native.get("play_cursor") == self.played_cursor
            and native.get("draw_cursor") == self.drawn_cursor,
            "unvalidated effects before native flush",
        )
        if self.turn_end_cards.available:
            self.turn_end_cards.consume_flush(self, native, source_round=event["n"])
        else:
            if self.blocked_auto.available:
                self.blocked_auto.require_flush(
                    self, native, source_round=event["n"], timeline=self.blocked_auto.timeline
                )
            self.expected_hand = native_retained_hand(
                native, self.expected_hand, self.cm, self.inputs.transition_cards
            )
            self.flush_cursor += 1
        self.recovered_flushes.append(
            {
                "sequence": event["s"],
                "round": event["n"],
                "native_cursor": self.flush_cursor - 1,
                "submitted_sequence": self.inputs.history[-1]["sequence"],
                "origin": "v6_native_hand_flush",
                "retained_card_ids": list(self.expected_hand),
            }
        )
        self.awaiting_flush_check = True
        self.checks["v6_native_hand_flush"] += 1
