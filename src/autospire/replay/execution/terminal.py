"""Terminal rules within one replay execution attempt."""

import collections

import autospire.replay.evidence.energy as energy_adapter

from .boundaries import require_source_idle


class TerminalExecution:
    def apply_terminal(self):
        self.check_v6_history()
        self.creature_boundary()
        recording_exit = (
            self.state["decision"] in {"map_select", "reward_screen"}
            and "round" not in self.state
            and not self.sample_transaction.pending
            and bool(self.inputs.history)
            and self.index == len(self.logs) - 1
            and self.e.get("terminal_reason") == "left_run"
            and self.e.get("capture_status") == "complete"
            and self.e.get("is_game_over") is False
        )
        self.check(self.state["decision"] == "game_over" or recording_exit, "not terminal")
        if recording_exit:
            require_source_idle(self, "recording end")
            self.require_native_obligations_idle("recording end")
            self.check(not self.resources.unresolved_turn_energy, "unfinished recording-end energy")
        terminal_death_pending = (
            bool(self.sample_transaction.pending) and self.e.get("terminal_reason") == "death"
        )
        if terminal_death_pending:
            self.check(
                self.e.get("is_game_over") is True
                and self.e.get("capture_status") == "complete"
                and type(self.e.get("hp")) is int
                and self.e["hp"] == 0
                and self.state.get("victory") is False
                and type(self.state["player"].get("hp")) is int
                and self.state["player"]["hp"] == 0
                and self.index == len(self.logs) - 1,
                "unproved terminal death capture",
            )
        if terminal_death_pending or recording_exit:
            self.check(
                not self.resources.unresolved_turn_energy, "unresolved terminal death energy"
            )
            self.check(not self.pending_departures, "unvalidated terminal source card departure")
            evidence = self.state.get("replay_evidence", {})
            if "energy_history_version" in evidence:
                energy_adapter.require_energy_idle(self.state)
            for key, cursor in (
                ("card_departures", self.departure_cursor),
                ("hand_flushes", self.flush_cursor),
            ):
                self.check(
                    key not in evidence or cursor == len(evidence[key]),
                    "unvalidated native terminal death " + key,
                )
        if self.checks["inferred_terminal_hand_damage"] or terminal_death_pending or recording_exit:
            evidence = self.state.get("replay_evidence", {})
            self.check(
                all(
                    key in evidence and cursor == len(evidence[key])
                    for key, cursor in (
                        ("generated_cards", self.generated_cursor),
                        ("drawn_cards", self.drawn_cursor),
                        ("played_cards", self.played_cursor),
                        ("selections", self.selection_cursor),
                        ("spawned_enemies", self.spawned_cursor),
                    )
                ),
                "unvalidated native terminal hand-damage effects"
                if self.checks["inferred_terminal_hand_damage"]
                else "unvalidated native terminal death effects",
            )
        if self.normalized_dialogue_sequences or self.checks["inferred_architect_direct_proceed"]:
            self.check(self.state.get("victory") is True, "native Architect victory missing")
            self.checks["native_architect_victory"] += 1
        self.inputs.checkpoint(self)
        self.check(
            self.state["player"]["hp"] == self.e["hp"]
            and self.state["player"]["max_hp"] == self.e["max_hp"],
            "terminal HP mismatch",
        )
        self.check(
            collections.Counter(
                (c["kind"].split(".", 1)[1], c["upgrade"]) for c in self.cards("deck")
            )
            == collections.Counter((c["id"], c.get("up", 0)) for c in self.e["final_deck"]),
            "final deck mismatch",
        )
        self.check(
            sorted(r["kind"].split(".", 1)[1] for r in self.state["autospire"]["relics"])
            == sorted(self.e["final_relics"]),
            "final relic mismatch",
        )
        self.check(
            (recording_exit and self.resources.expected_gold is None)
            or self.state["player"]["gold"] == self.resources.expected_gold,
            "final gold mismatch",
        )
        self.check(
            collections.Counter(
                p["kind"].split(".", 1)[1] for p in self.state["autospire"]["potions"]
            )
            == self.resources.expected_potions,
            "final potion mismatch",
        )
        self.checks["terminal_hp_deck_relics_gold_potions"] += 1
        self.terminal_death_combat_proved = terminal_death_pending
        self.result = {
            "success": not recording_exit,
            "victory": self.state.get("victory") if not recording_exit else None,
            "last_sequence": self.seq,
            "checks": dict(self.checks),
            "actions": self.inputs.history,
        }
        if recording_exit:
            # This proves an executed segment's end, not a victory
            # or that a restart planner consumed the entire source.
            self.result.update(
                error="not terminal",
                recording_end={
                    "sequence": self.seq,
                    "decision": self.state["decision"],
                    "origin": "checked_recording_exit_v1",
                },
            )
