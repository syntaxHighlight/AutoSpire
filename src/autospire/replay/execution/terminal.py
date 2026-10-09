"""Terminal rules within one replay execution attempt."""

import collections

from .boundaries import require_terminal_boundary


class TerminalExecution:
    def apply_terminal(self):
        recording_exit, terminal_death_pending = require_terminal_boundary(self)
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
