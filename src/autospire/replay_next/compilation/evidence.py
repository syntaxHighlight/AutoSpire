"""Absolute source facts and automatic settlement tails, independent of execution."""

from copy import copy
from typing import Any

from autospire.replay.evidence.source_inputs import classify_source


def location(event: dict[str, Any], index: int, attempt: int = 0) -> dict[str, Any]:
    return dict(index=index, sequence=event["s"], attempt=attempt)


class SourceEvidence:
    def __init__(self, header: dict[str, Any], attempt: int = 0) -> None:
        self.attempt = attempt
        self.facts: dict[str, Any] = {"max_hp": header["starting_max_hp"]}
        self.evidence: dict[str, Any] = {"max_hp": location(header, 0, attempt)}
        self.relics = ["RELIC." + r for r in header["starting_relics"]]
        self.relic_evidence = location(header, 0, attempt)
        self.deck_snapshot: tuple[dict[str, Any], int] | None = None
        self.play_mutated_deck: dict[int, str] = {}
        self.deck_validation_pending = False
        self.observed: set[int] = set()

    def snapshot(self) -> "SourceEvidence":
        """Save evidence facts, without retaining the source traversal history."""
        saved = copy(self)
        saved.facts = dict(self.facts)
        saved.evidence = dict(self.evidence)
        saved.relics = list(self.relics)
        saved.play_mutated_deck = dict(self.play_mutated_deck)
        saved.observed = set()
        saved.deck_snapshot = None
        return saved

    def restored(self, event: dict[str, Any], index: int, attempt: int) -> "SourceEvidence":
        """Restore saved facts; reloaded card IDs require fresh absolute proof."""
        restored = self.snapshot()
        restored.attempt = attempt
        restored.deck_validation_pending |= bool(restored.play_mutated_deck)
        if event["t"] == "header":
            restored.facts = {"max_hp": event["starting_max_hp"]}
            at = location(event, index, attempt)
            restored.evidence = {key: at for key in restored.facts}
            restored.relics = ["RELIC." + r for r in event["starting_relics"]]
            restored.relic_evidence = at
        return restored

    def accept_checkpoint(self, *, deck_verified: bool) -> bool:
        """A passed checkpoint can clear only the deck proof it actually checked."""
        if deck_verified:
            self.deck_validation_pending = False
        return not self.deck_validation_pending

    def settle(self, logs: list[dict[str, Any]], index: int, *, parent_returned: bool = False) -> None:
        """Observe only the same-floor automatic tail; never cross a player choice.

        A nested room exit can resume its parent event before logging upgrades.
        A rewardless combat may already have returned before its end is checked.
        Those effects settle the exit, while a new room/reload/offer ends the tail.
        The normal source walk still binds identities and processes control rows.
        """
        origin = logs[index]
        if origin['t'] == 'room_exit' and origin.get('depth', 1) <= 1:
            # Next-entry effects can retain the exited floor's recorder label.
            # Only a nested return has a parent whose effects settle this exit.
            return
        for offset in range(index + 1, len(logs)):
            event = logs[offset]
            if (event.get("act"), event.get("floor")) != (origin.get("act"), origin.get("floor")):
                break
            if (parent_returned and origin['t'] == 'combat_end'
                    and event['t'] == 'room_exit' and event.get('depth', 1) > 1):
                resumed = logs[offset + 1] if offset + 1 < len(logs) else {}
                if (resumed.get('t') == 'room_resume'
                        and resumed.get('depth') == event['depth'] - 1):
                    self.settle(logs, offset)
                break
            if (classify_source(event, offset).role != "effect"
                    or event["t"] in {"remap", "event_proceed"}):
                break
            if event["t"] == "room_resume" and not (
                origin["t"] == "room_exit"
                and event.get("depth", 1) < origin.get("depth", 1)
            ):
                break
            self.observe(event, offset)

    def observe(self, event: dict[str, Any], index: int) -> None:
        if index in self.observed:
            return
        self.observed.add(index)
        kind = event["t"]
        if kind in {"hit", "hp", "hp_loss", "max_hp"} and event.get("dst") == "player":
            if "hp" in event:
                self.facts["hp"] = event["hp"]
                self.evidence["hp"] = location(event, index, self.attempt)
            elif event.get("dmg", 0):
                self.facts.pop("hp", None)
                self.evidence.pop("hp", None)
        if kind == "max_hp" and event.get("dst") == "player":
            self.facts["max_hp"] = event["max_hp"]
            self.evidence["max_hp"] = location(event, index, self.attempt)
        if kind == "gold" and "gold" in event:
            self.facts["gold"] = event["gold"]
            self.evidence["gold"] = location(event, index, self.attempt)
        if kind == "buy":
            self.facts["gold"] = event["gold_on_hand"]
            self.evidence["gold"] = location(event, index, self.attempt)
        if kind in {"acquire", "remove", "upgrade", "transform", "enchant"}:
            self.deck_snapshot = None
        if (kind == 'enchant' and event.get('enchantment') == 'GOOPY'
                and event.get('pile') == 'deck'):
            self.play_mutated_deck[event['c']] = event['id']
        if kind == 'play' and (
            event.get('deck_c') in self.play_mutated_deck
            or ('deck_c' not in event and event.get('id') in self.play_mutated_deck.values())
        ):
            # GOOPY mutates its deck enchantment on play without another recorder
            # enchant row. Do not simulate the increment or reuse the old amount:
            # only a fresh absolute source snapshot can validate the pending prefix.
            self.deck_snapshot = None
            self.deck_validation_pending = True
        elif kind == "deck":
            self.deck_snapshot = (event, index)
            self.play_mutated_deck = {c['c']: c['id'] for c in event['cards']
                                      if c.get('enchantment') == 'GOOPY'}
        if kind == "relic":
            self.relics.append("RELIC." + event["id"])
        elif kind == "relic_lost":
            self.relics.remove("RELIC." + event["id"])
        if kind in {"relic", "relic_lost"}:
            self.relic_evidence = location(event, index, self.attempt)

    def inventory(self, expected: dict[str, Any], evidence: dict[str, Any]) -> list[str]:
        expected["relics"] = sorted(self.relics)
        evidence["relics"] = self.relic_evidence
        uncompared = ["potions", "relic_counters"]
        # Snapshot remains valid until a source mutation invalidates it, including
        # across room boundaries. Private per-card state is not part of this view.
        if self.deck_snapshot:
            deck, index = self.deck_snapshot
            expected["deck"] = sorted(("CARD." + c["id"], c["up"],
                                       "ENCHANTMENT." + c["enchantment"] if c.get("enchantment") else "",
                                       c.get("amount", 0)) for c in deck["cards"])
            evidence["deck"] = location(deck, index, self.attempt)
            if any("state" in c for c in deck["cards"]):
                uncompared.append("deck.state")
        else:
            uncompared.append("deck")
        return uncompared
