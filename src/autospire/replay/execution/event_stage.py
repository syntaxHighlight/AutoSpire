"""Accepted event-page baseline and explicit effect checkpoint."""

import collections
from copy import deepcopy
from dataclasses import dataclass, field
from decimal import Decimal

from .event_rewards import EventRewardWindow


@dataclass
class EventChoiceStage:
    sequence: int
    decision_id: object
    event_id: str
    source_index: int
    room_sequence: int
    native_context: str
    prior_relics: collections.Counter
    act: int
    floor: int
    selected_refs: dict = field(default_factory=dict)
    rewards: EventRewardWindow | None = None

    @property
    def has_deferred_skip(self):
        return self.rewards is not None and bool(self.rewards.skipped_rewards)

    @property
    def has_pending_rewards(self):
        return self.rewards is not None and self.rewards.has_pending

    def in_reward_scope(self, recorder_version, room, event):
        return (
            recorder_version == 6
            and self.rewards is not None
            and room is not None
            and room["s"] == self.room_sequence
            and all(
                event.get(k) == getattr(self, k) and event.get(k) is not None
                for k in ("act", "floor")
            )
        )

    def check_effects(self, logs, index, state, deck_cards, sequence, checks, check):
        effects = logs[self.source_index + 1 : index]
        return self.check_effect_rows(effects, state, deck_cards, sequence, checks, check)

    def check_effect_rows(self, effects, state, deck_cards, sequence, checks, check):
        check(
            all(
                all(effect.get(k, getattr(self, k)) == getattr(self, k) for k in ("act", "floor"))
                for effect in effects
            ),
            "completed event effect location mismatch",
        )
        deck = next((e for e in reversed(effects) if e["t"] == "deck"), None)
        if deck is not None:

            def recorded_signature(card):
                return (
                    card["id"],
                    card.get("up", 0),
                    card.get("enchantment"),
                    Decimal(str(card.get("amount", 0))),
                )

            def native_signature(card):
                enchantment = card.get("enchantment") or {}
                return (
                    card["kind"].split(".", 1)[1],
                    card["upgrade"],
                    enchantment.get("kind", "").split(".", 1)[-1] or None,
                    Decimal(str(enchantment.get("amount", 0))),
                )

            check(
                collections.Counter(recorded_signature(c) for c in deck["cards"])
                == collections.Counter(native_signature(c) for c in deck_cards),
                "completed event deck mismatch",
            )
            checks["completed_event_deck"] += 1
        relics = collections.Counter(effect["id"] for effect in effects if effect["t"] == "relic")
        native_relics = collections.Counter(
            r["kind"].split(".", 1)[1] for r in state["autospire"]["relics"]
        )
        check(
            all(
                native_relics[kind] >= self.prior_relics[kind] + count
                for kind, count in relics.items()
            ),
            "completed event relic mismatch",
        )
        checks["completed_event_relic"] += sum(relics.values())
        for effect in effects:
            if effect["t"] != "enchant":
                continue
            ref = self.selected_refs.get(effect.get("c"))
            native = next((c for c in deck_cards if c["ref"] == ref), None)
            logged = (
                next((c for c in deck["cards"] if c.get("c") == effect.get("c")), None)
                if deck
                else None
            )
            enchantment = (native.get("enchantment") or {}) if native else {}
            check(
                native is not None
                and logged is not None
                and deck["s"] > effect["s"]
                and native["kind"] == "CARD." + effect["id"]
                and logged["id"] == effect["id"]
                and logged.get("enchantment") == effect["enchantment"]
                and enchantment.get("kind", "").split(".", 1)[-1] == effect["enchantment"]
                and effect.get("amount_total") is not None
                and Decimal(str(logged.get("amount"))) == Decimal(str(effect["amount_total"]))
                and Decimal(str(enchantment.get("amount"))) == Decimal(str(effect["amount_total"])),
                "completed event enchantment mismatch",
            )
            checks["completed_event_enchantment"] += 1
        return {
            "choice_sequence": self.sequence,
            "checked_at_sequence": sequence,
            "room_sequence": self.room_sequence,
            "event_id": self.event_id,
            "effect_sequences": [effect["s"] for effect in effects],
            "origin": "v6_native_event_effect_checkpoint",
        }


class EventEffectJournal:
    """Keep each page's evidence until event exit; later pages cannot mask it."""

    def __init__(self):
        self.pending = []

    def capture(self, choice, logs, index, state, deck, sequence, resource_errors):
        self.pending.append(deepcopy((
            choice, logs[choice.source_index + 1:index],
            {"autospire": {"relics": state["autospire"]["relics"]}}, deck, sequence, resource_errors,
        )))

    def settle(self, run):
        checks = collections.Counter()
        proofs = []
        for choice, effects, state, deck, sequence, errors in self.pending:
            for error in errors:
                run.check(False, error)
            proofs.append(choice.check_effect_rows(effects, state, deck, sequence, checks, run.check))
        for proof in proofs:
            proof["observed_at_sequence"] = proof["checked_at_sequence"]
            proof["checked_at_sequence"] = run.seq
        run.validated_event_stages.extend(proofs)
        run.checks.update(checks)
        run.checks["completed_event_checkpoint"] += len(proofs)
        self.pending.clear()
