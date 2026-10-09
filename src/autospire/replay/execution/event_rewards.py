"""Reward lineage owned by one accepted native event choice.

This window binds recorder identities to the original native offer set and
settles each binding exactly once before accepting event navigation.
"""

from dataclasses import dataclass, field

from .event_potion_space import event_potion_inventory


@dataclass
class EventRewardWindow:
    native_reward_refs: set
    native_potion_rewards: dict
    native_reward_offers: dict
    direct_card_offer: list | None
    bound_reward_decisions: set = field(default_factory=set)
    reward_bindings: list = field(default_factory=list)
    skipped_rewards: list = field(default_factory=list)
    active_card_reward: dict | None = None
    pending_potion_space: dict | None = None

    @classmethod
    def capture(cls, state, offered_cards):
        rewards = state["autospire"].get("rewards", [])
        return cls(
            native_reward_refs={r["ref"] for r in rewards},
            native_potion_rewards={
                r["ref"]: r["model_id"] for r in rewards if r["kind"] == "potion"
            },
            native_reward_offers={
                r["ref"]: [(c["kind"], c["upgrade"]) for c in r["cards"]]
                for r in state.get("replay_evidence", {}).get("reward_offers", [])
            },
            direct_card_offer=[(c["kind"], c["upgrade"]) for c in offered_cards]
            if state["decision"] == "card_reward"
            else None,
        )

    @property
    def has_pending(self):
        return bool(self.active_card_reward or self.pending_potion_space or self.skipped_rewards
                    or any(not reward["completed"] for reward in self.reward_bindings))

    def take_active_card(self):
        proof, self.active_card_reward = self.active_card_reward, None
        return proof

    def take_potion_space(self):
        proof, self.pending_potion_space = self.pending_potion_space, None
        return proof

    def complete_card(self, sequence, check):
        matches = [
            r
            for r in self.reward_bindings
            if r.get("completion_sequence") == sequence and r.get("completed") is False
        ]
        check(len(matches) == 1, "unbound event card reward completion")
        matches[0]["completed"] = True

    @staticmethod
    def offer_signature(offer, check):
        options = offer.get("options", [])
        check(
            options
            and all(
                o.get("option_kind") == "card"
                and o.get("presented") is True
                and o.get("selectable") is True
                and type(o.get("option_index")) is int
                and o["option_index"] == i
                and isinstance(o.get("option_id"), str)
                and type(o.get("up", 0)) is int
                and o.get("up", 0) >= 0
                for i, o in enumerate(options)
            ),
            "invalid event card reward offer",
        )
        check(
            all(
                type(offer[k]) is int and offer[k] == len(options)
                for k in ("n_presented", "n_selectable")
                if k in offer
            ),
            "event card reward offer count mismatch",
        )
        return [("CARD." + o["option_id"], o.get("up", 0)) for o in options]

    def bind_card(
        self, stage, offer, reward_ref, *, event, sequence, deck_identity, retired, check
    ):
        check(
            offer is not None
            and offer.get("decision_type") == "card_reward"
            and offer.get("source") == "reward"
            and offer["s"] > stage.sequence
            and all(offer.get(k) == getattr(stage, k) for k in ("act", "floor")),
            "unbound event card reward offer",
        )
        signature = self.offer_signature(offer, check)
        check(
            offer.get("decision_id") not in self.bound_reward_decisions,
            "duplicate event card reward decision",
        )
        check(
            type(event.get("c")) is int
            and event["c"] > 0
            and event["c"] not in deck_identity
            and event["c"] not in retired
            and event["c"] not in stage.selected_refs,
            "event acquired source identity reused",
        )
        if reward_ref is not None:
            original = self.native_reward_offers.get(reward_ref)
            check(original == signature, "event card reward origin mismatch")
        else:
            check(
                self.direct_card_offer == signature,
                "event direct card reward origin mismatch",
            )
            reward_ref = "direct_card_reward"
        check(
            not any(r["native_ref"] == reward_ref for r in self.reward_bindings),
            "event reward identity reused",
        )
        self.bound_reward_decisions.add(offer["decision_id"])
        self.active_card_reward = {
            "native_ref": reward_ref,
            "offer_sequence": offer["s"],
            "decision_id": offer["decision_id"],
            "source_sequence": sequence,
        }
        return True

    def record_card(self, stage, card_ref, *, event, index, logs, state, deck, check):
        proof = self.take_active_card()
        check(
            proof is not None and any(c["ref"] == card_ref for c in deck),
            "event reward selected card missing",
        )
        check(
            (
                proof["native_ref"] != "direct_card_reward"
                and not any(
                    r["ref"] == proof["native_ref"] for r in state["autospire"].get("rewards", [])
                )
            )
            or (
                proof["native_ref"] == "direct_card_reward"
                and state["decision"] in {"map_select", "reward_screen", "event_choice"}
            ),
            "event selected card reward still pending",
        )
        check(
            index + 1 < len(logs)
            and logs[index + 1].get("t") == "resolve"
            and logs[index + 1].get("reward_kind") == "CardReward"
            and all(logs[index + 1].get(k) == getattr(stage, k) for k in ("act", "floor")),
            "missing adjacent event card reward completion",
        )
        proof["completion_sequence"] = logs[index + 1]["s"]
        proof["selected_ref"] = card_ref
        stage.selected_refs[event["c"]] = card_ref
        proof["completed"] = False
        self.reward_bindings.append(proof)

    def skip_card(self, stage, offer, *, sequence, state, check):
        check(
            state["decision"] == "reward_screen",
            "unbound event reward skip",
        )
        check(
            offer.get("decision_type") == "card_reward"
            and offer.get("source") == "reward"
            and offer.get("decline_available") is True
            and offer["s"] > stage.sequence
            and all(offer.get(k) == getattr(stage, k) for k in ("act", "floor")),
            "event skipped reward offer mismatch",
        )
        signature = self.offer_signature(offer, check)
        matches = [
            r
            for r in state["autospire"].get("rewards", [])
            if r["kind"] == "card" and self.native_reward_offers.get(r["ref"]) == signature
        ]
        check(
            len(matches) == 1 and offer.get("decision_id") not in self.bound_reward_decisions,
            "ambiguous or repeated event reward skip",
        )
        check(
            not any(
                r["native_ref"] == matches[0]["ref"]
                for r in self.reward_bindings + self.skipped_rewards
            ),
            "event skipped reward identity reused",
        )
        self.bound_reward_decisions.add(offer["decision_id"])
        self.skipped_rewards.append(
            {
                "native_ref": matches[0]["ref"],
                "source_sequence": sequence,
                "offer_sequence": offer["s"],
                "decision_id": offer["decision_id"],
            }
        )

    def navigation_evidence(self, stage, state, potion_spaces, check):
        check(
            self.reward_bindings or self.skipped_rewards,
            "event navigation without consumed reward",
        )
        check(
            all(r["completed"] for r in self.reward_bindings),
            "event reward completion still pending",
        )
        remaining = {r["ref"] for r in state["autospire"].get("rewards", [])}
        skipped = {r["native_ref"] for r in self.skipped_rewards}
        check(remaining == skipped, "unclaimed event reward before navigation")
        initial = set(self.native_reward_refs)
        if self.direct_card_offer is not None:
            initial.add("direct_card_reward")
        completed = {r["native_ref"] for r in self.reward_bindings}
        check(
            initial == completed | skipped,
            "initial event reward missing completion or skip",
        )
        return {
            "reward_source_sequences": [r["source_sequence"] for r in self.reward_bindings],
            "reward_completion_sequences": [r["completion_sequence"] for r in self.reward_bindings],
            "skipped_reward_sequences": [r["source_sequence"] for r in self.skipped_rewards],
            "potion_space_sequences": [
                r["source_sequence"]
                for r in potion_spaces
                if r["choice_sequence"] == stage.sequence and r["completed"]
            ],
        }

    def bind_native_completion(self, reward_ref, event, sequence, state, check, *, model=None, deferred=False):
        reward = next(
            (
                r
                for r in state["autospire"].get("rewards", [])
                if r["ref"] == reward_ref and r["ref"] in self.native_reward_refs
            ),
            None,
        )
        if reward is not None:
            kind = {"GoldReward": "gold", "PotionReward": "potion", "RelicReward": "relic"}.get(
                event.get("reward_kind")
            )
            check(
                kind == reward["kind"]
                and (
                    reward["amount"] == event.get("gold")
                    if kind == "gold"
                    else reward.get("model_id", "").split(".", 1)[-1] == event.get("id", model)
                ),
                "event reward completion binding mismatch",
            )
            check(
                not any(r["native_ref"] == reward["ref"] for r in self.reward_bindings),
                "event reward completion identity reused",
            )
            if self.pending_potion_space:
                proof = self.pending_potion_space
                check(
                    reward["ref"] == proof["native_ref"]
                    and sequence == proof["completion_sequence"]
                    and event.get("reward_kind") == "PotionReward",
                    "event potion space reward completion mismatch",
                )
            if deferred:
                self.reward_bindings.append({
                    "native_ref": reward["ref"], "source_sequence": sequence,
                    "completion_sequence": sequence, "reward_kind": event["reward_kind"],
                    "completed": False,
                })
        return reward

    def complete_native_reward(self, reward, event, sequence, before, state, check):
        check(
            not any(r["ref"] == reward["ref"] for r in state["autospire"].get("rewards", [])),
            "event reward still pending after completion",
        )
        pending = [binding for binding in self.reward_bindings
                   if binding["native_ref"] == reward["ref"]]
        if pending:
            check(len(pending) == 1 and pending[0]["completed"] is False
                  and pending[0]["completion_sequence"] == sequence,
                  "event native reward completion reused or changed")
            pending[0]["completed"] = True
        else:
            self.reward_bindings.append(
            {
                "native_ref": reward["ref"],
                "source_sequence": sequence,
                "completion_sequence": sequence,
                "reward_kind": event["reward_kind"],
                "completed": True,
            }
            )
        if self.pending_potion_space:
            proof = self.take_potion_space()
            retained = event_potion_inventory(before, check)
            actual = event_potion_inventory(state, check)
            added = [p for ref, p in actual.items() if ref not in retained]
            check(
                all(actual.get(ref) == p for ref, p in retained.items())
                and len(added) == 1
                and added[0]["kind"] == proof["reward_kind"],
                "event potion reward inventory completion mismatch",
            )
            proof["completed"] = True
            return True
        return False
