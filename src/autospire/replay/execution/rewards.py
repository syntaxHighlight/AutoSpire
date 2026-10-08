"""Rewards rules within one replay execution attempt."""

import collections
from copy import deepcopy
from decimal import Decimal

from autospire.replay.evidence.shop_relic import MembershipCardPurchase
from autospire.replay.evidence.source_rewards import (
    check_gold_reward_removal,
    equivalent_gold_rewards,
    equivalent_potion_choices,
    event_reward_instance_offer,
    special_card_reward_completion,
)

from .event_rewards import EventRewardWindow
from .restart_planning import ordered_deck_bindings


class RewardsExecution:
    def legacy_relic_completion(self, index):
        if self.current_room is None or any(
            self.e.get(k) != self.current_room.get(k) or self.e.get(k) is None
            for k in ("act", "floor")
        ):
            return None
        for following in self.logs[index + 1 :]:
            if following["t"] in {
                "room",
                "room_exit",
                "act",
                "header",
                "replay_resume",
                "replay_pause",
                "resume",
                "remap",
                "gap",
                "console",
                "end",
                "combat_start",
            }:
                return None
            if any(following.get(k) != self.current_room[k] for k in ("act", "floor")):
                return None
            if following["t"] == "outcome" and following.get("decision_type") not in {
                "relic_reward",
                "card_reward",
            }:
                return None
            if following["t"] == "resolve" and following.get("reward_kind") == "RelicReward":
                if "id" not in following and (
                    self.e.get("decision_id") is None
                    or following.get("decision_id") in (None, self.e["decision_id"])
                ):
                    return following
                return None
        return None

    def start_legacy_relic_reward(self, index):
        completion = self.legacy_relic_completion(index)
        if completion is None:
            return
        matches = [
            r
            for r in self.state["autospire"].get("rewards", [])
            if r["kind"] == "relic" and r["model_id"] == "RELIC." + self.e["id"]
        ]
        if not matches:
            return  # Native automatic acquisitions belong to the enclosing ledger.
        self.check(
            len(matches) == 1 and matches[0].get("enabled") is True,
            "ambiguous legacy relic reward acquisition",
        )
        self.check(
            completion["s"] not in self.started_rewards, "duplicate legacy relic reward binding"
        )
        # Snapshot matching supplies permanent identity for random upgrade effects.
        # Do not invent a cid/ref bridge from the post-upgrade deck.
        self.deck.bind_deck_selection(self)
        reward = matches[0]
        proof = {
            "source_index": index,
            "sequence": self.seq,
            "completion_sequence": completion["s"],
            "room_sequence": self.current_room["s"],
            "act": self.e["act"],
            "floor": self.e["floor"],
            "prior_relics": collections.Counter(
                r["kind"].split(".", 1)[1] for r in self.state["autospire"]["relics"]
            ),
            "prior_deck": {c["ref"]: c for c in self.cards("deck")},
        }
        completion_index = next(
            i for i in range(index + 1, len(self.logs)) if self.logs[i] is completion
        )
        check_index = completion_index
        while check_index + 1 < len(self.logs):
            following = self.logs[check_index + 1]
            if following["t"] not in {
                "acquire",
                "deck",
                "upgrade",
                "hp",
                "gold",
                "potion_got",
                "potion_used",
            }:
                break
            self.check(
                all(following.get(k) == proof[k] for k in ("act", "floor")),
                "legacy relic reward trailing effect location mismatch",
            )
            check_index += 1
        proof["check_index"] = check_index
        self.started_rewards[completion["s"]] = reward
        self.legacy_relic_rewards[completion["s"]] = proof
        self.inputs.act(
            self, ("take_reward", reward["ref"]), action_origin="v6_relic_reward_before_acquisition"
        )
        self.check(
            collections.Counter(
                r["kind"].split(".", 1)[1] for r in self.state["autospire"]["relics"]
            )[self.e["id"]]
            >= proof["prior_relics"][self.e["id"]] + 1,
            "native legacy relic acquisition missing",
        )
        self.checks["v6_relic_reward_before_acquisition"] += 1

    def check_legacy_relic_effects(self, proof, index):
        # A deferred check runs before the next source boundary is processed;
        # that upcoming event may already name the following floor.
        self.check(
            self.current_room is not None and self.current_room["s"] == proof["room_sequence"],
            "legacy relic reward location mismatch",
        )
        self.check_v6_history()
        evidence = self.state.get("replay_evidence", {})
        for name, cursor in (
            ("selections", self.selection_cursor),
            ("generated_cards", self.generated_cursor),
            ("drawn_cards", self.drawn_cursor),
            ("played_cards", self.played_cursor),
            ("spawned_enemies", self.spawned_cursor),
        ):
            if name in evidence:
                self.check(
                    cursor == len(evidence[name]), "unmatched native relic reward history: " + name
                )
        self.inputs.checkpoint(self)
        self.check(
            collections.Counter(
                p["kind"].split(".", 1)[1] for p in self.state["autospire"]["potions"]
            )
            == self.resources.expected_potions,
            "legacy relic reward potion mismatch",
        )
        effects = self.logs[proof["source_index"] : index]
        self.check(
            all(all(effect.get(k) == proof[k] for k in ("act", "floor")) for effect in effects),
            "legacy relic reward effect location mismatch",
        )
        expected_relics = proof["prior_relics"] + collections.Counter(
            effect["id"] for effect in effects if effect["t"] == "relic"
        )
        self.check(
            collections.Counter(
                r["kind"].split(".", 1)[1] for r in self.state["autospire"]["relics"]
            )
            == expected_relics,
            "legacy relic reward acquisition mismatch",
        )
        expected_deck = {ref: dict(c) for ref, c in proof["prior_deck"].items()}
        for effect in effects:
            if effect["t"] == "upgrade":
                ref = self.deck.bindings.get(effect.get("c"))
                self.check(
                    ref in expected_deck and expected_deck[ref]["kind"] == "CARD." + effect["id"],
                    "unbound legacy relic upgrade instance",
                )
                expected_deck[ref]["upgrade"] += 1
            elif effect["t"] == "remove":
                ref = self.deck.bindings.get(effect.get("c"))
                self.check(
                    ref in expected_deck and expected_deck[ref]["kind"] == "CARD." + effect["id"],
                    "unbound legacy relic removal instance",
                )
                del expected_deck[ref]
            elif effect["t"] in {"transform", "enchant"}:
                raise ValueError("unsupported legacy relic card mutation evidence")

        def signature(card):
            enchantment = card.get("enchantment") or {}
            return (
                card["kind"],
                card["upgrade"],
                enchantment.get("kind"),
                Decimal(str(enchantment.get("amount", 0))),
            )

        native_deck = {c["ref"]: c for c in self.cards("deck")}
        self.check(
            all(ref not in native_deck for ref in proof["prior_deck"] if ref not in expected_deck),
            "legacy relic removed deck instance still present",
        )
        for ref, expected in expected_deck.items():
            actual = native_deck.get(ref)
            self.check(
                actual is not None and signature(actual) == signature(expected),
                "legacy relic deck instance mismatch",
            )
        acquisitions = [effect for effect in effects if effect["t"] == "acquire"]
        self.check(
            all(
                type(effect.get("c")) is int
                and effect["c"] > 0
                and effect["c"] not in self.deck.bindings
                and effect["c"] not in self.deck.retired
                for effect in acquisitions
            )
            and len({effect["c"] for effect in acquisitions}) == len(acquisitions),
            "legacy relic acquired source identity reused",
        )
        additions = collections.Counter(
            signature(c) for ref, c in native_deck.items() if ref not in proof["prior_deck"]
        )
        acquired = collections.Counter(
            (
                "CARD." + effect["id"],
                effect.get("up", 0),
                "ENCHANTMENT." + effect["enchantment"] if effect.get("enchantment") else None,
                Decimal(str(effect.get("amount", 0))),
            )
            for effect in acquisitions
        )
        self.check(additions == acquired, "legacy relic acquired deck mismatch")
        deck = next((effect for effect in reversed(effects) if effect["t"] == "deck"), None)
        if deck is not None:
            self.deck.require_live_deck(deck["cards"])
            ordered_deck_bindings(deck["cards"], self.cards("deck"), self.deck.bindings)
        self.checks["v6_relic_reward_effect_checkpoint"] += 1
        self.normalized_relic_rewards.append(
            {
                "sequence": proof["sequence"],
                "completion_sequence": proof["completion_sequence"],
                "checked_at_sequence": self.seq,
                "room_sequence": proof["room_sequence"],
                "origin": "v6_source_acquisition_bound_native_relic_reward",
                "effect_sequences": [effect["s"] for effect in effects],
            }
        )

    def apply_buy(self):
        self.check(self.e.get("cost_resource") == "gold", "unsupported shop currency")
        if self.resources.pending_shop_relic is not None:
            self.check(
                self.seq == self.resources.pending_shop_relic.buy_sequence
                and self.e == self.resources.pending_shop_relic.trace[4],
                "PUNCH_DAGGER purchase completion mismatch",
            )
            self.resources.pending_shop_relic.observe_completion(self.state, self.selection_cursor)
            self.check(
                self.state["player"]["gold"] == self.e["gold_on_hand"], "shop payment mismatch"
            )
            if self.resources.gold_ledger is not None:
                self.resources.gold_ledger.source_snapshot(self.e)
                self.resources.expected_gold = self.resources.gold_ledger.balance
            else:
                self.resources.expected_gold = self.e["gold_on_hand"]
            self.checks["shop_payment"] += 1
            return True
        if self.e["kind"] == "removal_service":
            self.check(
                self.resources.removal_cost is not None
                and self.resources.removal_cost == self.e["cost_current"],
                "removal service price mismatch",
            )
            self.check(
                self.state["player"]["gold"] == self.e["gold_on_hand"], "shop payment mismatch"
            )
            if self.resources.gold_ledger is not None:
                self.resources.gold_ledger.source_snapshot(self.e)
                self.resources.expected_gold = self.resources.gold_ledger.balance
            else:
                self.resources.expected_gold = self.e["gold_on_hand"]
            self.resources.removal_cost = None
            self.checks["shop_payment"] += 1
            return True
        choices = [
            c
            for c in self.state["autospire"].get("choices", [])
            if c["action"] == "buy_" + self.e["kind"]
            and c["kind"].split(".", 1)[-1] == self.e["id"]
        ]
        self.check(len(choices) == 1, "shop choice mismatch")
        if choices[0]["price"] != self.e["cost_current"] and self.e.get("id") == "MEMBERSHIP_CARD":
            self.resources.membership_payment = MembershipCardPurchase(
                self.logs,
                self.index,
                self.state,
                self.current_room,
                self.resources.source_shop,
                self.resources.source_shop_room_sequence,
            )
        else:
            self.check(choices[0]["price"] == self.e["cost_current"], "shop price mismatch")
        if self.resources.pending_book_shop_heal is not None:
            self.resources.pending_book_shop_heal.begin(
                (choices[0]["action"], choices[0]["ref"]), self.seq, self.state
            )
        self.inputs.act(self, (choices[0]["action"], choices[0]["ref"]))
        if self.resources.pending_book_shop_heal is not None:
            heal = self.resources.pending_book_shop_heal.complete(self.state)
            self.deck.remember_deck_pick(self, heal["source_card_id"], heal["permanent_card_ref"])
            self.check(
                self.resources.normalized_hp[-1]["sequence"]
                == self.resources.pending_book_shop_heal.hp_event["s"],
                "Book shop healing source audit changed",
            )
            self.resources.normalized_hp[-1].update(heal)
            self.resources.expected_hp = heal["native_hp"]
            self.resources.pending_book_shop_heal = None
            self.checks["native_book_shop_heal_request"] += 1
        if self.resources.membership_payment is not None:
            self.resources.normalized_shop_payments.append(
                self.resources.membership_payment.observe_completion(self.state)
            )
            self.resources.membership_payment = None
        self.check(self.state["player"]["gold"] == self.e["gold_on_hand"], "shop payment mismatch")
        if self.resources.gold_ledger is not None:
            self.resources.gold_ledger.source_snapshot(self.e)
            self.resources.expected_gold = self.resources.gold_ledger.balance
        else:
            self.resources.expected_gold = self.e["gold_on_hand"]
        self.checks["shop_payment"] += 1

    def apply_rest(self):
        if self.e.get("mimicked"):
            self.check(
                self.e["option"] == "heal"
                and self.state["decision"] == "event_choice"
                and self.inputs.last_action_prefix is not None
                and self.inputs.last_action_prefix[0] == "choose_option",
                "unverified mimicked rest",
            )
            self.inputs.checkpoint(self)
            self.checks["native_mimicked_rest"] += 1
            return True
        if self.started_rest is not None:
            self.check(self.e["option"] == self.started_rest, "rest selection mismatch")
            if self.inferred_rest is not None:
                self.check(
                    self.seq == self.inferred_rest["completion_sequence"]
                    and self.current_room["s"] == self.inferred_rest["room_sequence"],
                    "inferred rest completion mismatch",
                )
                self.check(
                    self.state["decision"] == "map_select", "native legacy rest not completed"
                )
                self.inferred_rest = None
            self.started_rest = None
            return True
        choices = [
            c
            for c in self.state["autospire"].get("choices", [])
            if c["kind"].lower() == self.e["option"]
        ]
        self.check(len(choices) == 1, "rest choice mismatch")
        self.inputs.act(self, ("choose_option", choices[0]["ref"]))

    def apply_special_reward(self):
        self.check(
            self.pending_special_reward is not None
            and self.index == self.pending_special_reward["completion_index"],
            "special card reward without recorded acquisition",
        )
        self.check(
            any(c["ref"] == self.pending_special_reward["card_ref"] for c in self.cards("deck"))
            and not any(
                r["ref"] == self.pending_special_reward["reward_ref"]
                for r in self.state["autospire"].get("rewards", [])
            ),
            "special card reward completion mismatch",
        )
        self.pending_special_reward = None
        self.checks["special_card_reward"] += 1

    def apply_reward(self):
        if self.seq in self.started_rewards:
            reward = self.started_rewards.pop(self.seq)
            self.check(
                not any(
                    r["ref"] == reward["ref"] for r in self.state["autospire"].get("rewards", [])
                ),
                "reward still pending at completion",
            )
            if reward["kind"] == "relic":
                self.check(
                    any(r["kind"] == reward["model_id"] for r in self.state["autospire"]["relics"]),
                    "completed relic reward not owned",
                )
            if self.seq in self.legacy_relic_rewards:
                proof = self.legacy_relic_rewards[self.seq]
                proof["completed"] = True
                if proof["check_index"] == self.index:
                    self.check_legacy_relic_effects(proof, self.index)
                    del self.legacy_relic_rewards[self.seq]
            self.checks["reward_completion"] += 1
            return True
        self.check(
            self.e["reward_kind"] != "CardRemovalReward",
            "card removal without recorded selection",
        )
        kind = {"GoldReward": "gold", "PotionReward": "potion", "RelicReward": "relic"}[
            self.e["reward_kind"]
        ]
        if self.recorder_version == 6 and kind == "relic" and "id" not in self.e:
            raise ValueError("missing legacy relic reward acquisition binding")
        rewards = [
            r
            for r in self.state["autospire"].get("rewards", [])
            if r["kind"] == kind
            and (
                r["amount"] == self.e["gold"]
                if kind == "gold"
                else r["model_id"].split(".", 1)[1] == self.e["id"]
            )
        ]
        equivalent = kind == "potion" and equivalent_potion_choices(rewards, "take_reward")
        equivalent_gold = kind == "gold" and equivalent_gold_rewards(self.state, rewards)
        self.check(len(rewards) == 1 or equivalent or equivalent_gold, "reward mismatch")
        chosen = (
            min(rewards, key=lambda r: r["index"]) if equivalent or equivalent_gold else rewards[0]
        )
        previous_rewards = self.state["autospire"].get("rewards", [])
        self.inputs.act(
            self,
            ("take_reward", chosen["ref"]),
            action_origin=(
                "equivalent_gold_reward"
                if equivalent_gold
                else "equivalent_potion_reward"
                if equivalent
                else None
            ),
        )
        if equivalent_gold:
            check_gold_reward_removal(
                previous_rewards, self.state["autospire"].get("rewards", []), chosen
            )
            self.checks["equivalent_gold_reward"] += 1
        if equivalent:
            self.checks["equivalent_potion_reward"] += 1

    def apply_special_card(self):
        completion_index = special_card_reward_completion(self.logs, self.index, self.current_room)
        self.check(self.pending_special_reward is None, "duplicate special card reward input")
        rewards = [
            r
            for r in self.state["autospire"].get("rewards", [])
            if r["kind"] == "special_card" and r["model_id"] == "CARD." + self.e["id"]
        ]
        self.check(len(rewards) == 1, "special card reward mismatch")
        reward = rewards[0]
        offered = [c for c in self.cards("offer") if c["ref"] == reward.get("card")]
        self.check(
            len(offered) == 1
            and offered[0]["kind"] == "CARD." + self.e["id"]
            and (
                "up" not in self.e
                or (type(self.e["up"]) is int and self.e["up"] == offered[0]["upgrade"])
            ),
            "special card reward upgrade mismatch",
        )
        self.pending_special_reward = {
            "source_index": self.index,
            "completion_index": completion_index,
            "trace": deepcopy(self.logs[self.index : completion_index + 1]),
            "card_ref": offered[0]["ref"],
            "reward_ref": reward["ref"],
        }
        self.inputs.act(self, ("take_reward", reward["ref"]))
        self.check(
            any(c["ref"] == offered[0]["ref"] for c in self.cards("deck")),
            "special card reward not added to deck",
        )

    def apply_card_reward(self):
        instance_offer = event_reward_instance_offer(
            self.e, dict(enumerate(self.reward_offer_history)), self.current_room
        )
        offer = instance_offer or self.selection_offers.get(self.e.get("decision_id"))
        if instance_offer is not None:
            self.check(
                (self.reward_instance_epoch, self.e["c"]) not in self.consumed_reward_instances,
                "event reward instance already acquired",
            )
            EventRewardWindow.offer_signature(instance_offer, self.check)
            acquired = [o for o in instance_offer["options"] if o.get("instance_id") == self.e["c"]]
            self.check(
                len(acquired) == 1
                and acquired[0].get("option_id") == self.e.get("id")
                and (
                    "up" not in self.e
                    or (type(self.e["up"]) is int and self.e["up"] == acquired[0].get("up", 0))
                ),
                "event reward acquisition metadata mismatch",
            )
        if offer is not None and "options" not in offer:
            offer = None
        if offer is None:
            matches = [
                o
                for o in self.selection_offers.values()
                if o.get("decision_type") == "card_reward"
                and "c" in self.e
                and any(c.get("instance_id") == self.e["c"] for c in o.get("options", []))
            ]
            self.check(len(matches) <= 1, "ambiguous card reward offer identity")
            offer = matches[0] if matches else None
        offered_cards = [o for o in offer["options"] if o["option_kind"] == "card"] if offer else []
        signature = [("CARD." + o["option_id"], o.get("up", 0)) for o in offered_cards]
        if self.state["decision"] == "reward_screen":
            matches = [
                r
                for r in self.state.get("replay_evidence", {}).get("reward_offers", [])
                if [(c["kind"], c["upgrade"]) for c in r["cards"]] == signature
            ]
            if offer is None:
                matches = [r for r in self.state["autospire"]["rewards"] if r["kind"] == "card"]
            self.check(len(matches) == 1, "card reward offer mismatch or ambiguity")
            event_reward_bound = self.bind_event_card_reward(offer, matches[0]["ref"])
            self.inputs.act(
                self,
                ("take_reward", matches[0]["ref"]),
                event_reward_continuation=event_reward_bound,
            )
        else:
            event_reward_bound = self.bind_event_card_reward(offer)
        self.check(self.state["decision"] == "card_reward", "acquire without pending card reward")
        options = self.state["autospire"]["prompt"]["candidates"]
        actual = [next(c for c in self.cards("offer") if c["ref"] == o["ref"]) for o in options]
        if offer is not None:
            self.check(
                [(c["kind"], c["upgrade"]) for c in actual] == signature,
                "card reward offer mismatch",
            )
            choice = [o for o in offered_cards if o.get("instance_id") == self.e["c"]]
            self.check(len(choice) == 1, "card reward instance mismatch")
            option_index = choice[0]["option_index"]
        else:
            option_index = self.e["option_index"]
        self.check(
            self.e.get("option_index", option_index) == option_index,
            "card reward index mismatch",
        )
        candidate = next(v for v in options if v["index"] == option_index)
        card = next(v for v in self.state["autospire"]["cards"] if v["ref"] == candidate["ref"])
        self.check(card["kind"] == "CARD." + self.e["id"], "card reward mismatch")
        self.inputs.act(
            self,
            ("select_card_reward", candidate["ref"]),
            event_reward_continuation=event_reward_bound,
        )
        if self.current_room is not None:
            self.consumed_reward_instances.add((self.reward_instance_epoch, self.e.get("c")))
        if instance_offer is not None:
            self.check(
                any(c["ref"] == candidate["ref"] for c in self.cards("deck")),
                "instance-bound reward missing from native deck",
            )
            self.checks["instance_bound_event_card_reward"] += 1
        if event_reward_bound:
            self.record_event_card_reward(candidate["ref"])
