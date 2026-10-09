"""Rewards rules within one replay execution attempt."""

from collections import Counter
from copy import deepcopy

from autospire.game.actions import ActionSpace
from autospire.replay.evidence.shop_relic import MembershipCardPurchase
from autospire.replay.evidence.source_rewards import (
    check_gold_reward_removal,
    equivalent_gold_rewards,
    equivalent_potion_choices,
    event_reward_instance_offer,
    special_card_reward_completion,
)

from .event_rewards import EventRewardWindow
from .input_choices import choose_input
from .noncombat_inputs import InputCommand, candidate_key


class RewardsExecution:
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
            self.noncombat_inputs.complete_effects(self)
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
            self.noncombat_inputs.complete_effects(self)
            return True
        raise ValueError("buy without organized input")

    def input_buy(self):
        self.check(self.e.get("cost_resource") == "gold", "unsupported shop currency")
        native = self.state["autospire"].get("choices", [])
        cards = {card["ref"]: card for card in self.state["autospire"]["cards"]}
        legal = ActionSpace.from_response(self.state).commands
        choices = [
            c
            for c in native
            if c["action"] == "buy_" + self.e["kind"]
            and c["kind"].split(".", 1)[-1] == self.e["id"]
            and (c["action"], c["ref"]) in legal
            and ("option_index" not in self.e or c.get("index") == self.e["option_index"])
            and (
                self.e["kind"] != "card"
                or "up" not in self.e
                or c.get("card") in cards
                and cards[c["card"]]["upgrade"] == self.e["up"]
            )
        ]
        priced = [choice for choice in choices if choice["price"] == self.e["cost_current"]]
        if not priced and self.e.get("id") == "MEMBERSHIP_CARD":
            priced = choices
        chosen = choose_input(
            self,
            "buy_" + self.e["kind"],
            priced,
            key=lambda item: (
                *candidate_key(item, native, "action", "kind", "price"),
                cards.get(item.get("card"), {}).get("upgrade"),
            ),
            message="shop choice mismatch" if not choices or priced else "shop price mismatch",
            slot="shop",
        )
        if self.e["kind"] == "relic":
            prior_relics = Counter(relic["kind"] for relic in self.state["autospire"]["relics"])
        if chosen["price"] != self.e["cost_current"] and self.e.get("id") == "MEMBERSHIP_CARD":
            self.resources.membership_payment = MembershipCardPurchase(
                self.logs,
                self.index,
                self.state,
                self.current_room,
                self.resources.source_shop,
                self.resources.source_shop_room_sequence,
            )
        else:
            self.check(chosen["price"] == self.e["cost_current"], "shop price mismatch")
        if self.resources.pending_book_shop_heal is not None:
            self.resources.pending_book_shop_heal.begin(
                (chosen["action"], chosen["ref"]), self.seq, self.state
            )
        yield InputCommand((chosen["action"], chosen["ref"]))
        if self.e["kind"] == "relic":
            self.check(sum(relic["kind"] == chosen["kind"]
                           for relic in self.state["autospire"]["relics"])
                       == prior_relics[chosen["kind"]] + 1, "purchased relic not acquired")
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
            self.noncombat_inputs.complete_effects(self)
            return True
        raise ValueError("rest without organized input")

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
        self.noncombat_inputs.complete_effects(self)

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
                if "relic_inventory_before" in reward:
                    self.check(Counter(relic["kind"].split(".", 1)[1]
                                       for relic in self.state["autospire"]["relics"])
                               == reward["relic_inventory_before"] + reward["relic_inventory_gain"],
                               "event relic reward effect inventory mismatch")
                    self.check(self.event_reward_scope(), "event relic completion lost parent scope")
                    self.event_choice.rewards.complete_native_reward(
                        reward, self.e, self.seq, self.state, self.state, self.check
                    )
            self.checks["reward_completion"] += 1
            self.noncombat_inputs.complete_effects(self)
            return True
        self.check(
            self.e.get("reward_kind") != "RelicReward" or "id" in self.e,
            "relic reward completion without recorded input",
        )
        self.check(
            self.e.get("reward_kind") != "CardRemovalReward",
            "card removal without recorded selection",
        )
        raise ValueError("reward completion without organized input")

    def input_reward(self, *, reward_id=None):
        self.check(
            self.e["reward_kind"] != "CardRemovalReward",
            "card removal without recorded selection",
        )
        kind = {"GoldReward": "gold", "PotionReward": "potion", "RelicReward": "relic"}[
            self.e["reward_kind"]
        ]
        model = self.e.get("id", reward_id)
        self.check(reward_id is None or self.e.get("id", reward_id) == reward_id,
                   "organized reward identity mismatch")
        self.check(
            kind != "relic" or isinstance(model, str),
            "relic reward completion without recorded input",
        )
        native = self.state["autospire"].get("rewards", [])
        legal = ActionSpace.from_response(self.state).commands
        rewards = [
            r
            for r in native
            if r["kind"] == kind
            and (
                r["amount"] == self.e["gold"]
                if kind == "gold"
                else r["model_id"].split(".", 1)[1] == model
            )
            and ("take_reward", r["ref"]) in legal
            and ("reward_index" not in self.e or r.get("index") == self.e["reward_index"])
        ]
        equivalent = kind == "potion" and equivalent_potion_choices(rewards, "take_reward")
        equivalent_gold = kind == "gold" and equivalent_gold_rewards(self.state, rewards)
        chosen = (
            min(rewards, key=lambda r: r["index"])
            if equivalent or equivalent_gold
            else choose_input(
                self,
                "take_reward",
                rewards,
                key=lambda item: candidate_key(item, native, "kind", "model_id", "amount"),
                message="reward mismatch",
                slot="reward",
            )
        )
        self.started_rewards[self.seq] = chosen
        previous_rewards = self.state["autospire"].get("rewards", [])
        if reward_id is not None:
            deck_members = Counter((card["ref"], card["kind"])
                                   for card in self.state["autospire"]["cards"] if card["zone"] == "deck")
        yield InputCommand(
            ("take_reward", chosen["ref"]),
            action_origin=(
                "equivalent_gold_reward"
                if equivalent_gold
                else "equivalent_potion_reward"
                if equivalent
                else None
            ),
        )
        if reward_id is not None:
            self.check(deck_members == Counter(
                (card["ref"], card["kind"]) for card in self.state["autospire"]["cards"]
                if card["zone"] == "deck"
            ), "legacy relic reward changed deck members")
        if equivalent_gold:
            check_gold_reward_removal(
                previous_rewards, self.state["autospire"].get("rewards", []), chosen
            )
            self.checks["equivalent_gold_reward"] += 1
        if equivalent:
            self.checks["equivalent_potion_reward"] += 1

    def input_special_card(self):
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
        yield InputCommand(("take_reward", reward["ref"]), completion_index=completion_index)
        self.check(
            any(c["ref"] == offered[0]["ref"] for c in self.cards("deck")),
            "special card reward not added to deck",
        )

    def input_card_reward(self):
        completion_index = (
            self.index + 1
            if self.index + 1 < len(self.logs)
            and self.logs[self.index + 1].get("reward_kind") == "CardReward"
            else self.index
        )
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
            native = self.state["autospire"]["rewards"]
            legal = ActionSpace.from_response(self.state).commands
            matches = [
                r
                for r in self.state.get("replay_evidence", {}).get("reward_offers", [])
                if [(c["kind"], c["upgrade"]) for c in r["cards"]] == signature
            ]
            if offer is None:
                # The acquired card constrains its parent reward too. Do not
                # open unrelated offers and search their contents afterwards.
                native_offers = self.state.get("replay_evidence", {}).get("reward_offers", [])
                matches = [
                    r for r in native_offers
                    if any(
                        card["kind"] == "CARD." + self.e["id"]
                        and ("up" not in self.e or card["upgrade"] == self.e["up"])
                        and ("option_index" not in self.e or index == self.e["option_index"])
                        for index, card in enumerate(r["cards"])
                    )
                ]
                if not native_offers:
                    matches = [r for r in native if r["kind"] == "card"
                               and ("take_reward", r["ref"]) in legal
                               and ("reward_index" not in self.e
                                    or r.get("index") == self.e["reward_index"])]
                    self.check(len(matches) <= 1, "card reward lacks native offer identity")
            refs = {reward["ref"] for reward in matches}
            rewards = [
                reward
                for reward in native
                if reward["ref"] in refs
                and reward["kind"] == "card"
                and ("take_reward", reward["ref"]) in legal
                and ("reward_index" not in self.e or reward.get("index") == self.e["reward_index"])
            ]
            chosen = choose_input(
                self,
                "take_reward",
                rewards,
                key=lambda item: candidate_key(item, native, "kind", "model_id", "amount"),
                message="card reward offer mismatch or ambiguity",
                slot="reward",
            )
            event_reward_bound = self.bind_event_card_reward(offer, chosen["ref"])
            yield InputCommand(
                ("take_reward", chosen["ref"]),
                completion_index=completion_index,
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
            self.check(
                self.e.get("option_index", option_index) == option_index,
                "card reward index mismatch",
            )
        else:
            option_index = self.e.get("option_index")
        legal = ActionSpace.from_response(self.state).commands
        by_ref = {card["ref"]: card for card in actual}
        candidates = [
            candidate
            for candidate in options
            if (option_index is None or candidate["index"] == option_index)
            and ("select_card_reward", candidate["ref"]) in legal
            and by_ref[candidate["ref"]]["kind"] == "CARD." + self.e["id"]
            and ("up" not in self.e or by_ref[candidate["ref"]]["upgrade"] == self.e["up"])
        ]
        candidate = choose_input(
            self,
            "select_card_reward",
            candidates,
            key=lambda item: (
                *candidate_key(item, options),
                by_ref[item["ref"]]["kind"],
                by_ref[item["ref"]]["upgrade"],
            ),
            message="card reward mismatch",
            slot="card",
        )
        yield InputCommand(
            ("select_card_reward", candidate["ref"]),
            completion_index=completion_index,
            event_reward_continuation=event_reward_bound,
        )
        self.check(
            any(c["ref"] == candidate["ref"] for c in self.cards("deck")),
            "selected reward card missing from native deck",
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
