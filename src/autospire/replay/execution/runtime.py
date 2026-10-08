"""Runtime rules within one replay execution attempt."""

import json
from copy import deepcopy

from autospire.replay.evidence.source_rewards import event_reward_instance_offer

from .card_selection import consume_selection
from .combat_opening import start_combat
from .restart_planning import ordered_deck_bindings


class RuntimeExecution:
    def require_native_obligations_idle(self, boundary):
        evidence = self.state.get("replay_evidence", {})
        for key in (
            "pending_energy_sets",
            "pending_turn_end_cards",
            "pending_blocked_auto",
            "pending_creature_death_transitions",
        ):
            if key in evidence:
                self.check(
                    type(evidence[key]) is list and evidence[key] == [],
                    boundary + " has pending native " + key,
                )
        self.check(
            evidence.get("pending_selection_cause") is None,
            boundary + " has pending native selection",
        )

    def check(self, ok, message):
        if not ok:
            raise ValueError(message)

    def cards(self, zone):
        return [v for v in self.state["autospire"]["cards"] if v["zone"] == zone]

    def dispatch_source(self):
        if self.t == "outcome" and self.e.get("outcome") == "chosen":
            return self.apply_outcome()
        elif self.t == "room":
            return self.apply_room()
        elif self.t == "combat_start":
            return start_combat(self)
        elif (
            self.t == "draw_order"
            and self.deck.logged_cards
            and self.e.get("order_deck_c") is not None
            and "opening_draw_order" in self.state.get("replay_evidence", {})
        ):
            return self.apply_opening_turn()
        elif self.t == "spawn" and self.e.get("side") == "enemy":
            return self.apply_spawn()
        elif self.t == "shuffle" and "order_c" in self.e:
            # Reboot also moves the hand into this shuffled draw pile.
            # Only explicitly listed identities leave the expected hand;
            # subsequent native draw evidence must add them back.
            return self.apply_shuffle()
        elif self.t == "draw":
            return self.apply_draw()
        elif self.t == "play_blocked":
            return self.apply_play_blocked()
        elif self.t == "play" and (self.e.get("auto") or self.e.get("play_index", 0) > 0):
            return self.apply_automatic_play()
        elif self.t == "play":
            return self.apply_manual_play()
        elif self.t == "pick" and self.e.get("selector") == "human":
            return consume_selection(self)
        elif self.t in {"discard", "exhaust"}:
            return self.apply_card_departure()
        elif self.t == "flush":
            return self.apply_flush()
        elif self.t == "end_turn" and self.e["side"] == "player":
            return self.apply_end_turn()
        elif self.t == "transform" and "round" in self.state:
            return self.apply_transform()
        elif self.t == "generate":
            return self.apply_generate()
        elif self.t == "forge":
            return self.apply_forge()
        elif self.t == "combat_end":
            return self.apply_combat_end()
        elif self.t == "potion_used" and self.effect_potion.pending is not None:
            return self.effect_potion.consume_completion(self)
        elif self.t == "potion_used" and self.potions.power is not None:
            return self.potions.apply_power_potion(self)
        elif self.t == "potion_used" and self.potions.selection is not None:
            return self.potions.apply_selection_potion(self)
        elif self.t == "potion_used" and self.potions.energy is not None:
            return self.potions.apply_energy_potion(self)
        elif (
            self.t == "potion_used"
            and self.recorder_version == 6
            and self.e.get("id") == "ENERGY_POTION"
        ):
            return self.potions.apply_legacy_energy_potion(self)
        elif self.t == "potion_start":
            return self.potions.apply_potion_start(self)
        elif self.t == "potion_dropped":
            return self.potions.apply_potion_dropped(self)
        elif self.t == "buy":
            return self.apply_buy()
        elif self.t == "rest":
            return self.apply_rest()
        elif self.t == "resolve" and self.e.get("reward_kind") == "SpecialCardReward":
            return self.apply_special_reward()
        elif self.t == "resolve" and self.e.get("reward_kind") in (
            "GoldReward",
            "PotionReward",
            "RelicReward",
            "CardRemovalReward",
        ):
            return self.apply_reward()
        elif (
            self.t == "acquire"
            and self.e.get("source") == "granted"
            and self.state["decision"] == "reward_screen"
            and any(r["kind"] == "special_card" for r in self.state["autospire"].get("rewards", []))
        ):
            return self.apply_special_card()
        elif self.t == "acquire" and (
            self.e.get("source") == "reward"
            or (
                self.state["decision"] == "reward_screen"
                and event_reward_instance_offer(
                    self.e, dict(enumerate(self.reward_offer_history)), self.current_room
                )
                is not None
            )
            or (
                self.state["decision"] == "reward_screen"
                and self.index + 1 < len(self.logs)
                and self.logs[self.index + 1].get("reward_kind") == "CardReward"
            )
        ):
            return self.apply_card_reward()
        elif self.t == "end":
            return self.apply_terminal()

    def before_source(self):
        if self.segment_start_sequence is not None and self.e["s"] < self.segment_start_sequence:
            return True
        self.resource_source = deepcopy(self.e) if self.checkpoint_execution is not None else None
        if (
            self.in_process_checkpoint_epoch is not None
            and self.e["s"] < self.in_process_checkpoint_epoch.start_source_sequence
        ):
            return True
        if (
            self.checkpoint_epoch is not None
            and self.index < self.checkpoint_epoch.lineage.resumed_room_index
        ):
            return True
        if (
            self.reward_checkpoint_epoch is not None
            and self.e["s"] < self.reward_checkpoint_epoch.start_source_sequence
        ):
            return True
        if self.index:
            self.turn_end_cards.finish_source(self, self.logs[self.index - 1], self.index - 1)
        self.passive_turn.finalize_source(self)
        self.effect_potion.finalize_source(self)
        self.resources.before_source()
        self.seq = self.e["s"]
        if self.resources.pending_book_shop_heal is not None:
            self.resources.pending_book_shop_heal.require_source(self.e)
        if self.reward_checkpoint_execution is not None and (
            self.reward_checkpoint_epoch is None
            and self.index > 0
            and (self.segment_start_sequence is None or self.e["s"] > self.segment_start_sequence)
            or self.reward_checkpoint_epoch is not None
            and self.e["s"] > self.reward_checkpoint_epoch.start_source_sequence
        ):
            # Raw sequence is resolved independently of normalized array
            # positions. HP normalization remains the ordinary consumer.
            self.reward_checkpoint_execution.completed_source(self.logs[self.index - 1]["s"])

    def source_windows(self):
        if self.pending_special_reward is not None:
            proof = self.pending_special_reward
            offset = self.index - proof["source_index"]
            self.check(
                0 < offset < len(proof["trace"])
                and json.dumps(self.e, sort_keys=True)
                == json.dumps(proof["trace"][offset], sort_keys=True),
                "special card reward source trace changed",
            )
            if self.t == "relic_counter":
                matches = [
                    r
                    for r in self.state["autospire"]["relics"]
                    if r["kind"] == "RELIC." + self.e["id"]
                ]
                self.check(
                    len(matches) == 1
                    and type(matches[0].get("counter")) is int
                    and matches[0]["counter"] == self.e["n"],
                    "special card reward counter mismatch",
                )
        if self.t in {
            "room",
            "room_exit",
            "header",
            "resume",
            "replay_resume",
            "gap",
            "act",
            "replay_pause",
            "end",
        }:
            self.reward_offer_history.clear()
            self.reward_instance_epoch += 1
        self.turn_end_cards.guard_source(self, self.e)
        if self.t in {"room", "room_exit", "header", "act", "replay_resume", "combat_start"}:
            self.turn_end_cards.retire(self)
            self.blocked_auto.retire(self)
        if self.t in {"combat_end", "end"}:
            self.turn_end_cards.finish_source(self, self.e)
        self.proved_passive_hp = None
        self.passive_turn.guard_source(self)
        self.effect_potion.guard_source(self)
        self.passive_hp.guard_source(self)
        self.preplay.guard_source(self)
        self.potions.guard_source(self)
        if self.resources.pending_shop_relic is not None:
            self.check(
                self.current_room is not None
                and self.current_room["s"] == self.resources.pending_shop_relic.room_sequence
                and all(
                    self.e.get(k) == self.resources.pending_shop_relic.trace[0][k]
                    for k in ("act", "floor")
                )
                and any(self.e == stage for stage in self.resources.pending_shop_relic.trace[1:]),
                "PUNCH_DAGGER purchase crossed source boundary",
            )
            if self.seq == self.resources.pending_shop_relic.deck_sequence:
                self.deck.require_live_deck(self.e["cards"])
                bindings = ordered_deck_bindings(
                    self.e["cards"],
                    self.cards("deck"),
                    self.deck.bindings if self.deck.uses_permanent_deck_ledger(self) else {},
                )
                self.resources.normalized_shop_relic_purchases.append(
                    self.resources.pending_shop_relic.finish(bindings)
                )
                if self.deck.uses_permanent_deck_ledger(self):
                    self.deck.bindings = bindings
                self.resources.pending_shop_relic = None
                self.checks["native_shop_relic_effect_completed"] += 1
        for completion_sequence, proof in list(self.legacy_relic_rewards.items()):
            if proof.get("completed") and self.index > proof["check_index"]:
                self.check_legacy_relic_effects(proof, self.index)
                del self.legacy_relic_rewards[completion_sequence]
