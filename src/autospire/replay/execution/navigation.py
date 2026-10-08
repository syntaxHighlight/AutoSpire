"""Navigation rules within one replay execution attempt."""

from copy import deepcopy
from decimal import Decimal

from autospire.game.actions import ActionSpace
from autospire.replay.evidence.shop_relic import PunchDaggerPurchase
from autospire.replay.evidence.source_cards import deck_pick_indices
from autospire.replay.evidence.source_rewards import reward_completion

from .combat_opening import prove_opening_selection
from .restart_planning import ordered_deck_bindings


class NavigationExecution:
    def source_navigation(self):
        if self.t == "replay_resume":
            self.passive_hp.require_idle(self)
            self.creature_boundary()
            if self.creature_enabled and self.creature_ledger is not None:
                evidence = self.state["replay_evidence"]
                self.retired_creature_evidence[self.creature_ledger.combat_ref] = deepcopy(
                    {
                        k: evidence.get(k)
                        for k in (
                            "creature_history_version",
                            "creature_combat_ref",
                            "creature_opening_cursor",
                            "creature_events",
                            "creature_death_transition_version",
                            "pending_creature_death_transitions",
                            "energy_player_ref",
                        )
                    }
                )
            self.creature_ledger = None
            self.pending_creature_combat = None
            if self.creature_enabled:
                self.em.clear()
                self.resources.enemy_hp.clear()
            if self.resources.gold_ledger is not None:
                self.resources.gold_ledger.resume(
                    self.e,
                    recorder_version=self.e["header"].get("replay_version"),
                    native_balance=self.state["player"]["gold"],
                )
            self.recorder_version = self.e["header"].get("replay_version")
            self.creature_enabled = self.recorder_version == 6 and self.creature_available
            self.neow_choice = None
            # The restart planner independently validates the saved deck
            # and explicit remap. Source cids now belong to a new epoch.
            self.deck.resume(self.e["header"], self.seq)
        if self.t in ("room", "room_exit", "replay_resume", "header", "act", "combat_start"):
            self.check(
                not (self.event_choice is not None and self.event_choice.has_deferred_skip),
                "unsupported event boundary after deferred reward skip",
            )
            self.event_choice = None
        if self.event_choice is not None and self.event_choice.has_deferred_skip:
            self.check(
                all(
                    self.e.get(k, getattr(self.event_choice, k)) == getattr(self.event_choice, k)
                    for k in ("act", "floor")
                ),
                "deferred event reward skip location changed",
            )
            if self.t == "decision":
                self.check(
                    self.e.get("decision_type") == "card_reward"
                    or (
                        self.e.get("decision_type") == "event"
                        and self.e.get("event_id") == self.event_choice.event_id
                        and self.e.get("options") == []
                    ),
                    "unsupported decision after deferred event reward skip",
                )
            if self.t == "outcome":
                self.check(
                    (
                        self.e.get("decision_type") == "card_reward"
                        and self.e.get("outcome") == "skip"
                    )
                    or (
                        self.e.get("decision_type") == "event"
                        and self.e.get("outcome") == "chosen"
                        and self.e.get("option_id") == "PROCEED"
                    ),
                    "unsupported outcome after deferred event reward skip",
                )
        if self.event_choice is not None and (
            (
                self.t == "decision"
                and self.e.get("decision_type") != "event"
                and not self.e.get("decision_type", "").startswith("deck_select_")
                and not (self.event_reward_scope() and self.e.get("decision_type") == "card_reward")
            )
            or (
                self.t == "decision"
                and self.e.get("decision_type") == "event"
                and self.e.get("event_id") != self.event_choice.event_id
            )
            or (self.t == "resolve" and "reward_kind" in self.e and not self.event_reward_scope())
        ):
            self.event_choice = None
        if (
            self.t == "resolve"
            and self.e.get("reward_kind") == "CardReward"
            and self.event_reward_scope()
        ):
            self.event_choice.rewards.complete_card(self.seq, self.check)
        if self.t == "room":
            self.current_room = self.e
            self.neow_choice = None
            if self.e.get("replay_depth_origin"):
                self.inferred_room_depths.append(
                    {
                        "sequence": self.seq,
                        "depth": self.e["depth"],
                        "origin": self.e["replay_depth_origin"],
                    }
                )
        if self.t == "shop":
            self.resources.source_shop = self.e
            self.resources.source_shop_room_sequence = (
                self.current_room["s"] if self.current_room is not None else None
            )
            following = self.logs[self.index + 1] if self.index + 1 < len(self.logs) else {}
            if (
                (
                    self.state["decision"] in {"map_select", "reward_screen"}
                    or (
                        self.state["decision"] == "shop"
                        and self.inputs.last_action_prefix is not None
                        and self.inputs.last_action_prefix[0] == "select_map_node"
                        and following.get("coord") == self.current_coord
                        and self.inputs.history[-1]["sequence"]
                        > (self.current_room["s"] if self.current_room is not None else -1)
                    )
                )
                and following.get("t") == "room"
                and following.get("kind") == "merchant"
                and following.get("coord") is not None
                and all(
                    self.e.get(k) is not None and self.e[k] == following.get(k)
                    for k in ("act", "floor")
                )
            ):
                # Merchant inventory is emitted just before room entry.
                # Only this adjacent snapshot can bind the next room;
                # its actual map entry remains verified below.
                self.resources.source_shop_room_sequence = following["s"]
        if (
            self.t == "relic"
            and self.neow_choice
            and self.e.get("decision_id") == self.neow_choice["decision_id"]
        ):
            if self.e.get("id") == self.neow_choice["grants_relic"]:
                self.neow_choice["recorded_relic_sequence"] = self.seq
        if self.inferred_rest is not None and self.t in {
            "room",
            "room_exit",
            "act",
            "header",
            "replay_resume",
            "replay_pause",
            "end",
        }:
            raise ValueError("inferred rest crossed source boundary")
        if self.legacy_relic_rewards and self.t in {
            "room",
            "room_exit",
            "act",
            "header",
            "replay_resume",
            "replay_pause",
            "end",
        }:
            raise ValueError("legacy relic reward crossed source boundary")
        if (
            self.recorder_version == 6
            and self.t == "relic"
            and self.state["decision"] == "reward_screen"
        ):
            self.start_legacy_relic_reward(self.index)
        if (
            self.t == "relic"
            and self.e.get("id") == "PUNCH_DAGGER"
            and self.state["decision"] == "shop"
        ):
            self.check(
                self.resources.pending_shop_relic is None, "PUNCH_DAGGER purchase already pending"
            )
            self.resources.pending_shop_relic = PunchDaggerPurchase(
                self.logs,
                self.index,
                self.state,
                self.current_room,
                self.resources.source_shop,
                self.resources.source_shop_room_sequence,
            )
            self.inputs.act(
                self,
                ("buy_relic", self.resources.pending_shop_relic.choice_ref),
                action_origin="native_punch_dagger_purchase_before_recorded_effect",
            )
            self.resources.pending_shop_relic.observe_purchase(self.state)
            space = ActionSpace.from_response(self.state)
            self.check(space.selection is not None, "PUNCH_DAGGER missing native selection surface")
            deck_pick_indices(
                self.resources.pending_shop_relic.trace[2],
                self.resources.pending_shop_relic.trace[1],
                space.selection.candidates,
                self.state["autospire"]["cards"],
            )
            self.checks["native_shop_relic_before_effect"] += 1

    def source_decisions(self):
        if self.t == "deck":
            self.deck.record_snapshot(self.e["cards"], self.seq)
        if self.t == "upgrade":
            self.deck.record_upgrade(self.e, combat="round" in self.state, check=self.check)
        if self.t == "decision":
            self.selection_offers[self.e["decision_id"]] = self.e
            if self.e.get("decision_type") == "card_reward":
                self.reward_offer_history.append(self.e)
            # The recorder emits relic_reward when selection starts, whereas
            # resolve follows all nested effects (including card selection).
            if (
                self.e.get("decision_type") == "relic_reward"
                and self.state["decision"] == "reward_screen"
            ):
                options = self.e.get("options", [])
                self.check(
                    len(options) == self.e.get("n_presented") == self.e.get("n_selectable") == 1
                    and options[0].get("option_kind") == "relic"
                    and options[0].get("presented") is True
                    and options[0].get("selectable") is True,
                    "invalid relic reward offer",
                )
                model_id = options[0]["option_id"]
                completion = reward_completion(
                    self.logs, self.index, "RelicReward", self.e["decision_id"], model_id
                )
                self.check(completion is not None, "missing relic reward completion")
                matches = [
                    r
                    for r in self.state["autospire"]["rewards"]
                    if r["kind"] == "relic" and r["model_id"] == "RELIC." + model_id
                ]
                self.check(len(matches) == 1, "relic reward offer mismatch")
                self.check(completion not in self.started_rewards, "duplicate reward start")
                self.started_rewards[completion] = matches[0]
                self.inputs.act(self, ("take_reward", matches[0]["ref"]))
                self.checks["early_relic_reward"] += 1
            if (
                self.e.get("decision_type") == "rest"
                and self.state["decision"] == "rest_site"
                and self.index + 1 < len(self.logs)
                and self.logs[self.index + 1].get("t") == "hp"
                and self.logs[self.index + 1].get("src") == "heal"
                and self.logs[self.index + 1].get("dst") == "player"
            ):
                # Rest is logged after its rewards finish. The immediate heal
                # and matching completion identify the input before that effect.
                for later in self.logs[self.index + 1 :]:
                    if later["t"] in (
                        "room",
                        "room_exit",
                        "header",
                        "resume",
                        "gap",
                        "console",
                        "end",
                    ):
                        break
                    if later["t"] == "rest":
                        if (
                            later.get("decision_id") == self.e["decision_id"]
                            and later["option"] == "heal"
                            and not later.get("mimicked")
                        ):
                            choices = [
                                c
                                for c in self.state["autospire"]["choices"]
                                if c["kind"].lower() == "heal"
                            ]
                            self.check(
                                len(choices) == 1,
                                "missing rest action before healing effects",
                            )
                            self.inputs.act(self, ("choose_option", choices[0]["ref"]))
                            self.started_rest = "heal"
                            self.checks["rest_before_effects"] += 1
                        break
            if (
                self.e.get("decision_type") == "deck_select_upgrade"
                and self.state["decision"] == "rest_site"
            ):
                choices = [
                    c
                    for c in self.state["autospire"].get("choices", [])
                    if c["kind"].lower() == "smith"
                ]
                self.check(len(choices) == 1, "missing smith action for deck selection")
                self.inputs.act(self, ("choose_option", choices[0]["ref"]))
                self.started_rest = "smith"
            elif (
                self.e.get("decision_type") == "deck_select_remove"
                and self.state["decision"] == "rest_site"
            ):
                choices = [
                    c
                    for c in self.state["autospire"].get("choices", [])
                    if c["kind"].lower() == "cook"
                    and c["enabled"]
                    and Decimal(c["stats"].get("cards", "0"))
                    == self.e.get("min_select")
                    == self.e.get("max_select")
                ]
                self.check(len(choices) == 1, "missing rest removal action")
                self.inputs.act(self, ("choose_option", choices[0]["ref"]))
                self.started_rest = "cook"
            elif (
                self.e.get("decision_type") == "deck_select_remove"
                and self.state["decision"] == "shop"
            ):
                removal_choices = [
                    c
                    for c in self.state["autospire"].get("choices", [])
                    if c["action"] == "remove_card"
                ]
                self.check(len(removal_choices) == 1, "missing shop removal service")
                self.resources.removal_cost = removal_choices[0]["price"]
                if self.resources.gold_ledger is not None:
                    self.resources.gold_removal_service = self.resources.bind_gold_removal_service(
                        self, self.index, self.resources.removal_cost
                    )
                self.inputs.command(self, "remove_card", {})
        if self.t == "act":
            self.current_coord = None
        if (
            self.combat_finished
            and self.t in ("decision", "resolve", "outcome", "room", "end")
            and self.resources.deferred_gold_reward_sequence != self.seq
        ):
            # Source effects can follow combat_end. Prove their native
            # history before accepting this combat's pending samples.
            self.check_v6_history()
            self.inputs.checkpoint(self)
            self.sample_transaction.commit_combat()
            self.commit_noncombat(
                self.sample_transaction.combat_start_cutoff, "following_checked_combat"
            )
            self.combat_finished = False
        if (
            self.reward_checkpoint_execution is not None
            and self.reward_checkpoint_execution.epoch is None
            and self.reward_checkpoint_execution.source_index(self.seq)
            == self.reward_checkpoint_execution.plan.old_offer_index
        ):
            # Existing combat callbacks and commit gates run first.
            # The saved-stage validator does not consume the offer.
            self.inputs.checkpoint(self)
            self.reward_checkpoint_execution.enter(
                self.state,
                pending_samples=self.sample_transaction.pending,
                completed_combats=self.sample_transaction.completed_combats
                + self.reward_checkpoint_execution.committed_combat_offset,
            )

    def apply_room(self):
        if (
            self.e.get("coord")
            and self.e["coord"] != self.current_coord
            and self.state["decision"] in ("reward_screen", "map_select", "shop")
            and not (
                self.resumed_room
                and self.resumed_room.get("resume_mode") == "continue_finished_event"
            )
        ):
            self.inputs.leave_to_map(self)
            col, row = map(int, self.e["coord"].split(","))
            self.inputs.command(self, "select_map_node", {"col": col, "row": row})
        if self.resumed_room is not None:
            resumed_opening_selection = False
            if (
                self.resumed_room["room_kind"] == "combat"
                and self.state["decision"] == "card_select"
                and self.resumed_room.get("resume_mode") == "restart_room"
            ):
                self.check(
                    all(
                        type(self.e.get(k)) is int and self.e[k] == self.resumed_room.get(k)
                        for k in ("act", "floor")
                    ),
                    "resumed opening selection saved location mismatch",
                )
                prove_opening_selection(self, self.e)
                resumed_opening_selection = True
                self.checks["native_resumed_opening_gambling_selection"] += 1
            self.check(
                resumed_opening_selection
                or self.state["decision"]
                in (
                    {"event_choice", "map_select"}
                    if self.resumed_room.get("resume_mode") == "continue_finished_event"
                    else {
                        {
                            "combat": "combat_play",
                            "event": "event_choice",
                            "restsite": "rest_site",
                            "merchant": "shop",
                        }.get(self.resumed_room["room_kind"], "unsupported_saved_room")
                    }
                ),
                "resumed room phase mismatch",
            )
            self.check(
                sorted(r["kind"].split(".", 1)[1] for r in self.state["autospire"]["relics"])
                == sorted(self.resumed_room["header"]["starting_relics"]),
                "resumed relic inventory mismatch",
            )
            if self.resumed_room["room_kind"] in {"restsite", "merchant"}:
                self.check(
                    self.state["player"]["hp"] == self.resumed_room["hp"]
                    and self.state["player"]["gold"] == self.resumed_room["gold"],
                    "resumed noncombat resources mismatch",
                )
                ordered_deck_bindings(
                    self.resumed_room["header"]["starting_deck"], self.cards("deck"), {}
                )
                self.check(
                    sorted(
                        (p["index"], p["kind"].split(".", 1)[1])
                        for p in self.state["autospire"]["potions"]
                    )
                    == sorted((p["slot"], p["id"]) for p in self.resumed_room["header"]["potions"]),
                    "resumed potion slots mismatch",
                )
                entry_surface = self.resumed_room["replay_entry_surface"]
                if self.resumed_room["room_kind"] == "restsite":
                    self.check(
                        [
                            (c["index"], c["kind"].lower(), c["enabled"])
                            for c in self.state["autospire"]["choices"]
                        ]
                        == [
                            (o["option_index"], o["option_id"], o["selectable"])
                            for o in entry_surface["options"]
                        ],
                        "native resumed rest options mismatch",
                    )
                else:
                    for category in ("cards", "relics", "potions"):
                        self.check(
                            sorted(
                                (item["index"], item["cost"], item["is_stocked"])
                                for item in self.state[category]
                            )
                            == sorted(
                                (item["slot"], item["cost"], item["stocked"])
                                for item in entry_surface[category]
                            ),
                            "native resumed merchant stock snapshot mismatch",
                        )
                    self.check(
                        all(
                            "sale" not in item
                            or item["sale"]
                            == next(
                                card["on_sale"]
                                for card in self.state["cards"]
                                if card["index"] == item["slot"]
                            )
                            for item in entry_surface["cards"]
                        ),
                        "native resumed merchant sale mismatch",
                    )
                    expected_inventory = sorted(
                        (action, item["slot"], prefix + item["id"], item["cost"])
                        for category, action, prefix in (
                            ("cards", "buy_card", "CARD."),
                            ("relics", "buy_relic", "RELIC."),
                            ("potions", "buy_potion", "POTION."),
                        )
                        for item in entry_surface[category]
                        if item["stocked"]
                    )
                    self.check(
                        sorted(
                            (c["action"], c["index"], c["kind"], c["price"])
                            for c in self.state["autospire"]["choices"]
                            if c["action"].startswith("buy_")
                        )
                        == expected_inventory,
                        "native resumed merchant inventory mismatch",
                    )
                    removal = [
                        c
                        for c in self.state["autospire"]["choices"]
                        if c["action"] == "remove_card"
                    ]
                    self.check(
                        len(removal) == 1
                        and entry_surface["removal_stocked"] is True
                        and removal[0]["enabled"] is True
                        and removal[0]["price"] == entry_surface["removal_cost"],
                        "native resumed merchant removal mismatch",
                    )
                self.checks["restored_noncombat_entry"] += 1
            if not self.resources.resume_hp_updated:
                self.resources.expected_hp = self.resumed_room["hp"]
            if not self.resources.resume_gold_updated:
                self.resources.expected_gold = (
                    self.resources.gold_ledger.balance
                    if self.resources.gold_ledger is not None
                    else self.resumed_room["gold"]
                )
            self.inputs.pending_resume_checkpoint = True
            self.resumed_room = None
        self.begin_creature_room(self.e)
