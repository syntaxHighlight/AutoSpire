"""Navigation rules within one replay execution attempt."""

from copy import deepcopy

from .boundaries import commit_completed_combat
from .combat_opening import prove_opening_selection
from .noncombat_inputs import InputCommand
from .restart_planning import ordered_deck_bindings


class NavigationExecution:
    def map_input(self, coord):
        col, row = map(int, coord.split(","))
        coord = f"{col},{row}"
        if self.deck.plan is not None:
            entry = self.deck.plan.before_navigation(self.index, coord)
            if entry is not None:
                self.deck.consume_deck_identity(self, *entry)
        nodes = [
            node
            for node in self.state["autospire"]["map"]
            if (node["col"], node["row"]) == (col, row)
        ]
        self.check(len(nodes) == 1, "ambiguous map node")
        yield InputCommand(("select_map_node", nodes[0]["ref"]), operation="map")
        self.current_coord = coord

    def source_navigation(self):
        following = self.logs[self.index + 1] if self.index + 1 < len(self.logs) else {}
        entering_shop = (
            self.t == "shop"
            and following.get("t") == "room"
            and following.get("kind") == "merchant"
            and following.get("coord") is not None
            and all(
                self.e.get(k) is not None and self.e[k] == following.get(k)
                for k in ("act", "floor")
            )
        )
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
        # Merchant stock is recorded before room entry. Close the old event
        # while its native state is still available, excluding the new stock.
        if entering_shop or self.t in (
            "room", "room_exit", "replay_resume", "header", "act", "combat_start"
        ):
            if self.event_choice is not None:
                self.check_completed_event_effects(self.event_choice, self.index)
            self.event_effects.settle(self)
            self.check(
                not (self.event_choice is not None and self.event_choice.has_deferred_skip),
                "unsupported event boundary after deferred reward skip",
            )
            self.event_choice = None
        if self.t in {"replay_pause", "end"} and self.event_choice is not None:
            self.check_completed_event_effects(self.event_choice, self.index)
        if self.t in {"replay_pause", "end"}:
            self.event_effects.settle(self)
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
                and entering_shop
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

    def source_decisions(self):
        if self.t == "deck":
            self.deck.record_snapshot(self.e["cards"], self.seq)
        if self.t == "upgrade":
            self.deck.record_upgrade(self.e, combat="round" in self.state, check=self.check)
        if self.t == "decision":
            self.selection_offers[self.e["decision_id"]] = self.e
            if self.e.get("decision_type") == "card_reward":
                self.reward_offer_history.append(self.e)
        if self.t == "act":
            self.current_coord = None
        if (
            self.combat_finished
            and self.t in ("decision", "resolve", "outcome", "room_exit", "room", "end")
            and self.resources.deferred_gold_reward_sequence != self.seq
        ):
            # Source effects can follow combat_end. Prove their native
            # history before accepting this combat's pending samples.
            # Close before leaving the room: a later restart can replace
            # the next room entry, but must not move this validation boundary.
            commit_completed_combat(self)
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
