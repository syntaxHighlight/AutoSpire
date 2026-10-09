"""Navigation rules within one replay execution attempt."""

import collections

from autospire.game.actions import ActionSpace

from .completed_event_navigation import CompletedEventNavigation
from .event_rewards import EventRewardWindow
from .event_stage import EventChoiceStage
from .input_choices import choose_input
from .noncombat_inputs import InputCommand, candidate_key


class EventNavigationExecution:
    def check_completed_event_effects(self, choice, index, *, defer=False):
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
                self.check(cursor == len(evidence[name]), "unmatched native event history: " + name)
        self.check(not self.resources.unresolved_turn_energy, "unresolved completed event energy")
        resource_errors = []

        def resource_check(ok, message):
            if not ok:
                resource_errors.append(message)

        self.inputs.checkpoint(self, resource_check=resource_check if defer else None)
        (resource_check if defer else self.check)(
            collections.Counter(
                p["kind"].split(".", 1)[1] for p in self.state["autospire"]["potions"]
            )
            == self.resources.expected_potions,
            "completed event potion mismatch",
        )
        self.event_effects.capture(
            choice, self.logs, index, self.state, self.cards("deck"), self.seq, resource_errors,
        )
        if not defer:
            self.event_effects.settle(self)
        self.noncombat_inputs.complete_event(self, choice.source_index)

    def event_reward_scope(self):
        return self.event_choice is not None and self.event_choice.in_reward_scope(
            self.recorder_version, self.current_room, self.e
        )

    def bind_event_card_reward(self, offer, reward_ref=None):
        if not self.event_reward_scope():
            return False
        return self.event_choice.rewards.bind_card(
            self.event_choice,
            offer,
            reward_ref,
            event=self.e,
            sequence=self.seq,
            deck_identity=self.deck.bindings,
            retired=self.deck.retired,
            check=self.check,
        )

    def record_event_card_reward(self, card_ref):
        if self.event_reward_scope():
            self.event_choice.rewards.record_card(
                self.event_choice,
                card_ref,
                event=self.e,
                index=self.index,
                logs=self.logs,
                state=self.state,
                deck=self.cards("deck"),
                check=self.check,
            )

    def record_event_reward_skip(self, offer):
        self.check(self.event_reward_scope(), "unbound event reward skip")
        self.event_choice.rewards.skip_card(
            self.event_choice,
            offer,
            sequence=self.seq,
            state=self.state,
            check=self.check,
        )

    def input_outcome(self):
        if self.e["decision_type"] == "event":
            self.check(
                self.e["option_id"]
                not in {
                    "CRYSTAL_SPHERE.pages.INITIAL.options.UNCOVER_FUTURE",
                    "CRYSTAL_SPHERE.pages.INITIAL.options.PAYMENT_PLAN",
                },
                "missing crystal sphere cell/tool input trace",
            )
            offer = self.selection_offers.get(self.e.get("decision_id"), {})
            if self.completed_event_navigation is not None:
                repeated = self.completed_event_navigation.repeat(
                    recorder_version=self.recorder_version,
                    room=self.current_room,
                    event=self.e,
                    index=self.index,
                    logs=self.logs,
                    state=self.state,
                    history=self.inputs.history,
                )
                if repeated is not None:
                    self.normalized_navigation.append(repeated)
                    self.checks["v6_repeated_event_navigation"] += 1
                    return True
            if (
                self.recorder_version == 6
                and self.e.get("option_id") == "PROCEED"
                and self.state["decision"]
                in (
                    {"reward_screen", "map_select"} if self.event_reward_scope() else {"map_select"}
                )
                and self.current_room is not None
                and self.event_choice is not None
                and self.current_room.get("id")
                == offer.get("event_id")
                == self.event_choice.event_id
                and self.current_room["s"] == self.event_choice.room_sequence
                and offer.get("decision_type") == "event"
                and offer.get("options") == []
                and offer.get("n_presented") == offer.get("n_selectable") == 0
                and self.e.get("decision_id") is not None
                and all(
                    self.e.get(k)
                    == offer.get(k)
                    == self.current_room.get(k)
                    == getattr(self.event_choice, k)
                    and self.e.get(k) is not None
                    for k in ("act", "floor")
                )
                and (
                    self.logs[self.index - 1] is offer
                    or (
                        self.normalized_navigation
                        and self.normalized_navigation[-1]["sequence"]
                        == self.logs[self.index - 1]["s"]
                        and self.normalized_navigation[-1]["decision_id"] == self.e["decision_id"]
                        and self.normalized_navigation[-1]["origin"]
                        == "v6_completed_event_navigation"
                    )
                )
            ):
                self.check_completed_event_effects(self.event_choice, self.index)
                reward_navigation = self.event_reward_scope()
                reward_evidence = {}
                if reward_navigation:
                    reward_evidence = self.event_choice.rewards.navigation_evidence(
                        self.event_choice,
                        self.state,
                        self.recovered_event_potion_spaces,
                        self.check,
                    )
                    if self.state["decision"] == "reward_screen":
                        yield InputCommand(
                            ("leave_rewards",),
                            mechanical=True,
                            action_origin="v6_event_reward_navigation",
                            event_reward_continuation=True,
                        )
                        self.check(
                            self.state["decision"] == "map_select"
                            and not self.state["autospire"].get("rewards"),
                            "native event reward navigation incomplete",
                        )
                        self.check_completed_event_effects(self.event_choice, self.index)
                self.normalized_navigation.append(
                    {
                        "sequence": self.seq,
                        "decision_id": self.e["decision_id"],
                        "event_id": self.event_choice.event_id,
                        "recorder_version": 6,
                        "origin": "v6_completed_event_reward_navigation"
                        if reward_navigation
                        else "v6_completed_event_navigation",
                        "choice_sequence": self.event_choice.sequence,
                        "choice_decision_id": self.event_choice.decision_id,
                        "room_sequence": self.event_choice.room_sequence,
                        "native_context": self.event_choice.native_context,
                        "completed_action_sequence": self.inputs.history[-1]["sequence"],
                        **reward_evidence,
                    }
                )
                self.checks["v6_event_navigation_normalized"] += 1
                if reward_navigation:
                    self.checks["v6_event_reward_navigation_normalized"] += 1
                    self.completed_event_navigation = CompletedEventNavigation.capture(
                        self.current_room,
                        self.e,
                        self.index,
                        self.inputs.history,
                        self.state,
                        self.normalized_navigation[-1],
                    )
                    self.event_choice = None
                    self.neow_choice = None
                return True
            if (
                self.recorder_version == 6
                and self.e.get("option_id") == "PROCEED"
                and self.state["decision"] == "map_select"
                and self.current_room is not None
                and self.current_room.get("id") == "NEOW"
                and offer.get("event_id") == "NEOW"
                and offer.get("decision_type") == "event"
                and offer.get("options") == []
                and offer.get("n_presented") == offer.get("n_selectable") == 0
                and self.e.get("decision_id") is not None
                and self.neow_choice is not None
                and self.neow_choice.get("recorded_relic_sequence") is not None
                and all(
                    self.e.get(k) == offer.get(k) == self.current_room.get(k)
                    for k in ("act", "floor")
                )
                and all(self.e.get(k) is not None for k in ("act", "floor"))
                and any(
                    r["kind"] == "RELIC." + self.neow_choice["grants_relic"]
                    for r in self.state["autospire"].get("relics", [])
                )
                and (
                    self.logs[self.index - 1] is offer
                    or (
                        self.normalized_navigation
                        and self.normalized_navigation[-1]["sequence"]
                        == self.logs[self.index - 1]["s"]
                        and self.normalized_navigation[-1]["decision_id"] == self.e["decision_id"]
                    )
                )
            ):
                self.inputs.checkpoint(self)
                self.normalized_navigation.append(
                    {
                        "sequence": self.seq,
                        "decision_id": self.e["decision_id"],
                        "event_id": "NEOW",
                        "recorder_version": 6,
                        "origin": "v6_completed_neow_navigation",
                        "choice_sequence": self.neow_choice["sequence"],
                        "relic_sequence": self.neow_choice["recorded_relic_sequence"],
                    }
                )
                self.checks["v6_neow_navigation_normalized"] += 1
                return True
            if self.state["decision"] == "reward_screen" and (
                self.e["option_id"].startswith("THE_ARCHITECT.")
                or self.seq in self.architect_proceeds
            ):
                # The recorder omits the reward-screen proceed input.
                # Let the native final-boss transition choose the event;
                # the recorded option must still match below.
                yield InputCommand(("leave_rewards",), mechanical=True)
                self.checks["inferred_architect_proceed"] += 1
                if self.seq in self.architect_proceeds:
                    choices = self.state["autospire"].get("choices", [])
                    self.check(
                        self.state["decision"] == "event_choice"
                        and len(choices) == 1
                        and choices[0]["kind"] == "PROCEED"
                        and choices[0]["enabled"]
                        and choices[0].get("context", "").startswith("EVENT.THE_ARCHITECT:"),
                        "native Architect proceed missing",
                    )
                    self.checks["inferred_architect_direct_proceed"] += 1
            opts = [
                c
                for c in self.state["autospire"].get("choices", [])
                if c["kind"] == self.e["option_id"]
            ]
            if not opts and self.seq in self.architect_dialogues:
                choices = self.state["autospire"].get("choices", [])
                if (
                    self.state["decision"] == "event_choice"
                    and len(choices) == 1
                    and choices[0]["kind"] == "PROCEED"
                    and choices[0]["enabled"]
                    and choices[0].get("context", "").startswith("EVENT.THE_ARCHITECT:")
                ):
                    # Keep the native PROCEED pending until its recorded
                    # input. No synthetic command or training sample.
                    self.normalized_dialogue_sequences.append(self.seq)
                    self.checks["architect_dialogue_normalized"] += 1
                    return True
            self.check(bool(opts), "event option mismatch")
            if len(opts) > 1:
                duplicate_offer = self.selection_offers.get(self.e.get("decision_id"))
                choices = self.state["autospire"].get("choices", [])
                if duplicate_offer is not None:
                    self.check(
                        duplicate_offer.get("decision_type") == "event"
                        and len(duplicate_offer["options"]) == len(choices),
                        "event offer mismatch",
                    )
                    for option, choice in zip(duplicate_offer["options"], choices):
                        self.check(
                            option["option_index"] == choice["index"]
                            and option["option_id"] == choice["kind"]
                            and option["selectable"] == choice["enabled"],
                            "event offer mismatch",
                        )
            native = self.state["autospire"].get("choices", [])
            legal = ActionSpace.from_response(self.state).commands
            opts = [
                choice
                for choice in opts
                if choice.get("enabled") is True
                and ("choose_option", choice["ref"]) in legal
                and ("option_index" not in self.e or choice["index"] == self.e["option_index"])
            ]
            native_choice = choose_input(
                self,
                "choose_option",
                opts,
                key=lambda item: candidate_key(item, native, "kind", "context", "enabled"),
                message="event option mismatch",
                slot="event",
            )
            native_phase = self.state["decision"]
            if self.event_choice is not None and native_phase == "event_choice":
                # Freeze this page before the next choice changes native state.
                # Event exit validates all pages together against these snapshots.
                self.check_completed_event_effects(self.event_choice, self.index, defer=True)
            prior_event_relics = collections.Counter(
                r["kind"].split(".", 1)[1] for r in self.state["autospire"]["relics"]
            )
            yield InputCommand(("choose_option", native_choice["ref"]))
            offered = [
                o
                for o in offer.get("options", [])
                if o.get("option_id") == self.e["option_id"] and o.get("selectable") is True
            ]
            if (
                self.recorder_version == 6
                and native_phase == "event_choice"
                and self.current_room is not None
                and (
                    self.current_room.get("id") != "NEOW"
                    or self.state["decision"] in {"reward_screen", "card_reward"}
                )
                and self.current_room.get("kind") == "event"
                and self.state["decision"]
                in {"map_select", "card_select", "event_choice", "reward_screen", "card_reward"}
                and self.current_room.get("id") == offer.get("event_id")
                and offer.get("decision_type") == "event"
                and len(offered) == 1
                and native_choice.get("enabled") is True
                and native_choice.get("context", "").startswith("EVENT." + offer["event_id"] + ":")
                and self.e.get("decision_id") is not None
                and all(
                    self.e.get(k) == offer.get(k) == self.current_room.get(k)
                    and self.e.get(k) is not None
                    for k in ("act", "floor")
                )
            ):
                self.event_choice = EventChoiceStage(
                    sequence=self.seq,
                    decision_id=self.e["decision_id"],
                    event_id=offer["event_id"],
                    source_index=self.index,
                    room_sequence=self.current_room["s"],
                    native_context=native_choice["context"],
                    prior_relics=prior_event_relics,
                    act=self.e["act"],
                    floor=self.e["floor"],
                    rewards=EventRewardWindow.capture(self.state, self.cards("offer"))
                    if self.state["decision"] in {"reward_screen", "card_reward"}
                    else None,
                )
            if (
                self.recorder_version == 6
                and self.current_room is not None
                and self.current_room.get("id") == offer.get("event_id") == "NEOW"
                and self.e["option_id"].startswith("NEOW.pages.INITIAL.options.")
                and len(offered) == 1
                and offered[0].get("grants_relic") == self.e["option_id"].rsplit(".", 1)[-1]
                and self.e.get("decision_id") is not None
            ):
                self.neow_choice = {
                    "sequence": self.seq,
                    "decision_id": self.e["decision_id"],
                    "grants_relic": offered[0]["grants_relic"],
                }
        elif self.e["decision_type"] == "map_node":
            yield from self.noncombat_inputs.leave_to_map(self)
            yield from self.map_input(self.e["option_id"])
