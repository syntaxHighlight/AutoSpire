"""Navigation rules within one replay execution attempt."""

from decimal import Decimal

from autospire.game.actions import ActionSpace
from autospire.replay.evidence.player_healing import prove_player_heal

from .noncombat_inputs import InputCommand


class RestNavigationExecution:
    def start_rest_option(self, option, *, legacy=False, selection_count=None):
        legal = ActionSpace.from_response(self.state).commands
        choices = [
            c
            for c in self.state["autospire"].get("choices", [])
            if c["kind"].lower() == option
            and c["enabled"]
            and ("choose_option", c["ref"]) in legal
            and (not legacy or c["context"] == "rest_site")
            and (
                option != "cook"
                or (c["enabled"] and Decimal(c["stats"].get("cards", "0")) == selection_count)
            )
        ]
        self.check(
            len(choices) == 1,
            {
                "smith": "missing smith action for deck selection",
                "cook": "missing rest removal action",
                "heal": "missing rest action before healing effects",
            }.get(option, f"missing native rest option {option}"),
        )
        yield InputCommand(
            ("choose_option", choices[0]["ref"]),
            action_origin=(
                f"v6_rest_{option}_before_" + ("pick" if option == "smith" else "effect")
                if legacy
                else None
            ),
        )
        self.started_rest = option

    def rest_completion(self, index, *, legacy=False):
        if legacy:
            self.check(
                self.current_room is not None
                and self.current_room.get("kind") == "restsite"
                and all(
                    self.e.get(k) == self.current_room.get(k) and self.e.get(k) is not None
                    for k in ("act", "floor")
                ),
                "unbound legacy rest selection",
            )
        completion_index = self.noncombat_inputs.rest_ends.get(index)
        if completion_index is None:
            if legacy:
                raise ValueError("missing same-room legacy rest completion")
            return None, []
        completion = self.logs[completion_index]
        effects = self.logs[index + 1 : completion_index]
        if legacy:
            for following in [*effects, completion]:
                self.check(
                    all(following.get(k) == self.current_room[k] for k in ("act", "floor")),
                    "legacy rest effect location mismatch",
                )
            self.check(not completion.get("mimicked"), "mimicked legacy rest selection")
            self.check(
                all(following["t"] in {"pick", "upgrade", "hp"} for following in effects),
                "unsupported legacy rest effect trace",
            )
        return completion, effects

    def rest_resources(self):
        return {
            "player": {k: self.state["player"][k] for k in ("hp", "max_hp", "gold")},
            "deck": self.cards("deck"),
            "relics": self.state["autospire"]["relics"],
            "potions": self.state["autospire"]["potions"],
            "choices": [
                {k: v for k, v in c.items() if k != "ref"}
                for c in self.state["autospire"]["choices"]
            ],
        }

    def start_legacy_rest_selection(self):
        completion, effects = self.rest_completion(self.index, legacy=True)
        self.check(
            "selections" in self.state.get("replay_evidence", {}),
            "missing native rest selection evidence",
        )
        self.check(self.e.get("decision_type") is None, "unsupported legacy rest selector")
        self.check(self.e["n_picked"] == len(self.e["cards"]), "legacy rest pick count mismatch")
        choices = [c for c in self.state["autospire"]["choices"] if c.get("enabled")]
        smith = [c for c in choices if c["kind"] == "SMITH" and c["context"] == "rest_site"]
        self.check(len(smith) == 1, "missing native smith action for legacy pick")
        cancel = self.e["n_picked"] == 0
        if cancel:
            self.check(
                {c["kind"] for c in choices} == {"HEAL", "SMITH"}
                and completion["option"] in {"smith", "heal"},
                "ambiguous cancelled legacy rest selection",
            )
        else:
            self.check(
                completion["option"] == "smith"
                and self.e["n_picked"] == Decimal(smith[0]["stats"]["count"])
                and len(effects) == self.e["n_picked"]
                and all(
                    effect["t"] == "upgrade"
                    and effect.get("c") == picked["c"]
                    and effect.get("id") == picked["id"]
                    for effect, picked in zip(effects, self.e["cards"])
                ),
                "legacy smith upgrade trace mismatch",
            )
        before_resources = self.rest_resources()
        before_evidence = self.state["replay_evidence"]
        yield from self.start_rest_option("smith", legacy=True)
        space = ActionSpace.from_response(self.state)
        self.check(
            self.state["decision"] == "card_select" and space.selection is not None,
            "native smith did not open selection",
        )
        if cancel:
            self.check(space.selection.cancelable, "native smith selection cannot cancel")
        return completion, effects, before_resources, before_evidence

    def complete_legacy_rest_selection(self, context, selected):
        completion, effects, before_resources, before_evidence = context
        self.check(
            "selections" in self.state.get("replay_evidence", {}),
            "missing native rest selection evidence",
        )
        cancel = self.e["n_picked"] == 0
        if cancel:
            self.check(
                self.state["replay_evidence"]
                == {**before_evidence, "selections": before_evidence["selections"] + [[]]},
                "cancelled legacy rest changed native history",
            )
            self.check(
                self.state["decision"] == "rest_site" and self.rest_resources() == before_resources,
                "cancelled legacy rest changed native state",
            )
            self.checks["v6_rest_cancelled_selection"] += 1
        else:
            self.check(
                all(
                    any(
                        card["ref"] == before["ref"]
                        and card["kind"] == before["kind"]
                        and card["upgrade"] == before["upgrade"] + 1
                        for card in self.cards("deck")
                    )
                    for _, before in selected
                ),
                "native legacy smith upgrade mismatch",
            )
            self.started_rest = "smith"
            self.inferred_rest = {
                "room_sequence": self.current_room["s"],
                "completion_sequence": completion["s"],
            }
            self.checks["v6_rest_smith_selection"] += 1
        self.normalized_rest.append(
            {
                "sequence": self.seq,
                "room_sequence": self.current_room["s"],
                "completion_sequence": completion["s"],
                "option": "smith",
                "cancelled": cancel,
                "origin": "v6_native_smith_before_unoffered_pick",
                "upgrade_sequences": [effect["s"] for effect in effects if effect["t"] == "upgrade"]
                if not cancel
                else [],
            }
        )

    def source_rest(self):
        if (
            self.recorder_version == 6
            and self.t == "hp"
            and self.e.get("src") == "heal"
            and self.started_rest == "heal"
            and self.noncombat_inputs.legacy_heal_before is not None
            and self.current_room is not None
            and self.current_room.get("kind") == "restsite"
        ):
            completion, effects = self.rest_completion(self.index, legacy=True)
            self.check(
                completion["option"] == "heal" and not effects, "legacy rest heal trace mismatch"
            )
            before_frame = self.noncombat_inputs.legacy_heal_before
            self.noncombat_inputs.legacy_heal_before = None
            before_heal_max = before_frame["player"]["max_hp"]
            heal = prove_player_heal(
                before_frame,
                self.state,
                self.e,
                player_kind="CHARACTER." + self.h["character"],
                maximum=before_heal_max,
            )
            self.check(
                heal.get("room_type") == "RestSite" and heal.get("round") is None,
                "native legacy rest healing location mismatch",
            )
            heal_provenance = {
                "source_hp": self.e["hp"],
                "source_delta": self.e["d"],
                "hp_before": heal["before"],
                "max_hp_before": heal["max_hp"],
                "native_hp": heal["after"],
                "native_delta": heal["after"] - heal["before"],
                "native_hp_cursor": heal["write_cursor"],
                "native_heal_cursor": heal["cursor"],
                "native_heal_amount": heal["requested"],
                "heal_amount_rounding": "truncate_toward_zero",
                "heal_proposal_basis": "native_heal_request_and_owned_setter",
            }
            self.e = {**self.e, "hp": heal["after"]}
            self.started_rest = "heal"
            self.inferred_rest = {
                "room_sequence": self.current_room["s"],
                "completion_sequence": completion["s"],
            }
            self.normalized_rest.append(
                {
                    "sequence": self.seq,
                    "room_sequence": self.current_room["s"],
                    "completion_sequence": completion["s"],
                    "option": "heal",
                    "origin": "v6_native_heal_before_recorded_effect",
                    **heal_provenance,
                }
            )
            self.checks["v6_rest_heal_before_effect"] += 1
        if self.t == "replay_pause":
            self.check_v6_history()
            self.inputs.checkpoint(self)
            self.check(not self.resources.unresolved_turn_energy, "unresolved reload energy")
            if "round" in self.state:
                self.check(self.hand_matches(), "reload hand mismatch")
            self.result = {
                "success": False,
                "error": "validated reload boundary",
                "last_sequence": self.seq,
            }
            return False
