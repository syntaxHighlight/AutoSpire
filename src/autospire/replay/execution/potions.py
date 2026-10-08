from copy import deepcopy

import autospire.replay.evidence.energy as energy_adapter
import autospire.replay.evidence.potion_selection as potion_selection_adapter
import autospire.replay.evidence.potion_use as potion_use_adapter
import autospire.replay.evidence.power_potion as power_potion_adapter
from autospire.replay.evidence.source_rewards import equivalent_potion_choices

from .event_potion_space import EventPotionSpace


class PotionLifecycle:
    def __init__(self):
        self.selection = None
        self.recovered_selections = []
        self.last_selection_completion = None
        self.energy = None
        self.last_energy_completion = None
        self.recovered_uses = []
        self.explicit_starts = []
        self.power = None
        self.recovered_powers = []
        self.last_power_completion = None

    def apply_power_potion(self, run):
        proof = self.power["plan"]
        run.check(
            run.index == self.power["index"] + len(proof.trace) - 1
            and run.e == proof.trace[-1]
            and run.creature_ledger.cursor == self.power["native_end_cursor"],
            "power potion completion mismatch",
        )
        run.creature_ledger.require_idle()
        run.resources.expected_potions[run.e["id"]] -= 1
        self.recovered_powers.append(
            {
                "source_sequence": proof.trace[0]["s"],
                "completion_sequence": run.seq,
                "potion_kind": proof.potion_kind,
                "potion_ref": proof.potion_ref,
                "potion_index": proof.potion_index,
                "trace": deepcopy(proof.trace),
                "source_index": self.power["index"],
                "origin": "v6_missing_potion_start",
                "completed": True,
            }
        )
        self.power = None
        self.last_power_completion = run.index
        run.checks["v6_native_power_potion_use"] += 1

    def apply_selection_potion(self, run):
        proof = self.selection["plan"]
        run.check(
            run.seq == proof.completion_sequence
            and run.e.get("id") == proof.potion_kind.split(".", 1)[1]
            and self.selection["selected"]
            and run.selection_cursor == self.selection["selection_cursor"] + 1
            and run.generated_cursor == self.selection["generated_cursor"] + 1
            and run.cm.get(proof.source_card_id) == self.selection["selected_ref"],
            "legacy potion selection completion mismatch",
        )
        potion_selection_adapter.validate_legacy_potion_selection(
            proof,
            self.selection["before"],
            run.state,
            selected_ref=self.selection["selected_ref"],
        )
        self.recovered_selections.append({**proof.provenance(), "completed": True})
        self.last_selection_completion = run.index
        self.selection = None
        run.checks["v6_potion_selection_completed"] += 1

    def apply_energy_potion(self, run):
        run.check(
            run.e.get("id") == "ENERGY_POTION"
            and not any(k in run.e for k in ("target", "target_cid", "target_ref")),
            "energy potion start/completion mismatch",
        )
        self.energy = None
        self.last_energy_completion = run.index
        run.checks["paired_energy_potion_completion"] += 1

    def apply_legacy_energy_potion(self, run):
        run.check(
            not self.explicit_starts,
            "unpaired energy potion during explicit potion use",
        )
        proof = potion_use_adapter.plan_legacy_energy_potion(
            run.e,
            recorder_version=run.recorder_version,
            state=run.state,
            room=run.current_room,
            expected_potions=run.resources.expected_potions,
        )
        energy_adapter.validate_energy_translation(
            run.state, run.state, character=run.h["character"], act=proof.act, floor=proof.floor
        )
        before_potion = run.state
        run.inputs.act(
            run,
            ("use_potion", proof.potion_ref),
            energy_neutral=True,
            action_origin="v6_missing_potion_start",
        )
        potion_use_adapter.validate_legacy_energy_potion(
            proof, before_potion, run.state, character=run.h["character"]
        )
        run.resources.expected_potions[run.e["id"]] -= 1
        self.recovered_uses.append(
            {
                "sequence": run.seq,
                "act": proof.act,
                "floor": proof.floor,
                "potion_ref": proof.potion_ref,
                "potion_index": proof.potion_index,
                "energy_before": before_potion["energy"],
                "energy_after": run.state["energy"],
                "native_energy_cursor": len(before_potion["replay_evidence"]["energy_changes"]),
                "origin": "v6_missing_potion_start",
                "completed": True,
            }
        )
        self.last_energy_completion = run.index
        run.checks["v6_native_energy_potion_use"] += 1

    def apply_potion_start(self, run):
        if run.recorder_version == 6 and run.e.get("id") == "ENERGY_POTION":
            run.check(
                run.current_room is not None
                and run.current_room.get("kind") == "combat"
                and all(
                    type(run.e.get(k)) is int and run.e[k] == run.current_room.get(k)
                    for k in ("act", "floor")
                ),
                "energy potion start source mismatch",
            )
        candidates = [
            p for p in run.state["autospire"]["potions"] if p["kind"] == "POTION." + run.e["id"]
        ]
        equivalent = equivalent_potion_choices(candidates, "use_potion")
        run.check(len(candidates) == 1 or equivalent, "ambiguous potion instance")
        chosen = min(candidates, key=lambda p: p["index"]) if equivalent else candidates[0]
        prefix = ["use_potion", chosen["ref"]]
        if "target_cid" in run.e:
            prefix.append(run.em[run.e["target_cid"]])
        run.inputs.act(
            run,
            prefix,
            energy_neutral=True,
            action_origin="equivalent_potion_instance" if equivalent else None,
        )
        if equivalent:
            run.checks["equivalent_potion_use"] += 1
        run.resources.expected_potions[run.e["id"]] -= 1
        if run.recorder_version == 6:
            self.explicit_starts.append(
                {
                    "id": run.e["id"],
                    "room_sequence": run.current_room["s"]
                    if run.current_room is not None
                    else None,
                    "act": run.e.get("act"),
                    "floor": run.e.get("floor"),
                }
            )
        if run.recorder_version == 6 and run.e.get("id") == "ENERGY_POTION":
            self.energy = {
                "sequence": run.seq,
                "room_sequence": run.current_room["s"],
                "act": run.e["act"],
                "floor": run.e["floor"],
            }

    def apply_potion_dropped(self, run):
        candidates = [
            p for p in run.state["autospire"]["potions"] if p["kind"] == "POTION." + run.e["id"]
        ]
        # Native event effects may already have consumed this potion.
        before_count = run.resources.expected_potions[run.e["id"]]
        run.check(before_count > 0, "unexpected potion discard")
        if len(candidates) == before_count:
            run.check(len(candidates) == 1, "ambiguous potion discard")
            potion_space = None
            if run.event_reward_scope() and run.state["decision"] == "reward_screen":
                potion_space = EventPotionSpace.prepare(
                    run.event_choice,
                    candidates[0],
                    state=run.state,
                    event=run.e,
                    sequence=run.seq,
                    logs=run.logs,
                    index=run.index,
                    expected_potions=run.resources.expected_potions,
                    check=run.check,
                )
            run.inputs.act(
                run,
                ("discard_potion", candidates[0]["ref"]),
                event_reward_continuation=potion_space is not None,
            )
            if potion_space is not None:
                run.check(
                    run.event_reward_scope() and run.state["decision"] == "reward_screen",
                    "event potion space changed room phase",
                )
                proof = potion_space.after_discard(run.state, run.check)
                run.event_choice.rewards.pending_potion_space = proof
                run.recovered_event_potion_spaces.append(proof)
                run.checks["v6_event_potion_space"] += 1
        else:
            run.check(len(candidates) == before_count - 1, "potion removal effect mismatch")
            run.checks["potion_removal_effect"] += 1
        run.resources.expected_potions[run.e["id"]] -= 1

    def guard_source(self, run):
        if self.power is not None:
            offset = run.index - self.power["index"]
            trace = self.power["plan"].trace
            run.check(
                run.current_room is not None
                and run.current_room["s"] == self.power["room_sequence"]
                and 0 <= offset < len(trace)
                and run.e == trace[offset],
                "power potion crossed recorded completion trace",
            )
        if (
            run.t == "potion_used"
            and self.recovered_powers
            and self.last_power_completion == run.index - 1
            and run.e.get("id") == self.recovered_powers[-1]["potion_kind"].split(".", 1)[1]
        ):
            run.check(False, "duplicate power potion completion")
        if run.t == "potion_used" and run.current_room is not None:
            matching_start = next(
                (
                    start
                    for start in self.explicit_starts
                    if run.e.get("id") == start["id"]
                    and run.current_room["s"] == start["room_sequence"]
                    and all(run.e.get(k) == start[k] for k in ("act", "floor"))
                ),
                None,
            )
            if matching_start is not None:
                self.explicit_starts.remove(matching_start)
        if self.energy is not None:
            run.check(
                run.current_room is not None
                and run.current_room["s"] == self.energy["room_sequence"]
                and all(run.e.get(k) == self.energy[k] for k in ("act", "floor"))
                and run.t
                not in {
                    "room",
                    "room_exit",
                    "combat_start",
                    "combat_end",
                    "turn",
                    "end_turn",
                    "replay_resume",
                    "replay_pause",
                    "header",
                    "act",
                    "end",
                    "decision",
                    "potion_start",
                },
                "energy potion crossed recorded completion boundary",
            )
        if (
            run.recorder_version == 6
            and run.t == "potion_used"
            and run.e.get("id") == "ENERGY_POTION"
            and self.last_energy_completion == run.index - 1
        ):
            run.check(False, "duplicate energy potion completion")
        if (
            run.t == "potion_used"
            and self.recovered_selections
            and self.last_selection_completion == run.index - 1
            and run.e.get("id") == self.recovered_selections[-1]["potion_kind"].split(".", 1)[1]
        ):
            run.check(False, "duplicate legacy potion completion")
        if self.selection is not None:
            proof = self.selection["plan"]
            run.check(
                run.current_room is not None
                and run.current_room["s"] == proof.room_sequence
                and all(run.e.get(k) == getattr(proof, k) for k in ("act", "floor"))
                and (run.seq, run.t)
                in {
                    (proof.generate_sequence, "generate"),
                    (proof.completion_sequence, "potion_used"),
                },
                "legacy potion selection crossed completion boundary",
            )

    def start_power(self, run):
        if (
            run.t == "power"
            and self.power is None
            and not self.explicit_starts
            and self.energy is None
            and self.selection is None
            and run.creature_ledger.opening_bound
            and run.creature_ledger.cursor == len(run.creature_ledger.rows)
            and run.passive_turn.command_ready(run)
        ):
            proof = power_potion_adapter.plan_legacy_power_potion(
                run.logs,
                run.index,
                recorder_version=run.recorder_version,
                character=run.h["character"],
                state=run.state,
                room=run.current_room,
                expected_potions=run.resources.expected_potions,
            )
            if proof is not None:
                before_potion = run.state
                run.inputs.act(
                    run,
                    ("use_potion", proof.potion_ref),
                    action_origin="v6_missing_potion_start",
                )
                power_potion_adapter.validate_legacy_power_potion(proof, before_potion, run.state)
                self.power = {
                    "plan": proof,
                    "index": run.index,
                    "room_sequence": run.current_room["s"],
                    "native_end_cursor": len(run.state["replay_evidence"]["creature_events"]),
                }

    @property
    def idle(self):
        return (
            self.selection is None
            and self.energy is None
            and self.power is None
            and not self.explicit_starts
        )

    def inputs_idle(self, run):
        return self.idle and run.effect_potion.pending is None

    def require_input_ready(self, run):
        run.check(self.energy is None, "energy potion input before recorded completion")
        run.check(self.power is None, "power potion input before recorded completion")

    def prepare_selection(self, run, selections):
        potion_plan = None
        if run.selection_cursor == len(selections):
            potion_plan = potion_selection_adapter.plan_legacy_potion_selection(
                run.logs,
                run.index,
                recorder_version=run.recorder_version,
                state=run.state,
                room=run.current_room,
                expected_potions=run.resources.expected_potions,
                known_card_ids=set(run.cm) | set(run.deck.bindings) | set(run.deck.retired),
            )
        if potion_plan is not None:
            before_potion = run.state
            run.inputs.act(
                run,
                ("use_potion", potion_plan.potion_ref),
                energy_neutral=True,
                action_origin="v6_potion_before_selection",
            )
            selected_ref = potion_selection_adapter.validate_legacy_potion_prompt(
                potion_plan,
                before_potion,
                run.state,
            )
            self.selection = {
                "plan": potion_plan,
                "before": before_potion,
                "selected_ref": selected_ref,
                "selection_cursor": run.selection_cursor,
                "generated_cursor": run.generated_cursor,
                "selected": False,
            }
            run.resources.expected_potions[potion_plan.potion_kind.split(".", 1)[1]] -= 1
            run.checks["v6_potion_before_selection"] += 1
        return potion_plan

    def complete_selection_pick(self, run, potion_plan):
        potion_selection_adapter.validate_legacy_potion_selection(
            potion_plan,
            self.selection["before"],
            run.state,
            selected_ref=self.selection["selected_ref"],
        )
        self.selection["selected"] = True
