from copy import deepcopy

import autospire.replay.evidence.energy as energy_adapter
import autospire.replay.evidence.potion_selection as potion_selection_adapter
import autospire.replay.evidence.potion_use as potion_use_adapter
import autospire.replay.evidence.power_potion as power_potion_adapter
from autospire.game.actions import ActionSpace
from autospire.replay.evidence.source_rewards import equivalent_potion_choices

from .input_choices import choose_input
from .noncombat_inputs import InputCommand


def _legal_potion_choices(run, operation, *, target_ref=None, source=None):
    source = run.e if source is None else source
    space = ActionSpace.from_response(run.state)
    if 'potion_index' in source:
        run.check(type(source['potion_index']) is int and source['potion_index'] >= 0,
                  'invalid recorded potion slot')
    candidates = []
    for potion in run.state['autospire']['potions']:
        if potion['kind'] != 'POTION.' + source['id']:
            continue
        if 'potion_index' in source and potion['index'] != source['potion_index']:
            continue
        tokens = (operation, potion['ref'])
        if target_ref is not None:
            tokens += (target_ref,)
        if tokens in space.commands:
            run.check(type(potion['index']) is int and potion['index'] >= 0,
                      'invalid native potion slot')
            candidates.append(potion)
    run.check(bool(candidates), 'no legal matching potion instance')
    return candidates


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
        self.active_input = None
        self.prompt_parent = None
        self.recorded_selection = None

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

    def prepare_energy_input(self, run):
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
        yield run.index, run.index, InputCommand(
            ("use_potion", proof.potion_ref), energy_neutral=True,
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

    def prepare_explicit_input(self, run, completion_index, *, source_index=None):
        source_index = run.index if source_index is None else source_index
        source = run.logs[source_index]
        if run.recorder_version == 6 and source.get("id") == "ENERGY_POTION":
            run.check(
                run.current_room is not None
                and run.current_room.get("kind") == "combat"
                and all(
                    type(source.get(k)) is int and source[k] == run.current_room.get(k)
                    for k in ("act", "floor")
                ),
                "energy potion start source mismatch",
            )
        target_ref = run.em[source['target_cid']] if 'target_cid' in source else None
        candidates = _legal_potion_choices(run, 'use_potion', target_ref=target_ref, source=source)
        equivalent = equivalent_potion_choices(candidates, 'use_potion')
        if len(candidates) == 1:
            chosen = candidates[0]
        elif equivalent:
            chosen = min(candidates, key=lambda p: p['index'])
        else:
            chosen = choose_input(run, 'use_potion', candidates, key=lambda p: p['index'],
                                  message='ambiguous potion instance')
        prefix = ["use_potion", chosen["ref"]]
        if target_ref is not None:
            prefix.append(target_ref)
        yield source_index, completion_index, InputCommand(
            prefix, energy_neutral=True,
            action_origin=('v6_potion_before_selection' if source_index != run.index
                           else 'equivalent_potion_instance' if equivalent else None),
        )
        if equivalent:
            run.checks['equivalent_potion_use'] += 1
        run.resources.expected_potions[source["id"]] -= 1
        if run.state["decision"] in {"card_select", "bundle_select"}:
            self.prompt_parent = self.active_input
        self.explicit_starts.append(
            {
                "id": source["id"],
                "room_sequence": run.current_room["s"]
                if run.current_room is not None
                else None,
                "act": source.get("act"),
                "floor": source.get("floor"),
            }
        )
        if run.recorder_version == 6 and source.get("id") == "ENERGY_POTION":
            self.energy = {
                "sequence": run.seq,
                "room_sequence": run.current_room["s"],
                "act": source["act"],
                "floor": source["floor"],
            }
        return chosen

    def prepare_discard_input(self, run):
        candidates = [
            p for p in run.state["autospire"]["potions"] if p["kind"] == "POTION." + run.e["id"]
        ]
        before_count = run.resources.expected_potions[run.e["id"]]
        run.check(before_count > 0, "unexpected potion discard")
        if len(candidates) == before_count:
            candidates = _legal_potion_choices(run, 'discard_potion')
            chosen = candidates[0] if len(candidates) == 1 else choose_input(
                run, 'discard_potion', candidates, key=lambda p: p['index'],
                message='ambiguous potion discard',
            )
            yield run.index, run.index, InputCommand(("discard_potion", chosen['ref']))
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

    def prepare_power_input(self, run):
        if (
            run.t == "power"
            and run.creature_enabled
            and run.creature_ledger is not None
            and self.power is None
            and not self.explicit_starts
            and self.recorded_selection is None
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
                completion_index = run.index + len(proof.trace) - 1
                yield completion_index, completion_index, InputCommand(
                    ("use_potion", proof.potion_ref), action_origin="v6_missing_potion_start",
                )
                power_potion_adapter.validate_legacy_power_potion(proof, before_potion, run.state)
                self.power = {
                    "plan": proof,
                    "index": run.index,
                    "room_sequence": run.current_room["s"],
                    "native_end_cursor": len(run.state["replay_evidence"]["creature_events"]),
                    "source_input": self.active_input,
                }

    @property
    def idle(self):
        return (
            self.selection is None
            and self.energy is None
            and self.power is None
            and not self.explicit_starts
            and self.recorded_selection is None
        )

    def inputs_idle(self, run):
        return self.idle and run.effect_potion.pending is None

    def require_input_ready(self, run):
        run.check(self.energy is None, "energy potion input before recorded completion")
        run.check(self.power is None, "power potion input before recorded completion")

    def prepare_selection_input(self, run):
        selections = run.state.get("replay_evidence", {}).get("selections", [])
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
            completion_index = run.index + 2
            yield completion_index, completion_index, InputCommand(
                ("use_potion", potion_plan.potion_ref), energy_neutral=True,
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
                "source_input": self.active_input,
            }
            run.resources.expected_potions[potion_plan.potion_kind.split(".", 1)[1]] -= 1
            run.checks["v6_potion_before_selection"] += 1
        elif run.selection_cursor == len(selections):
            completion_index = potion_selection_adapter.selection_potion_completion(
                run.logs, run.index, recorder_version=run.recorder_version,
                state=run.state, room=run.current_room,
            )
            if completion_index is None:
                return
            source = run.logs[completion_index]
            run.check(not any(key in source for key in ('target', 'target_cid', 'target_ref')),
                      'unsupported recorded selection potion target')
            before = deepcopy(run.state)
            chosen = yield from self.prepare_explicit_input(
                run, completion_index, source_index=completion_index,
            )
            prompt = run.state['autospire'].get('prompt') or {}
            run.check(run.state.get('decision') == 'card_select'
                      and prompt.get('kind') == 'card_select'
                      and prompt.get('source') == chosen['kind'],
                      'recorded selection potion native prompt mismatch')
            self.recorded_selection = {
                'before': before, 'potion': chosen, 'completion_index': completion_index,
            }
            run.checks['v6_potion_before_selection'] += 1

    def complete_recorded_selection(self, run):
        proof = self.recorded_selection
        if proof is None or run.index != proof['completion_index']:
            return
        potion_selection_adapter.validate_recorded_selection_potion(
            proof['before'], run.state, proof['potion'],
        )
        self.recovered_selections.append({
            'source_sequence': self.active_input.source_sequence,
            'completion_sequence': run.seq, 'source_index': self.active_input.source_index,
            'potion_kind': proof['potion']['kind'], 'potion_index': proof['potion']['index'],
            'origin': 'v6_potion_before_selection', 'completed': True,
        })
        self.last_selection_completion = run.index
        self.recorded_selection = None
        run.checks['v6_potion_selection_completed'] += 1

    @property
    def selection_plan(self):
        return self.selection["plan"] if self.selection is not None else None

    @property
    def selection_parent(self):
        return self.selection["source_input"] if self.selection is not None else self.prompt_parent

    def complete_selection_pick(self, run, potion_plan):
        potion_selection_adapter.validate_legacy_potion_selection(
            potion_plan,
            self.selection["before"],
            run.state,
            selected_ref=self.selection["selected_ref"],
        )
        self.selection["selected"] = True
