from copy import deepcopy

import autospire.replay.evidence.blocked_auto as blocked_auto_adapter
import autospire.replay.evidence.effect_potion as effect_potion_adapter
import autospire.replay.evidence.energy as energy_adapter
import autospire.replay.evidence.potion_marker as potion_marker_adapter

from .noncombat_inputs import InputCommand


class EffectPotionLifecycle:
    def __init__(self):
        self.pending = None
        self.source_to_finalize = None
        self.recovered = []
        self.last_completion = None
        self.source_to_finalize_index = -1

    def live_cursors(self, run, *, local=True):
        cursors = {
            "creature_cursor": run.creature_ledger.cursor,
            "play_cursor": run.played_cursor,
            "draw_cursor": run.drawn_cursor,
            "generated_cursor": run.generated_cursor,
            "departure_cursor": run.departure_cursor,
            "flush_cursor": run.flush_cursor,
            "selection_cursor": run.selection_cursor,
            "gold_cursor": run.resources.gold_ledger.cursor
            if run.resources.gold_ledger is not None
            else 0,
        }
        if run.turn_end_cards.available:
            cursors["turn_end_card_cursor"] = (
                run.turn_end_cards.timeline.cursor if run.turn_end_cards.timeline is not None else 0
            )
        if run.blocked_auto.available:
            cursors["blocked_auto_cursor"] = (
                run.blocked_auto.timeline.cursor if run.blocked_auto.timeline is not None else 0
            )
        if local:
            proof = self.pending
            cursors.update(
                hp_cursor=run.passive_hp.pending["cursor"]
                if run.passive_hp.pending is not None
                else proof["hp_cursor"],
                player_damage_cursor=proof["damage_cursor"],
                energy_cursor=proof["energy_cursor"],
            )
        return cursors

    def guard_history(self, run):
        if self.pending is None:
            return
        proof = self.pending
        evidence = run.state.get("replay_evidence", {})
        run.check(
            run.current_room is not None
            and run.current_room["s"] == proof["window"].plan.room_sequence
            and run.creature_ledger is not None
            and run.creature_ledger.combat_ref == proof["window"].plan.domain[1]
            and all(
                blocked_auto_adapter._same(evidence.get(key), value)
                for key, value in proof["evidence"].items()
            ),
            "effect potion native history changed",
        )

    def complete(self, run):
        proof = self.pending
        if proof is None:
            return
        proof["window"].require_drained()
        run.passive_hp.require_idle(run)
        plan = proof["window"].plan
        self.recovered.append(
            {
                "source_sequence": plan.trace[0]["s"],
                "completion_sequence": plan.trace[-1]["s"],
                "source_index": plan.source_index,
                "completion_index": plan.completion_index,
                "potion_kind": plan.potion_kind,
                "potion_ref": plan.potion_ref,
                "potion_index": plan.potion_index,
                "trace": deepcopy(plan.trace),
                "marker_cursors": proof["window"].marker_cursors,
                "end_cursors": proof["window"].end_cursors,
                "origin": "v6_missing_potion_start",
                "completed": True,
                "energy_input": (
                    proof["window"].energy_input.provenance()
                    if proof["window"].energy_input is not None
                    else None
                ),
            }
        )
        source_input = proof["source_input"]
        run.input_order.finish_effects(
            source_input, at_index=run.index,
            before_source=self.source_to_finalize_index < run.index,
        )
        self.pending = None
        run.checks["v6_effect_potion_completed"] += 1

    def finalize_source(self, run):
        if self.source_to_finalize is None:
            return
        run.check(self.pending is not None, "effect potion source consumer lost")
        self.guard_history(run)
        event, event_index = self.source_to_finalize
        window = self.pending["window"]
        window.consume_source(event, event_index, self.live_cursors(run))
        self.source_to_finalize_index = event_index
        self.source_to_finalize = None
        if (
            window.used
            and window.cursors == window.end_cursors
            and (run.passive_hp.pending is None or run.passive_hp.pending["callback"] is None)
        ):
            self.complete(run)

    def prepare_input(self, run):
        if (
            run.creature_enabled
            and run.creature_ledger is not None
            and run.t in {"hit", "power", "draw", "shuffle"}
            and run.potions.inputs_idle(run)
            and run.preplay.pending is None
            and run.passive_hp.pending is None
            and run.creature_ledger.opening_bound
            and run.creature_ledger.cursor == len(run.creature_ledger.rows)
            and type(run.state.get("replay_evidence", {}).get("potion_use_history_version")) is int
            and run.state["replay_evidence"]["potion_use_history_version"] in (1, 2, 3)
            and run.passive_turn.command_ready(run)
        ):
            plan = effect_potion_adapter.plan_legacy_effect_potion(
                run.logs,
                run.index,
                recorder_version=run.recorder_version,
                state=run.state,
                room=run.current_room,
                expected_potions=run.resources.expected_potions,
                bindings=run.em,
            )
            if plan is not None:
                run.check(
                    all(
                        event["t"] in {"hit", "power", "draw", "play_blocked", "discard", "shuffle"}
                        for event in plan.trace[:-1]
                    ),
                    "effect potion unsupported source prefix stream",
                )
                before_effect, before_ledger = run.state, deepcopy(run.creature_ledger)
                old = before_effect["replay_evidence"]
                run.check(
                    old.get("pending_energy_sets") == [], "effect potion pending native energy set"
                )
                if "energy_history_version" in old:
                    energy_adapter.require_energy_idle(before_effect)
                live = self.live_cursors(run, local=False)
                run.check(
                    all(
                        isinstance(old.get(history), list) and live[key] == len(old[history])
                        for key, history in run.passive_turn.native_cursor_histories(
                            run, old
                        ).items()
                        if key in live
                    ),
                    "effect potion prior histories not consumed",
                )
                # The source completion authorizes this one actual input.
                yield plan.completion_index, plan.completion_index, InputCommand(
                    plan.command, action_origin="v6_missing_potion_start",
                )
                new = run.state["replay_evidence"]
                run.check(
                    new.get("pending_energy_sets") == []
                    and all(
                        blocked_auto_adapter._same(new.get(history), old.get(history))
                        for history in ("gold_changes", "player_damage_received")
                    )
                    and (
                        plan.potion_kind == "POTION.CURE_ALL"
                        or blocked_auto_adapter._same(
                            new.get("energy_changes"), old.get("energy_changes")
                        )
                    )
                    and run.state["player"]["gold"] == before_effect["player"]["gold"]
                    and (
                        plan.potion_kind == "POTION.CURE_ALL"
                        or run.state.get("energy") == before_effect.get("energy")
                    )
                    and run.state["player"]["max_hp"] == before_effect["player"]["max_hp"],
                    "effect potion changed unsupported native resource",
                )
                window = effect_potion_adapter.EffectPotionWindow(
                    plan, before_effect, run.state, before_ledger, live
                )
                if window.energy_input is not None:
                    if run.resources.expected_energy is not None:
                        run.check(
                            type(run.resources.expected_energy) is int
                            and run.resources.expected_energy == before_effect["energy"],
                            "CureAll prior source energy mismatch",
                        )
                        run.resources.expected_energy += window.energy_input.requested
                    run.checks["native_input_proved_potion_energy"] += 1
                run.check(run.passive_hp.pending is None, "effect potion overlapping HP window")
                if new["player_hp_changes"] != old["player_hp_changes"]:
                    run.passive_hp.capture(run, before_effect, run.state)
                frozen_keys = (
                    *run.passive_turn.native_cursor_histories(run, old).values(),
                    "potion_uses",
                    "potion_use_history_version",
                    "potion_use_owner_ref",
                    "potion_use_player_ref",
                    "potion_use_run_ref",
                    "creature_history_version",
                    "creature_combat_ref",
                    "energy_player_ref",
                    "pending_energy_sets",
                    *blocked_auto_adapter.FIELDS,
                )
                self.pending = {
                    "window": window,
                    "source_input": run.potions.active_input,
                    "evidence": deepcopy({key: new.get(key) for key in frozen_keys}),
                    "hp_cursor": len(old["player_hp_changes"]),
                    "damage_cursor": len(old["player_damage_received"]),
                    "energy_cursor": (
                        window.energy_input.end_cursor
                        if window.energy_input is not None
                        else len(old["energy_changes"])
                    ),
                }
                self.source_to_finalize = (deepcopy(run.e), run.index)
                run.checks["v6_effect_potion_submitted"] += 1

    def require_idle(self, run):
        if self.pending is not None:
            self.guard_history(run)
            self.complete(run)

    def guard_source(self, run):
        if self.pending is not None:
            self.guard_history(run)
            window = self.pending["window"]
            if not window.used:
                offset = run.index - window.plan.source_index
                run.check(
                    0 <= offset < len(window.plan.trace)
                    and blocked_auto_adapter._same(run.e, window.plan.trace[offset]),
                    "effect potion crossed source completion trace",
                )
            else:
                run.check(
                    run.t
                    in {
                        "hit",
                        "power",
                        "move",
                        "spawn",
                        "hp",
                        "max_hp",
                        "block",
                        "draw",
                        "generate",
                        "exhaust",
                        "discard",
                        "combat_end",
                        "play_blocked",
                        "shuffle",
                    },
                    "effect potion input before suffix drained",
                )
                run.check(
                    run.t != "energy"
                    and not (run.t == "max_hp" and run.e.get("dst_cid") is None)
                    and not (
                        run.t == "hp"
                        and run.e.get("dst_cid") is None
                        and run.passive_hp.pending is None
                    ),
                    "effect potion unproved suffix resource event",
                )
            self.source_to_finalize = (deepcopy(run.e), run.index)
        if (
            run.t == "potion_used"
            and self.recovered
            and self.last_completion == run.index - 1
            and run.e.get("id") == self.recovered[-1]["potion_kind"].split(".", 1)[1]
        ):
            run.check(False, "duplicate effect potion completion")

    def consume_completion(self, run):
        window = self.pending["window"]
        run.check(
            run.index == window.plan.completion_index
            and blocked_auto_adapter._same(run.e, window.plan.trace[-1]),
            "effect potion completion mismatch",
        )
        potion_marker_adapter.require_potion_marker_cursors(
            window.marker_cursors, self.live_cursors(run)
        )
        run.resources.expected_potions[run.e["id"]] -= 1
        self.last_completion = run.index
        run.checks["v6_native_effect_potion_use"] += 1
