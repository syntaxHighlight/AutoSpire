from copy import deepcopy

import autospire.replay.evidence.blocked_auto as blocked_auto_adapter
import autospire.replay.evidence.potion_marker as potion_marker_adapter


class PassiveTurnLifecycle:
    def __init__(self):
        self.pending = None
        self.source_to_finalize = None
        self.recovered = []

    def command_ready(self, run, *, allow_unresolved_energy=False):
        # A terminal suffix can begin inside the preceding action's effects.
        # Infer a new input only after the recorded state has caught up with
        # that already-completed native action.
        try:
            run.turn_end_cards.require_idle(run)
        except ValueError:
            return False
        if (
            (run.resources.unresolved_turn_energy and not allow_unresolved_energy)
            or not run.hand_matches()
            or run.pending_departures
        ):
            return False
        if (
            run.resources.expected_hp is not None
            and run.state["player"]["hp"] != run.resources.expected_hp
        ):
            return False
        if (
            run.resources.expected_gold is not None
            and run.state["player"]["gold"] != run.resources.expected_gold
        ):
            return False
        if run.creature_enabled:
            try:
                run.creature_boundary()
            except ValueError:
                return False
        else:
            by_ref = {ref: cid for cid, ref in run.em.items()}
            if any(
                local["ref"] not in by_ref
                or stats["hp"] != run.resources.enemy_hp[by_ref[local["ref"]]]
                for local, stats in zip(run.state["autospire"]["enemies"], run.state["enemies"])
            ):
                return False
        evidence = run.state.get("replay_evidence", {})
        if run.recorder_version == 6 and run.departure_cursor != len(
            evidence.get("card_departures", [])
        ):
            return False
        return all(
            key not in evidence or cursor == len(evidence[key])
            for key, cursor in (
                ("generated_cards", run.generated_cursor),
                ("drawn_cards", run.drawn_cursor),
                ("played_cards", run.played_cursor),
                ("selections", run.selection_cursor),
                ("spawned_enemies", run.spawned_cursor),
            )
        )

    def native_cursor_histories(self, run, evidence):
        histories = dict(potion_marker_adapter.CURSOR_HISTORIES)
        if run.turn_end_cards.available:
            run.check(
                type(evidence.get("turn_end_card_history_version")) is int
                and evidence["turn_end_card_history_version"] == run.turn_end_cards.version,
                "turn-end card vector capability disappeared",
            )
            histories["turn_end_card_cursor"] = "turn_end_card_events"
        if run.blocked_auto.available:
            run.check(
                type(evidence.get("blocked_auto_history_version")) is int
                and evidence["blocked_auto_history_version"] == 2,
                "blocked-auto vector capability disappeared",
            )
            histories["blocked_auto_cursor"] = "blocked_auto_events"
        return histories

    def start(self, run, plan):
        before = run.state
        cards_before_turn = [
            card for card in before["autospire"]["cards"] if card["zone"] == "hand"
        ]
        old = before["replay_evidence"]
        ordinary = run.effect_potion.live_cursors(run, local=False)
        run.check(
            all(
                isinstance(old.get(history), list)
                for history in self.native_cursor_histories(run, old).values()
            )
            and all(
                ordinary[key] == len(old[history])
                for key, history in self.native_cursor_histories(run, old).items()
                if key in ordinary
            ),
            "passive turn prior histories not consumed",
        )
        run.check(
            all(
                type(old.get(k)) is int and old[k] == 1
                for k in (
                    "player_hp_history_version",
                    "player_damage_history_version",
                    "energy_history_version",
                )
            )
            and old.get("pending_energy_sets") == [],
            "passive turn missing resource capability",
        )
        before_ledger = deepcopy(run.creature_ledger)
        round_number = before["round"]
        run.inputs.act(
            run,
            ("end_turn",),
            source_sequence=plan["trace"][-1]["s"],
            action_origin="v6_passive_effects_before_end_turn",
        )
        new = run.state["replay_evidence"]
        run.check(
            all(
                isinstance(new.get(history), list)
                for history in self.native_cursor_histories(run, old).values()
            )
            and new.get("pending_energy_sets") == []
            and all(
                type(new.get(k)) is int and new[k] == 1
                for k in (
                    "player_hp_history_version",
                    "player_damage_history_version",
                    "energy_history_version",
                )
            )
            and (
                run.resources.gold_ledger is not None
                or (
                    new.get("gold_changes") == old.get("gold_changes")
                    and run.state["player"]["gold"] == before["player"]["gold"]
                )
            )
            and run.state["player"]["max_hp"] == before["player"]["max_hp"]
            and run.state["autospire"]["potions"] == before["autospire"]["potions"]
            and new.get("potion_uses", []) == old.get("potion_uses", []),
            "passive turn unsupported resource effect",
        )
        if plan["terminal"]:
            run.check(
                run.state["decision"] == "reward_screen",
                "passive terminal turn did not finish combat",
            )
            next_round = round_number
        else:
            run.check(
                run.state["decision"] == "combat_play"
                and type(run.state.get("round")) is int
                and run.state["round"] == round_number + 1,
                "passive turn did not reach next player round",
            )
            next_round = run.state["round"]
        start = {
            key: len(old[history])
            for key, history in self.native_cursor_histories(run, old).items()
        }
        end = {
            key: len(new[history])
            for key, history in self.native_cursor_histories(run, old).items()
        }
        run.check(
            all(
                new.get(history, [])[: start[key]] == old[history]
                for key, history in self.native_cursor_histories(run, old).items()
            ),
            "passive turn native prefix changed",
        )
        for row in new["creature_events"][start["creature_cursor"] :]:
            run.check(
                type(row.get("round")) is int and round_number <= row["round"] <= next_round,
                "passive creature round mismatch",
            )
        energy = new["energy_changes"][start["energy_cursor"] :]
        if energy:
            run.check(
                not plan["terminal"]
                and len(energy) == 2
                and energy[0].get("operation") == "reset_energy"
                and energy[0].get("requested") is None
                and energy[0].get("before") == energy[0].get("after") == before["energy"]
                and energy[0].get("delta") == 0
                and energy[1].get("operation") == "assignment"
                and energy[1].get("before") == before["energy"]
                and type(run.state.get("max_energy")) is int
                and energy[1].get("requested") == str(run.state["max_energy"])
                and energy[1].get("after") == run.state["energy"] == run.state["max_energy"]
                and energy[1].get("delta") == run.state["energy"] - before["energy"],
                "passive turn unsupported energy reset",
            )
            for offset, row in enumerate(energy, start["energy_cursor"]):
                run.check(
                    type(row.get("cursor")) is int
                    and row["cursor"] == offset
                    and all(
                        type(row.get(k)) is int
                        for k in ("before", "after", "delta", "act", "floor", "round")
                    )
                    and row.get("player_ref") == old.get("energy_player_ref")
                    and row.get("player_kind") == "CHARACTER." + run.h["character"]
                    and row.get("pcs_ref") == old.get("energy_pcs_ref")
                    and row.get("combat_ref") == before_ledger.combat_ref
                    and row.get("act") == run.current_room["act"]
                    and row.get("floor") == run.current_room["floor"]
                    and row.get("round") == next_round,
                    "passive energy reset domain mismatch",
                )
        else:
            run.check(
                run.state.get("energy", before.get("energy")) == before.get("energy"),
                "passive turn unexplained energy",
            )
        preview = deepcopy(before_ledger)
        preview.observe(new)
        for event in plan["trace"][:-1]:
            if event["t"] in {"hit", "power", "move"}:
                preview.consume(event)
                row = preview.rows[preview.last_source_event_cursor]
                run.check(row.get("round") == round_number, "passive prefix crossed round")
                if event["t"] == "hit" and event.get("card") is not None:
                    known = next(
                        (card for card in cards_before_turn if card["ref"] == row.get("card_ref")),
                        None,
                    )
                    run.check(
                        known is not None
                        and known["kind"] == "CARD." + event["card"]
                        and known["upgrade"] == row.get("card_upgrade"),
                        "passive hand card identity mismatch",
                    )
        if plan["terminal"]:
            preview.require_idle()
        if new["player_hp_changes"] != old["player_hp_changes"]:
            run.passive_hp.capture(run, before, run.state)
        frozen = (
            *self.native_cursor_histories(run, old).values(),
            "potion_uses",
            "pending_energy_sets",
            "creature_combat_ref",
            "energy_player_ref",
            "player_hp_history_version",
            "player_damage_history_version",
            "energy_history_version",
            *blocked_auto_adapter.FIELDS,
        )
        self.pending = {
            **plan,
            "room_sequence": run.current_room["s"],
            "combat_ref": before_ledger.combat_ref,
            "player_ref": before_ledger.player_ref,
            "act": run.current_room["act"],
            "floor": run.current_room["floor"],
            "round": round_number,
            "next_round": next_round,
            "next_turn_consumed": plan["terminal"],
            "completed": False,
            "next_index": plan["source_index"],
            "last_sequence": plan["trace"][0]["s"] - 1,
            "cursors": start,
            "end_cursors": end,
            "hp_cursor": start["hp_cursor"],
            "damage_cursor": start["player_damage_cursor"],
            "energy_cursor": start["energy_cursor"],
            "evidence": deepcopy({k: new.get(k) for k in frozen}),
        }
        if not plan["terminal"]:
            run.inputs.submitted_turn_end = plan["trace"][-1]["s"]
        run.checks["v6_passive_turn_submitted"] += 1

    def live_cursors(self, run):
        proof = self.pending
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
            "hp_cursor": run.passive_hp.pending["cursor"]
            if run.passive_hp.pending is not None
            else proof["hp_cursor"],
            "player_damage_cursor": proof["damage_cursor"],
            "energy_cursor": proof["energy_cursor"],
        }
        if run.turn_end_cards.available:
            cursors["turn_end_card_cursor"] = (
                run.turn_end_cards.timeline.cursor if run.turn_end_cards.timeline is not None else 0
            )
        if run.blocked_auto.available:
            cursors["blocked_auto_cursor"] = (
                run.blocked_auto.timeline.cursor if run.blocked_auto.timeline is not None else 0
            )
        return cursors

    def guard_history(self, run):
        proof = self.pending
        if proof is None:
            return
        run.check(
            run.current_room is not None
            and run.current_room["s"] == proof["room_sequence"]
            and run.creature_ledger.combat_ref == proof["combat_ref"]
            and all(
                blocked_auto_adapter._same(run.state["replay_evidence"].get(k), value)
                for k, value in proof["evidence"].items()
            ),
            "passive turn native history changed",
        )

    def require_idle(self, run):
        proof = self.pending
        if proof is None:
            return
        self.guard_history(run)
        run.check(
            proof["completed"]
            and proof["next_turn_consumed"]
            and self.live_cursors(run) == proof["end_cursors"],
            "passive turn effects remain unconsumed",
        )
        run.passive_hp.require_idle(run)
        self.recovered.append(
            {
                "source_sequence": proof["trace"][0]["s"],
                "completion_sequence": proof["trace"][-1]["s"],
                "source_index": proof["source_index"],
                "completion_index": proof["completion_index"],
                "room_sequence": proof["room_sequence"],
                "combat_ref": proof["combat_ref"],
                "round": proof["round"],
                "terminal": proof["terminal"],
                "completed": True,
                "origin": "v6_passive_effects_before_end_turn",
                "trace": deepcopy(proof["trace"]),
                "end_cursors": dict(proof["end_cursors"]),
            }
        )
        self.pending = None
        run.checks["v6_passive_turn_completed"] += 1

    def finalize_source(self, run):
        if self.source_to_finalize is None:
            return
        proof = self.pending
        self.guard_history(run)
        event, event_index = self.source_to_finalize
        run.check(
            proof is not None
            and event_index == proof["next_index"]
            and type(event.get("s")) is int
            and event["s"] == proof["last_sequence"] + 1
            and all(type(event.get(k)) is int and event[k] == proof[k] for k in ("act", "floor")),
            "passive turn source window changed",
        )
        if event_index <= proof["completion_index"]:
            run.check(
                event == proof["trace"][event_index - proof["source_index"]],
                "passive turn source trace changed",
            )
        if event_index == proof["completion_index"]:
            proof["completed"] = True
        if event.get("t") == "turn" and event.get("side") == "player":
            run.check(
                type(event.get("n")) is int and event["n"] == proof["next_round"],
                "passive turn next source round mismatch",
            )
            # These are typed ResetEnergy + its actual setter write, checked
            # against native MaxEnergy. The source new-turn boundary consumes
            # that reset; no unknown source balance is overwritten.
            proof["energy_cursor"] = proof["end_cursors"]["energy_cursor"]
            proof["next_turn_consumed"] = True
        if (
            proof["completed"]
            and proof["next_turn_consumed"]
            and run.resources.gold_ledger is not None
        ):
            # Reuse the existing action/actor-bound FIFO. It can prove omitted
            # v6 Thievery losses, but never consumes an unrecorded gain or an
            # unknown loss merely because the final balance happens to match.
            run.resources.gold_ledger.finish_boundary(
                run.state["player"]["gold"], sequence=event["s"]
            )
            run.resources.expected_gold = run.resources.gold_ledger.balance
        live = self.live_cursors(run)
        run.check(
            all(
                type(v) is int and proof["cursors"][k] <= v <= proof["end_cursors"][k]
                for k, v in live.items()
            ),
            "passive turn consumption crossed boundary",
        )
        proof["cursors"] = live
        proof["hp_cursor"] = live["hp_cursor"]
        proof["next_index"] += 1
        proof["last_sequence"] = event["s"]
        self.source_to_finalize = None
        if (
            proof["completed"]
            and proof["next_turn_consumed"]
            and live == proof["end_cursors"]
            and (run.passive_hp.pending is None or run.passive_hp.pending["callback"] is None)
        ):
            self.require_idle(run)

    def consume_damage(self, run, event):
        proof = self.pending
        if (
            proof is None
            or event.get("t") != "hit"
            or event.get("dst") not in {"player", run.h["character"]}
        ):
            return
        cursor = proof["damage_cursor"]
        history = proof["evidence"]["player_damage_received"]
        run.check(cursor < len(history), "passive player damage absent")
        damage = history[cursor]
        hit = run.creature_ledger.rows[run.creature_ledger.last_source_event_cursor]
        run.check(
            type(damage.get("cursor")) is int
            and damage["cursor"] == cursor
            and damage.get("player_ref") == proof["player_ref"]
            and damage.get("player_kind") == "CHARACTER." + run.h["character"]
            and damage.get("receiver_ref") == hit.get("receiver_ref")
            and damage.get("dealer_ref") == hit.get("actor_ref")
            and damage.get("dealer_kind") == hit.get("actor_kind")
            and damage.get("card_ref") == hit.get("card_ref")
            and damage.get("card_kind") == hit.get("card_kind")
            and damage.get("card_upgrade") == hit.get("card_upgrade")
            and type(damage.get("hp_cursor")) is int
            and damage["hp_cursor"] == self.live_cursors(run)["hp_cursor"]
            and all(
                type(damage.get(k)) is int and damage[k] == proof[k]
                for k in ("act", "floor", "round")
            )
            and all(
                damage.get(k) == hit.get(k)
                for k in (
                    "unblocked_damage",
                    "blocked_damage",
                    "overkill_damage",
                    "was_target_killed",
                    "was_fully_blocked",
                    "was_block_broken",
                    "props",
                )
            ),
            "passive player damage evidence mismatch",
        )
        proof["damage_cursor"] += 1
        run.checks["v6_passive_player_damage"] += 1

    def guard_source(self, run):
        if self.pending is not None:
            self.guard_history(run)
            run.check(
                run.t
                in {
                    "hp",
                    "max_hp",
                    "hit",
                    "power",
                    "power_lost",
                    "move",
                    "spawn",
                    "block",
                    "draw",
                    "generate",
                    "exhaust",
                    "discard",
                    "flush",
                    "shuffle",
                    "turn",
                    "end_turn",
                    "orb_passive",
                    "orb_evoke",
                    "orb_channel",
                    "death",
                    "combat_end",
                    "gold",
                    "play_blocked",
                },
                "passive turn input before effects drained",
            )
            self.source_to_finalize = (deepcopy(run.e), run.index)
