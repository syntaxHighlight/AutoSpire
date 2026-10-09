from copy import deepcopy


class PassiveHpLifecycle:
    def __init__(self):
        self.pending = None

    def capture(self, run, before, after):
        """Freeze one action's actual writes; source events must explain all of them."""
        run.check(
            self.pending is None and run.current_room is not None,
            "overlapping passive player HP window",
        )
        old, new = before.get("replay_evidence", {}), after.get("replay_evidence", {})
        run.check(
            type(old.get("player_hp_history_version")) is int
            and type(new.get("player_hp_history_version")) is int
            and old["player_hp_history_version"] == new["player_hp_history_version"] == 1
            and isinstance(old.get("player_hp_changes"), list)
            and isinstance(new.get("player_hp_changes"), list),
            "missing native passive player HP history",
        )
        prior, history = old["player_hp_changes"], new["player_hp_changes"]
        run.check(history[: len(prior)] == prior, "native passive player HP prefix changed")
        player_ref, combat_ref = old.get("energy_player_ref"), old.get("creature_combat_ref")
        run.check(
            isinstance(player_ref, str)
            and bool(player_ref)
            and isinstance(combat_ref, str)
            and bool(combat_ref)
            and new.get("energy_player_ref") == player_ref
            and new.get("creature_combat_ref") == combat_ref
            and type(before["player"]["max_hp"]) is int
            and type(before["player"]["hp"]) is int
            and 0 <= before["player"]["hp"] <= before["player"]["max_hp"]
            and before["player"]["max_hp"] == after["player"]["max_hp"],
            "native passive player HP domain changed",
        )
        proof = {
            "history": deepcopy(history),
            "cursor": len(prior),
            "callback": None,
            "clamp_request": None,
            "player_ref": player_ref,
            "combat_ref": combat_ref,
            "room_sequence": run.current_room["s"],
            "act": run.current_room["act"],
            "floor": run.current_room["floor"],
            "room_type": before["context"].get("room_type"),
            "room_kind": "ENCOUNTER." + run.current_room["id"],
            "max_hp": before["player"]["max_hp"],
        }
        hp = before["player"]["hp"]
        for cursor, entry in enumerate(history[len(prior) :], len(prior)):
            run.check(
                type(entry.get("cursor")) is int
                and entry["cursor"] == cursor
                and all(type(entry.get(k)) is int for k in ("before", "after", "delta", "round"))
                and entry["before"] == hp
                and entry["delta"] == entry["after"] - entry["before"]
                and entry["delta"] != 0
                and 0 <= entry["after"] <= proof["max_hp"]
                and entry.get("player_ref") == player_ref
                and entry.get("player_kind") == "CHARACTER." + run.h["character"]
                and all(
                    entry.get(k) == proof[k] for k in ("act", "floor", "room_type", "room_kind")
                ),
                "invalid native passive player HP write",
            )
            hp = entry["after"]
        run.check(hp == after["player"]["hp"], "native passive player HP final mismatch")
        self.pending = proof
        return proof

    def require_drained(self, run):
        """Verify source consumption without releasing another owner's HP proof."""
        if self.pending is None:
            return
        evidence = run.state.get("replay_evidence", {})
        proof = self.pending
        run.check(
            evidence.get("player_hp_history_version") == 1
            and evidence.get("player_hp_changes") == proof["history"]
            and evidence.get("energy_player_ref") == proof["player_ref"]
            and evidence.get("creature_combat_ref") == proof["combat_ref"],
            "native passive HP history changed",
        )
        run.check(
            proof["cursor"] == len(proof["history"]) and proof["callback"] is None,
            "unmatched native passive player HP",
        )

    def require_idle(self, run):
        self.require_drained(run)
        self.pending = None

    def consume(self, run, event, event_index):
        """Consume real writes once; Heal's prefix and callback describe one write."""
        proof = self.pending
        if proof is None:
            return None
        run.check(
            run.current_room is not None
            and run.current_room["s"] == proof["room_sequence"]
            and all(type(event.get(k)) is int and event[k] == proof[k] for k in ("act", "floor")),
            "turn-end player HP source domain mismatch",
        )
        if proof["callback"] is not None:
            expected = proof["callback"]
            run.check(
                event_index == expected["index"] and event == expected["source"],
                "turn-end healing callback mismatch",
            )
            proof["callback"] = None
            run.checks["native_turn_end_heal_callback"] += 1
            return expected["hp"]
        cursor = proof["cursor"]
        run.check(cursor < len(proof["history"]), "extra source turn-end player HP")
        actual = proof["history"][cursor]
        run.check(
            type(actual.get("cursor")) is int
            and actual["cursor"] == cursor
            and all(type(actual.get(k)) is int for k in ("before", "after", "delta", "round"))
            and actual["before"] == run.resources.expected_hp
            and actual["delta"] == actual["after"] - actual["before"]
            and actual["before"] >= 0
            and 0 <= actual["after"] <= proof["max_hp"]
            and actual.get("player_ref") == proof["player_ref"]
            and actual.get("player_kind") == "CHARACTER." + run.h["character"]
            and actual.get("room_type") == proof["room_type"]
            and actual.get("room_kind") == proof["room_kind"]
            and all(type(actual.get(k)) is int and actual[k] == proof[k] for k in ("act", "floor"))
            and actual["round"] == run.recorded_round,
            "native turn-end player HP write mismatch",
        )
        run.check(
            type(event.get("d")) is int and type(event.get("hp")) is int,
            "turn-end player HP lacks delta",
        )
        if event.get("src") == "heal":
            run.check(
                event["d"] > 0
                and event["hp"] == actual["before"] + event["d"]
                and actual["after"] == min(event["hp"], proof["max_hp"])
                and (
                    proof["clamp_request"] == (cursor, event["d"])
                    or (event["hp"] == actual["after"] and event["d"] == actual["delta"])
                )
                and actual["delta"] > 0
                and event_index + 1 < len(run.logs),
                "turn-end healing proposal mismatch",
            )
            callback = run.logs[event_index + 1]
            run.check(
                callback.get("t") == "hp"
                and callback.get("dst") == "player"
                and "dst_cid" not in callback
                and callback.get("src") is None
                and type(callback.get("d")) is int
                and callback["d"] == event["d"]
                and type(callback.get("hp")) is int
                and callback["hp"] == actual["after"]
                and type(callback.get("s")) is int
                and callback["s"] == event["s"] + 1
                and all(callback.get(k) == event.get(k) for k in ("act", "floor")),
                "turn-end healing callback mismatch",
            )
            proof["callback"] = {
                "index": event_index + 1,
                "source": deepcopy(callback),
                "hp": actual["after"],
            }
        else:
            run.check(
                event.get("src") is None
                and event["d"] == actual["delta"]
                and event["hp"] == actual["after"],
                "turn-end player HP delta mismatch",
            )
        proof["cursor"] += 1
        run.checks["native_turn_end_player_hp_write"] += 1
        return actual["after"]

    def guard_source(self, run):
        if self.pending is not None:
            proof = self.pending
            trace = proof.get("trace")
            if trace is not None and run.index <= proof["completion_index"]:
                offset = run.index - proof["source_index"]
                run.check(
                    0 <= offset < len(trace) and run.e == trace[offset],
                    "passive turn end crossed source trace",
                )
            if proof["callback"] is not None:
                run.check(
                    run.t == "hp" and run.e.get("dst") == "player",
                    "turn-end healing callback absent",
                )
            if run.t in {
                "room",
                "room_exit",
                "act",
                "header",
                "replay_resume",
                "replay_pause",
                "combat_start",
                "decision",
                "resolve",
                "outcome",
                "potion_start",
                "potion_used",
                "pick",
                "end",
            } or (run.t == "play" and run.e.get("auto") is not True):
                if not (
                    run.t == "potion_used"
                    and run.effect_potion.pending is not None
                    and run.index == run.effect_potion.pending["window"].plan.completion_index
                ):
                    self.require_idle(run)

    def consume_end_turn(self, run):
        if self.pending is not None and self.pending.get("completion_index") == run.index:
            run.check(run.e == self.pending["trace"][-1], "passive turn end completion mismatch")
            self.pending["end_turn_consumed"] = True

    def bind_end_turn(self, *, source_index, completion_index, trace, clamp_request):
        if self.pending is None:
            raise ValueError("passive turn end lost HP window")
        self.pending.update(
            source_index=source_index,
            completion_index=completion_index,
            trace=trace,
            clamp_request=clamp_request,
            end_turn_consumed=False,
        )
