"""Combat rules within one replay execution attempt."""

from copy import deepcopy

from autospire.replay.evidence.source_cards import (
    opening_card_refs,
    retained_hand,
)
from autospire.replay.evidence.source_turns import auto_play_turn_end, source_combat_round


class CombatExecution:
    def apply_opening_turn(self):
        bound = opening_card_refs(
            self.e,
            self.deck.logged_cards,
            self.state["replay_evidence"]["opening_draw_order"],
            self.deck.upgrades,
        )
        self.check(
            all(cid not in self.cm or self.cm[cid] == ref for cid, ref in bound.items()),
            "opening card binding mismatch",
        )
        self.cm.update(bound)
        self.checks["opening_card_identity"] += len(bound)

    def apply_spawn(self):
        spawns = self.state.get("replay_evidence", {}).get("spawned_enemies")
        if self.creature_enabled:
            self.check(
                self.creature_ledger is not None
                and isinstance(spawns, list)
                and self.explicit_creature_spawn_cursor < len(spawns),
                "recorded spawn absent from native history",
            )
            self.creature_ledger.consume_spawn(self.e, spawns[self.explicit_creature_spawn_cursor])
            self.explicit_creature_spawn_cursor += 1
            self.sync_creature_spawns()
            self.checks["native_creature_explicit_spawn"] += 1
            return True
        if spawns is not None:
            self.check(
                self.spawned_cursor < len(spawns),
                "recorded spawn absent from native history",
            )
            native = spawns[self.spawned_cursor]
            self.check(
                native["kind"] == "MONSTER." + self.e["id"]
                and native["slot"] == self.e.get("slot")
                and native["hp"] == self.e["hp"]
                and native["max_hp"] == self.e["max_hp"],
                "native enemy spawn mismatch",
            )
            self.check(
                self.e["cid"] not in self.em and native["ref"] not in self.em.values(),
                "native enemy spawn identity reused",
            )
            self.em[self.e["cid"]] = native["ref"]
            self.resources.enemy_hp[self.e["cid"]] = self.e["hp"]
            self.spawned_cursor += 1
            self.checks["native_enemy_spawn"] += 1
            return True
        matches = [
            (local, stats)
            for local, stats in zip(
                self.state["autospire"].get("enemies") or [], self.state.get("enemies", [])
            )
            if local["kind"] == "MONSTER." + self.e["id"]
            and local.get("slot") == self.e.get("slot")
            and (
                local["ref"] == self.em[self.e["cid"]]
                if self.e["cid"] in self.em
                else local["ref"] not in self.em.values()
            )
        ]
        self.check(len(matches) == 1, "spawned enemy identity mismatch")
        local, stats = matches[0]
        self.check(
            stats["hp"] == self.e["hp"] and stats["max_hp"] == self.e["max_hp"],
            "spawned enemy HP mismatch",
        )
        self.em[self.e["cid"]] = local["ref"]
        self.resources.enemy_hp[self.e["cid"]] = self.e["hp"]
        self.checks["spawned_enemy"] += 1

    def apply_shuffle(self):
        shuffled = self.e["order_c"]
        self.check(
            len(shuffled) == self.e["n_draw"] == len(set(shuffled)),
            "invalid shuffle identities",
        )
        self.expected_hand = [cid for cid in self.expected_hand if cid not in shuffled]

    def apply_draw(self):
        if "drawn_cards" in self.state.get("replay_evidence", {}):
            drawn = self.state["replay_evidence"]["drawn_cards"]
            self.check(self.drawn_cursor < len(drawn), "recorded draw absent from native history")
            entry = drawn[self.drawn_cursor]
            self.check(
                entry["kind"] == "CARD." + self.e["id"]
                and ("turn_start" not in self.e or entry["turn_start"] == self.e["turn_start"]),
                "native draw order mismatch",
            )
            self.check(
                (self.e["c"] not in self.cm or self.cm[self.e["c"]] == entry["ref"])
                and all(cid == self.e["c"] or ref != entry["ref"] for cid, ref in self.cm.items()),
                "native draw identity mismatch",
            )
            self.cm[self.e["c"]] = entry["ref"]
            proof = self.turn_end_cards.pending_input
            if (
                proof is not None
                and not proof["closed"]
                and self.index > proof["source_index"]
                and self.drawn_cursor >= proof.get("draw_start_cursor", self.drawn_cursor + 1)
            ):
                # The source/native FIFO draw authorizes membership;
                # metadata comes from before this input, not from
                # the final hand or the flush we are validating.
                prior = proof.get("input_cards", {}).get(entry["ref"])
                if prior is not None and prior.get("kind") == entry["kind"]:
                    proof["flush_cards"][entry["ref"]] = deepcopy(prior)
            if self.blocked_auto.available:
                self.blocked_auto.validated_draws.append(
                    {
                        "sequence": self.e["s"],
                        "card_id": self.e["c"],
                        "source_index": self.index,
                        "source_event": deepcopy(self.e),
                        "native_cursor": self.drawn_cursor,
                        "native_row": deepcopy(entry),
                        "origin": "native_draw_fifo",
                    }
                )
            self.drawn_cursor += 1
            if self.e["c"] not in self.expected_hand:
                self.expected_hand.append(self.e["c"])
            self.checks["native_drawn_instance"] += 1
            return True
        hand = self.cards("hand")
        ref = self.cm.get(self.e["c"])
        if ref is None:
            free = [v for v in hand if v["ref"] not in self.cm.values()]
            self.check(bool(free), f"new draw absent {self.e['id']}")
            actual = free[0]
            self.check(
                actual["kind"] == "CARD." + self.e["id"],
                f"draw order mismatch expected {self.e['id']} actual {actual['kind']}",
            )
            self.cm[self.e["c"]] = actual["ref"]
        else:
            self.check(any(v["ref"] == ref for v in hand), "redrawn card absent")
        # The engine snapshot already includes the entire command's
        # effects: a generate followed by draw describes one instance.
        if self.e["c"] not in self.expected_hand:
            self.expected_hand.append(self.e["c"])

    def apply_play_blocked(self):
        self.blocked_auto.consume_source(self, self.e)

    def apply_automatic_play(self):
        entries = self.state.get("replay_evidence", {}).get("played_cards")
        if (
            self.e.get("auto")
            and entries is not None
            and self.played_cursor == len(entries)
            and self.state["decision"] == "combat_play"
            and self.inputs.submitted_turn_end is None
        ):
            # The recorder writes end_turn after native turn-end effects.
            # Look only through passive effects, never across another input
            # or a combat/turn boundary, and still verify every native play.
            boundary = auto_play_turn_end(self.logs, self.index)
            if boundary is not None:
                self.inputs.act(self, ("end_turn",))
                self.inputs.submitted_turn_end = boundary
                self.checks["early_turn_end"] += 1
        destination = self.consume_play(self.e)
        if self.e["c"] in self.expected_hand and destination != "hand":
            self.expected_hand.remove(self.e["c"])

    def apply_manual_play(self):
        preplay_completion = self.preplay.prepare_completion(self)
        if preplay_completion is None:
            self.inputs.submit_manual_play(self, self.e, self.index)
        destination = self.consume_play(self.e)
        if destination != "hand":
            self.expected_hand.remove(self.e["c"])
        if preplay_completion is not None:
            self.preplay.complete(self, preplay_completion)
        self.checks["pre_action_hand"] += 1

    def apply_card_departure(self):
        if self.recorder_version == 6 or self.turn_end_cards.available:
            self.check(
                self.state.get("replay_evidence", {}).get("card_departure_version") == 1,
                "missing native card departure evidence",
            )
            self.pending_departures.append(self.e)
            self.consume_departures()
        if self.e["c"] in self.expected_hand:
            self.expected_hand.remove(self.e["c"])

    def apply_flush(self):
        self.check_flush_hand()
        if self.turn_end_cards.available:
            entries = self.state["replay_evidence"].get("hand_flushes", [])
            if self.recorder_version == 7 and len(entries) == self.flush_cursor:
                # v7 records AfterFlush before the player end_turn
                # completion. Submit that recorded input first, then
                # validate this source partition against its receipt.
                boundary = auto_play_turn_end(self.logs, self.index)
                completion = next(
                    (row for row in self.logs[self.index + 1 :] if row.get("s") == boundary), None
                )
                self.check(
                    self.inputs.submitted_turn_end is None
                    and self.turn_end_cards.pending_input is None
                    and self.state.get("decision") == "combat_play"
                    and completion is not None
                    and source_combat_round(completion, self.recorder_version) is not None
                    and source_combat_round(completion, self.recorder_version)
                    == self.state.get("round"),
                    "unbound v7 flush before end turn",
                )
                self.inputs.act(
                    self,
                    ("end_turn",),
                    source_sequence=boundary,
                    action_origin="v7_flush_before_recorded_end_turn",
                )
                self.inputs.submitted_turn_end = boundary
                entries = self.state["replay_evidence"].get("hand_flushes", [])
            self.check(
                len(entries) == self.flush_cursor + 1, "missing or ambiguous turn-end native flush"
            )
            native = entries[self.flush_cursor]
            self.check(
                native.get("departure_cursor") == self.departure_cursor
                and native.get("play_cursor") == self.played_cursor
                and native.get("draw_cursor") == self.drawn_cursor,
                "unvalidated effects before turn-end native flush",
            )
            self.turn_end_cards.consume_flush(
                self, native, source_round=native["round"], source_flush=self.e
            )
        else:
            self.expected_hand = retained_hand(self.e, self.expected_hand, self.cm)
        self.awaiting_flush_check = True
        self.checks["flush_boundary"] += 1

    def apply_end_turn(self):
        if self.inputs.submitted_turn_end is not None:
            self.check(self.inputs.submitted_turn_end == self.seq, "end turn boundary mismatch")
            self.passive_hp.consume_end_turn(self)
            self.inputs.submitted_turn_end = None
        else:
            self.inputs.act(self, ("end_turn",))
        if self.recorder_version == 6:
            self.recover_legacy_flush(self.e)

    def apply_transform(self):
        old_cid, new_cid = self.e["from_c"], self.e["to_c"]
        old_ref = self.cm.get(old_cid)
        old = self.inputs.transition_cards.get(old_ref)
        self.check(
            old is not None and old["kind"] == "CARD." + self.e["from_id"],
            "transform source mismatch",
        )
        self.check(new_cid not in self.cm, "transform destination already bound")
        self.check(
            not any(c["ref"] == old_ref for c in self.state["autospire"]["cards"]),
            "transform source still present",
        )
        matches = [
            c
            for c in self.state["autospire"]["cards"]
            if c["ref"] in self.inputs.created_refs
            and c["ref"] not in self.cm.values()
            and c["kind"] == "CARD." + self.e["to_id"]
            and c["zone"] == old["zone"]
        ]
        generated = self.state.get("replay_evidence", {}).get("generated_cards")
        following = self.logs[self.index + 1] if self.index + 1 < len(self.logs) else {}
        if (
            generated is not None
            and following.get("t") == "generate"
            and following.get("c") == new_cid
            and following.get("id") == self.e["to_id"]
        ):
            self.check(self.generated_cursor < len(generated), "transform generation missing")
            native = generated[self.generated_cursor]
            self.check(
                native["kind"] == "CARD." + self.e["to_id"],
                "transform generation kind mismatch",
            )
            matches = [c for c in matches if c["ref"] == native["ref"]]
            # The following generate record still consumes this history entry.
        self.check(len(matches) == 1, "ambiguous transform destination")
        del self.cm[old_cid]
        self.forged_damage.pop(old_cid, None)
        if old_cid in self.expected_hand:
            self.expected_hand.remove(old_cid)
        self.cm[new_cid] = matches[0]["ref"]
        if matches[0]["zone"] == "hand":
            self.expected_hand.append(new_cid)
        self.checks["transformed_instance"] += 1

    def apply_generate(self):
        terminal_generation = (
            "round" not in self.state and self.state.get("decision") == "game_over"
        )
        won_combat_generation = (
            "round" not in self.state
            and self.state.get("decision") == "reward_screen"
            and self.inputs.last_action_combat
            and bool(self.sample_transaction.pending)
        )
        if terminal_generation or won_combat_generation:
            # A lethal action can leave combat before emitting its
            # generated card. Retain the ordered native receipt.
            self.check(
                self.inputs.last_action_combat
                and bool(self.sample_transaction.pending)
                and (
                    not terminal_generation
                    or (self.state.get("victory") is False and self.state["player"].get("hp") == 0)
                )
                and self.current_room is not None
                and self.current_room.get("kind") == "combat"
                and all(
                    type(self.e.get(k)) is int and self.e[k] == self.current_room.get(k)
                    for k in ("act", "floor")
                )
                and "generated_cards" in self.state.get("replay_evidence", {}),
                "unbound terminal combat generation",
            )
        elif "round" not in self.state:
            return True  # Out-of-combat generated offers are not combat instances.
        if "replay_evidence" in self.state:
            generated = self.state["replay_evidence"]["generated_cards"]
            self.check(
                self.generated_cursor < len(generated),
                "recorded generation absent from native history",
            )
            entry = generated[self.generated_cursor]
            self.check(entry["kind"] == "CARD." + self.e["id"], "native generation order mismatch")
            self.check(
                (self.e["c"] not in self.cm or self.cm[self.e["c"]] == entry["ref"])
                and all(cid == self.e["c"] or ref != entry["ref"] for cid, ref in self.cm.items()),
                "duplicate generated identity",
            )
            self.cm[self.e["c"]] = entry["ref"]
            self.generated_cursor += 1
            if self.e["c"] not in self.expected_hand and any(
                c["ref"] == entry["ref"] for c in self.cards("hand")
            ):
                self.expected_hand.append(self.e["c"])
            self.checks["native_generated_instance"] += 1
            return True
        # Bind only actual new instances, never an arbitrary same-name card.
        known = self.cm.get(self.e["c"])
        matches = [
            c
            for c in self.state["autospire"]["cards"]
            if c["kind"] == "CARD." + self.e["id"]
            and (
                c["ref"] == known
                if known is not None
                else c["ref"] in self.inputs.created_refs and c["ref"] not in self.cm.values()
            )
        ]
        if len(matches) > 1:
            # A whole enemy turn may also shuffle and draw the new
            # cards before this snapshot. Leave duplicate identities
            # unresolved; only a later ordered draw can bind them.
            # Generated hand cards without such evidence still fail
            # the pre-action hand check, rather than guessing a match.
            self.checks["deferred_generated_instance"] += 1
            return True
        self.check(len(matches) == 1, "ambiguous generated card instance")
        card = matches[0]
        self.cm[self.e["c"]] = card["ref"]
        if card["zone"] == "hand" and self.e["c"] not in self.expected_hand:
            self.expected_hand.append(self.e["c"])
        self.checks["generated_instance"] += 1

    def apply_forge(self):
        for blade in self.e["blades"]:
            self.check(blade["c"] in self.cm, "unmapped forged card")
            self.forged_damage[blade["c"]] = blade["dmg"]

    def apply_combat_end(self):
        defer_effect_hp = (
            self.effect_potion.pending is not None
            and self.effect_potion.pending["window"].used
            and self.creature_ledger is not None
            and self.creature_ledger.combat_ref
            == self.effect_potion.pending["window"].plan.domain[1]
        )
        defer_effect_hp = defer_effect_hp or (
            self.passive_turn.pending is not None
            and self.passive_turn.pending["terminal"]
            and self.creature_ledger.combat_ref == self.passive_turn.pending["combat_ref"]
        )
        self.check_v6_history(defer_effect_hp=defer_effect_hp)
        self.check(not self.resources.unresolved_turn_energy, "unresolved terminal energy")
        self.check(
            self.state["decision"]
            == ("game_over" if self.e["result"] == "loss" else "reward_screen"),
            "combat result mismatch",
        )
        self.combat_finished = True
