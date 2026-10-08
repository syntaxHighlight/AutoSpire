"""Creatures rules within one replay execution attempt."""

import collections
from copy import deepcopy
from decimal import Decimal

import autospire.replay.evidence.creatures as creature_adapter
import autospire.replay.evidence.energy as energy_adapter
import autospire.replay.evidence.terminal as terminal_adapter
import autospire.replay.recovery.in_process_checkpoint as in_process_checkpoint_adapter
from autospire.replay.evidence.source_turns import (
    legacy_passive_turn_end_plan,
    lightning_turn_end_boundary,
    regen_turn_end_boundary,
    terminal_ethereal_tail,
    terminal_turn_end_effect,
)


class CreaturesExecution:
    def source_creature_resources(self):
        if self.creature_enabled and self.t in {"hit", "power", "move"}:
            self.check(
                self.creature_ledger is not None and self.pending_creature_combat is None,
                "source creature event outside bound combat",
            )
            self.potions.start_power(self)
            if (
                self.t == "hit"
                and self.recorded_side == "player"
                and self.inputs.submitted_turn_end is None
                and self.state["decision"] == "combat_play"
                and self.creature_ledger.cursor == len(self.creature_ledger.rows)
                and (
                    boundary := lightning_turn_end_boundary(
                        self.logs, self.index, self.state.get("round")
                    )
                )
                is not None
                and self.passive_turn.command_ready(self)
            ):
                # The recorder writes end_turn after passive hooks. Submit
                # that exact input once, then prove every callback normally.
                self.inputs.act(self, ("end_turn",), source_sequence=boundary)
                self.inputs.submitted_turn_end = boundary
                self.checks["native_creature_passive_turn_end"] += 1
            self.preplay.start(self)
            self.creature_ledger.consume(self.e)
            self.sync_creature_spawns()
            self.passive_turn.consume_damage(self, self.e)
            self.checks["native_creature_" + self.t] += 1
        if (
            self.creature_enabled
            and self.creature_ledger is not None
            and self.t in {"hp", "max_hp"}
            and self.e.get("dst") not in {None, "player", self.h["character"]}
        ):
            self.creature_ledger.validate_source_hp(self.e)
            self.checks["native_creature_hp_snapshot"] += 1

    def project_creatures(self):
        if self.creature_ledger is not None:
            self.em.clear()
            self.em.update(self.creature_ledger.bindings)
            self.resources.enemy_hp.clear()
            self.resources.enemy_hp.update(
                {
                    cid: self.creature_ledger.hp[ref]
                    for cid, ref in self.em.items()
                    if ref in self.creature_ledger.hp
                }
            )

    def sync_creature_spawns(self):
        if self.creature_ledger is None:
            return
        self.creature_ledger.drain_spawns()
        evidence = self.state.get("replay_evidence", {})
        marker = evidence.get("creature_opening_cursor")
        self.check(
            type(marker) is int and 0 <= marker <= len(self.creature_ledger.rows),
            "missing native creature opening boundary",
        )
        projected = [
            {
                "ref": row["target_ref"],
                "kind": row["target_kind"],
                "slot": row.get("target_slot"),
                "hp": row["hp"],
                "max_hp": row["max_hp"],
            }
            for row in self.creature_ledger.spawns.values()
            if row["cursor"] >= marker
        ]
        old_spawns = evidence.get("spawned_enemies")
        self.check(
            isinstance(old_spawns, list)
            and projected == old_spawns[: len(projected)]
            and self.spawned_cursor <= len(projected),
            "native creature spawn projection mismatch",
        )
        self.spawned_cursor = len(projected)
        self.project_creatures()

    def observe_creatures(self):
        if not self.creature_enabled:
            return
        evidence = self.state.get("replay_evidence", {})
        self.check(
            type(evidence.get("creature_history_version")) is int
            and evidence["creature_history_version"] in {1, 2, 3},
            "native creature evidence disappeared",
        )
        combat_ref = evidence.get("creature_combat_ref")
        if self.creature_ledger is not None and combat_ref == self.creature_ledger.combat_ref:
            self.creature_ledger.observe(evidence)
            return
        if combat_ref is None:
            self.check(
                self.creature_ledger is None and self.pending_creature_combat is None,
                "native creature combat disappeared",
            )
            return
        self.check(
            isinstance(combat_ref, str)
            and bool(combat_ref)
            and isinstance(evidence.get("energy_player_ref"), str),
            "invalid native creature domain",
        )
        if combat_ref in self.retired_creature_evidence:
            sealed = self.retired_creature_evidence[combat_ref]
            self.check(
                self.creature_ledger is None
                and self.pending_creature_combat is None
                and evidence.get("energy_combat_ref") is None
                and self.state["decision"] != "combat_play"
                and not (self.state["decision"] == "card_select" and "round" in self.state)
                and all(evidence.get(k) == v for k, v in sealed.items()),
                "retired native creature history changed or reused",
            )
            return
        if self.creature_ledger is not None:
            self.creature_ledger.require_idle()
        self.check(
            combat_ref not in self.seen_creature_combats, "native creature combat domain reused"
        )
        rows = evidence.get("creature_events")
        self.check(isinstance(rows, list), "missing native creature history")
        if self.pending_creature_combat is not None:
            self.check(
                self.pending_creature_combat["combat_ref"] == combat_ref
                and self.pending_creature_combat["player_ref"] == evidence["energy_player_ref"]
                and rows[: len(self.pending_creature_combat["rows"])]
                == self.pending_creature_combat["rows"],
                "unbound native creature history changed",
            )
        self.pending_creature_combat = {
            "combat_ref": combat_ref,
            "player_ref": evidence["energy_player_ref"],
            "rows": deepcopy(rows),
        }

    def begin_creature_room(self, room):
        if not self.creature_enabled or room.get("kind") != "combat":
            return
        self.observe_creatures()
        self.check(
            self.pending_creature_combat is not None
            and self.state["decision"] in {"combat_play", "card_select"},
            "missing fresh native creature combat",
        )
        evidence = self.state["replay_evidence"]
        combat_ref = self.pending_creature_combat["combat_ref"]
        self.check(
            evidence.get("energy_combat_ref") == combat_ref
            and self.state.get("context", {}).get("act") == room.get("act"),
            "native creature room domain mismatch",
        )
        self.creature_ledger = creature_adapter.CreatureTimeline(
            combat_ref,
            self.pending_creature_combat["player_ref"],
            room.get("act"),
            room.get("floor"),
        )
        self.creature_ledger.observe(evidence)
        self.creature_ledgers.append(self.creature_ledger)
        self.seen_creature_combats.add(combat_ref)
        self.pending_creature_combat = None
        self.spawned_cursor = self.explicit_creature_spawn_cursor = 0
        self.project_creatures()
        self.checks["native_creature_combat_domain"] += 1

    def creature_boundary(self, *, abandoned_tail=None):
        if not self.creature_enabled:
            return
        self.check(self.pending_creature_combat is None, "native creature combat room not bound")
        if self.creature_ledger is not None:
            self.observe_creatures()
            if abandoned_tail is not None:
                self.check(
                    self.in_process_checkpoint_execution is not None
                    and self.in_process_checkpoint_execution.tail is abandoned_tail
                    and abandoned_tail.state_json
                    == in_process_checkpoint_adapter.frozen(self.state)
                    and self.creature_ledger.cursor == abandoned_tail.cursor
                    and len(self.creature_ledger.rows) == abandoned_tail.native_count,
                    "foreign abandoned creature tail",
                )
                entities, stats = self.state["autospire"]["enemies"], self.state["enemies"]
                self.check(
                    len(entities) == len(stats)
                    and all(
                        entity["ref"] in self.creature_ledger.hp
                        and entity["kind"] == self.creature_ledger.kinds[entity["ref"]]
                        and current["hp"] == self.creature_ledger.hp[entity["ref"]]
                        for entity, current in zip(entities, stats, strict=True)
                    ),
                    "abandoned tail changed unaccounted enemy HP",
                )
                return  # Cursor stays unread; the whole unfinished attempt is discarded.
            self.creature_ledger.require_idle()
            self.sync_creature_spawns()
            if self.state["decision"] == "combat_play" or (
                self.state["decision"] == "card_select" and "round" in self.state
            ):
                self.creature_ledger.check_enemies(
                    self.state["autospire"].get("enemies", []), self.state.get("enemies", [])
                )
                self.checks["native_creature_hp"] += len(self.state["autospire"].get("enemies", []))
            else:
                # Ended/noncombat phases omit the public enemy surface, but
                # must still reject damage that never had a creation baseline.
                self.creature_ledger.check_enemies([], [])

    def source_creatures(self):
        if self.t == "turn":
            self.recorded_side = self.e["side"]
            self.recorded_round = self.e.get("n")
            if (
                self.passive_hp.pending is not None
                and self.e.get("side") == "player"
                and type(self.recorded_round) is int
                and self.recorded_round == self.state.get("round")
                and self.inputs.submitted_turn_end is None
                and self.passive_hp.pending.get("end_turn_consumed") is True
                and self.passive_hp.pending["callback"] is None
                and self.passive_hp.pending["cursor"] == len(self.passive_hp.pending["history"])
                and self.flush_cursor
                == len(self.state.get("replay_evidence", {}).get("hand_flushes", []))
                and (
                    self.resources.gold_ledger is None
                    or self.resources.gold_ledger.cursor
                    == len(self.state.get("replay_evidence", {}).get("gold_changes", []))
                )
                and self.passive_turn.command_ready(self)
            ):
                # A proved new player turn can begin another independent
                # Regen without an intervening card/potion input.
                if "energy_history_version" in self.state.get("replay_evidence", {}):
                    energy_adapter.require_energy_idle(self.state)
                self.passive_hp.require_idle(self)
        if (
            self.creature_enabled
            and self.t == "hp"
            and self.recorded_side == "player"
            and self.state["decision"] == "combat_play"
            and self.inputs.submitted_turn_end is None
            and type(self.recorded_round) is int
            and self.recorded_round == self.state.get("round")
            and self.passive_hp.pending is None
            and self.preplay.pending is None
            and self.potions.power is None
            and self.potions.energy is None
            and self.potions.selection is None
            and not self.potions.explicit_starts
            and self.current_room is not None
            and self.current_room.get("kind") == "combat"
            and self.creature_ledger is not None
            and self.creature_ledger.opening_bound
            and self.creature_ledger.cursor == len(self.creature_ledger.rows)
            and type(self.state.get("replay_evidence", {}).get("player_hp_history_version")) is int
            and self.state["replay_evidence"]["player_hp_history_version"] == 1
            and (
                end_index := regen_turn_end_boundary(
                    self.logs, self.index, self.state.get("round"), self.h["character"]
                )
            )
            is not None
            and self.passive_turn.command_ready(self)
        ):
            effects = [
                effect
                for effect in self.state["autospire"].get("effects", [])
                if effect.get("kind") == "POWER.REGEN_POWER" and effect.get("owner") == "player"
            ]
            self.check(
                len(effects) == 1
                and type(effects[0].get("amount")) is int
                and effects[0]["amount"] == self.e["d"]
                and isinstance(effects[0].get("ref"), str)
                and type(self.resources.expected_hp) is int
                and self.e["hp"] == self.resources.expected_hp + self.e["d"]
                and all(self.e.get(k) == self.current_room.get(k) for k in ("act", "floor")),
                "passive Regen source proposal mismatch",
            )
            if "energy_history_version" in self.state["replay_evidence"]:
                energy_adapter.require_energy_idle(self.state)
            before_passive = self.state
            before_ledger = deepcopy(self.creature_ledger)
            trace = deepcopy(self.logs[self.index : end_index + 1])
            # The explicit input is recorded after BeforeSideTurnEndEarly.
            # This proves this input's effect values, not a journal Heal caller.
            self.inputs.act(self, ("end_turn",), source_sequence=self.logs[end_index]["s"])
            proof = self.passive_hp.capture(self, before_passive, self.state)
            self.check(
                proof["cursor"] < len(proof["history"]), "passive Regen has no actual HP write"
            )
            preview = deepcopy(before_ledger)
            preview.observe(self.state["replay_evidence"])
            preview.consume(trace[2])
            power = preview.rows[preview.last_source_event_cursor]
            self.check(
                power.get("power_ref") == effects[0]["ref"]
                and power.get("round") == self.recorded_round
                and Decimal(power.get("amount_after", "-1"))
                == Decimal(str(effects[0]["amount"])) - 1,
                "native passive Regen decrement mismatch",
            )
            self.passive_hp.bind_end_turn(
                source_index=self.index,
                completion_index=end_index,
                trace=trace,
                clamp_request=(proof["cursor"], self.e["d"]),
            )
            self.inputs.submitted_turn_end = self.logs[end_index]["s"]
            self.checks["native_regen_passive_turn_end"] += 1
        if (
            self.recorder_version == 6
            and self.creature_enabled
            and self.t in {"hp", "hit"}
            and self.state["decision"] == "combat_play"
            and self.recorded_side == "player"
            and type(self.recorded_round) is int
            and self.recorded_round == self.state.get("round")
            and self.inputs.submitted_turn_end is None
            and self.passive_turn.pending is None
            and self.passive_hp.pending is None
            and self.preplay.pending is None
            and self.potions.inputs_idle(self)
            and self.creature_ledger is not None
            and self.creature_ledger.opening_bound
            and all(
                type(self.state["replay_evidence"].get(k)) is int
                and self.state["replay_evidence"][k] == 1
                for k in (
                    "player_hp_history_version",
                    "player_damage_history_version",
                    "energy_history_version",
                )
            )
            and self.creature_ledger.cursor == len(self.creature_ledger.rows)
            and self.passive_turn.command_ready(self)
        ):
            plan = legacy_passive_turn_end_plan(
                self.logs,
                self.index,
                round_number=self.recorded_round,
                hand=self.cards("hand"),
                orbs=self.state["autospire"].get("orbs", []),
                room=self.current_room,
            )
            if (
                plan is not None
                and lightning_turn_end_boundary(self.logs, self.index, self.recorded_round) is None
            ):
                # Preserve the existing explicit orb-input path, which
                # also handles a suspended choice or victory before the
                # next player round. This new window covers only traces
                # that the earlier path cannot bind.
                self.passive_turn.start(self, plan)
                self.passive_turn.source_to_finalize = (deepcopy(self.e), self.index)
        if self.t == "hp" and self.e.get("dst") == "player" and self.passive_hp.pending is not None:
            self.proved_passive_hp = self.passive_hp.consume(self, self.e, self.index)
        if (
            self.recorded_side == "player"
            and self.state["decision"] == "combat_play"
            and (
                terminal_proof := terminal_adapter.terminal_hand_damage(
                    self.logs,
                    self.index,
                    self.cards("hand"),
                    hp=self.state["player"]["hp"],
                    block=self.state["player"]["block"],
                )
            )
            is not None
            and self.passive_turn.command_ready(self)
        ):
            self.inputs.checkpoint(self)
            self.check(
                collections.Counter(c["ref"] for c in self.cards("hand"))
                == collections.Counter(self.cm[cid] for cid in self.expected_hand),
                "terminal hand-damage hand mismatch",
            )
            before_hp_evidence = self.state.get("replay_evidence", {})
            self.check(
                before_hp_evidence.get("player_hp_history_version") == 1,
                "missing native terminal HP history",
            )
            self.check(
                before_hp_evidence.get("player_damage_history_version") == 1,
                "missing native terminal damage history",
            )
            self.inputs.act(self, ("end_turn",), action_origin="native_terminal_hand_damage")
            terminal_adapter.validate_terminal_hp_changes(
                before_hp_evidence,
                self.state.get("replay_evidence", {}),
                terminal_proof,
                player_kind="CHARACTER." + self.h["character"],
            )
            terminal_adapter.validate_terminal_damage(
                before_hp_evidence,
                self.state.get("replay_evidence", {}),
                terminal_proof,
                player_kind="CHARACTER." + self.h["character"],
            )
            if self.turn_end_cards.pending_input is not None:
                self.check(
                    self.turn_end_cards.pending_input.get("input_action") == ("end_turn",)
                    and self.turn_end_cards.pending_input["source_sequence"]
                    == terminal_proof["end_sequence"],
                    "terminal damage input completion mismatch",
                )
                self.turn_end_cards.pending_input["terminal_damage_validated"] = True
            self.check(
                self.state["decision"] == "game_over"
                and self.state.get("victory") is False
                and self.state["player"]["hp"] == 0,
                "terminal hand-damage result mismatch",
            )
            self.checks["inferred_terminal_hand_damage"] += 1
        if (
            self.recorded_side == "player"
            and self.state["decision"] == "combat_play"
            and (cause := terminal_turn_end_effect(self.logs, self.index)) is not None
        ):
            if cause in {"LIGHTNING_ORB", "GLASS_ORB"}:
                recorded_orbs = []
                for following in self.logs[self.index :]:
                    if following["t"] == "combat_end":
                        break
                    if following["t"] == "orb_passive":
                        recorded_orbs.append(("ORB." + following["id"], following["val"]))
                available = (
                    recorded_orbs
                    == [
                        (orb["kind"], orb["passive"])
                        for orb in self.state["autospire"].get("orbs", [])
                        # Plasma's passive runs at turn start, not turn end.
                        if orb["kind"] != "ORB.PLASMA_ORB"
                    ][: len(recorded_orbs)]
                )
            elif cause == "PLATING_JUGGERNAUT":
                effects = {
                    effect["kind"]: effect["amount"]
                    for effect in self.state["autospire"].get("effects", [])
                    if effect["owner"] == "player"
                }
                available = (
                    effects.get("POWER.PLATING_POWER", 0) > 0
                    and effects["POWER.PLATING_POWER"] == self.e.get("n")
                    and effects.get("POWER.JUGGERNAUT_POWER", 0) > 0
                    and self.state["player"]["block"] + self.e["n"] == self.e.get("left")
                )
            elif cause == "ETHEREAL_EXHAUST":
                exhausted, killer = terminal_ethereal_tail(self.logs, self.index)
                hand_by_ref = {c["ref"]: c for c in self.cards("hand")}
                effects = {
                    effect["kind"]: effect["amount"]
                    for effect in self.state["autospire"].get("effects", [])
                    if effect["owner"] == "player"
                }
                damage_source = (
                    any(
                        relic["kind"] == "RELIC.CHARONS_ASHES"
                        for relic in self.state["autospire"].get("relics", [])
                    )
                    if killer == "CHARONS_ASHES"
                    else effects.get("POWER.JUGGERNAUT_POWER", 0) > 0
                    and effects.get("POWER.FEEL_NO_PAIN_POWER", 0) > 0
                )
                available = (
                    damage_source
                    and len({event["c"] for event in exhausted}) == len(exhausted)
                    and all(
                        (card := hand_by_ref.get(self.cm.get(event["c"]))) is not None
                        and card["kind"] == "CARD." + event["id"]
                        and "Ethereal" in card["keywords"]
                        for event in exhausted
                    )
                )
            else:
                available = any(
                    effect["kind"] == "POWER.THE_BOMB_POWER"
                    and effect["owner"] == "player"
                    and effect["amount"] == 1
                    for effect in self.state["autospire"].get("effects", [])
                )
            if available and self.passive_turn.command_ready(self):
                # Victory can interrupt BeforeSideTurnEnd before the recorder
                # emits end_turn. Validate the state before that passive suffix,
                # then let the native end-turn hooks prove the recorded victory.
                self.inputs.checkpoint(self)
                self.check(
                    collections.Counter(c["ref"] for c in self.cards("hand"))
                    == collections.Counter(self.cm[cid] for cid in self.expected_hand),
                    "terminal turn-end hand mismatch",
                )
                self.inputs.act(self, ("end_turn",))
                self.check(
                    self.state["decision"] == "reward_screen",
                    "terminal turn-end result mismatch",
                )
                self.checks["inferred_terminal_turn_end"] += 1
        self.effect_potion.start(self)
