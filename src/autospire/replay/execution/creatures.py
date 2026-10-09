"""Creatures rules within one replay execution attempt."""

from copy import deepcopy

import autospire.replay.evidence.creatures as creature_adapter
import autospire.replay.evidence.energy as energy_adapter
from autospire.replay.evidence.source_turns import source_combat_round


class CreaturesExecution:
    def source_creature_resources(self):
        if self.creature_enabled and self.t in {"hit", "power", "move"}:
            self.check(
                self.creature_ledger is not None and self.pending_creature_combat is None,
                "source creature event outside bound combat",
            )
            if self.passive_turn.pending is not None or self.effect_potion.pending is not None:
                # Owned legacy windows need the exact current native cursor.
                self.creature_ledger.reconcile()
                self.check(not self.creature_ledger.pending_sources,
                           "deferred creature effects entered owned window")
                self.creature_ledger.consume(self.e)
                matched = [self.e]
            else:
                matched = self.creature_ledger.record(self.e)
            self.sync_creature_spawns()
            self.passive_turn.consume_damage(self, self.e)
            for row in matched:
                self.checks["native_creature_" + row["t"]] += 1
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
            for row in self.creature_ledger.reconcile():
                self.checks["native_creature_" + row["t"]] += 1
            self.sync_creature_spawns()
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

    def creature_boundary(self, *, allow_source_pending=False):
        if not self.creature_enabled:
            return
        self.check(self.pending_creature_combat is None, "native creature combat room not bound")
        if self.creature_ledger is not None:
            self.observe_creatures()
            pending = (self.creature_ledger.pending_sources
                       or self.creature_ledger.cursor < len(self.creature_ledger.rows))
            if allow_source_pending and pending:
                self.check(all(self.e.get(key) == getattr(self.creature_ledger, key)
                               for key in ("act", "floor")),
                           "deferred creature effects crossed source location")
                if self.e.get("t") == "end_turn":
                    self.check(source_combat_round(self.e, self.recorder_version)
                               == self.state.get("round"),
                               "deferred creature effects crossed source round")
            self.creature_ledger.require_idle(allow_source_pending=allow_source_pending,
                                              allow_native_pending=allow_source_pending)
            self.sync_creature_spawns()
            if allow_source_pending and self.creature_ledger.cursor < len(self.creature_ledger.rows):
                # Preserve the actual native state for the next legal command.
                # Source HP accounting is checked after its late effects arrive.
                return
            if self.state["decision"] == "combat_play" or (
                self.state["decision"] == "card_select" and "round" in self.state
            ):
                self.creature_ledger.check_enemies(
                    self.state["autospire"].get("enemies", []), self.state.get("enemies", []),
                    allow_source_pending=allow_source_pending,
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
                and self.combat_inputs.pending_turn is None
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
        if self.t == "hp" and self.e.get("dst") == "player" and self.passive_hp.pending is not None:
            self.proved_passive_hp = self.passive_hp.consume(self, self.e, self.index)
