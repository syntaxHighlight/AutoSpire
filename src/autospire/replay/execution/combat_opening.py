"""Bind a new combat domain using native opening evidence.

The selection proof receives only opening facts. Domain reset and recovery
binding remain separate, so a reused prompt cannot clear prior enemy identities
before those identities have been checked.
"""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from autospire.game.actions import ActionSpace


@dataclass(frozen=True)
class OpeningSelectionContext:
    state: dict[str, Any]
    character: str
    room: dict[str, Any] | None
    last_action_prefix: tuple | None
    last_action_combat: bool
    selection_cursor: int
    previous_enemy_refs: frozenset[str]

    def validate(self, opening_event, check):
        # Both a fresh room and a replayed room must prove this same native
        # pending choice before any discard choice can be submitted.
        evidence = self.state.get("replay_evidence", {})
        cause = evidence.get("pending_selection_cause")
        prompt = self.state["autospire"].get("prompt", {})
        check(
            evidence.get("pending_selection_cause_version") == 1 and isinstance(cause, dict),
            "missing native opening selection cause",
        )
        check(
            cause.get("operation") == "from_hand_for_discard"
            and cause.get("source_kind") == "RELIC.GAMBLING_CHIP"
            and cause.get("filter_null") is True,
            "unsupported native opening selection cause",
        )
        check(
            isinstance(cause.get("source_ref"), str)
            and any(
                r.get("ref") == cause["source_ref"] and r.get("kind") == cause["source_kind"]
                for r in self.state["autospire"].get("relics", [])
            ),
            "native opening selection source mismatch",
        )
        check(
            isinstance(cause.get("player_ref"), str)
            and cause["player_ref"]
            == cause.get("source_owner_ref")
            == evidence.get("energy_player_ref")
            and cause.get("player_kind") == "CHARACTER." + self.character
            and isinstance(cause.get("combat_ref"), str)
            and cause["combat_ref"] == evidence.get("energy_combat_ref")
            and isinstance(cause.get("pcs_ref"), str)
            and cause["pcs_ref"] == evidence.get("energy_pcs_ref"),
            "native opening selection identity mismatch",
        )
        check(
            cause.get("round") == self.state.get("round") == 1
            and cause.get("player_turn") == 1
            and not evidence.get("played_cards")
            and not evidence.get("hand_flushes")
            and self.selection_cursor == len(evidence.get("selections", [])),
            "native opening selection is not at combat start",
        )
        check(
            self.last_action_prefix is not None
            and self.last_action_prefix[0] == "select_map_node"
            and not self.last_action_combat
            and self.room is not None
            and self.room.get("kind") == "combat"
            and all(
                type(opening_event.get(k)) is int
                and cause.get(k) == opening_event[k]
                and self.room.get(k) == opening_event[k]
                for k in ("act", "floor")
            )
            and cause.get("act") == self.state.get("context", {}).get("act")
            and cause.get("act_floor") == self.state.get("context", {}).get("floor"),
            "native opening selection location mismatch",
        )
        opening = evidence.get("opening_enemies")
        check(
            isinstance(opening, list)
            and bool(opening)
            and all(enemy.get("ref") not in self.previous_enemy_refs for enemy in opening),
            "native opening selection combat domain reused",
        )
        candidates = cause.get("candidate_refs")
        hand_refs = [c["ref"] for c in self.state["autospire"]["cards"] if c["zone"] == "hand"]
        check(
            prompt.get("kind") == "card_select"
            and prompt.get("source") == "select_map_node"
            and ActionSpace.from_response(self.state).selection is not None
            and cause.get("min_select") == prompt.get("min_select") == 0
            and cause.get("max_select") == prompt.get("max_select") == 999999999
            and cause.get("cancelable") == prompt.get("cancelable")
            and isinstance(candidates, list)
            and bool(candidates)
            and len(candidates) == len(set(candidates))
            and set(candidates)
            == set(hand_refs)
            == {c.get("ref") for c in prompt.get("candidates", [])},
            "native opening selection offer mismatch",
        )


def prove_opening_selection(run, opening_event):
    context = OpeningSelectionContext(
        state=run.state,
        character=run.h["character"],
        room=run.current_room,
        last_action_prefix=run.inputs.last_action_prefix,
        last_action_combat=run.inputs.last_action_combat,
        selection_cursor=run.selection_cursor,
        previous_enemy_refs=frozenset(run.em.values()),
    )
    context.validate(opening_event, run.check)


def start_combat(run):
    run.sample_transaction.begin_combat()
    if run.state["decision"] == "card_select":
        prove_opening_selection(run, run.e)
        run.checks["native_opening_gambling_selection"] += 1
    run.check(run.state["decision"] in {"combat_play", "card_select"}, "expected combat start")
    _reset_combat_tracking(run)
    _bind_opening_enemies(run)
    if run.checkpoint_execution is not None:
        run.checkpoint_execution.prove_opening(
            run.index,
            run.state,
            run.raw_logs[run.index],
            "CHARACTER." + run.h["character"],
        )
    _bind_roomless_combat(run)


def _reset_combat_tracking(run):
    run.cm = {}
    run.em = {}
    run.expected_hand = []
    run.awaiting_flush_check = False
    run.pending_flush_checkpoint = False
    run.forged_damage = {}
    run.generated_cursor = 0
    run.drawn_cursor = 0
    run.played_cursor = 0
    run.spawned_cursor = 0
    run.departure_cursor = 0
    run.flush_cursor = 0
    run.pending_departures.clear()
    run.blocked_auto.validated_draws.clear()
    run.recorded_side = None


def _bind_opening_enemies(run):
    local = run.state["autospire"]["enemies"]
    initial = run.state.get("replay_evidence", {}).get("opening_enemies")
    if initial is not None:
        local = initial
    stats_at_start = initial if initial is not None else run.state["enemies"]
    if run.creature_enabled:
        run.check(
            run.creature_ledger is not None and initial is not None,
            "missing native creature opening snapshot",
        )
        run.creature_ledger.bind_opening(
            run.e["enemies"],
            initial,
            opening_cursor=run.state["replay_evidence"].get("creature_opening_cursor"),
        )
    run.check(len(local) == len(run.e["enemies"]), "enemy count mismatch")
    for enemy, actual, stats in zip(run.e["enemies"], local, stats_at_start):
        run.check(
            actual["kind"] == "MONSTER." + enemy["id"]
            and stats["hp"] == enemy["hp"]
            and stats["max_hp"] == enemy["max_hp"],
            "initial enemy mismatch",
        )
        run.em[enemy["cid"]] = actual["ref"]
        run.resources.enemy_hp[enemy["cid"]] = enemy["hp"]
        run.checks["initial_enemy"] += 1
    if run.creature_enabled:
        run.sync_creature_spawns()


def _bind_roomless_combat(run):
    if run.current_room is None and run.blocked_auto.available:
        run.check(
            run.recorder_version == 7
            and type(run.e.get("s")) is int
            and type(run.e.get("act")) is int
            and run.e["act"] > 0
            and type(run.state.get("context", {}).get("act")) is int
            and run.e["act"] == run.state["context"]["act"]
            and type(run.e.get("floor")) is int
            and run.e["floor"] == 0,
            "blocked-auto roomless source combat location invalid",
        )
        run.blocked_auto.require_idle(run)
        run.blocked_auto.roomless_combat = dict(
            index=run.index,
            event=deepcopy(run.e),
            domain=run.blocked_auto.roomless_domain(run),
        )
