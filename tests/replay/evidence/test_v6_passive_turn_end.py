"""A real end-turn owns its complete callback window, including nonfatal damage."""

from copy import deepcopy
from pathlib import Path

import pytest

import autospire.replay.execution.segment as execution_segment
from tests.replay.evidence.test_potion_marker import fixture

ROOT = Path(__file__).parents[3]


def replay(
    monkeypatch, *, terminal=False, loss=0, fault=None, version=6, gold=False, gold_fault=None
):
    before, after = fixture()
    before["autospire"]["potions"] = []
    after["autospire"]["potions"] = []
    after["replay_evidence"]["potion_uses"] = []
    before["player"].update(hp=45, max_hp=75)
    after["player"].update(hp=45 - loss, max_hp=75)
    target = before["autospire"]["enemies"][0]
    if gold:
        target["kind"] = "MONSTER.GREMLIN_MERC"
        before["enemies"][0]["id"] = "GREMLIN_MERC"
        after["autospire"]["enemies"][0]["kind"] = target["kind"]
    hand = [c for c in before["autospire"]["cards"] if c["zone"] == "hand"]
    card = hand[0]
    card.update(kind="CARD.INFECTION", stats={"damage": "3"}, upgrade=0)
    before["hand"][0]["id"] = card["kind"]
    for local in after["autospire"]["cards"]:
        if local["ref"] == card["ref"]:
            local.update(kind=card["kind"], stats={"damage": "3"}, upgrade=0)
    for entry in before["replay_evidence"]["drawn_cards"]:
        if entry["ref"] == card["ref"]:
            entry["kind"] = card["kind"]
    before["replay_evidence"].update(
        energy_combat_ref="combat",
        energy_pcs_ref="pcs",
        creature_opening_cursor=0,
        player_hp_history_version=1,
        player_damage_history_version=1,
        energy_history_version=1,
        pending_energy_sets=[],
        hand_flush_version=1,
        card_departure_version=1,
    )
    after["replay_evidence"] = deepcopy(before["replay_evidence"])
    if terminal:
        before["autospire"]["enemies"] = before["autospire"]["enemies"][:1]
        before["enemies"] = before["enemies"][:1]
    opening = []
    for enemy, stats in zip(before["autospire"]["enemies"], before["enemies"]):
        stats.update(hp=3 if terminal else 20, max_hp=20)
        opening.append(
            {"ref": enemy["ref"], "kind": enemy["kind"], "hp": stats["hp"], "max_hp": 20}
        )
    for state in [before, after]:
        state["replay_evidence"]["opening_enemies"] = deepcopy(opening)
        state["replay_evidence"]["spawned_enemies"] = []
    after["enemies"] = deepcopy(before["enemies"])
    before["autospire"]["legal_actions"] = [
        a for a in before["autospire"]["legal_actions"] if a["tokens"] == ["end_turn"]
    ]
    native = {
        "cursor": 0,
        "event": "hit",
        "combat_ref": "combat",
        "player_ref": "player",
        "act": 1,
        "floor": 1,
        "round": before["round"],
        "actor_ref": "player",
        "actor_kind": "CHARACTER.IRONCLAD",
        "actor_is_player": True,
        "target_ref": target["ref"] if terminal else "player",
        "target_kind": target["kind"] if terminal else "CHARACTER.IRONCLAD",
        "target_is_player": not terminal,
        "target_is_enemy": terminal,
        "receiver_ref": target["ref"] if terminal else "player",
        "unblocked_damage": 3 if terminal else loss,
        "blocked_damage": 0 if terminal else 3 - loss,
        "overkill_damage": 0,
        "was_target_killed": terminal,
        "was_fully_blocked": loss == 0 and not terminal,
        "was_block_broken": loss > 0 and loss < 3,
        "props": "Unpowered, Move",
        "card_ref": None if terminal else card["ref"],
        "card_kind": None if terminal else "CARD.INFECTION",
        "card_upgrade": None if terminal else 0,
    }
    after["replay_evidence"]["creature_events"] = [native]
    source = [
        {
            "t": "header",
            "s": 0,
            "replay_version": version,
            "character": "IRONCLAD",
            "ascension": 0,
            "seed": "passive",
        },
        {"t": "room", "s": 1, "kind": "combat", "id": "fixture", "coord": "1,1", "depth": 1},
        {"t": "hp", "s": 2, "dst": "player", "hp": 45},
        {
            "t": "combat_start",
            "s": 3,
            "enemies": [
                {"cid": i + 1, "id": e["kind"].split(".")[1], "hp": e["hp"], "max_hp": 20}
                for i, e in enumerate(opening)
            ],
        },
        *[
            {"t": "draw", "s": 4 + i, "c": i + 1, "id": c["kind"].split(".")[1]}
            for i, c in enumerate(hand)
        ],
        {"t": "turn", "s": 8, "side": "player", "n": before["round"]},
    ]
    hit = {
        "t": "hit",
        "src": "player",
        "dst": target["kind"].split(".")[1] if terminal else "player",
        "dmg": native["unblocked_damage"],
        "blocked": native["blocked_damage"],
        "killed": terminal,
    }
    if terminal:
        hit["dst_cid"] = 1
        before["autospire"]["orbs"] = [
            {"ref": "orb", "kind": "ORB.LIGHTNING_ORB", "passive": 3, "evoke": 8, "position": 0}
        ]
        after.update(decision="reward_screen")
        after.pop("round", None)
        after["enemies"] = []
        after["autospire"]["enemies"] = []
        source.extend(
            [
                hit,
                {"t": "combat_end", "result": "victory"},
                {"t": "decision", "decision_id": "reward", "decision_type": "combat_reward"},
            ]
        )
    else:
        hit["card"] = "INFECTION"
        if loss:
            source.append({"t": "hp", "d": -loss, "hp": 45 - loss})
            after["replay_evidence"]["player_hp_changes"] = [
                {
                    "cursor": 0,
                    "before": 45,
                    "after": 45 - loss,
                    "delta": -loss,
                    "player_ref": "player",
                    "player_kind": "CHARACTER.IRONCLAD",
                    "round": before["round"],
                    "act": 1,
                    "floor": 1,
                    "room_type": before["context"]["room_type"],
                    "room_kind": "ENCOUNTER.fixture",
                }
            ]
        after["replay_evidence"]["player_damage_received"] = [
            {
                "cursor": 0,
                "player_ref": "player",
                "player_kind": "CHARACTER.IRONCLAD",
                "receiver_ref": "player",
                "dealer_ref": "player",
                "dealer_kind": "CHARACTER.IRONCLAD",
                "hp_cursor": int(loss > 0),
                **{
                    k: native[k]
                    for k in [
                        "card_ref",
                        "card_kind",
                        "card_upgrade",
                        "unblocked_damage",
                        "blocked_damage",
                        "overkill_damage",
                        "was_target_killed",
                        "was_fully_blocked",
                        "was_block_broken",
                        "props",
                        "act",
                        "floor",
                        "round",
                    ]
                },
            }
        ]
        after["round"] = before["round"] + 1
        after["hand"] = []
        for c in after["autospire"]["cards"]:
            if c["zone"] == "hand":
                c.update(zone="discard")
        after["replay_evidence"]["hand_flushes"] = [
            {
                "round": before["round"],
                "departure_cursor": 0,
                "play_cursor": 0,
                "draw_cursor": len(before["replay_evidence"]["drawn_cards"]),
                "flushed": [
                    {"ref": c["ref"], "kind": c["kind"], "upgrade": c["upgrade"]} for c in hand
                ],
                "retained": [],
            }
        ]
        source.extend(
            [
                hit,
                {"t": "end_turn", "side": "player", "n": before["round"]},
                {"t": "turn", "side": "player", "n": after["round"]},
            ]
        )
    source.append({"t": "replay_pause"})
    for i, e in enumerate(source):
        e.update(s=i, act=1, floor=1)
    if fault == "missing_completion":
        source = [e for e in source if e["t"] not in ["end_turn", "combat_end"]]
    elif fault == "wrong_round":
        next(e for e in source if e["t"] == "end_turn")["n"] += 1
    elif fault == "wrong_damage":
        native["unblocked_damage"] += 1
    elif fault == "wrong_card_ref":
        native["card_ref"] = "foreign"
    elif fault == "missing_damage":
        after["replay_evidence"]["player_damage_received"] = []
    elif fault == "wrong_hp_cursor":
        after["replay_evidence"]["player_damage_received"][0]["hp_cursor"] += 1
    elif fault == "extra_hp":
        after["replay_evidence"]["player_hp_changes"].append({"unexpected": True})
    elif fault == "wrong_native_round":
        native["round"] = True
    elif fault == "wrong_room":
        source[-2]["floor"] = 2
    elif fault == "unconsumed_selection":
        after["replay_evidence"]["selections"].append({"unproved": True})
    elif fault == "old_play":
        before["replay_evidence"]["played_cards"].append({"unproved": True})
    elif fault == "duplicate_completion":
        source.insert(-1, deepcopy(next(e for e in source if e["t"] == "end_turn")))
    elif fault == "explicit_terminal":
        source.insert(
            next(i for i, e in enumerate(source) if e["t"] == "combat_end"),
            {"t": "end_turn", "side": "player", "n": before["round"]},
        )
        for i, event in enumerate(source):
            event.update(s=i, act=1, floor=1)
    elif fault == "capability_changed":
        after["replay_evidence"]["player_damage_history_version"] = True
    elif fault in {"typed_reset", "reset_wrong_cursor", "reset_wrong_player", "reset_wrong_round"}:
        prior = before["energy"]
        after["energy"] = after["max_energy"]
        common = {
            "player_ref": "player",
            "player_kind": "CHARACTER.IRONCLAD",
            "pcs_ref": "pcs",
            "combat_ref": "combat",
            "act": 1,
            "floor": 1,
            "round": after["round"],
        }
        after["replay_evidence"]["energy_changes"] = [
            {
                **common,
                "cursor": 0,
                "operation": "reset_energy",
                "requested": None,
                "before": prior,
                "after": prior,
                "delta": 0,
            },
            {
                **common,
                "cursor": 1,
                "operation": "assignment",
                "requested": str(after["max_energy"]),
                "before": prior,
                "after": after["energy"],
                "delta": after["energy"] - prior,
            },
        ]
        if fault == "reset_wrong_cursor":
            after["replay_evidence"]["energy_changes"][1]["cursor"] = 0
        elif fault == "reset_wrong_player":
            after["replay_evidence"]["energy_changes"][1]["player_ref"] = "foreign"
        elif fault == "reset_wrong_round":
            after["replay_evidence"]["energy_changes"][1]["round"] = True
    if gold:
        before["replay_evidence"].update(gold_history_version=1, gold_changes=[])
        after["replay_evidence"].update(gold_history_version=1)
        before_gold = before["player"]["gold"]
        after["player"]["gold"] = before_gold - 5
        row = {
            "cursor": 0,
            "before": before_gold,
            "after": before_gold - 5,
            "delta": -5,
            "operation": "lose_gold",
            "requested": 5,
            "loss_type": "Stolen",
            "was_stolen_back": None,
            "player_ref": "player",
            "player_kind": "CHARACTER.IRONCLAD",
            "act": 1,
            "floor": 1,
            "room_kind": "ENCOUNTER.fixture",
            "actor_ref": target["ref"],
            "actor_kind": target["kind"],
            "actor_slot": target.get("slot"),
            "cause_ref": "thievery",
            "cause_kind": "POWER.THIEVERY_POWER",
        }
        if gold_fault == "foreign_actor":
            row["actor_ref"] = "foreign"
        elif gold_fault == "unknown_cause":
            row["cause_kind"] = "POWER.UNKNOWN"
        elif gold_fault == "assignment":
            row["operation"] = "assignment"
        elif gold_fault == "gain":
            row.update(
                after=before_gold + 5,
                delta=5,
                operation="gain_gold",
                loss_type=None,
                was_stolen_back=False,
            )
            after["player"]["gold"] = before_gold + 5
        elif gold_fault == "wrong_room":
            row["floor"] = 2
        elif gold_fault == "missing_capability":
            before["replay_evidence"].pop("gold_history_version")
        after["replay_evidence"]["gold_changes"] = [row]
    commands = []

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return deepcopy(before)

        def submit(self, command, *, revision):
            commands.append(command)
            return deepcopy(after)

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    return execution_segment._convert_segment(source, ROOT), commands


@pytest.mark.parametrize("loss", [0, 1, 3])
def test_nonfatal_hand_damage_uses_real_end_turn_once(monkeypatch, loss):
    (result, _), commands = replay(monkeypatch, loss=loss)
    assert result["error"] == "validated reload boundary", result
    assert commands == [("end_turn",)]
    assert result["recovered_passive_turn_ends"][0]["completed"]
    assert result["checks"]["v6_passive_player_damage"] == 1


def test_terminal_orb_without_recorded_input_stops_before_submission(monkeypatch):
    (result, samples), commands = replay(monkeypatch, terminal=True)
    assert result["error"] == "source creature event absent from native history", result
    assert commands == [] and result["completed_combats"] == 0
    assert samples == []
    assert result["recovered_passive_turn_ends"] == []


def test_existing_explicit_orb_input_keeps_victory_before_next_round(monkeypatch):
    (result, _), commands = replay(monkeypatch, terminal=True, fault="explicit_terminal")
    assert result["error"] == "validated reload boundary", result
    assert commands == [("end_turn",)] and result["completed_combats"] == 1
    assert result["checks"]["native_creature_passive_turn_end"] == 1
    assert result["checks"].get("v6_passive_turn_submitted", 0) == 0


@pytest.mark.parametrize(
    "fault",
    [
        "missing_completion",
        "wrong_round",
        "wrong_damage",
        "wrong_card_ref",
        "missing_damage",
        "wrong_hp_cursor",
        "extra_hp",
        "wrong_native_round",
        "wrong_room",
        "unconsumed_selection",
        "old_play",
        "duplicate_completion",
        "capability_changed",
        "reset_wrong_cursor",
        "reset_wrong_player",
        "reset_wrong_round",
    ],
)
def test_unproved_effect_or_boundary_cannot_accept(monkeypatch, fault):
    (result, samples), commands = replay(monkeypatch, fault=fault)
    assert result["error"] != "validated reload boundary", result
    assert samples == [] and len(commands) <= 1


def test_v7_uses_original_input_order(monkeypatch):
    (_, _), commands = replay(monkeypatch, version=7)
    assert commands == []


def test_typed_reset_consumes_only_at_verified_next_player_turn(monkeypatch):
    (result, _), commands = replay(monkeypatch, fault="typed_reset")
    assert result["error"] == "validated reload boundary", result
    assert commands == [("end_turn",)]
    assert result["recovered_passive_turn_ends"][0]["end_cursors"]["energy_cursor"] == 2


def test_existing_gold_fifo_proves_only_bound_thievery(monkeypatch):
    (result, _), commands = replay(monkeypatch, gold=True)
    assert result["error"] == "validated reload boundary", result
    assert commands == [("end_turn",)]
    assert result["gold_evidence"][0]["origin"] == "v6_native_thievery_loss"
    assert result["recovered_passive_turn_ends"][0]["end_cursors"]["gold_cursor"] == 1


@pytest.mark.parametrize(
    "gold_fault",
    ["foreign_actor", "unknown_cause", "assignment", "gain", "wrong_room", "missing_capability"],
)
def test_unproved_passive_gold_effect_cannot_accept(monkeypatch, gold_fault):
    (result, samples), commands = replay(monkeypatch, gold=True, gold_fault=gold_fault)
    assert result["error"] != "validated reload boundary", result
    assert samples == [] and len(commands) <= 1
