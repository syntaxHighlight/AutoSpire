"""A missing turn-end input requires an exact fatal hand-effect suffix."""

import copy
import os
from pathlib import Path

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient
from autospire.replay.evidence.terminal import (
    terminal_hand_damage,
    validate_terminal_damage,
    validate_terminal_hp_changes,
)


def trace(card="TOXIC", *, hp=6, block=0, raw=5):
    hand = [{"kind": "CARD." + card, "ref": f"card-{i}",
             "stats": {"hploss" if card == "BECKON" else "damage": str(raw)}} for i in range(3)]
    events = []
    current_hp, current_block = hp, block
    while current_hp:
        absorbed = 0 if card == "BECKON" else min(current_block, raw)
        if current_block and absorbed == current_block:
            events.append({"t": "block", "src": "player", "left": 0, "reason": "broken"})
        damage = min(current_hp, raw - absorbed)
        events.append({"t": "hit", "src": "player", "dst": "player", "card": card,
                       "dmg": damage, "blocked": absorbed,
                       "overkill": max(0, raw-absorbed-current_hp), "killed": damage == current_hp,
                       "dmg_type": ["unpowered", "move"] + (["unblockable"] if card == "BECKON" else [])})
        current_hp -= damage
        current_block -= absorbed
    events += [{"t": "death", "tgt": "player", "killed_by": card, "removal_prevented": False},
               {"t": "power_lost", "dead": True, "id": "STRENGTH_POWER"},
               {"t": "end", "hp": 0, "terminal_reason": "death", "is_game_over": True, "capture_status": "complete"}]
    return [{**event, "s": i, "act": 1, "floor": 3} for i, event in enumerate(events)], hand


@pytest.mark.parametrize("card,hp,block,raw", [("TOXIC", 6, 0, 5), ("INFECTION", 6, 0, 3),
                                             ("BECKON", 1, 8, 6), ("WITHER", 4, 4, 12)])
def test_fatal_hand_effects_use_current_native_values(card, hp, block, raw):
    events, hand = trace(card, hp=hp, block=block, raw=raw)
    result = terminal_hand_damage(events, 0, hand, hp=hp, block=block)
    assert result["cards"] == [card] * sum(event["t"] == "hit" for event in events)
    assert result["end_sequence"] == events[-1]["s"]


@pytest.mark.parametrize("fault", ["wrong_card", "missing_card", "wrong_damage", "wrong_block",
                                  "wrong_killer", "death_prevented", "not_dead", "incomplete",
                                  "wrong_room", "action", "reload", "unknown_card",
                                  "extra_hit", "missing_end", "missing_death"])
def test_contradictory_or_incomplete_suffix_is_not_an_input(fault):
    events, hand = trace()
    hand = copy.deepcopy(hand)
    if fault == "wrong_card":
        hand[0]["kind"] = "CARD.INFECTION"
    elif fault == "missing_card":
        hand = hand[:1]
    elif fault == "wrong_damage":
        events[0]["dmg"] -= 1
    elif fault == "wrong_block":
        events[0]["blocked"] = 1
    elif fault == "wrong_killer":
        events[2]["killed_by"] = "OTHER"
    elif fault == "death_prevented":
        events[2]["removal_prevented"] = True
    elif fault == "not_dead":
        events[-1]["is_game_over"] = False
    elif fault == "incomplete":
        events[-1]["capture_status"] = "truncated"
    elif fault == "wrong_room":
        events[1]["floor"] += 1
    elif fault in {"action", "reload"}:
        events.insert(1, {**events[0], "t": "play" if fault == "action" else "header"})
    elif fault == "unknown_card":
        for event in events:
            if "card" in event:
                event["card"] = "OTHER"
    elif fault == "extra_hit":
        events.insert(-1, dict(events[0]))
    elif fault == "missing_end":
        events.pop()
    elif fault == "missing_death":
        events.pop(2)
    assert terminal_hand_damage(events, 0, hand, hp=6, block=0) is None


def test_modified_damage_is_recognized_for_subsequent_native_result_validation():
    events, hand = trace(raw=4)
    for card in hand:
        card["stats"]["damage"] = "5"
    for event in events:
        if event["t"] == "hit":
            event["mods"] = ["TUNGSTEN_ROD"]
    assert terminal_hand_damage(events, 0, hand, hp=6, block=0)["damage"] == [4, 2]


@pytest.mark.parametrize("losses,valid", [([5, 1], True), ([4, 2], False), ([6], False),
                                        ([1, 5], False), ([5, 0, 1], False), ([], False)])
def test_each_native_hp_write_must_match_not_only_final_death(losses, valid):
    events, hand = trace()
    proof = terminal_hand_damage(events, 0, hand, hp=6, block=0)
    before = {"player_hp_history_version": 1, "player_hp_changes": []}
    after = copy.deepcopy(before)
    hp = 6
    for i, loss in enumerate(losses):
        after["player_hp_changes"].append({"cursor": i, "before": hp, "after": hp-loss,
            "delta": -loss, "player_kind": "CHARACTER.IRONCLAD", "player_ref": "p",
            "act": 1, "floor": 3})
        hp -= loss
    if valid:
        validate_terminal_hp_changes(before, after, proof, player_kind="CHARACTER.IRONCLAD")
    else:
        with pytest.raises(ValueError, match="native terminal HP"):
            validate_terminal_hp_changes(before, after, proof, player_kind="CHARACTER.IRONCLAD")


def test_hp_evidence_cannot_be_missing_or_rewrite_prior_history():
    events, hand = trace()
    proof = terminal_hand_damage(events, 0, hand, hp=6, block=0)
    with pytest.raises(ValueError, match="missing native terminal HP"):
        validate_terminal_hp_changes({}, {}, proof, player_kind="CHARACTER.IRONCLAD")
    with pytest.raises(ValueError, match="native terminal HP history changed"):
        validate_terminal_hp_changes(
            {"player_hp_history_version": 1, "player_hp_changes": [{"before": 7, "after": 6}]},
            {"player_hp_history_version": 1, "player_hp_changes": []}, proof,
            player_kind="CHARACTER.IRONCLAD",
        )


@pytest.mark.parametrize("fault", [None, "overkill", "blocked", "card", "owner", "cursor",
                                  "hp_cursor", "player", "props", "missing", "floor"])
def test_clamped_hp_does_not_hide_damage_result_mismatch(fault):
    events, hand = trace(hp=1)
    proof = terminal_hand_damage(events, 0, hand, hp=1, block=0)
    before = {"player_damage_history_version": 1, "player_damage_received": [],
              "player_hp_history_version": 1, "player_hp_changes": []}
    after = copy.deepcopy(before)
    after["player_hp_changes"] = [{"cursor": 0, "before": 1, "after": 0, "delta": -1,
                                  "player_kind": "CHARACTER.IRONCLAD", "player_ref": "p",
                                  "act": 1, "floor": 3}]
    entry = {"cursor": 0, "player_kind": "CHARACTER.IRONCLAD", "player_ref": "p",
             "card_ref": "card-0", "card_kind": "CARD.TOXIC", "card_upgrade": 0,
             "card_owner_ref": "p", "act": 1, "floor": 3, "hp_cursor": 1,
             "unblocked_damage": 1, "blocked_damage": 0, "overkill_damage": 4,
             "was_target_killed": True, "was_fully_blocked": False, "was_block_broken": False,
             "props": "Unpowered, Move"}
    after["player_damage_received"] = [entry]
    changes = {"overkill": ("overkill_damage", 3), "blocked": ("blocked_damage", 1),
               "card": ("card_ref", "card-1"), "owner": ("card_owner_ref", "other"),
               "cursor": ("cursor", 1), "hp_cursor": ("hp_cursor", 0),
               "player": ("player_kind", "CHARACTER.SILENT"), "props": ("props", "Move"),
               "floor": ("floor", 2)}
    if fault in changes:
        key, value = changes[fault]
        entry[key] = value
    elif fault == "missing":
        after["player_damage_received"] = []
    validate_terminal_hp_changes(before, after, proof, player_kind="CHARACTER.IRONCLAD")
    if fault is None:
        validate_terminal_damage(before, after, proof, player_kind="CHARACTER.IRONCLAD")
    else:
        with pytest.raises(ValueError, match="native terminal damage"):
            validate_terminal_damage(before, after, proof, player_kind="CHARACTER.IRONCLAD")


@pytest.mark.integration
@pytest.mark.parametrize("hp,tungsten,source_damage,valid", [
    (6, False, 5, True), (6, True, 4, True), (6, True, 5, False), (1, True, 5, False),
])
def test_actual_native_terminal_damage_rejects_reduction_and_clamp_counterexamples(
    hp, tungsten, source_damage, valid,
):
    if not os.environ.get("AUTOSPIRE_ENGINE"):
        pytest.skip("requires pinned local engine")
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "terminal-proof",
                        "replay_evidence": True})
        client.request({"cmd": "set_player", "hp": hp, "deck": ["TOXIC", "TOXIC"],
                        "relics": ["TUNGSTEN_ROD"] if tungsten else []})
        before = client.request({"cmd": "enter_room", "type": "combat", "encounter": "GREMLIN_MERC_NORMAL"})
        after = client.submit(("end_turn",), revision=ActionSpace.from_response(before).revision)
    assert after["decision"] == "game_over"
    events, _ = trace(hp=hp, raw=source_damage)
    entry = after["replay_evidence"]["player_damage_received"][-1]
    events = [{**event, "act": entry["act"], "floor": entry["floor"]} for event in events]
    hand = [card for card in before["autospire"]["cards"] if card["zone"] == "hand"]
    proof = terminal_hand_damage(events, 0, hand, hp=hp, block=0)
    assert proof is not None

    def validate():
        validate_terminal_hp_changes(before["replay_evidence"], after["replay_evidence"], proof,
                                     player_kind="CHARACTER.IRONCLAD")
        validate_terminal_damage(before["replay_evidence"], after["replay_evidence"], proof,
                                 player_kind="CHARACTER.IRONCLAD")

    if valid:
        validate()
    else:
        with pytest.raises(ValueError, match="native terminal"):
            validate()
