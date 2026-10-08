"""Legacy player HP is source-derived and each damage event is consumed once."""

import copy

import pytest

from autospire.replay.evidence.v6_hp import normalize_legacy_hp, paired_legacy_damage


def test_normalization_follows_segment_capability_and_keeps_explicit_targets():
    source = [
        {"t": "header", "replay_version": 6},
        {"t": "hp", "hp": 58, "d": -2},
        {"t": "hp", "dst": "enemy", "hp": 12},
        {"t": "hp", "dst_cid": 2, "hp": 12},
        {"t": "hp", "dst": None, "hp": 12},
        {"t": "replay_resume", "header": {"replay_version": 7}},
        {"t": "hp", "hp": 40, "d": -1},
    ]
    original = copy.deepcopy(source)
    result = normalize_legacy_hp(source)
    assert result[1]["dst"] == "player"
    assert result[2:] == source[2:]
    assert source == original


def hp_hit():
    return normalize_legacy_hp(
        [
            {"t": "header", "replay_version": 6},
            {"t": "hp", "s": 37, "act": 1, "floor": 2, "hp": 58, "d": -2},
            {"t": "hit", "s": 38, "act": 1, "floor": 2, "dst": "player", "dmg": 2},
        ]
    )[1:]


def test_adjacent_hp_hit_counts_damage_once_and_multiple_hits_keep_their_baselines():
    hp, hit = hp_hit()
    first = paired_legacy_damage(hit, hp, 60, 58, character="DEFECT")
    assert first["hp_after"] == 58
    second_hp = dict(hp, s=39, hp=56)
    second_hit = dict(hit, s=40)
    second = paired_legacy_damage(second_hit, second_hp, 58, 56, character="DEFECT")
    assert second["hp_after"] == 56
    with pytest.raises(ValueError, match="unpaired"):
        paired_legacy_damage(second_hit, hp, 60, 58, character="DEFECT")


@pytest.mark.parametrize(
    "fault",
    [
        "delta",
        "baseline",
        "result",
        "floor",
        "act",
        "gap",
        "heal",
        "other_target",
        "missing_baseline",
        "float",
        "bool",
    ],
)
def test_inconsistent_or_ambiguous_hp_hit_is_rejected(fault):
    hp, hit = hp_hit()
    before, current = 60, 58
    if fault == "delta":
        hp["d"] = -1
    if fault == "baseline":
        before = 59
    if fault == "result":
        current = 57
    if fault in {"floor", "act"}:
        hp[fault] = 3
    if fault == "gap":
        hit["s"] = 39
    if fault == "heal":
        hp.update(d=2)
    if fault == "other_target":
        hp["dst"] = "enemy"
    if fault == "missing_baseline":
        before = None
    if fault == "float":
        hit["dmg"] = 2.0
    if fault == "bool":
        hit["dmg"] = True
    with pytest.raises(ValueError):
        paired_legacy_damage(hit, hp, before, current, character="DEFECT")


def test_blocked_hit_needs_no_hp_delta_but_positive_hit_does():
    assert (
        paired_legacy_damage(
            {"t": "hit", "dst": "DEFECT", "dmg": 0}, {}, 60, 60, character="DEFECT"
        )
        is None
    )
    with pytest.raises(ValueError, match="unpaired"):
        paired_legacy_damage(
            {"t": "hit", "dst": "DEFECT", "dmg": 2}, {}, 60, 60, character="DEFECT"
        )


def test_out_of_combat_loss_uses_same_delta_and_room_proof():
    hp, hit = hp_hit()
    loss = {k: v for k, v in hit.items() if k != "dst"}
    loss["t"] = "hp_loss"
    result = paired_legacy_damage(loss, hp, 60, 58, character="DEFECT")
    assert result["origin"] == "v6_hp_before_hp_loss"
    with pytest.raises(ValueError, match="unpaired"):
        paired_legacy_damage(dict(loss, floor=3), hp, 60, 58, character="DEFECT")
    with pytest.raises(ValueError):
        paired_legacy_damage(dict(loss, dst_cid=10), hp, 60, 58, character="DEFECT")
