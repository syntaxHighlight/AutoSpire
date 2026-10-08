"""Native operation receipts distinguish requests from equal final HP states."""

from copy import deepcopy

import pytest

from autospire.replay.evidence.player_healing import prove_max_hp_change, prove_player_heal


def healing_frames(*, hp=45, maximum=50, healed=50, requested="10.5"):
    before = {
        "player": {"hp": hp, "max_hp": maximum},
        "replay_evidence": {
            "energy_player_ref": "player:1",
            "player_hp_history_version": 1,
            "player_hp_changes": [],
            "player_heal_history_version": 1,
            "player_heals": [],
            "player_max_hp_history_version": 1,
            "player_max_hp_changes": [],
        },
    }
    owner = dict(
        player_ref="player:1",
        player_kind="CHARACTER.REGENT",
        act=1,
        floor=4,
        act_floor=4,
        room_type="RestSite",
        room_kind=None,
        round=None,
    )
    receipt = dict(
        cursor=0,
        operation="heal_internal",
        status="completed",
        requested=requested,
        before=hp,
        after=healed,
        max_hp=maximum,
        hp_cursor=0,
        write_cursor=0 if hp != healed else None,
        max_hp_cursor=0,
        entered_setter=True,
        **owner,
    )
    after = deepcopy(before)
    after["player"]["hp"] = healed
    after["replay_evidence"]["player_heals"] = [receipt]
    if hp != healed:
        after["replay_evidence"]["player_hp_changes"] = [
            dict(cursor=0, before=hp, after=healed, delta=healed - hp, **owner)
        ]
    source = dict(t="hp", d=10, hp=hp + 10, src="heal", act=1, floor=4)
    return before, after, source


def prove(frames, **kwargs):
    return prove_player_heal(*frames, player_kind="CHARACTER.REGENT", **kwargs)


def test_overheal_uses_actual_request_even_when_final_hp_cannot_distinguish_amounts():
    frames = healing_frames()
    assert prove(frames, exact=True)["after"] == 50
    frames[2].update(d=20, hp=65)
    with pytest.raises(ValueError, match="source request mismatch"):
        prove(frames, exact=True)


def test_full_hp_request_is_proved_without_inventing_a_field_write():
    frames = healing_frames(hp=50)
    receipt = prove(frames, exact=True)
    assert receipt["write_cursor"] is None
    assert frames[1]["replay_evidence"]["player_hp_changes"] == []
    frames[1]["replay_evidence"]["player_heals"] = []
    with pytest.raises(ValueError, match="missing or extra Heal"):
        prove(frames, exact=True)


@pytest.mark.parametrize(
    "patch",
    [
        {"status": "pending"},
        {"status": "faulted"},
        {"entered_setter": False},
        {"cursor": True},
        {"write_cursor": 1},
        {"hp_cursor": 1},
        {"requested": "NaN"},
        {"requested": "Infinity"},
        {"requested": "-10"},
        {"operation": "bare_setter"},
        {"player_kind": "CHARACTER.SILENT"},
    ],
)
def test_incomplete_or_unowned_native_operation_cannot_authorize_source(patch):
    frames = healing_frames()
    frames[1]["replay_evidence"]["player_heals"][0].update(patch)
    with pytest.raises(ValueError):
        prove(frames, exact=True)


def test_matching_foreign_receipt_and_write_do_not_establish_player_ownership():
    frames = healing_frames()
    for history in ("player_heals", "player_hp_changes"):
        frames[1]["replay_evidence"][history][0]["player_ref"] = "other-player"
    with pytest.raises(ValueError, match="owner mismatch"):
        prove(frames)


def test_listener_write_cannot_supply_the_missing_direct_heal_write():
    frames = healing_frames()
    frames[1]["replay_evidence"]["player_heals"][0].update(after=45, write_cursor=None)
    with pytest.raises(ValueError, match="no-op Heal"):
        prove(frames, exact=True)


@pytest.mark.parametrize("history", ["player_heals", "player_hp_changes"])
def test_completed_input_rejects_extra_native_operations(history):
    frames = healing_frames()
    rows = frames[1]["replay_evidence"][history]
    rows.append(dict(rows[0], cursor=1))
    with pytest.raises(ValueError):
        prove(frames, exact=True)


@pytest.mark.parametrize("history", ["player_heals", "player_hp_changes"])
def test_prior_evidence_cannot_be_rewritten_by_a_later_input(history):
    frames = healing_frames()
    frames[0]["replay_evidence"][history] = [{"old": "original"}]
    frames[1]["replay_evidence"][history].insert(0, {"old": "changed"})
    with pytest.raises(ValueError, match="history prefix changed"):
        prove(frames)


def max_hp_frames():
    before, after, source = healing_frames(hp=40, maximum=50, healed=50, requested="10")
    receipt = after["replay_evidence"]["player_heals"][0]
    receipt.update(max_hp=60, max_hp_cursor=1, room_type="Event", room_kind="EVENT.SOME_EVENT")
    hp_write = after["replay_evidence"]["player_hp_changes"][0]
    hp_write.update(room_type="Event", room_kind="EVENT.SOME_EVENT")
    after["player"]["max_hp"] = 60
    after["replay_evidence"]["player_max_hp_changes"] = [
        {**hp_write, "before": 50, "after": 60, "delta": 10, "hp_cursor": 0}
    ]
    return before, after, source


def test_maximum_change_is_proved_from_native_write_without_event_specific_formula():
    before, after, source = max_hp_frames()
    receipt = prove((before, after, source), exact=True)
    assert prove_max_hp_change(before, after, receipt, maximum=50) == 60


@pytest.mark.parametrize("fault", ["round_trip", "foreign", "late_write", "wrong_cursor"])
def test_maximum_change_must_be_one_owned_write_before_healing(fault):
    before, after, _ = max_hp_frames()
    receipt = after["replay_evidence"]["player_heals"][0]
    rows = after["replay_evidence"]["player_max_hp_changes"]
    if fault == "round_trip":
        rows[:] = [
            dict(rows[0], after=70, delta=20),
            dict(rows[0], cursor=1, before=70, after=60, delta=-10),
        ]
    elif fault == "foreign":
        rows[0]["player_ref"] = "other-player"
    elif fault == "late_write":
        rows[0]["hp_cursor"] = 1
    else:
        receipt["max_hp_cursor"] = 0
    with pytest.raises(ValueError):
        prove_max_hp_change(before, after, receipt, maximum=50)
