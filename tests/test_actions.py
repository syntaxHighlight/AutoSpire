import json
from pathlib import Path

import pytest

from autospire.actions import ActionSpace
from autospire.observation import ProtocolError


def fixture():
    return json.loads((Path(__file__).parent / "fixtures/combat-actions.json").read_text())


def test_prefixes_use_instances_and_reject_stale_or_incomplete_commands():
    raw = fixture()["before"]
    space = ActionSpace.from_response(raw)
    assert "play_card" in space.options(())
    first = next(c for c in raw["autospire"]["cards"] if c["zone"] == "hand" and c["index"] == 0)
    target = raw["autospire"]["enemies"][0]
    prefix = ("play_card", first["ref"])
    assert target["ref"] in space.options(prefix)
    assert space.command((*prefix, target["ref"]), revision=space.revision) == {
        "cmd": "action",
        "action": "play_card",
        "args": {"card_index": 0, "target_index": 0},
    }
    with pytest.raises(ProtocolError, match="incomplete"):
        space.command(prefix, revision=space.revision)
    with pytest.raises(ProtocolError, match="stale"):
        space.command((*prefix, target["ref"]), revision="previous")
    with pytest.raises(ProtocolError, match="illegal"):
        space.options((*prefix, "nonexistent-target"))
    assert space.command(("end_turn",), revision=space.revision)["action"] == "end_turn"


def test_multiselect_updates_candidates_without_enumerating_combinations():
    raw = fixture()["before"]
    raw["decision"] = "card_select"
    raw["autospire"]["legal_actions"] = []
    raw["autospire"]["prompt"] = {
        "kind": "card_select",
        "min_select": 1,
        "max_select": 2,
        "candidates": [{"ref": "card-a", "index": 0}, {"ref": "card-b", "index": 1}],
    }
    space = ActionSpace.from_response(raw)
    assert space.options(()) == ("select_cards",)
    assert space.options(("select_cards",)) == ("card-a", "card-b")
    assert space.options(("select_cards", "card-b")) == ("card-a", "finish")
    assert space.options(("select_cards", "card-b", "card-a")) == ("finish",)
    assert space.command(
        ("select_cards", "card-b", "card-a", "finish"), revision=space.revision
    ) == {"cmd": "action", "action": "select_cards", "args": {"indices": "1,0"}}
    for prefix in [
        ("select_cards", "finish"),
        ("select_cards", "card-a", "card-a"),
        ("select_cards", "missing"),
    ]:
        with pytest.raises(ProtocolError):
            space.options(prefix)
    with pytest.raises(ProtocolError, match="stale"):
        space.command(("select_cards", "card-a", "finish"), revision="old")


def test_optional_empty_selection_and_raw_command_validation():
    raw = fixture()["before"]
    raw["decision"] = "card_select"
    raw["autospire"]["legal_actions"] = []
    raw["autospire"]["prompt"] = {
        "kind": "card_select",
        "min_select": 0,
        "max_select": 3,
        "candidates": [],
    }
    space = ActionSpace.from_response(raw)
    assert space.options(("select_cards",)) == ("finish",)
    command = space.command(("select_cards", "finish"), revision=space.revision)
    space.validate_command(command)
    with pytest.raises(ProtocolError):
        space.validate_command(
            {"cmd": "action", "action": "select_cards", "args": {"indices": "0"}}
        )
    raw["autospire"]["prompt"]["min_select"] = 1
    with pytest.raises(ProtocolError, match="bounds"):
        ActionSpace.from_response(raw)
