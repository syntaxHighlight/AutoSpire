import json
from pathlib import Path

import pytest

from game.actions import ActionSpace
from game.observation import ProtocolError


def fixture():
    return json.loads((Path(__file__).parents[2] / "fixtures/protocol/combat-actions.json").read_text())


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


def test_public_action_roles_survive_native_command_and_structure_roundtrip() -> None:
    from game.action_structure import ActionStructure

    raw = fixture()['before']
    raw['autospire']['action_ir_schema'] = 'autospire-action-ir-v1'
    for entry in raw['autospire']['legal_actions']:
        entry['parameters'] = [
            {'role': role, 'ref': ref}
            for role, ref in zip(('source', 'target'), entry['tokens'][1:])]
    space = ActionSpace.from_response(raw)
    restored = ActionSpace.from_structure(ActionStructure.from_dict(space.structure.to_dict()))
    action = next(tokens for tokens in space.commands if len(tokens) == 3)
    parameters = restored.structure.parameters_for(action)
    assert [(item.role, item.reference) for item in parameters] == [
        ('source', action[1]), ('target', action[2])]
    assert restored.command(action, revision=restored.revision) == space.commands[action]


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


def test_cancelable_selection_allows_empty_but_not_partial_required_set():
    raw = fixture()["before"]
    raw["decision"] = "card_select"
    raw["autospire"]["legal_actions"] = []
    raw["autospire"]["prompt"] = {
        "kind": "card_select",
        "min_select": 2,
        "max_select": 2,
        "cancelable": True,
        "candidates": [{"ref": "card-a", "index": 0}, {"ref": "card-b", "index": 1}],
    }
    space = ActionSpace.from_response(raw)
    assert "finish" in space.options(("select_cards",))
    assert "finish" not in space.options(("select_cards", "card-a"))
    command = space.command(("select_cards", "finish"), revision=space.revision)
    assert command["args"] == {"indices": ""}
    assert space.tokens(command, revision=space.revision) == ("select_cards", "finish")
    with pytest.raises(ProtocolError):
        space.command(("select_cards", "card-a", "finish"), revision=space.revision)


def test_command_to_tokens_roundtrip_including_ordered_selection():
    raw = fixture()["before"]
    space = ActionSpace.from_response(raw)
    for tokens, command in space.commands.items():
        assert space.tokens(command, revision=space.revision) == tokens
    raw["decision"] = "card_select"
    raw["autospire"]["legal_actions"] = []
    raw["autospire"]["prompt"] = {
        "kind": "card_select",
        "min_select": 0,
        "max_select": 2,
        "candidates": [{"ref": "card-a", "index": 0}, {"ref": "card-b", "index": 1}],
    }
    space = ActionSpace.from_response(raw)
    for tokens in [("select_cards", "finish"), ("select_cards", "card-b", "card-a", "finish")]:
        command = space.command(tokens, revision=space.revision)
        assert space.tokens(command, revision=space.revision) == tokens
    with pytest.raises(ProtocolError, match="stale"):
        space.tokens(command, revision="old")


def test_all_protocol_fixture_legal_commands_roundtrip_even_without_demonstrations():
    from policy.contracts import SYMBOLS

    checked = 0

    def visit(value):
        nonlocal checked
        if isinstance(value, dict):
            extension = value.get("autospire", {})
            if ("decision" in value and "legal_actions" in extension
                    and extension.get("schema") in {
                        "autospire-observation-v1", "autospire-observation-v2",
                    }):
                space = ActionSpace.from_response(value)
                for tokens, command in space.commands.items():
                    assert tokens[0] in SYMBOLS
                    assert space.tokens(command, revision=space.revision) == tokens
                    assert space.command(tokens, revision=space.revision) == command
                    checked += 1
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    for path in (Path(__file__).parents[2] / "fixtures").rglob("*.json"):
        visit(json.loads(path.read_text()))
    assert checked > 100


def test_unordered_native_input_is_accepted_and_normalized_without_weakening_legality() -> None:
    from game.actions import CardSelection

    space = ActionSpace('set', {}, CardSelection(
        {'a': 10, 'z': 2}, 2, 2, True, selection_order='unordered'))
    command = {'cmd': 'action', 'action': 'select_cards', 'args': {'indices': '10,2'}}
    assert space.tokens(command, revision='set') == ('select_cards', 'z', 'a', 'finish')
    for indices in ('10,10', '10', '99,2'):
        with pytest.raises(ProtocolError):
            space.tokens({**command, 'args': {'indices': indices}}, revision='set')
    assert space.tokens({**command, 'args': {'indices': ''}}, revision='set') == (
        'select_cards', 'finish')
