import base64

import pytest

from autospire.actions import BoundActions, CompleteAction
from autospire.engine.card_parameters import (
    ObservationProjectionError,
    read_card_columns,
)
from autospire.engine.transport import decode_payload, encode_frame
from autospire.json_types import JSONObject, JSONValue
from autospire.observation import project_observation
from autospire.publication import Publication


def _columns() -> JSONObject:
    return {
        "name": ["Damage", "WillPlay", "Title", "Delta"],
        "type": ["Native.Damage", "Native.Bool", "Native.Text", "System.Int32"],
        "field": [0, 0, 0, 0, 1, 2, 3],
        "tags": base64.b64encode(bytes([0, 1, 2, 4, 8, 16, 0])).decode(),
        "target": [None, None, None, "e", None, None, None],
        "value": [None, "123456789.000000000000001", "0.50", "-3.75", "0", "inspection only", "0"],
    }


def _frame(compact: bool, *, selection: str | None = None) -> JSONObject:
    def row(
        name: str, native_type: str, scope: str, value: str | None, *, target: str | None = None,
        preview: str = "none", metadata: JSONObject | None = None,
    ) -> JSONObject:
        return {
            "namespace": "sts2.dynamic_vars", "field_key": name, "native_type": native_type, "scope": scope,
            "source_ref": "c", "target_ref": target, "preview_kind": preview, "value": value,
            "availability": "not_applicable" if name == "Title" else "unknown" if value is None else "known",
            "metadata": metadata,
        }
    card: JSONObject = {"ref": "c", "index": 0, "zone": "hand", "kind": "CARD.BASH", "can_play": True}
    if compact:
        card["parameter_columns_v1"] = _columns()
    else:
        card["stats"] = [
            row("Damage", "Native.Damage", "instance_base", None),
            row("Damage", "Native.Damage", "canonical", "123456789.000000000000001"),
            row("Damage", "Native.Damage", "untargeted_preview", "0.50", preview="normal"),
            row("Damage", "Native.Damage", "targeted_preview", "-3.75", target="e", preview="multi_creature_targeting"),
            row("WillPlay", "Native.Bool", "instance_base", "0", metadata={"value_kind": "boolean"}),
            row("Title", "Native.Text", "instance_base", None, metadata={"value_kind": "text", "text_value": "inspection only"}),
            row("Delta", "System.Int32", "instance_base", "0"),
        ]
    other_card: JSONObject = {"ref": "d", "index": 1, "zone": "hand", "kind": "CARD.DEFEND_IRONCLAD"}
    if compact:
        other_card["parameter_columns_v1"] = {"name": [], "type": [], "field": [], "tags": "", "target": [], "value": []}
    else:
        other_card["stats"] = []
    wire: JSONObject = {
        "schema": "autospire-observation-v5", "action_ir_schema": "autospire-action-ir-v2",
        "revision": "r", "cards": [card, other_card], "enemies": [{"index": 0, "ref": "e", "kind": "MONSTER.FIXTURE"}],
        "potions": [], "effects": [], "relics": [], "map": [], "combat_pile_inspection": "available",
        "legal_actions": [
            {"command": {"cmd": "action", "action": "end_turn", "args": {}}, "parameters": []},
            {"command": {"cmd": "action", "action": "play_card", "args": {"card_index": 0, "target_index": 0}},
             "parameters": [{"role": "source", "ref": "c"}, {"role": "target", "ref": "e"}]},
        ],
    }
    if compact:
        wire["card_parameter_format"] = "columns_v1"
    if selection is not None:
        ordered = selection == "ordered"
        wire["legal_actions"] = []
        wire["prompt"] = {
            "kind": "card_select", "min_select": 0 if ordered else 2, "max_select": 2,
            "cancelable": not ordered, "allow_repeated": False, "selection_order": selection,
            "selection_ui": "hand" if ordered else "grid", "parameter_role": "selected",
            "selection_order_schema": "autospire-selection-order-v3",
            "candidates": [{"ref": "c", "index": 0}, {"ref": "d", "index": 1}],
        }
    return {"type": "decision", "decision": "card_select" if selection else "combat_play", "player": {},
            "context": {"room_type": "Monster"}, "autospire": wire}


@pytest.mark.parametrize("selection", [None, "ordered", "unordered"])
def test_columns_preserve_public_scene_and_bound_routes(selection: str | None) -> None:
    publications = [Publication(_frame(compact, selection=selection)) for compact in (False, True)]
    reference, compact = [BoundActions.bind(pub) for pub in publications]
    for model in (False, True):
        observations = [project_observation(pub, binding, model_view=model)
                        for pub, binding in zip(publications, (reference, compact), strict=True)]
        assert observations[0] == observations[1]
    assert reference.actions == compact.actions
    assert reference.space is not None and compact.space is not None
    actions = [CompleteAction("choose", control="submit", selected=keys) for keys in ((), ("c", "d"), ("d", "c"))]
    actions += [CompleteAction("choose", control="cancel"), CompleteAction("use", source="c", target="e")]
    assert [compact.route(a, "r") for a in actions] == [reference.route(a, "r") for a in actions]
    if selection == "ordered":
        assert compact.route(actions[0], "r") == {"cmd": "action", "action": "select_cards", "args": {"indices": ""}}
        assert compact.route(actions[2], "r") == {"cmd": "action", "action": "select_cards", "args": {"indices": "1,0"}}
    elif selection == "unordered":
        assert compact.route(actions[3], "r") == {"cmd": "action", "action": "select_cards", "args": {"indices": ""}}
        assert compact.route(actions[0], "r") is None


@pytest.mark.parametrize(("key", "bad"), [
    ("field", [0]), ("field", [9] * 7), ("field", [False] * 7), ("tags", "?"), ("tags", "BwcHBwcHBw=="),
    ("target", [None] * 7), ("value", [None] * 7), ("value", ["3.141592653589793238462643383279"] * 7),
])
def test_invalid_parameter_columns_are_rejected(key: str, bad: JSONValue) -> None:
    columns = _columns()
    columns[key] = bad
    with pytest.raises(ObservationProjectionError):
        read_card_columns(columns)


def test_orphan_target_missing_column_and_private_pile_are_rejected() -> None:
    frame = _frame(True)
    wire = frame["autospire"]
    assert isinstance(wire, dict) and isinstance(wire["cards"], list)
    card = wire["cards"][0]
    assert isinstance(card, dict)
    columns = card["parameter_columns_v1"]
    assert isinstance(columns, dict)
    targets = columns["target"]
    assert isinstance(targets, list)
    targets[3] = "hidden"
    with pytest.raises(ObservationProjectionError, match="public creature"):
        project_observation(frame)
    targets[3] = "e"
    actions = wire["legal_actions"]
    assert isinstance(actions, list)
    wire["legal_actions"] = actions[:1]
    card["zone"] = "draw"
    with pytest.raises(ObservationProjectionError, match="outside the public hand"):
        project_observation(frame)
    card["zone"] = "hand"
    del card["parameter_columns_v1"]
    with pytest.raises(ObservationProjectionError, match="published format"):
        project_observation(frame)


def test_column_indices_survive_the_normal_struct_wire() -> None:
    frame = _frame(True)
    encoded = encode_frame(frame)
    start = next(index + 1 for index, byte in enumerate(encoded) if byte < 128)
    decoded = decode_payload(encoded[start:])
    assert project_observation(decoded) == project_observation(frame)
