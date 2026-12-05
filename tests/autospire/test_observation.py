from copy import deepcopy

import pytest

from autospire.identity import canonical_json
from autospire.json_types import JSONObject
from autospire.observation import (
    ObservationProjectionError,
    absent,
    at,
    known,
    project_observation,
)


def _frame(phase: str, extra: JSONObject | None = None, extensions: JSONObject | None = None) -> JSONObject:
    return {
        "type": "decision",
        "decision": phase,
        "player": {"hp": 70, "max_hp": 80, "block": 0, "gold": 0, "max_potion_count": 3, "deck": []},
        "context": {"act": 1, "floor": 0, "ascension": 0, "room_type": "Map"},
        "autospire": {
            "schema": "autospire-observation-v5",
            "action_ir_schema": "autospire-action-ir-v2",
            "revision": "observation-fixture",
            "character": "CHARACTER.IRONCLAD",
            "cards": [], "enemies": None, "effects": [], "relics": [], "potions": [], "map": [], "legal_actions": [],
            **(extensions or {}),
        },
        **(extra or {}),
    }


def test_canonical_deck_preserves_card_faces_and_selection_routes() -> None:
    frame = _frame("card_select", {
        "player": {
            "hp": 70, "max_hp": 80, "deck": [
                {"id": "CARD.BASH", "name": "First display title", "description": "Rendered first card"},
                {"id": "CARD.BASH", "name": "Second display title", "description": "Rendered second card"},
            ],
        },
    }, {
        "cards": [
            {"ref": "first", "zone": "deck", "kind": "CARD.BASH", "rarity": "Basic", "upgrade": 0},
            {"ref": "second", "zone": "deck", "kind": "CARD.BASH", "rarity": "Basic", "upgrade": 0},
        ],
        "prompt": {
            "kind": "card_select", "min_select": 1, "max_select": 1, "allow_repeated": False,
            "selection_ui": "grid", "selection_order_schema": "autospire-selection-order-v3",
            "selection_order": "unordered", "parameter_role": "selected", "cancelable": False,
            "candidates": [{"ref": "second", "index": 0}, {"ref": "first", "index": 1}],
        },
    })
    observation = project_observation(frame)
    groups = at(observation, "player", "deck", "value", "value", "groups")
    assert isinstance(groups, list) and [at(group, "count") for group in groups] == [1, 1]
    assert at(observation, "scene", "selection", "candidates") == [
        {"kind": "reference", "key": "second"}, {"kind": "reference", "key": "first"},
    ]
    assert isinstance(refs := observation["card_refs"], list)
    assert [(at(row, "key"), at(row, "display_position")) for row in refs] == [
        ("second", known(1)), ("first", known(0)),
    ]
    assert {at(row, "group") for row in refs} == {0, 1}
    rendered = canonical_json(observation)
    assert b"First display title" in rendered and b"Second display title" in rendered


def test_map_cross_checks_query_edges_and_retains_only_public_graph() -> None:
    node = {"ref": "m1", "row": 1, "col": 2, "kind": "Boss", "visited": False, "current": False,
            "quest_marker_visible": True, "encounter_id": "ENCOUNTER.FIRST", "children": [], "hidden_seed": "PRIVATE"}
    start = {"ref": "m0", "row": 0, "col": 3, "kind": "Ancient", "visited": False, "current": False,
             "ancient_icon_id": "EVENT.NEOW", "quest_marker_visible": False, "children": ["m1"]}
    context: JSONObject = {"act": 1, "floor": 0, "room_type": "Map"}
    frame = _frame("map_select", {"context": context}, {"map": [start, node], "legal_actions": [{
        "command": {"cmd": "action", "action": "select_map_node", "args": {"row": 0, "col": 3}},
        "parameters": [{"role": "map_node", "ref": "m0"}],
    }]})
    point: JSONObject = {"row": 1, "col": 2}
    query_start: JSONObject = {"row": 0, "col": 3, "type": "Ancient", "visited": False, "current": False,
                              "ancient_icon_id": "EVENT.NEOW", "quest_marker_visible": False, "children": [point]}
    query_boss: JSONObject = {"row": 1, "col": 2, "type": "Boss", "visited": False, "current": False,
                             "quest_marker_visible": True, "children": [], "id": "FIRST", "name": "First Boss"}
    query: JSONObject = {"type": "map", "context": context, "current_coord": None, "start": query_start,
                         "rows": [[query_start], [query_boss]], "boss": query_boss}
    observation = project_observation(frame, map_query=query)
    assert at(observation, "scene", "map", "value", "current") == known(None)
    assert at(observation, "scene", "map", "value", "quest_markers") == known([point])
    assert b"PRIVATE" not in canonical_json(observation)
    assert isinstance(inspections := at(observation, "inspections", "value"), list)
    assert at(inspections[-1], "subject") == {"kind": "map_node", "position": point}

    changed = deepcopy(query)
    changed["context"] = {**context, "floor": 5}
    with pytest.raises(ObservationProjectionError, match="map query disagrees"):
        project_observation(frame, map_query=changed)
    query_start["children"] = []
    with pytest.raises(ObservationProjectionError, match="edge disagrees"):
        project_observation(frame, map_query=query)


def test_combat_preserves_visibility_zero_and_private_draw_positions() -> None:
    hidden: JSONObject = {"ref": "hidden", "index": 0, "kind": "MONSTER.HIDDEN", "hp_visibility": "hidden",
                          "hp": None, "max_hp": None, "block": 0, "slot": None,
                          "intents": [{"type": "Attack", "damage": 4}]}
    frame = _frame("combat_play", {"energy": 3, "max_energy": 3, "round": 1, "draw_pile_count": 2}, {
        "combat_pile_inspection": "available",
        "visible_queue": [],
        "stars": None,
        "enemies": [hidden, {
            "ref": "shown", "index": 1, "kind": "MONSTER.SHOWN", "hp_visibility": "numbers", "hp": 4, "max_hp": 9,
            "block": 1, "intents": [{"type": "Attack", "damage": 3, "hits": 2, "total_damage": 6},
                                    {"type": "StatusCard", "card_count": 2}, {"type": "Debuff"}],
        }],
        "effects": [{"owner": "shown", "kind": "POWER.POISON_POWER", "stack_type": "Counter", "amount": 0}],
        "pets": [{"ref": "dead", "kind": "MONSTER.OSTY", "alive": False, "hp_visibility": "dead", "hp": None, "max_hp": None}],
        "cards": [
            {"ref": "attacking-card", "index": 0, "zone": "hand", "kind": "CARD.BASH", "damage_by_target": [
                {"target_index": 1, "target_ref": "shown", "damage": 3, "repeat": 2, "total_damage": 6},
            ]},
            {"ref": "private-alpha", "zone": "draw", "kind": "CARD.BASH", "rarity": "Basic", "cost_kind": "x", "cost": 12},
            {"ref": "private-beta", "zone": "draw", "kind": "CARD.BASH", "rarity": "Basic", "cost_kind": "x", "cost": 30},
        ],
        "legal_actions": [{"command": {"cmd": "action", "action": "end_turn", "args": {}}, "parameters": []}],
    })
    observation = project_observation(frame)
    combat = at(observation, "player", "combat", "value")
    assert at(combat, "stars") == {"state": "not_applicable"}
    assert at(combat, "orb_slots") == absent()
    assert at(combat, "pile_counts", "draw") == known(2)
    assert at(combat, "draw", "value", "sequence") == {"state": "unknown"}
    assert at(combat, "draw", "value", "display_order") == known([0, 0])
    assert b"private-" not in canonical_json(observation)
    enemies = at(observation, "scene", "battle", "value", "enemies", "value")
    assert isinstance(enemies, list)
    assert at(enemies[0], "hp") == {"state": "unknown"}
    assert at(enemies[0], "slot") == known(None)
    powers = at(enemies[1], "powers", "value")
    assert isinstance(powers, list) and at(powers[0], "amount") == known(0)
    assert at(enemies[1], "hp") == known(4)
    intents = at(enemies[1], "intents", "value")
    assert isinstance(intents, list)
    attack, status, debuff = intents
    assert at(attack, "hits") == known(2)
    assert at(status, "status_card_count") == known(2)
    assert at(debuff, "kind") == known("Debuff")
    hand = at(combat, "hand", "value")
    assert isinstance(hand, list)
    previews = at(hand[0], "description", "previews", "value")
    assert isinstance(previews, list)
    preview, = previews
    assert at(preview, "attack_summary", "value", "hits") == known(2)

    hidden["hp"] = 99
    with pytest.raises(ObservationProjectionError, match="hidden creature health bar"):
        project_observation(frame)
    hidden["hp"] = None
    wire = frame["autospire"]
    assert isinstance(wire, dict)
    wire["combat_pile_inspection"] = "blocked"
    with pytest.raises(ObservationProjectionError, match="combat pile rows require a published inspection window"):
        project_observation(frame)
