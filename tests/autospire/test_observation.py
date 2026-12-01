from copy import deepcopy

import pytest

from autospire import observation as projector
from autospire.actions import BoundActions
from autospire.identity import canonical_json
from autospire.json_types import JSONObject
from autospire.observation import (
    ObservationProjectionError,
    absent,
    at,
    known,
    project_model_observation,
    project_observation,
    project_sections,
    validate_model_observation,
)
from autospire.publication import Publication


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


def test_model_groups_by_structured_facts_but_preserves_selection_routes() -> None:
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
    display = project_observation(frame)
    model = project_observation(frame, model_view=True)
    display_groups = at(display, "player", "deck", "value", "value", "groups")
    model_groups = at(model, "player", "deck", "value", "value", "groups")
    assert isinstance(display_groups, list) and len(display_groups) == 2
    assert isinstance(model_groups, list) and len(model_groups) == 1
    assert at(model_groups[0], "count") == 2
    assert at(model, "scene", "selection", "candidates") == [
        {"kind": "reference", "key": "second"}, {"kind": "reference", "key": "first"},
    ]
    assert isinstance(refs := model["card_refs"], list)
    assert [(at(row, "key"), at(row, "group"), at(row, "display_position")) for row in refs] == [
        ("second", 0, known(1)), ("first", 0, known(0)),
    ]
    assert b"display title" in canonical_json(display)
    assert b"display title" not in canonical_json(model)
    validate_model_observation(model)
    publication = Publication.from_frame(deepcopy(frame))
    previous_deck = at(model, "player", "deck")
    assert isinstance(previous_deck, dict)
    prior = project_sections(publication, BoundActions.bind(publication), model_view=True)
    reused = project_sections(
        publication, BoundActions.bind(publication), model_view=True, previous_model_deck=prior.model_deck,
    )
    assert reused.player["deck"] is prior.player["deck"]
    assert reused.canonical() == model


def test_model_card_group_keys_match_canonical_json(monkeypatch: pytest.MonkeyPatch) -> None:
    def card(ref: str, amount: str, upgrade: int) -> JSONObject:
        stats: list[JSONObject] = [
            {
                "namespace": "sts2.dynamic_vars", "field_key": '值😀\x00\u2028"',
                "native_type": "Test.Decimal", "scope": "instance_base", "source_ref": ref,
                "availability": "known", "value": amount,
            },
            {
                "namespace": "sts2.dynamic_vars", "field_key": "Available", "native_type": "System.Boolean",
                "scope": "instance", "source_ref": ref, "availability": "known", "value": "1",
                "metadata": {"value_kind": "boolean"},
            },
        ]
        return {"ref": ref, "kind": "CARD.BASH", "zone": "deck", "upgrade": upgrade, "stats": stats}

    frame = _frame("game_over", {"victory": True}, {"cards": [
        card("c1", "0.125", 1), card("c2", "-0.125", 0), card("c3", "-0.1250", 0),
    ]})
    optimized = project_observation(frame, model_view=True)
    group_key = projector._model_card_group_key

    def checked_key(description: JSONObject, views: JSONObject) -> bytes:
        expected = projector._card_group_key(description, views)
        assert group_key(description, views) == expected
        return expected

    monkeypatch.setattr(projector, "_model_card_group_key", checked_key)
    assert project_observation(frame, model_view=True) == optimized
    groups = at(optimized, "player", "deck", "value", "value", "groups")
    assert isinstance(groups, list) and sorted(at(group, "count") for group in groups) == [1, 2]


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


def test_model_inspections_keep_structured_tips_and_drop_display_markup() -> None:
    source: JSONObject = {"inspections": known([
        {"kind": "detail", "subject": {"kind": "scene"}, "content": "display details"},
        {"kind": "tooltip", "source": "event_option_focus", "complete": True, "tips": [
            {"kind": "text", "content": "display text"},
            {"kind": "card", "card": {"definition": known("CARD.BASH"), "face": known("display card"),
                                     "parameters": {"instance_base": known([{"value_kind": "audit_text"}])}}},
        ]},
        {"kind": "detail", "subject": {"kind": "object", "key": "relic"},
         "content": "display relic", "shop_relic": {"visibility": "visible", "rarity": "Rare"}},
    ])}
    result = project_model_observation(source)
    expected = known([
        {"kind": "tooltip", "source": "event_option_focus", "complete": True,
         "tips": [{"kind": "card", "card": {"definition": known("CARD.BASH"), "parameters": {"instance_base": absent()}}}]},
        {"kind": "detail", "subject": {"kind": "object", "key": "relic"},
         "shop_relic": {"visibility": "visible", "rarity": "Rare"}},
    ])
    assert result == {"inspections": expected}
    assert project_model_observation(result) is result
    with pytest.raises(ObservationProjectionError, match="presentation data"):
        validate_model_observation(source)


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
            "block": 1, "intents": [{"type": "Attack", "damage": 3, "hits": 2, "total_damage": 6}],
        }],
        "effects": [{"owner": "shown", "kind": "POWER.POISON_POWER", "stack_type": "Counter", "amount": 0}],
        "pets": [{"ref": "dead", "kind": "MONSTER.OSTY", "alive": False, "hp_visibility": "dead", "hp": None, "max_hp": None}],
        "cards": [
            {"ref": "private-alpha", "zone": "draw", "kind": "CARD.BASH", "rarity": "Basic", "cost_kind": "x", "cost": 12},
            {"ref": "private-beta", "zone": "draw", "kind": "CARD.BASH", "rarity": "Basic", "cost_kind": "x", "cost": 30},
        ],
        "legal_actions": [{"command": {"cmd": "action", "action": "end_turn", "args": {}}, "parameters": []}],
    })
    observation = project_observation(frame, model_view=True)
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

    hidden["hp"] = 99
    with pytest.raises(ObservationProjectionError, match="hidden creature health bar"):
        project_observation(frame)
