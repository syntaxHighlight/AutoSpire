import json
from copy import deepcopy
from pathlib import Path

from autospire.game.actions import ActionSpace
from autospire.game.observation import ObservationAdapter


def sample():
    return json.loads((Path(__file__).parents[1] / "fixtures/protocol/map.json").read_text())


def test_map_selection_and_graph_are_stable_under_node_reordering():
    fixture = sample()
    raw = fixture["before"]
    adapter = ObservationAdapter(game_build="24724944", ascension=0)
    observation = adapter.encode(raw)
    space = ActionSpace.from_response(raw)
    command = space.command(tuple(fixture["action"]), revision=space.revision)
    chosen = next(n for n in raw["autospire"]["map"] if n["ref"] == fixture["action"][1])
    assert command["args"] == {"row": chosen["row"], "col": chosen["col"]}
    assert fixture["after"]["decision"] == "combat_play"
    reordered = deepcopy(raw)
    reordered["autospire"]["map"].reverse()
    for node in reordered["autospire"]["map"]:
        node["secret_encounter"] = "FUTURE_HIDDEN_MONSTER"
    assert adapter.encode(reordered) == observation
    assert any(r.kind == "map_edge" for r in observation.relations)


def test_last_normal_row_connects_to_boss():
    nodes = sample()["before"]["autospire"]["map"]
    boss = next(n for n in nodes if n["kind"] == "Boss")
    normal = [n for n in nodes if n["kind"] != "Boss"]
    last_row = max(n["row"] for n in normal)
    for node in normal:
        if node["row"] == last_row:
            assert boss["ref"] in node["children"]
