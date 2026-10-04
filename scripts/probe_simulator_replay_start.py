"""Check a public v7 replay's first decision against sts2-simulator.

Run in the simulator's isolated Python environment. This is an initialization
gate, not a full replay importer: mismatched runs must not submit actions.
The report excludes the seed and recorder/account metadata.
"""

import argparse
import gzip
import hashlib
import importlib.metadata
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.replay.read_bytes()
    if raw.startswith(b"\x1f\x8b"):
        raw = gzip.decompress(raw)
    rows = [json.loads(line) for line in raw.splitlines()]
    header = rows[0]
    assert header["t"] == "header" and header["replay_version"] == 7
    assert header["player_count"] == 1 and header["game_mode"] == "standard"
    assert header["modifiers"] == []
    decision = next(row for row in rows if row["t"] == "decision")
    assert decision["event_id"] == "NEOW" and decision["decision_type"] == "event"
    prefix = [row for row in rows if row["s"] < decision["s"]]
    assert not any(row["t"] in {"resume", "remap", "gap", "outcome"} for row in prefix)

    from sts2_env.datawash.patch import OVERRIDE_PATH, install_engine_fixes
    from sts2_env.run.run_manager import RunManager

    install_engine_fixes()  # Public README's recommended initialization.
    manager = RunManager(
        seed=header["seed"],  # Preserve the original string, without numeric conversion.
        character_id=header["character"].title(),
        ascension_level=header["ascension"],
        start_with_neow=True,
    )
    player = manager.run_state.player
    checks = []

    def compare(field, expected, actual):
        checks.append(
            {"field": field, "expected": expected, "actual": actual, "equal": expected == actual}
        )

    compare("decision_phase", "EVENT", manager.phase)
    compare("starting_max_hp", header["starting_max_hp"], player.max_hp)
    hp_rows = [row for row in prefix if row["t"] == "hp" and row["dst"] == "player"]
    assert hp_rows, "Replay does not establish HP before its first decision"
    compare("decision_player_hp", hp_rows[-1]["hp"], player.current_hp)
    compare(
        "starting_deck_multiset",
        sorted([[card["id"], card["up"]] for card in header["starting_deck"]]),
        sorted([[card.card_id.name, int(card.upgraded)] for card in player.deck]),
    )
    expected_options = [option["grants_relic"] for option in decision["options"]]
    # The public action IDs are generic positive_1/positive_2/cursed. Resolve
    # their semantic identity from Neow's generated choices, never by index alone.
    actions = manager.get_available_actions()
    actual_options = [manager._event_model._choices[action["option_id"]] for action in actions]
    compare("neow_relic_options", expected_options, actual_options)
    outcome = next(
        row for row in rows
        if row["t"] == "outcome" and row["decision_id"] == decision["decision_id"]
    )
    chosen_relic = decision["options"][outcome["option_index"]]["grants_relic"]
    compare("recorded_choice_available", True, chosen_relic in actual_options)

    map_row = next(row for row in prefix if row["t"] == "map")
    expected_map = {
        node["coord"]: {"kind": node["kind"], "children": sorted(node["children"])}
        for node in map_row["nodes"]
    }
    actual_map = {
        f"{point.col},{point.row}": {
            "kind": point.point_type.name.lower().replace("_", ""),
            "children": sorted(f"{child.col},{child.row}" for child in point.children),
        }
        for point in manager.run_state.map.all_points()
    }
    differing = [
        coord for coord in sorted(expected_map.keys() | actual_map.keys())
        if expected_map.get(coord) != actual_map.get(coord)
    ]
    map_check = {
        "field": "initial_map", "equal": not differing,
        "expected_nodes": len(expected_map), "actual_nodes": len(actual_map),
        "differing_coordinates": len(differing),
    }
    if differing:
        coord = differing[0]
        map_check["first_difference"] = {
            "coord": coord, "expected": expected_map.get(coord), "actual": actual_map.get(coord)
        }
    checks.append(map_check)
    matched = all(check["equal"] for check in checks)
    report = {
        "scope": "initialization_before_first_neow_action",
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "game_build": header["build_id_full"],
        "character": header["character"], "ascension": header["ascension"],
        "decision_sequence": decision["s"], "actions_submitted": 0,
        "numeric_v01110_overrides_present": OVERRIDE_PATH.exists(),
        "simulator_version": importlib.metadata.version("sts2-simulator"),
        "status": "initialization_matches" if matched else "initialization_mismatch",
        "checks": checks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"status": report["status"], "checks": checks}, indent=2))
    return 0 if matched else 1


if __name__ == "__main__":
    raise SystemExit(main())
