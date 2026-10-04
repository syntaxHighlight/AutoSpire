"""Capture native Scroll Boxes pickup, selection, and the resulting deck."""

import argparse
import json
from pathlib import Path

from autospire.actions import ActionSpace
from autospire.engine import EngineClient
from autospire.observation import ObservationAdapter
from autospire.provenance import engine_provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with EngineClient(args.engine, allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "autospire-probe-01",
                "ascension": 0,
            }
        )
        state = client.request(
            {"cmd": "action", "action": "choose_option", "args": {"option_index": 0}}
        )
        assert state["decision"] == "map_select"
        before = client.request({"cmd": "autospire_debug_obtain_relic", "relic": "SCROLL_BOXES"})
        assert before["decision"] == "bundle_select", before["decision"]
        space = ActionSpace.from_response(before)
        prefix = next(iter(space.commands))
        after = client.submit(prefix, revision=space.revision)
        adapter = ObservationAdapter(game_build="24724944", ascension=0)
        adapter.encode(before)
        adapter.encode(after)
        selected = next(
            b for b in before["autospire"]["prompt"]["candidates"] if b["ref"] == prefix[1]
        )
        deck = {c["ref"] for c in after["autospire"]["cards"] if c["zone"] == "deck"}
        assert set(selected["cards"]) <= deck
    args.output.write_text(
        json.dumps(
            {
                "provenance": {
                    "game_build": "24724944",
                    "ascension": 0,
                    "runtime": "9.0.20",
                    "seed": "autospire-probe-01",
                    **engine_provenance(args.engine),
                    "scenario": "Neow option0 then debug native Scroll Boxes obtain; not a natural run",
                },
                "before": before,
                "action": prefix,
                "after": after,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    print("bundle_select ->", after["decision"], "; chosen pack added to deck")


if __name__ == "__main__":
    main()
