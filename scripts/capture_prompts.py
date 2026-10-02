"""Capture a bounded, controlled Gambler's Brew selection and its resulting state."""

import argparse
import hashlib
import json
from pathlib import Path

from autospire.actions import ActionSpace
from autospire.engine import EngineClient
from autospire.observation import ObservationAdapter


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
                "seed": "autospire-prompts-06",
                "ascension": 0,
            }
        )
        client.request({"cmd": "set_player", "potions": ["GAMBLERS_BREW"]})
        combat = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK"}
        )
        potion = combat["autospire"]["potions"][0]["ref"]
        before = client.submit(("use_potion", potion), revision=combat["autospire"]["revision"])
        space = ActionSpace.from_response(before)
        assert space.selection is not None
        # Select two distinct instances of the same card kind where available.
        cards = {c["ref"]: c for c in before["autospire"]["cards"]}
        pair = next(
            (a, b)
            for a in space.selection.candidates
            for b in space.selection.candidates
            if a != b and cards[a]["kind"] == cards[b]["kind"]
        )
        prefix = ("select_cards", *pair, "finish")
        after = client.submit(prefix, revision=space.revision)
        adapter = ObservationAdapter(game_build="24724944", ascension=0)
        adapter.encode(before)
        adapter.encode(after)
        assert after["decision"] == "combat_play"
        assert before["autospire"]["prompt"]["source"] == "POTION.GAMBLERS_BREW"
        discarded = {c["ref"] for c in after["autospire"]["cards"] if c["zone"] == "discard"}
        assert set(pair) <= discarded
    root = Path(__file__).resolve().parents[1]
    args.output.write_text(
        json.dumps(
            {
                "provenance": {
                    "game_build": "24724944",
                    "ascension": 0,
                    "seed": "autospire-prompts-06",
                    "engine_commit": "084d1aa3d8e118ca7ce8d8774ad16d6be9c92367",
                    "extension_sha256": hashlib.sha256(
                        (root / "integrations/sts2-cli/AutoSpireObservation.cs").read_bytes()
                    ).hexdigest(),
                    "scenario": "debug potion injection and enter_room; not a natural run",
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
    print("card_select -> combat_play; two same-kind instances discarded")


if __name__ == "__main__":
    main()
