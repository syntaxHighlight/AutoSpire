"""Capture two observations per character and one extra Silent effect-expiration state."""

import argparse
import hashlib
import json
from pathlib import Path

from autospire.actions import ActionSpace
from autospire.engine import EngineClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    observations = {}
    for character in ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder"):
        with EngineClient(args.engine, allow_debug=True) as client:
            client.request(
                {
                    "cmd": "start_run",
                    "character": character,
                    "seed": "autospire-roles-04",
                    "ascension": 10,
                }
            )
            before = client.request(
                {"cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK"}
            )
            space = ActionSpace.from_response(before)
            neutralize = next(
                (
                    c["ref"]
                    for c in before["autospire"]["cards"]
                    if c["zone"] == "hand" and c["kind"] == "CARD.NEUTRALIZE"
                ),
                None,
            )
            prefix = next(
                (p for p in space.commands if len(p) > 1 and p[1] == neutralize),
                next(p for p in space.commands if p[0] == "play_card"),
            )
            after = client.submit(prefix, revision=space.revision)
            observations[character] = {"before": before, "action": list(prefix), "after": after}
            if character == "Silent":
                next_space = ActionSpace.from_response(after)
                observations[character]["after_turn"] = client.submit(
                    ("end_turn",), revision=next_space.revision
                )
            print(character, before["decision"], "->", after["decision"])
    root = Path(__file__).resolve().parents[1]
    payload = {
        "provenance": {
            "game_build": "24724944",
            "engine_commit": "084d1aa3d8e118ca7ce8d8774ad16d6be9c92367",
            "extension_sha256": hashlib.sha256(
                (root / "integrations/sts2-cli/AutoSpireObservation.cs").read_bytes()
            ).hexdigest(),
            "ascension": 10,
            "seed": "autospire-roles-04",
            "scenario": "debug enter_room; not a natural run trajectory",
        },
        "characters": observations,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
