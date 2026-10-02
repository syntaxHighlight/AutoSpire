"""Capture bounded native event, smith, shop purchase and removal decision chains."""

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from autospire.actions import ActionSpace
from autospire.engine import EngineClient
from autospire.observation import ObservationAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    steps: list[dict[str, Any]] = []
    adapter = ObservationAdapter(game_build="24724944", ascension=0)
    with EngineClient(args.engine, allow_debug=True) as client:
        state = client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "autospire-probe-01",
                "ascension": 0,
            }
        )

        def take(prefix: tuple[str, ...], scenario: str) -> None:
            nonlocal state
            adapter.encode(state)
            before = state
            state = client.submit(prefix, revision=state["autospire"]["revision"])
            adapter.encode(state)
            steps.append({"scenario": scenario, "before": before, "action": prefix, "after": state})
            print(scenario, prefix[0], "->", state["decision"])

        def select_minimum(scenario: str) -> None:
            selection = ActionSpace.from_response(state).selection
            assert selection is not None
            take(
                ("select_cards", *list(selection.candidates)[: selection.minimum], "finish"),
                scenario,
            )

        take(next(iter(ActionSpace.from_response(state).commands)), "neow")
        state = client.request({"cmd": "enter_room", "type": "rest"})
        smith = next(c for c in state["autospire"]["choices"] if c["kind"] == "SMITH")
        take(("choose_option", smith["ref"]), "smith")
        select_minimum("smith")
        assert state["decision"] == "map_select"
        client.request({"cmd": "set_player", "gold": 2000})
        state = client.request({"cmd": "enter_room", "type": "shop"})
        for kind in ("buy_card", "buy_potion", "buy_relic", "remove_card"):
            space = ActionSpace.from_response(state)
            take(next(p for p in space.commands if p[0] == kind), "shop")
            if state["decision"] == "card_select":
                selection = ActionSpace.from_response(state).selection
                assert selection is not None
                take(("select_cards", next(iter(selection.candidates)), "finish"), "shop")
            assert state["decision"] == "shop"
        assert not any(p[0] == "remove_card" for p in ActionSpace.from_response(state).commands)
        take(
            next(p for p in ActionSpace.from_response(state).commands if p[0] == "leave_room"),
            "shop",
        )
        state = client.request({"cmd": "enter_room", "type": "event", "event": "MORPHIC_GROVE"})
        group = next(c for c in state["autospire"]["choices"] if c["kind"].endswith(".GROUP"))
        take(("choose_option", group["ref"]), "morphic_grove")
        select_minimum("morphic_grove")
        for _ in range(2):
            if state["decision"] == "map_select":
                break
            take(next(iter(ActionSpace.from_response(state).commands)), "morphic_grove")
        assert state["decision"] == "map_select"
        client.request({"cmd": "set_player", "gold": 0})
        state = client.request({"cmd": "enter_room", "type": "shop"})
        assert not any(
            p[0].startswith("buy_") or p[0] == "remove_card"
            for p in ActionSpace.from_response(state).commands
        )
        take(
            next(p for p in ActionSpace.from_response(state).commands if p[0] == "leave_room"),
            "empty_wallet",
        )
    root = Path(__file__).resolve().parents[1]
    sources = list((root / "integrations/sts2-cli").glob("*.cs")) + [
        root / "scripts/patch_engine.py"
    ]
    args.output.write_text(
        json.dumps(
            {
                "provenance": {
                    "game_build": "24724944",
                    "ascension": 0,
                    "runtime": "9.0.20",
                    "seed": "autospire-probe-01",
                    "engine_commit": "084d1aa3d8e118ca7ce8d8774ad16d6be9c92367",
                    "scenario": "debug room/gold injection; native choices; not a natural run",
                    "sources_sha256": {
                        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sources
                    },
                },
                "steps": steps,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
