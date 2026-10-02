"""Bounded native card-reward capture with reroll, selection and a second reward skip."""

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
    steps = []
    adapter = ObservationAdapter(game_build="24724944", ascension=0)
    with EngineClient(args.engine, allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "autospire-reward-06",
                "ascension": 0,
            }
        )
        client.request(
            {
                "cmd": "set_player",
                "potions": ["FIRE_POTION"] * 3,
                "relics": ["DRIFTWOOD", "PRAYER_WHEEL"],
            }
        )
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK"}
        )
        for _ in range(3):
            space = ActionSpace.from_response(state)
            state = client.submit(
                next(p for p in space.commands if p[0] == "use_potion"), revision=space.revision
            )
            if state["decision"] != "combat_play":
                break
        assert state["decision"] == "reward_screen"
        for choice in ("REROLL", "card", "Skip"):
            if state["decision"] == "reward_screen":
                reward = next(r for r in state["autospire"]["rewards"] if r["kind"] == "card")
                space = ActionSpace.from_response(state)
                prefix = ("take_reward", reward["ref"])
                after = client.submit(prefix, revision=space.revision)
                steps.append({"before": state, "action": prefix, "after": after})
                state = after
            adapter.encode(state)
            space = ActionSpace.from_response(state)
            if choice == "card":
                prefix = next(p for p in space.commands if p[0] == "select_card_reward")
            else:
                alternative = next(
                    a for a in state["autospire"]["prompt"]["alternatives"] if a["kind"] == choice
                )
                prefix = ("select_reward_alternative", alternative["ref"])
            after = client.submit(prefix, revision=space.revision)
            adapter.encode(after)
            steps.append({"before": state, "action": prefix, "after": after})
            print(choice, "->", after["decision"])
            state = after
        space = ActionSpace.from_response(state)
        after = client.submit(("leave_rewards",), revision=space.revision)
        steps.append({"before": state, "action": ("leave_rewards",), "after": after})
        state = after
        assert state["decision"] == "map_select"
    root = Path(__file__).resolve().parents[1]
    sources = [
        root / "integrations/sts2-cli/AutoSpireObservation.cs",
        root / "integrations/sts2-cli/AutoSpireRewards.cs",
        root / "scripts/patch_engine.py",
    ]
    args.output.write_text(
        json.dumps(
            {
                "provenance": {
                    "game_build": "24724944",
                    "ascension": 0,
                    "seed": "autospire-reward-06",
                    "engine_commit": "084d1aa3d8e118ca7ce8d8774ad16d6be9c92367",
                    "sources_sha256": {
                        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in sources
                    },
                    "scenario": "debug relic/potion injection and enter_room; not a natural run",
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
