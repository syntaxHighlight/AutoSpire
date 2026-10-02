"""Bounded native reward choices: full potion slots, relic skip and nested pickup."""

import argparse
import hashlib
import json
from pathlib import Path

from autospire.actions import ActionSpace
from autospire.engine import EngineClient
from autospire.observation import ObservationAdapter, ProtocolError


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    adapter = ObservationAdapter(game_build="24724944", ascension=0)
    steps = []
    with EngineClient(args.engine, allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "autospire-reward-06",
                "ascension": 0,
            }
        )
        client.request({"cmd": "set_player", "potions": ["FIRE_POTION"] * 3})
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
        client.request({"cmd": "set_player", "potions": ["FIRE_POTION"] * 3})
        state = client.request(
            {
                "cmd": "autospire_debug_rewards",
                "gold": 17,
                "potion": "BLOCK_POTION",
                "relic": "ANCHOR",
            }
        )

        def act(action: str, kind: str | None = None) -> None:
            nonlocal state
            adapter.encode(state)
            space = ActionSpace.from_response(state)
            if kind is not None:
                reward = next(r for r in state["autospire"]["rewards"] if r["kind"] == kind)
                prefix = (action, reward["ref"])
            else:
                prefix = next(p for p in space.commands if p[0] == action)
            after = client.submit(prefix, revision=space.revision)
            adapter.encode(after)
            steps.append({"before": state, "action": prefix, "after": after})
            state = after

        potion = next(r for r in state["autospire"]["rewards"] if r["kind"] == "potion")
        assert potion["enabled"] is False
        try:
            client.request(
                {
                    "cmd": "action",
                    "action": "take_reward",
                    "args": {"reward_index": potion["index"]},
                }
            )
        except ProtocolError:
            pass
        else:
            raise AssertionError("full-slot potion reward accepted")
        gold = state["player"]["gold"]
        act("take_reward", "gold")
        assert state["player"]["gold"] == gold + 17
        act("discard_potion")
        assert (
            next(r for r in state["autospire"]["rewards"] if r["kind"] == "potion")["enabled"]
            is True
        )
        act("take_reward", "potion")
        assert len(state["autospire"]["potions"]) == 3
        assert any(p["kind"] == "POTION.BLOCK_POTION" for p in state["autospire"]["potions"])
        act("skip_reward", "relic")
        assert not any(r["kind"] == "RELIC.ANCHOR" for r in state["autospire"]["relics"])
        # A second controlled offer tests that native relic pickup can suspend on a bundle.
        state = client.request(
            {
                "cmd": "autospire_debug_rewards",
                "gold": 0,
                "potion": "BLOCK_POTION",
                "relic": "SCROLL_BOXES",
            }
        )
        act("take_reward", "relic")
        assert state["decision"] == "bundle_select"
        for _ in range(6):
            if state["decision"] != "bundle_select":
                break
            act("select_bundle")
        assert state["decision"] == "reward_screen"
        assert any(r["kind"] == "RELIC.SCROLL_BOXES" for r in state["autospire"]["relics"])
        assert all(r["kind"] != "relic" for r in state["autospire"]["rewards"])
        act("leave_rewards")
        assert state["decision"] == "map_select"
    root = Path(__file__).resolve().parents[1]
    sources = [
        *sorted((root / "integrations/sts2-cli").glob("*.cs")),
        root / "scripts/patch_engine.py",
    ]
    args.output.write_text(
        json.dumps(
            {
                "provenance": {
                    "game_build": "24724944",
                    "ascension": 0,
                    "runtime": ".NET 9.0.20",
                    "engine_commit": "084d1aa3d8e118ca7ce8d8774ad16d6be9c92367",
                    "scenario": "Controlled native reward injection after real combat; not a natural run",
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
    print(f"Captured {len(steps)} verified reward transitions")


if __name__ == "__main__":
    main()
