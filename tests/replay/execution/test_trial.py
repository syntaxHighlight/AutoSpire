"""Trial keeps native random pages and gameplay effects without portrait nodes."""

import os
from pathlib import Path

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("AUTOSPIRE_ENGINE"), reason="requires pinned local engine")
@pytest.mark.parametrize("seed,branch", [(0, "MERCHANT"), (2, "NONDESCRIPT"), (3, "NOBLE")])
def test_trial_accept_preserves_native_random_page_and_resources(seed, branch):
    with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad",
                        "seed": f"trial-portrait-{seed}", "replay_evidence": True})
        client.request({"cmd": "set_player", "hp": 30, "max_hp": 80})
        before = client.request({"cmd": "enter_room", "type": "event", "event": "TRIAL"})
        option = next(c for c in before["autospire"]["choices"] if c["kind"].endswith(".ACCEPT"))
        after = client.submit(("choose_option", option["ref"]),
                              revision=ActionSpace.from_response(before).revision)
        assert after["decision"] == "event_choice"
        assert [c["kind"] for c in after["autospire"]["choices"]] == [
            f"TRIAL.pages.{branch}.options.GUILTY", f"TRIAL.pages.{branch}.options.INNOCENT",
        ]
        assert after["player"] == before["player"]
        assert after["autospire"]["cards"] == before["autospire"]["cards"]
        assert after["autospire"]["relics"] == before["autospire"]["relics"]
        if branch == "NOBLE":
            guilty = after["autospire"]["choices"][0]
            result = client.submit(("choose_option", guilty["ref"]),
                                   revision=ActionSpace.from_response(after).revision)
            assert result["player"]["hp"] == 40
            assert result["player"]["max_hp"] == 80
            assert result["decision"] == "map_select"
