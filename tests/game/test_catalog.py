"""The static catalogue is independent of sampled choices and player state."""

import json
import os
from pathlib import Path

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient


@pytest.mark.integration
def test_native_catalogue_is_repeatable_across_runs_and_preserves_pending_choice():
    if not os.environ.get("AUTOSPIRE_ENGINE"):
        pytest.skip("requires pinned local engine")
    expected = json.loads((Path(__file__).parents[2] / "data/catalog-24724944.json").read_text())
    for character, seed in [("Ironclad", "catalog-identity-a"), ("Silent", "catalog-identity-b")]:
        with EngineClient(Path(os.environ["AUTOSPIRE_ENGINE"]), allow_debug=True) as client:
            state = client.request({"cmd": "start_run", "character": character, "seed": seed})
            space = ActionSpace.from_response(state)
            for _ in range(2):
                catalog = client.request({"cmd": "autospire_catalog"})
                assert catalog["categories"] == expected["categories"]
                assert catalog["localization_sha256"] == expected["localization_sha256"]
            client.submit(next(iter(space.commands)), revision=space.revision)
