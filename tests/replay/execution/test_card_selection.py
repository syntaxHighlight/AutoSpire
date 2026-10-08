"""Selection identity must stay constrained within one submitted choice."""

import json
from pathlib import Path

import pytest

import autospire.replay.execution.converter as converter
import autospire.replay.execution.segment as segment


@pytest.mark.parametrize("reuse_source_id", [False, True])
def test_multi_pick_binds_each_permanent_identity_before_the_next(monkeypatch, reuse_source_id):
    steps = json.loads(
        (Path(__file__).parents[2] / "fixtures/protocol/noncombat.json").read_text()
    )["steps"]
    state = steps[6]["after"]
    # A two-card permanent-deck choice: each kind is unique in the offer, so
    # rejection of the repeated id must come from the first pick's binding.
    state["autospire"]["prompt"].update(min_select=2, max_select=2)
    cards = [
        next(card for card in state["autospire"]["cards"] if card["kind"] == kind)
        for kind in ("CARD.BASH", "CARD.THRASH")
    ]
    state["autospire"]["prompt"]["candidates"] = [
        {"ref": card["ref"], "index": i} for i, card in enumerate(cards)
    ]
    submitted = []

    class Client:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            return state

        def submit(self, action, *, revision):
            submitted.append(action)
            return state

    monkeypatch.setattr(segment, "EngineClient", Client)
    result, samples = converter.convert(
        [
            {
                "t": "header",
                "s": 0,
                "replay_version": 6,
                "character": "IRONCLAD",
                "ascension": 0,
                "seed": "fixture",
            },
            {
                "t": "pick",
                "s": 1,
                "selector": "human",
                "n_picked": 2,
                "cards": [
                    {
                        "c": 1 if reuse_source_id else i + 1,
                        "id": card["kind"].split(".", 1)[1],
                        "up": card["upgrade"],
                    }
                    for i, card in enumerate(cards)
                ],
            },
        ],
        Path("."),
    )
    assert result["error"] == (
        "ambiguous picked card instance" if reuse_source_id else "missing terminal"
    ), result
    assert submitted == ([] if reuse_source_id else [
        ("select_cards", *(card["ref"] for card in cards), "finish")
    ])
    assert samples == []
