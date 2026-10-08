"""An omitted legacy inventory snapshot is not an explicitly empty one."""

import copy
import json
from pathlib import Path

import pytest

import autospire.replay.execution.segment as execution_segment

ROOT = Path(__file__).parents[3]


@pytest.mark.parametrize("resume_snapshot", ["missing", [{"id": "FIRE_POTION"}], [],
                                           [{"slot": 0, "id": None}],
                                           [{"slot": 0, "id": "FIRE_POTION"}, {"slot": 1}]])
@pytest.mark.parametrize("version,snapshot,error", [
    (6, "missing", "missing terminal"),
    (6, [], "saved potion inventory changed"),
    (6, [{"id": "FIRE_POTION"}], "missing terminal"),
    (6, [{"id": "SWIFT_POTION"}], "saved potion inventory changed"),
    (7, "missing", "missing saved potion inventory"),
    (7, [], "saved potion inventory changed"),
    (7, [{"id": "FIRE_POTION"}], "missing terminal"),
])
def test_resume_distinguishes_missing_legacy_inventory(monkeypatch, version, snapshot, error, resume_snapshot):
    state = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"][0]["before"]
    events = [
        {"t": "header", "s": 0, "replay_version": version, "character": "IRONCLAD",
         "ascension": 0, "seed": "inventory", "potions": [{"id": "FIRE_POTION"}]},
        {"t": "replay_resume", "s": 1, "header": {"replay_version": version}},
    ]
    if snapshot != "missing":
        events[1]["header"]["potions"] = snapshot
    if resume_snapshot != "missing":
        events[1]["potions"] = resume_snapshot
    if error == "missing terminal" and resume_snapshot == []:
        error = "saved potion inventory changed"
    if error == "missing terminal" and resume_snapshot == [{"slot": 0, "id": None}]:
        error = "invalid saved potion inventory"
    original = copy.deepcopy(events)

    class Client:
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def request(self, command):
            return copy.deepcopy(state)
        def submit(self, *args, **kwargs):
            raise AssertionError("inventory evidence must not synthesize an action")

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    result, samples = execution_segment._convert_segment(events, ROOT)
    assert result["error"] == error, result
    assert not samples
    assert events == original
