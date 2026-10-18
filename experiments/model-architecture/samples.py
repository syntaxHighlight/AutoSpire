"""Load the recorded observations used by the model experiments."""

import json
from pathlib import Path
from typing import Any

from game.actions import ActionSpace
from game.observation import ObservationAdapter
from policy.scene_trace import TraceStep

_FIXTURES = Path(__file__).resolve().parents[2] / "tests/fixtures/protocol"


def _step(sample: dict[str, Any], *, ascension: int = 0) -> TraceStep:
    adapter = ObservationAdapter(game_build="24724944", ascension=ascension)
    return TraceStep(
        adapter.encode(sample["before"]),
        ActionSpace.from_response(sample["before"]),
        tuple(sample["action"]),
    )


def card_selection_example() -> TraceStep:
    return _step(json.loads((_FIXTURES / "card-selection.json").read_text()))


def fixture_steps() -> list[TraceStep]:
    samples = [
        json.loads((_FIXTURES / name).read_text())
        for name in ("card-selection.json", "card-bundles.json")
    ]
    for name in ("card-rewards.json", "noncombat.json", "reward-screen.json"):
        samples.extend(json.loads((_FIXTURES / name).read_text())["steps"])
    samples.append(json.loads((_FIXTURES / "map.json").read_text()))
    steps = [_step(sample) for sample in samples]
    characters = json.loads((_FIXTURES / "characters.json").read_text())["characters"]
    steps.extend(_step(sample, ascension=10) for sample in characters.values())
    return steps
