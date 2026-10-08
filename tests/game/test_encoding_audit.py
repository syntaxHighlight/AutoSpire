"""Coverage failures count observations separately from every missing category."""

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

from autospire.encoding.tensors import Vocabulary
from autospire.game.actions import ActionSpace
from autospire.game.observation import ObservationAdapter

ROOT = Path(__file__).parents[2]
SPEC = importlib.util.spec_from_file_location(
    "encoding_audit", ROOT / "scripts/maintenance/audit_replay_encoding.py"
)
assert SPEC is not None and SPEC.loader is not None
module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(module)


def test_audit_collects_all_missing_values_and_checks_action_independently():
    raw = json.loads((ROOT / "tests/fixtures/protocol/combat-extended.json").read_text())["before"]
    observation = ObservationAdapter(game_build="24724944", ascension=0).encode(raw)
    vocabulary = Vocabulary.from_observations([observation])
    context = next(e for e in observation.entities if e.entity_type == "context")
    changed = replace(context, categories={**context.categories, "phase": "new", "boss": "new"})
    bad = replace(
        observation, entities=tuple(changed if e == context else e for e in observation.entities)
    )
    space = ActionSpace.from_response(raw)
    valid = {"sequence": 10, "observation": raw, "action": next(iter(space.commands))}
    invalid = {**valid, "sequence": 11, "action": ["not_a_legal_action"]}
    report = module.audit_samples([("a", observation, valid), ("a", bad, invalid)], vocabulary)
    assert report["samples"] == 2
    assert report["passed"] == report["failed_samples"] == 1
    assert report["errors"] == {
        "unknown category: context:phase:new": 1,
        "unknown category: context:boss:new": 1,
        "illegal action prefix": 1,
    }
    assert all(v == [{"run_hash": "a", "sequence": 11}] for v in report["examples"].values())
