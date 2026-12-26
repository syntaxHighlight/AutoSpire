"""Shared pure-Python config field factories for unit tests."""

from __future__ import annotations

from autospire.json_types import JSONObject, JSONValue


def base_training_fields(**overrides: JSONValue) -> JSONObject:
    """Return a minimal valid TrainingConfig JSON object with optional overrides."""
    fields: JSONObject = {
        "rounds": 4,
        "groupsPerRound": 1,
        "groupSize": 4,
        "rolloutConcurrency": 2,
        "rolloutBatchWorkLimit": 65536,
        "trainingSeed": 20261121,
        "learningRate": 0.0003,
        "engine": {
            "fork": "vendor/spire-sim",
            "character": "Ironclad",
            "ascension": 0,
            "decisionBudget": 1500,
            "timeoutSeconds": 120,
        },
        "evaluation": {
            "everyRounds": 2,
            "seeds": ["EVAL01", "EVAL02"],
        },
    }
    fields.update(overrides)
    return fields
