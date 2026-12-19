from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from autospire.config import read_config
from autospire.engine.vocab_policy import DEFAULT_VOCAB_POLICY, load_vocab_policy, parse_vocab_policy

ROOT = Path(__file__).resolve().parents[2]


def test_default_vocab_policy_loads_and_resolves_transforms() -> None:
    policy = load_vocab_policy(ROOT)
    assert policy.mechanisms.enabled is True
    assert policy.mechanisms.review_file == Path("data/static/v114-mechanisms.json")
    assert policy.numeric.scaled_log_divisor == 4.0
    assert policy.numeric.na_fields == frozenset(("cost",))
    assert policy.numeric.unknown_fields == frozenset(("cost", "hp", "max_hp", "counter", "effect.amount"))
    assert policy.numeric.transform_for("probability") == "linear"
    assert policy.numeric.transform_for("cost") == "two_hot:small_cost"
    assert policy.numeric.transform_for("hp") == "two_hot:combat_val"
    assert policy.numeric.transform_for("gold") == "two_hot:economy"
    assert policy.numeric.transform_for("stats.SomeCustomStat") == "scaled_signed_log"


@pytest.mark.parametrize("mutation", [
    "bad_version",
    "extra_top_key",
    "bad_divisor",
    "non_ascending_anchors",
    "unknown_profile_anchor",
    "overlapping_profiles",
    "unknown_na_field",
    "flag_enum_collision",
])
def test_vocab_policy_rejects_malformed_schema(mutation: str) -> None:
    raw = deepcopy(read_config(ROOT / DEFAULT_VOCAB_POLICY))
    if mutation == "bad_version":
        raw["schemaVersion"] = 2
    elif mutation == "extra_top_key":
        raw["unexpected"] = True
    elif mutation == "bad_divisor":
        raw["numeric"]["scaledLogDivisor"] = 0.0
    elif mutation == "non_ascending_anchors":
        raw["numeric"]["anchors"]["small_cost"] = [0.0, 2.0, 2.0]
    elif mutation == "unknown_profile_anchor":
        raw["numeric"]["profiles"]["missing_anchor"] = ["hp"]
    elif mutation == "overlapping_profiles":
        raw["numeric"]["profiles"]["economy"].append("cost")
    elif mutation == "unknown_na_field":
        raw["numeric"]["naFields"].append("not_a_real_field")
    elif mutation == "flag_enum_collision":
        raw["enums"]["known"] = ["yes"]
    with pytest.raises(ValueError):
        parse_vocab_policy(raw)
