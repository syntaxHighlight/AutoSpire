"""Dataset separation must survive transitive player/seed overlap."""

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "bootstrap_policy", Path(__file__).parents[1] / "scripts/bootstrap_policy.py"
)
assert _spec is not None and _spec.loader is not None
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
split_runs = _module.split_runs


def test_transitive_shared_player_and_seed_stay_together():
    rows = [
        {"run_hash": "a", "player_group": "p1", "seed_hash": "s1"},
        {"run_hash": "b", "player_group": "p2", "seed_hash": "s2"},
        {"run_hash": "c", "player_group": "p1", "seed_hash": "s2"},
        {"run_hash": "d", "player_group": "p3", "seed_hash": "s3"},
    ]
    validation, count = split_runs(rows)
    assert count == 2
    assert len({run in validation for run in ("a", "b", "c")}) == 1
    assert ("a" in validation) != ("d" in validation)
    assert split_runs(rows) == (validation, count)


def test_single_connected_group_cannot_supply_independent_validation():
    rows = [
        {"run_hash": "a", "player_group": "p1", "seed_hash": "s1"},
        {"run_hash": "b", "player_group": "p1", "seed_hash": "s2"},
    ]
    with pytest.raises(ValueError, match="independent"):
        split_runs(rows)


def test_training_rejects_unscreened_legacy_samples():
    with pytest.raises(ValueError, match="Reconvert dataset"):
        _module.eligible_rows([{"samples": 20}])
    assert _module.eligible_rows(
        [
            {"samples": 20, "excluded": True},
            {"samples": 0},
            {"samples": 5, "replay_eligibility_version": 1},
        ]
    ) == [{"samples": 5, "replay_eligibility_version": 1}]


def test_unknown_categories_fail_training_unless_exclusion_is_explicit():
    from autospire.observation import Entity, Observation
    from autospire.tensors import Vocabulary

    obs = Observation(
        "24724944",
        "autospire-v1",
        (
            Entity(
                "choice",
                "choice",
                {"kind": "new_option", "context": "new_page"},
                {},
            ),
        ),
        (),
    )
    with pytest.raises(ValueError, match="new_option.*new_page|new_page.*new_option"):
        _module.covered_samples([(obs, None, ())], Vocabulary.from_observations([]))
    valid, errors = _module.covered_samples(
        [(obs, None, ())], Vocabulary.from_observations([]), allow_exclusions=True
    )
    assert valid == []
    assert len(errors) == 2
