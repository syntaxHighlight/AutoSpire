"""Validation stays independent across player and seed groups."""

import pytest

from training.data.splitting import split_runs


def test_transitive_shared_player_and_seed_stay_together() -> None:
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


def test_single_connected_group_cannot_supply_independent_validation() -> None:
    rows = [
        {"run_hash": "a", "player_group": "p1", "seed_hash": "s1"},
        {"run_hash": "b", "player_group": "p1", "seed_hash": "s2"},
    ]
    with pytest.raises(ValueError, match="independent"):
        split_runs(rows)



def test_configurable_split_preserves_groups_and_nonempty_partitions() -> None:
    rows = [
        {"run_hash": str(i), "player_group": str(i), "seed_hash": str(i)}
        for i in range(10)
    ]
    validation, groups = split_runs(rows, seed=9, validation_fraction=0.3)
    assert groups == 10 and len(validation) == 3
    assert split_runs(rows, seed=9, validation_fraction=0.3)[0] == validation
    assert split_runs(rows, seed=10, validation_fraction=0.3)[0] != validation
    assert len(split_runs(rows, validation_fraction=0.99)[0]) == 9
    assert len(split_runs(rows, validation_fraction=0.01)[0]) == 1


def test_absent_player_id_does_not_join_independent_seeds() -> None:
    rows = [{'run_hash': str(i), 'player_group': None, 'seed_hash': str(i)} for i in range(10)]
    held_out, groups = split_runs(rows)
    assert groups == 10
    assert len(held_out) == 2
