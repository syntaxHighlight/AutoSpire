"""Held-out trajectories share neither seeds nor enumeration-dependent assignment."""

import pytest

from training.data.splitting import partition_manifest, partition_runs, split_runs


def test_shared_seed_stays_together_but_player_does_not_join_seeds() -> None:
    rows = [dict(run_hash=str(i), player_group='same-player', seed_hash=f's{i // 2}')
            for i in range(200)]
    held_out, groups = split_runs(rows)
    assert groups == 100 and 0 < len(held_out) < len(rows)
    for first, second in zip(rows[::2], rows[1::2], strict=True):
        assert (first['run_hash'] in held_out) == (second['run_hash'] in held_out)
    assert split_runs(list(reversed(rows))) == (held_out, groups)


def test_single_seed_cannot_supply_independent_validation() -> None:
    rows = [dict(run_hash=str(i), player_group=f'p{i}', seed_hash='same') for i in range(2)]
    with pytest.raises(ValueError, match='independent seed'):
        split_runs(rows)
    assert partition_runs(rows) == ((0, 1), ())


def test_stable_hash_assignment_for_new_sources_and_configurable_seed() -> None:
    rows = [dict(run_hash=str(i), player_group=str(i), seed_hash=str(i)) for i in range(1000)]
    held_out, groups = split_runs(rows)
    assert groups == 1000 and 25 < len(held_out) < 75
    extended = rows + [dict(run_hash=f'new{i}', seed_hash=f'new{i}') for i in range(100)]
    assert split_runs(extended)[0] & {row['run_hash'] for row in rows} == held_out
    assert split_runs(rows, seed=7)[0] != held_out


def test_small_cohort_has_nonempty_partitions_and_manifest_tracks_exact_members() -> None:
    rows = [dict(run_hash=str(i), seed_hash=f's{i}') for i in range(10)]
    train, validation = partition_runs(rows, validation_fraction=0.05)
    assert train and validation
    assert set(train).isdisjoint(validation)
    assert set(train) | set(validation) == set(range(10))
    report = partition_manifest(rows, train, validation, validation_fraction=0.05, seed=42)
    reversed_rows = list(reversed(rows))
    other = partition_runs(reversed_rows, validation_fraction=0.05)
    assert report == partition_manifest(reversed_rows, *other, validation_fraction=0.05, seed=42)
    assert report['player_isolation'] is False


@pytest.mark.parametrize('fraction', [-1, 1, float('nan'), float('inf')])
def test_invalid_fraction_is_rejected(fraction: float) -> None:
    with pytest.raises(ValueError, match='validation_fraction'):
        partition_runs([], validation_fraction=fraction)
