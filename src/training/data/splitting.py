"""Split complete trajectories without leaking shared players or seeds."""

import random
from typing import Any


def split_runs(rows: list[dict[str, Any]], seed: int = 42,
               validation_fraction: float = 0.2) -> tuple[set[str], int]:
    """Connected components prevent shared player OR seed crossing the split."""
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1")
    groups: list[tuple[set[tuple[str, str]], list[str]]] = []
    for row in rows:
        keys = {("seed", row["seed_hash"])}
        if row.get("player_group") is not None:
            keys.add(("player", row["player_group"]))
        members = [row["run_hash"]]
        separate = []
        for group_keys, group_members in groups:
            if keys & group_keys:
                keys |= group_keys
                members += group_members
            else:
                separate.append((group_keys, group_members))
        # Existing components are disjoint, so one pass suffices.
        groups = separate + [(keys, members)]
    random.Random(seed).shuffle(groups)
    if len(groups) < 2:
        raise ValueError("Need at least two independent player/seed groups")
    count = min(len(groups) - 1, max(1, round(len(groups) * validation_fraction)))
    validation = {run for _, members in groups[:count] for run in members}
    return validation, len(groups)


def partition_runs(rows: list[dict[str, Any]]) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Use a fixed source holdout when independent groups are available."""
    try:
        held_out, _ = split_runs(rows, seed=42, validation_fraction=0.2)
    except ValueError as error:
        if str(error) != 'Need at least two independent player/seed groups':
            raise
        return tuple(range(len(rows))), ()
    return (tuple(index for index, row in enumerate(rows) if row['run_hash'] not in held_out),
            tuple(index for index, row in enumerate(rows) if row['run_hash'] in held_out))
