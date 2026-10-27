"""Deterministic held-out trajectories grouped by game seed."""

import hashlib
import json
import math
from typing import Any


def split_runs(rows: list[dict[str, Any]], seed: int = 42,
               validation_fraction: float = 0.05) -> tuple[set[str], int]:
    """Hash seed groups independently; adding sources preserves existing assignments.

    Players may appear on both sides. Tiny cohorts use a deterministic nonempty
    fallback; an actual held-out partition needs at least two game seeds.
    """
    if not math.isfinite(validation_fraction) or not 0 < validation_fraction < 1:
        raise ValueError('validation_fraction must be between 0 and 1')
    if type(seed) is not int:
        raise ValueError('split seed must be an integer')
    groups: dict[str, list[str]] = {}
    seen: set[str] = set()
    for row in rows:
        run, game_seed = row['run_hash'], row['seed_hash']
        if not isinstance(run, str) or not run or not isinstance(game_seed, str) or not game_seed:
            raise ValueError('split requires nonempty source and seed identities')
        if run in seen:
            raise ValueError('duplicate source in split')
        seen.add(run)
        groups.setdefault(game_seed, []).append(run)
    if len(groups) < 2:
        raise ValueError('Need at least two independent seed groups for validation')
    scores = {key: int.from_bytes(hashlib.sha256(f'{seed}:{key}'.encode()).digest())
              for key in groups}
    selected = {key for key, score in scores.items()
                if score < validation_fraction * 2**256}
    if not selected:
        selected.add(min(scores, key=lambda key: (scores[key], key)))
    elif len(selected) == len(groups):
        selected.remove(max(scores, key=lambda key: (scores[key], key)))
    return {run for key in selected for run in groups[key]}, len(groups)


def partition_runs(rows: list[dict[str, Any]], *, validation_fraction: float = 0.0,
                   seed: int = 42) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Keep complete seed groups together when a holdout is explicitly requested."""
    if not math.isfinite(validation_fraction) or not 0 <= validation_fraction < 1:
        raise ValueError('validation_fraction must be in [0, 1)')
    if validation_fraction == 0:
        return tuple(range(len(rows))), ()
    held_out, _ = split_runs(rows, seed=seed, validation_fraction=validation_fraction)
    return (tuple(index for index, row in enumerate(rows) if row['run_hash'] not in held_out),
            tuple(index for index, row in enumerate(rows) if row['run_hash'] in held_out))


def partition_manifest(rows: list[dict[str, Any]], train: tuple[int, ...],
                       validation: tuple[int, ...], *, validation_fraction: float,
                       seed: int) -> dict[str, Any]:
    """Persist exact source membership, independent of source enumeration order."""
    def members(indices: tuple[int, ...]) -> list[dict[str, str]]:
        return sorted((dict(run_hash=rows[index]['run_hash'], seed_hash=rows[index]['seed_hash'])
                       for index in indices), key=lambda row: row['run_hash'])

    payload = dict(format='autospire-seed-split-v1', group_by='seed_hash',
                   player_isolation=False, validation_fraction=validation_fraction,
                   seed=seed, train=members(train), validation=members(validation))
    digest = hashlib.sha256(json.dumps(
        payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return dict(payload, fingerprint=digest)
