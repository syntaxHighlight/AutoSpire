"""Settled counts and the column layout used throughout training memory planning."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
from operator import attrgetter
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

type Column = NDArray[np.int64]


class PlanningCounts[T](NamedTuple):
    """Public, model-independent u32 counts returned by Rust settle_step."""

    public_rows: T
    roots: T
    successor_suffix_rows: T
    successor_readout_rows: T

    @classmethod
    def columns(
        cls, records: Sequence[tuple[int, int, int, int]] | NDArray[np.int32] | NDArray[np.int64],
    ) -> PlanningCounts[Column]:
        rows = np.asarray(records, dtype=np.int64).reshape(-1, len(cls._fields))
        return PlanningCounts(*rows.T.astype(np.int64, order="C"))


class CriticCounts[T](NamedTuple):
    """Private u32 counts are stored separately until the round has value targets."""

    extra_tokens: T
    pool_records: T

    @classmethod
    def columns(cls, records: Sequence[tuple[int, int]]) -> CriticCounts[NDArray[np.uint32]]:
        rows = np.asarray(records, dtype=np.uint32).reshape(-1, len(cls._fields))
        return CriticCounts(*rows.T)


@dataclass(frozen=True, slots=True)
class RecipeDecisionWork:
    scene_rows: int
    scene_pairs: int
    critic_tokens: int = 0
    successor_rows: int = 0
    successor_pairs: int = 0
    public_rows: int = 0
    root_score_bytes: int = 0
    critic_pool_records: int = 0


# The scalar layout also names the first axis of every [field, decision] matrix.
_WORK_NAMES = tuple(field.name for field in fields(RecipeDecisionWork))
WORK_COLUMN = RecipeDecisionWork(*range(len(_WORK_NAMES)))
_WORK_VALUES = attrgetter(*_WORK_NAMES)


def work_columns(shapes: Sequence[RecipeDecisionWork]) -> Column:
    return np.asarray(list(map(_WORK_VALUES, shapes)), dtype=np.int64).reshape(-1, len(_WORK_NAMES)).T


def _attention_pairs(rows: Column) -> Column:
    return ((rows + 31) & -32) ** 2


def decision_columns(
    records: Sequence[tuple[int, int, int, int]] | NDArray[np.int32] | NDArray[np.int64],
    policy: NDArray[np.bool_],
    difference: NDArray[np.bool_],
    *,
    slots: int = 0,
    width: int,
) -> Column:
    """Expand one round in bulk, leaving the two private columns zeroed."""
    counts = PlanningCounts.columns(records)
    difference = difference & (counts.successor_readout_rows > 0)
    active = policy | difference
    base = (counts.public_rows + slots) * active
    successor = (base + counts.successor_suffix_rows) * difference
    work = np.zeros((len(_WORK_NAMES), len(policy)), dtype=np.int64)
    work[WORK_COLUMN.scene_rows] = base
    work[WORK_COLUMN.scene_pairs] = _attention_pairs(base)
    work[WORK_COLUMN.successor_rows] = successor
    work[WORK_COLUMN.successor_pairs] = _attention_pairs(successor)
    work[WORK_COLUMN.public_rows] = counts.public_rows
    # Estimate paired action/summary inputs, SwiGLU projections and saved activations per candidate.
    work[WORK_COLUMN.root_score_bytes] = counts.roots * policy * (32 * width)
    return work


def add_critic_columns(
    work: Column,
    records: Sequence[tuple[int, int]],
    targets: NDArray[np.bool_],
    forced: NDArray[np.bool_],
    *,
    slots: int = 0,
) -> None:
    """Join private counts in target order. Value-only decisions still use the full trunk."""
    counts = CriticCounts.columns(records)
    public = work[WORK_COLUMN.public_rows]
    work[WORK_COLUMN.critic_tokens, targets] = public[targets] + slots + counts.extra_tokens
    work[WORK_COLUMN.critic_pool_records, targets] = counts.pool_records
    scenes = public[forced] + slots
    work[WORK_COLUMN.scene_rows, forced] = scenes
    work[WORK_COLUMN.scene_pairs, forced] = _attention_pairs(scenes)
