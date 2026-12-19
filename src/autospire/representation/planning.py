"""Settled counts and the column layout used throughout training memory planning."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
from operator import attrgetter
from struct import Struct
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from autospire.recipes import RecipeAction

    from .recipe_steps import RecipeStep

type Column = NDArray[np.int64]


class PlanningCounts[T](NamedTuple):
    """Public, model-independent u32 counts shared with Rust PlanningField."""

    history_rows: T
    history_pool_rows: T
    public_rows: T
    auxiliary_rows: T
    policy_rows: T
    roots: T
    successor_suffix_rows: T
    successor_readout_rows: T
    teacher_rows: T
    teacher_auxiliary_rows: T
    critic_entity_rows: T
    critic_stage_messages: T
    critic_message_count: T

    def pack(self: PlanningCounts[int]) -> bytes:
        return _RECORD.pack(*self)

    @classmethod
    def columns(cls, records: bytes, count: int) -> PlanningCounts[Column]:
        rows = np.frombuffer(records, np.uint32).reshape(count, len(cls._fields))
        return PlanningCounts(*rows.T.astype(np.int64, order="C"))


class CriticCounts[T](NamedTuple):
    """Private u32 counts are stored separately until the round has value targets."""

    extra_tokens: T
    pool_records: T

    def pack(self: CriticCounts[int]) -> bytes:
        return _CRITIC.pack(*self)

    @classmethod
    def columns(cls, records: bytes) -> CriticCounts[NDArray[np.uint32]]:
        return CriticCounts(*np.frombuffer(records, np.uint32).reshape(-1, len(cls._fields)).T)


_RECORD = Struct(f"={len(PlanningCounts._fields)}I")
_CRITIC = Struct(f"={len(CriticCounts._fields)}I")


@dataclass(frozen=True, slots=True)
class RecipeDecisionWork:
    history_rows: int
    history_pool_rows: int
    scene_rows: int
    scene_pairs: int
    scene_auxiliary_rows: int
    critic_tokens: int = 0
    successor_rows: int = 0
    successor_pairs: int = 0
    public_rows: int = 0
    successor_readout_rows: int = 0
    teacher_rows: int = 0
    teacher_auxiliary_rows: int = 0
    root_score_bytes: int = 0
    critic_pool_records: int = 0
    critic_entity_rows: int = 0
    critic_stage_messages: int = 0
    critic_message_count: int = 0


# The scalar layout also names the first axis of every [field, decision] matrix.
_WORK_NAMES = tuple(field.name for field in fields(RecipeDecisionWork))
WORK_COLUMN = RecipeDecisionWork(*range(len(_WORK_NAMES)))
_WORK_VALUES = attrgetter(*_WORK_NAMES)


def work_columns(shapes: Sequence[RecipeDecisionWork]) -> Column:
    return np.asarray(list(map(_WORK_VALUES, shapes)), dtype=np.int64).reshape(-1, len(_WORK_NAMES)).T


def planning_record(step: RecipeStep, action: RecipeAction) -> bytes:
    domain = step.decision.routes
    assert domain is not None
    roots = len(domain.actions)
    frame = step.decision.native_frame
    if frame is None:
        route_operands = sum(len(route.operands) for route in domain.actions)
    else:
        # Four int32 fields per native operand.
        route_operands = frame.view.columns[6].size // 16
    policy_rows = 2 * roots + route_operands
    operands = sum(arg.role != "target_preview" for arg in action.operands)
    encoding = step.encoding
    teacher = step.target_encoding
    messages = encoding.message_count
    tokens = step.scene.token_count
    return PlanningCounts(
        history_rows=step.history_before.row_count + step.history_after.row_count + 1,
        history_pool_rows=1 + len(step.observed.before) + len(step.observed.after) + len(step.targets.removed_rows),
        public_rows=tokens + 1,
        auxiliary_rows=messages + max(0, encoding.row_count - tokens),
        policy_rows=policy_rows,
        roots=roots,
        successor_suffix_rows=1 + operands,
        successor_readout_rows=len(step.visible_before_rows) + len(step.visible_removed_rows),
        teacher_rows=teacher.row_count if teacher is not None else 0,
        teacher_auxiliary_rows=teacher.message_count if teacher is not None else 0,
        critic_entity_rows=encoding.row_count,
        critic_stage_messages=max(
            len(encoding.owner_tags), 2 * len(encoding.map_edges), 2 * len(encoding.relations),
            max(map(len, encoding.folds), default=0),
        ),
        critic_message_count=messages + len(encoding.owner_tags),
    ).pack()


def _attention_pairs(rows: Column) -> Column:
    return ((rows + 31) & -32) ** 2


def decision_columns(
    records: bytes, policy: NDArray[np.bool_], difference: NDArray[np.bool_], *, slots: int, width: int,
) -> Column:
    """Expand one round in bulk, leaving the two private columns zeroed."""
    counts = PlanningCounts.columns(records, len(policy))
    difference = difference & (counts.successor_readout_rows > 0)
    active = policy | difference
    base = (counts.public_rows + slots) * active
    successor = (base + counts.successor_suffix_rows) * difference
    queries = counts.successor_readout_rows * difference
    work = np.zeros((len(_WORK_NAMES), len(policy)), dtype=np.int64)
    work[WORK_COLUMN.history_rows] = counts.history_rows
    work[WORK_COLUMN.history_pool_rows] = counts.history_pool_rows
    work[WORK_COLUMN.scene_rows] = base
    work[WORK_COLUMN.scene_pairs] = _attention_pairs(base)
    work[WORK_COLUMN.scene_auxiliary_rows] = counts.auxiliary_rows * active + counts.policy_rows * policy + 2 * queries
    work[WORK_COLUMN.successor_rows] = successor
    work[WORK_COLUMN.successor_pairs] = _attention_pairs(successor)
    work[WORK_COLUMN.public_rows] = counts.public_rows
    work[WORK_COLUMN.successor_readout_rows] = queries
    work[WORK_COLUMN.teacher_rows] = counts.teacher_rows * difference
    work[WORK_COLUMN.teacher_auxiliary_rows] = counts.teacher_auxiliary_rows * difference
    work[WORK_COLUMN.root_score_bytes] = counts.roots * policy * (32 * width)
    work[WORK_COLUMN.critic_entity_rows] = counts.critic_entity_rows
    work[WORK_COLUMN.critic_stage_messages] = counts.critic_stage_messages
    work[WORK_COLUMN.critic_message_count] = counts.critic_message_count
    return work


def add_critic_columns(
    work: Column, records: bytes, targets: NDArray[np.bool_], forced: NDArray[np.bool_], *, slots: int,
) -> None:
    """Join private counts in target order. Value-only decisions still use the full trunk."""
    counts = CriticCounts.columns(records)
    public = work[WORK_COLUMN.public_rows]
    work[WORK_COLUMN.critic_tokens, targets] = public[targets] + slots + counts.extra_tokens
    work[WORK_COLUMN.critic_pool_records, targets] = counts.pool_records
    scenes = public[forced] + slots
    work[WORK_COLUMN.scene_rows, forced] = scenes
    work[WORK_COLUMN.scene_pairs, forced] = _attention_pairs(scenes)
