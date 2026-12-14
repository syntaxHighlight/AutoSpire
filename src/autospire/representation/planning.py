"""Compact, model-independent counts captured while the settled scene is resident."""

from __future__ import annotations

from struct import Struct
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from autospire.recipes import RecipeAction

    from .recipe_steps import RecipeStep

_RECORD = Struct("=13I")


def planning_record(step: RecipeStep, action: RecipeAction | None, picks: int) -> bytes:
    domain = step.decision.routes
    assert domain is not None
    roots = len(domain.actions) + int(domain.choice is not None)
    frame = step.decision.native_frame
    if frame is None:
        route_operands = sum(len(route.operands) for route in domain.actions)
    else:
        # Four int32 fields per native operand. Select/submit/cancel routes
        # become a single choice domain and have no action operands.
        route_operands = 0 if domain.choice is not None else frame.view.columns[6].size // 16
    policy_rows = 2 * roots + route_operands
    prefix_rows = sum(len(picks) + len(legal) for picks, legal, _ in step.choice_prefixes if len(legal) > 1)
    if prefix_rows:
        policy_rows += 2 * prefix_rows + 1 + (len(action.operands) if action is not None else 0)
    choice = domain.choice if action is None else action.choice
    operands = sum(arg.role != "target_preview" for arg in action.operands) if action is not None else 0
    encoding = step.encoding
    teacher = step.target_encoding
    messages = encoding.message_count
    tokens = step.scene.token_count
    return _RECORD.pack(
        step.history_before.row_count + step.history_after.row_count + 1,
        1 + len(step.observed.before) + len(step.observed.after) + len(step.targets.removed_rows),
        tokens + 1, messages + max(0, encoding.row_count - tokens), policy_rows, roots,
        1 + operands + int(choice is not None) + picks,
        len(step.visible_before_rows) + len(step.visible_removed_rows),
        teacher.row_count if teacher is not None else 0,
        teacher.message_count if teacher is not None else 0,
        encoding.row_count,
        max(len(encoding.owner_tags), 2 * len(encoding.map_edges), 2 * len(encoding.relations),
            max(map(len, encoding.folds), default=0)),
        messages + len(encoding.owner_tags),
    )


def decision_columns(
    records: bytes, policy: NDArray[np.bool_], difference: NDArray[np.bool_], *, slots: int, width: int,
) -> NDArray[np.int64]:
    """Expand one round in RecipeDecisionWork order. Private inputs are joined separately."""
    counts = np.frombuffer(records, np.uint32).reshape(len(policy), _RECORD.size // 4).T
    (history, pool, public, auxiliary, actions, roots, suffix, readout, teacher, teacher_aux,
     entities, stage, messages) = counts.astype(np.int64, order="C")
    difference = difference & (readout > 0)
    active = policy | difference
    base = (public + slots) * active
    successor = (base + suffix) * difference
    queries = readout * difference
    zeros = np.zeros_like(base)
    return np.stack((
        history, pool, base, ((base + 31) & -32) ** 2, auxiliary * active + actions * policy + 2 * queries,
        zeros, successor, ((successor + 31) & -32) ** 2, public, queries,
        teacher * difference, teacher_aux * difference, roots * policy * (32 * width),
        zeros, entities, stage, messages,
    ))
