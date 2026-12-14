"""Fixed-size settled-step inputs for whole-actor CUDA graph replay."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from autospire.representation.packing import HistoryRecords, PackedSettledBatch, history_records
from autospire.representation.symbols import ADD_TARGET_CONTROL

from .history import HistoryPool

if TYPE_CHECKING:
    from .recipe_policy import RecipePolicy


def prepare_static_history(
    settled: tuple[list[int], list[int], PackedSettledBatch] | None, batch: int,
    *, records: HistoryRecords | None = None,
) -> tuple[np.ndarray, ...] | None:
    """Bound totals, not individual spans. Oversize or multi-step roots take the eager path."""
    # Dense combat batches reached 25 changes per side per decision on L4.
    side = 28 * batch
    rows, terms, operand_count = 56 * batch, 640 * batch, 8 * batch
    if settled is not None:
        active, lengths, previous = settled
        if any(n != 1 for n in lengths) or active != sorted(active) or active[-1] >= batch:
            return None
        recipes = previous.batch
        if records is None:
            records = history_records(previous)
        n_before, n_after, _, n_operands, _ = records.sizes
        if (max(n_before, n_after) > side or n_operands > 3 * operand_count
                or recipes.row_count > rows or recipes.indices.size > terms):
            return None

    indices = np.zeros(terms, np.int32)
    offsets = np.zeros(rows + 1, np.int32)
    coefficients = np.ones(terms, np.float32)
    source = np.zeros(side, np.int32)
    target = np.zeros(side, np.int32)
    actions = np.zeros((batch, 8), np.int32)
    operands = np.zeros(3 * operand_count, np.int32)
    changes = np.zeros((side * 2, 2), np.int32)
    positions = np.zeros(4 * side, np.float32)
    starts = np.zeros(batch + 1, np.int32)
    advance = np.zeros(batch, np.int32)
    columns = (
        indices, offsets, coefficients, source, target, actions.ravel(), operands,
        changes.ravel(), positions, starts, advance,
    )
    # Negative destinations are ignored by settled_records. Every real row has
    # one writer, and the attention boundaries exclude all unused output rows.
    actions[:, 0] = -1
    changes[:, 0] = -1
    if settled is None:
        return columns

    assert records is not None
    before, after, action, operand, change = np.split(records.indices, np.cumsum(records.sizes[:-1]))
    # Scalars in historical action operands come from a signed 64-bit column.
    if operand.min(initial=0) < -(2**31) or operand.max(initial=0) >= 2**31:
        return None
    source[:n_before] = before
    target[:n_after] = after
    actions[:len(active)] = action.reshape(-1, 8)
    operands[:n_operands] = operand
    changes[:n_before] = change[:2 * n_before].reshape(-1, 2)
    changes[side:side + n_after] = change[2 * n_before:].reshape(-1, 2)
    if previous.position_values is not None:
        positions[:previous.position_values.size] = previous.position_values.ravel()
    indices[:recipes.indices.size] = recipes.indices
    offsets[:recipes.row_count] = recipes.offsets[:-1]
    offsets[recipes.row_count:] = recipes.indices.size
    if recipes.coefficients is not None:
        coefficients[:recipes.indices.size] = recipes.coefficients
    advance[active] = 1
    starts[1:][active] = np.diff(previous.boundaries) + 1
    np.cumsum(starts, out=starts)
    return columns


def advance_static_history(
    model: RecipePolicy, pool: HistoryPool, slot_ids: torch.Tensor, columns: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Encode settled records, pool them, then advance only occupied and active slots."""
    from kernels._triton_cuda import segmented_readout_forward
    from kernels._triton_history import settled_records

    indices, offsets, coefficients, source, target, actions, operands, changes, positions, starts, advance = columns
    encoded = model.entities.encode_static(indices, offsets, coefficients).float()
    records = settled_records(
        encoded, model._operation_table(), model.role_embeddings.weight, model.category_embeddings.weight,
        model.controls.weight, model.scalar_weight, model.position_weight, actions, operands, changes,
        model.history_before(encoded.index_select(0, source)), model.history_after(encoded.index_select(0, target)),
        model.history_after(model.removed), positions, ADD_TARGET_CONTROL, padded=True,
    )

    def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return segmented_readout_forward(q, k, v, starts, None)[0]

    vectors = model.history._pool_records(records, len(slot_ids), attend)
    return pool.advance(slot_ids, vectors, advance)
