"""Fixed-size settled-step inputs for whole-actor CUDA graph replay."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch

from autospire.engine.native_ext import load_native_extension
from autospire.representation.packing import HistoryRecords, PackedSettledBatch, history_records
from autospire.representation.symbols import ADD_TARGET_CONTROL

from .history import HistoryPool

if TYPE_CHECKING:
    from autospire.representation.recipe_steps import RecipeStep

    from .recipe_policy import RecipePolicy

_EMPTY_I64 = np.empty(0, dtype=np.int64)
_EMPTY_U32_2D = np.empty((0, 2), dtype=np.uint32)


def _i64_col(col: Sequence[int] | np.ndarray) -> np.ndarray:
    if not len(col):
        return _EMPTY_I64
    if isinstance(col, np.ndarray) and col.dtype == np.int64 and col.flags.c_contiguous:
        return col
    return np.ascontiguousarray(col, dtype=np.int64)


def static_history_layout(batch: int) -> tuple[tuple[int, torch.dtype], ...]:
    side = 28 * batch
    rows, terms, operand_count = 56 * batch, 640 * batch, 8 * batch
    return (
        (terms, torch.int32),
        (rows + 1, torch.int32),
        (terms, torch.float32),
        (side, torch.int32),
        (side, torch.int32),
        (batch * 8, torch.int32),
        (3 * operand_count, torch.int32),
        (side * 4, torch.int32),
        (4 * side, torch.float32),
        (batch + 1, torch.int32),
        (batch, torch.int32),
    )


def prepare_static_history(
    settled: tuple[list[int], list[int], PackedSettledBatch] | None, batch: int,
    *, records: HistoryRecords | None = None,
    out: tuple[np.ndarray, ...] | None = None,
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
        if (
            out is not None
            and recipes.indices.dtype == np.uint32
            and recipes.offsets.dtype == np.uint32
            and recipes.indices.flags.c_contiguous
            and recipes.offsets.flags.c_contiguous
            and records.indices.dtype == np.int64
            and records.indices.flags.c_contiguous
        ):
            try:
                ext = load_native_extension()
            except FileNotFoundError:
                ext = None
            if ext is not None:
                active_arr = np.asarray(active, dtype=np.int64)
                bounds_arr = np.ascontiguousarray(previous.boundaries, dtype=np.int64)
                coeffs = (
                    None if recipes.coefficients is None
                    else np.ascontiguousarray(recipes.coefficients, dtype=np.float32)
                )
                pos = (
                    None if previous.position_values is None
                    else np.ascontiguousarray(previous.position_values.ravel(), dtype=np.float32)
                )
                ok = ext.pack_static_history_into(
                    records.indices, records.sizes, active_arr, bounds_arr,
                    recipes.indices, recipes.offsets, coeffs, pos, batch,
                    out[0], out[1], out[2], out[3], out[4], out[5],
                    out[6], out[7], out[8], out[9], out[10],
                )
                return out if ok else None
        n_before, n_after, _, n_operands, _ = records.sizes
        if (max(n_before, n_after) > side or n_operands > 3 * operand_count
                or recipes.row_count > rows or recipes.indices.size > terms):
            return None
        before, after, action, operand, change = np.split(records.indices, np.cumsum(records.sizes[:-1]))
        # Scalars in historical action operands come from a signed 64-bit column.
        if operand.min(initial=0) < -(2**31) or operand.max(initial=0) >= 2**31:
            return None

    if out is None:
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
    else:
        (
            indices, offsets, coefficients, source, target, actions_flat, operands,
            changes_flat, positions, starts, advance,
        ) = out
        indices.fill(0)
        offsets.fill(0)
        coefficients.fill(1.0)
        source.fill(0)
        target.fill(0)
        actions = actions_flat.reshape(batch, 8)
        actions.fill(0)
        operands.fill(0)
        changes = changes_flat.reshape(side * 2, 2)
        changes.fill(0)
        positions.fill(0)
        starts.fill(0)
        advance.fill(0)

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


def prepare_static_history_direct(
    raw_settled: tuple[list[int], list[int], Sequence[RecipeStep]], batch: int,
    *, out: tuple[np.ndarray, ...] | None = None,
) -> tuple[np.ndarray, ...] | None:
    """Single-pass Rust direct pack of settled RecipeSteps into pinned _Host history views."""
    if out is None:
        return None
    active, lengths, steps = raw_settled
    if any(n != 1 for n in lengths) or active != sorted(active) or active[-1] >= batch:
        return None
    try:
        ext = load_native_extension()
    except FileNotFoundError:
        return None
    step_args = []
    for step in steps:
        csr = step.history_csr
        action = step.history_action
        if (
            csr is None
            or action is None
            or csr.offsets.dtype != np.uint32
            or csr.indices.dtype != np.uint32
            or not csr.offsets.flags.c_contiguous
            or not csr.indices.flags.c_contiguous
            or csr.offsets[0] != 0
        ):
            return None
        coeffs = (
            None if csr.coefficients is None
            else (csr.coefficients if csr.coefficients.dtype == np.float32 and csr.coefficients.flags.c_contiguous
                  else np.ascontiguousarray(csr.coefficients, dtype=np.float32))
        )
        before_pos = step.observed.before_positions
        after_pos = step.observed.after_positions
        if before_pos.dtype != np.uint32 or before_pos.ndim != 2 or before_pos.shape[1] != 2:
            before_pos = np.asarray(before_pos, dtype=np.uint32).reshape(-1, 2) if before_pos.size else _EMPTY_U32_2D
        if after_pos.dtype != np.uint32 or after_pos.ndim != 2 or after_pos.shape[1] != 2:
            after_pos = np.asarray(after_pos, dtype=np.uint32).reshape(-1, 2) if after_pos.size else _EMPTY_U32_2D
        step_args.append((
            step.history_record,
            int(action.operations[0]),
            _i64_col(action.row.roles),
            _i64_col(action.scalar.roles),
            _i64_col(action.scalar.values),
            _i64_col(action.category.roles),
            _i64_col(action.category.values),
            csr.offsets,
            csr.indices,
            coeffs,
            before_pos,
            after_pos,
        ))
    active_arr = np.asarray(active, dtype=np.int64)
    ok = ext.pack_settled_steps_direct_into(
        active_arr, step_args, batch,
        out[0], out[1], out[2], out[3], out[4], out[5],
        out[6], out[7], out[8], out[9], out[10],
    )
    return out if ok else None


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
