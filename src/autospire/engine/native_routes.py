"""Compile action indices and own a single CSR allocation per settled step."""

from __future__ import annotations

import ctypes as ct
from collections.abc import Mapping, Sequence
from struct import Struct
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from autospire.engine.native_ext import load_native_extension
from autospire.recipes import DecisionRecipes, RecipeError, RecipeRows
from autospire.representation.recipe_steps import ActionRoutes, OperandRoutes
from autospire.representation.symbols import OPERATIONS, ROLES, validate_symbols

if TYPE_CHECKING:
    from autospire.engine.native_frame import BorrowedFrame
    from autospire.representation.scene_layout import SceneEncoding, SceneLayout


_OPERATIONS = validate_symbols(OPERATIONS)
_ROLES = validate_symbols(ROLES)
_ROUTE_COUNTS = Struct("=5i")
_EMPTY = OperandRoutes((), (), ())


def install(lib: ct.CDLL) -> None:
    lib.training_compact_history.argtypes = [
        ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t),
    ]
    lib.training_compact_history.restype = ct.c_void_p


def action_routes(
    decision: DecisionRecipes,
    operation_ids: Mapping[str, int],
    role_ids: Mapping[str, int],
    scene: SceneLayout | None = None,
    encoding: SceneEncoding | None = None,
    *,
    ordinal: int | None = None,
) -> ActionRoutes | None:
    frame = decision.native_frame
    if (
        frame is None
        or not frame.view.owner
        or (operation_ids is not _OPERATIONS and operation_ids != _OPERATIONS)
        or (role_ids is not _ROLES and role_ids != _ROLES)
    ):
        return None
    if ordinal is None:
        if scene is None or (native := scene._native) is None or native.frame is not frame or encoding is not native.actor:
            return None
        return native.actions
    if ordinal < 0:
        raise RecipeError("Invalid settled action ordinal")
    ext = load_native_extension(frame._lib._name)
    try:
        buffer = ext.action_routes(
            int(frame.view.owner), 0, _OPERATIONS["travel"], _ROLES["row"], _ROLES["col"], ordinal,
        )
    except ValueError as exc:
        raise RecipeError(str(exc)) from exc
    buffer.setflags(write=False)
    return route_columns(buffer)


def route_columns(buffer: NDArray[np.int32]) -> ActionRoutes:
    sizes = _ROUTE_COUNTS.unpack_from(buffer)
    cursor = buffer.size - 3 * sum(sizes)
    operations = buffer[5:cursor]
    groups = [_EMPTY] * 5
    for i, size in enumerate(sizes):
        if size:
            start = cursor
            cursor += 3 * size
            groups[i] = OperandRoutes(
                buffer[start:start + size], buffer[start + size:start + 2 * size], buffer[start + 2 * size:cursor],
            )
    row, preview, scalar, category, position = groups
    return ActionRoutes(operations, row, scalar, category, position, preview, _native=buffer)


def compact_actions(routes: ActionRoutes) -> NDArray[np.int32] | None:
    """Borrow native routes or encode standalone decisions in the same column order."""
    if routes._native is not None:
        return routes._native
    groups = routes.row, routes.preview, routes.scalar, routes.category, routes.position
    sizes = [len(group.owners) for group in groups]
    columns = [sizes, routes.operations]
    for group, size in zip(groups, sizes, strict=True):
        if len(group.roles) != size or len(group.values) != size:
            raise RecipeError("Mismatched action operand column lengths")
        columns.extend((group.owners, group.roles, group.values))
    data = np.concatenate(columns, dtype=np.int64, casting="unsafe")
    if data.min() < -(2**31) or data.max() >= 2**31:
        return None
    return data.astype(np.int32)


def selected_row_columns(csr: NDArray[np.uint32], count: int) -> RecipeRows:
    end = count + 1
    split = end + (csr.size - end) // 2
    return RecipeRows(count, csr[:end], csr[end:split], csr[split:].view(np.float32))


def selected_rows_from_raw(
    frame: BorrowedFrame, data: int, size: int, count: int,
) -> RecipeRows:
    return selected_row_columns(frame.array(data, 4 * size, np.uint32), count)


def select_rows(decision: DecisionRecipes, rows: NDArray[np.int32]) -> RecipeRows | None:
    """Select an int32 row array from a native frame into one contiguous CSR buffer in Rust."""
    frame = decision.native_frame
    if frame is None or not frame.view.owner:
        return None
    count = int(rows.size)
    ext = load_native_extension(frame._lib._name)
    try:
        data, size_val = ext.select_rows(int(frame.view.owner), rows)
    except ValueError as exc:
        raise RecipeError(str(exc)) from exc
    return selected_rows_from_raw(frame, data, size_val, count)


def history_from_raw(
    first: BorrowedFrame, data: int, size: int, before_count: int, after_count: int,
) -> tuple[RecipeRows, RecipeRows, RecipeRows]:
    rows = before_count + after_count
    full = selected_rows_from_raw(first, data, size, rows)
    # Native history is a single dense CSR starting at offset 0. Both sides
    # share the boundary offset and split their term columns at that offset.
    offsets, ids, weights = full.offsets, full.indices, full.coefficients
    assert weights is not None
    split = int(offsets[before_count])
    before = RecipeRows(before_count, offsets[:before_count + 1], ids[:split], weights[:split])
    after = RecipeRows(after_count, offsets[before_count:], ids[split:], weights[split:])
    return before, after, full


def compact_history(
    decision: DecisionRecipes,
    after: DecisionRecipes,
    before_rows: Sequence[int],
    after_rows: Sequence[int],
) -> tuple[RecipeRows, RecipeRows, RecipeRows] | None:
    first, last = decision.native_frame, after.native_frame
    if first is None or last is None or not first.view.owner or not last.view.owner:
        return None
    old = np.asarray(before_rows, dtype=np.uint32)
    new = np.asarray(after_rows, dtype=np.uint32)
    size = ct.c_size_t()
    data = first._lib.training_compact_history(
        first.view.owner, old.ctypes.data, old.size, last.view.owner, new.ctypes.data, new.size, size,
    )
    if not data:
        raise RecipeError("Invalid native history rows")
    return history_from_raw(first, data, size.value, len(before_rows), len(after_rows))
