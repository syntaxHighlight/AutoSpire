"""Compile action indices and own a single CSR allocation per settled step."""

from __future__ import annotations

import ctypes as ct
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from autospire.engine.native_ext import load_native_extension
from autospire.recipes import DecisionRecipes, RecipeError, RecipeRows
from autospire.representation.symbols import OPERATIONS, ROLES, validate_symbols

if TYPE_CHECKING:
    from autospire.engine.native_frame import BorrowedFrame
    from autospire.representation.recipe_steps import ActionRoutes
    from autospire.representation.scene_layout import SceneEncoding, SceneLayout


_OPERATIONS = validate_symbols(OPERATIONS)
_ROLES = validate_symbols(ROLES)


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
    from autospire.representation.recipe_steps import ActionRoutes, OperandRoutes

    frame = decision.native_frame
    if (
        frame is None
        or not frame.view.owner
        or (operation_ids is not _OPERATIONS and operation_ids != _OPERATIONS)
        or (role_ids is not _ROLES and role_ids != _ROLES)
    ):
        return None
    layout = None
    if ordinal is None:
        if scene is None or scene._native is None or encoding is not scene.actor_encoding():
            return None
        layout = scene._native.ptr
    elif ordinal < 0:
        raise RecipeError("Invalid settled action ordinal")
    assert decision.routes is not None
    choice = decision.routes.choice is not None
    count = 1 if choice or ordinal is not None else len(decision.routes.actions)
    ext = load_native_extension(frame._lib._name)
    try:
        buffer = ext.action_routes(
            int(frame.view.owner), int(layout or 0),
            _OPERATIONS["travel"], _ROLES["row"], _ROLES["col"], len(OPERATIONS),
            -1 if ordinal is None else ordinal, choice,
        )
    except ValueError as exc:
        raise RecipeError(str(exc)) from exc
    buffer.setflags(write=False)
    cursor = 4 + count
    empty = OperandRoutes((), (), ())

    def group(size: int) -> OperandRoutes:
        nonlocal cursor
        if not size:
            return empty
        start = cursor
        cursor += 3 * size
        return OperandRoutes(buffer[start:start + size], buffer[start + size:start + 2 * size], buffer[start + 2 * size:cursor])

    row, scalar, position, preview = map(group, buffer[:4].tolist())
    return ActionRoutes(buffer[4:4 + count], row, scalar, empty, position, preview)


def selected_rows_from_raw(
    frame: BorrowedFrame, data: int, size: int, count: int,
) -> RecipeRows:
    buffer: Any = (ct.c_uint32 * size).from_address(data)
    buffer.owner = frame
    raw = memoryview(buffer).toreadonly()
    terms = (size - count - 1) // 2
    offsets = np.frombuffer(raw, dtype=np.uint32, count=count + 1)
    indices = np.frombuffer(raw, dtype=np.uint32, count=terms, offset=offsets.nbytes)
    weights = np.frombuffer(raw, dtype=np.float32, offset=offsets.nbytes + indices.nbytes)
    return RecipeRows(count, offsets, indices, weights)


def select_rows(decision: DecisionRecipes, rows: np.ndarray) -> RecipeRows | None:
    """Select an int64 row array from a native frame into one contiguous CSR buffer in Rust."""
    frame = decision.native_frame
    if frame is None or not frame.view.owner:
        return None
    count = int(rows.size)
    ext = load_native_extension(frame._lib._name)
    rows_i64 = (
        rows if rows.dtype == np.int64 and rows.flags.c_contiguous
        else np.ascontiguousarray(rows, dtype=np.int64)
    )
    try:
        data, size_val = ext.select_rows(int(frame.view.owner), rows_i64)
    except ValueError as exc:
        raise RecipeError(str(exc)) from exc
    return selected_rows_from_raw(frame, data, size_val, count)


def history_from_raw(
    first: BorrowedFrame, data: int, size: int, before_count: int, after_count: int,
) -> tuple[RecipeRows, RecipeRows, RecipeRows]:
    rows = before_count + after_count
    full = selected_rows_from_raw(first, data, size, rows)
    return full._slice(0, before_count), full._slice(before_count, rows), full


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
