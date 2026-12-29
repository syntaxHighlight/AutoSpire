"""Compact action-route columns and native PyActionRoutes conversion."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from autospire.engine.native import load_native_extension
from autospire.recipes import RecipeError

type IndexColumn = tuple[int, ...] | NDArray[np.int64] | NDArray[np.int32]


@dataclass(frozen=True, slots=True)
class OperandRoutes:
    owners: IndexColumn
    roles: IndexColumn
    values: IndexColumn


_EMPTY_OPERANDS = OperandRoutes((), (), ())


@dataclass(frozen=True, slots=True)
class ActionRoutes:
    operations: IndexColumn
    group_ids: IndexColumn
    row: OperandRoutes
    scalar: OperandRoutes
    position: OperandRoutes = OperandRoutes((), (), ())
    preview: OperandRoutes = OperandRoutes((), (), ())
    packed: NDArray[np.int64] | None = field(default=None, repr=False, compare=False)
    _native: Any = field(default=None, repr=False, compare=False)


def route_columns(raw_routes: Any) -> ActionRoutes:
    operations = raw_routes.operations
    groups: list[OperandRoutes] = []
    for i in range(4):
        owners, roles, values = raw_routes.group(i)
        groups.append(OperandRoutes(owners, roles, values) if owners.size else _EMPTY_OPERANDS)
    row, preview, scalar, position = groups
    return ActionRoutes(operations, raw_routes.group_ids, row, scalar, position, preview, _native=raw_routes)


def _to_i32_list(col: Any) -> list[int] | None:
    arr = np.asarray(col, dtype=np.int64)
    if arr.size and (arr.min() < -(2**31) or arr.max() >= 2**31):
        return None
    return arr.tolist()


def compact_actions(routes: ActionRoutes) -> Any | None:
    """Borrow native PyActionRoutes or construct one for standalone decisions."""
    if routes._native is not None:
        return routes._native
    ops = _to_i32_list(routes.operations)
    group_ids = _to_i32_list(routes.group_ids)
    if ops is None or group_ids is None:
        return None
    group_args: list[tuple[list[int], list[int], list[int]]] = []
    for group in (routes.row, routes.preview, routes.scalar, routes.position):
        owners = _to_i32_list(group.owners)
        roles = _to_i32_list(group.roles)
        values = _to_i32_list(group.values)
        if owners is None or roles is None or values is None:
            return None
        if len(roles) != len(owners) or len(values) != len(owners):
            raise RecipeError("Mismatched action operand column lengths")
        group_args.append((owners, roles, values))
    return load_native_extension().PyActionRoutes(ops, group_ids, *group_args)
