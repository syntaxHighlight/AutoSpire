"""Zero-copy native frame views, trajectory boundaries, and CSR row selection."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any, overload

import numpy as np
from numpy.typing import NDArray

from autospire.critic_inputs import CriticDrawOrder, CriticEnemyMoves, CriticInputs, CriticUnknownRooms
from autospire.engine import EngineError
from autospire.engine.training_vocabulary import SECTIONS
from autospire.recipes import (
    BorrowedRecipeRows,
    DecisionRecipes,
    RecipeAction,
    RecipeContinuity,
    RecipeError,
    RecipeOperand,
    RecipeRelation,
    RecipeRoutes,
    RecipeRows,
)
from autospire.representation.scene_schema import OPERATIONS, RELATIONS, ROLES, validate_symbols

if TYPE_CHECKING:
    from autospire.representation.recipe_steps import RecipeStep

_OPERATIONS = validate_symbols(OPERATIONS)
_ROLES = validate_symbols(ROLES)


# ============================================================================
# Lazy sequence wrappers over zero-copy NumPy views
# ============================================================================

class _Edges(Sequence[RecipeRelation]):
    """Expose the diagnostic records lazily. Training reads only the columns."""

    __slots__ = ("dst", "kind", "pos", "src")

    def __init__(
        self,
        src: NDArray[np.int32],
        dst: NDArray[np.int32],
        kind: NDArray[np.int32],
        pos: NDArray[np.int32],
    ) -> None:
        self.src, self.dst, self.kind, self.pos = src, dst, kind, pos

    def __len__(self) -> int:
        return self.src.size

    @overload
    def __getitem__(self, index: int) -> RecipeRelation: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[RecipeRelation, ...]: ...
    def __getitem__(self, index: int | slice) -> RecipeRelation | tuple[RecipeRelation, ...]:
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        pos = int(self.pos[index])
        return RecipeRelation(
            int(self.src[index]),
            int(self.dst[index]),
            RELATIONS[int(self.kind[index])],
            None if pos < 0 else pos,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Sequence) or isinstance(other, (str, bytes)):
            return NotImplemented
        return tuple(self) == tuple(other)

    def __hash__(self) -> int:
        return hash(tuple(self))


class NativePairs(Sequence[tuple[int, int]]):
    """Expose diagnostic index pairs lazily. Training reads only the compiled columns."""

    __slots__ = ("first", "second")

    def __init__(self, first: np.ndarray, second: np.ndarray) -> None:
        self.first, self.second = first, second

    def __len__(self) -> int:
        return self.first.size

    def __iter__(self) -> Iterator[tuple[int, int]]:
        return zip(self.first.tolist(), self.second.tolist(), strict=True)

    @overload
    def __getitem__(self, index: int) -> tuple[int, int]: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[tuple[int, int], ...]: ...
    def __getitem__(self, index: int | slice) -> tuple[int, int] | tuple[tuple[int, int], ...]:
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        return int(self.first[index]), int(self.second[index])

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Sequence) or isinstance(other, (str, bytes)):
            return NotImplemented
        return tuple(self) == tuple(other)

    def __hash__(self) -> int:
        return hash(tuple(self))


# ============================================================================
# Frame & Trajectory wrappers backed by PyFrame / PyTrajectory
# ============================================================================

class _Records[T](Sequence[T]):
    """Access individual records for inspection without expanding the whole domain."""

    __slots__ = ("_count", "frame")

    def __init__(self, frame: BorrowedFrame, count: int) -> None:
        self.frame = frame
        self._count = count

    def __len__(self) -> int:
        return self._count

    def _read(self, index: int) -> T:
        raise NotImplementedError

    @overload
    def __getitem__(self, index: int) -> T: ...
    @overload
    def __getitem__(self, index: slice) -> tuple[T, ...]: ...
    def __getitem__(self, index: int | slice) -> T | tuple[T, ...]:
        if isinstance(index, slice):
            return tuple(self._read(i) for i in range(*index.indices(self._count)))
        return self._read(range(self._count)[index])


class _Relations(_Records[RecipeRelation]):
    __slots__ = ()

    def _read(self, index: int) -> RecipeRelation:
        a, b, k, pos = self.frame.column(4, 4)[index].tolist()
        return RecipeRelation(a, b, RELATIONS[k], pos if pos >= 0 else None)


class _Actions(_Records[RecipeAction]):
    __slots__ = ("_selected",)

    def __init__(self, frame: BorrowedFrame, count: int) -> None:
        super().__init__(frame, count)
        self._selected: RecipeAction | None = None

    def _read(self, index: int) -> RecipeAction:
        if (selected := self._selected) is not None and selected.command_ordinal == index:
            return selected
        op_id, raw_operands = self.frame._raw.action_record(index)
        operands = tuple(
            RecipeOperand(ROLES[r], "scalar" if k else "row", v)
            for r, k, v in raw_operands
        )
        selected = RecipeAction(OPERATIONS[op_id], index, operands)
        self._selected = selected
        return selected


class BorrowedFrame:
    """Zero-copy Python view over a PyO3 `PyFrame`."""

    __slots__ = ("__weakref__", "_ext", "_raw", "owner")

    def __init__(self, raw: Any, owner: object = None, *, ext: Any = None) -> None:
        self._raw = raw
        self.owner = owner
        self._ext = ext

    @property
    def view(self) -> Any:
        return self._raw

    @property
    def nbytes(self) -> int:
        return int(self._raw.nbytes)

    @property
    def scene_kind(self) -> int:
        raw_kind = getattr(self._raw, "scene_kind", None)
        if raw_kind is not None:
            return int(raw_kind)
        if getattr(self._raw, "in_combat", 0):
            return 0
        sections = {SECTIONS[k] for k, n in self._raw.sections_raw() if n > 0}
        if "combat" in sections:
            return 0
        if "selection" in sections:
            return 1
        return 3

    @property
    def cleared_act3_first_boss(self) -> bool:
        raw_cleared = getattr(self._raw, "cleared_act3_first_boss", None)
        if raw_cleared is not None:
            return bool(raw_cleared)
        return int(getattr(self._raw, "outcome", 0)) == 1

    def column(self, index: int, width: int = 1) -> np.ndarray:
        array: np.ndarray = self._raw.column(index)
        return array.reshape(-1, width) if width > 1 else array

    def _sections(self) -> tuple[tuple[str, int], ...]:
        return tuple((SECTIONS[k], n) for k, n in self._raw.sections_raw())

    def decision(self, revision: str) -> DecisionRecipes:
        rows = BorrowedRecipeRows(int(self._raw.row_count), self)
        edges = _Relations(self, int(self._raw.edge_count))
        routes = RecipeRoutes(_Actions(self, int(self._raw.operation_count)))
        return DecisionRecipes(
            revision, rows, self._sections(), edges, routes, native_observed=None, native_frame=self,
        )

    def continuity(self, previous: str, revision: str) -> RecipeContinuity:
        col9 = self.column(9)
        removed = tuple(col9.tolist()) if col9.size else ()
        column = self.column(8)
        pairs = NativePairs(column[::2], column[1::2]) if column.size else ()
        return RecipeContinuity(previous, revision, pairs, removed)

    def critic(self, revision: str) -> CriticInputs:
        if not self._raw.has_critic:
            return CriticInputs(revision, None, None, None, None, None)
        b1, b2, b3, b4, b5, known_draw = self._raw.decode_critic()
        values = self.column(7, 4)
        draw = values[:b1]
        normal = values[b1:b2]
        elite = values[b2:b3]
        moves = values[b3:b4]
        rooms = values[b4:b5]
        byte_col = 0 if np.little_endian else -1
        draw_order = None
        if known_draw:
            next_turn = draw[:, 3:4].view(np.uint8)[:, byte_col]
            draw_order = CriticDrawOrder(draw[:, 1], draw[:, 2], next_turn)
        previews = None
        if len(rooms):
            room_kinds = rooms[:, 2:3].view(np.uint8)[:, byte_col]
            event_defs = rooms[:, 3]
            previews = CriticUnknownRooms(
                rooms[:, 1],
                room_kinds,
                event_defs if bool(np.any(event_defs)) else None,
            )
        return CriticInputs(
            revision,
            draw_order,
            normal[:, 1] if len(normal) else None,
            elite[:, 1] if len(elite) else None,
            CriticEnemyMoves(moves[:, 1], moves[:, 2]) if len(moves) else None,
            previews,
        )


class BorrowedTrajectory:
    """Wrapper over a PyO3 `PyTrajectory` enforcing decision boundary alignment."""

    __slots__ = ("_raw", "boundaries", "owner")

    def __init__(self, raw: Any, owner: object, boundaries: list[DecisionRecipes]) -> None:
        self._raw = raw
        self.owner = owner
        self.boundaries = boundaries

    def logps(self, steps: Sequence[RecipeStep]) -> tuple[float, ...]:
        if len(self.boundaries) != len(steps) + 1:
            raise EngineError("Missing native trajectory boundary")
        path = []
        for index, step in enumerate(steps):
            if step.decision is not self.boundaries[index] or step.after is not self.boundaries[index + 1]:
                raise EngineError("Training step belongs to a different native boundary")
            path.append(step.command_ordinal)
        try:
            return tuple(self._raw.logps(path))
        except ValueError as exc:
            raise EngineError(str(exc)) from exc


def selected_row_columns(csr: NDArray[np.uint32], count: int) -> RecipeRows:
    end = count + 1
    split = end + (csr.size - end) // 2
    return RecipeRows(count, csr[:end], csr[end:split], csr[split:].view(np.float32))


def select_rows(decision: DecisionRecipes, rows: NDArray[np.int32]) -> RecipeRows | None:
    """Select an int32 row array from a native frame into one contiguous CSR buffer in Rust."""
    frame = decision.native_frame
    if frame is None:
        return None
    count = int(rows.size)
    try:
        csr = frame._raw.select_rows(rows)
    except ValueError as exc:
        raise RecipeError(str(exc)) from exc
    return selected_row_columns(csr, count)
