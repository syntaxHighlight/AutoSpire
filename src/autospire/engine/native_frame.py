"""Borrow immutable columns from a published simulator frame."""

from __future__ import annotations

import ctypes as ct
from bisect import bisect_left
from collections.abc import Sequence
from struct import Struct
from typing import TYPE_CHECKING, Any, overload

import numpy as np

from autospire.critic_inputs import CriticDrawOrder, CriticEnemyMoves, CriticInputs
from autospire.engine.native_ext import load_native_extension
from autospire.engine.training_vocabulary import SECTIONS
from autospire.engine.transport import EngineError
from autospire.json_types import JSONObject
from autospire.recipe_wire import RecipeContinuity
from autospire.recipes import (
    DecisionRecipes,
    RecipeAction,
    RecipeOperand,
    RecipeRelation,
    RecipeRoutes,
    RecipeRows,
)
from autospire.representation.recipe_steps import ObservedSectionRows
from autospire.representation.symbols import OPERATIONS, RELATIONS, ROLES

if TYPE_CHECKING:
    from autospire.representation.recipe_steps import RecipeStep

_PAIR = Struct("=II")


class _Column(ct.Structure):
    _fields_ = [("data", ct.c_void_p), ("size", ct.c_size_t)]


class View(ct.Structure):
    _fields_ = [
        ("owner", ct.c_void_p),
        ("act", ct.c_uint32),
        ("floor", ct.c_uint32),
        ("outcome", ct.c_uint32),
        ("advance_ns", ct.c_uint64),
        ("encode_ns", ct.c_uint64),
        ("columns", _Column * 12),
        ("native_steps", ct.c_uint64),
        ("forced_steps", ct.c_uint64),
        ("floors", ct.c_uint32 * 3),
        ("bosses", ct.c_uint32 * 3),
        ("battles", ct.c_uint32),
    ]


def install(lib: ct.CDLL) -> None:
    from autospire.engine import native_routes, native_scene

    native_routes.install(lib)
    native_scene.install(lib)
    lib.training_trajectory_logps.argtypes = [
        ct.c_void_p, ct.POINTER(ct.c_double), ct.c_size_t, ct.POINTER(ct.c_int32),
    ]
    lib.training_trajectory_logps.restype = ct.c_bool


class _Records[T](Sequence[T]):
    """Access individual records for inspection without expanding the whole domain."""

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
    def _read(self, index: int) -> RecipeRelation:
        a, b, k, pos = self.frame.column(4, 4, np.int32)[index].tolist()
        return RecipeRelation(a, b, RELATIONS[k], pos if pos >= 0 else None)


class _Actions(_Records[RecipeAction]):
    # Settlement and planning consult the same chosen action. Keep one record
    # per decision without instantiating the rest of the legal domain.
    _selected: RecipeAction | None = None

    def _read(self, index: int) -> RecipeAction:
        if (selected := self._selected) is not None and selected.command_ordinal == index:
            return selected
        op = OPERATIONS[self.frame.column(5)[index]]
        table = self.frame.column(6, 4, np.int32)
        matched = table[table[:, 0] == index] if len(table) else table
        operands = tuple(
            RecipeOperand(ROLES[role], "scalar" if scalar else "row", value)
            for _, role, scalar, value in matched.tolist()
        )
        selected = RecipeAction(op, index, operands)
        self._selected = selected
        return selected


class _FrameBytes:
    """Read-only NumPy buffer with the same lifetime as its last exported slice."""

    __slots__ = ("__array_interface__", "owner")

    def __init__(self, owner: BorrowedFrame, address: int, size: int) -> None:
        self.owner = owner
        self.__array_interface__ = {
            "version": 3, "typestr": "|u1", "data": (address, True), "shape": (size,),
        }


class BorrowedFrame:
    def __init__(self, lib: ct.CDLL, view: View, owner: object) -> None:
        self.view = view
        self._lib = lib
        self.owner = owner
        self.timings: JSONObject | None = None

    @property
    def nbytes(self) -> int:
        return sum(c.size for c in self.view.columns)

    def array(self, address: int, nbytes: int, dtype: Any) -> np.ndarray:
        # Avoid constructing a different ctypes array class for each column length.
        if not nbytes:
            return np.frombuffer(b"", dtype=dtype)
        return np.asarray(_FrameBytes(self, address, nbytes)).view(dtype)

    def column(self, index: int, width: int = 1, dtype: Any = np.uint32) -> np.ndarray:
        c = self.view.columns[index]
        array = self.array(c.data, c.size, dtype)
        return array.reshape(-1, width) if width > 1 else array

    def _pairs(self, index: int) -> tuple[tuple[int, int], ...]:
        # Decode tuple-valued metadata directly. The unanchored view is local
        # to this call. All columns exported to NumPy still own their frame.
        column = self.view.columns[index]
        if not column.size:
            return ()
        data = ct.memoryview_at(column.data, column.size, readonly=True)
        return tuple(_PAIR.iter_unpack(data))

    def _observed(self) -> ObservedSectionRows:
        from autospire.engine.native_scene import _IntSeq

        before, after = self.column(10, 3), self.column(11, 3)
        return ObservedSectionRows(
            _IntSeq(before[:, 0]), _IntSeq(after[:, 0]),
            before[:, 1:], after[:, 1:],
        )

    def decision(self, revision: str, previous: str | None = None) -> DecisionRecipes:
        offsets = self.column(0)
        rows = RecipeRows(len(offsets) - 1, offsets, self.column(1), self.column(2, dtype=np.float32))
        sections = tuple((SECTIONS[k], n) for k, n in self._pairs(3))
        edges = _Relations(self, self.view.columns[4].size // 16)
        routes = RecipeRoutes(_Actions(self, self.view.columns[5].size // 4))
        observed = (previous, self._observed()) if previous is not None else None
        return DecisionRecipes(revision, rows, sections, edges, routes, native_observed=observed, native_frame=self)

    def continuity(self, previous: str, revision: str) -> RecipeContinuity:
        removed = tuple(self.column(9).tolist()) if self.view.columns[9].size else ()
        return RecipeContinuity(previous, revision, self._pairs(8), removed)

    def critic(self, revision: str) -> CriticInputs:
        values = self.column(7, 3)
        if not len(values):
            return CriticInputs(revision, None, None, None, None, None)
        # Rust emits sorted, short queues. Seek boundaries directly in the
        # strided kind column without allocating NumPy search inputs/results.
        kinds = memoryview(values[:, 0])
        b1 = bisect_left(kinds, 1)
        b2 = bisect_left(kinds, 2, b1)
        b3 = bisect_left(kinds, 3, b2)
        draw = values[:b1]
        normal = values[b1:b2]
        elite = values[b2:b3]
        moves = values[b3:bisect_left(kinds, 4, b3)]
        return CriticInputs(
            revision,
            CriticDrawOrder(draw[:, 1], draw[:, 2]) if len(draw) else None,
            normal[:, 1] if len(normal) else None,
            elite[:, 1] if len(elite) else None,
            CriticEnemyMoves(moves[:, 1], moves[:, 2]) if len(moves) else None,
            None,
        )


class NativeFrame(BorrowedFrame):
    def __init__(self, lib: ct.CDLL, view: View, owner: object, service_ms: float) -> None:
        super().__init__(lib, view, owner)
        self.timings = (
            {"recipe_ffi_ms": service_ms, "recipe_advance_ms": view.advance_ns / 1e6, "recipe_encode_ms": view.encode_ns / 1e6}
            if service_ms
            else None
        )


class BorrowedTrajectory:
    def __init__(self, lib: ct.CDLL, ptr: int, owner: object, boundaries: list[DecisionRecipes]) -> None:
        self._lib = lib
        self.ptr = ptr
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
        output = (ct.c_double * len(steps))()
        if not self._lib.training_trajectory_logps(
            self.ptr, output, len(steps), (ct.c_int32 * len(path))(*path),
        ):
            raise EngineError("Training positions disagree with executed native path")
        return tuple(output)


class NativeTrajectory(BorrowedTrajectory):
    """Own the submitted native actions and their behavior probabilities."""

    def __init__(self, lib: ct.CDLL, opening: DecisionRecipes) -> None:
        ptr, owner = load_native_extension(lib._name).new_trajectory()
        super().__init__(lib, ptr, owner, [opening])
