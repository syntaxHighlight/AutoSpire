"""Validated, read-only views of numeric embedding recipes."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from autospire.engine.native_frame import BorrowedFrame
    from autospire.engine.training_vocabulary import InstalledVocabulary

    from .representation.recipe_steps import ObservedSectionRows


class RecipeError(ValueError):
    """A recipe frame violates its native or identity contract."""


@dataclass(frozen=True, slots=True)
class RecipeVocabulary:
    message: InstalledVocabulary
    table_size: int


type RecipeUnsignedColumn = NDArray[np.uint16] | NDArray[np.uint32]


@dataclass(frozen=True, slots=True, eq=False)
class RecipeRows:
    row_count: int
    offsets: RecipeUnsignedColumn
    indices: RecipeUnsignedColumn
    coefficients: NDArray[np.float32] | None
    coefficient_positions: NDArray[np.uint32] | None = None

    @property
    def parts(self) -> tuple[RecipeRows, ...]:
        return (self,)

    def _slice(self, start: int, end: int) -> RecipeRows:
        if start == 0 and end == self.row_count:
            return self
        offsets = self.offsets[start:end + 1]
        origin = int(self.offsets[0])
        first, limit = int(offsets[0]), int(offsets[-1])
        terms = slice(first - origin, limit - origin)
        positions = self.coefficient_positions
        coefficients = self.coefficients
        if positions is not None:
            assert coefficients is not None
            if positions.size:
                explicit = slice(positions.searchsorted(first), positions.searchsorted(limit))
                positions = positions[explicit]
                coefficients = coefficients[explicit]
        elif coefficients is not None:
            coefficients = coefficients[terms]
        return RecipeRows(end - start, offsets, self.indices[terms], coefficients, positions)


@dataclass(frozen=True, slots=True, eq=False)
class SegmentedRecipeRows:
    """Flat ordered leaf views of the logical rows, including borrowed ranges."""

    row_count: int
    parts: tuple[RecipeRows, ...]


@dataclass(frozen=True, slots=True, eq=False)
class BorrowedRecipeRows:
    """Keep the complete native CSR unexpanded when actor and teacher use selected rows."""

    row_count: int
    frame: BorrowedFrame
    _parts: tuple[RecipeRows, ...] | None = field(init=False, default=None, repr=False)

    @property
    def parts(self) -> tuple[RecipeRows, ...]:
        parts = self._parts
        if parts is None:
            frame = self.frame
            parts = (RecipeRows(self.row_count, frame.column(0), frame.column(1), frame.column(2, dtype=np.float32)),)
            object.__setattr__(self, "_parts", parts)
        return parts


type RecipeRowGroup = RecipeRows | SegmentedRecipeRows | BorrowedRecipeRows


def _borrow_rows(rows: RecipeRowGroup, start: int, end: int) -> Iterator[RecipeRows]:
    offset = 0
    for part in rows.parts:
        boundary = offset + part.row_count
        if start < boundary and offset < end:
            yield part._slice(max(0, start - offset), min(part.row_count, end - offset))
        if end <= boundary:
            break
        offset = boundary


@dataclass(frozen=True, slots=True)
class RecipeRelation:
    source: int
    target: int
    kind: str
    position: int | None


@dataclass(frozen=True, slots=True)
class RecipeOperand:
    role: str
    kind: Literal["row", "scalar"]
    value: int


@dataclass(frozen=True, slots=True)
class RecipeAction:
    operation: str
    command_ordinal: int
    operands: tuple[RecipeOperand, ...]


@dataclass(frozen=True, slots=True)
class RecipeRoutes:
    actions: Sequence[RecipeAction]


@dataclass(frozen=True, slots=True, eq=False)
class DecisionRecipes:
    revision: str
    entities: RecipeRowGroup
    sections: tuple[tuple[str, int], ...]
    relations: Sequence[RecipeRelation]
    routes: RecipeRoutes | None = None
    native_observed: tuple[str, ObservedSectionRows] | None = None
    native_frame: BorrowedFrame | None = field(default=None, repr=False, compare=False)
