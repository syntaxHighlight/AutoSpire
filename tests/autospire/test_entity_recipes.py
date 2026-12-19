from __future__ import annotations

import numpy as np
import pytest

from autospire.recipes import (
    DecisionRecipes,
    RecipeAction,
    RecipeOperand,
    RecipeRelation,
    RecipeRoutes,
    RecipeRows,
    SegmentedRecipeRows,
    _borrow_rows,
)


def _rows(
    offsets: tuple[int, ...],
    indices: tuple[int, ...] = (),
    coefficients: tuple[float, ...] | None = None,
    *,
    offsets_narrow: bool = False,
    indices_narrow: bool = False,
    positions: tuple[int, ...] | None = None,
) -> RecipeRows:
    return RecipeRows(
        row_count=len(offsets) - 1,
        offsets=np.array(offsets, dtype=np.uint16) if offsets_narrow else np.array(offsets, dtype=np.uint32),
        indices=np.array(indices, dtype=np.uint16) if indices_narrow else np.array(indices, dtype=np.uint32),
        coefficients=None if coefficients is None else np.array(coefficients, dtype=np.float32),
        coefficient_positions=None if positions is None else np.array(positions, dtype=np.uint32),
    )


@pytest.mark.parametrize(("offsets_narrow", "indices_narrow"), [(False, False), (True, False), (False, True), (True, True)])
def test_recipe_rows_slice_preserves_independent_widths_and_sparse_coefficients(
    offsets_narrow: bool, indices_narrow: bool,
) -> None:
    index = 65535 if indices_narrow else 65536
    rows = _rows(
        (0, 1, 3, 3, 4), (index, 0, 1, 2), (0.0, -1.5),
        offsets_narrow=offsets_narrow, indices_narrow=indices_narrow, positions=(0, 2),
    )
    assert rows.parts == (rows,)
    assert rows._slice(0, rows.row_count) is rows

    middle = rows._slice(1, 3)
    assert middle.row_count == 2
    assert middle.offsets.dtype == (np.uint16 if offsets_narrow else np.uint32)
    assert middle.indices.dtype == (np.uint16 if indices_narrow else np.uint32)
    assert middle.offsets.tolist() == [1, 3, 3]
    assert middle.indices.tolist() == [0, 1]
    assert middle.coefficients is not None and middle.coefficients.tolist() == [-1.5]
    assert middle.coefficient_positions is not None and middle.coefficient_positions.tolist() == [2]
    for parent, child in (
        (rows.offsets, middle.offsets),
        (rows.indices, middle.indices),
        (rows.coefficients, middle.coefficients),
        (rows.coefficient_positions, middle.coefficient_positions),
    ):
        assert parent is not None and child is not None
        assert np.shares_memory(parent, child)


@pytest.mark.parametrize("packed", [False, True])
def test_segmented_recipe_rows_borrow_leaf_views_across_parts(packed: bool) -> None:
    base = _rows(
        (0, 1, 3, 3, 4, 5), (0, 1, 2, 3, 4),
        (0.5, -1.0, 0.0, 2.0) if packed else (1.0, 0.5, -1.0, 0.0, 2.0),
        offsets_narrow=packed, indices_narrow=packed, positions=(1, 2, 3, 4) if packed else None,
    )
    fresh = _rows((0, 1, 2), (6, 7))
    segmented = SegmentedRecipeRows(
        6,
        (fresh._slice(0, 1), base._slice(1, 3), fresh._slice(1, 2), base._slice(3, 5)),
    )
    assert segmented.row_count == 6
    assert [part.indices.tolist() for part in segmented.parts] == [[6], [1, 2], [7], [3, 4]]

    weighted = segmented.parts[1]
    assert weighted.offsets.tolist() == [1, 3, 3]
    assert base.coefficients is not None and weighted.coefficients is not None
    for parent, child in ((base.indices, weighted.indices), (base.offsets, weighted.offsets),
                          (base.coefficients, weighted.coefficients)):
        assert np.shares_memory(parent, child)
    assert segmented.parts[0].indices.base is segmented.parts[2].indices.base

    borrowed = tuple(_borrow_rows(segmented, 2, 5))
    assert borrowed[1] is segmented.parts[2]
    assert [part.indices.tolist() for part in borrowed] == [[], [7], [3]]
    assert [part.offsets.tolist() for part in borrowed] == [[3, 3], [1, 2], [3, 4]]
    assert borrowed[2].coefficients is not None
    assert borrowed[2].coefficients.tolist() == [0.0]
    if packed:
        assert base.coefficient_positions is not None and weighted.coefficient_positions is not None
        assert np.shares_memory(base.coefficient_positions, weighted.coefficient_positions)
        assert weighted.coefficient_positions.tolist() == [1, 2]
        assert borrowed[2].coefficient_positions is not None
        assert borrowed[2].coefficient_positions.tolist() == [3]


def test_decision_recipes_preserve_sections_relations_and_routes() -> None:
    entities = _rows((0, 1, 2), (3, 4))
    relations = (
        RecipeRelation(source=0, target=1, kind="first", position=0),
        RecipeRelation(source=1, target=0, kind="second", position=None),
    )
    routes = RecipeRoutes((
        RecipeAction("select_one", 0, (RecipeOperand("source", "row", 1),)),
        RecipeAction("finish_selection", 1, ()),
    ))
    decision = DecisionRecipes(
        revision="step",
        entities=entities,
        sections=(("first", 1), ("last", 1)),
        relations=relations,
        routes=routes,
    )
    assert decision.revision == "step"
    assert decision.sections == (("first", 1), ("last", 1))
    assert [(e.source, e.target, e.kind, e.position) for e in decision.relations] == [
        (0, 1, "first", 0), (1, 0, "second", None),
    ]
    assert decision.routes is routes
    assert decision.routes.actions[0].operands[0] == RecipeOperand("source", "row", 1)
