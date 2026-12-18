from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from struct import pack

from autospire import public_decision_pb as wire
from autospire.recipes import DecisionRecipes, RecipeRows, SegmentedRecipeRows
from autospire.representation.recipe_steps import RecipeStep, RecipeTargets


def _rows(*ids: int) -> wire.RecipeRows:
    return wire.RecipeRows(
        row_count=len(ids),
        offsets_u32=pack(f"<{len(ids) + 1}I", *range(len(ids) + 1)),
        indices_u32=pack(f"<{len(ids)}I", *ids),
    )


def _decode(
    entities: wire.RecipeRows, routes: wire.RecipeRouteDomain, *relations: wire.RecipeRelation,
    sections: Sequence[tuple[str, int]] = (),
) -> DecisionRecipes:
    frame = wire.DecisionRecipes(revision="decision", vocabulary_id="test", entities=entities,
                                 relations=list(relations), routes=routes,
                                 sections=[wire.RecipeSection(collection=name, count=count) for name, count in sections])
    return DecisionRecipes.from_wire(wire.DecisionRecipes.from_binary(frame.to_binary()),
                                     revision="decision", table_size=8)


def test_single_candidate_is_forced_even_for_selection_operations() -> None:
    from autospire.representation.recipe_steps import forced_recipe_action

    finish = wire.RecipeActionRoute(operation="finish_selection")
    forced = _decode(_rows(0), wire.RecipeRouteDomain(actions=[finish]))
    assert forced_recipe_action(forced) == 0
    assert not RecipeStep(forced, 0, RecipeTargets((), forced.entities, ()), after=forced).has_choice
    cancel = wire.RecipeActionRoute(operation="cancel", command_ordinal=1)
    decision = _decode(_rows(0), wire.RecipeRouteDomain(actions=[finish, cancel]))
    assert forced_recipe_action(decision) is None
    assert RecipeStep(decision, 1, RecipeTargets((), forced.entities, ()), after=forced).has_choice


def test_actual_block_changes_enter_only_settled_history_without_instance_supervision() -> None:
    import numpy as np
    import torch

    from autospire.torch_model.recipe_policy import RecipePolicy
    from kernels.torch_device import default_device

    device = default_device()
    torch.manual_seed(124)
    model = RecipePolicy(8, 16, operations=("use", "end"), roles=()).to(device)
    routes = wire.RecipeRouteDomain(actions=[
        wire.RecipeActionRoute(operation="use"), wire.RecipeActionRoute(operation="end", command_ordinal=1),
    ])
    before = replace(_decode(_rows(0, 2, 3), routes), sections=(("player", 1), ("hand", 1), ("map", 1)))
    # Draw an unpaired card. The map shifted as a whole but its content stayed the same.
    after = replace(_decode(_rows(0, 2, 5, 3), routes), sections=(("player", 1), ("hand", 2), ("map", 1)))
    targets = RecipeTargets((), after.entities, ())
    draw = RecipeStep(before, 0, targets, after=after)
    quiet = RecipeStep(before, 0, targets, after=before)
    assert draw.observed is not None and draw.observed.before == () and draw.observed.after == (2,)
    assert draw.history_after.row_count == 1
    assert quiet.history_after.row_count == quiet.history_before.row_count == 0
    assert not draw.targets and not quiet.targets
    current, auxiliary, _, _ = model.training_batch_losses((((draw,), (0,), (True,), True),))
    quiet_scores, _, _, _ = model.training_batch_losses((((quiet,), (0,), (True,), True),))
    assert auxiliary.numel() == 0 and current.shape == quiet_scores.shape == (1,)
    assert current[0].item() == quiet_scores[0].item()
    actual, unchanged = model.advance_histories((None, None), ((draw,), (quiet,)))
    assert actual is not None and unchanged is not None
    assert not np.allclose(actual.latest.detach().cpu().tolist(), unchanged.latest.detach().cpu().tolist())
    train_history = model.training_history_readouts((((draw,), 1),))[0][1]
    np.testing.assert_allclose(actual.latest.detach().cpu().tolist(), train_history.detach().cpu().tolist(), atol=3e-6)
    swapped = replace(_decode(_rows(0, 5, 2, 3), routes), sections=after.sections)
    reordered = RecipeStep(after, 0, targets, after=swapped)
    assert reordered.observed is not None and reordered.observed.before == reordered.observed.after == (1, 2)


def test_history_compares_logical_row_values_across_offsets_and_coefficient_layouts() -> None:
    routes = wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="use")])
    dense = _rows(1, 3, 5)
    dense.coefficients_f32 = pack("<3f", 1, 2, 0)
    old = _decode(dense, routes)
    sparse = _rows(7, 1, 3, 5)
    sparse.coefficients_f32 = pack("<2f", 2, 0)
    sparse.coefficient_positions_u32 = pack("<2I", 2, 3)
    supplied = RecipeRows.from_wire(sparse, 8)
    step = RecipeStep(old, 0, RecipeTargets((), old.entities, ()), after=replace(
        old, entities=SegmentedRecipeRows(3, (supplied._slice(1, 2), supplied._slice(2, 4))),
    ))
    assert step.observed is not None and step.observed.before == step.observed.after == ()
    # A different term count cannot align the following row at its old absolute term offset.
    replacement = wire.RecipeRows(row_count=3, offsets_u32=pack("<4I", 0, 2, 2, 3),
                                  indices_u32=pack("<3I", 1, 4, 5), coefficients_f32=pack("<3f", 1, 1, 0))
    changed = RecipeStep(old, 0, step.targets, after=_decode(replacement, routes))
    assert changed.observed is not None and changed.observed.before == changed.observed.after == (0, 1)
