"""Single-call PyO3 + rust-numpy native step settlement bridge."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from autospire.engine.native_ext import load_native_extension
from autospire.engine.native_routes import history_from_raw, selected_rows_from_raw
from autospire.engine.native_scene import (
    SYMBOLS,
    _IntSeq,
    _View,
    scene_encoding_from_raw,
    scene_layout_from_raw,
)
from autospire.recipes import RecipeError, RecipeRowGroup, RecipeRows

if TYPE_CHECKING:
    from autospire.representation.recipe_steps import RecipeStep
    from autospire.representation.scene_layout import SceneEncoding, SceneLayout

_SYMBOLS_I32 = np.asarray(SYMBOLS, dtype=np.int32)
_EMPTY_I64 = np.empty(0, dtype=np.int64)


def settle_step(
    step: RecipeStep,
    scene: SceneLayout,
    encoding: SceneEncoding,
    picks: tuple[int, ...],
    has_choice: bool,
    ordered_multi: bool,
    control: int,
) -> tuple[
    SceneLayout,
    SceneEncoding | None,
    RecipeRowGroup | None,
    Sequence[int],
    Sequence[int],
    Sequence[int],
    RecipeRows,
    RecipeRows,
    RecipeRows,
    bytes,
    bytes,
] | None:
    """Fuse after_scene, visible filtering, target_encoding/recipes, history CSR, and planning in one PyO3 call."""
    before_frame = step.decision.native_frame
    after_frame = step.after.native_frame
    native_scene = scene._native
    if (
        before_frame is None
        or after_frame is None
        or native_scene is None
        or not before_frame.view.owner
        or not after_frame.view.owner
        or not native_scene.ptr
    ):
        return None
    ext = load_native_extension(before_frame._lib._name)

    prefix_rows = sum(
        len(p) + len(legal) for p, legal, _ in step.choice_prefixes if len(legal) > 1
    )
    messages = encoding.message_count
    stage_max = max(
        len(encoding.owner_tags),
        2 * len(encoding.map_edges),
        2 * len(encoding.relations),
        max(map(len, encoding.folds), default=0),
    )
    before_stats = (
        scene.token_count,
        encoding.row_count,
        messages,
        stage_max,
        messages + len(encoding.owner_tags),
    )
    picks_arr = np.asarray(picks, dtype=np.int64) if picks else _EMPTY_I64

    try:
        settled = ext.settle_step(
            int(before_frame.view.owner),
            int(after_frame.view.owner),
            int(native_scene.ptr),
            _SYMBOLS_I32,
            scene.noncombat_map_depth,
            step.command_ordinal,
            # Native selections are always rooted at the decision.
            has_choice,
            has_choice,
            picks_arr,
            ordered_multi,
            control,
            prefix_rows,
            before_stats,
        )
    except ValueError as exc:
        raise RecipeError(str(exc)) from exc

    after_scene = scene_layout_from_raw(after_frame, _View(*settled.after_view), scene.noncombat_map_depth)

    visible_before = _IntSeq(settled.visible_before_rows)
    visible_target = _IntSeq(settled.visible_target_rows)
    visible_removed = _IntSeq(settled.visible_removed_rows)

    target_encoding: SceneEncoding | None = None
    target_recipes: RecipeRowGroup | None = None
    if settled.has_target:
        target_encoding = scene_encoding_from_raw(
            after_frame, _View(*settled.target_view), settled.after_row_count,
        )
        t_ptr, t_len, t_count, t_full = settled.target_csr
        if t_full:
            target_recipes = step.after.entities
        else:
            target_recipes = selected_rows_from_raw(after_frame, t_ptr, t_len, t_count)

    h_ptr, h_len, h_before_count, h_after_count = settled.history_csr
    history_before, history_after, history_csr = history_from_raw(
        before_frame, h_ptr, h_len, h_before_count, h_after_count,
    )
    return (
        after_scene,
        target_encoding,
        target_recipes,
        visible_before,
        visible_target,
        visible_removed,
        history_before,
        history_after,
        history_csr,
        settled.history_record,
        settled.planning_record,
    )
