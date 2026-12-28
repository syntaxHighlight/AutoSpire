"""Fixed-capacity root routes for a full Actor CUDA graph."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
from numpy.typing import NDArray

from autospire.engine.native import load_native_extension
from autospire.recipes import RecipeError
from autospire.representation.routes import compact_actions
from autospire.torch_model.static_buckets import (
    StaticActionBucketSpec,
    default_action_bucket,
)

if TYPE_CHECKING:
    from autospire.representation.recipe_steps import PreparedRecipeDecision

    from .sampling_policy import SamplingPolicy


def _sampling_width(batch: int) -> int:
    # A single decision can have more than 128 legal actions. Only the
    # dense graph pads its CDF to the entire action column capacity.
    return default_action_bucket(batch).max_choices


def static_actions_layout(
    batch: int, *, spec: StaticActionBucketSpec | None = None,
) -> tuple[tuple[int, torch.dtype], ...]:
    bucket = default_action_bucket(batch) if spec is None else spec
    return (
        (bucket.action_cap * 4, torch.int32),
        (bucket.operand_cap * 3, torch.int32),
        (bucket.batch + 1, torch.int32),
        (bucket.batch, torch.float32),
        (bucket.action_cap, torch.int32),
        (bucket.action_cap, torch.float32),
    )


def fill_static_action_scene_kinds(
    starts: np.ndarray,
    scene_kinds: Sequence[int],
    out_scene_kinds: np.ndarray,
) -> None:
    """Populate per-action scene_kind IDs; fill inactive trailing padding with -1 sentinel."""
    out_scene_kinds.fill(-1)
    for i, kind in enumerate(scene_kinds):
        s0, s1 = int(starts[i]), int(starts[i + 1])
        if s1 > s0:
            out_scene_kinds[s0:s1] = int(kind)


def fill_static_action_inv_temps(
    starts: np.ndarray,
    scene_kinds: Sequence[int],
    inv_temps: Sequence[float] | None,
    out_inv_temps: np.ndarray,
) -> None:
    """Populate per-action inverse sampling temperature (always 1.0 for combat and padding)."""
    out_inv_temps.fill(1.0)
    if inv_temps is None:
        return
    for i, (kind, inv_t) in enumerate(zip(scene_kinds, inv_temps, strict=True)):
        if int(kind) == 0 or inv_t == 1.0:
            continue
        s0, s1 = int(starts[i]), int(starts[i + 1])
        if s1 > s0:
            out_inv_temps[s0:s1] = float(inv_t)


def prepare_actions_direct(
    items: Sequence[PreparedRecipeDecision],
    key_starts: Sequence[int],
    output_spans: Sequence[tuple[int, int]],
    entity_offset: int,
    uniforms: NDArray[np.float32],
    sampling_width: int,
    batch: int,
    *,
    out: tuple[np.ndarray, ...],
    spec: StaticActionBucketSpec | None = None,
) -> tuple[np.ndarray, ...] | None:
    """Single-pass Rust direct scatter of per-decision ActionRoutes into pinned _Host action views."""
    bucket = default_action_bucket(batch) if spec is None else spec
    ext = load_native_extension()
    direct_items = []
    for item in items:
        buffer = compact_actions(item.actions)
        if buffer is None:
            raise RecipeError("prepare_actions_direct requires native compact actions")
        direct_items.append(buffer)
    uniforms_f32 = (
        uniforms if uniforms.dtype == np.float32 and uniforms.flags.c_contiguous
        else np.ascontiguousarray(uniforms, dtype=np.float32)
    )
    if sampling_width > bucket.max_choices:
        return None
    try:
        ok = ext.pack_static_actions_direct_into(
            direct_items, key_starts, output_spans, entity_offset, uniforms_f32,
            bucket.batch, bucket.action_cap, bucket.operand_cap,
            out[0], out[1], out[2], out[3],
        )
    except ValueError as exc:
        raise RecipeError(str(exc)) from exc
    if not ok:
        return None
    if len(out) >= 5:
        fill_static_action_scene_kinds(out[2], [item.scene_kind for item in items], out[4])
    if len(out) >= 6:
        out[5].fill(1.0)
    return out


def sample_actions(
    model: SamplingPolicy, context: torch.Tensor, keys: torch.Tensor, columns: tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Use the same ActionHead, segment normalization and strict-CDF draw as eager CUDA."""
    from kernels._triton_actor import root_pairs, static_log_softmax_sample

    pairs, arguments, starts, draws, action_scene_kinds = columns[:5]
    action_inv_temps = columns[5] if len(columns) >= 6 else None
    max_choices = _sampling_width(len(draws))
    out_dtype = model.entities.compute_dtype if context.is_cuda else torch.float32
    inputs = root_pairs(
        context, keys, model.operation_embeddings.weight, model.role_embeddings.weight,
        model.scalar_weight, model.position_weight, pairs, arguments,
        out_dtype=out_dtype,
    )
    scores = model.action_head.score_static(
        inputs, starts, action_scene_kinds,
        max_choices=max_choices, compute_dtype=model.entities.compute_dtype,
    )
    if action_inv_temps is not None:
        scores = scores * action_inv_temps
    ordinals, selected = static_log_softmax_sample(scores, draws, starts)
    return torch.stack((ordinals.float(), selected))
