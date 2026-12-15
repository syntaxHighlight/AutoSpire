"""Host routing columns and the capture-safe Actor Transformer forward."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
from numpy.typing import NDArray

from .layers import _ATTN_TILE_BLOCK, _cuda_grouped_mm_enabled, pack_static_grouped_slices, pack_static_scene_tiles

if TYPE_CHECKING:
    from autospire.representation.packing import PackedScenePlan

    from .recipe_policy import RecipePolicy


def static_backbone_layout(
    model: RecipePolicy, batch: int, capacity: int,
) -> tuple[tuple[int, torch.dtype], ...] | None:
    offsets_cap = batch + 3
    tile_cap = batch + (capacity - batch) // _ATTN_TILE_BLOCK
    base = (
        (offsets_cap, torch.int32),
        (tile_cap, torch.int32),
        (tile_cap, torch.int32),
    )
    if not model.has_character_experts:
        return base
    if not _cuda_grouped_mm_enabled() or not model._frozen_cache_valid:
        return None
    cache = model._frozen_split_ffn
    assert cache is not None
    char_index = next(split[2][0] for i in model._actor_order if (split := cache[i]) is not None)
    return (*base, (capacity, torch.int32), (len(char_index), torch.int32))


def prepare_backbone(
    model: RecipePolicy, plan: PackedScenePlan, batch: int, capacity: int,
    *, out: tuple[NDArray[np.int32], ...] | None = None,
) -> tuple[NDArray[np.int32], ...] | None:
    """Use one tile grid for all legal segment lengths and character permutations."""
    if len(plan.starts) > batch + 1 or plan.starts[-1] > capacity or not model._frozen_cache_valid:
        return None
    if model.has_character_experts and not _cuda_grouped_mm_enabled():
        return None
    tile_out = None if out is None else (out[0], out[1], out[2])
    offsets, scenes, starts, _ = pack_static_scene_tiles(
        plan.starts, bucket_len=capacity, max_scenes=batch, out=tile_out,
    )
    if not model.has_character_experts:
        return offsets, scenes, starts
    cache = model._frozen_split_ffn
    assert cache is not None
    char_index = next(split[2][0] for i in model._actor_order if (split := cache[i]) is not None)
    group_out = None if out is None else (out[3], out[4])
    groups, experts = pack_static_grouped_slices(
        plan.character_slices, char_index, bucket_len=capacity, out=group_out,
    )
    return offsets, scenes, starts, groups, experts


def run_backbone(model: RecipePolicy, tokens: torch.Tensor, columns: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Return normalized FP32 context in packed scene order, including tail capacity."""
    assert model._frozen_qkv is not None
    return model.scene.packed_static(
        tokens, columns, compute_dtype=model.entities.compute_dtype, normalize=True,
        layer_order=model._actor_order, cached_qkv=model._frozen_qkv, cached_split_ffn=model._frozen_split_ffn,
    )
