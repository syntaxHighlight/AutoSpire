"""V8 fixed-width rectangular token & dense `[B, K_max]` action packing (CPU-only NumPy/Rust)."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH
from autospire.engine.native import load_native_extension
from autospire.recipes import DecisionRecipes, RecipeError
from autospire.representation.scene_schema import (
    V8_ACTION_MAX_GROUPS,
    V8_ACTION_REF_SLOTS,
    V8_ACTION_SCALAR_DIM,
    V8_CAT_SLOTS,
    V8_NUM_SLOTS,
    V8_TAG_SLOTS,
)

from .recipe_steps import PreparedRecipeDecision
from .scene_layout import SceneEncoding, SceneLayout, scene_layout

_ACTION_K_EDGES = np.asarray((8, 16, 24, 32), dtype=np.int32)
_MIN_ACTION_BUCKET_ROWS = 32


def prepare_decision(
    decision: DecisionRecipes,
    *,
    operation_ids: Mapping[str, int] | None = None,
    role_ids: Mapping[str, int] | None = None,
    layout: SceneLayout | None = None,
    encoding: SceneEncoding | None = None,
    noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
    character: str | None = None,
) -> PreparedRecipeDecision:
    """Build the slim prepared descriptor for a single native decision."""
    del operation_ids, role_ids, encoding
    routes = decision.routes
    if routes is None or not routes.actions:
        raise RecipeError("Decision recipes do not contain legal action routes")
    if decision.native_frame is None:
        raise RecipeError("prepare_decision requires native Rust frames")
    scene = layout or scene_layout(decision, noncombat_map_depth=noncombat_map_depth)
    return PreparedRecipeDecision(decision, scene, character)


@dataclass(frozen=True, slots=True, eq=False)
class ActionBucketPlan:
    """CPU-precomputed K/G bucketing plan for Learner dense ActionHead (zero D2H syncs)."""

    order: NDArray[np.int32] | None
    inv_order: NDArray[np.int32] | None
    # Contiguous slices into ordered policy decisions: (start, stop, k_cap, g_cap)
    slices: tuple[tuple[int, int, int, int], ...]


def _round_action_g_cap(raw_g: int) -> int:
    if raw_g <= 4:
        return min(4, V8_ACTION_MAX_GROUPS)
    return V8_ACTION_MAX_GROUPS


def build_action_bucket_plan(action_groups: NDArray[np.int32]) -> ActionBucketPlan | None:
    """Partition `[B, K_max]` policy decisions into tight `(k_cap, g_cap)` buckets on CPU."""
    if os.environ.get("AUTOSPIRE_ACTION_HEAD_BUCKETS", "1") == "0":
        return None
    if action_groups.ndim != 2:
        return None
    bsz, k_max = action_groups.shape
    if bsz == 0 or k_max == 0:
        return None

    valid = action_groups >= 0
    counts = valid.sum(axis=1, dtype=np.int32)
    max_g = action_groups.max(axis=1)
    g_all = _round_action_g_cap(int(max_g.max()) + 1)

    if bsz < 64 or k_max <= 8:
        if g_all < V8_ACTION_MAX_GROUPS:
            return ActionBucketPlan(None, None, ((0, bsz, k_max, g_all),))
        return None

    bucket_ids = np.searchsorted(_ACTION_K_EDGES, counts, side="left")
    raw_buckets: list[tuple[NDArray[np.int32], int, int]] = []
    edges = (8, 16, 24, 32, k_max)
    for b_idx, edge in enumerate(edges):
        idx = np.flatnonzero(bucket_ids == b_idx).astype(np.int32, copy=False)
        if idx.size == 0:
            continue
        k_cap = min(k_max, edge)
        if k_max >= 2:
            k_cap = max(2, k_cap)
        g_cap = _round_action_g_cap(int(max_g[idx].max()) + 1)
        raw_buckets.append((idx, k_cap, g_cap))

    if not raw_buckets:
        return None

    # Merge tiny lower-K buckets upward into the next bucket (never inflate a big bucket with high-K tails).
    merged: list[tuple[NDArray[np.int32], int, int]] = []
    carry_idx: list[NDArray[np.int32]] = []
    for pos, (idx, k_cap, g_cap) in enumerate(raw_buckets):
        if carry_idx:
            idx = np.concatenate((*carry_idx, idx)).astype(np.int32, copy=False)
            g_cap = _round_action_g_cap(int(max_g[idx].max()) + 1)
            carry_idx.clear()
        if idx.size < _MIN_ACTION_BUCKET_ROWS and pos + 1 < len(raw_buckets):
            carry_idx.append(idx)
            continue
        merged.append((idx, k_cap, g_cap))

    if len(merged) == 1:
        _, k_cap, g_cap = merged[0]
        if k_cap < k_max or g_cap < V8_ACTION_MAX_GROUPS:
            return ActionBucketPlan(None, None, ((0, bsz, k_cap, g_cap),))
        return None

    # Only pay gather/scatter when weighted ActionHead FLOPs drop by at least 10%.
    bucketed_work = sum(idx.size * (2.367 * k_cap + 1.049 * g_cap) for idx, k_cap, g_cap in merged)
    flat_work = bsz * (2.367 * k_max + 1.049 * g_all)
    if bucketed_work >= 0.90 * flat_work:
        if g_all < V8_ACTION_MAX_GROUPS:
            return ActionBucketPlan(None, None, ((0, bsz, k_max, g_all),))
        return None

    order = np.concatenate([idx for idx, _, _ in merged]).astype(np.int32, copy=False)
    inv_order = np.empty(bsz, dtype=np.int32)
    inv_order[order] = np.arange(bsz, dtype=np.int32)
    slices: list[tuple[int, int, int, int]] = []
    cursor = 0
    for idx, k_cap, g_cap in merged:
        stop = cursor + int(idx.size)
        slices.append((cursor, stop, k_cap, g_cap))
        cursor = stop
    return ActionBucketPlan(order, inv_order, tuple(slices))


@dataclass(frozen=True, slots=True, eq=False)
class PackedV8Batch:
    """Contiguous V8 fixed-width token + `[B_pol, K_max]` action batch ready for single Pinned Slab upload."""

    total_tokens: int
    cat_ids: NDArray[np.int32]
    num_ids: NDArray[np.int32]
    num_vals: NDArray[np.float32]
    owner_tags: NDArray[np.int32]
    owner_slots: NDArray[np.int32]
    owner_pos: NDArray[np.float32]
    summary_scene_kinds: NDArray[np.int32]
    token_starts: tuple[int, ...]
    output_spans: tuple[tuple[int, int], ...]
    character_slices: tuple[tuple[str, int, int], ...]
    policy_count: int
    k_max: int
    action_ops: NDArray[np.int32]
    action_groups: NDArray[np.int32]
    action_refs: NDArray[np.int32]
    action_scalars: NDArray[np.float32]
    decision_scene_kinds: NDArray[np.int32]
    summary_indices: NDArray[np.int32]
    chosen_ordinals: NDArray[np.int64] | None = None
    action_buckets: ActionBucketPlan | None = None
    fork_ordinals: NDArray[np.int32] | None = None


def _apply_owner_tag_perms(
    packed: PackedV8Batch,
    order: Sequence[int],
    owner_tag_perms: Sequence[NDArray[np.int32] | None],
) -> PackedV8Batch:
    if packed.total_tokens == 0 or not any(p is not None for p in owner_tag_perms):
        return packed
    remapped = np.array(packed.owner_tags, dtype=np.int32, copy=True)
    for pi, oi in enumerate(order):
        perm = owner_tag_perms[oi]
        if perm is None:
            continue
        start_tok, stop_tok = packed.output_spans[pi]
        sub = remapped[start_tok:stop_tok]
        valid = sub >= 0
        if np.any(valid):
            sub[valid] = perm[sub[valid]]
    return PackedV8Batch(
        total_tokens=packed.total_tokens,
        cat_ids=packed.cat_ids,
        num_ids=packed.num_ids,
        num_vals=packed.num_vals,
        owner_tags=remapped,
        owner_slots=packed.owner_slots,
        owner_pos=packed.owner_pos,
        summary_scene_kinds=packed.summary_scene_kinds,
        token_starts=packed.token_starts,
        output_spans=packed.output_spans,
        character_slices=packed.character_slices,
        policy_count=packed.policy_count,
        k_max=packed.k_max,
        action_ops=packed.action_ops,
        action_groups=packed.action_groups,
        action_refs=packed.action_refs,
        action_scalars=packed.action_scalars,
        decision_scene_kinds=packed.decision_scene_kinds,
        summary_indices=packed.summary_indices,
        chosen_ordinals=packed.chosen_ordinals,
        action_buckets=packed.action_buckets,
        fork_ordinals=packed.fork_ordinals,
    )


def pack_v8_decisions(
    steps_or_decisions: Sequence[Any],
    policy_flags: Sequence[bool],
    *,
    characters: Sequence[str] | None = None,
    character_order: Mapping[str, int] | None = None,
    chosen_ordinals: Sequence[int] | None = None,
    fork_ordinals: NDArray[np.int32] | None = None,
    noncombat_map_depth: int = 5,
    numeric_symbol_set: frozenset[int] = frozenset(),
    owner_tag_perms: Sequence[NDArray[np.int32] | None] | None = None,
) -> tuple[PackedV8Batch, tuple[int, ...]]:
    """Compile decisions into V8 rectangular arrays via single-pass Rust `pack_v8_batch`.

    Returns ``(packed, order)`` where ``order`` maps packed decision index -> original index
    (sorted canonically by ``character_order`` when character experts are enabled).
    """
    n = len(steps_or_decisions)
    if n == 0:
        empty_i32 = np.zeros((0,), dtype=np.int32)
        return (
            PackedV8Batch(
                total_tokens=0,
                cat_ids=np.zeros((0, V8_CAT_SLOTS), dtype=np.int32),
                num_ids=np.zeros((0, V8_NUM_SLOTS), dtype=np.int32),
                num_vals=np.zeros((0, V8_NUM_SLOTS), dtype=np.float32),
                owner_tags=np.zeros((0, V8_TAG_SLOTS), dtype=np.int32),
                owner_slots=np.zeros((0, V8_TAG_SLOTS), dtype=np.int32),
                owner_pos=np.zeros((0, V8_TAG_SLOTS), dtype=np.float32),
                summary_scene_kinds=empty_i32,
                token_starts=(0,),
                output_spans=(),
                character_slices=(),
                policy_count=0,
                k_max=0,
                action_ops=np.zeros((0, 0), dtype=np.int32),
                action_groups=np.zeros((0, 0), dtype=np.int32),
                action_refs=np.zeros((0, 0, V8_ACTION_REF_SLOTS), dtype=np.int32),
                action_scalars=np.zeros((0, 0, V8_ACTION_SCALAR_DIM), dtype=np.float32),
                decision_scene_kinds=empty_i32,
                summary_indices=empty_i32,
                chosen_ordinals=np.zeros((0,), dtype=np.int64) if chosen_ordinals is not None else None,
                fork_ordinals=(
                    np.ascontiguousarray(fork_ordinals, dtype=np.int32)
                    if fork_ordinals is not None
                    else None
                ),
            ),
            (),
        )

    order = list(range(n))
    if characters is not None and character_order is not None:
        order.sort(key=lambda i: character_order.get(characters[i], len(character_order)))
    elif characters is not None:
        order.sort(key=lambda i: characters[i])

    ordered_items = [steps_or_decisions[i] for i in order]
    ordered_flags = [bool(policy_flags[i]) for i in order]
    ordered_chars = [characters[i] for i in order] if characters is not None else None
    ordered_chosen = (
        [chosen_ordinals[i] for i in order if policy_flags[i]]
        if chosen_ordinals is not None
        else None
    )

    del numeric_symbol_set
    native_entries: list[tuple[Any, Any, bool]] = []
    for item, flag in zip(ordered_items, ordered_flags, strict=True):
        dec = item.decision if hasattr(item, "decision") else item
        frame = getattr(dec, "native_frame", None)
        scene = getattr(item, "scene", None)
        raw_scene = None if scene is None else getattr(scene, "_native", None)
        if frame is None:
            raise RecipeError("pack_v8_decisions requires native Rust frames")
        if raw_scene is None:
            raw_scene = frame._raw.scene(noncombat_map_depth)
        else:
            raw_scene = raw_scene._raw
        native_entries.append((frame._raw, raw_scene, flag))

    ext = load_native_extension()
    raw = ext.pack_v8_batch(native_entries)
    output_spans = tuple((int(a), int(b)) for a, b in raw.output_spans)
    token_starts = tuple(int(x) for x in raw.token_starts.tolist())
    char_slices: list[tuple[str, int, int]] = []
    if ordered_chars is not None:
        cur_char = ordered_chars[0]
        cur_start = 0
        for i, ch in enumerate(ordered_chars):
            if ch != cur_char:
                char_slices.append((cur_char, cur_start, output_spans[i][0]))
                cur_char = ch
                cur_start = output_spans[i][0]
        char_slices.append((cur_char, cur_start, int(raw.total_tokens)))

    chosen_arr = (
        np.asarray(ordered_chosen, dtype=np.int64)
        if ordered_chosen is not None
        else None
    )
    pol_cnt = int(raw.policy_count)
    k_max = int(raw.k_max)
    fork_arr: NDArray[np.int32] | None = None
    if fork_ordinals is not None:
        if fork_ordinals.ndim != 2 or fork_ordinals.shape[0] != pol_cnt or fork_ordinals.shape[1] < 1:
            raise RecipeError(
                f"fork_ordinals must have shape ({pol_cnt}, M>=1), got {tuple(fork_ordinals.shape)}"
            )
        if all(order[i] == i for i in range(n)):
            fork_arr = np.ascontiguousarray(fork_ordinals, dtype=np.int32)
        else:
            orig_to_pol = {orig_i: p for p, orig_i in enumerate(i for i, f in enumerate(policy_flags) if f)}
            packed_pol_from_orig = [orig_to_pol[oi] for oi in order if policy_flags[oi]]
            fork_arr = np.ascontiguousarray(fork_ordinals[packed_pol_from_orig], dtype=np.int32)
    packed = PackedV8Batch(
        total_tokens=int(raw.total_tokens),
        cat_ids=raw.cat_ids,
        num_ids=raw.num_ids,
        num_vals=raw.num_vals,
        owner_tags=raw.owner_tags,
        owner_slots=raw.owner_slots,
        owner_pos=raw.owner_pos,
        summary_scene_kinds=raw.summary_scene_kinds,
        token_starts=token_starts,
        output_spans=output_spans,
        character_slices=tuple(char_slices),
        policy_count=pol_cnt,
        k_max=k_max,
        action_ops=raw.action_ops,
        action_groups=raw.action_groups,
        action_refs=raw.action_refs.reshape(pol_cnt, k_max, V8_ACTION_REF_SLOTS),
        action_scalars=raw.action_scalars.reshape(pol_cnt, k_max, V8_ACTION_SCALAR_DIM),
        decision_scene_kinds=raw.decision_scene_kinds,
        summary_indices=raw.summary_indices,
        chosen_ordinals=chosen_arr,
        action_buckets=build_action_bucket_plan(raw.action_groups),
        fork_ordinals=fork_arr,
    )
    if owner_tag_perms is not None:
        packed = _apply_owner_tag_perms(packed, order, owner_tag_perms)
    return packed, tuple(order)


__all__ = [
    "ActionBucketPlan",
    "PackedV8Batch",
    "_apply_owner_tag_perms",
    "build_action_bucket_plan",
    "pack_v8_decisions",
    "prepare_decision",
]
