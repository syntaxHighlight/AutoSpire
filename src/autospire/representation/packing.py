"""Framework-agnostic NumPy packing IR for recipes, scenes, actions, and critic."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Any, NamedTuple, cast

import numpy as np
from numpy.typing import NDArray

from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH
from autospire.engine import packing as native_batch
from autospire.engine.native import load_native_extension
from autospire.engine.native_frame import select_rows as native_select_rows
from autospire.engine.training_vocabulary import SECTIONS
from autospire.recipes import (
    BorrowedRecipeRows,
    DecisionRecipes,
    RecipeError,
    RecipeRowGroup,
    RecipeRows,
    RecipeUnsignedColumn,
)
from autospire.representation.scene_schema import (
    V8_ACTION_MAX_GROUPS,
    V8_ACTION_REF_SLOTS,
    V8_ACTION_SCALAR_DIM,
    V8_CAT_SLOTS,
    V8_NUM_SLOTS,
    V8_TAG_SLOTS,
)

from .critic_inputs import CriticInputs
from .recipe_steps import (
    PreparedRecipeDecision,
    RecipeStep,
)
from .recipe_steps import (
    action_routes as native_action_routes,
)
from .scene_layout import SceneEncoding, SceneLayout, scene_layout

if TYPE_CHECKING:
    import torch

    from kernels.torch_device import ColumnTransfer


@dataclass(frozen=True, slots=True, eq=False)
class PreparedRecipeBatch:
    row_counts: tuple[int, ...]
    indices: RecipeUnsignedColumn | NDArray[np.int64]
    offsets: RecipeUnsignedColumn | NDArray[np.int64]
    coefficients: NDArray[np.float32] | None

    @property
    def row_count(self) -> int:
        return self.offsets.size - 1

    def as_rows(self) -> RecipeRows:
        # A completed transfer has already widened its wire columns to i64.
        offsets = self.offsets.astype(np.uint32) if self.offsets.dtype == np.int64 else self.offsets
        indices = self.indices.astype(np.uint32) if self.indices.dtype == np.int64 else self.indices
        return RecipeRows(self.row_count, cast(RecipeUnsignedColumn, offsets), cast(RecipeUnsignedColumn, indices), self.coefficients)


type SlabInteger = NDArray[np.integer] | Sequence[int] | None
type SlabFloat = NDArray[np.float32] | None


class PreparedSlab(NamedTuple):
    transfer: ColumnTransfer


def pack_slab(
    device: torch.device,
    integers: Sequence[SlabInteger],
    floats: Sequence[SlabFloat] = (),
    *,
    int32s: Sequence[NDArray[np.int32] | None] = (),
) -> PreparedSlab | None:
    """Pack host slab via engine.packing."""
    slab = native_batch.pack(device, integers, floats, int32s=int32s)
    if slab is None:
        return None
    return PreparedSlab(slab.transfer)


def prepare_decision(
    decision: DecisionRecipes,
    *,
    operation_ids: Mapping[str, int],
    role_ids: Mapping[str, int],
    layout: SceneLayout | None = None,
    encoding: SceneEncoding | None = None,
    noncombat_map_depth: int = DEFAULT_NONCOMBAT_MAP_DEPTH,
    character: str | None = None,
) -> PreparedRecipeDecision:
    """Build the pure-NumPy prepared representation for a single decision."""
    routes = decision.routes
    if routes is None or not routes.actions:
        raise RecipeError("Decision recipes do not contain legal action routes")
    scene = layout or scene_layout(decision, noncombat_map_depth=noncombat_map_depth)
    encoding = encoding or scene.actor_encoding()
    actions = native_action_routes(decision, operation_ids, role_ids, scene, encoding)
    if actions is None:
        raise RecipeError("prepare_decision requires native Rust action routes")
    rows: RecipeRowGroup | None = decision.entities if encoding.input_rows is None else None
    if isinstance(rows, BorrowedRecipeRows):
        rows, = rows.parts
    if encoding._input_arr is not None:
        native = scene._native
        if (
            native is not None
            and native.frame is decision.native_frame
            and encoding is native.actor
            and native.rows is not None
        ):
            rows = native.rows
        else:
            rows = native_select_rows(decision, encoding._input_arr)
    if not isinstance(rows, RecipeRows):
        raise RecipeError("prepare_decision requires native Rust entity rows")
    entities = PreparedRecipeBatch((rows.row_count,), rows.indices, rows.offsets, rows.coefficients)
    symbols = operation_ids, role_ids
    return PreparedRecipeDecision(decision, entities, actions, scene, encoding, symbols, character)


class CriticTokenKind(IntEnum):
    DRAW = 0
    NORMAL_ENCOUNTER = 1
    ELITE_ENCOUNTER = 2
    ENEMY_MOVE = 3
    UNKNOWN_ROOM = 4
    HIDDEN_MAP_NODE = 5


@dataclass(frozen=True, slots=True, eq=False)
class PackedCriticBatch:
    lengths: NDArray[np.int32]
    starts: NDArray[np.int32]
    availability: NDArray[np.float32]
    public_slots: NDArray[np.int32] | None
    draw_cards: NDArray[np.uint32] | None
    draw_levels: NDArray[np.uint32] | None
    draw_positions: NDArray[np.int32] | None
    encounter_ids: NDArray[np.uint32] | None
    encounter_positions: NDArray[np.int32] | None
    enemy_local_rows: NDArray[np.uint32] | None
    enemy_moves: NDArray[np.uint32] | None
    room_local_rows: NDArray[np.uint32] | None
    room_kinds: NDArray[np.uint8] | None
    hidden_map_local_rows: NDArray[np.uint32] | None
    private_slots: NDArray[np.int32]
    private_kinds: NDArray[np.int32]
    draw_next_turn: NDArray[np.uint8] | None = None
    room_event_ids: NDArray[np.uint32] | None = None


def _critic_positions(lengths: NDArray[np.int32]) -> NDArray[np.int32]:
    """Zero-based positions within each nonempty draw or encounter prefix."""
    ends = np.cumsum(lengths, dtype=np.int32)
    return np.arange(ends[-1], dtype=np.int32) - np.repeat(ends - lengths, lengths)


def pack_critic_batch(
    visible_starts: Sequence[int],
    inputs: Sequence[CriticInputs],
    *,
    hidden_map_counts: NDArray[np.int32] | Sequence[int] | None = None,
    hidden_map_local_rows: NDArray[np.uint32] | None = None,
) -> PackedCriticBatch:
    """Assemble pure-NumPy slot and private-record arrays for CriticHead."""
    # The records themselves are ragged views. Collect the views once, then
    # derive every slot and per-record position from the dense count matrix.
    hm_counts = (
        np.zeros(len(inputs), dtype=np.int32)
        if hidden_map_counts is None
        else np.asarray(hidden_map_counts, dtype=np.int32)
    )
    availability: list[tuple[int, ...]] = []
    draw_cards: list[NDArray[np.uint32]] = []
    draw_levels: list[NDArray[np.uint32]] = []
    draw_next_turn: list[NDArray[np.uint8]] = []
    has_draw_next_turn = False
    encounter_ids: list[NDArray[np.uint32]] = []
    enemy_local_rows: list[NDArray[np.uint32]] = []
    enemy_moves: list[NDArray[np.uint32]] = []
    room_local_rows: list[NDArray[np.uint32]] = []
    room_kinds: list[NDArray[np.uint8]] = []
    room_event_ids: list[NDArray[np.uint32]] = []
    has_room_event_ids = False
    for d, entry in enumerate(inputs):
        draw, moves, rooms = entry.draw_order, entry.enemy_moves, entry.unknown_rooms
        normal, elite = entry.normal_definition_indices, entry.elite_definition_indices
        hm_count = int(hm_counts[d])
        availability.append((
            draw is not None, normal is not None, elite is not None,
            moves is not None, rooms is not None, hm_count > 0,
            *entry.record_counts, hm_count,
        ))
        if draw is not None and draw.card_definition_index.size:
            draw_cards.append(draw.card_definition_index)
            draw_levels.append(draw.upgrade_level)
            if draw.next_turn_draw is not None:
                has_draw_next_turn = True
                draw_next_turn.append(draw.next_turn_draw)
            else:
                draw_next_turn.append(np.zeros(draw.card_definition_index.size, dtype=np.uint8))
        if normal is not None and normal.size:
            encounter_ids.append(normal)
        if elite is not None and elite.size:
            encounter_ids.append(elite)
        if moves is not None and moves.enemy_row.size:
            enemy_local_rows.append(moves.enemy_row)
            enemy_moves.append(moves.move_index)
        if rooms is not None and rooms.map_node_row.size:
            room_local_rows.append(rooms.map_node_row)
            room_kinds.append(rooms.room_kind)
            if rooms.event_definition_index is not None:
                has_room_event_ids = True
                room_event_ids.append(rooms.event_definition_index)
            else:
                room_event_ids.append(np.zeros(rooms.map_node_row.size, dtype=np.uint32))

    features = np.asarray(availability, dtype=np.float32).reshape(-1, 2 * len(CriticTokenKind))
    counts = features[:, len(CriticTokenKind):].astype(np.int32)
    visible = np.asarray(visible_starts, dtype=np.int32)
    public_lengths = np.diff(visible)
    lengths = public_lengths + 2 + counts.sum(axis=1, dtype=np.int32)
    starts = np.empty(len(inputs) + 1, dtype=np.int32)
    starts[0] = 0
    np.cumsum(lengths, out=starts[1:])
    first_public = starts[:-1] + 2
    public = None
    if visible[-1]:
        public = np.arange(visible[-1], dtype=np.int32) + np.repeat(first_public - visible[:-1], public_lengths)
    first_private = first_public + public_lengths

    # The Transformer consumes decision-major slots. Private projections consume
    # draw, encounters (normal then elite per decision), enemy, room, and hidden map records.
    kind_ends = np.cumsum(counts, axis=1, dtype=np.int32)
    kind_starts = first_private[:, None] + kind_ends - counts
    decisions, kinds = np.nonzero(counts > 0)
    if decisions.size:
        group = np.array([0, 1, 1, 2, 3, 4], dtype=np.int8)[kinds]
        order = np.argsort(group, kind="stable")
        decisions, kinds = decisions[order], kinds[order]
        seg_counts = counts[decisions, kinds]
        seg_starts = kind_starts[decisions, kinds]
        private_slots = np.repeat(seg_starts, seg_counts) + _critic_positions(seg_counts)
        private_kinds = np.repeat(kinds.astype(np.int32), seg_counts)
    else:
        private_slots = np.empty(0, dtype=np.int32)
        private_kinds = np.empty(0, dtype=np.int32)
    hm_rows = hidden_map_local_rows if hidden_map_local_rows is not None and hidden_map_local_rows.size else None
    return PackedCriticBatch(
        lengths=lengths,
        starts=starts,
        availability=features,
        public_slots=public,
        draw_cards=np.concatenate(draw_cards) if draw_cards else None,
        draw_levels=np.concatenate(draw_levels) if draw_levels else None,
        draw_positions=_critic_positions(counts[:, 0]) if draw_cards else None,
        encounter_ids=np.concatenate(encounter_ids) if encounter_ids else None,
        encounter_positions=_critic_positions(counts[:, 1:3].ravel()) if encounter_ids else None,
        enemy_local_rows=np.concatenate(enemy_local_rows) if enemy_local_rows else None,
        enemy_moves=np.concatenate(enemy_moves) if enemy_moves else None,
        room_local_rows=np.concatenate(room_local_rows) if room_local_rows else None,
        room_kinds=np.concatenate(room_kinds) if room_kinds else None,
        hidden_map_local_rows=hm_rows,
        private_slots=private_slots,
        private_kinds=private_kinds,
        draw_next_turn=np.concatenate(draw_next_turn) if (draw_cards and has_draw_next_turn) else None,
        room_event_ids=np.concatenate(room_event_ids) if (room_local_rows and has_room_event_ids) else None,
    )


@dataclass(frozen=True, slots=True, eq=False)
class HiddenMapV8:
    """V8 fixed-width `[R, 32]` hidden map node features for CriticHead."""

    row_count: int
    cat_ids: NDArray[np.int32]
    num_ids: NDArray[np.int32]
    num_vals: NDArray[np.float32]


_ACTION_K_EDGES = np.asarray((8, 16, 24, 32), dtype=np.int32)
_MIN_ACTION_BUCKET_ROWS = 32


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
    )


def pack_v8_decisions(
    steps_or_decisions: Sequence[Any],
    policy_flags: Sequence[bool],
    *,
    characters: Sequence[str] | None = None,
    character_order: Mapping[str, int] | None = None,
    chosen_ordinals: Sequence[int] | None = None,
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
    )
    if owner_tag_perms is not None:
        packed = _apply_owner_tag_perms(packed, order, owner_tag_perms)
    return packed, tuple(order)


@dataclass(frozen=True, slots=True, eq=False)
class PackedCriticAnchors:
    visible_gather: NDArray[np.int32]
    visible_starts: tuple[int, ...]
    enemy_indices: NDArray[np.int32]
    room_order: NDArray[np.int32]
    room_visible_src: NDArray[np.int32]
    hidden_room_count: int
    hidden_gather: NDArray[np.int32]
    hidden_map_batch: HiddenMapV8 | None
    hidden_map_counts: NDArray[np.int32]
    hidden_map_local_rows: NDArray[np.uint32] | None


_ENEMIES_SECTION = SECTIONS.index("enemies")
_MAP_NODES_SECTION = SECTIONS.index("map_nodes")


def _arr_owned_by(arr: np.ndarray | None, owner: object) -> bool:
    cur: Any = arr
    while isinstance(cur, np.ndarray):
        cur = cur.base
    return cur is owner


def _is_native_critic_inputs(raw_frame: Any, entry: CriticInputs) -> bool:
    if not raw_frame.has_critic:
        return (
            entry.draw_order is None
            and entry.normal_definition_indices is None
            and entry.elite_definition_indices is None
            and entry.enemy_moves is None
            and entry.unknown_rooms is None
        )
    has_any = False
    if entry.draw_order is not None:
        has_any = True
        if not _arr_owned_by(entry.draw_order.card_definition_index, raw_frame):
            return False
    if entry.normal_definition_indices is not None:
        has_any = True
        if not _arr_owned_by(entry.normal_definition_indices, raw_frame):
            return False
    if entry.elite_definition_indices is not None:
        has_any = True
        if not _arr_owned_by(entry.elite_definition_indices, raw_frame):
            return False
    if entry.enemy_moves is not None:
        has_any = True
        if not _arr_owned_by(entry.enemy_moves.enemy_row, raw_frame):
            return False
    if entry.unknown_rooms is not None:
        has_any = True
        if not _arr_owned_by(entry.unknown_rooms.map_node_row, raw_frame):
            return False
    return has_any


def _anchors_from_native_packed(raw: Any) -> PackedCriticAnchors:
    hm = raw.hidden_map_v8
    if hm is None:
        hidden_map_batch = None
    else:
        cat_ids, num_ids, num_vals, row_count = hm
        hidden_map_batch = HiddenMapV8(int(row_count), cat_ids, num_ids, num_vals)
    return PackedCriticAnchors(
        visible_gather=raw.visible_gather,
        visible_starts=tuple(raw.visible_starts),
        enemy_indices=raw.enemy_indices,
        room_order=raw.room_order,
        room_visible_src=raw.room_visible_src,
        hidden_room_count=int(raw.hidden_room_count),
        hidden_gather=raw.hidden_gather,
        hidden_map_batch=hidden_map_batch,
        hidden_map_counts=raw.hidden_map_counts,
        hidden_map_local_rows=raw.hidden_map_local_rows,
    )


def _batch_from_native_packed(raw: Any) -> PackedCriticBatch:
    return PackedCriticBatch(
        lengths=raw.lengths,
        starts=raw.starts,
        availability=raw.availability,
        public_slots=raw.public_slots,
        draw_cards=raw.draw_cards,
        draw_levels=raw.draw_levels,
        draw_positions=raw.draw_positions,
        encounter_ids=raw.encounter_ids,
        encounter_positions=raw.encounter_positions,
        enemy_local_rows=raw.enemy_local_rows,
        enemy_moves=raw.enemy_moves,
        room_local_rows=raw.room_local_rows,
        room_kinds=raw.room_kinds,
        hidden_map_local_rows=raw.hidden_map_local_rows,
        private_slots=raw.private_slots,
        private_kinds=raw.private_kinds,
        draw_next_turn=raw.draw_next_turn,
        room_event_ids=raw.room_event_ids,
    )


def pack_critic_native(
    steps: Sequence[RecipeStep | PreparedRecipeDecision],
    critic_inputs: Sequence[CriticInputs] | None,
    output_spans: Sequence[tuple[int, int]],
    *,
    entity_offset: int,
) -> tuple[PackedCriticAnchors, PackedCriticBatch]:
    """Single-pass Rust Critic anchors + private batch + direct hidden-map CSR packing."""
    ext = load_native_extension()
    entries: list[tuple[Any, Any] | None] = []
    all_native = True
    if critic_inputs is None:
        for step in steps:
            frame = step.decision.native_frame
            native_scene = step.scene._native
            if frame is None or native_scene is None:
                raise RecipeError("pack_critic_native requires native Rust frames and scenes")
            entries.append((frame._raw, native_scene._raw))
    else:
        for step, entry in zip(steps, critic_inputs, strict=True):
            frame = step.decision.native_frame
            native_scene = step.scene._native
            if frame is None or native_scene is None:
                if entry.enemy_moves is not None or entry.unknown_rooms is not None:
                    raise RecipeError("pack_critic_native requires native Rust frames and scenes")
                entries.append(None)
                all_native = False
                continue
            raw_frame = frame._raw
            entries.append((raw_frame, native_scene._raw))
            if all_native and not _is_native_critic_inputs(raw_frame, entry):
                all_native = False
    raw = ext.pack_critic_batch_native(
        list(output_spans), entity_offset, entries, _ENEMIES_SECTION, _MAP_NODES_SECTION,
    )
    anchors = _anchors_from_native_packed(raw)
    if all_native or critic_inputs is None:
        return anchors, _batch_from_native_packed(raw)
    packed = pack_critic_batch(
        anchors.visible_starts,
        critic_inputs,
        hidden_map_counts=anchors.hidden_map_counts,
        hidden_map_local_rows=anchors.hidden_map_local_rows,
    )
    return anchors, packed


def pack_actor_critic_batches(
    batches: Sequence[Any],
    output_spans: Sequence[tuple[int, int]],
    *,
    entity_offset: int,
) -> tuple[PackedCriticAnchors, PackedCriticBatch]:
    """Single-pass Rust Critic packing directly over PyActorBatches with zero PyFrame wrapping."""
    ext = load_native_extension()
    raw_batches = [getattr(batch, "_raw", batch) for batch in batches]
    raw = ext.pack_actor_critic_batches_native(
        raw_batches, list(output_spans), entity_offset, _ENEMIES_SECTION, _MAP_NODES_SECTION,
    )
    return _anchors_from_native_packed(raw), _batch_from_native_packed(raw)
