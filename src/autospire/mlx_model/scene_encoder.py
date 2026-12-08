"""Normalized leaf folding, owner-tag binding, bidirectional relations, and map propagation."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate

import mlx.core as mx
import numpy as np
from mlx import nn
from numpy.typing import NDArray

from .layers import (
    compiled_activations,
    policy_linear,
    policy_norm,
    sinusoidal_positions,
)
from .recipe_embedding import split_packed_rows
from .scene_layout import LEAF_FOLD_KINDS, SceneEncoding


@dataclass(frozen=True, slots=True)
class EncodedScenes:
    packed_keys: mx.array
    key_starts: tuple[int, ...]
    row_keys: list[mx.array]
    tokens: list[mx.array]


def _scatter_sqrt_norm(
    total_rows: int, targets: list[int] | NDArray[np.int32], messages: mx.array, width: int,
    *, indices_mx: mx.array | None = None,
) -> mx.array:
    """Sum `messages` into `targets` and divide each touched row by sqrt(degree)."""
    indices_np = targets if isinstance(targets, np.ndarray) else np.asarray(targets, dtype=np.int32)
    counts_np = np.bincount(indices_np, minlength=total_rows).astype(np.float32)
    inv_sqrt = np.where(counts_np > 0.0, 1.0 / np.sqrt(np.maximum(counts_np, 1.0)), 0.0).astype(np.float32)
    idx = indices_mx if indices_mx is not None else mx.array(indices_np)
    summed = mx.zeros((total_rows, width), dtype=mx.float32).at[idx].add(messages.astype(mx.float32))
    return summed * mx.array(inv_sqrt)[:, None]


class SceneEncoder(nn.Module):
    def __init__(self, width: int, relation_ids: dict[str, int]) -> None:
        super().__init__()
        self._relation_ids = relation_ids
        scale = width**-0.5
        self.relation_embeddings = nn.Embedding(len(relation_ids), width)
        self.relation_source = nn.Linear(width, width, bias=False)
        self.relation_target = nn.Linear(width, width, bias=False)
        self.reverse_relation_bias = mx.random.normal((width,), scale=scale)
        self.relation_position = mx.random.normal((width,), scale=scale)
        self.owner_tag_weight = mx.random.normal((width,), scale=scale)
        self.fold_projection = {kind: nn.Linear(width, width, bias=False) for kind in LEAF_FOLD_KINDS}
        self.map_up = nn.Linear(width, width, bias=False)
        self.map_down = nn.Linear(width, width, bias=False)
        self.output_norm = nn.RMSNorm(width)

    def rollout_work(self, layout: SceneEncoding) -> int:
        return layout.message_count

    def _fold(self, layouts: Sequence[SceneEncoding], starts: Sequence[int], entities: mx.array) -> mx.array:
        max_depth = max((len(layout.folds) for layout in layouts), default=0)
        if not max_depth:
            return entities
        total_rows, width = entities.shape
        rel_pos = self.relation_position.astype(mx.float32)
        for depth in range(max_depth):
            routes: defaultdict[str, list[tuple[int, int, int]]] = defaultdict(list)
            for layout, start in zip(layouts, starts, strict=True):
                if depth < len(layout.folds):
                    for edge in layout.folds[depth]:
                        position = 0 if edge.position is None else edge.position + 1
                        routes[edge.kind].append((start + edge.source, start + edge.target, position))
            if not routes:
                continue
            owners: list[int] = []
            messages: list[mx.array] = []
            for kind, edges in routes.items():
                source, target, position = zip(*edges, strict=True)
                child = entities[mx.array(np.asarray(target, dtype=np.int32))]
                pos = mx.array(np.asarray(position, dtype=np.float32))[:, None]
                # Bounded position modulation prevents unbounded growth at high sibling counts.
                order = 1.0 + (pos / (1.0 + pos)) * rel_pos
                messages.append(compiled_activations.silu(policy_linear(self.fold_projection[kind], child * order)))
                owners.extend(source)
            update = _scatter_sqrt_norm(total_rows, owners, mx.concatenate(messages), width)
            entities = entities + update
        return entities

    def _apply_owner_tags(
        self, layouts: Sequence[SceneEncoding], starts: Sequence[int], entities: mx.array,
    ) -> mx.array:
        rows: list[int] = []
        tags: list[int] = []
        for layout, start in zip(layouts, starts, strict=True):
            for row, tag in layout.owner_tags:
                rows.append(start + row)
                tags.append(tag)
        if not rows:
            return entities
        width = entities.shape[1]
        max_tag = max(tags)
        table = sinusoidal_positions(max_tag + 1, width, mx.float32) * self.owner_tag_weight.astype(mx.float32)
        tag_vecs = table[mx.array(np.asarray(tags, dtype=np.int32))]
        return entities.at[mx.array(np.asarray(rows, dtype=np.int32))].add(tag_vecs)

    def _propagate_map(
        self, layouts: Sequence[SceneEncoding], starts: Sequence[int], entities: mx.array,
    ) -> mx.array:
        max_hops = max((layout.map_hops for layout in layouts), default=0)
        if not max_hops:
            return entities
        total_rows, width = entities.shape
        for hop in range(max_hops):
            parents: list[int] = []
            children: list[int] = []
            for layout, start in zip(layouts, starts, strict=True):
                if hop < layout.map_hops and layout.map_edges:
                    for src, dst in layout.map_edges:
                        parents.append(start + src)
                        children.append(start + dst)
            if not parents:
                continue
            p_np = np.asarray(parents, dtype=np.int32)
            c_np = np.asarray(children, dtype=np.int32)
            p_idx = mx.array(p_np)
            c_idx = mx.array(c_np)
            up_msg = compiled_activations.silu(policy_linear(self.map_up, entities[c_idx]))
            down_msg = compiled_activations.silu(policy_linear(self.map_down, entities[p_idx]))
            up_update = _scatter_sqrt_norm(total_rows, p_np, up_msg, width, indices_mx=p_idx)
            down_update = _scatter_sqrt_norm(total_rows, c_np, down_msg, width, indices_mx=c_idx)
            entities = entities + 0.5 * (up_update + down_update)
        return entities

    def _relate(
        self, layouts: Sequence[SceneEncoding], starts: Sequence[int], entities: mx.array,
    ) -> mx.array:
        sources: list[int] = []
        targets: list[int] = []
        kinds: list[int] = []
        positions: list[int] = []
        relation_ids = self._relation_ids
        for layout, start in zip(layouts, starts, strict=True):
            for edge in layout.relations:
                sources.append(start + edge.source)
                targets.append(start + edge.target)
                kinds.append(relation_ids[edge.kind])
                positions.append(0 if edge.position is None else edge.position + 1)
        if not sources:
            return entities
        total_rows, width = entities.shape
        src_np = np.asarray(sources, dtype=np.int32)
        tgt_np = np.asarray(targets, dtype=np.int32)
        src_idx = mx.array(src_np)
        tgt_idx = mx.array(tgt_np)
        pos = mx.array(np.asarray(positions, dtype=np.float32))[:, None]
        bias = (
            self.relation_embeddings(mx.array(np.asarray(kinds, dtype=np.int32))).astype(mx.float32)
            + (pos / (1.0 + pos)) * self.relation_position.astype(mx.float32)
        )
        # Bidirectional degree-normalized message passing: child->owner and owner->child.
        # Project once per row (or per concatenated endpoint) to run 2 matmuls instead of 4.
        edge_count = len(sources)
        if total_rows <= 2 * edge_count:
            all_src = policy_linear(self.relation_source, entities)
            all_tgt = policy_linear(self.relation_target, entities)
            fwd_sum = all_src[src_idx] + all_tgt[tgt_idx]
            bwd_sum = all_src[tgt_idx] + all_tgt[src_idx]
        else:
            both = mx.concatenate((entities[src_idx], entities[tgt_idx]), axis=0)
            proj_s = policy_linear(self.relation_source, both)
            proj_t = policy_linear(self.relation_target, both)
            fwd_sum = proj_s[:edge_count] + proj_t[edge_count:]
            bwd_sum = proj_s[edge_count:] + proj_t[:edge_count]
        msg_fwd = mx.tanh(fwd_sum + bias)
        msg_bwd = mx.tanh(bwd_sum + bias + self.reverse_relation_bias.astype(mx.float32))
        upd_fwd = _scatter_sqrt_norm(total_rows, src_np, msg_fwd, width, indices_mx=src_idx)
        upd_bwd = _scatter_sqrt_norm(total_rows, tgt_np, msg_bwd, width, indices_mx=tgt_idx)
        return entities + 0.5 * (upd_fwd + upd_bwd)

    def encode_raw(
        self, layouts: Sequence[SceneEncoding], entities: mx.array,
    ) -> tuple[mx.array, tuple[int, ...]]:
        """Encode leaf folds, owner tags, map topology, bidirectional relations, and output norm."""
        starts = tuple(accumulate((layout.row_count for layout in layouts), initial=0))
        if not layouts:
            return entities, starts
        if starts[-1] != len(entities):
            raise ValueError("Packed entity rows must match the scene encoding row counts")
        # Stay in FP32 across all message-passing stages to avoid repeated BF16 round-trip rounding.
        dtype = entities.dtype
        cur = entities.astype(mx.float32)
        cur = self._fold(layouts, starts[:-1], cur)
        cur = self._apply_owner_tags(layouts, starts[:-1], cur)
        cur = self._propagate_map(layouts, starts[:-1], cur)
        cur = self._relate(layouts, starts[:-1], cur)
        cur = policy_norm(self.output_norm, cur)
        return cur.astype(dtype), starts

    def __call__(self, layouts: Sequence[SceneEncoding], entities: mx.array) -> EncodedScenes:
        if not layouts:
            return EncodedScenes(entities, (0,), [], [])
        entities, starts = self.encode_raw(layouts, entities)
        keys = split_packed_rows(entities, starts)
        tokens: list[mx.array] = []
        for layout, rows in zip(layouts, keys, strict=True):
            if layout.output_rows is None:
                tokens.append(rows)
            else:
                tokens.append(rows[mx.array(np.asarray(layout.output_rows, dtype=np.int32))])
        return EncodedScenes(entities, starts, keys, tokens)
