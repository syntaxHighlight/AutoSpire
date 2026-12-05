"""Lightweight local relations and pile cross-attention shared by policy and EMA targets."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate, pairwise

import mlx.core as mx
from mlx import nn

from kernels.mlx_scene_attention import packed_scene_readout_attention

from .layers import PolicyAttention, compiled_activations, policy_linear, policy_norm
from .recipe_embedding import segmented_embedding, split_packed_rows
from .scene_layout import COMBAT_FOLD_KINDS, PILE_QUERIES, PILE_SECTIONS, SceneEncoding


@dataclass(frozen=True, slots=True)
class EncodedScenes:
    packed_keys: mx.array
    key_starts: tuple[int, ...]
    row_keys: list[mx.array]
    tokens: list[mx.array]


class SceneEncoder(nn.Module):
    def __init__(self, width: int, heads: int, relation_ids: dict[str, int]) -> None:
        super().__init__()
        self._relation_ids = relation_ids
        self.relation_embeddings = nn.Embedding(len(relation_ids), width)
        self.relation_source = nn.Linear(width, width, bias=False)
        self.relation_target = nn.Linear(width, width, bias=False)
        self.relation_position = mx.random.normal((width,), scale=width**-0.5)
        self.fold_projection = {kind: nn.Linear(width, width, bias=False) for kind in COMBAT_FOLD_KINDS}
        self.pile_queries = mx.random.normal((len(PILE_SECTIONS), PILE_QUERIES, width), scale=width**-0.5)
        self.pile_status = mx.random.normal((len(PILE_SECTIONS), 2, width), scale=width**-0.5)
        self.pile_attn_norm = nn.RMSNorm(width)
        self.pile_attn = PolicyAttention(width, heads)
        self.pile_ff_norm = nn.RMSNorm(width)
        self.pile_ff_in = nn.Linear(width, 2 * width)
        self.pile_ff_out = nn.Linear(width, width)

    def _fold(self, layouts: Sequence[SceneEncoding], starts: Sequence[int], entities: mx.array) -> mx.array:
        for depth in range(max((len(layout.folds) for layout in layouts), default=0)):
            routes: defaultdict[str, list[tuple[int, int, int]]] = defaultdict(list)
            for layout, start in zip(layouts, starts, strict=True):
                if depth < len(layout.folds):
                    for edge in layout.folds[depth]:
                        position = 0 if edge.position is None else edge.position + 1
                        routes[edge.kind].append((start + edge.source, start + edge.target, position))
            owners = []
            messages = []
            for kind, edges in routes.items():
                source, target, position = zip(*edges, strict=True)
                child = entities[mx.array(target)]
                # Modulate the child before projection so exchanging ordered
                # siblings changes their contributions to the shared owner.
                order = 1 + mx.array(position, dtype=child.dtype)[:, None] * self.relation_position.astype(child.dtype)
                messages.append(compiled_activations.silu(policy_linear(self.fold_projection[kind], child * order)))
                owners.extend(source)
            entities = entities.astype(mx.float32).at[mx.array(owners)].add(
                mx.concatenate(messages).astype(mx.float32),
            ).astype(entities.dtype)
        return entities

    def _relate(self, layouts: Sequence[SceneEncoding], starts: tuple[int, ...], entities: mx.array) -> mx.array:
        sources: list[int] = []
        targets: list[int] = []
        kinds: list[int] = []
        positions: list[int] = []
        offsets = [0]
        for layout, (lo, hi) in zip(layouts, pairwise(starts), strict=True):
            counts = [0] * (hi - lo)
            for edge in layout.relations:
                sources.append(lo + edge.source)
                targets.append(lo + edge.target)
                kinds.append(self._relation_ids[edge.kind])
                positions.append(0 if edge.position is None else edge.position + 1)
                counts[edge.source] += 1
            offset = offsets[-1]
            offsets.extend(offset + count for count in accumulate(counts))
        if not sources:
            return entities
        bias = self.relation_embeddings(mx.array(kinds)) + mx.array(positions)[:, None] * self.relation_position
        left = self.relation_source(entities[mx.array(sources)].astype(mx.float32))
        right = self.relation_target(entities[mx.array(targets)].astype(mx.float32))
        message = mx.tanh(left + right + bias)
        summed = segmented_embedding(mx.float32)(
            message, mx.arange(len(sources), dtype=mx.uint32), mx.array(offsets, dtype=mx.uint32), None,
        )
        return (entities.astype(mx.float32) + summed).astype(entities.dtype)

    def _pool(self, layouts: Sequence[SceneEncoding], starts: Sequence[int], entities: mx.array) -> mx.array:
        key_rows = []
        key_starts = [0]
        pile_ids = []
        populated_positions = []
        slot_types = []
        status = []
        for layout, start in zip(layouts, starts, strict=True):
            for pile, rows in enumerate(layout.piles):
                if rows:
                    key_rows.extend(range(start + rows.start, start + rows.stop))
                    key_starts.append(len(key_rows))
                    pile_ids.append(pile)
                    populated_positions.append(len(slot_types))
                status.append(int(rows is None))
                slot_types.append(pile)
        if not slot_types:
            return entities[:0].reshape(0, PILE_QUERIES, entities.shape[-1])
        types = mx.array(slot_types)
        result = self.pile_queries[types] + self.pile_status[types, mx.array(status)][:, None]
        if key_rows:
            query = self.pile_queries[mx.array(pile_ids)]
            attn = self.pile_attn
            shape = (-1, attn.num_heads, entities.shape[-1] // attn.num_heads)
            normalized_queries = policy_norm(self.pile_attn_norm, query.astype(entities.dtype))
            key_value = policy_norm(self.pile_attn_norm, entities[mx.array(key_rows, dtype=mx.int32)])
            q = policy_linear(attn.query_proj, normalized_queries).reshape(shape).astype(mx.float32)
            k = policy_linear(attn.key_proj, key_value).reshape(shape).astype(mx.float32)
            v = policy_linear(attn.value_proj, key_value).reshape(shape).astype(mx.float32)
            query_starts = tuple(range(0, (len(pile_ids) + 1) * PILE_QUERIES, PILE_QUERIES))
            attend = packed_scene_readout_attention(tuple(key_starts), query_starts)
            attended = policy_linear(attn.out_proj, attend(q, k, v).reshape(query.shape).astype(entities.dtype))
            query = query + attended.astype(mx.float32)
            gate, values = mx.split(policy_linear(
                self.pile_ff_in, policy_norm(self.pile_ff_norm, query.astype(entities.dtype)),
            ), 2, axis=-1)
            pooled = query + policy_linear(self.pile_ff_out, compiled_activations.silu(gate) * values).astype(mx.float32)
            result[mx.array(populated_positions)] = pooled
        return result

    def __call__(self, layouts: Sequence[SceneEncoding], entities: mx.array) -> EncodedScenes:
        starts = tuple(accumulate((layout.row_count for layout in layouts), initial=0))
        entities = self._fold(layouts, starts[:-1], entities)
        entities = self._relate(layouts, starts, entities)
        pools = self._pool(layouts, starts[:-1], entities)
        pool_start = 0
        tokens = []
        row_keys = split_packed_rows(entities, starts)
        for layout, rows in zip(layouts, row_keys, strict=True):
            if layout.output_rows is None:
                tokens.append(rows)
                continue
            count = len(layout.piles)
            slots = pools[pool_start:pool_start + count].reshape(-1, entities.shape[-1])
            output = rows[mx.array(layout.output_rows, dtype=mx.int32)]
            tokens.append(mx.concatenate((output, slots)) if count else output)
            pool_start += count
        return EncodedScenes(entities, starts, row_keys, tokens)
