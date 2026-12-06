"""Public relations and group compression shared by policy and EMA targets."""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate, chain, pairwise

import mlx.core as mx
from mlx import nn

from autospire.config import (
    DEFAULT_SCENE_COMPRESSION,
    SceneCompressionConfig,
    scene_feed_forward_width,
)
from kernels.mlx_scene_attention import (
    PackedSceneAttention,
    packed_scene_readout_attention,
    packed_scene_readout_uses_padding,
)

from .layers import PackedReadout, TransformerStack, compiled_activations, policy_linear
from .recipe_batching import compression_cost, rollout_work_units
from .recipe_embedding import segmented_embedding, split_packed_rows
from .scene_layout import (
    COMBAT_FOLD_KINDS,
    MAP_QUERIES,
    PILE_QUERIES,
    PILE_SECTIONS,
    SceneEncoding,
)

_COMPRESSION_TYPES = ("map", *PILE_SECTIONS)


@dataclass(frozen=True, slots=True)
class EncodedScenes:
    packed_keys: mx.array
    key_starts: tuple[int, ...]
    row_keys: list[mx.array]
    tokens: list[mx.array]


@dataclass(frozen=True, slots=True)
class _CompressionGroup:
    kind: int
    rows: range | tuple[int, ...]
    queries: range


class SceneEncoder(nn.Module):
    def __init__(
        self, width: int, heads: int, relation_ids: dict[str, int],
        compression: SceneCompressionConfig = DEFAULT_SCENE_COMPRESSION,
        *, feed_forward: int | None = None,
    ) -> None:
        super().__init__()
        self._relation_ids = relation_ids
        self.relation_embeddings = nn.Embedding(len(relation_ids), width)
        self.relation_source = nn.Linear(width, width, bias=False)
        self.relation_target = nn.Linear(width, width, bias=False)
        self.relation_position = mx.random.normal((width,), scale=width**-0.5)
        self.fold_projection = {kind: nn.Linear(width, width, bias=False) for kind in COMBAT_FOLD_KINDS}
        compressed_width, compressed_heads = compression.dimensions(width, heads)
        same_width = compressed_width == width
        hidden = scene_feed_forward_width(compressed_width, feed_forward if same_width else None)
        self._compression_head_width = compressed_width // compressed_heads
        self._compression_cost_dimensions = width, compressed_width, hidden, compression.layers - 1
        self._compression_shared = compression.sharing == "shared"
        self.compression_in = nn.Identity() if same_width else nn.Linear(width, compressed_width, bias=False)
        self.compression_out = nn.Identity() if same_width else nn.Linear(compressed_width, width, bias=False)
        scale = compressed_width**-0.5
        self.compression_types = mx.random.normal((len(_COMPRESSION_TYPES), compressed_width), scale=scale)
        self.pile_queries = mx.random.normal((len(PILE_SECTIONS), PILE_QUERIES, compressed_width), scale=scale)
        self.pile_status = mx.random.normal((len(PILE_SECTIONS), 2, compressed_width), scale=scale)
        self.compression_stacks = {
            kind: TransformerStack(compressed_width, compressed_heads, compression.layers, hidden)
            for kind in (("shared",) if self._compression_shared else _COMPRESSION_TYPES)
        }

    def rollout_work(self, layout: SceneEncoding) -> int:
        work = layout.compression_work
        if not work.groups:
            return 0
        padded = packed_scene_readout_uses_padding(PILE_QUERIES)
        tiled = not padded and self._compression_head_width in range(8, 65, 8)
        return rollout_work_units(compression_cost(work, *self._compression_cost_dimensions, tiled=tiled, padded=padded))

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

    def _read_groups(
        self, stack: TransformerStack, groups: Sequence[_CompressionGroup], queries: mx.array,
        entities: mx.array, map_depths: Sequence[int],
    ) -> tuple[mx.array, list[int]]:
        key_starts = [0]
        query_starts = [0]
        member_rows: list[int] = []
        member_types: list[int] = []
        pack_order: list[int] = []
        readout_rows: list[int] = []
        output_order: list[int] = []
        query_count = sum(len(group.queries) for group in groups)
        for group in groups:
            query_end = query_starts[-1] + len(group.queries)
            members_start = query_count + len(member_rows)
            member_rows.extend(group.rows)
            member_types.extend([group.kind] * len(group.rows))
            pack_order.extend(range(query_starts[-1], query_end))
            pack_order.extend(range(members_start, members_start + len(group.rows)))
            readout_rows.extend(range(key_starts[-1], key_starts[-1] + len(group.queries)))
            output_order.extend(group.queries)
            key_starts.append(len(pack_order))
            query_starts.append(query_end)

        members = entities[mx.array(member_rows, dtype=mx.int32)].astype(mx.float32)
        if map_depths:
            # Map groups form the prefix of the batch. One-hop relations have
            # already encoded local continuations, and distance modulates each
            # occurrence of a node relative to the group's own origin.
            distance = mx.array(map_depths, dtype=mx.float32)[:, None]
            order = 1 + (distance / (1 + distance)) * self.relation_position
            nodes = compiled_activations.silu(members[:len(map_depths)] * order)
            members = mx.concatenate((nodes, members[len(map_depths):]))
        members = self.compression_in(members) + self.compression_types[mx.array(member_types, dtype=mx.int32)]
        if query_count < len(queries):
            queries = queries[mx.array(output_order, dtype=mx.int32)]
        packed = mx.concatenate((queries, members))[mx.array(pack_order, dtype=mx.int32)]
        # The BF16 packed FFN uses Metal kernels. The CPU path accepts the same
        # input dtype and runs the Transformer in FP32.
        compute_dtype = entities.dtype if mx.default_device().type == mx.gpu else mx.float32
        bounds = tuple(key_starts)
        attention = PackedSceneAttention.for_layout(
            bounds, head_width=self._compression_head_width, dtype=compute_dtype,
        ).bind(mx.array(bounds, dtype=mx.int32))
        readout = PackedReadout(
            mx.array(readout_rows, dtype=mx.int32), packed_scene_readout_attention(bounds, tuple(query_starts)),
        )
        compressed = stack.packed(
            packed, attention, [block.fused_projection(mx.float32) for block in stack.blocks],
            compute_dtype=compute_dtype, readout=readout,
        )
        return compressed, output_order

    def _compress(
        self, layouts: Sequence[SceneEncoding], starts: Sequence[int], entities: mx.array,
    ) -> tuple[mx.array, mx.array]:
        groups: list[_CompressionGroup] = []
        owners: list[int] = []
        map_depths: list[int] = []
        for layout, start in zip(layouts, starts, strict=True):
            for read in layout.map_reads:
                query = len(owners)
                owners.append(start + read.owner)
                map_depths.extend(depth for _, depth in read.nodes)
                nodes = tuple(start + row for row, _ in read.nodes)
                groups.append(_CompressionGroup(0, nodes, range(query, query + MAP_QUERIES)))

        pile_ids: list[int] = []
        status_ids: list[int] = []
        status_values: list[int] = []
        status_rows: list[int] = []
        for layout, start in zip(layouts, starts, strict=True):
            for pile, rows in enumerate(layout.piles):
                query = len(owners) + PILE_QUERIES * len(pile_ids)
                queries = range(query, query + PILE_QUERIES)
                pile_ids.append(pile)
                if rows:
                    groups.append(_CompressionGroup(pile + 1, range(start + rows.start, start + rows.stop), queries))
                else:
                    status_ids.append(pile)
                    status_values.append(int(rows is None))
                    status_rows.extend(queries)
        width = entities.shape[-1]
        if not owners and not pile_ids:
            return entities, entities[:0].reshape(0, PILE_QUERIES, width)

        owner_rows = mx.array(owners, dtype=mx.int32)
        owner_values = entities[owner_rows].astype(mx.float32)
        query_parts = []
        if owners:
            query_parts.append(self.compression_in(owner_values) + self.compression_types[0])
        if pile_ids:
            types = mx.array(pile_ids, dtype=mx.int32)
            pile_queries = self.pile_queries[types] + self.compression_types[types + 1][:, None]
            query_parts.append(pile_queries.flatten(0, 1))
        queries = mx.concatenate(query_parts)

        batches: defaultdict[str, list[_CompressionGroup]] = defaultdict(list)
        for group in groups:
            name = "shared" if self._compression_shared else _COMPRESSION_TYPES[group.kind]
            batches[name].append(group)
        readouts = [
            self._read_groups(
                self.compression_stacks[name], batch, queries, entities, map_depths if name in ("shared", "map") else (),
            )
            for name, batch in batches.items()
        ]
        if status_rows:
            status = self.pile_status[mx.array(status_ids), mx.array(status_values)]
            fallback = queries[mx.array(status_rows, dtype=mx.int32)].reshape(-1, PILE_QUERIES, queries.shape[-1])
            readouts.append(((fallback + status[:, None]).flatten(0, 1), status_rows))

        output_order = [0] * len(queries)
        for source, dest in enumerate(chain.from_iterable(rows for _, rows in readouts)):
            output_order[dest] = source
        compressed = mx.concatenate([values for values, _ in readouts])
        outputs = self.compression_out(compressed[mx.array(output_order, dtype=mx.int32)])
        if owners:
            residual = (owner_values + outputs[:len(owners)]).astype(entities.dtype)
            entities = mx.put_along_axis(entities, owner_rows[:, None], residual, 0)
        return entities, outputs[len(owners):].reshape(-1, PILE_QUERIES, width)

    def __call__(self, layouts: Sequence[SceneEncoding], entities: mx.array) -> EncodedScenes:
        starts = tuple(accumulate((layout.row_count for layout in layouts), initial=0))
        entities = self._fold(layouts, starts[:-1], entities)
        entities = self._relate(layouts, starts, entities)
        entities, pools = self._compress(layouts, starts[:-1], entities)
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
