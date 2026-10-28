"""Shallow addressable entities and small independent learned summary queries."""

from collections.abc import Collection
from dataclasses import dataclass

import mlx.core as mx
from mlx.nn.layers.base import Module
from mlx.nn.layers.embedding import Embedding
from mlx.nn.layers.linear import Linear

from encoding.mlx_fields import EntityFieldEncoder
from encoding.scene_input import BLOCK_ORDER, SCENE_TYPES, BlockStatus, SceneInput
from encoding.vocabulary import Vocabulary
from game.observation import ProtocolError
from policy.mlx_attention import Attention, RMSNorm, TransformerBlock
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_subjects import SubjectEncoder


@dataclass(frozen=True)
class EncodedScene:
    summary: mx.array
    objects: mx.array
    references: tuple[str, ...]


class QueryBlock(Module):
    def __init__(self, dimension: int, heads: int) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        self.query_norm = RMSNorm(dimension)
        self.entity_norm = RMSNorm(dimension)
        self.cross = Attention(dimension, heads)
        self.interaction = TransformerBlock(dimension, heads, 8 * dimension // 3)

    def __call__(self, queries: mx.array, entities: mx.array) -> mx.array:
        queries = queries + self.cross(self.query_norm(queries), self.entity_norm(entities))
        return self.interaction(queries)


class QuerySceneEncoder(Module):
    def __init__(self, vocabulary: Vocabulary, config: MLXPolicyConfig) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        self.vocabulary = vocabulary
        dimension = config.dimension
        self.fields = EntityFieldEncoder(vocabulary, dimension)
        self.subjects = SubjectEncoder(dimension)
        self.blocks = Embedding(len(BLOCK_ORDER) + 1, dimension)
        self.block_status = Embedding(len(BlockStatus), dimension)
        self.scene_types = Embedding(len(SCENE_TYPES), dimension)
        self.entity_norm = RMSNorm(dimension)
        self.block_projection = Linear((len(BLOCK_ORDER) + 1) * dimension, dimension, bias=False)
        self.queries = mx.random.normal((config.summary_queries, dimension)) * dimension ** -.5
        self.layers = [QueryBlock(dimension, config.scene_heads) for _ in range(config.query_layers)]
        self.output = Linear(config.summary_queries * dimension, config.trace_dimension, bias=False)

    def __call__(self, scene: SceneInput, *, required_refs: Collection[str] = ()) -> EncodedScene:
        entities = scene.all_entities
        if scene.protocol != self.vocabulary.protocol or scene.game_build != self.vocabulary.game_build:
            raise ProtocolError('MLX Scene/vocabulary version mismatch')
        values, refs = self.subjects(scene, self.fields(entities), required_refs)
        blocks = (*BLOCK_ORDER, 'map_node')
        block_by_ref = {record.entity.ref: index for index, kind in enumerate(blocks)
                        for record in scene.block(kind).records}
        values = values + self.blocks(mx.array([block_by_ref[ref] for ref in refs]))
        status_ids = [list(BlockStatus).index(scene.block(kind).status) for kind in blocks]
        # Fixed-order block state stays inside the context subject; it adds no
        # extra independently addressable entities or attachment query keys.
        context = self.block_projection(self.block_status(mx.array(status_ids)).reshape(-1))
        context = context + self.scene_types.weight[SCENE_TYPES.index(scene.scene_type)]
        contexts = [index for index, ref in enumerate(refs)
                    if block_by_ref[ref] == 0]
        if len(contexts) != 1:
            raise ProtocolError('Scene requires exactly one explicit context subject')
        values = values.at[mx.array(contexts)].add(context[None])
        values = self.entity_norm(values)
        queries = self.queries[None]
        for layer in self.layers:
            queries = layer(queries, values[None])
        return EncodedScene(self.output(queries.reshape(-1)), values, refs)
