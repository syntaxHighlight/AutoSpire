"""Shallow addressable entities and small independent learned summary queries."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass

import mlx.core as mx
import numpy as np
from mlx.nn.layers.base import Module
from mlx.nn.layers.embedding import Embedding
from mlx.nn.layers.linear import Linear

from encoding.arrays import ArraySceneInput
from encoding.mlx_fields import EntityFieldEncoder
from encoding.scene_input import BLOCK_ORDER, SCENE_TYPES, BlockStatus, SceneInput
from encoding.vocabulary import Vocabulary
from game.observation import ProtocolError
from policy.mlx_attention import Attention, RMSNorm, TransformerBlock
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_crystal import CrystalActions, crystal_actions
from policy.mlx_subjects import SubjectEncoder


@dataclass(frozen=True)
class EncodedScene:
    summary: mx.array
    objects: mx.array
    references: tuple[str, ...]
    crystal: CrystalActions | None = None


class QueryBlock(Module):
    def __init__(self, dimension: int, heads: int) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        self.query_norm = RMSNorm(dimension)
        self.entity_norm = RMSNorm(dimension)
        self.cross = Attention(dimension, heads)
        self.interaction = TransformerBlock(dimension, heads, 8 * dimension // 3)

    def __call__(self, queries: mx.array, entities: mx.array,
                 valid: mx.array | None = None) -> mx.array:
        queries = queries + self.cross(self.query_norm(queries), self.entity_norm(entities), key_valid=valid)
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
        return self.encode_many([scene], [required_refs])[0]

    def _subjects(self, scene: SceneInput | ArraySceneInput, required_refs: Collection[str]
                  ) -> tuple[mx.array, tuple[str, ...]]:
        if isinstance(scene, ArraySceneInput):
            if scene.vocabulary_fingerprint != self.vocabulary.fingerprint():
                raise ProtocolError('MLX Scene/vocabulary fingerprint mismatch')
            values, refs = self.subjects.encode_arrays(scene, self.fields.encode_arrays(scene),
                                                       required_refs, self.vocabulary.relations)
            block_ids = np.asarray(scene.block_ids)
            block_by_ref = {ref: int(block_ids[index]) for index, ref in enumerate(scene.references)}
            status_ids = np.asarray(scene.block_states).tolist()
        else:
            if scene.protocol != self.vocabulary.protocol or scene.game_build != self.vocabulary.game_build:
                raise ProtocolError('MLX Scene/vocabulary version mismatch')
            values, refs = self.subjects(scene, self.fields(scene.all_entities), required_refs)
            blocks = (*BLOCK_ORDER, 'map_node')
            block_by_ref = {record.entity.ref: index for index, kind in enumerate(blocks)
                            for record in scene.block(kind).records}
            status_ids = [list(BlockStatus).index(scene.block(kind).status) for kind in blocks]
        values = values + self.blocks(mx.array([block_by_ref[ref] for ref in refs]))
        context = self.block_projection(self.block_status(mx.array(status_ids)).reshape(-1))
        context = context + self.scene_types.weight[SCENE_TYPES.index(scene.scene_type)]
        contexts = [index for index, ref in enumerate(refs) if block_by_ref[ref] == 0]
        if len(contexts) != 1:
            raise ProtocolError('Scene requires exactly one explicit context subject')
        values = values.at[mx.array(contexts)].add(context[None])
        return self.entity_norm(values), refs

    def encode_many(self, scenes: Sequence[SceneInput | ArraySceneInput],
                    required_refs: Sequence[Collection[str]], *, max_scenes: int = 32,
                    entity_slots: int = 8192) -> tuple[EncodedScene, ...]:
        """Bound query batches by actual subjects; oversized legal scenes stay intact."""
        if len(scenes) != len(required_refs):
            raise ValueError('Scene batch/reference size mismatch')
        if max_scenes < 1 or entity_slots < 1:
            raise ValueError('Scene batch budgets must be positive')
        subjects = [self._subjects(scene, refs) for scene, refs in zip(scenes, required_refs, strict=True)]
        result: list[EncodedScene | None] = [None] * len(subjects)
        order = sorted(range(len(subjects)), key=lambda index: subjects[index][0].shape[0])
        offset = 0
        while offset < len(order):
            batch = [order[offset]]
            offset += 1
            while (offset < len(order) and len(batch) < max_scenes
                   and (len(batch) + 1) * subjects[order[offset]][0].shape[0] <= entity_slots):
                batch.append(order[offset])
                offset += 1
            largest = max(subjects[index][0].shape[0] for index in batch)
            entities = mx.stack([mx.pad(subjects[index][0], [(0, largest - subjects[index][0].shape[0]), (0, 0)])
                                 for index in batch])
            valid = mx.arange(largest)[None] < mx.array([subjects[index][0].shape[0] for index in batch])[:, None]
            queries = mx.broadcast_to(self.queries[None], (len(batch), *self.queries.shape))
            for layer in self.layers:
                queries = layer(queries, entities, valid)
            summaries = self.output(queries.reshape(len(batch), -1))
            for row, index in enumerate(batch):
                values, refs = subjects[index]
                result[index] = EncodedScene(summaries[row], values, refs,
                                              crystal_actions(scenes[index], self.vocabulary))
        return tuple(scene for scene in result if scene is not None)
