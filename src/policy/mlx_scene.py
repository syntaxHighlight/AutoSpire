"""Shallow addressable entities and small independent learned summary queries."""

from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import cast

import mlx.core as mx
from mlx.nn.layers.base import Module
from mlx.nn.layers.embedding import Embedding
from mlx.nn.layers.linear import Linear
from mlx.nn.utils import checkpoint
from mlx.utils import tree_map

from encoding.arrays import ArraySceneInput
from encoding.mlx_fields import EntityFieldEncoder
from encoding.owner_layout import prepare_owner_layout
from encoding.packed_layout import pack_owner_layouts
from encoding.scene_input import BLOCK_ORDER, SCENE_TYPES, BlockStatus, SceneInput
from encoding.vocabulary import Vocabulary
from policy.mlx_attention import Attention, RMSNorm, TransformerBlock
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_crystal import CrystalActions
from policy.mlx_execution import execution_for
from policy.mlx_scene_inputs import (
    PreparedSceneGroup,
    SceneArrayInputs,
    SceneArrayOutputs,
    prepare_scene_group,
)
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

    def prepare_many(self, scenes: Sequence[SceneInput | ArraySceneInput],
                     required_refs: Sequence[Collection[str]], *, max_scenes: int = 32,
                     entity_slots: int = 8192) -> tuple[PreparedSceneGroup, ...]:
        """Validate and bucket CPU transport/layouts before numerical execution."""
        if len(scenes) != len(required_refs):
            raise ValueError('Scene batch/reference size mismatch')
        if max_scenes < 1 or entity_slots < 1:
            raise ValueError('Scene batch budgets must be positive')
        arrays = [scene if isinstance(scene, ArraySceneInput) else
                  ArraySceneInput.from_scene(scene, self.vocabulary) for scene in scenes]
        layouts = [prepare_owner_layout(scene, self.vocabulary, referenced_refs=refs)
                   for scene, refs in zip(arrays, required_refs, strict=True)]
        counts = [layout.interaction_count for layout in layouts]
        order = sorted(range(len(arrays)), key=lambda index: counts[index])
        result = []
        offset = 0
        while offset < len(order):
            batch = [order[offset]]
            offset += 1
            while (offset < len(order) and len(batch) < max_scenes
                   and (len(batch) + 1) * counts[order[offset]] <= entity_slots):
                batch.append(order[offset])
                offset += 1
            selected = [arrays[index] for index in batch]
            packed = pack_owner_layouts([layouts[index] for index in batch])
            result.append(prepare_scene_group(selected, packed, self.vocabulary, batch))
        return tuple(result)

    def forward_prepared(self, inputs: SceneArrayInputs) -> SceneArrayOutputs:
        """Pure numerical Scene core, shared by eager, module and global compile."""
        # Observations and routing are fixed data. MLX checkpoint requests VJPs
        # for its explicit arguments, including integer gather indices, unless
        # these nontrainable inputs are stopped inside the checkpointed graph.
        inputs = cast(SceneArrayInputs, tree_map(mx.stop_gradient, inputs))
        (fields, subjects, block_ids, block_states, scene_types, context_indices,
         scene_valid, query_indices, query_valid) = inputs
        values = self.subjects.forward_prepared(self.fields.forward_prepared(fields), subjects)
        return self.forward_entities(values, subjects[-1], block_ids, block_states,
                                     scene_types, context_indices, scene_valid, query_indices,
                                     query_valid)

    def forward_entities(self, values: mx.array, valid: mx.array, block_ids: mx.array,
                         block_states: mx.array, scene_types: mx.array,
                         context_indices: mx.array, scene_valid: mx.array,
                         query_indices: mx.array, query_valid: mx.array) -> SceneArrayOutputs:
        """Regular Scene network; no typed fields or sparse relation dimensions."""
        values = (values + self.blocks(block_ids)) * valid[:, None]
        statuses = self.block_status(block_states)
        contexts = self.block_projection(statuses.reshape(block_states.shape[0], -1))
        contexts = (contexts + self.scene_types(scene_types)) * scene_valid[:, None]
        values = values.at[context_indices].add(contexts)
        values = self.entity_norm(values)
        entities = values[query_indices]
        queries = mx.broadcast_to(self.queries.astype(entities.dtype)[None],
                                  (query_indices.shape[0], *self.queries.shape))
        for layer in self.layers:
            queries = layer(queries, entities, query_valid)
        summaries = self.output(queries.reshape(query_indices.shape[0], -1))
        return summaries * scene_valid[:, None], values

    def execute_prepared(self, inputs: SceneArrayInputs) -> SceneArrayOutputs:
        execution = execution_for(self)
        if execution is None or (execution.mode != 'global' and not execution.enabled('scene')):
            return self.forward_prepared(inputs)
        # The scheduler stays outside compilation, including when differentiated
        # by public value_and_grad/checkpoint callers. Training uses this same
        # schedule with an explicit Tape and separately compiled native VJPs.
        from policy.mlx_bounded import Tape, scene

        inputs = cast(SceneArrayInputs, tree_map(mx.stop_gradient, inputs))
        return cast(SceneArrayOutputs, scene(Tape(self, training=False), self, inputs).value)

    @staticmethod
    def wrap_prepared(group: PreparedSceneGroup, values: SceneArrayOutputs
                      ) -> tuple[EncodedScene, ...]:
        summaries, objects = values
        return tuple(EncodedScene(summaries[row], objects[start:stop], refs, crystal)
                     for row, (start, stop, refs, crystal) in enumerate(zip(
                         group.object_offsets[:-1], group.object_offsets[1:],
                         group.references, group.crystals, strict=True)))

    def encode_many(self, scenes: Sequence[SceneInput | ArraySceneInput],
                    required_refs: Sequence[Collection[str]], *, max_scenes: int = 32,
                    entity_slots: int = 8192, recompute: bool = False) -> tuple[EncodedScene, ...]:
        result: dict[int, EncodedScene] = {}
        for group in self.prepare_many(scenes, required_refs, max_scenes=max_scenes,
                                       entity_slots=entity_slots):
            values = (checkpoint(self, self.execute_prepared)(group.inputs) if recompute else
                      self.execute_prepared(group.inputs))
            # Keep lazy graph growth bounded at the graph-external group boundary.
            mx.eval(values)
            result.update(zip(group.scene_indices, self.wrap_prepared(group, values), strict=True))
        return tuple(result[index] for index in range(len(scenes)))
