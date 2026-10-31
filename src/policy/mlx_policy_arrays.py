"""Pure complete-model array computation, independent of game transport and commits."""

import math
from collections.abc import Sequence
from typing import TypeAlias

import mlx.core as mx
from mlx.nn.layers.activations import silu
from mlx.nn.layers.base import Module
from mlx.nn.layers.embedding import Embedding
from mlx.nn.layers.linear import Linear
from mlx.nn.utils import checkpoint

from encoding.mlx_fields import SharedNumberEmbedding
from game.action_structure import ACTION_SYMBOLS
from policy.iql import ValueHead
from policy.mlx_actions import ROLES
from policy.mlx_attention import RMSNorm
from policy.mlx_config import MLXPolicyConfig
from policy.mlx_flow import ActionLayout, FlowHead, candidate_owners, packed_logsumexp
from policy.mlx_flow_inputs import FlowLayoutArrays
from policy.mlx_gdn import GDNTrace
from policy.mlx_precision import embedding_weight
from policy.mlx_scene import EncodedScene, QuerySceneEncoder
from policy.mlx_scene_inputs import SceneArrayInputs, SceneArrayOutputs
from policy.mlx_trajectory_inputs import (
    ActionArrayInputs,
    FlowGroupInputs,
    HistoryArrayInputs,
    prepare_action_inputs,
)

TrajectoryArrayInputs: TypeAlias = tuple[tuple[SceneArrayInputs, ...], mx.array,
                                        ActionArrayInputs, HistoryArrayInputs]
TrajectoryArrayOutputs: TypeAlias = tuple[mx.array, mx.array, mx.array,
                                         tuple[SceneArrayOutputs, ...],
                                         tuple[tuple[mx.array, mx.array], ...]]



class CompleteActionEncoder(Module):
    def __init__(self, config: MLXPolicyConfig) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        width = config.trace_dimension
        self.operations = Embedding(len(ACTION_SYMBOLS), width)
        self.objects = Linear(config.dimension, width, bias=False)
        self.tools = Embedding(2, width)
        self.coordinates = Linear(3, width, bias=False)
        self.roles = Embedding(len(ROLES), width)
        self.selection_modes = Embedding(2, width)
        self.numbers = SharedNumberEmbedding(8)
        self.count = Linear(8, width, bias=False)
        self.input = Linear(width, width, bias=False)
        self.output = Linear(width, width, bias=False)
        self.norm = RMSNorm(width)

    def __call__(self, action: tuple[str, ...], scene: EncodedScene,
                 layout: ActionLayout) -> mx.array:
        return self.encode_many([action], [scene], [layout])[0]

    def encode_many(self, actions: Sequence[tuple[str, ...]], scenes: Sequence[EncodedScene],
                    layouts: Sequence[ActionLayout]) -> mx.array:
        """Batch object, component and output projections without permutation padding."""
        if not (len(actions) == len(scenes) == len(layouts)):
            raise ValueError('complete action encoding batch size mismatch')
        if not actions:
            return mx.zeros((0, self.roles.weight.shape[-1]))
        offsets = []
        offset = 0
        for scene in scenes:
            offsets.append(offset)
            offset += len(scene.references)
        inputs = prepare_action_inputs(actions, [scene.references for scene in scenes], layouts,
                                       offsets)
        objects = mx.concatenate([scene.objects for scene in scenes])
        return self.forward_arrays(objects, inputs)[:len(actions)]

    def forward_arrays(self, objects: mx.array, inputs: ActionArrayInputs) -> mx.array:
        """Encode complete-action components with runtime IDs and masked pooling."""
        kind, source, role, number, position, owner, valid, inverse, counts, active = inputs
        operation = self.operations(mx.minimum(source, len(ACTION_SYMBOLS) - 1))
        projected = self.objects(objects[mx.minimum(source, objects.shape[0] - 1)])
        tool = self.tools(mx.minimum(source, 1))
        mode = self.selection_modes(mx.minimum(source, 1))
        coordinates = self.coordinates(mx.stack([
            number / 10, mx.log1p(number), (number == 0).astype(mx.float32)], axis=-1))
        rows = mx.where((kind == 0)[:, None], operation,
            mx.where((kind == 1)[:, None], projected,
            mx.where((kind == 2)[:, None], tool,
            mx.where((kind == 3)[:, None], coordinates, mode))))
        rows = rows + self.roles(role)
        width = rows.shape[-1]
        frequencies = mx.exp(-math.log(10000.) * mx.arange(0, width, 2) / width)
        angles = mx.maximum(position, 0)[:, None] * frequencies[None]
        order = mx.stack([mx.sin(angles), mx.cos(angles)], axis=-1).reshape(
            rows.shape[0], -1)[:, :width]
        rows = rows + mx.where((position >= 0)[:, None], order, 0).astype(rows.dtype)
        transformed = silu(self.input(rows)).astype(mx.float32) * valid[:, None]
        pooled = mx.zeros((counts.shape[0], width), dtype=mx.float32).at[owner].add(transformed)
        pooled = (pooled * inverse[:, None]).astype(rows.dtype)
        encoded_counts = self.numbers(counts, mx.zeros(counts.shape, dtype=mx.int32))
        result = self.output(self.norm(pooled + self.count(encoded_counts)))
        return result * active[:, None]



class PolicyArrayCore(Module):
    """Numerical model interface: array trees in, array trees out, live module weights."""

    scene: QuerySceneEncoder
    scene_input: Linear
    action_input: Linear
    event_types: Embedding
    action_encoder: CompleteActionEncoder
    trace: GDNTrace
    flow: FlowHead
    value_head: ValueHead
    q_action_encoder: Linear
    graph_chunk_size: int | None
    graph_recompute: bool

    def trajectory_arrays(self, inputs: TrajectoryArrayInputs) -> TrajectoryArrayOutputs:
        """Complete Scene/action/history numerical graph; every layout value is dynamic."""
        scene_inputs, summary_indices, action_inputs, history_inputs = inputs
        scene_outputs = tuple(checkpoint(self.scene, self.scene.forward_prepared)(group)
                              if self.graph_recompute else self.scene.forward_prepared(group)
                              for group in scene_inputs)
        return self.history_arrays(scene_outputs, summary_indices, action_inputs, history_inputs)

    def history_arrays(self, scene_outputs: tuple[SceneArrayOutputs, ...], summary_indices: mx.array,
                        action_inputs: ActionArrayInputs, history_inputs: HistoryArrayInputs
                        ) -> TrajectoryArrayOutputs:
        """Shared history core; eager callers may materialize Scene groups first."""
        summaries = mx.concatenate([group[0] for group in scene_outputs])[summary_indices]
        objects = mx.concatenate([group[1] for group in scene_outputs])
        # One global zero row is shared by all padded Flow object gathers.
        objects = mx.concatenate([objects, mx.zeros((1, objects.shape[-1]), dtype=objects.dtype)])
        encoded = self.action_encoder.forward_arrays(objects, action_inputs)
        scene_events = self.scene_input(summaries) + embedding_weight(self.event_types)[0]
        action_events = self.action_input(encoded) + embedding_weight(self.event_types)[1]
        event_indices, scene_positions, reset, valid, decision_valid, _ = history_inputs
        events = mx.concatenate([scene_events, action_events])[event_indices][None]
        events = mx.where(valid[..., None], events, 0)
        states: tuple[tuple[mx.array, mx.array], ...] = ()
        rows = []
        chunk_size = self.graph_chunk_size or events.shape[1]
        for start in range(0, events.shape[1], chunk_size):
            arguments = (events[:, start:start + chunk_size], states,
                         reset[:, start:start + chunk_size], valid[:, start:start + chunk_size])
            if self.graph_recompute:
                row, states = checkpoint(self.trace, self.trace._checkpointed)(*arguments)
            else:
                row, states = self.trace._checkpointed(*arguments)
            rows.append(row)
        hidden = mx.concatenate(rows, axis=1)[0, scene_positions]
        hidden = hidden * decision_valid[:, None]
        return hidden, encoded, objects, scene_outputs, states

    def flow_arrays(self, states: mx.array, objects: mx.array,
                    groups: tuple[FlowGroupInputs, ...]) -> tuple[mx.array, ...]:
        return tuple(self.flow.forward_arrays(states[indices], objects[entities], layout,
                                               noisy, times)
                     for indices, entities, layout, noisy, times, _, _, _ in groups)

    @staticmethod
    def flow_group_losses_arrays(rows: mx.array, layout: FlowLayoutArrays,
                                 targets: mx.array, weights: mx.array) -> mx.array:
        normalizer = packed_logsumexp(rows, candidate_owners(layout), targets.shape[0])
        selected = rows[mx.maximum(targets, 0), mx.arange(targets.shape[1])[None]]
        losses = normalizer - selected
        return mx.sum(mx.where(weights > 0, losses, 0.) * weights, axis=-1)

    @staticmethod
    def flow_losses_arrays(logits: tuple[mx.array, ...], groups: tuple[FlowGroupInputs, ...],
                           reference: mx.array) -> mx.array:
        losses = mx.zeros(reference.shape[:1], dtype=mx.float32)
        for rows, (indices, _, layout, _, _, targets, weights, _) in zip(logits, groups, strict=True):
            values = PolicyArrayCore.flow_group_losses_arrays(rows, layout, targets, weights)
            losses = losses.at[indices].add(values)
        return losses

    def bc_objective_arrays(self, inputs: TrajectoryArrayInputs,
                            groups: tuple[FlowGroupInputs, ...], denominator: mx.array
                            ) -> tuple[mx.array, tuple[mx.array, ...]]:
        states, _, objects, _, _ = self.trajectory_arrays(inputs)
        logits = self.flow_arrays(states, objects, groups)
        losses = self.flow_losses_arrays(logits, groups, states)
        return losses.sum() / mx.maximum(denominator, 1.), logits

    def online_history_arrays(self, events: mx.array,
                              histories: tuple[tuple[mx.array, mx.array], ...]
                              ) -> tuple[mx.array, tuple[tuple[mx.array, mx.array], ...]]:
        valid = mx.ones((events.shape[0], 1), dtype=mx.bool_)
        return self.trace.forward_arrays(events[:, None], histories, mx.zeros_like(valid), valid)

    def commit_actions_arrays(self, objects: mx.array, inputs: ActionArrayInputs,
                              history: tuple[tuple[mx.array, mx.array], ...]
                              ) -> tuple[tuple[mx.array, mx.array], ...]:
        encoded = self.action_encoder.forward_arrays(objects, inputs)
        events = self.action_input(encoded) + embedding_weight(self.event_types)[1]
        valid = mx.ones((events.shape[0], 1), dtype=mx.bool_)
        _, states = self.trace.forward_arrays(events[:, None], history, mx.zeros_like(valid), valid)
        return states

