"""Shared scene views and action-prefix decoding."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_map

from .geometry import (
    ACTION_READOUT_SLOTS,
    RELATION_KINDS,
    ActionEdge,
    Relation,
    SceneBatchPlan,
    SceneEdge,
    SceneGeometry,
    compact_relation_bias_route,
    plan_scene_packs,
    scene_geometry,
    validate_scene_length,
)
from .layers import (
    TransformerStack,
    sinusoidal_positions,
    token_count,
)
from .layers import feed_forward_width as _feed_forward_width
from .numeric_compile import (
    SceneNumericBatch,
    SceneNumericCapacity,
    SceneNumericExecution,
    SceneNumericMetrics,
    SceneNumericWeights,
    scene_numeric_batch,
)


@dataclass(frozen=True, slots=True)
class SceneForwardInput:
    scene: mx.array
    history: mx.array
    tail: mx.array | None = None
    scene_relations: Sequence[SceneEdge] = ()
    action_relations: Sequence[ActionEdge] = ()


type SceneOutput = tuple[mx.array, mx.array]
type SceneExecution = Literal["eager", "compiled"]
type SceneNumericValues = tuple[SceneNumericWeights, tuple[mx.array, ...]]


@dataclass(frozen=True, slots=True)
class PreparedSceneExecution:
    weights: SceneNumericWeights
    batches: tuple[SceneNumericBatch, ...]
    compiled: tuple[bool, ...]


def _read(geometry: SceneGeometry, encoded: mx.array, offset: int) -> SceneOutput:
    start = offset + geometry.history_length
    stop = start + geometry.scene_length
    return encoded[start:stop], encoded[stop:offset + geometry.length]


@dataclass(frozen=True, slots=True)
class _Segment:
    tokens: mx.array
    geometry: SceneGeometry

    @property
    def length(self) -> int:
        return self.geometry.length

    @property
    def edges(self) -> tuple[Relation, ...]:
        return self.geometry.edges

    def read(self, encoded: mx.array, offset: int = 0) -> SceneOutput:
        return _read(self.geometry, encoded, offset)


def _dense_bias(segment: _Segment, weights: mx.array) -> mx.array | None:
    if not segment.edges:
        return None
    length = segment.length
    heads = weights.shape[1]
    offsets = mx.array([source * length + target for source, target, _ in segment.edges], dtype=mx.int32)
    values = weights[mx.array([kind for _, _, kind in segment.edges], dtype=mx.int32)]
    bias = mx.zeros((length * length, heads), dtype=weights.dtype).at[offsets].add(values)
    return bias.reshape(length, length, heads).transpose(2, 0, 1)


class SceneTransformer(nn.Module):
    """Encode scene entities with history and either queries or executed-action tokens."""

    def __init__(self, *, width: int, heads: int, layers: int, feed_forward_width: int | None = None,
                 precision: str = "float32", compile_cache_entries: int = 16) -> None:
        super().__init__()
        hidden = _feed_forward_width(width, heads, layers, feed_forward_width)
        if precision not in {"float32", "bfloat16"}:
            raise ValueError("scene precision must be float32 or bfloat16")
        if precision == "bfloat16" and (not 8 <= width // heads <= 64 or (width // heads) % 8):
            raise ValueError("packed BF16 attention requires head width in {8,16,...,64}")
        self.width = width
        self.precision = precision
        self.segment_embeddings = mx.random.normal((3, width), scale=1 / math.sqrt(width))
        self.action_queries = mx.random.normal((ACTION_READOUT_SLOTS, width), scale=1 / math.sqrt(width))
        self.relation_weights = mx.random.normal((RELATION_KINDS, heads), scale=0.1)
        self.layers = TransformerStack(width, heads, layers, hidden, causal=False)
        self.configure_execution(cache_entries=compile_cache_entries)

    def configure_execution(self, *, cache_entries: int, compact_relation_bias: bool = False) -> None:
        self._numeric = SceneNumericExecution(self.layers.packed_structure(), cache_size=cache_entries)
        self.compact_relation_bias = compact_relation_bias

    @property
    def numeric_metrics(self) -> SceneNumericMetrics:
        return self._numeric.metrics

    @property
    def action_slot_count(self) -> int:
        return self.action_queries.shape[0]

    def validate_action_layout(self, scene_count: int, history: mx.array) -> None:
        history_count = token_count(history, self.width, "history", allows_empty=True)
        validate_scene_length(history_count + scene_count + self.action_slot_count)

    def __call__(self, scene: mx.array, history: mx.array, action: mx.array | None = None,
                 scene_relations: Sequence[SceneEdge] = (),
                 action_relations: Sequence[ActionEdge] = ()) -> mx.array:
        view = SceneForwardInput(scene, history, action, scene_relations, action_relations)
        return self.forward([view])[0][0]

    def action_view(
        self, scene: mx.array, history: mx.array, scene_relations: Sequence[SceneEdge] = ()
    ) -> SceneForwardInput:
        return SceneForwardInput(scene, history, self.action_queries, scene_relations)

    def action_readout(
        self, scene: mx.array, history: mx.array, scene_relations: Sequence[SceneEdge] = ()
    ) -> SceneOutput:
        return self.forward([self.action_view(scene, history, scene_relations)])[0]

    def _assemble(
        self, view: SceneForwardInput, geometry: SceneGeometry | None = None, *, validate_plan: bool = True,
    ) -> _Segment:
        if geometry is None or validate_plan:
            scene = token_count(view.scene, self.width, "scene")
            history = token_count(view.history, self.width, "history", allows_empty=True)
            tail = 0 if view.tail is None else token_count(view.tail, self.width, "action")
            if geometry is None:
                geometry = scene_geometry(history, scene, tail, view.scene_relations, view.action_relations)
            elif ((history, scene, tail) != (geometry.history_length, geometry.scene_length, geometry.tail_length)
                  or view.scene_relations or view.action_relations):
                raise ValueError("planned scene inputs must match precomputed geometry and use its relations")
        dtype = mx.bfloat16 if self.precision == "bfloat16" else view.scene.dtype
        embeddings = self.segment_embeddings.astype(dtype)
        tokens = [view.history.astype(dtype) + embeddings[0], view.scene.astype(dtype) + embeddings[1]]
        if view.tail is not None:
            tokens.append(view.tail.astype(dtype) + embeddings[2])
        return _Segment(mx.concatenate(tokens, axis=0), geometry)

    def _forward_dense(self, segments: list[_Segment]) -> list[SceneOutput]:
        by_length: defaultdict[int, list[int]] = defaultdict(list)
        ordered: dict[int, SceneOutput] = {}
        for i, segment in enumerate(segments):
            by_length[segment.length].append(i)
        for length, group in by_length.items():
            tokens = mx.stack([segments[i].tokens for i in group])
            biases = [_dense_bias(segments[i], self.relation_weights) for i in group]
            relation_bias = None
            if any(bias is not None for bias in biases):
                zero = mx.zeros((self.relation_weights.shape[1], length, length), dtype=mx.float32)
                relation_bias = mx.stack([zero if bias is None else bias for bias in biases])
            encoded = self.layers(tokens, relation_bias=relation_bias)
            for row, i in enumerate(group):
                ordered[i] = segments[i].read(encoded[row])
        return [ordered[i] for i in range(len(segments))]

    def _execution_values(self, segments: Sequence[_Segment], plan: SceneBatchPlan) -> SceneNumericValues:
        projections = [block.fused_projection(mx.bfloat16) for block in self.layers.blocks]
        weights: SceneNumericWeights = self.layers.packed_parameters(projections), self.relation_weights
        tokens = tuple(mx.concatenate([segments[index].tokens for index in pack.indices]) for pack in plan.packs)
        return weights, tokens

    def _planned_segments(
        self, inputs: Sequence[SceneForwardInput], plan: SceneBatchPlan, *, validate_plan: bool,
    ) -> list[_Segment]:
        if validate_plan and len(inputs) != len(plan.geometries):
            raise ValueError("scene plan must have one geometry for each input view")
        return [self._assemble(view, geometry, validate_plan=validate_plan)
                for view, geometry in zip(inputs, plan.geometries, strict=True)]

    def execution_values(
        self, inputs: Sequence[SceneForwardInput], plan: SceneBatchPlan, *, validate_plan: bool = True,
    ) -> SceneNumericValues:
        """Project current weights and assemble real tokens for an upstream VJP."""
        if self.precision != "bfloat16":
            raise ValueError("packed scene execution requires bfloat16 precision")
        return self._execution_values(self._planned_segments(inputs, plan, validate_plan=validate_plan), plan)

    def _prepare_execution(
        self, values: SceneNumericValues, plan: SceneBatchPlan, *, execution: SceneExecution,
        compact_relation_bias: bool = False,
    ) -> PreparedSceneExecution:
        weights, tokens = values
        batches: list[SceneNumericBatch] = []
        compiled_packs: list[bool] = []
        for rows, pack in zip(tokens, plan.packs, strict=True):
            capacity = SceneNumericCapacity.exact(pack.work)
            compiled = execution == "compiled"
            if compiled:
                tight = SceneNumericCapacity.tight(pack.work)
                if pack.oversize_reasons or not tight.supports_metal:
                    self._numeric.record_eager_fallback("capacity")
                    compiled = False
                else:
                    capacity = tight
            bias_route = (pack.bias_route or compact_relation_bias_route(pack.layout)) if compact_relation_bias else None
            batches.append(scene_numeric_batch(rows, pack.layout, capacity, bias_route=bias_route))
            compiled_packs.append(compiled)
        return PreparedSceneExecution(weights, tuple(batches), tuple(compiled_packs))

    def prepare_execution(
        self, inputs: Sequence[SceneForwardInput], plan: SceneBatchPlan, *, validate_plan: bool = True,
    ) -> PreparedSceneExecution:
        """Prepare a fixed physical layout before differentiating scene consumers."""
        values = self.execution_values(inputs, plan, validate_plan=validate_plan)
        return self._prepare_execution(values, plan, execution="compiled")

    def forward_numeric(self, prepared: PreparedSceneExecution, *, training: bool = True) -> tuple[mx.array, ...]:
        """Execute complete packed capacities using concrete arrays outside MLX transforms."""
        return tuple(self._numeric.forward(prepared.weights, batch, compiled=compiled, training=training)
                     for batch, compiled in zip(prepared.batches, prepared.compiled, strict=True))

    def numeric_vjp(
        self, prepared: PreparedSceneExecution, cotangents: Sequence[mx.array],
    ) -> SceneNumericValues:
        """Propagate concrete cotangents and crop padded gradients to the original input rows."""
        total: SceneNumericWeights | None = None
        token_grads: list[mx.array] = []
        for batch, compiled, cotangent in zip(prepared.batches, prepared.compiled, cotangents, strict=True):
            weight_grad, token_grad = self._numeric.vjp(prepared.weights, batch, cotangent, compiled=compiled)
            total = weight_grad if total is None else tree_map(lambda old, new: old + new, total, weight_grad)
            token_grads.append(token_grad[:batch.effective.tokens])
        if total is None:
            total = tree_map(mx.zeros_like, prepared.weights)
        return total, tuple(token_grads)

    @staticmethod
    def read_numeric_outputs(plan: SceneBatchPlan, encoded: Sequence[mx.array]) -> list[SceneOutput]:
        """Read real entity and tail rows in original logical order."""
        return [_read(plan.geometries[index], rows, int(offset))
                for pack, rows in zip(plan.packs, encoded, strict=True)
                for index, offset in zip(pack.indices, pack.layout.offsets[:-1], strict=True)]

    def forward(
        self, inputs: Sequence[SceneForwardInput], *, plan: SceneBatchPlan | None = None,
        execution: SceneExecution = "eager", differentiate: bool = False, validate_plan: bool = True,
    ) -> list[SceneOutput]:
        """Encode each view in original order, using the plan's relations when supplied."""
        if execution not in ("eager", "compiled"):
            raise ValueError("scene execution must be eager or compiled")
        compact_bias = self.compact_relation_bias and differentiate and execution == "eager" and self.precision == "bfloat16"
        if plan is None:
            segments = [self._assemble(view) for view in inputs]
            plan = plan_scene_packs([segment.geometry for segment in segments], compact_relation_bias=compact_bias)
        else:
            segments = self._planned_segments(inputs, plan, validate_plan=validate_plan)
        if not segments:
            return []
        if self.precision == "float32":
            if execution == "compiled":
                self._numeric.record_eager_fallback("precision", len(plan.packs))
            return [output for pack in plan.packs
                    for output in self._forward_dense(segments[pack.indices.start:pack.indices.stop])]
        if execution == "compiled" and differentiate:
            self._numeric.record_eager_fallback("training_requires_adjoint", len(plan.packs))
            execution = "eager"
        prepared = self._prepare_execution(self._execution_values(segments, plan), plan, execution=execution,
                                           compact_relation_bias=compact_bias)
        return self.read_numeric_outputs(plan, self.forward_numeric(prepared, training=False))


class ActionDecoderTransformer(nn.Module):
    """Contextualize an action prefix using causal self and scene cross attention."""

    def __init__(self, *, width: int, heads: int, layers: int, feed_forward_width: int | None = None) -> None:
        super().__init__()
        hidden = _feed_forward_width(width, heads, layers, feed_forward_width)
        self.width = width
        self.layers = TransformerStack(width, heads, layers, hidden, causal=True, attends_to_memory=True)

    def __call__(self, prefix: mx.array, scene: mx.array) -> mx.array:
        count = token_count(prefix, self.width, "prefix")
        token_count(scene, self.width, "scene")
        positions = sinusoidal_positions(count, self.width, prefix.dtype)
        return self.layers((prefix + positions)[None, :], memory=scene[None, :])[0]
