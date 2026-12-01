"""Shared scene views and action-prefix decoding."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import mlx.core as mx
from mlx import nn
from mlx.utils import tree_map

from autospire.history import DecisionRef
from kernels.scene_layout import pack_scene_layout

from .geometry import (
    ACTION_READOUT_SLOTS,
    RELATION_KINDS,
    ActionEdge,
    Relation,
    SceneBatchPlan,
    SceneEdge,
    SceneGeometry,
    ScenePack,
    SceneWork,
    compact_relation_bias_route,
    plan_scene_packs,
    scene_geometry,
    validate_scene_length,
)
from .layers import (
    TransformerStack,
    pad_tokens,
    sinusoidal_positions,
    token_count,
)
from .layers import feed_forward_width as _feed_forward_width
from .numeric_compile import (
    DEFAULT_SCENE_COMPILE_CACHE_ENTRIES,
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
type SceneActivationSelection = tuple["SceneActivationCache", Sequence[DecisionRef | None]]


@dataclass(slots=True)
class _ActivationStorage:
    rows: mx.array
    compiled: bool
    references: int


@dataclass(frozen=True, slots=True)
class _RetainedActivation:
    decision: DecisionRef  # Keep the verified reference alive for identity lookup.
    storage: _ActivationStorage
    start: int
    stop: int


class SceneActivationCache:
    """Keep action-view entries for one frozen policy on the serial device path."""

    def __init__(self, budget_bytes: int) -> None:
        if budget_bytes < 0:
            raise ValueError("scene activation budget must be nonnegative")
        self._budget_bytes = budget_bytes
        self._rows: dict[int, _RetainedActivation] = {}
        self.resident_bytes = 0
        self.peak_bytes = 0
        self._admitted = 0
        self._dropped = 0
        self._used = 0

    def metrics(self) -> dict[str, int]:
        return {"budget_bytes": self._budget_bytes, "resident_bytes": self.resident_bytes, "peak_bytes": self.peak_bytes,
                "admitted": self._admitted, "dropped": self._dropped, "used": self._used}

    def has_any(self, keys: Sequence[DecisionRef | None]) -> bool:
        return any(key is not None and id(key) in self._rows for key in keys)

    def retain(
        self, keys: Sequence[DecisionRef | None], pack: ScenePack, batch: SceneNumericBatch,
        *, compiled: bool, capture: Callable[[], mx.array],
    ) -> mx.array | None:
        if not self._budget_bytes:
            return None
        pending = {id(key): (local, key) for local, index in enumerate(pack.indices)
                   if (key := keys[index]) is not None and id(key) not in self._rows}
        if not pending:
            return None
        # The retained layer entry has the same physical shape and dtype as the
        # input, including compiled padding. All views share one allocation.
        if self.resident_bytes + batch.tokens.nbytes > self._budget_bytes:
            self._dropped += len(pending)
            return None
        rows = capture()
        storage = _ActivationStorage(rows, compiled, len(pending))
        offsets = pack.layout.offsets
        for identity, (local, key) in pending.items():
            self._rows[identity] = _RetainedActivation(key, storage, int(offsets[local]), int(offsets[local + 1]))
        self.resident_bytes += rows.nbytes
        self.peak_bytes = max(self.peak_bytes, self.resident_bytes)
        self._admitted += len(pending)
        return rows

    def rows(self, key: DecisionRef, length: int, *, compiled: bool) -> mx.array | None:
        entry = self._rows.get(id(key))
        if entry is None or entry.storage.compiled != compiled or entry.stop - entry.start != length:
            return None
        self._used += 1
        return entry.storage.rows[entry.start:entry.stop]

    def discard(self, keys: Sequence[DecisionRef]) -> None:
        for key in keys:
            entry = self._rows.pop(id(key), None)
            if entry is not None:
                entry.storage.references -= 1
                if entry.storage.references == 0:
                    self.resident_bytes -= entry.storage.rows.nbytes

    def clear(self) -> None:
        self._rows.clear()
        self.resident_bytes = 0


@dataclass(frozen=True, slots=True)
class PreparedSceneExecution:
    weights: SceneNumericWeights
    batches: tuple[SceneNumericBatch, ...]
    compiled: tuple[bool, ...]
    layer_entries: tuple[mx.array | None, ...] = ()
    reused_keys: tuple[DecisionRef, ...] = ()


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
                 precision: str = "float32", compile_cache_entries: int = DEFAULT_SCENE_COMPILE_CACHE_ENTRIES) -> None:
        super().__init__()
        hidden = _feed_forward_width(width, heads, layers, feed_forward_width)
        if feed_forward_width is None:
            # Three SwiGLU matrices replace two GELU matrices. Match their parameter budget
            # while keeping the hidden width tile-aligned for the aligned model sizes.
            tile = 32 if width % 32 == 0 else 1
            hidden = tile * round(2 * hidden / (3 * tile))
        if precision not in {"float32", "bfloat16"}:
            raise ValueError("scene precision must be float32 or bfloat16")
        if precision == "bfloat16" and (not 8 <= width // heads <= 64 or (width // heads) % 8):
            raise ValueError("packed BF16 attention requires head width in {8,16,...,64}")
        self.width = width
        self.precision = precision
        self.segment_embeddings = mx.random.normal((3, width), scale=1 / math.sqrt(width))
        self.action_queries = mx.random.normal((ACTION_READOUT_SLOTS, width), scale=1 / math.sqrt(width))
        self.relation_weights = mx.random.normal((RELATION_KINDS, heads), scale=0.1)
        self.layers = TransformerStack(width, heads, layers, hidden, causal=False, swiglu=True)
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

    @property
    def supports_activation_reuse(self) -> bool:
        return self.precision == "bfloat16" and len(self.layers.blocks) > 1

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
        self, values: SceneNumericValues, plan: SceneBatchPlan, *, execution: SceneExecution, training: bool,
        compact_relation_bias: bool = False,
    ) -> PreparedSceneExecution:
        weights, tokens = values
        batches: list[SceneNumericBatch] = []
        compiled_packs: list[bool] = []
        bucket = SceneNumericCapacity.training_bucket if training else SceneNumericCapacity.tight
        for rows, pack in zip(tokens, plan.packs, strict=True):
            capacity = SceneNumericCapacity.exact(pack.work)
            compiled = execution == "compiled"
            if compiled:
                padded = bucket(pack.work)
                if pack.oversize_reasons or not padded.supports_metal:
                    self._numeric.record_eager_fallback("capacity")
                    compiled = False
                else:
                    capacity = padded
            bias_route = (pack.bias_route or compact_relation_bias_route(pack.layout)) if compact_relation_bias else None
            batches.append(scene_numeric_batch(rows, pack.layout, capacity, bias_route=bias_route))
            compiled_packs.append(compiled)
        return PreparedSceneExecution(weights, tuple(batches), tuple(compiled_packs))

    def prepare_execution(
        self, inputs: Sequence[SceneForwardInput], plan: SceneBatchPlan, *, validate_plan: bool = True,
        execution: SceneExecution = "compiled", reuse: SceneActivationSelection | None = None,
    ) -> PreparedSceneExecution:
        """Prepare a fixed physical layout before differentiating scene consumers."""
        values = self.execution_values(inputs, plan, validate_plan=validate_plan)
        prepared = self._prepare_execution(values, plan, execution=execution, training=True,
                                           compact_relation_bias=self.compact_relation_bias and execution == "eager")
        if reuse is None or not self.supports_activation_reuse:
            return prepared
        cache, keys = reuse
        self._assert_action_keys(inputs, keys)
        entries: list[mx.array | None] = []
        used: list[DecisionRef] = []
        for pack, batch, compiled in zip(plan.packs, prepared.batches, prepared.compiled, strict=True):
            entry, reused = self._reuse_pack(prepared.weights, batch, compiled, pack, plan, cache, keys)
            entries.append(entry)
            used.extend(reused)
        return PreparedSceneExecution(prepared.weights, prepared.batches, prepared.compiled, tuple(entries), tuple(used))

    def _assert_action_keys(self, inputs: Sequence[SceneForwardInput], keys: Sequence[DecisionRef | None]) -> None:
        assert all(key is None or view.tail is self.action_queries for view, key in zip(inputs, keys, strict=True))

    def _reuse_pack(
        self, weights: SceneNumericWeights, batch: SceneNumericBatch, compiled: bool, pack: ScenePack,
        plan: SceneBatchPlan, cache: SceneActivationCache, keys: Sequence[DecisionRef | None],
    ) -> tuple[mx.array | None, list[DecisionRef]]:
        kept: list[mx.array | None] = []
        misses: list[tuple[int, int, SceneGeometry]] = []
        used: list[DecisionRef] = []
        for index, start, stop in zip(pack.indices, pack.layout.offsets[:-1], pack.layout.offsets[1:], strict=True):
            geometry = plan.geometries[index]
            key = keys[index]
            cached = cache.rows(key, geometry.length, compiled=compiled) if key is not None else None
            kept.append(cached)
            if cached is None:
                misses.append((int(start), int(stop), geometry))
            else:
                assert key is not None
                used.append(key)
        if not used:
            return None, used
        fresh: list[mx.array] = []
        if misses:
            # Build attention only for missing complete segments. The suffix
            # below still runs with the original physical plan and all views.
            layout = pack_scene_layout([(geometry.length, geometry.edges) for _, _, geometry in misses])
            work = SceneWork(layout.token_count, layout.pair_count, len(misses), len(layout.edge_kinds))
            capacity = SceneNumericCapacity.training_bucket(work) if compiled else SceneNumericCapacity.exact(work)
            route = compact_relation_bias_route(layout) if batch.bias_route is not None else None
            tokens = mx.concatenate([batch.tokens[start:stop] for start, stop, _ in misses])
            missing_batch = scene_numeric_batch(tokens, layout, capacity, bias_route=route)
            missing_entry = self._numeric.layer_entry(weights, missing_batch, compiled=compiled)
            fresh = [missing_entry[int(start):int(stop)]
                     for start, stop in zip(layout.offsets[:-1], layout.offsets[1:], strict=True)]
        missing_rows = iter(fresh)
        rows = mx.concatenate([entry if entry is not None else next(missing_rows) for entry in kept])
        return pad_tokens(rows, batch.capacity.tokens), used

    def forward_numeric(self, prepared: PreparedSceneExecution, *, training: bool = True) -> tuple[mx.array, ...]:
        """Execute complete packed capacities using concrete arrays outside MLX transforms."""
        entries = prepared.layer_entries or (None,) * len(prepared.batches)
        return tuple(self._numeric.forward(prepared.weights, batch, compiled=compiled, training=training, layer_entry=entry)
                     for batch, compiled, entry in zip(prepared.batches, prepared.compiled, entries, strict=True))

    def numeric_vjp(
        self, prepared: PreparedSceneExecution, cotangents: Sequence[mx.array],
    ) -> SceneNumericValues:
        """Propagate concrete cotangents and crop padded gradients to the original input rows."""
        total: SceneNumericWeights | None = None
        token_grads: list[mx.array] = []
        entries = prepared.layer_entries or (None,) * len(prepared.batches)
        for batch, compiled, cotangent, entry in zip(prepared.batches, prepared.compiled, cotangents, entries, strict=True):
            weight_grad, token_grad = self._numeric.vjp(prepared.weights, batch, cotangent,
                                                       compiled=compiled, layer_entry=entry)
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
        retain: SceneActivationSelection | None = None,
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
        prepared = self._prepare_execution(self._execution_values(segments, plan), plan, execution=execution, training=False,
                                           compact_relation_bias=compact_bias)
        if retain is not None and self.supports_activation_reuse:
            assert not differentiate
            cache, keys = retain
            self._assert_action_keys(inputs, keys)
            entries = tuple(
                cache.retain(keys, pack, batch, compiled=compiled,
                             capture=lambda: self._numeric.layer_entry(prepared.weights, batch, compiled=compiled))
                for pack, batch, compiled in zip(plan.packs, prepared.batches, prepared.compiled, strict=True)
            )
            prepared = PreparedSceneExecution(prepared.weights, prepared.batches, prepared.compiled, entries)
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
