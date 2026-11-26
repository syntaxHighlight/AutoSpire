"""Fixed-capacity scene execution with dynamic parameters and layout arrays."""

from __future__ import annotations

from collections import Counter, OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from threading import Lock
from typing import cast

import mlx.core as mx
import numpy as np

from kernels.scene_layout import SceneLayout

from .geometry import CompactRelationBiasRoute, SceneWork
from .layers import (
    PackedStackParameters,
    PackedStackStructure,
    packed_stack,
    pad_tokens,
)

_INT32_MAX = int(np.iinfo(np.int32).max)

type SceneNumericWeights = tuple[PackedStackParameters, mx.array]
type SceneNumericLayout = tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]
type _BiasRoute = tuple[mx.array, mx.array, int]
type _Forward = Callable[[SceneNumericWeights, mx.array, SceneNumericLayout], mx.array]
type _Adjoint = Callable[
    [SceneNumericWeights, mx.array, SceneNumericLayout, mx.array],
    tuple[mx.array, tuple[SceneNumericWeights, mx.array]],
]
type _Signature = tuple[tuple[int, ...], mx.Dtype]


@dataclass(frozen=True, slots=True)
class SceneNumericCapacity:
    tokens: int
    pairs: int
    segments: int
    edges: int

    @classmethod
    def exact(cls, work: SceneWork) -> SceneNumericCapacity:
        return cls(work.tokens, work.pairs, work.segments, work.edges)

    @classmethod
    def tight(cls, work: SceneWork) -> SceneNumericCapacity:
        tokens = ((work.tokens + 127) // 128) * 128
        pairs = ((work.pairs + 8_191) // 8_192) * 8_192
        edges = ((work.edges + 31) // 32) * 32
        return cls(tokens, pairs, work.segments, edges)

    @property
    def work(self) -> SceneWork:
        return SceneWork(self.tokens, self.pairs, self.segments, self.edges)

    @property
    def supports_metal(self) -> bool:
        return (self.tokens <= _INT32_MAX and self.pairs <= _INT32_MAX
                and (self.tokens + 31) // 32 + self.segments <= _INT32_MAX // 128
                and self.edges <= _INT32_MAX // 32)


@dataclass(frozen=True, slots=True)
class SceneNumericBatch:
    tokens: mx.array
    layout: SceneNumericLayout
    capacity: SceneNumericCapacity
    effective: SceneWork
    bias_route: _BiasRoute | None = None


def scene_numeric_batch(
    tokens: mx.array, layout: SceneLayout, capacity: SceneNumericCapacity,
    *, bias_route: CompactRelationBiasRoute | None = None,
) -> SceneNumericBatch:
    """Upload route arrays and pad only to the selected physical capacity."""
    effective = SceneWork(layout.token_count, layout.pair_count, len(layout.offsets) - 1, len(layout.edge_kinds))
    edge_padding = capacity.edges - effective.edges
    if (tokens.shape[0] != effective.tokens or capacity.tokens < effective.tokens
            or capacity.pairs < effective.pairs or capacity.segments != effective.segments or edge_padding < 0):
        raise ValueError("scene numeric capacity must contain the complete packed layout")
    if bias_route is not None and capacity.work != effective:
        raise ValueError("compact Scene relation bias requires exact packed capacity")
    positions = layout.edge_positions
    segments = layout.edge_segments
    kinds = layout.edge_kinds
    if edge_padding:
        positions = np.pad(positions, (0, edge_padding))
        segments = np.pad(segments, (0, edge_padding))
        kinds = np.pad(kinds, (0, edge_padding))
        valid = mx.arange(capacity.edges, dtype=mx.int32) < effective.edges
    else:
        valid = mx.ones((capacity.edges,), dtype=mx.bool_)
    arrays = (mx.array(layout.offsets), mx.array(layout.bias_offsets),
              mx.array(positions), mx.array(segments), mx.array(kinds), valid)
    route = None
    if bias_route is not None:
        route = (mx.array(bias_route.pair_rows), mx.array(bias_route.edge_rows), bias_route.row_count)
    return SceneNumericBatch(pad_tokens(tokens, capacity.tokens), arrays, capacity, effective, route)


def _token_mask(tokens: mx.array, layout: SceneNumericLayout) -> mx.array:
    return mx.arange(tokens.shape[0], dtype=mx.int32)[:, None] < layout[0][-1]


def _forward(
    weights: SceneNumericWeights, tokens: mx.array, layout: SceneNumericLayout,
    capacity: SceneNumericCapacity, structure: PackedStackStructure, *, masked: bool,
    bias_route: _BiasRoute | None = None,
) -> mx.array:
    from kernels.mlx_scene_attention import compact_relation_bias, tiled_attention

    stack, relation_weights = weights
    token_starts, pair_starts, positions, segments, kinds, valid = layout
    values = relation_weights[kinds]
    pair_rows, edge_rows, bias_rows = (None, positions, capacity.pairs) if bias_route is None else bias_route
    if masked:
        active = _token_mask(tokens, layout)
        tokens = mx.where(active, tokens, 0)
        bias = compact_relation_bias(values, positions, valid, pair_capacity=capacity.pairs, dtype=mx.float32)
    else:
        bias = mx.zeros((bias_rows, structure.heads), dtype=mx.float32)
        if capacity.edges:
            bias = bias.at[edge_rows].add(values)
    edges = values, positions, segments, valid

    def attention(q: mx.array, k: mx.array, v: mx.array) -> mx.array:
        return tiled_attention(q, k, v, token_starts, bias, pair_starts, edges=edges, pair_rows=pair_rows)

    encoded = packed_stack(tokens, attention, stack, structure)
    return mx.where(active, encoded, 0) if masked else encoded


@dataclass(frozen=True, slots=True)
class SceneNumericMetrics:
    entries: int
    evictions: int
    forward_calls: int
    forward_traces: int
    training_forward_calls: int
    adjoint_calls: int
    adjoint_traces: int
    effective: SceneWork
    allocated: SceneWork
    eager_fallbacks: tuple[tuple[str, int], ...]


@dataclass(frozen=True, slots=True)
class _CompileKey:
    capacity: SceneNumericCapacity
    arguments: tuple[_Signature, ...]


def _compile_key(weights: SceneNumericWeights, batch: SceneNumericBatch) -> _CompileKey:
    (layers, final_norm), relations = weights
    arrays = [batch.tokens, *batch.layout, relations, *final_norm]
    for qkv, self_norm, attention_out, feed_forward_norm, feed_forward_in, feed_forward_out in layers:
        arrays.extend((qkv, *self_norm, attention_out, *feed_forward_norm, *feed_forward_in, *feed_forward_out))
    # Cotangents are always converted to FP32 with the same shape as tokens.
    return _CompileKey(batch.capacity, tuple((array.shape, array.dtype) for array in arrays))


@dataclass(frozen=True, slots=True)
class _CallableEntry:
    forward: _Forward
    adjoint: _Adjoint


class SceneNumericExecution:
    """Bound callable retention and count traces inside the functions MLX traces."""

    def __init__(self, structure: PackedStackStructure, *, cache_size: int = 16) -> None:
        if cache_size <= 0:
            raise ValueError("scene compile cache size must be positive")
        self._structure = structure
        self._cache_size = cache_size
        self._entries: OrderedDict[_CompileKey, _CallableEntry] = OrderedDict()
        self._counts: Counter[str] = Counter()
        self._fallbacks: Counter[str] = Counter()
        self._effective = SceneWork()
        self._allocated = SceneWork()
        self._lock = Lock()

    @property
    def metrics(self) -> SceneNumericMetrics:
        with self._lock:
            return SceneNumericMetrics(
                len(self._entries), self._counts["evictions"], self._counts["forward_calls"],
                self._counts["forward_traces"], self._counts["training_forward_calls"],
                self._counts["adjoint_calls"], self._counts["adjoint_traces"], self._effective,
                self._allocated, tuple(sorted(self._fallbacks.items())),
            )

    def record_eager_fallback(self, reason: str, packs: int = 1) -> None:
        with self._lock:
            self._fallbacks[reason] += packs

    def _entry(self, key: _CompileKey) -> _CallableEntry:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                entry = _make_entry(key.capacity, self._structure, self._counts, self._lock)
                self._entries[key] = entry
                if len(self._entries) > self._cache_size:
                    self._entries.popitem(last=False)
                    self._counts["evictions"] += 1
            else:
                self._entries.move_to_end(key)
            return entry

    def forward(
        self, weights: SceneNumericWeights, batch: SceneNumericBatch, *, compiled: bool = False,
        training: bool = False,
    ) -> mx.array:
        if not compiled:
            return _forward(weights, batch.tokens, batch.layout, batch.capacity, self._structure,
                            masked=batch.capacity.work != batch.effective, bias_route=batch.bias_route)
        entry = self._entry(_compile_key(weights, batch))
        with self._lock:
            self._effective += batch.effective
            self._allocated += batch.capacity.work
            self._counts["forward_calls"] += 1
            self._counts["training_forward_calls"] += int(training)
        return entry.forward(weights, batch.tokens, batch.layout)

    def vjp(
        self, weights: SceneNumericWeights, batch: SceneNumericBatch, cotangent: mx.array, *, compiled: bool = True,
    ) -> tuple[SceneNumericWeights, mx.array]:
        """Apply the persistent adjoint to concrete arrays outside a forward transform."""
        if cotangent.shape != batch.tokens.shape:
            raise ValueError("scene cotangent must match the packed token capacity")
        if not compiled:
            masked = batch.capacity.work != batch.effective

            def objective(parameters: SceneNumericWeights, tokens: mx.array) -> mx.array:
                output = _forward(parameters, tokens, batch.layout, batch.capacity, self._structure,
                                  masked=masked, bias_route=batch.bias_route)
                target = cotangent.astype(mx.float32)
                if masked:
                    target = mx.where(_token_mask(tokens, batch.layout), target, 0.0)
                return mx.sum(output.astype(mx.float32) * target)

            _, gradients = mx.value_and_grad(objective, argnums=(0, 1))(weights, batch.tokens)
            return gradients
        entry = self._entry(_compile_key(weights, batch))
        _, gradients = entry.adjoint(weights, batch.tokens, batch.layout, cotangent.astype(mx.float32))
        return gradients


def _make_entry(
    capacity: SceneNumericCapacity, structure: PackedStackStructure, counts: Counter[str], lock: Lock,
) -> _CallableEntry:
    def eager(weights: SceneNumericWeights, tokens: mx.array, layout: SceneNumericLayout) -> mx.array:
        return _forward(weights, tokens, layout, capacity, structure, masked=True)

    def traced(weights: SceneNumericWeights, tokens: mx.array, layout: SceneNumericLayout) -> mx.array:
        with lock:
            counts["forward_traces"] += 1
        return eager(weights, tokens, layout)

    def contraction(
        weights: SceneNumericWeights, tokens: mx.array, layout: SceneNumericLayout, cotangent: mx.array,
    ) -> mx.array:
        with lock:
            counts["adjoint_traces"] += 1
        output = eager(weights, tokens, layout).astype(mx.float32)
        active_cotangent = mx.where(_token_mask(tokens, layout), cotangent, 0.0)
        return mx.sum(output * active_cotangent)

    compiled_adjoint = cast(_Adjoint, mx.compile(mx.value_and_grad(contraction, argnums=(0, 1))))

    def adjoint(
        weights: SceneNumericWeights, tokens: mx.array, layout: SceneNumericLayout, cotangent: mx.array,
    ) -> tuple[mx.array, tuple[SceneNumericWeights, mx.array]]:
        with lock:
            counts["adjoint_calls"] += 1
        return compiled_adjoint(weights, tokens, layout, cotangent)

    return _CallableEntry(mx.compile(traced), adjoint)
