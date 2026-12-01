"""Pool settled action/difference records and encode their causal history."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate
from typing import TypedDict, cast

import mlx.core as mx
from mlx import nn

from kernels.mlx_affine_scan import affine_scan

from .layers import (
    AttentionCache,
    PolicyAttention,
    TransformerStack,
    pad_tokens,
    policy_linear,
    sinusoidal_positions,
    token_count,
)
from .layers import (
    feed_forward_width as _feed_forward_width,
)

_QUERY_BUDGET = 32
_POOLING_ROW_BUDGET = 4_096


class _GRULayerParameters(TypedDict):
    Wx: mx.array
    Wh: mx.array
    b: mx.array
    bhn: mx.array


class _GRUParameters(TypedDict):
    layers: list[_GRULayerParameters]


class _ReadoutParameters(TypedDict):
    weight: mx.array
    bias: mx.array


class _RecurrentReadoutParameters(TypedDict):
    gru: _GRUParameters
    readout: _ReadoutParameters


def _gru_sequence(
    sequence: mx.array, layers: Sequence[_GRULayerParameters], initial_states: Sequence[mx.array] | None = None,
) -> tuple[mx.array, tuple[mx.array, ...]]:
    episodes, steps, width = sequence.shape
    dtype = sequence.dtype
    states: list[mx.array] = []
    for index, layer in enumerate(layers):
        x = mx.addmm(
            layer["b"].astype(dtype), sequence.reshape(episodes * steps, width), layer["Wx"].astype(dtype).T,
        ).reshape(episodes, steps, 3 * width).astype(mx.float32)
        recurrent_weight = layer["Wh"].astype(dtype).T
        state = mx.zeros((episodes, width), dtype=mx.float32) if initial_states is None else initial_states[index]
        prefix: list[mx.array] = []
        for position in range(steps):
            inputs = x[:, position, :]
            recurrent = (state.astype(dtype) @ recurrent_weight).astype(mx.float32)
            gates = mx.sigmoid(inputs[:, :2 * width] + recurrent[:, :2 * width])
            reset, update = mx.split(gates, 2, axis=-1)
            candidate = mx.tanh(inputs[:, 2 * width:] + reset * (recurrent[:, 2 * width:] + layer["bhn"]))
            state = (1 - update) * candidate + update * state
            prefix.append(state)
        sequence = mx.stack(prefix, axis=1).astype(dtype)
        states.append(state)
    return sequence, tuple(states)


def _recurrent_readout_contraction(
    vectors: mx.array, parameters: _RecurrentReadoutParameters, cotangents: mx.array, active: mx.array,
) -> mx.array:
    sequence, _ = _gru_sequence(vectors, parameters["gru"]["layers"])
    readout = parameters["readout"]
    weight, bias = readout["weight"], readout["bias"]
    if weight.dtype != sequence.dtype:
        weight, bias = weight.astype(sequence.dtype), bias.astype(sequence.dtype)
    projected = mx.addmm(bias, sequence, weight.T).astype(mx.float32)
    projected = mx.where(active[..., None], projected, 0.0)
    return mx.sum(mx.sum(projected * cotangents.reshape(projected.shape), axis=(1, 2)))


type _RecurrentReadoutAdjoint = Callable[
    [mx.array, _RecurrentReadoutParameters, mx.array, mx.array],
    tuple[mx.array, tuple[mx.array, _RecurrentReadoutParameters]],
]


@lru_cache(maxsize=16)
def _compiled_recurrent_readout_adjoint(
    _shape_key: tuple[tuple[int, ...], mx.Dtype, int, int],
) -> _RecurrentReadoutAdjoint:
    # Bound the number of compiled callables for different unrolled cohort shapes.
    return mx.compile(mx.value_and_grad(_recurrent_readout_contraction, argnums=(0, 1)))


class HistoryGRU(nn.Module):
    """Project in the compute dtype and keep recurrent states and gates FP32."""

    def __init__(self, width: int, layers: int) -> None:
        super().__init__()
        self.layers = [nn.GRU(width, width, bias=True) for _ in range(layers)]

    def __call__(
        self, sequence: mx.array, initial_states: Sequence[mx.array] | None = None
    ) -> tuple[mx.array, tuple[mx.array, ...]]:
        return _gru_sequence(sequence, self._layer_parameters(), initial_states)

    def _layer_parameters(self) -> list[_GRULayerParameters]:
        # All layers are constructed with bias=True, including the candidate bias.
        return [
            {"Wx": layer.Wx, "Wh": layer.Wh, "b": cast(mx.array, layer.b), "bhn": cast(mx.array, layer.bhn)}
            for layer in self.layers
        ]


class HistoryMinGRU(nn.Module):
    """Use projected affine transitions with an FP32 carry per layer."""

    def __init__(self, width: int, layers: int) -> None:
        super().__init__()
        self.layers = [nn.Linear(width, 2 * width) for _ in range(layers)]

    @staticmethod
    def _project(layer: nn.Linear, inputs: mx.array) -> tuple[mx.array, mx.array]:
        gate, candidate = mx.split(policy_linear(layer, inputs.astype(mx.float32)), 2, axis=-1)
        return gate, candidate

    def __call__(
        self, sequence: mx.array, initial_states: Sequence[mx.array] | None = None,
    ) -> tuple[mx.array, tuple[mx.array, ...]]:
        episodes, steps, width = sequence.shape
        dtype = sequence.dtype
        # Packed rows have no resets. Causal outputs from right padding are
        # discarded by the caller, so padding cannot affect a retained prefix.
        reset = mx.zeros((episodes, steps), dtype=mx.bool_)
        valid = mx.ones((episodes, steps), dtype=mx.bool_)
        states: list[mx.array] = []
        for index, layer in enumerate(self.layers):
            gate, candidate = self._project(layer, sequence)
            initial = (
                mx.zeros((episodes, width), dtype=mx.float32) if initial_states is None else initial_states[index]
            )
            hidden = affine_scan(gate, candidate, initial, reset, valid)
            states.append(hidden[:, -1])
            sequence = hidden
        return sequence.astype(dtype), tuple(states)

    def advance(
        self, sequence: mx.array, initial_states: Sequence[mx.array] | None = None,
    ) -> tuple[mx.array, ...]:
        episodes, steps, width = sequence.shape
        states = (
            [mx.zeros((episodes, width), dtype=mx.float32) for _ in self.layers]
            if initial_states is None else list(initial_states)
        )
        # Online requests usually have one new step. A catch-up applies the
        # same per-step transitions with the cached layer states as its carry.
        for position in range(steps):
            inputs = sequence[:, position]
            for index, layer in enumerate(self.layers):
                gate, candidate = self._project(layer, inputs)
                positive = mx.where(candidate >= 0.0, candidate + 0.5, mx.sigmoid(candidate))
                states[index] = mx.sigmoid(gate) * positive + mx.sigmoid(-gate) * states[index]
                inputs = states[index]
        return tuple(states)


@dataclass(frozen=True, slots=True)
class CausalCache:
    count: int
    latest: mx.array
    attention: tuple[AttentionCache, ...] | None = None
    recurrent: tuple[mx.array, ...] | None = None

    @property
    def bytes(self) -> int:
        if self.attention is not None:
            return self.latest.nbytes + sum(layer.bytes for layer in self.attention)
        return self.latest.nbytes + sum(layer.nbytes for layer in self.recurrent or ())


@dataclass(frozen=True, slots=True)
class RecurrentPrefix:
    cache: CausalCache | None
    steps: Sequence[mx.array]


@dataclass(frozen=True, slots=True)
class HistoryPoolingMetrics:
    groups: int
    records: int
    padded_records: int
    projected_records: int
    max_bucket_length: int
    batch_widths: tuple[int, ...]
    projection_batches: int


type PoolingGroup = tuple[list[int], int]


def _pooling_groups(lengths: Sequence[int], dtype: mx.Dtype, strategy: str) -> list[PoolingGroup]:
    if strategy not in {"baseline", "bucketed"}:
        raise ValueError("history pooling strategy must be baseline or bucketed")
    if not lengths:
        return []
    if strategy == "baseline":
        longest = max(lengths)
        if dtype != mx.bfloat16 or all(length == longest for length in lengths):
            return [(list(range(len(lengths))), longest)]
        by_length: defaultdict[int, list[int]] = defaultdict(list)
        for index, length in enumerate(lengths):
            by_length[length].append(index)
        return [(by_length[length], length) for length in sorted(by_length)]

    by_band: defaultdict[int, list[int]] = defaultdict(list)
    for index, length in enumerate(lengths):
        by_band[(length - 1).bit_length()].append(index)
    groups: list[PoolingGroup] = []
    for band in sorted(by_band):
        indices: list[int] = []
        longest = 0
        for index in by_band[band]:
            length = lengths[index]
            if indices and max(longest, length) * (len(indices) + 1) > _POOLING_ROW_BUDGET:
                groups.append((indices, longest))
                indices = []
                longest = 0
            indices.append(index)
            longest = max(longest, length)
        groups.append((indices, longest))
    return groups


def _pooling_mask(counts: Sequence[int], length: int, dtype: mx.Dtype) -> mx.array | None:
    if all(count == length for count in counts):
        return None
    hidden = mx.arange(length)[None, :] >= mx.array(counts)[:, None]
    return (hidden.astype(dtype) * mx.finfo(dtype).min)[:, None, None, :]


class HistoryTransformer(nn.Module):
    """Pool each settled step to one token and read only the requested causal prefix."""

    def __init__(self, *, width: int, heads: int, layers: int, slots: int,
                 feed_forward_width: int | None = None, architecture: str = "transformer") -> None:
        super().__init__()
        hidden = _feed_forward_width(width, heads, layers, feed_forward_width)
        if slots <= 0:
            raise ValueError("history slots must be positive")
        if architecture not in {"transformer", "gru", "mingru"}:
            raise ValueError("history architecture must be transformer, gru, or mingru")
        self.width = width
        self.slots = slots
        self.pooling_queries = mx.random.normal((slots, width), scale=1 / math.sqrt(width))
        self.pooling_attention = PolicyAttention(width, heads)
        self.pool_in = nn.Linear(slots * width, hidden)
        self.pool_out = nn.Linear(hidden, width)
        self.temporal = (
            TransformerStack(width, heads, layers, hidden, causal=True)
            if architecture == "transformer" else None
        )
        self.gru = HistoryGRU(width, layers) if architecture == "gru" else None
        self.mingru = HistoryMinGRU(width, layers) if architecture == "mingru" else None
        self.readout = nn.Linear(width, slots * width)

    @property
    def recurrent(self) -> HistoryGRU | HistoryMinGRU | None:
        return self.gru if self.gru is not None else self.mingru

    def encode_step(self, records: mx.array) -> mx.array:
        return self.encode_steps((records,))[0]

    def encode_steps(self, steps: Sequence[mx.array], strategy: str = "baseline") -> mx.array:
        lengths = [token_count(step, self.width, f"steps[{i}]") for i, step in enumerate(steps)]
        if not steps:
            return mx.zeros((0, self.width))
        dtype = steps[0].dtype
        if any(step.dtype != dtype for step in steps):
            raise ValueError("history records in a batch must share a dtype")
        groups = _pooling_groups(lengths, dtype, strategy)
        flat_projection = self._uses_flat_projection(len(steps), dtype, strategy)
        if flat_projection:
            outputs = self._pool_projected(steps, lengths, groups)
        else:
            outputs = [
                self.encode_padded_steps(
                    mx.stack([pad_tokens(steps[i], length) for i in indices]),
                    [lengths[i] for i in indices],
                )
                for indices, length in groups
            ]
        if len(outputs) == 1:
            ordered = outputs[0]
        else:
            positions = [0] * len(steps)
            for position, index in enumerate(i for indices, _ in groups for i in indices):
                positions[index] = position
            ordered = mx.concatenate(outputs)[mx.array(positions, dtype=mx.int32)]
        return self._read_pooled(ordered) if flat_projection else ordered

    def encode_padded_steps(self, steps: mx.array, lengths: Sequence[int] | None = None) -> mx.array:
        """Pool already batched records, with optional valid lengths before right padding."""
        mask = None if lengths is None else _pooling_mask(lengths, steps.shape[1], steps.dtype)
        return self._read_pooled(self._pool(steps, mask))

    @staticmethod
    def _uses_flat_projection(count: int, dtype: mx.Dtype, strategy: str) -> bool:
        return strategy == "bucketed" and dtype == mx.bfloat16 and count > 1

    def pooling_metrics(self, lengths: Sequence[int], dtype: mx.Dtype, strategy: str) -> HistoryPoolingMetrics:
        if any(length <= 0 for length in lengths):
            raise ValueError("history pooling lengths must be positive")
        groups = _pooling_groups(lengths, dtype, strategy)
        records = sum(lengths)
        padded = sum(len(indices) * length for indices, length in groups)
        flat = self._uses_flat_projection(len(lengths), dtype, strategy)
        return HistoryPoolingMetrics(
            len(groups), records, padded, records if flat else padded,
            max((length for _, length in groups), default=0),
            tuple(len(indices) for indices, _ in groups), 1 if flat else len(groups),
        )

    def _pool(self, tokens: mx.array, mask: mx.array | None) -> mx.array:
        queries = mx.broadcast_to(
            self.pooling_queries.astype(tokens.dtype)[None], (tokens.shape[0], self.slots, self.width)
        )
        return queries + self.pooling_attention.compute(queries, tokens, tokens, mask=mask)

    def _pool_projected(
        self, steps: Sequence[mx.array], lengths: Sequence[int], groups: Sequence[PoolingGroup]
    ) -> list[mx.array]:
        tokens = mx.concatenate(steps)
        queries = self.pooling_queries.astype(tokens.dtype)[None]
        attention = self.pooling_attention
        q = policy_linear(attention.query_proj, queries)
        k = policy_linear(attention.key_proj, tokens)
        v = policy_linear(attention.value_proj, tokens)
        starts = tuple(accumulate(lengths, initial=0))
        outputs: list[mx.array] = []
        for indices, length in groups:
            # Masked columns may gather any input row. Project only actual
            # records and reuse row 0 as the padding route.
            routes = mx.array([
                list(range(starts[i], starts[i + 1])) + [0] * (length - lengths[i]) for i in indices
            ], dtype=mx.int32)
            mask = _pooling_mask([lengths[i] for i in indices], length, tokens.dtype)
            outputs.append(queries + attention.compute_projected(q, k[routes], v[routes], mask=mask))
        return outputs

    def _read_pooled(self, pooled: mx.array) -> mx.array:
        return policy_linear(self.pool_out, nn.gelu(policy_linear(
            self.pool_in, pooled.reshape(pooled.shape[0], self.slots * self.width)
        )))

    def _encode_prefix_batch(self, steps: mx.array) -> mx.array:
        recurrent = self.recurrent
        if recurrent is not None:
            return recurrent(steps)[0]
        assert self.temporal is not None
        return self.temporal(steps + sinusoidal_positions(steps.shape[1], self.width, steps.dtype))

    def empty_history(self, dtype: mx.Dtype) -> mx.array:
        return mx.zeros((self.slots, self.width), dtype=dtype)

    def read(self, step_vectors: mx.array) -> mx.array:
        length = token_count(step_vectors, self.width, "step_vectors", allows_empty=True)
        if length == 0:
            return self.empty_history(step_vectors.dtype)
        recurrent = self.recurrent
        if recurrent is not None:
            _, states = recurrent(step_vectors[None])
            latest = states[-1].astype(step_vectors.dtype)
        else:
            latest = self._encode_prefix_batch(step_vectors[None])[0, -1]
        return policy_linear(self.readout, latest).reshape(self.slots, self.width)

    def read_all(self, step_vectors: mx.array) -> mx.array:
        return self.read_packed((step_vectors,))[0]

    def read_prefix_batch(self, batch: mx.array) -> mx.array:
        """Read the causal prefix ending at each position of a nonempty packed batch."""
        episodes, steps, _ = batch.shape
        encoded = policy_linear(self.readout, self._encode_prefix_batch(batch))
        return encoded.reshape(episodes, steps, self.slots, self.width)

    def recurrent_readout_vjp(
        self, vectors: mx.array, cotangents: mx.array, active: mx.array,
    ) -> tuple[mx.array, mx.array, _RecurrentReadoutParameters]:
        """Contract packed GRU readouts with FP32 cotangents and differentiate the contraction.

        Call with concrete arrays outside MLX transforms. `active` selects unpadded participating rows.
        """
        if self.gru is None:
            raise ValueError("recurrent readout VJP requires GRU history")
        parameters: _RecurrentReadoutParameters = {
            "gru": {"layers": self.gru._layer_parameters()},
            "readout": {"weight": self.readout.weight, "bias": self.readout.bias},
        }
        adjoint = _compiled_recurrent_readout_adjoint((vectors.shape, vectors.dtype, len(self.gru.layers), self.slots))
        contraction, (vector_grads, parameter_grads) = adjoint(vectors, parameters, cotangents, active)
        return contraction, vector_grads, parameter_grads

    def read_packed(self, episodes: Sequence[mx.array]) -> list[mx.array]:
        """Output position t sees settled actions and differences at positions < t."""
        lengths = [
            token_count(episode, self.width, f"episodes[{i}]", allows_empty=True)
            for i, episode in enumerate(episodes)
        ]
        longest = max(lengths, default=0)
        if longest == 0:
            return [self.empty_history(episode.dtype)[None] for episode in episodes]
        batch = mx.stack([pad_tokens(episode, longest) for episode in episodes])
        encoded = self.read_prefix_batch(batch)
        start = self.empty_history(encoded.dtype)[None]
        return [
            mx.concatenate([start, encoded[i, :length]], axis=0) if length else start
            for i, length in enumerate(lengths)
        ]

    def cache_bytes(self, count: int, dtype: mx.Dtype) -> int:
        if count <= 0:
            return 0
        recurrent = self.recurrent
        if recurrent is not None:
            values = len(recurrent.layers) * self.width
        else:
            assert self.temporal is not None
            values = len(self.temporal.blocks) * count * 2 * self.width
        return values * mx.float32.size + self.slots * self.width * dtype.size

    def extend_cache(self, cache: CausalCache | None, steps: Sequence[mx.array]) -> CausalCache:
        if not steps:
            raise ValueError("extending a history cache requires settled steps")
        if self.recurrent is not None:
            return self._advance_recurrent((RecurrentPrefix(cache, steps),))[0]
        assert self.temporal is not None
        if cache is not None and cache.attention is None:
            raise ValueError("history cache belongs to a different architecture")
        count = 0 if cache is None else cache.count
        attention = None if cache is None else cache.attention
        # Store projected K/V while limiting query workspace for long catch-ups.
        for start in range(0, len(steps), _QUERY_BUDGET):
            tokens = mx.stack(steps[start:start + _QUERY_BUDGET])
            length = tokens.shape[0]
            positions = sinusoidal_positions(length, self.width, tokens.dtype, offset=count)
            latest, attention = self.temporal.extend_causal((tokens + positions)[None], attention)
            count += length
        readout = policy_linear(self.readout, latest).reshape(self.slots, self.width)
        return CausalCache(count, readout, attention=attention)

    def extend_recurrent_caches(self, prefixes: Sequence[RecurrentPrefix]) -> list[CausalCache]:
        if self.recurrent is None:
            raise ValueError("batched recurrent caches require recurrent history")
        by_length: defaultdict[int, list[int]] = defaultdict(list)
        for i, prefix in enumerate(prefixes):
            if not prefix.steps:
                raise ValueError("extending a history cache requires settled steps")
            by_length[len(prefix.steps)].append(i)
        ordered: dict[int, CausalCache] = {}
        for indices in by_length.values():
            ordered.update(zip(indices, self._advance_recurrent([prefixes[i] for i in indices]), strict=True))
        return [ordered[i] for i in range(len(prefixes))]

    def _advance_recurrent(self, prefixes: Sequence[RecurrentPrefix]) -> list[CausalCache]:
        recurrent = self.recurrent
        assert recurrent is not None
        inputs = mx.stack([mx.stack(prefix.steps) for prefix in prefixes])
        existing: list[tuple[mx.array, ...] | None] = []
        for prefix in prefixes:
            if prefix.cache is None:
                existing.append(None)
            else:
                if prefix.cache.recurrent is None:
                    raise ValueError("history cache belongs to a different architecture")
                existing.append(prefix.cache.recurrent)
        initial = None
        if any(state is not None for state in existing):
            zero = mx.zeros((1, self.width), dtype=mx.float32)
            initial = [
                mx.concatenate([zero if state is None else state[layer] for state in existing])
                for layer in range(len(recurrent.layers))
            ]
        if isinstance(recurrent, HistoryMinGRU):
            states = recurrent.advance(inputs, initial)
        else:
            _, states = recurrent(inputs, initial)
        readouts = policy_linear(self.readout, states[-1].astype(inputs.dtype))
        if len(prefixes) == 1:
            only = prefixes[0]
            count = (0 if only.cache is None else only.cache.count) + len(only.steps)
            return [CausalCache(count, readouts.reshape(self.slots, self.width), recurrent=states)]
        outputs: list[CausalCache] = []
        for index, prefix in enumerate(prefixes):
            count = (0 if prefix.cache is None else prefix.cache.count) + len(prefix.steps)
            row = mx.array([index], dtype=mx.int32)
            # Take a row rather than retaining the other runs' state allocation.
            latest = readouts[row].reshape(self.slots, self.width)
            outputs.append(CausalCache(count, latest, recurrent=tuple(state[row] for state in states)))
        return outputs
