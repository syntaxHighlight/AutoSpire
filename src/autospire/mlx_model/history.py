"""Pool settled action/difference records and encode their causal history."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate

import mlx.core as mx
from mlx import nn

from kernels.mlx_affine_scan import affine_scan

from .layers import PolicyAttention, pad_tokens, policy_linear, token_count
from .layers import (
    feed_forward_width as _feed_forward_width,
)

_POOLING_ROW_BUDGET = 4_096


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
    recurrent: tuple[mx.array, ...]

    @property
    def bytes(self) -> int:
        return self.latest.nbytes + sum(layer.nbytes for layer in self.recurrent)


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


class HistoryEncoder(nn.Module):
    """Pool each settled step to one token and encode causal prefixes with MinGRU."""

    def __init__(self, *, width: int, heads: int, layers: int, slots: int,
                 feed_forward_width: int | None = None,
                 input_width: int | None = None, output_width: int | None = None) -> None:
        super().__init__()
        hidden = _feed_forward_width(width, heads, layers, feed_forward_width)
        if slots <= 0:
            raise ValueError("history slots must be positive")
        self.width = width
        self.input_width = width if input_width is None else input_width
        self.output_width = width if output_width is None else output_width
        self.slots = slots
        self.pooling_queries = mx.random.normal((slots, width), scale=1 / math.sqrt(width))
        self.pooling_attention = PolicyAttention(width, heads, key_input_dims=self.input_width)
        self.pool_in = nn.Linear(slots * width, hidden)
        self.pool_out = nn.Linear(hidden, width)
        self.mingru = HistoryMinGRU(width, layers)
        self.readout = nn.Linear(width, slots * self.output_width)

    def encode_step(self, records: mx.array) -> mx.array:
        return self.encode_steps((records,))[0]

    def encode_steps(self, steps: Sequence[mx.array], strategy: str = "baseline") -> mx.array:
        lengths = [token_count(step, self.input_width, f"steps[{i}]") for i, step in enumerate(steps)]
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

    def empty_history(self, dtype: mx.Dtype) -> mx.array:
        return mx.zeros((self.slots, self.output_width), dtype=dtype)

    def read(self, step_vectors: mx.array) -> mx.array:
        length = token_count(step_vectors, self.width, "step_vectors", allows_empty=True)
        if length == 0:
            return self.empty_history(step_vectors.dtype)
        _, states = self.mingru(step_vectors[None])
        latest = states[-1].astype(step_vectors.dtype)
        return policy_linear(self.readout, latest).reshape(self.slots, self.output_width)

    def read_all(self, step_vectors: mx.array) -> mx.array:
        return self.read_packed((step_vectors,))[0]

    def read_prefix_batch(self, batch: mx.array) -> mx.array:
        """Read the causal prefix ending at each position of a nonempty packed batch."""
        episodes, steps, _ = batch.shape
        sequence, _ = self.mingru(batch)
        encoded = policy_linear(self.readout, sequence)
        return encoded.reshape(episodes, steps, self.slots, self.output_width)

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

    def cache_bytes(self, dtype: mx.Dtype) -> int:
        carry_bytes = len(self.mingru.layers) * self.width * mx.float32.size
        return carry_bytes + self.slots * self.output_width * dtype.size

    def extend_cache(self, cache: CausalCache | None, steps: Sequence[mx.array]) -> CausalCache:
        if not steps:
            raise ValueError("extending a history cache requires settled steps")
        return self._advance_recurrent((RecurrentPrefix(cache, steps),))[0]

    def extend_recurrent_caches(self, prefixes: Sequence[RecurrentPrefix]) -> list[CausalCache]:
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
        inputs = mx.stack([mx.stack(prefix.steps) for prefix in prefixes])
        existing = [None if prefix.cache is None else prefix.cache.recurrent for prefix in prefixes]
        initial = None
        if any(state is not None for state in existing):
            zero = mx.zeros((1, self.width), dtype=mx.float32)
            initial = [
                mx.concatenate([zero if state is None else state[layer] for state in existing])
                for layer in range(len(self.mingru.layers))
            ]
        states = self.mingru.advance(inputs, initial)
        readouts = policy_linear(self.readout, states[-1].astype(inputs.dtype))
        if len(prefixes) == 1:
            only = prefixes[0]
            count = (0 if only.cache is None else only.cache.count) + len(only.steps)
            return [CausalCache(count, readouts.reshape(self.slots, self.output_width), recurrent=states)]
        outputs: list[CausalCache] = []
        for index, prefix in enumerate(prefixes):
            count = (0 if prefix.cache is None else prefix.cache.count) + len(prefix.steps)
            row = mx.array([index], dtype=mx.int32)
            # Take a row rather than retaining the other runs' state allocation.
            latest = readouts[row].reshape(self.slots, self.output_width)
            outputs.append(CausalCache(count, latest, recurrent=tuple(state[row] for state in states)))
        return outputs
