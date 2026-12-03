"""Pool settled action/difference records and encode their causal history."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import mlx.core as mx
from mlx import nn

from kernels.mlx_affine_scan import affine_scan

from .layers import PolicyAttention, pad_tokens, policy_linear, token_count
from .layers import feed_forward_width as _feed_forward_width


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
        self.output_width = width if output_width is None else output_width
        self.slots = slots
        self.pooling_queries = mx.random.normal((slots, width), scale=1 / math.sqrt(width))
        key_width = width if input_width is None else input_width
        self.pooling_attention = PolicyAttention(width, heads, key_input_dims=key_width)
        self.pool_in = nn.Linear(slots * width, hidden)
        self.pool_out = nn.Linear(hidden, width)
        self.mingru = HistoryMinGRU(width, layers)
        self.readout = nn.Linear(width, slots * self.output_width)

    def encode_padded_steps(self, steps: mx.array, lengths: Sequence[int] | None = None) -> mx.array:
        """Pool already batched records, with optional valid lengths before right padding."""
        mask = None if lengths is None else _pooling_mask(lengths, steps.shape[1], steps.dtype)
        return self._read_pooled(self._pool(steps, mask))

    def _pool(self, tokens: mx.array, mask: mx.array | None) -> mx.array:
        queries = mx.broadcast_to(
            self.pooling_queries.astype(tokens.dtype)[None], (tokens.shape[0], self.slots, self.width)
        )
        return queries + self.pooling_attention.compute(queries, tokens, tokens, mask=mask)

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
