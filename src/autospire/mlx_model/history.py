"""Pool settled action/difference records and encode their causal history."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate, pairwise

import mlx.core as mx
from mlx import nn

from kernels.mlx_affine_scan import affine_scan
from kernels.mlx_scene_attention import packed_scene_readout_attention

from .layers import PolicyAttention, pad_tokens, policy_linear
from .recipe_embedding import split_packed_rows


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
        readout_bytes = 0 if self.latest is self.recurrent[-1] else self.latest.nbytes
        return readout_bytes + sum(layer.nbytes for layer in self.recurrent)


@dataclass(frozen=True, slots=True)
class RecurrentPrefix:
    cache: CausalCache | None
    steps: Sequence[mx.array]


class HistoryEncoder(nn.Module):
    """Pool settled steps into slots and run a shared MinGRU along each slot's timeline."""

    def __init__(self, *, width: int, heads: int, layers: int, slots: int,
                 input_width: int | None = None, output_width: int | None = None) -> None:
        super().__init__()
        if min(width, heads, layers, slots) <= 0 or width % heads:
            raise ValueError("positive history dimensions required, with heads dividing width")
        self.width = width
        self.output_width = width if output_width is None else output_width
        self.slots = slots
        self.pooling_queries = mx.random.normal((slots, width), scale=1 / math.sqrt(width))
        key_width = width if input_width is None else input_width
        self.pooling_attention = PolicyAttention(width, heads, key_input_dims=key_width)
        self.mingru = HistoryMinGRU(width, layers)
        self.readout = None if width == self.output_width else nn.Linear(width, self.output_width)

    def encode_steps(self, actions: mx.array, changes: mx.array, change_starts: Sequence[int]) -> mx.array:
        """Pool each action and its span of changes to [step, slot, width]."""
        count = len(actions)
        records = actions
        if len(changes):
            indices = [index for step, (start, end) in enumerate(pairwise(change_starts))
                       for index in (step, *range(count + start, count + end))]
            records = mx.concatenate((actions, changes))[mx.array(indices, dtype=mx.int32)]
        key_starts = tuple(step + start for step, start in enumerate(change_starts))
        query_starts = tuple(range(0, (count + 1) * self.slots, self.slots))
        queries = mx.broadcast_to(
            self.pooling_queries.astype(actions.dtype)[None], (count, self.slots, self.width)
        )
        attn = self.pooling_attention
        shape = (-1, attn.num_heads, self.width // attn.num_heads)
        q = policy_linear(attn.query_proj, queries).reshape(shape).astype(mx.float32)
        k = policy_linear(attn.key_proj, records).reshape(shape).astype(mx.float32)
        v = policy_linear(attn.value_proj, records).reshape(shape).astype(mx.float32)
        attend = packed_scene_readout_attention(key_starts, query_starts)
        pooled = attend(q, k, v).reshape(queries.shape).astype(actions.dtype)
        return queries + policy_linear(attn.out_proj, pooled)

    @staticmethod
    def _slot_sequences(batch: mx.array) -> mx.array:
        episodes, steps, slots, width = batch.shape
        return batch.transpose(0, 2, 1, 3).reshape(episodes * slots, steps, width)

    def _project_readout(self, states: mx.array) -> mx.array:
        return states if self.readout is None else policy_linear(self.readout, states)

    def empty_history(self, dtype: mx.Dtype) -> mx.array:
        return mx.zeros((self.slots, self.output_width), dtype=dtype)

    def read(self, step_vectors: mx.array) -> mx.array:
        if not step_vectors.shape[0]:
            return self.empty_history(step_vectors.dtype)
        return self.read_prefix_batch(step_vectors[None])[0, -1]

    def read_all(self, step_vectors: mx.array) -> mx.array:
        return self.read_packed((step_vectors,))[0]

    def read_prefix_batch(self, batch: mx.array) -> mx.array:
        """Read the causal prefix ending at each position of a nonempty packed batch."""
        return self._project_readout(self._scan_prefix_batch(batch))

    def _scan_prefix_batch(self, batch: mx.array) -> mx.array:
        episodes, steps, slots, width = batch.shape
        sequence, _ = self.mingru(self._slot_sequences(batch))
        return sequence.reshape(episodes, slots, steps, width).transpose(0, 2, 1, 3)

    def read_packed(self, episodes: Sequence[mx.array]) -> list[mx.array]:
        """Output position t sees settled actions and differences at positions < t."""
        lengths = [episode.shape[0] for episode in episodes]
        longest = max(lengths, default=0)
        if longest == 0:
            return [self.empty_history(episode.dtype)[None] for episode in episodes]
        batch = mx.stack([pad_tokens(episode.reshape(length, self.slots * self.width), longest)
                          for episode, length in zip(episodes, lengths, strict=True)])
        batch = batch.reshape(len(episodes), longest, self.slots, self.width)
        states = self._scan_prefix_batch(batch)
        timelines = split_packed_rows(states, range(len(episodes) + 1))
        readouts = [timeline[0, :length] for timeline, length in zip(timelines, lengths, strict=True)]
        if self.readout is not None:
            bounds = tuple(accumulate(lengths, initial=0))
            readouts = split_packed_rows(self._project_readout(mx.concatenate(readouts)), bounds)
        start = self.empty_history(states.dtype)[None]
        return [mx.concatenate([start, readout], axis=0) if length else start
                for readout, length in zip(readouts, lengths, strict=True)]

    def cache_bytes(self, dtype: mx.Dtype) -> int:
        carry_bytes = len(self.mingru.layers) * self.slots * self.width * mx.float32.size
        if self.readout is None and dtype == mx.float32:
            return carry_bytes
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
            zero = mx.zeros((self.slots, self.width), dtype=mx.float32)
            initial = [
                mx.concatenate([zero if state is None else state[layer] for state in existing])
                for layer in range(len(self.mingru.layers))
            ]
        states = self.mingru.advance(self._slot_sequences(inputs), initial)
        readouts = None
        if self.readout is not None or inputs.dtype != mx.float32:
            readouts = self._project_readout(states[-1].astype(inputs.dtype))
        if len(prefixes) == 1:
            only = prefixes[0]
            count = (0 if only.cache is None else only.cache.count) + len(only.steps)
            return [CausalCache(count, states[-1] if readouts is None else readouts, recurrent=states)]
        states_by_episode = tuple(state.reshape(len(prefixes), self.slots, self.width) for state in states)
        if readouts is not None:
            readouts = readouts.reshape(len(prefixes), self.slots, self.output_width)
        outputs: list[CausalCache] = []
        for index, prefix in enumerate(prefixes):
            count = (0 if prefix.cache is None else prefix.cache.count) + len(prefix.steps)
            row = mx.array([index], dtype=mx.int32)
            # Take a row rather than retaining the other runs' state allocation.
            recurrent = tuple(state[row].reshape(self.slots, self.width) for state in states_by_episode)
            latest = recurrent[-1] if readouts is None else readouts[row].reshape(self.slots, self.output_width)
            outputs.append(CausalCache(count, latest, recurrent=recurrent))
        return outputs
