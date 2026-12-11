"""Pool settled action/difference records and encode their causal history."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import accumulate

import numpy as np
import torch
from torch import nn

from kernels.torch_affine_scan import affine_scan
from kernels.torch_device import to_device
from kernels.torch_scene_attention import packed_scene_readout_attention

from .layers import PackedMultiHeadAttention, pad_tokens, policy_linear, policy_norm
from .recipe_embedding import split_packed_rows


class HistoryMinGRU(nn.Module):
    """Use projected affine transitions with an FP32 carry per layer."""

    def __init__(self, width: int, layers: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(width, 2 * width) for _ in range(layers)])

    @staticmethod
    def _project(layer: nn.Module, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        assert isinstance(layer, nn.Linear)
        gate, candidate = policy_linear(layer, inputs.float()).chunk(2, dim=-1)
        return gate, candidate

    def forward(
        self, sequence: torch.Tensor, initial_states: Sequence[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, ...]]:
        episodes, _, width = sequence.shape
        dtype = sequence.dtype
        device = sequence.device
        states: list[torch.Tensor] = []
        for index, layer in enumerate(self.layers):
            gate, candidate = self._project(layer, sequence)
            initial = (
                torch.zeros((episodes, width), dtype=torch.float32, device=device)
                if initial_states is None else initial_states[index]
            )
            hidden = affine_scan(gate, candidate, initial)
            states.append(hidden[:, -1])
            sequence = hidden
        return sequence.to(dtype), tuple(states)

    def advance(
        self, sequence: torch.Tensor, initial_states: Sequence[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, ...]:
        episodes, steps, width = sequence.shape
        device = sequence.device
        states = (
            [torch.zeros((episodes, width), dtype=torch.float32, device=device) for _ in self.layers]
            if initial_states is None else list(initial_states)
        )
        for position in range(steps):
            inputs = sequence[:, position]
            for index, layer in enumerate(self.layers):
                gate, candidate = self._project(layer, inputs)
                positive = torch.where(candidate >= 0.0, candidate + 0.5, torch.sigmoid(candidate))
                states[index] = torch.sigmoid(gate) * positive + torch.sigmoid(-gate) * states[index]
                inputs = states[index]
        return tuple(states)


@dataclass(frozen=True, slots=True)
class CausalCache:
    latest: torch.Tensor
    recurrent: tuple[torch.Tensor, ...]


@dataclass(frozen=True, slots=True)
class RecurrentPrefix:
    cache: CausalCache | None
    steps: Sequence[torch.Tensor]


class HistoryEncoder(nn.Module):
    """Pool settled steps into slots and run a shared MinGRU along each slot's timeline."""

    def __init__(
        self, *, width: int, heads: int, layers: int, slots: int,
        input_width: int | None = None, output_width: int | None = None,
    ) -> None:
        super().__init__()
        if min(width, heads, layers, slots) <= 0 or width % heads:
            raise ValueError("positive history dimensions required, with heads dividing width")
        self.width = width
        self.output_width = width if output_width is None else output_width
        self.slots = slots
        self.pooling_queries = nn.Parameter(torch.randn(slots, width) * (1.0 / math.sqrt(width)))
        key_width = width if input_width is None else input_width
        self.pooling_attention = PackedMultiHeadAttention(width, heads, key_input_dims=key_width)
        self.mingru = HistoryMinGRU(width, layers)
        self.readout_norm = nn.RMSNorm(width, eps=1e-5)
        self.readout = nn.Linear(width, self.output_width)

    def encode_steps(
        self, actions: torch.Tensor, changes: torch.Tensor, change_starts: Sequence[int],
    ) -> torch.Tensor:
        """Pool each action and its span of changes to [step, slot, width]."""
        count = len(actions)
        device = actions.device
        records = actions
        if len(changes):
            counts = np.diff(np.asarray(change_starts, dtype=np.int64))
            if int(counts.sum()) > 0:
                total_rec = count + int(counts.sum())
                indices_np = np.empty(total_rec, dtype=np.int64)
                pos = 0
                c_cursor = count
                for step, c_len in enumerate(counts.tolist()):
                    indices_np[pos] = step
                    pos += 1
                    if c_len:
                        indices_np[pos:pos + c_len] = np.arange(c_cursor, c_cursor + c_len, dtype=np.int64)
                        pos += c_len
                        c_cursor += c_len
                records = torch.cat((actions, changes), dim=0)[to_device(indices_np, device, dtype=torch.long)]
        key_starts = tuple(step + start for step, start in enumerate(change_starts))
        query_starts = tuple(range(0, (count + 1) * self.slots, self.slots))
        queries = self.pooling_queries.to(actions.dtype).unsqueeze(0).expand(count, self.slots, self.width)
        attn = self.pooling_attention
        shape = (-1, attn.num_heads, self.width // attn.num_heads)
        q = policy_linear(attn.query_proj, queries).reshape(shape).float()
        k = policy_linear(attn.key_proj, records).reshape(shape).float()
        v = policy_linear(attn.value_proj, records).reshape(shape).float()
        attend = packed_scene_readout_attention(key_starts, query_starts, device=device)
        pooled = attend(q, k, v).reshape(queries.shape).to(actions.dtype)
        return queries + policy_linear(attn.out_proj, pooled)

    @staticmethod
    def _slot_sequences(batch: torch.Tensor) -> torch.Tensor:
        episodes, steps, slots, width = batch.shape
        return batch.permute(0, 2, 1, 3).reshape(episodes * slots, steps, width)

    def _project_readout(self, states: torch.Tensor) -> torch.Tensor:
        return policy_linear(self.readout, policy_norm(self.readout_norm, states))

    def empty_history(self, dtype: torch.dtype, *, device: torch.device | None = None) -> torch.Tensor:
        target = self.pooling_queries.device if device is None else device
        return torch.zeros((self.slots, self.output_width), dtype=dtype, device=target)

    def _scan_prefix_batch(self, batch: torch.Tensor) -> torch.Tensor:
        episodes, steps, slots, width = batch.shape
        sequence, _ = self.mingru(self._slot_sequences(batch))
        return sequence.reshape(episodes, slots, steps, width).permute(0, 2, 1, 3)

    def read_packed(self, episodes: Sequence[torch.Tensor]) -> list[torch.Tensor]:
        """Output position t sees settled actions and differences at positions < t."""
        lengths = [episode.shape[0] for episode in episodes]
        longest = max(lengths, default=0)
        if longest == 0:
            return [self.empty_history(episode.dtype, device=episode.device)[None] for episode in episodes]
        batch = torch.stack([
            pad_tokens(episode.reshape(length, self.slots * self.width), longest)
            for episode, length in zip(episodes, lengths, strict=True)
        ])
        batch = batch.reshape(len(episodes), longest, self.slots, self.width)
        states = self._scan_prefix_batch(batch)
        readouts = [states[i, :length] for i, length in enumerate(lengths)]
        bounds = tuple(accumulate(lengths, initial=0))
        projected = split_packed_rows(self._project_readout(torch.cat(readouts, dim=0)), bounds)
        start = self.empty_history(states.dtype, device=states.device)[None]
        return [
            torch.cat((start, readout), dim=0) if length else start
            for readout, length in zip(projected, lengths, strict=True)
        ]

    def cache_bytes(self, dtype: torch.dtype) -> int:
        carry_bytes = len(self.mingru.layers) * self.slots * self.width * torch.float32.itemsize
        return carry_bytes + self.slots * self.output_width * dtype.itemsize

    def extend_recurrent_caches(self, prefixes: Sequence[RecurrentPrefix]) -> list[CausalCache]:
        by_length: defaultdict[int, list[int]] = defaultdict(list)
        for i, prefix in enumerate(prefixes):
            if not prefix.steps:
                raise ValueError("extending a history cache requires settled steps")
            by_length[len(prefix.steps)].append(i)
        ordered: dict[int, CausalCache] = {}
        for indices in by_length.values():
            group = [prefixes[i] for i in indices]
            inputs = torch.stack([torch.stack(list(prefix.steps)) for prefix in group])
            existing = [None if prefix.cache is None else prefix.cache.recurrent for prefix in group]
            ordered.update(zip(indices, self._advance_recurrent_tensor(inputs, existing), strict=True))
        return [ordered[i] for i in range(len(prefixes))]

    def extend_recurrent_packed(
        self,
        caches: Sequence[CausalCache | None],
        vectors: torch.Tensor,
        lengths: Sequence[int],
    ) -> list[CausalCache]:
        """Advance recurrent caches directly from packed step vectors without per-episode torch.stack."""
        if not caches:
            return []
        if all(length == 1 for length in lengths):
            existing = [None if cache is None else cache.recurrent for cache in caches]
            return self._advance_recurrent_tensor(vectors.unsqueeze(1), existing)
        starts = tuple(accumulate(lengths, initial=0))
        by_length: defaultdict[int, list[int]] = defaultdict(list)
        for i, length in enumerate(lengths):
            if length <= 0:
                raise ValueError("extending a history cache requires settled steps")
            by_length[length].append(i)
        ordered: dict[int, CausalCache] = {}
        for indices in by_length.values():
            if len(indices) == 1:
                i = indices[0]
                inputs = vectors[starts[i]:starts[i + 1]].unsqueeze(0)
            else:
                inputs = torch.stack([vectors[starts[i]:starts[i + 1]] for i in indices], dim=0)
            existing = [None if (c := caches[i]) is None else c.recurrent for i in indices]
            ordered.update(zip(indices, self._advance_recurrent_tensor(inputs, existing), strict=True))
        return [ordered[i] for i in range(len(caches))]

    def _advance_recurrent_tensor(
        self,
        inputs: torch.Tensor,
        existing: Sequence[tuple[torch.Tensor, ...] | None],
    ) -> list[CausalCache]:
        device = inputs.device
        batch_size = inputs.shape[0]
        initial = None
        if any(state is not None for state in existing):
            zero = torch.zeros((self.slots, self.width), dtype=torch.float32, device=device)
            initial = [
                torch.cat([zero if state is None else state[layer] for state in existing], dim=0)
                for layer in range(len(self.mingru.layers))
            ]
        states = self.mingru.advance(self._slot_sequences(inputs), initial)
        readouts = self._project_readout(states[-1].to(inputs.dtype))
        if batch_size == 1:
            return [CausalCache(readouts, recurrent=states)]
        # Unbind views avoid 3*B tiny clone kernel launches per online batch (each batch buffer is ~50-100 KB).
        per_layer = tuple(state.reshape(batch_size, self.slots, self.width).unbind(0) for state in states)
        per_readout = readouts.reshape(batch_size, self.slots, self.output_width).unbind(0)
        return [
            CausalCache(per_readout[index], recurrent=tuple(layer[index] for layer in per_layer))
            for index in range(batch_size)
        ]
