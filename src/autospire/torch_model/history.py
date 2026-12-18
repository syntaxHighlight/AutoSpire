"""Pool settled action/difference records and encode their causal history."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import accumulate

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from autospire.engine.native_batch import HistoryColumns
from autospire.representation.packing import HistoryRecords
from kernels.actor import use_actor_kernels
from kernels.torch_affine_scan import affine_scan_with_carry
from kernels.torch_device import DeviceColumns, to_device
from kernels.torch_scene_attention import PackedAttention, prepare_readout_attention

from .frozen_weights import FrozenLinear, refresh_copy
from .layers import module_list, pad_tokens, policy_linear, policy_norm
from .recipe_embedding import split_packed_rows


class _HistoryAttention(nn.Module):
    """Cross-attention with a separate input width for history records."""

    def __init__(self, width: int, heads: int, key_width: int) -> None:
        super().__init__()
        self.num_heads = heads
        self.query_proj = nn.Linear(width, width, bias=False)
        self.key_proj = nn.Linear(key_width, width, bias=False)
        self.value_proj = nn.Linear(key_width, width, bias=False)
        self.out_proj = FrozenLinear(width, width, bias=False)


class HistoryMinGRU(nn.Module):
    """Use projected affine transitions with an FP32 carry per layer."""

    def __init__(self, width: int, layers: int) -> None:
        super().__init__()
        self.layers = module_list(FrozenLinear(width, 2 * width) for _ in range(layers))

    @staticmethod
    def _project(layer: nn.Linear, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if inputs.is_cuda and inputs.dtype == torch.bfloat16:
            # A transposed [slot, time, width] would otherwise select batched
            # matmul + a separate rounded bias, unlike the Actor's 2D addmm.
            rows = inputs.reshape(-1, inputs.shape[-1])
            projected = policy_linear(layer, rows).view(*inputs.shape[:-1], layer.out_features)
        else:
            projected = policy_linear(layer, inputs.float())
        gate, candidate = projected.chunk(2, dim=-1)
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
            sequence, final = affine_scan_with_carry(gate, candidate, initial)
            states.append(final)
        return sequence.to(dtype), tuple(states)

    def advance(
        self, sequence: torch.Tensor, initial_states: Sequence[torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, ...]:
        episodes, steps, width = sequence.shape
        device = sequence.device
        dtype = sequence.dtype if sequence.is_cuda else torch.float32
        if episodes and steps and dtype == torch.bfloat16:
            # Use the same projection shape in both scan backends. Projecting
            # each position separately can change BF16 bias rounding on CUDA.
            return self(sequence, initial_states)[1]
        states = (
            [torch.zeros((episodes, width), dtype=torch.float32, device=device) for _ in self.layers]
            if initial_states is None else list(initial_states)
        )
        if episodes and steps and use_actor_kernels(device):
            from kernels._triton_cuda import advance_interleaved

            for index, layer in enumerate(self.layers):
                sequence = advance_interleaved(policy_linear(layer, sequence.float()), states[index])
                # Keep only the last step alive in the online cache.
                states[index] = sequence[:, -1].clone() if steps > 1 else sequence[:, 0]
            return tuple(states)
        for position in range(steps):
            inputs = sequence[:, position]
            for index, layer in enumerate(self.layers):
                gate, candidate = self._project(layer, inputs)
                gate, candidate = gate.float(), candidate.float()
                positive = torch.where(candidate >= 0.0, candidate + 0.5, torch.sigmoid(candidate))
                states[index] = torch.sigmoid(gate) * positive + torch.sigmoid(-gate) * states[index]
                inputs = states[index].to(dtype)
        return tuple(states)


@dataclass(frozen=True, slots=True)
class CausalCache:
    latest: torch.Tensor
    recurrent: tuple[torch.Tensor, ...]


@dataclass(frozen=True, slots=True)
class RecurrentPrefix:
    cache: CausalCache | None
    steps: Sequence[torch.Tensor]


@dataclass(slots=True, eq=False)
class PreparedHistory:
    indices: NDArray[np.int64] | None
    bind: Callable[[], PackedAttention]
    records: HistoryRecords | None = None
    uploaded: DeviceColumns | None = None
    gather: torch.Tensor | None = field(default=None, init=False)
    attention: PackedAttention | None = field(default=None, init=False)
    columns: HistoryColumns[torch.Tensor] | None = field(default=None, init=False)
    pick_counts: torch.Tensor | None = field(default=None, init=False)
    positions: torch.Tensor | None = field(default=None, init=False)

    def attend(self) -> PackedAttention:
        if self.records is not None:
            # Actor batches are single-use. Replays must still bind on the
            # sampling stream and pay the same transfer cost as a live batch.
            return self.bind()
        if self.attention is None:
            self.attention = self.bind()
        return self.attention


@dataclass(slots=True, eq=False)
class PreparedEpisodes:
    longest: int
    rows: NDArray[np.int64]
    bound: tuple[torch.Tensor, torch.Tensor] | None = field(default=None, init=False)

    @classmethod
    def from_lengths(cls, lengths: Sequence[int]) -> PreparedEpisodes:
        sizes = np.asarray(lengths, dtype=np.int64)
        longest = int(sizes.max())
        starts = np.cumsum(sizes) - sizes
        episode = np.repeat(np.arange(len(sizes)), sizes)
        rows = np.arange(len(episode))
        # Prefix zero is reserved at the start of every output, including empty episodes.
        padded = rows + episode * longest - starts[episode]
        return cls(longest, np.stack((padded, rows + episode + 1)))

    def positions(self, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self.bound is None:
            padded, output = to_device(self.rows, device, dtype=torch.long).unbind()
            self.bound = padded, output
        return self.bound


class HistoryEncoder(nn.Module):
    """Pool settled steps into slots and run a shared MinGRU along each slot's timeline."""

    def __init__(
        self, *, width: int, heads: int, layers: int, slots: int,
        input_width: int | None = None, output_width: int | None = None, compute_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if min(width, heads, layers, slots) <= 0 or width % heads:
            raise ValueError("positive history dimensions required, with heads dividing width")
        self.width = width
        self.compute_dtype = compute_dtype
        self.output_width = width if output_width is None else output_width
        self.slots = slots
        self.pooling_queries = nn.Parameter(torch.randn(slots, width) * (1.0 / math.sqrt(width)))
        key_width = width if input_width is None else input_width
        self.pooling_attention = _HistoryAttention(width, heads, key_width)
        self.mingru = HistoryMinGRU(width, layers)
        self.readout_norm = nn.RMSNorm(width, eps=1e-5)
        self.readout = FrozenLinear(width, self.output_width)

    _pool_cache: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None
    _pool_enabled = False

    def refresh_pool_cache(self) -> None:
        if self.pooling_queries.device.type == "cuda":
            attn = self.pooling_attention
            previous_base, previous_query, previous_kv = self._pool_cache or (None, None, None)
            base = refresh_copy(previous_base, self.pooling_queries, self.compute_dtype)
            query = policy_linear(attn.query_proj, base)
            kv = torch.cat((attn.key_proj.weight, attn.value_proj.weight))
            self._pool_cache = (
                base,
                refresh_copy(previous_query, query, query.dtype),
                refresh_copy(previous_kv, kv, self.compute_dtype),
            )
            for layer in (attn.out_proj, *self.mingru.layers, self.readout):
                layer.refresh(self.compute_dtype)
            self._pool_enabled = True

    def clear_pool_cache(self, *, release: bool = True) -> None:
        self._pool_enabled = False
        for layer in (self.pooling_attention.out_proj, *self.mingru.layers, self.readout):
            layer.disable(release=release)
        if release:
            self._pool_cache = None

    def prepare_steps(
        self, change_starts: Sequence[int], *, records: HistoryRecords | None = None,
    ) -> PreparedHistory:
        count = len(change_starts) - 1
        starts = np.asarray(change_starts, dtype=np.int64) + np.arange(count + 1)
        indices = None
        if change_starts[-1] and records is None:
            # Reserve the first record of each span for its action.
            indices = np.full(starts[-1], -1, dtype=np.int64)
            indices[starts[:-1]] = np.arange(count)
            indices[indices < 0] = np.arange(count, len(indices))
        query_starts = tuple(range(0, (count + 1) * self.slots, self.slots))
        bind = prepare_readout_attention(tuple(starts.tolist()), query_starts, device=self.pooling_queries.device)
        return PreparedHistory(indices, bind, records)

    def encode_steps(
        self, actions: torch.Tensor, changes: torch.Tensor, change_starts: Sequence[int],
        prepared: PreparedHistory | None = None,
    ) -> torch.Tensor:
        """Pool each action and its span of changes to [step, slot, width]."""
        count = len(actions)
        plan = prepared if prepared is not None else self.prepare_steps(change_starts)
        records = actions
        if plan.indices is not None:
            if plan.gather is None:
                plan.gather = to_device(plan.indices, actions.device, dtype=torch.long)
            records = torch.cat((actions, changes), dim=0)[plan.gather]
        return self.pool_records(records, count, plan)

    def pool_records(self, records: torch.Tensor, count: int, plan: PreparedHistory) -> torch.Tensor:
        return self._pool_records(records, count, plan.attend())

    def _pool_records(self, records: torch.Tensor, count: int, attend: PackedAttention) -> torch.Tensor:
        if records.is_cuda and self.compute_dtype == torch.bfloat16:
            records = records.to(self.compute_dtype)
        attn = self.pooling_attention
        shape = (-1, attn.num_heads, self.width // attn.num_heads)
        if self._pool_enabled and self._pool_cache is not None and not torch.is_grad_enabled() and records.dtype == self.compute_dtype:
            base, query, kv_weight = self._pool_cache
            keys, values = F.linear(records, kv_weight).chunk(2, dim=-1)
            k, v = keys.reshape(shape), values.reshape(shape)
        else:
            base = self.pooling_queries.to(records.dtype)
            query = policy_linear(attn.query_proj, base)
            k = policy_linear(attn.key_proj, records).reshape(shape)
            v = policy_linear(attn.value_proj, records).reshape(shape)
        queries = base.expand(count, self.slots, self.width)
        q = query.expand_as(queries).reshape(shape)
        if not records.is_cuda:
            q, k, v = q.float(), k.float(), v.float()
        pooled = attend(q, k, v).reshape(queries.shape).to(records.dtype)
        return queries + policy_linear(attn.out_proj, pooled)

    @staticmethod
    def _slot_sequences(batch: torch.Tensor) -> torch.Tensor:
        episodes, steps, slots, width = batch.shape
        return batch.permute(0, 2, 1, 3).reshape(episodes * slots, steps, width)

    def _project_readout(self, states: torch.Tensor) -> torch.Tensor:
        if use_actor_kernels(states.device):
            from kernels._triton_actor import norm
            normalized = norm(states.reshape(-1, self.width), None, self.readout_norm, states.dtype)
            return policy_linear(self.readout, normalized.view_as(states))
        return policy_linear(self.readout, policy_norm(self.readout_norm, states))

    def empty_history(self, dtype: torch.dtype, *, device: torch.device | None = None) -> torch.Tensor:
        target = self.pooling_queries.device if device is None else device
        return torch.zeros((self.slots, self.output_width), dtype=dtype, device=target)

    def _scan_prefix_batch(self, batch: torch.Tensor) -> torch.Tensor:
        episodes, steps, slots, width = batch.shape
        sequence, _ = self.mingru(self._slot_sequences(batch))
        return sequence.reshape(episodes, slots, steps, width).permute(0, 2, 1, 3)

    def prepare_episodes(self, lengths: Sequence[int]) -> PreparedEpisodes | None:
        if self.pooling_queries.device.type != "cuda" or not any(lengths):
            return None
        return PreparedEpisodes.from_lengths(lengths)

    def read_vectors(
        self, vectors: torch.Tensor, lengths: Sequence[int], *, layout: PreparedEpisodes | None = None,
    ) -> list[torch.Tensor]:
        """Scan one packed cohort without per-episode padding or per-episode output copies."""
        if layout is None:
            return self.read_packed(split_packed_rows(vectors, tuple(accumulate(lengths, initial=0))))
        padded, output = layout.positions(vectors.device)
        batch = vectors.new_zeros((len(lengths) * layout.longest, self.slots, self.width))
        batch.index_copy_(0, padded, vectors)
        states = self._scan_prefix_batch(batch.view(len(lengths), layout.longest, self.slots, self.width))
        # Never apply the readout to padding. Even discarded projections can overflow.
        active = states.reshape(-1, self.slots, self.width).index_select(0, padded)
        projected = self._project_readout(active)
        result = projected.new_zeros((len(vectors) + len(lengths), self.slots, self.output_width))
        result.index_copy_(0, output, projected)
        return list(result.split([n + 1 for n in lengths]))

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

    def _advance_one(
        self, inputs: torch.Tensor, initial: Sequence[torch.Tensor] | None,
    ) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
        from kernels._triton_history import advance_step

        rows = inputs.reshape(-1, self.width)
        states = []
        layers = self.mingru.layers
        for index, layer in enumerate(layers):
            carry = None if initial is None else initial[index]
            norm = self.readout_norm if index == len(layers) - 1 else None
            state, rows = advance_step(policy_linear(layer, rows.to(inputs.dtype)), carry, norm)
            states.append(state)
        return tuple(states), policy_linear(self.readout, rows)

    def _advance_recurrent_tensor(
        self,
        inputs: torch.Tensor,
        existing: Sequence[tuple[torch.Tensor, ...] | None],
    ) -> list[CausalCache]:
        device = inputs.device
        batch_size = inputs.shape[0]
        single = inputs.shape[1] == 1 and use_actor_kernels(device)
        initial = None
        if batch_size == 1:
            initial = existing[0]
        elif any(state is not None for state in existing):
            # Stack layer-major so the entire step can use one concatenation.
            zero = None
            rows = []
            for layer in range(len(self.mingru.layers)):
                for state in existing:
                    if state is None:
                        if zero is None:
                            zero = torch.zeros((self.slots, self.width), dtype=torch.float32, device=device)
                        rows.append(zero)
                    else:
                        rows.append(state[layer])
            initial = torch.cat(rows, dim=0).split(batch_size * self.slots)
        if single:
            states, readouts = self._advance_one(inputs, initial)
        else:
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


class HistoryPool:
    """Actor-owned FP32 carries and latest readouts, indexed by stable live run slots.

    Each live slot appears at most once per root batch. A negative slot denotes
    padding, including during CUDA graph warmup, and never writes to the pool.
    """

    def __init__(self, encoder: HistoryEncoder, concurrency: int) -> None:
        self.encoder = encoder
        device = encoder.pooling_queries.device
        with torch.inference_mode(False):
            self.recurrent = torch.zeros(
                (concurrency, len(encoder.mingru.layers), encoder.slots, encoder.width),
                device=device, dtype=torch.float32,
            )
            self.latest = torch.zeros(
                (concurrency, encoder.slots, encoder.output_width), device=device, dtype=torch.float32,
            )

    def reset(self, slot: int | None = None) -> None:
        for buffer in (self.recurrent, self.latest):
            (buffer if slot is None else buffer[slot]).zero_()

    def read(self, slot_ids: torch.Tensor) -> torch.Tensor:
        """Gather real slots in root order on the eager path."""
        return self.latest.index_select(0, slot_ids).flatten(0, 1)

    @torch.no_grad()
    def advance(
        self, slot_ids: torch.Tensor, vectors: torch.Tensor, active_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Consume zero or one settled step per slot. Return flattened readouts in root order."""
        encoder = self.encoder
        if use_actor_kernels(vectors.device):
            from kernels._triton_history import advance_slots, commit_readout

            ids = slot_ids.contiguous()
            mask = None if active_mask is None else active_mask.contiguous()
            rows = vectors.reshape(-1, encoder.width)
            layers = encoder.mingru.layers
            for index, layer in enumerate(layers):
                norm = encoder.readout_norm if index == len(layers) - 1 else None
                rows = advance_slots(policy_linear(layer, rows), self.recurrent[:, index], ids, mask, norm)
            rows = policy_linear(encoder.readout, rows)
            commit_readout(rows, self.latest, ids, mask)
            return rows

        # Device-independent reference for validating the resident state layout.
        ids = slot_ids.clamp_min(0).long()
        valid = slot_ids >= 0
        update = valid if active_mask is None else valid & active_mask.bool()
        states = self.recurrent.index_select(0, ids)
        initial = [states[:, i].flatten(0, 1) for i in range(states.shape[1])]
        next_states = encoder.mingru.advance(vectors.reshape(-1, 1, encoder.width), initial)
        for index, state in enumerate(next_states):
            self.recurrent[ids[update], index] = state.reshape_as(vectors)[update]
        outputs = encoder._project_readout(next_states[-1].to(vectors.dtype)).view(-1, encoder.slots, encoder.output_width)
        self.latest[ids[update]] = outputs[update].to(self.latest.dtype)
        return (self.latest.index_select(0, ids) * valid[:, None, None]).flatten(0, 1)

    def advance_packed(
        self, slot_ids: torch.Tensor, vectors: torch.Tensor, active: Sequence[int], lengths: Sequence[int],
    ) -> torch.Tensor:
        """Handle eager bucket misses, including several settled steps between roots."""
        sizes = np.asarray(lengths, dtype=np.int64)
        starts = sizes.cumsum() - sizes
        owners = np.asarray(active, dtype=np.int64)
        for position in range(max(lengths, default=0)):
            keep = sizes > position
            select = np.stack((owners[keep], starts[keep] + position))
            indices = to_device(select, vectors.device, dtype=torch.long)
            self.advance(slot_ids.index_select(0, indices[0]), vectors.index_select(0, indices[1]))
        return self.read(slot_ids)
