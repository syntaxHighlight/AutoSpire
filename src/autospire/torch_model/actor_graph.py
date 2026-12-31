"""Static root plans. Packing owns the next host slab while the Actor stream owns the current one."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from autospire.config import DEFAULT_CHARACTER_EXPERT_CHARACTERS, normalize_character_name
from autospire.engine.native import load_native_extension
from autospire.representation.scene_schema import SCENE_KINDS
from kernels.actor import cuda_triton_enabled, use_actor_kernels
from kernels.torch_device import DeviceColumns, cuda_capture_lock, cuda_graph_capture, to_device
from kernels.torch_scene_attention import varlen_self_attention

from .frozen_weights import FrozenLinear
from .layers import (
    StaticMoEBranch,
    _cuda_grouped_mm_enabled,
    apply_qk_norm,
)
from .sampling_policy import PreparedRootBatch, SamplingPolicy, _rle_scene_slices
from .scene_encoder import PreparedScene, _scene_bucket
from .static_actions import (
    fill_static_action_per_decision_ids,
    prepare_actions_direct,
    sample_actions,
    static_actions_layout,
)
from .static_buckets import (
    ACTOR_GRAPH_BUCKETS,
    DENSE_ACTION_BUCKET,
    StaticActorBucketSpec,
    default_action_bucket,
    default_scene_bucket,
)

if TYPE_CHECKING:
    from autospire.representation.packing import PackedScenePlan, PreparedRecipeBatch
    from autospire.representation.recipe_steps import PreparedRecipeDecision

type CudaGraphKey = tuple[int, int, tuple[int, ...], bool]

_DEFAULT_MAX_CUDA_GRAPHS = 32


def cuda_graph_enabled() -> bool:
    return os.environ.get("AUTOSPIRE_CUDA_GRAPH", "1") != "0" and cuda_triton_enabled()


def _max_cuda_graphs() -> int:
    raw = os.environ.get("AUTOSPIRE_CUDA_GRAPH_MAX_ENTRIES")
    return _DEFAULT_MAX_CUDA_GRAPHS if raw is None else max(1, int(raw))


def pack_static_grouped_slices(
    character_slices: Sequence[tuple[str, int, int]],
    char_index: Mapping[str, int],
    *,
    bucket_len: int,
    out: tuple[NDArray[np.int32], NDArray[np.int32]] | None = None,
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    """Map rows to dense, ordered groups and groups to the fixed expert weight table."""
    if out is None:
        group_ids = np.empty(bucket_len, dtype=np.int32)
        expert_ids = np.zeros(max(len(char_index), len(character_slices)), dtype=np.int32)
    else:
        group_ids, expert_ids = out
        expert_ids.fill(0)
    for group, (name, start, stop) in enumerate(character_slices):
        group_ids[start:stop] = group
        expert_ids[group] = char_index[name]
    group_ids[character_slices[-1][2]:] = len(character_slices) - 1
    return group_ids, expert_ids


class _CudaGraphCache:
    """Bounded LRU cache for captured CUDA Graphs."""

    def __init__(self, max_entries: int | None = None) -> None:
        self._max_entries = max_entries
        self._entries: OrderedDict[CudaGraphKey, Any] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.captures = 0
        self.fallbacks = 0
        self.replay_only = False

    def seal(self) -> None:
        self.replay_only = True

    def _limit(self) -> int:
        return _max_cuda_graphs() if self._max_entries is None else self._max_entries

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, key: CudaGraphKey) -> bool:
        return key in self._entries

    def get(self, key: CudaGraphKey) -> Any | None:
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return entry

    def put(self, key: CudaGraphKey, entry: Any) -> None:
        if key in self._entries:
            self._entries.move_to_end(key)
        self.captures += 1
        self._entries[key] = entry
        limit = self._limit()
        while len(self._entries) > limit:
            self._entries.popitem(last=False)
            self.evictions += 1

    def clear(self) -> None:
        self._entries.clear()

    def stats(self) -> dict[str, int]:
        return {
            "entries": len(self._entries),
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "captures": self.captures,
            "fallbacks": self.fallbacks,
        }


@dataclass(frozen=True, slots=True)
class _GraphExperts:
    group_ids: torch.Tensor
    expert_ids: torch.Tensor


def _prepare_grouped_slices(
    character_slices: Sequence[tuple[str, int, int]], device: torch.device,
    char_index: Mapping[str, int], bucket_len: int,
) -> _GraphExperts:
    """Upload one routing table for the entire frozen eager stack, including padding."""
    expert_slots = max(len(char_index), len(character_slices))
    packed = np.empty(bucket_len + expert_slots, dtype=np.int32)
    pack_static_grouped_slices(
        character_slices, char_index, bucket_len=bucket_len, out=(packed[:bucket_len], packed[bucket_len:]),
    )
    columns = to_device(packed, device, dtype=torch.int32)
    return _GraphExperts(columns[:bucket_len], columns[bucket_len:])


def _frozen_char_index(model: SamplingPolicy) -> dict[str, int]:
    char_index = next(
        (
            block.character_experts.name_to_index
            for block in model.scene.blocks
            if block.character_experts is not None
        ),
        None,
    )
    assert char_index is not None
    return char_index


def _frozen_scene_index(model: SamplingPolicy) -> dict[str, int]:
    scene_index = next(
        (
            block.scene_experts.name_to_index
            for block in model.scene.blocks
            if block.scene_experts is not None
        ),
        None,
    )
    assert scene_index is not None
    return scene_index


def _native_char_index_arg(char_index: dict[str, int]) -> list[int] | dict[str, int]:
    norm_map = {normalize_character_name(k): v for k, v in char_index.items()}
    canonical = [normalize_character_name(c) for c in DEFAULT_CHARACTER_EXPERT_CHARACTERS]
    if all(name in norm_map for name in canonical):
        return [norm_map[name] for name in canonical]
    return norm_map


def _native_scene_index_arg(scene_index: dict[str, int]) -> list[int]:
    return [scene_index[name] for name in SCENE_KINDS]


def static_backbone_layout(
    model: SamplingPolicy, batch: int, capacity: int,
) -> tuple[tuple[int, torch.dtype], ...] | None:
    cols: list[tuple[int, torch.dtype]] = [(batch + 1, torch.int32)]
    if model.has_character_experts:
        if not _cuda_grouped_mm_enabled() or not model._frozen_cache_valid:
            return None
        char_index = _frozen_char_index(model)
        cols.extend(((capacity, torch.int32), (len(char_index), torch.int32)))
    if model.has_scene_experts:
        if not _cuda_grouped_mm_enabled() or not model._frozen_cache_valid:
            return None
        scene_index = _frozen_scene_index(model)
        cols.extend(((capacity, torch.int32), (max(batch, len(scene_index)), torch.int32)))
    return tuple(cols)


def prepare_backbone(
    model: SamplingPolicy, plan: PackedScenePlan, batch: int, capacity: int,
    *, out: tuple[NDArray[np.int32], ...] | None = None,
    scene_slices: Sequence[tuple[str, int, int]] | None = None,
) -> tuple[NDArray[np.int32], ...] | None:
    """Pack cu_seqlens and optional character/scene expert routing for varlen_attn."""
    if len(plan.starts) > batch + 1 or plan.starts[-1] > capacity or not model._frozen_cache_valid:
        return None
    if (model.has_character_experts or model.has_scene_experts) and not _cuda_grouped_mm_enabled():
        return None
    max_scene_len = max((stop - start for start, stop in pairwise(plan.starts)), default=0)
    if max_scene_len > min(capacity, 256):
        return None
    cu_seq = np.empty(batch + 1, dtype=np.int32) if out is None else out[0]
    n_starts = len(plan.starts)
    cu_seq[:n_starts] = plan.starts
    cu_seq[n_starts:] = plan.starts[-1]
    result: list[NDArray[np.int32]] = [cu_seq]
    cursor = 1
    if model.has_character_experts:
        char_index = _frozen_char_index(model)
        group_out = None if out is None else (out[cursor], out[cursor + 1])
        groups, experts = pack_static_grouped_slices(
            plan.character_slices, char_index, bucket_len=capacity, out=group_out,
        )
        result.extend((groups, experts))
        cursor += 2
    if model.has_scene_experts:
        assert scene_slices is not None and len(scene_slices) > 0
        scene_index = _frozen_scene_index(model)
        scene_out = None if out is None else (out[cursor], out[cursor + 1])
        s_groups, s_experts = pack_static_grouped_slices(
            scene_slices, scene_index, bucket_len=capacity, out=scene_out,
        )
        result.extend((s_groups, s_experts))
    return tuple(result)


def run_backbone(model: SamplingPolicy, tokens: torch.Tensor, columns: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Return normalized FP32 context in packed scene order, including tail capacity."""
    cu_seq = columns[0]
    cursor = 1
    char_meta: _GraphExperts | None = None
    if model.has_character_experts:
        char_meta = _GraphExperts(columns[cursor], columns[cursor + 1])
        cursor += 2
    scene_meta: _GraphExperts | None = None
    if model.has_scene_experts:
        scene_meta = _GraphExperts(columns[cursor], columns[cursor + 1])
    max_seqlen = min(len(tokens), 256)
    tiled = None
    if use_actor_kernels(tokens.device) and tokens.dtype == torch.bfloat16 and model._head_width == 64:
        from kernels._triton_attention import _bind_static_self_attention

        tiled = _bind_static_self_attention(cu_seq, len(tokens))

    def attention(
        qkv: torch.Tensor,
        q_norm: nn.RMSNorm | None = None,
        k_norm: nn.RMSNorm | None = None,
        *,
        inplace: bool = False,
    ) -> torch.Tensor:
        if q_norm is not None and k_norm is not None:
            qkv = apply_qk_norm(qkv, q_norm, k_norm, inplace=inplace)
        if tiled is not None:
            return tiled(qkv)
        return varlen_self_attention(qkv, cu_seq, max_seqlen)

    return model.scene.packed(
        tokens, attention, compute_dtype=model.entities.compute_dtype, normalize=True,
        layer_order=model._actor_order,
        grouped_slice_meta=char_meta,
        grouped_scene_meta=scene_meta,
    )


def _collect_block_weight_pairs(
    learner_blocks: Sequence[Any],
    actor_blocks: Sequence[Any],
    sources: list[torch.Tensor],
    targets: list[torch.Tensor],
    projected: set[torch.Tensor],
) -> bool:
    for src, dst in zip(learner_blocks, actor_blocks, strict=True):
        for s_mod, d_mod in zip(src._managed_modules(), dst._managed_modules(), strict=True):
            if isinstance(s_mod, FrozenLinear):
                assert isinstance(d_mod, FrozenLinear)
                if not s_mod._weight_buf.is_training_current(s_mod.weight, torch.bfloat16):
                    return False
                assert s_mod.frozen_weight is not None and d_mod.frozen_weight is not None
                sources.append(s_mod.frozen_weight)
                targets.append(d_mod.frozen_weight)
                projected.add(s_mod.weight)
            else:
                assert isinstance(s_mod, StaticMoEBranch) and isinstance(d_mod, StaticMoEBranch)
                if not (
                    s_mod._w_in_buf.is_training_current(s_mod.w_in, torch.bfloat16)
                    and s_mod._w_out_buf.is_training_current(s_mod.w_out, torch.bfloat16)
                ):
                    return False
                assert (
                    s_mod.frozen_w_in is not None
                    and s_mod.frozen_w_out is not None
                    and d_mod.frozen_w_in is not None
                    and d_mod.frozen_w_out is not None
                )
                sources.extend((s_mod.frozen_w_in, s_mod.frozen_w_out))
                targets.extend((d_mod.frozen_w_in, d_mod.frozen_w_out))
                projected.add(s_mod.w_in)
                projected.add(s_mod.w_out)
    return True


def _try_install_actor_weights_fast(actor: SamplingPolicy, learner: SamplingPolicy) -> bool:
    if not actor._frozen_cache_valid or actor.entities.compute_dtype != torch.bfloat16:
        return False
    sources: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    projected: set[torch.Tensor] = set()
    if not _collect_block_weight_pairs(learner.scene.blocks, actor.scene.blocks, sources, targets, projected):
        return False
    actor_critic = getattr(actor, "critic", None)
    learner_critic = getattr(learner, "critic", None)
    if actor_critic is not None:
        if learner_critic is None:
            return False
        if not _collect_block_weight_pairs(
            learner_critic.transformer.blocks, actor_critic.transformer.blocks, sources, targets, projected,
        ):
            return False

    cache_key = id(learner)
    cached_remaining: tuple[int, list[torch.Tensor], list[torch.Tensor]] | None = getattr(actor, "_remaining_copy_cache", None)
    if cached_remaining is not None and cached_remaining[0] == cache_key:
        rem_dst, rem_src = cached_remaining[1], cached_remaining[2]
    else:
        actor_state = actor.state_dict(keep_vars=True)
        learner_state = learner.state_dict(keep_vars=True)
        rem_dst = []
        rem_src = []
        for key, dst_param in actor_state.items():
            src_param = learner_state[key]
            if src_param not in projected:
                rem_dst.append(dst_param)
                rem_src.append(src_param)
        object.__setattr__(actor, "_remaining_copy_cache", (cache_key, rem_dst, rem_src))
    if rem_dst:
        torch._foreach_copy_(rem_dst, rem_src)
    if targets:
        torch._foreach_copy_(targets, sources)
    actor._publish_non_scene_weights()
    if actor_critic is not None:
        actor_critic.publish_compute_weights(torch.bfloat16, publish_blocks=False)
    return True


@torch.no_grad()
def install_actor_weights(
    actor: SamplingPolicy, learner: SamplingPolicy, *, owner_tag_perm: torch.Tensor | None = None,
) -> None:
    """Update the dedicated inference Actor after waiting for the Learner's publication event.

    Supports both pure ``SamplingPolicy`` (evaluation / play) and ``RecipePolicy``
    (training actor with sampling-time batched Critic valuation). Graph replay and eager
    inference both read the frozen BF16 projections; their FP32 masters remain Learner-only.
    """
    if not isinstance(actor, SamplingPolicy):
        raise TypeError(f"install_actor_weights expects a SamplingPolicy actor, got {type(actor).__name__}")
    perm = learner.scene_encoder.owner_tag_perm if owner_tag_perm is None else owner_tag_perm
    if not _try_install_actor_weights_fast(actor, learner):
        actor.load_weights(learner.state_dict())
    actor.scene_encoder.set_owner_tag_perm(perm)


@dataclass(slots=True)
class _Host:
    inputs: torch.Tensor
    results: torch.Tensor
    done: torch.cuda.Event
    views: tuple[np.ndarray, ...]
    busy: bool = False
    alt_results: torch.Tensor | None = None

    def ensure_alt_results(self) -> torch.Tensor:
        if self.alt_results is None:
            batch = int(self.results.shape[1])
            with cuda_capture_lock:
                self.alt_results = torch.empty((5, batch), dtype=torch.float32, device="cpu", pin_memory=True)
        return self.alt_results

    @classmethod
    def allocate(cls, layout: tuple[tuple[int, torch.dtype], ...], batch: int) -> _Host:
        words = sum(n for n, _ in layout)
        with cuda_capture_lock:
            inputs = torch.empty(words, dtype=torch.int32, device="cpu", pin_memory=True)
            results = torch.empty((2, batch), dtype=torch.float32, device="cpu", pin_memory=True)
            done = torch.cuda.Event()
        raw = inputs.numpy()
        views: list[np.ndarray] = []
        offset = 0
        for length, dtype in layout:
            part = raw[offset:offset + length]
            views.append(part.view(np.float32) if dtype == torch.float32 else part)
            offset += length
        return cls(inputs, results, done, tuple(views))


@dataclass(slots=True)
class StaticRoot:
    spec: StaticActorBucketSpec
    scene: PreparedScene
    host: _Host
    layout: tuple[tuple[int, torch.dtype], ...]
    backbone_end: int
    slot_index: int = 0

    @property
    def batch(self) -> int:
        return self.spec.batch

    @property
    def backbone_cap(self) -> int:
        return self.spec.backbone_cap

    @property
    def bucket_label(self) -> str:
        return self.spec.label

    def forward(
        self, model: SamplingPolicy, inputs: torch.Tensor, *, include_alternatives: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pieces = inputs.split([length for length, _ in self.layout])
        columns = tuple(part.view(dtype) for part, (_, dtype) in zip(pieces, self.layout, strict=True))
        indices, offsets, coefficients, edges, weights, gather, visible = columns[:7]
        entities = model.entities.encode_static(indices, offsets, coefficients)
        uploaded = DeviceColumns((self.scene.indices, self.scene.weights), (edges, weights))
        keys, _ = model.scene_encoder.encode_prepared(
            self.scene, entities, uploaded, static_pad_sentinel=True,
        )
        source = torch.cat((model._summary_token(keys.dtype), keys))
        tokens = source.index_select(0, gather)
        context = run_backbone(model, tokens, columns[7:self.backbone_end])
        if include_alternatives:
            draws = sample_actions(
                model, context, keys, columns[self.backbone_end:], include_alternatives=True,
            )
        else:
            draws = sample_actions(model, context, keys, columns[self.backbone_end:])
        return draws, context.index_select(0, visible)


@dataclass(slots=True)
class _Captured:
    graph: torch.cuda.CUDAGraph
    inputs: torch.Tensor
    outputs: tuple[torch.Tensor, torch.Tensor]


@dataclass(slots=True)
class InFlight:
    host: _Host
    entry: _Captured
    items: Sequence[PreparedRecipeDecision] = ()
    count: int = 0
    read_logps: bool = True
    context: torch.Tensor | None = None
    context_ready: torch.cuda.Event | None = None


# Allow static CUDA Graph packing up to the largest configured actor bucket (128).
_MAX_REGULAR_BATCH = DENSE_ACTION_BUCKET


class _BucketOverflow:
    pass


_BUCKET_OVERFLOW = _BucketOverflow()


class ActorGraphs:
    def __init__(self, model: SamplingPolicy, *, host_slots: int = 4) -> None:
        self.model = model
        self._host_slots = max(2, host_slots)
        self._hosts: dict[StaticActorBucketSpec, tuple[_Host, ...]] = {}
        self._layouts: dict[StaticActorBucketSpec, tuple[tuple[tuple[int, torch.dtype], ...], int]] = {}
        self._turn: dict[StaticActorBucketSpec, int] = {}
        self._slot_lock = threading.Lock()

    def _bucket_layout(
        self, bucket: StaticActorBucketSpec,
    ) -> tuple[tuple[tuple[int, torch.dtype], ...], int] | None:
        cached = self._layouts.get(bucket)
        if cached is not None:
            return cached
        shape = _scene_bucket(bucket.scene_rows)
        backbone_layout = static_backbone_layout(self.model, bucket.batch, bucket.backbone_cap)
        if backbone_layout is None:
            return None
        actions_layout = static_actions_layout(bucket.batch)
        layout = (
            (bucket.terms, torch.int32),
            (bucket.scene_rows + 1, torch.int32),
            (bucket.terms, torch.float32),
            (sum(shape.lengths), torch.int32),
            (sum(shape.sizes), torch.float32),
            (bucket.backbone_cap, torch.int32),
            (bucket.backbone_cap, torch.int32),
            *backbone_layout,
            *actions_layout,
        )
        backbone_end = 7 + len(backbone_layout)
        spec = (layout, backbone_end)
        self._layouts[bucket] = spec
        return spec

    def _graph_key(
        self, bucket: StaticActorBucketSpec, *, include_alternatives: bool = False,
    ) -> tuple[int, int, tuple[int, ...], bool]:
        return (-bucket.batch, bucket.backbone_cap, tuple(self.model._actor_order), not include_alternatives)

    def prepare(self, root: PreparedRootBatch) -> StaticRoot | None:
        model = self.model
        n_items = len(root.plan.output_spans)
        if (n_items > _MAX_REGULAR_BATCH
                or not cuda_graph_enabled() or model._head_width > 64
                or model.entities.compute_dtype != torch.bfloat16
                or not model._frozen_cache_valid
                or root.raw_scene_layouts is None or root.raw_action_items is None):
            return None
        parts = root.entities if isinstance(root.entities, tuple) else (root.entities,)
        size = sum(part.indices.size for part in parts)
        total_rows = sum(part.row_count for part in parts)
        span = root.plan.starts[-1]
        replay_only = model.scene.graph_replay_only
        cache = model.scene._cuda_graphs
        skipped_uncaptured = False
        for bucket in ACTOR_GRAPH_BUCKETS:
            if (n_items > bucket.batch or size > bucket.terms
                    or total_rows >= bucket.scene_rows or span > bucket.backbone_cap):
                continue
            if replay_only and self._graph_key(bucket) not in cache:
                skipped_uncaptured = True
                continue
            prepared = self._prepare_bucket(root, parts, bucket)
            if isinstance(prepared, _BucketOverflow):
                continue
            return prepared
        if skipped_uncaptured:
            cache.fallbacks += 1
        return None

    def _claim_host(
        self, bucket: StaticActorBucketSpec, layout: tuple[tuple[int, torch.dtype], ...],
    ) -> tuple[_Host, int] | None:
        with self._slot_lock:
            if bucket not in self._hosts:
                self._hosts[bucket] = tuple(_Host.allocate(layout, bucket.batch) for _ in range(self._host_slots))
                self._turn[bucket] = 0
            hosts = self._hosts[bucket]
            start = self._turn[bucket]
            for offset in range(self._host_slots):
                idx = (start + offset) % self._host_slots
                if not hosts[idx].busy:
                    hosts[idx].busy = True
                    self._turn[bucket] = (idx + 1) % self._host_slots
                    return hosts[idx], idx
        return None

    def _release_host(self, host: _Host) -> None:
        with self._slot_lock:
            host.busy = False

    def prepare_native_batch(
        self, batch_obj: Any, *, greedy: bool = False, include_alternatives: bool = False,
        run_styles: Mapping[str, int] | None = None,
    ) -> StaticRoot | None:
        """Pack a Rust PyActorBatch directly into a free pinned _Host slab."""
        model = self.model
        n_items = len(batch_obj.slots)
        if (n_items > _MAX_REGULAR_BATCH
                or not cuda_graph_enabled() or model._head_width > 64
                or model.entities.compute_dtype != torch.bfloat16
                or not model._frozen_cache_valid):
            return None
        char_index: list[int] | dict[str, int] | None = None
        if model.has_character_experts:
            if not _cuda_grouped_mm_enabled():
                return None
            char_index = _native_char_index_arg(_frozen_char_index(model))
        scene_index: list[int] | None = None
        if model.has_scene_experts:
            if not _cuda_grouped_mm_enabled():
                return None
            scene_index = _native_scene_index_arg(_frozen_scene_index(model))
        size = int(batch_obj.total_terms)
        total_rows = int(batch_obj.total_rows)
        span = int(batch_obj.scene_span) + n_items
        max_scene_len = int(batch_obj.max_scene_len)
        if max_scene_len > 256:
            return None
        replay_only = model.scene.graph_replay_only
        cache = model.scene._cuda_graphs
        skipped_uncaptured = False
        for bucket in ACTOR_GRAPH_BUCKETS:
            if (n_items > bucket.batch or size > bucket.terms
                    or total_rows >= bucket.scene_rows or span > bucket.backbone_cap
                    or max_scene_len > bucket.backbone_cap):
                continue
            if replay_only and self._graph_key(bucket, include_alternatives=include_alternatives) not in cache:
                skipped_uncaptured = True
                continue
            spec = self._bucket_layout(bucket)
            if spec is None:
                return None
            layout, backbone_end = spec
            claimed = self._claim_host(bucket, layout)
            if claimed is None:
                return None
            host, turn = claimed
            scene_spec = default_scene_bucket(bucket.scene_rows)
            act_spec = default_action_bucket(bucket.batch)
            try:
                ok = batch_obj.pack_static_into(
                    bucket.batch,
                    model._entity_offset,
                    (
                        scene_spec.rows,
                        scene_spec.fold_cap,
                        scene_spec.owner_cap,
                        scene_spec.owner_tags,
                    ),
                    (act_spec.action_cap, act_spec.operand_cap),
                    char_index,
                    greedy,
                    list(host.views),
                    backbone_end,
                    scene_index,
                )
                if not ok:
                    self._release_host(host)
                    continue
                act_views = host.views[backbone_end:]
                if len(act_views) >= 9:
                    char_ids = [model.character_adapter_index(c) for c in batch_obj.characters]
                    styles = (
                        [0] * n_items
                        if greedy or not run_styles
                        else [int(run_styles.get(rid, 0)) for rid in batch_obj.run_ids]
                    )
                    fill_static_action_per_decision_ids(act_views[2], char_ids, act_views[7], fill_value=-1)
                    fill_static_action_per_decision_ids(act_views[2], styles, act_views[8], fill_value=0)
                scene = replace(_scene_bucket(bucket.scene_rows), indices=host.views[3], weights=host.views[4])
                return StaticRoot(bucket, scene, host, layout, backbone_end, slot_index=turn)
            except BaseException:
                self._release_host(host)
                raise
        if skipped_uncaptured:
            cache.fallbacks += 1
        return None

    def _prepare_bucket(
        self, root: PreparedRootBatch, parts: Sequence[PreparedRecipeBatch], bucket: StaticActorBucketSpec,
    ) -> StaticRoot | _BucketOverflow | None:
        model = self.model
        rows = bucket.scene_rows
        spec = self._bucket_layout(bucket)
        if spec is None:
            return None
        layout, backbone_end = spec
        # Multi-worker CPU packing claims a free host slab under _slot_lock;
        # GPU sample() releases it after done.synchronize() + readback.
        claimed = self._claim_host(bucket, layout)
        if claimed is None:
            return None
        host, turn = claimed

        try:
            views = host.views
            assert root.raw_scene_layouts is not None and root.raw_action_items is not None
            scene = model.scene_encoder.prepare_static_into(
                root.raw_scene_layouts, rows, (views[3], views[4]),
            )
            if scene is None:
                self._release_host(host)
                return _BUCKET_OVERFLOW
            assert scene.indices is not None and scene.weights is not None
            actions = prepare_actions_direct(
                root.raw_action_items, root.scene.starts, root.plan.output_spans,
                model._entity_offset, root.sampling.uniforms, root.sampling.width, bucket.batch,
                out=views[backbone_end:],
                character_ids=[model.character_adapter_index(item.character) for item in root.raw_action_items],
            )
            if actions is None:
                self._release_host(host)
                return _BUCKET_OVERFLOW
            scene_slices = (
                _rle_scene_slices(
                    root.plan.output_spans,
                    [model.resolve_scene(item.scene_kind) for item in root.raw_action_items],
                )
                if model.has_scene_experts else None
            )
            backbone = prepare_backbone(
                model, root.plan, bucket.batch, bucket.backbone_cap,
                out=views[7:backbone_end], scene_slices=scene_slices,
            )
            if backbone is None:
                self._release_host(host)
                return _BUCKET_OVERFLOW
            ext = load_native_extension()
            part_args = [(p.offsets, p.indices, p.coefficients) for p in parts]
            if not ext.pack_static_entities_and_gathers_into(
                part_args, root.plan.gather, root.plan.output_spans,
                views[0], views[1], views[2], views[5], views[6],
            ):
                self._release_host(host)
                return _BUCKET_OVERFLOW
        except BaseException:
            self._release_host(host)
            raise
        return StaticRoot(bucket, scene, host, layout, backbone_end, slot_index=turn)

    def release(self, plan: StaticRoot) -> None:
        self._release_host(plan.host)

    def _capture(self, root: StaticRoot, *, include_alternatives: bool = False) -> _Captured:
        device = self.model.device
        stream = torch.cuda.current_stream(device)
        inputs = root.host.inputs.to(device, non_blocking=True)
        root.forward(self.model, inputs, include_alternatives=include_alternatives)
        graph = torch.cuda.CUDAGraph()
        with cuda_graph_capture(), torch.cuda.graph(
            graph, stream=stream, capture_error_mode="thread_local"
        ):
            outputs = root.forward(self.model, inputs, include_alternatives=include_alternatives)
        return _Captured(graph, inputs, outputs)

    @torch.inference_mode()
    def _replay_plan(
        self, plan: StaticRoot, *, capture_rows: int = 0, read_logps: bool = True,
        include_alternatives: bool = False,
    ) -> tuple[_Captured, torch.Tensor | None, torch.cuda.Event | None] | None:
        model = self.model
        cache = model.scene._cuda_graphs
        key = self._graph_key(plan.spec, include_alternatives=include_alternatives)
        host = plan.host
        entry: _Captured | None = cache.get(key)
        if entry is None:
            if model.scene.graph_replay_only:
                cache.fallbacks += 1
                self._release_host(host)
                return None
            try:
                entry = self._capture(plan, include_alternatives=include_alternatives)
            except BaseException:
                self._release_host(host)
                raise
            cache.put(key, entry)
        try:
            entry.inputs.copy_(host.inputs, non_blocking=True)
            entry.graph.replay()
            draws, visible = entry.outputs
            if read_logps:
                if include_alternatives:
                    host.ensure_alt_results().copy_(draws, non_blocking=True)
                else:
                    host.results.copy_(draws, non_blocking=True)
            else:
                # The sampler marks invalid probabilities with a negative ordinal.
                host.results[0].copy_(draws[0], non_blocking=True)
            host.done.record()
            # Clone valid normalized context AFTER recording host.done so Rust draw
            # submission never waits on context capture or downstream Critic valuation.
            context: torch.Tensor | None = None
            context_ready: torch.cuda.Event | None = None
            if capture_rows > 0:
                context = visible[:capture_rows].detach().clone()
                if visible.is_cuda:
                    context_ready = torch.cuda.Event()
                    context_ready.record()
        except BaseException:
            self._release_host(host)
            raise
        return entry, context, context_ready

    @torch.inference_mode()
    def launch(
        self, plan: StaticRoot, items: Sequence[PreparedRecipeDecision],
        *, capture_context: bool = False,
    ) -> InFlight | None:
        capture_rows = sum(1 + item.scene.token_count for item in items) if capture_context else 0
        replayed = self._replay_plan(plan, capture_rows=capture_rows)
        if replayed is None:
            return None
        entry, context, context_ready = replayed
        return InFlight(host=plan.host, entry=entry, items=items, context=context, context_ready=context_ready)

    def finish(self, in_flight: InFlight) -> list[tuple[int, float, PreparedRecipeDecision]]:
        try:
            in_flight.host.done.synchronize()
            items = in_flight.items
            ordinals, logps = in_flight.host.results[:2, :len(items)].tolist()
            return [(int(ordinals[i]), logps[i], item) for i, item in enumerate(items)]
        finally:
            self._release_host(in_flight.host)

    def sample(
        self, plan: StaticRoot, items: Sequence[PreparedRecipeDecision],
        *, capture_context: bool = False,
    ) -> list[tuple[int, float, PreparedRecipeDecision]] | None:
        in_flight = self.launch(plan, items, capture_context=capture_context)
        if in_flight is None:
            return None
        return self.finish(in_flight)

    @torch.inference_mode()
    def launch_native(
        self, plan: StaticRoot, count: int,
        *, capture_rows: int = 0, read_logps: bool = True, include_alternatives: bool = False,
    ) -> InFlight | None:
        replayed = self._replay_plan(
            plan, capture_rows=capture_rows, read_logps=read_logps, include_alternatives=include_alternatives,
        )
        if replayed is None:
            return None
        entry, context, context_ready = replayed
        return InFlight(
            host=plan.host, entry=entry, count=count, read_logps=read_logps,
            context=context, context_ready=context_ready,
        )

    def finish_native(self, in_flight: InFlight) -> tuple[list[int], list[float] | None]:
        try:
            in_flight.host.done.synchronize()
            if not in_flight.read_logps:
                return [int(o) for o in in_flight.host.results[0, :in_flight.count].tolist()], None
            ordinals, logps = in_flight.host.results[:2, :in_flight.count].tolist()
            return [int(o) for o in ordinals], [float(lp) for lp in logps]
        finally:
            self._release_host(in_flight.host)

    def finish_native_alternatives(
        self, in_flight: InFlight,
    ) -> tuple[list[int], list[float], list[int], list[float], list[float]]:
        try:
            in_flight.host.done.synchronize()
            alt_buf = in_flight.host.alt_results
            assert alt_buf is not None
            ordinals, logps, alt_ords, alt_lps, ents = alt_buf[:, :in_flight.count].tolist()
            return (
                [int(o) for o in ordinals],
                [float(lp) for lp in logps],
                [int(o) for o in alt_ords],
                [float(lp) for lp in alt_lps],
                [float(h) for h in ents],
            )
        finally:
            self._release_host(in_flight.host)
