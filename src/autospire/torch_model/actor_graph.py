"""V8 CUDA Graph static actor execution over fixed-width rectangular tokens & `[B, K_max]` actions."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from autospire.config import DEFAULT_CHARACTER_EXPERT_CHARACTERS, normalize_character_name
from autospire.representation.scene_schema import (
    V8_ACTION_REF_SLOTS,
    V8_ACTION_SCALAR_DIM,
    V8_CAT_SLOTS,
    V8_NUM_SLOTS,
    V8_TAG_SLOTS,
)
from kernels.dispatch import cuda_grouped_mm_enabled, use_actor_kernels
from kernels.token_action_ops import sample_dense_actions
from kernels.torch_device import cuda_capture_lock, cuda_graph_capture
from kernels.torch_scene_attention import varlen_self_attention

from .frozen_weights import iter_compute_bindings
from .layers import apply_qk_norm
from .static_buckets import (
    ACTOR_GRAPH_BUCKETS,
    DENSE_ACTION_BUCKET,
    StaticActorBucketSpec,
)

if TYPE_CHECKING:
    from .sampling_policy import SamplingPolicy

type _GraphKey = tuple[int, int, int, tuple[int, ...]]


def cuda_graph_enabled() -> bool:
    return os.environ.get("AUTOSPIRE_CUDA_GRAPH", "1") != "0"


def _copy_parameters(target: nn.Module, source: nn.Module) -> None:
    target_params = dict(target.named_parameters())
    for name, src in source.named_parameters():
        dst = target_params.get(name)
        if dst is not None:
            dst.copy_(src.detach())


@torch.no_grad()
def install_actor_weights(
    actor_model: SamplingPolicy,
    learner_model: SamplingPolicy,
    *,
    owner_tag_perm: torch.Tensor | None = None,
) -> None:
    """Refresh Actor parameters & BF16 compute buffers in-place without invalidating CUDA Graphs."""
    dtype = actor_model.entities.compute_dtype
    if owner_tag_perm is not None:
        actor_model.entities.set_owner_tag_perm(owner_tag_perm)
    else:
        actor_model.entities.set_owner_tag_perm(learner_model.entities.owner_tag_perm)

    actor_has_critic = hasattr(actor_model, "critic")
    learner_critic = getattr(learner_model, "critic", None)
    learner_exclude: tuple[nn.Module, ...] = (
        (learner_critic,) if not actor_has_critic and isinstance(learner_critic, nn.Module) else ()
    )
    actor_bindings = iter_compute_bindings(actor_model)
    learner_bindings = iter_compute_bindings(learner_model, exclude=learner_exclude)

    if actor_model._cache_frozen and dtype != torch.float32 and len(actor_bindings) == len(learner_bindings):
        bound_ids: set[int] = set()
        for dst_b, src_b in zip(actor_bindings, learner_bindings, strict=True):
            if dst_b.buffer.active and dst_b.buffer.tensor is not None and dst_b.buffer.tensor.dtype == dtype:
                bound_ids.add(id(dst_b.source))
                if src_b.buffer.is_training_current(src_b.source, dtype):
                    assert src_b.buffer.tensor is not None
                    dst_b.buffer.tensor.copy_(src_b.buffer.tensor)
                else:
                    dst_b.buffer.tensor.copy_(src_b.source.detach().to(dtype))
            else:
                dst_b.source.copy_(src_b.source.detach())
        target_params = dict(actor_model.named_parameters())
        for name, src in learner_model.named_parameters():
            dst = target_params.get(name)
            if dst is not None and id(dst) not in bound_ids:
                dst.copy_(src.detach())
        return

    _copy_parameters(actor_model, learner_model)
    if actor_model._cache_frozen:
        actor_model.publish_compute_weights("all")


class _CudaGraphCache:
    """Per-model CUDA Graph cache indexed by bucket shape and actor layer schedule."""

    def __init__(self) -> None:
        self._entries: dict[_GraphKey, _Captured] = {}
        self._replay_only = False
        self.captures = 0
        self.replays = 0
        self.fallbacks = 0

    def __contains__(self, key: _GraphKey) -> bool:
        return key in self._entries

    def get(self, key: _GraphKey) -> _Captured | None:
        return self._entries.get(key)

    def put(self, key: _GraphKey, entry: _Captured) -> None:
        self._entries[key] = entry
        self.captures += 1

    def seal(self) -> None:
        self._replay_only = True

    @property
    def replay_only(self) -> bool:
        return self._replay_only

    def clear(self) -> None:
        self._entries.clear()

    def stats(self) -> dict[str, int]:
        return {
            "entries": len(self._entries),
            "captures": self.captures,
            "replays": self.replays,
            "fallbacks": self.fallbacks,
        }


@dataclass(frozen=True, slots=True)
class _GraphExperts:
    group_ids: torch.Tensor
    expert_ids: torch.Tensor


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


def _native_char_index_arg(char_index: dict[str, int]) -> list[int] | dict[str, int]:
    norm_map = {normalize_character_name(k): v for k, v in char_index.items()}
    canonical = [normalize_character_name(c) for c in DEFAULT_CHARACTER_EXPERT_CHARACTERS]
    if all(name in norm_map for name in canonical):
        return [norm_map[name] for name in canonical]
    return norm_map


def _v8_bucket_layout(
    model: SamplingPolicy, bucket: StaticActorBucketSpec,
) -> tuple[tuple[tuple[int, torch.dtype], ...], int] | None:
    cap = bucket.backbone_cap
    batch = bucket.batch
    k_max = bucket.action_k_cap
    cols: list[tuple[int, torch.dtype]] = [
        (cap * V8_CAT_SLOTS, torch.int32),     # 0: cat_ids
        (cap * V8_NUM_SLOTS, torch.int32),     # 1: num_ids
        (cap * V8_NUM_SLOTS, torch.float32),   # 2: num_vals
        (cap * V8_TAG_SLOTS, torch.int32),     # 3: owner_tags
        (cap * V8_TAG_SLOTS, torch.int32),     # 4: owner_slots
        (cap * V8_TAG_SLOTS, torch.float32),   # 5: owner_pos
        (cap, torch.int32),                    # 6: summary_scene_kinds
        (cap, torch.int32),                    # 7: visible
        (batch + 1, torch.int32),              # 8: cu_seq
    ]
    if model.has_character_experts:
        if not cuda_grouped_mm_enabled() or not model._frozen_cache_valid:
            return None
        char_index = _frozen_char_index(model)
        cols.extend(((cap, torch.int32), (len(char_index), torch.int32)))  # 9, 10
    action_off = len(cols)
    cols.extend((
        (batch * k_max, torch.int32),                         # +0: action_ops
        (batch * k_max, torch.int32),                         # +1: action_groups
        (batch * k_max * V8_ACTION_REF_SLOTS, torch.int32),   # +2: action_refs
        (batch * k_max * V8_ACTION_SCALAR_DIM, torch.float32),  # +3: action_scalars
        (batch, torch.int32),                                 # +4: decision_scene_kinds
        (batch, torch.int32),                                 # +5: summary_indices
        (batch, torch.float32),                               # +6: draws
    ))
    return tuple(cols), action_off


def run_backbone(
    model: SamplingPolicy,
    tokens: torch.Tensor,
    cu_seq: torch.Tensor,
    char_meta: _GraphExperts | None,
) -> torch.Tensor:
    """Return normalized FP32 context in packed scene order using 32x32 Triton static attention."""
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
        tokens,
        attention,
        compute_dtype=model.entities.compute_dtype,
        normalize=True,
        layer_order=model._actor_order,
        grouped_slice_meta=char_meta,
    )


@dataclass(slots=True)
class _Host:
    inputs: torch.Tensor
    results: torch.Tensor
    done: torch.cuda.Event
    views: tuple[NDArray[np.int32] | NDArray[np.float32], ...]
    busy: bool = False

    @classmethod
    def allocate(cls, layout: tuple[tuple[int, torch.dtype], ...], batch: int) -> _Host:
        total = sum(length for length, _ in layout)
        with cuda_capture_lock:
            inputs = torch.empty(total, dtype=torch.int32, device="cpu", pin_memory=True)
            results = torch.empty((2, batch), dtype=torch.float32, device="cpu", pin_memory=True)
            done = torch.cuda.Event()
        raw = inputs.numpy()
        views: list[NDArray[np.int32] | NDArray[np.float32]] = []
        offset = 0
        for length, dtype in layout:
            part = raw[offset : offset + length]
            views.append(part.view(np.float32) if dtype == torch.float32 else part)
            offset += length
        return cls(inputs, results, done, tuple(views))


@dataclass(slots=True)
class StaticRoot:
    spec: StaticActorBucketSpec
    host: _Host
    layout: tuple[tuple[int, torch.dtype], ...]
    action_off: int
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

    @property
    def valid_rows(self) -> int:
        return int(self.host.views[8][-1])

    def forward(self, model: SamplingPolicy, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pieces = inputs.split([length for length, _ in self.layout])
        cols = tuple(part.view(dtype) for part, (_, dtype) in zip(pieces, self.layout, strict=True))
        cap = self.spec.backbone_cap
        batch = self.spec.batch
        k_max = self.spec.action_k_cap

        cat_ids = cols[0].view(cap, V8_CAT_SLOTS)
        num_ids = cols[1].view(cap, V8_NUM_SLOTS)
        num_vals = cols[2].view(cap, V8_NUM_SLOTS)
        owner_tags = cols[3].view(cap, V8_TAG_SLOTS)
        owner_slots = cols[4].view(cap, V8_TAG_SLOTS)
        owner_pos = cols[5].view(cap, V8_TAG_SLOTS)
        summary_scene_kinds = cols[6]
        visible = cols[7]
        cu_seq = cols[8]

        char_meta = (
            _GraphExperts(cols[9], cols[10])
            if model.has_character_experts
            else None
        )
        tokens = model.entities(
            cat_ids, num_ids, num_vals, owner_tags, owner_slots, owner_pos, summary_scene_kinds,
        )
        context = run_backbone(model, tokens, cu_seq, char_meta)

        ao = self.action_off
        action_ops = cols[ao].view(batch, k_max)
        action_groups = cols[ao + 1].view(batch, k_max)
        action_refs = cols[ao + 2].view(batch, k_max, V8_ACTION_REF_SLOTS)
        action_scalars = cols[ao + 3].view(batch, k_max, V8_ACTION_SCALAR_DIM)
        decision_scene_kinds = cols[ao + 4]
        summary_indices = cols[ao + 5]
        draws_u = cols[ao + 6]

        scores = model.action_head.score_dense(
            context,
            action_ops=action_ops,
            action_groups=action_groups,
            action_refs=action_refs,
            action_scalars=action_scalars,
            decision_scene_kinds=decision_scene_kinds,
            summary_indices=summary_indices,
            compute_dtype=model.entities.compute_dtype,
            compute_entropy=False,
        )
        ordinals, selected = sample_dense_actions(scores.log_probs, draws_u)
        packed_draws = torch.stack((ordinals.float(), selected), dim=0)
        return packed_draws, context.index_select(0, visible)


@dataclass(slots=True)
class _Captured:
    graph: torch.cuda.CUDAGraph
    inputs: torch.Tensor
    outputs: tuple[torch.Tensor, torch.Tensor]


@dataclass(slots=True)
class InFlight:
    host: _Host
    entry: _Captured
    count: int = 0
    read_logps: bool = True
    context: torch.Tensor | None = None
    context_ready: torch.cuda.Event | None = None


_MAX_REGULAR_BATCH = DENSE_ACTION_BUCKET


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
        spec = _v8_bucket_layout(self.model, bucket)
        if spec is not None:
            self._layouts[bucket] = spec
        return spec

    def _graph_key(self, bucket: StaticActorBucketSpec) -> _GraphKey:
        return (-bucket.batch, bucket.backbone_cap, bucket.action_k_cap, tuple(self.model._actor_order))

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

    def release(self, root: StaticRoot) -> None:
        self._release_host(root.host)

    def prepare_native_batch(
        self, batch_obj: Any, *, greedy: bool = False,
    ) -> StaticRoot | None:
        """Pack a Rust PyActorBatch directly into a free V8 pinned _Host slab."""
        model = self.model
        n_items = len(batch_obj.slots)
        if (
            n_items == 0
            or n_items > _MAX_REGULAR_BATCH
            or not cuda_graph_enabled()
            or model._head_width > 64
            or model.entities.compute_dtype != torch.bfloat16
            or not model._frozen_cache_valid
        ):
            return None
        char_index: list[int] | dict[str, int] | None = None
        if model.has_character_experts:
            if not cuda_grouped_mm_enabled():
                return None
            char_index = _native_char_index_arg(_frozen_char_index(model))
        span = int(batch_obj.scene_span) + n_items
        max_scene_len = int(batch_obj.max_scene_len)
        max_actions = max((int(c) for c in batch_obj.action_counts), default=0)
        if max_scene_len > 256:
            return None
        replay_only = model.scene.graph_replay_only
        cache = model.scene._cuda_graphs
        skipped_uncaptured = False
        for bucket in ACTOR_GRAPH_BUCKETS:
            if n_items > bucket.batch or span > bucket.backbone_cap or max_actions > bucket.action_k_cap:
                continue
            if replay_only and self._graph_key(bucket) not in cache:
                skipped_uncaptured = True
                continue
            layout_spec = self._bucket_layout(bucket)
            if layout_spec is None:
                return None
            layout, action_off = layout_spec
            claimed = self._claim_host(bucket, layout)
            if claimed is None:
                return None
            host, slot_index = claimed
            ok = False
            try:
                ok = bool(batch_obj.pack_static_v8_into(
                    bucket.batch,
                    bucket.backbone_cap,
                    bucket.action_k_cap,
                    char_index,
                    greedy,
                    list(host.views),
                ))
            except BaseException:
                self._release_host(host)
                raise
            if not ok:
                self._release_host(host)
                continue
            return StaticRoot(bucket, host, layout, action_off, slot_index)
        if skipped_uncaptured:
            cache.fallbacks += 1
        return None

    def _capture_or_get(self, root: StaticRoot) -> _Captured | None:
        model = self.model
        cache = model.scene._cuda_graphs
        key = self._graph_key(root.spec)
        entry = cache.get(key)
        if entry is not None:
            return entry
        if cache.replay_only:
            cache.fallbacks += 1
            return None
        device = model.device
        stream = torch.cuda.current_stream(device)
        with torch.inference_mode():
            static_inputs = root.host.inputs.to(device, non_blocking=True)
            # Warmup once on current stream before capture so Triton/cuBLAS allocate workspaces cleanly.
            root.forward(model, static_inputs)
            graph = torch.cuda.CUDAGraph()
            with cuda_graph_capture(), torch.cuda.graph(
                graph, stream=stream, capture_error_mode="thread_local",
            ):
                outputs = root.forward(model, static_inputs)
        entry = _Captured(graph, static_inputs, outputs)
        cache.put(key, entry)
        return entry

    def launch_native(
        self,
        root: StaticRoot,
        count: int,
        *,
        capture_rows: int = 0,
        read_logps: bool = True,
    ) -> InFlight | None:
        try:
            entry = self._capture_or_get(root)
        except BaseException:
            self._release_host(root.host)
            raise
        if entry is None:
            self._release_host(root.host)
            return None
        try:
            with torch.inference_mode():
                entry.inputs.copy_(root.host.inputs, non_blocking=True)
                entry.graph.replay()
                draws, visible_ctx = entry.outputs
                root.host.results.copy_(draws, non_blocking=True)
                root.host.done.record()
                ctx_copy: torch.Tensor | None = None
                ctx_ready: torch.cuda.Event | None = None
                if capture_rows > 0:
                    ctx_copy = visible_ctx[:capture_rows].clone()
                    ctx_ready = torch.cuda.Event()
                    ctx_ready.record()
        except BaseException:
            self._release_host(root.host)
            raise
        self.model.scene._cuda_graphs.replays += 1
        return InFlight(
            root.host, entry, count=count, read_logps=read_logps, context=ctx_copy, context_ready=ctx_ready,
        )

    def finish_native(self, flight: InFlight) -> tuple[list[int], list[float] | None]:
        try:
            flight.host.done.synchronize()
            n = flight.count
            ords_f, lps_f = flight.host.results[:, :n].tolist()
            ordinals = [int(o) for o in ords_f]
            logps = [float(lp) for lp in lps_f] if flight.read_logps else None
            return ordinals, logps
        finally:
            self._release_host(flight.host)
