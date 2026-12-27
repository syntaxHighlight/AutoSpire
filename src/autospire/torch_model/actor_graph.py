"""Static root plans. Packing owns the next host slab while the Actor stream owns the current one."""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray
from torch import nn

from autospire.config import normalize_character_name
from autospire.engine.native import load_native_extension
from kernels.torch_device import DeviceColumns, cuda_capture_lock, cuda_graph_capture
from kernels.torch_scene_attention import varlen_self_attention

from .layers import (
    _cuda_grouped_mm_enabled,
    _GraphExperts,
    apply_qk_norm,
    cuda_graph_enabled,
    pack_static_grouped_slices,
)
from .sampling_policy import PreparedRootBatch, SamplingPolicy, _rle_scene_slices
from .scene_encoder import PreparedScene, _scene_bucket
from .static_actions import (
    fill_static_action_scene_kinds,
    prepare_actions_direct,
    sample_actions,
    static_actions_layout,
)
from .static_buckets import (
    ACTOR_GRAPH_BUCKETS,
    StaticActorBucketSpec,
    default_action_bucket,
    default_scene_bucket,
)

if TYPE_CHECKING:
    from autospire.representation.packing import PackedScenePlan, PreparedRecipeBatch
    from autospire.representation.recipe_steps import PreparedRecipeDecision

    from .visible_round import VisibleRound


def _frozen_char_index(model: SamplingPolicy) -> dict[str, int]:
    char_index = next(
        (
            block.compute_weights.frozen_ffn.char_index
            for block in model.scene.blocks
            if block.compute_weights is not None and block.compute_weights.frozen_ffn is not None
        ),
        None,
    )
    assert char_index is not None
    return char_index


def _frozen_scene_index(model: SamplingPolicy) -> dict[str, int]:
    scene_index = next(
        (
            block.compute_weights.frozen_scene_ffn.scene_index
            for block in model.scene.blocks
            if block.compute_weights is not None and block.compute_weights.frozen_scene_ffn is not None
        ),
        None,
    )
    assert scene_index is not None
    return scene_index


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

    def attention(
        qkv: torch.Tensor,
        q_norm: nn.RMSNorm | None = None,
        k_norm: nn.RMSNorm | None = None,
        *,
        inplace: bool = False,
    ) -> torch.Tensor:
        if q_norm is not None and k_norm is not None:
            qkv = apply_qk_norm(qkv, q_norm, k_norm, inplace=inplace)
        return varlen_self_attention(qkv, cu_seq, max_seqlen)

    return model.scene.packed(
        tokens, attention, compute_dtype=model.entities.compute_dtype, normalize=True,
        layer_order=model._actor_order,
        grouped_slice_meta=char_meta,
        grouped_scene_meta=scene_meta,
    )


def _try_install_actor_weights_fast(actor: SamplingPolicy, learner: SamplingPolicy) -> bool:
    if not actor._frozen_cache_valid or actor.entities.compute_dtype != torch.bfloat16:
        return False
    sources: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    projected: set[torch.Tensor] = set()
    for src, dst in zip(learner.scene.blocks, actor.scene.blocks, strict=True):
        weights = src.compute_weights
        if weights is None or weights.versions != src.projection_versions():
            # Initial install, restored checkpoint or an unpublished master edit.
            # No destination has been touched yet.
            return False
        qkv = dst.self_attention.qkv_proj.frozen_weight
        output = dst.self_attention.out_proj.frozen_weight
        assert qkv is not None and output is not None
        sources.extend(weights.attention.copies)
        targets.extend((qkv, output))
        projected.update(weights.attention.masters)
        for name, ffn in weights.ffns.items():
            sources.extend(ffn.copies)
            projected.update(ffn.masters)
            if name is None:
                for layer in (dst.feed_forward_in, dst.feed_forward_out):
                    assert layer.frozen_weight is not None
                    targets.append(layer.frozen_weight)
            else:
                assert dst.compute_weights is not None and dst.compute_weights.frozen_ffn is not None
                wi, wo = dst.compute_weights.frozen_ffn.for_character(name)
                targets.extend((wi, wo))
        if weights.scene_ffns is not None:
            assert dst.compute_weights is not None and dst.compute_weights.frozen_scene_ffn is not None
            for name, s_ffn in weights.scene_ffns.items():
                sources.extend(s_ffn.copies)
                projected.update(s_ffn.masters)
                wi, wo = dst.compute_weights.frozen_scene_ffn.for_scene(name)
                targets.extend((wi, wo))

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
    return True


@torch.no_grad()
def install_actor_weights(
    actor: SamplingPolicy, learner: SamplingPolicy, *, owner_tag_perm: torch.Tensor | None = None,
) -> None:
    """Update the dedicated inference Actor after waiting for the Learner's publication event.

    Graph replay and eager inference both read the frozen scene projections.
    Their FP32 masters remain Learner-only for this Actor's lifetime.
    """
    if type(actor) is not SamplingPolicy:
        raise TypeError(f"install_actor_weights expects a pure SamplingPolicy actor, got {type(actor).__name__}")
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
        self, model: SamplingPolicy, inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pieces = inputs.split([length for length, _ in self.layout])
        columns = tuple(part.view(dtype) for part, (_, dtype) in zip(pieces, self.layout, strict=True))
        indices, offsets, coefficients, edges, weights, gather, visible = columns[:7]
        entities = model.entities.encode_static(indices, offsets, coefficients)
        uploaded = DeviceColumns((self.scene.indices, self.scene.weights), (edges, weights))
        keys, cold, _ = model.scene_encoder.encode_scene_prepared(
            self.scene, entities, uploaded, static_pad_sentinel=True,
        )
        source = torch.cat((model.scene_summary.to(keys.dtype), keys, cold))
        tokens = source.index_select(0, gather)
        context = run_backbone(model, tokens, columns[7:self.backbone_end])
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


# Keep the normal map budget at 64 roots. The dense bucket (128) is allocated
# only when a dense batch overflows the regular static columns.
_MAX_REGULAR_BATCH = 64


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
        actions_layout = static_actions_layout(
            bucket.batch, scene_action_heads=self.model.has_scene_action_heads,
        )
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

    def _graph_key(self, bucket: StaticActorBucketSpec) -> tuple[int, int, tuple[int, ...], bool]:
        return (-bucket.batch, bucket.backbone_cap, tuple(self.model._actor_order), True)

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
        self, batch_obj: Any, *, greedy: bool = False,
    ) -> StaticRoot | None:
        """Pack a Rust PyActorBatch directly into a free pinned _Host slab."""
        model = self.model
        n_items = len(batch_obj.slots)
        if (n_items > _MAX_REGULAR_BATCH
                or not cuda_graph_enabled() or model._head_width > 64
                or model.entities.compute_dtype != torch.bfloat16
                or not model._frozen_cache_valid):
            return None
        char_index: dict[str, int] | None = None
        if model.has_character_experts:
            if not _cuda_grouped_mm_enabled():
                return None
            char_index = {
                normalize_character_name(k): v
                for k, v in _frozen_char_index(model).items()
            }
        scene_index: dict[str, int] | None = None
        if model.has_scene_experts:
            if not _cuda_grouped_mm_enabled():
                return None
            scene_index = _frozen_scene_index(model)
        size = int(batch_obj.total_terms)
        total_rows = int(batch_obj.total_rows)
        span = int(batch_obj.scene_span) + n_items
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
                        scene_spec.cold_group_cap,
                        scene_spec.cold_member_cap,
                    ),
                    (act_spec.action_cap, act_spec.operand_cap),
                    char_index,
                    greedy,
                    list(host.views),
                    backbone_end,
                )
                if ok and (scene_index is not None or model.has_scene_action_heads):
                    raw_scene_kinds = batch_obj.scene_kinds
                    if scene_index is not None and n_items:
                        cu_seq = host.views[7]
                        if char_index is not None:
                            chars = batch_obj.characters
                            cids = [char_index[normalize_character_name(c)] for c in chars]
                            order = sorted(range(n_items), key=lambda i: (cids[i], int(raw_scene_kinds[i])))
                        else:
                            order = list(range(n_items))
                        spans_in_order = [(int(cu_seq[p]), int(cu_seq[p + 1])) for p in range(n_items)]
                        ordered_scenes = [model.resolve_scene(int(raw_scene_kinds[idx])) for idx in order]
                        scene_slices = _rle_scene_slices(spans_in_order, ordered_scenes)
                        scene_off = 10 if char_index is not None else 8
                        pack_static_grouped_slices(
                            scene_slices, scene_index, bucket_len=bucket.backbone_cap,
                            out=(host.views[scene_off], host.views[scene_off + 1]),
                        )
                    if model.has_scene_action_heads:
                        fill_static_action_scene_kinds(
                            host.views[backbone_end + 2], raw_scene_kinds, host.views[backbone_end + 4],
                        )
            except BaseException:
                self._release_host(host)
                raise
            if not ok:
                self._release_host(host)
                continue
            scene = replace(_scene_bucket(bucket.scene_rows), indices=host.views[3], weights=host.views[4])
            return StaticRoot(bucket, scene, host, layout, backbone_end, slot_index=turn)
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
                root.scene.starts[-1], rows,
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

    def _capture(self, root: StaticRoot) -> _Captured:
        device = self.model.device
        stream = torch.cuda.current_stream(device)
        inputs = root.host.inputs.to(device, non_blocking=True)
        root.forward(self.model, inputs)
        graph = torch.cuda.CUDAGraph()
        with cuda_graph_capture(), torch.cuda.graph(
            graph, stream=stream, capture_error_mode="thread_local"
        ):
            outputs = root.forward(self.model, inputs)
        return _Captured(graph, inputs, outputs)

    @torch.inference_mode()
    def _replay_plan(
        self, plan: StaticRoot, on_visible: Callable[[torch.Tensor], None] | None,
        *, read_logps: bool = True,
    ) -> _Captured | None:
        model = self.model
        cache = model.scene._cuda_graphs
        key = self._graph_key(plan.spec)
        host = plan.host
        entry: _Captured | None = cache.get(key)
        if entry is None:
            if model.scene.graph_replay_only:
                cache.fallbacks += 1
                self._release_host(host)
                return None
            try:
                entry = self._capture(plan)
            except BaseException:
                self._release_host(host)
                raise
            cache.put(key, entry)
        try:
            entry.inputs.copy_(host.inputs, non_blocking=True)
            entry.graph.replay()
            draws, visible = entry.outputs
            if read_logps:
                host.results.copy_(draws, non_blocking=True)
            else:
                # The sampler marks invalid probabilities with a negative ordinal.
                host.results[0].copy_(draws[0], non_blocking=True)
            host.done.record()
            if on_visible is not None:
                on_visible(visible)
        except BaseException:
            self._release_host(host)
            raise
        return entry

    @torch.inference_mode()
    def launch(
        self, plan: StaticRoot, items: Sequence[PreparedRecipeDecision],
        visible_round: VisibleRound | None,
    ) -> InFlight | None:
        on_visible = None if visible_round is None else lambda visible: visible_round.append(items, visible)
        entry = self._replay_plan(plan, on_visible)
        return None if entry is None else InFlight(host=plan.host, entry=entry, items=items)

    def finish(self, in_flight: InFlight) -> list[tuple[int, float, PreparedRecipeDecision]]:
        try:
            in_flight.host.done.synchronize()
            items = in_flight.items
            ordinals, logps = in_flight.host.results[:, :len(items)].tolist()
            return [(int(ordinals[i]), logps[i], item) for i, item in enumerate(items)]
        finally:
            self._release_host(in_flight.host)

    def sample(
        self, plan: StaticRoot, items: Sequence[PreparedRecipeDecision],
        visible_round: VisibleRound | None,
    ) -> list[tuple[int, float, PreparedRecipeDecision]] | None:
        in_flight = self.launch(plan, items, visible_round)
        if in_flight is None:
            return None
        return self.finish(in_flight)

    @torch.inference_mode()
    def launch_native(
        self, plan: StaticRoot, visible_keys: Sequence[int], token_counts: Sequence[int],
        visible_round: VisibleRound | None, read_logps: bool = True,
    ) -> InFlight | None:
        on_visible = (
            None if visible_round is None
            else lambda visible: visible_round.append_keys(visible_keys, token_counts, visible)
        )
        entry = self._replay_plan(plan, on_visible, read_logps=read_logps)
        return None if entry is None else InFlight(
            host=plan.host, entry=entry, count=len(visible_keys), read_logps=read_logps,
        )

    def finish_native(self, in_flight: InFlight) -> tuple[list[int], list[float] | None]:
        try:
            in_flight.host.done.synchronize()
            if not in_flight.read_logps:
                return [int(o) for o in in_flight.host.results[0, :in_flight.count].tolist()], None
            ordinals, logps = in_flight.host.results[:, :in_flight.count].tolist()
            return [int(o) for o in ordinals], [float(lp) for lp in logps]
        finally:
            self._release_host(in_flight.host)
