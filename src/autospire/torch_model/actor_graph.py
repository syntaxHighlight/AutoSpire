"""Static root plans. Packing owns the next host slab while the Actor stream owns the current one."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from numpy.typing import NDArray

from autospire.engine.native import load_native_extension
from kernels.torch_device import DeviceColumns, cuda_capture_lock, cuda_graph_capture
from kernels.torch_scene_attention import varlen_self_attention

from .layers import (
    _cuda_grouped_mm_enabled,
    _GraphExperts,
    cuda_graph_enabled,
    pack_static_grouped_slices,
)
from .recipe_policy import PreparedRootBatch, RecipePolicy
from .scene_encoder import PreparedScene, _scene_bucket
from .static_actions import DENSE_ACTION_BUCKET, prepare_actions_direct, sample_actions, static_actions_layout
from .static_buckets import default_action_bucket, default_scene_bucket

if TYPE_CHECKING:
    from autospire.representation.packing import PackedScenePlan, PreparedRecipeBatch
    from autospire.representation.recipe_steps import PreparedRecipeDecision

    from .visible_round import VisibleRound


def static_backbone_layout(
    model: RecipePolicy, batch: int, capacity: int,
) -> tuple[tuple[int, torch.dtype], ...] | None:
    base = ((batch + 1, torch.int32),)
    if not model.has_character_experts:
        return base
    if not _cuda_grouped_mm_enabled() or not model._frozen_cache_valid:
        return None
    char_index = next(
        (
            block.compute_weights.frozen_ffn.char_index
            for block in model.scene.blocks
            if block.compute_weights is not None and block.compute_weights.frozen_ffn is not None
        ),
        None,
    )
    assert char_index is not None
    return (*base, (capacity, torch.int32), (len(char_index), torch.int32))


def prepare_backbone(
    model: RecipePolicy, plan: PackedScenePlan, batch: int, capacity: int,
    *, out: tuple[NDArray[np.int32], ...] | None = None,
) -> tuple[NDArray[np.int32], ...] | None:
    """Pack a single cu_seqlens column (and optional expert routing) for varlen_attn."""
    if len(plan.starts) > batch + 1 or plan.starts[-1] > capacity or not model._frozen_cache_valid:
        return None
    if model.has_character_experts and not _cuda_grouped_mm_enabled():
        return None
    max_scene_len = max((stop - start for start, stop in pairwise(plan.starts)), default=0)
    if max_scene_len > min(capacity, 256):
        return None
    cu_seq = np.empty(batch + 1, dtype=np.int32) if out is None else out[0]
    n_starts = len(plan.starts)
    cu_seq[:n_starts] = plan.starts
    cu_seq[n_starts:] = plan.starts[-1]
    if not model.has_character_experts:
        return (cu_seq,)
    char_index = next(
        (
            block.compute_weights.frozen_ffn.char_index
            for block in model.scene.blocks
            if block.compute_weights is not None and block.compute_weights.frozen_ffn is not None
        ),
        None,
    )
    assert char_index is not None
    group_out = None if out is None else (out[1], out[2])
    groups, experts = pack_static_grouped_slices(
        plan.character_slices, char_index, bucket_len=capacity, out=group_out,
    )
    return cu_seq, groups, experts


def run_backbone(model: RecipePolicy, tokens: torch.Tensor, columns: tuple[torch.Tensor, ...]) -> torch.Tensor:
    """Return normalized FP32 context in packed scene order, including tail capacity."""
    cu_seq, *routing = columns
    max_seqlen = min(len(tokens), 256)
    grouped_meta = _GraphExperts(*routing) if routing else None

    def attention(qkv: torch.Tensor) -> torch.Tensor:
        return varlen_self_attention(qkv, cu_seq, max_seqlen)

    return model.scene.packed(
        tokens, attention, compute_dtype=model.entities.compute_dtype, normalize=True,
        layer_order=model._actor_order,
        grouped_slice_meta=grouped_meta,
    )


@torch.no_grad()
def install_actor_weights(actor: RecipePolicy, learner: RecipePolicy) -> None:
    """Update the dedicated inference Actor after waiting for the Learner's publication event.

    Graph replay and eager inference both read the frozen scene projections.
    Their FP32 masters remain Learner-only for this Actor's lifetime.
    """
    if not actor._frozen_cache_valid or actor.entities.compute_dtype != torch.bfloat16:
        actor.load_weights(learner.state_dict())
        return
    sources: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    projected: set[torch.Tensor] = set()
    scene_pairs = list(zip(learner.scene.blocks, actor.scene.blocks, strict=True))
    critic_pairs = list(zip(learner.critic.transformer.blocks, actor.critic.transformer.blocks, strict=True))
    # On CPU, CriticHead only publishes blocks[:-1]; on CUDA all Critic blocks are published.
    active_critic_pairs = critic_pairs if actor.device.type == "cuda" else critic_pairs[:-1]
    for src, dst in (*scene_pairs, *active_critic_pairs):
        weights = src.compute_weights
        if weights is None or weights.versions != src.projection_versions():
            # Initial install, restored checkpoint or an unpublished master edit.
            # No destination has been touched yet.
            actor.load_weights(learner.state_dict())
            return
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

    cache_key = id(learner)
    cached_remaining: tuple[int, list[torch.Tensor], list[torch.Tensor]] | None = getattr(actor, "_remaining_copy_cache", None)
    if cached_remaining is not None and cached_remaining[0] == cache_key:
        rem_dst, rem_src = cached_remaining[1], cached_remaining[2]
    else:
        state = actor.state_dict(keep_vars=True)
        remaining = {key: p for key, p in learner.state_dict(keep_vars=True).items() if p not in projected}
        rem_dst = [state[key] for key in remaining]
        rem_src = list(remaining.values())
        object.__setattr__(actor, "_remaining_copy_cache", (cache_key, rem_dst, rem_src))
    if rem_dst:
        torch._foreach_copy_(rem_dst, rem_src)
    if targets:
        torch._foreach_copy_(targets, sources)
    actor.scene_encoder.set_owner_tag_perm(learner.scene_encoder.owner_tag_perm)
    actor._publish_non_scene_weights(publish_critic_blocks=False)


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
    batch: int
    scene: PreparedScene
    host: _Host
    layout: tuple[tuple[int, torch.dtype], ...]
    backbone_end: int
    slot_index: int = 0

    def forward(
        self, model: RecipePolicy, inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pieces = inputs.split([length for length, _ in self.layout])
        columns = tuple(part.view(dtype) for part, (_, dtype) in zip(pieces, self.layout, strict=True))
        indices, offsets, coefficients, edges, weights, gather, visible = columns[:7]
        entities = model.entities.encode_static(indices, offsets, coefficients)
        uploaded = DeviceColumns((self.scene.indices, self.scene.weights), (edges, weights))
        keys, cold, _ = model.scene_encoder.encode_scene_prepared(self.scene, entities, uploaded)
        source = torch.cat((model.scene_summary.float(), keys.float(), cold.float()))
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


# Keep the normal map budget at 64 roots. The last bucket is allocated
# only when a dense batch overflows the regular static columns.
_REGULAR_BUCKETS = (4, 8, 16, 24, 32, 48, 64)
_ACTOR_GRAPH_BUCKETS = (*_REGULAR_BUCKETS, DENSE_ACTION_BUCKET)
_SCENE_ROWS_PER_ROOT = 96


class _BucketOverflow:
    pass


_BUCKET_OVERFLOW = _BucketOverflow()


class ActorGraphs:
    def __init__(self, model: RecipePolicy, *, host_slots: int = 4) -> None:
        self.model = model
        self._host_slots = max(2, host_slots)
        self._hosts: dict[int, tuple[_Host, ...]] = {}
        self._layouts: dict[int, tuple[tuple[tuple[int, torch.dtype], ...], int]] = {}
        self._turn: dict[int, int] = {}
        self._slot_lock = threading.Lock()

    def _bucket_layout(self, batch: int) -> tuple[tuple[tuple[int, torch.dtype], ...], int] | None:
        cached = self._layouts.get(batch)
        if cached is not None:
            return cached
        rows, terms = batch * _SCENE_ROWS_PER_ROOT, batch * 1536
        shape = _scene_bucket(rows)
        backbone_layout = static_backbone_layout(self.model, batch, batch * 64)
        if backbone_layout is None:
            return None
        actions_layout = static_actions_layout(batch)
        layout = (
            (terms, torch.int32),
            (rows + 1, torch.int32),
            (terms, torch.float32),
            (sum(shape.lengths), torch.int32),
            (sum(shape.sizes), torch.float32),
            (batch * 64, torch.int32),
            (batch * 64, torch.int32),
            *backbone_layout,
            *actions_layout,
        )
        backbone_end = 7 + len(backbone_layout)
        spec = (layout, backbone_end)
        self._layouts[batch] = spec
        return spec

    def _graph_key(self, batch: int) -> tuple[int, int, tuple[int, ...], bool]:
        return (-batch, 0, tuple(self.model._actor_order), True)

    def prepare(self, root: PreparedRootBatch) -> StaticRoot | None:
        model = self.model
        n_items = len(root.plan.output_spans)
        if (n_items > _REGULAR_BUCKETS[-1]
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
        for batch in _ACTOR_GRAPH_BUCKETS:
            if (n_items > batch or size > batch * 1536
                    or total_rows >= batch * _SCENE_ROWS_PER_ROOT or span > batch * 64):
                continue
            if replay_only and self._graph_key(batch) not in cache:
                skipped_uncaptured = True
                continue
            prepared = self._prepare_bucket(root, parts, batch)
            if isinstance(prepared, _BucketOverflow):
                continue
            return prepared
        if skipped_uncaptured:
            cache.fallbacks += 1
        return None

    def _claim_host(
        self, batch: int, layout: tuple[tuple[int, torch.dtype], ...],
    ) -> tuple[_Host, int] | None:
        with self._slot_lock:
            if batch not in self._hosts:
                self._hosts[batch] = tuple(_Host.allocate(layout, batch) for _ in range(self._host_slots))
                self._turn[batch] = 0
            hosts = self._hosts[batch]
            start = self._turn[batch]
            for offset in range(self._host_slots):
                idx = (start + offset) % self._host_slots
                if not hosts[idx].busy:
                    hosts[idx].busy = True
                    self._turn[batch] = (idx + 1) % self._host_slots
                    return hosts[idx], idx
        return None

    def prepare_native_batch(
        self, batch_obj: Any, *, greedy: bool = False,
    ) -> StaticRoot | None:
        """Pack a Rust PyActorBatch directly into a free pinned _Host slab."""
        model = self.model
        n_items = len(batch_obj.slots)
        if (n_items > _REGULAR_BUCKETS[-1]
                or not cuda_graph_enabled() or model._head_width > 64
                or model.entities.compute_dtype != torch.bfloat16
                or not model._frozen_cache_valid):
            return None
        char_index: dict[str, int] | None = None
        if model.has_character_experts:
            if not _cuda_grouped_mm_enabled():
                return None
            raw_char_index = next(
                (
                    block.compute_weights.frozen_ffn.char_index
                    for block in model.scene.blocks
                    if block.compute_weights is not None and block.compute_weights.frozen_ffn is not None
                ),
                None,
            )
            assert raw_char_index is not None
            char_index = {
                k.strip().upper().removeprefix("CHARACTER."): v
                for k, v in raw_char_index.items()
            }
        size = int(batch_obj.total_terms)
        total_rows = int(batch_obj.total_rows)
        span = int(batch_obj.scene_span)
        replay_only = model.scene.graph_replay_only
        cache = model.scene._cuda_graphs
        skipped_uncaptured = False
        for b in _ACTOR_GRAPH_BUCKETS:
            if (n_items > b or size > b * 1536
                    or total_rows >= b * _SCENE_ROWS_PER_ROOT or span > b * 64):
                continue
            if replay_only and self._graph_key(b) not in cache:
                skipped_uncaptured = True
                continue
            spec = self._bucket_layout(b)
            if spec is None:
                return None
            layout, backbone_end = spec
            claimed = self._claim_host(b, layout)
            if claimed is None:
                return None
            host, turn = claimed
            rows = b * _SCENE_ROWS_PER_ROOT
            scene_spec = default_scene_bucket(rows)
            act_spec = default_action_bucket(b)
            try:
                ok = batch_obj.pack_static_into(
                    b,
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
            except BaseException:
                with self._slot_lock:
                    host.busy = False
                raise
            if not ok:
                with self._slot_lock:
                    host.busy = False
                continue
            scene = replace(_scene_bucket(rows), indices=host.views[3], weights=host.views[4])
            return StaticRoot(b, scene, host, layout, backbone_end, slot_index=turn)
        if skipped_uncaptured:
            cache.fallbacks += 1
        return None

    def _prepare_bucket(
        self, root: PreparedRootBatch, parts: Sequence[PreparedRecipeBatch], batch: int,
    ) -> StaticRoot | _BucketOverflow | None:
        model = self.model
        rows = batch * _SCENE_ROWS_PER_ROOT
        spec = self._bucket_layout(batch)
        if spec is None:
            return None
        layout, backbone_end = spec
        # Multi-worker CPU packing claims a free host slab under _slot_lock;
        # GPU sample() releases it after done.synchronize() + readback.
        with self._slot_lock:
            if batch not in self._hosts:
                self._hosts[batch] = tuple(_Host.allocate(layout, batch) for _ in range(self._host_slots))
                self._turn[batch] = 0
            hosts = self._hosts[batch]
            start = self._turn[batch]
            turn = -1
            for offset in range(self._host_slots):
                idx = (start + offset) % self._host_slots
                if not hosts[idx].busy:
                    turn = idx
                    break
            if turn < 0:
                return None
            host = hosts[turn]
            host.busy = True
            self._turn[batch] = (turn + 1) % self._host_slots

        try:
            views = host.views
            assert root.raw_scene_layouts is not None and root.raw_action_items is not None
            scene = model.scene_encoder.prepare_static_into(
                root.raw_scene_layouts, rows, (views[3], views[4]),
            )
            if scene is None:
                with self._slot_lock:
                    host.busy = False
                return _BUCKET_OVERFLOW
            assert scene.indices is not None and scene.weights is not None
            actions = prepare_actions_direct(
                root.raw_action_items, root.scene.starts, root.plan.output_spans,
                model._entity_offset, root.sampling.uniforms, root.sampling.width, batch,
                out=views[backbone_end:],
            )
            if actions is None:
                with self._slot_lock:
                    host.busy = False
                return _BUCKET_OVERFLOW
            backbone = prepare_backbone(model, root.plan, batch, batch * 64, out=views[7:backbone_end])
            if backbone is None:
                with self._slot_lock:
                    host.busy = False
                return _BUCKET_OVERFLOW
            ext = load_native_extension()
            part_args = [(p.offsets, p.indices, p.coefficients) for p in parts]
            if not ext.pack_static_entities_and_gathers_into(
                part_args, root.plan.gather, root.plan.output_spans,
                root.scene.starts[-1], rows,
                views[0], views[1], views[2], views[5], views[6],
            ):
                with self._slot_lock:
                    host.busy = False
                return _BUCKET_OVERFLOW
        except BaseException:
            with self._slot_lock:
                host.busy = False
            raise
        return StaticRoot(batch, scene, host, layout, backbone_end, slot_index=turn)

    def release(self, plan: StaticRoot) -> None:
        with self._slot_lock:
            plan.host.busy = False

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
    def launch(
        self, plan: StaticRoot, items: Sequence[PreparedRecipeDecision],
        visible_round: VisibleRound | None,
    ) -> InFlight | None:
        model = self.model
        cache = model.scene._cuda_graphs
        key = self._graph_key(plan.batch)
        host = plan.host
        entry: _Captured | None = cache.get(key)
        if entry is None:
            if model.scene.graph_replay_only:
                cache.fallbacks += 1
                with self._slot_lock:
                    host.busy = False
                return None
            try:
                entry = self._capture(plan)
            except BaseException:
                with self._slot_lock:
                    host.busy = False
                raise
            cache.put(key, entry)
        try:
            entry.inputs.copy_(host.inputs, non_blocking=True)
            entry.graph.replay()
            draws, visible = entry.outputs
            if visible_round is not None:
                visible_round.append(items, visible)
            host.results.copy_(draws, non_blocking=True)
            host.done.record()
        except BaseException:
            with self._slot_lock:
                host.busy = False
            raise
        return InFlight(host=host, entry=entry, items=items)

    def finish(self, in_flight: InFlight) -> list[tuple[int, float, PreparedRecipeDecision]]:
        try:
            in_flight.host.done.synchronize()
            items = in_flight.items
            ordinals, logps = in_flight.host.results[:, :len(items)].tolist()
            return [(int(ordinals[i]), logps[i], item) for i, item in enumerate(items)]
        finally:
            with self._slot_lock:
                in_flight.host.busy = False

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
        visible_round: VisibleRound | None,
    ) -> InFlight | None:
        model = self.model
        cache = model.scene._cuda_graphs
        key = self._graph_key(plan.batch)
        host = plan.host
        entry: _Captured | None = cache.get(key)
        if entry is None:
            if model.scene.graph_replay_only:
                cache.fallbacks += 1
                with self._slot_lock:
                    host.busy = False
                return None
            try:
                entry = self._capture(plan)
            except BaseException:
                with self._slot_lock:
                    host.busy = False
                raise
            cache.put(key, entry)
        try:
            entry.inputs.copy_(host.inputs, non_blocking=True)
            entry.graph.replay()
            draws, visible = entry.outputs
            if visible_round is not None:
                visible_round.append_keys(visible_keys, token_counts, visible)
            host.results.copy_(draws, non_blocking=True)
            host.done.record()
        except BaseException:
            with self._slot_lock:
                host.busy = False
            raise
        return InFlight(host=host, entry=entry, count=len(visible_keys))

    def finish_native(self, in_flight: InFlight) -> tuple[list[int], list[float]]:
        try:
            in_flight.host.done.synchronize()
            ordinals, logps = in_flight.host.results[:, :in_flight.count].tolist()
            return [int(o) for o in ordinals], [float(lp) for lp in logps]
        finally:
            with self._slot_lock:
                in_flight.host.busy = False
