"""Static root plans. Packing owns the next host slab while the Actor stream owns the current one."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from numpy.typing import NDArray

from autospire.engine.native_ext import load_native_extension
from kernels.torch_device import DeviceColumns, cuda_capture_lock, cuda_graph_capture

from .history import HistoryPool
from .layers import cuda_graph_enabled
from .recipe_policy import PreparedRootBatch, RecipePolicy, RecipePolicyDecision
from .scene_encoder import PreparedScene, _scene_bucket, pad_scene
from .static_actions import prepare_actions, prepare_actions_direct, sample_actions, static_actions_layout
from .static_backbone import prepare_backbone, run_backbone, static_backbone_layout
from .static_history import (
    advance_static_history,
    prepare_static_history,
    prepare_static_history_direct,
    static_history_layout,
)

if TYPE_CHECKING:
    from autospire.representation.packing import PreparedRecipeBatch
    from autospire.representation.recipe_steps import PreparedRecipeDecision

    from .visible_round import VisibleRound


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
    history_end: int
    backbone_end: int
    slot_index: int = 0

    def forward(
        self, model: RecipePolicy, pool: HistoryPool, inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pieces = inputs.split([length for length, _ in self.layout])
        columns = tuple(part.view(dtype) for part, (_, dtype) in zip(pieces, self.layout, strict=True))
        slots, indices, offsets, coefficients, edges, weights, gather, visible = columns[:8]
        history = advance_static_history(model, pool, slots, columns[8:self.history_end])
        entities = model.entities.encode_static(indices, offsets, coefficients)
        uploaded = DeviceColumns((self.scene.indices, self.scene.weights), (edges, weights))
        keys, _ = model.scene_encoder.encode_prepared(self.scene, entities, uploaded)
        source = torch.cat((model.scene_summary.float(), history, keys.float()))
        tokens = source.index_select(0, gather)
        context = run_backbone(model, tokens, columns[self.history_end:self.backbone_end])
        draws = sample_actions(model, context, keys, columns[self.backbone_end:])
        return draws, context, keys, context.index_select(0, visible)


@dataclass(slots=True)
class _Captured:
    graph: torch.cuda.CUDAGraph
    inputs: torch.Tensor
    outputs: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    pool: HistoryPool


@dataclass(slots=True)
class InFlight:
    host: _Host
    entry: _Captured
    continuations: dict[int, tuple[torch.Tensor, torch.Tensor]]
    items: Sequence[PreparedRecipeDecision]


def _gathers(
    root: PreparedRootBatch, slots: int, batch: int,
    *, out: tuple[NDArray[np.int32], NDArray[np.int32]] | None = None,
) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    plan = root.plan
    n = len(plan.output_spans)
    if out is None:
        gather = np.zeros(batch * 64, dtype=np.int32)
        visible = np.zeros_like(gather)
    else:
        gather, visible = out
        gather.fill(0)
        visible.fill(0)
    source = gather[:len(plan.gather)]
    source[:] = plan.gather
    source[source >= 1 + slots * n] += (batch - n) * slots
    # Experts reorder entire scenes. Undo that permutation and skip History
    # tokens before committing the public view to this round's Critic.
    cursor = 0
    for start, stop in plan.output_spans:
        visible[cursor] = start
        length = stop - start - slots
        visible[cursor + 1:cursor + length] = np.arange(start + 1 + slots, stop, dtype=np.int32)
        cursor += length
    return gather, visible


_ACTOR_GRAPH_BUCKETS = (4, 8, 16, 24, 32, 48, 64)


class _BucketOverflow:
    pass


_BUCKET_OVERFLOW = _BucketOverflow()


class ActorGraphs:
    def __init__(self, model: RecipePolicy, concurrency: int, *, host_slots: int = 4) -> None:
        self.model = model
        self.pool = HistoryPool(model.history, concurrency)
        self._host_slots = max(2, host_slots)
        self._hosts: dict[int, tuple[_Host, ...]] = {}
        self._layouts: dict[int, tuple[tuple[tuple[int, torch.dtype], ...], int, int]] = {}
        self._turn: dict[int, int] = {}
        self._slot_lock = threading.Lock()

    def _bucket_layout(self, batch: int) -> tuple[tuple[tuple[int, torch.dtype], ...], int, int] | None:
        cached = self._layouts.get(batch)
        if cached is not None:
            return cached
        rows, terms = batch * 96, batch * 1536
        shape = _scene_bucket(rows)
        backbone_layout = static_backbone_layout(self.model, batch, batch * 64)
        if backbone_layout is None:
            return None
        history_layout = static_history_layout(batch)
        actions_layout = static_actions_layout(batch)
        layout = (
            (batch, torch.int32),
            (terms, torch.int32),
            (rows + 1, torch.int32),
            (terms, torch.float32),
            (sum(shape.lengths), torch.int32),
            (sum(shape.sizes), torch.float32),
            (batch * 64, torch.int32),
            (batch * 64, torch.int32),
            *history_layout,
            *backbone_layout,
            *actions_layout,
        )
        history_end = 8 + len(history_layout)
        backbone_end = history_end + len(backbone_layout)
        spec = (layout, history_end, backbone_end)
        self._layouts[batch] = spec
        return spec

    def _graph_key(self, batch: int) -> tuple[int, int, tuple[int, ...], bool, int]:
        return (-batch, 0, tuple(self.model._actor_order), True, self.pool.latest.data_ptr())

    def prepare(self, root: PreparedRootBatch, slots: Sequence[int], *, dedicated: bool = False) -> StaticRoot | None:
        model = self.model
        if (not model.scene.allow_cuda_graphs or not cuda_graph_enabled() or model._head_width > 64
                or model.entities.compute_dtype != torch.bfloat16):
            return None
        parts = root.entities if isinstance(root.entities, tuple) else (root.entities,)
        size = sum(part.indices.size for part in parts)
        total_rows = sum(part.row_count for part in parts)
        span = root.plan.starts[-1]
        replay_only = model.scene.graph_replay_only
        cache = model.scene._cuda_graphs
        skipped_uncaptured = False
        for batch in _ACTOR_GRAPH_BUCKETS:
            if len(slots) > batch or size > batch * 1536 or total_rows >= batch * 96 or span > batch * 64:
                continue
            if replay_only and self._graph_key(batch) not in cache:
                skipped_uncaptured = True
                continue
            prepared = self._prepare_bucket(root, slots, parts, size, batch, dedicated=dedicated)
            if isinstance(prepared, _BucketOverflow):
                continue
            return prepared
        if skipped_uncaptured:
            cache.fallbacks += 1
        return None

    def _prepare_bucket(
        self, root: PreparedRootBatch, slots: Sequence[int], parts: Sequence[PreparedRecipeBatch],
        size: int, batch: int, *, dedicated: bool,
    ) -> StaticRoot | _BucketOverflow | None:
        model = self.model
        rows = batch * 96
        # Dedicated reference replays can also supply one pre-packed slab.
        spec = self._bucket_layout(batch)
        if spec is None:
            return None
        layout, history_end, backbone_end = spec
        if dedicated:
            # Offline benchmarks keep many independently replayable batches.
            host = _Host.allocate(layout, batch)
            turn = 0
        else:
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
            if root.raw_scene_layouts is not None:
                scene = model.scene_encoder.prepare_static_into(
                    root.raw_scene_layouts, rows, (views[4], views[5]),
                )
            else:
                scene = pad_scene(root.scene, rows, out=(views[4], views[5]))
            if scene is None:
                if not dedicated:
                    with self._slot_lock:
                        host.busy = False
                return _BUCKET_OVERFLOW
            assert scene.indices is not None and scene.weights is not None
            if root.raw_action_items is not None:
                actions = prepare_actions_direct(
                    root.raw_action_items, root.scene.starts, root.plan.output_spans,
                    model._entity_offset, root.sampling.uniforms, root.sampling.width, batch,
                    out=views[backbone_end:],
                )
            else:
                actions = prepare_actions(root, batch, out=views[backbone_end:])
            if actions is None:
                if not dedicated:
                    with self._slot_lock:
                        host.busy = False
                return _BUCKET_OVERFLOW
            backbone = prepare_backbone(model, root.plan, batch, batch * 64, out=views[history_end:backbone_end])
            if backbone is None:
                if not dedicated:
                    with self._slot_lock:
                        host.busy = False
                return _BUCKET_OVERFLOW
            if root.raw_settled is not None:
                history = prepare_static_history_direct(root.raw_settled, batch, out=views[8:history_end])
            else:
                records = root.history.records if root.history is not None else None
                history = prepare_static_history(root.settled, batch, records=records, out=views[8:history_end])
            if history is None:
                if not dedicated:
                    with self._slot_lock:
                        host.busy = False
                return _BUCKET_OVERFLOW
            packed_entities_and_gathers = False
            ext = load_native_extension()
            if all(
                p.offsets.dtype == np.uint32 and p.indices.dtype == np.uint32
                and p.offsets.flags.c_contiguous and p.indices.flags.c_contiguous
                and (p.coefficients is None or (p.coefficients.dtype == np.float32 and p.coefficients.flags.c_contiguous))
                for p in parts
            ):
                slots_arr = np.asarray(slots, dtype=np.int32)
                part_args = [(p.offsets, p.indices, p.coefficients) for p in parts]
                packed_entities_and_gathers = bool(ext.pack_static_entities_and_gathers_into(
                    slots_arr, part_args, root.plan.gather, root.plan.output_spans,
                    model.history.slots, batch,
                    views[0], views[1], views[2], views[3], views[6], views[7],
                ))
            if not packed_entities_and_gathers:
                _gathers(root, model.history.slots, batch, out=(views[6], views[7]))

                # Write the largest CSR directly into the reusable host allocation.
                # No kernel reads beyond offsets[-1], even if old terms remain there.
                slot_view, indices, offsets, weights = views[0], views[1], views[2], views[3]
                slot_view[:len(slots)] = slots
                slot_view[len(slots):batch] = -1
                row = term = 0
                for part in parts:
                    stop = term + part.indices.size
                    end = row + part.row_count
                    indices[term:stop] = part.indices
                    weights[term:stop] = 1 if part.coefficients is None else part.coefficients
                    # Prepared offsets are zero-based. Widen before adding the
                    # displacement so a narrow wire column cannot wrap.
                    np.add(part.offsets[:-1], np.int32(term), out=offsets[row:end])
                    row, term = end, stop
                offsets[row:] = size
        except BaseException:
            if not dedicated:
                with self._slot_lock:
                    host.busy = False
            raise
        return StaticRoot(batch, scene, host, layout, history_end, backbone_end, slot_index=turn)

    def release(self, plan: StaticRoot) -> None:
        with self._slot_lock:
            plan.host.busy = False

    def _capture(self, root: StaticRoot) -> _Captured:
        device = self.model.device
        stream = torch.cuda.current_stream(device)
        inputs = root.host.inputs.to(device, non_blocking=True)
        # Neither compilation nor warmup may advance a real slot.
        inputs[:root.batch].fill_(-1)
        root.forward(self.model, self.pool, inputs)
        graph = torch.cuda.CUDAGraph()
        with cuda_graph_capture(), torch.cuda.graph(graph, stream=stream):
            outputs = root.forward(self.model, self.pool, inputs)
        return _Captured(graph, inputs, outputs, self.pool)

    @torch.inference_mode()
    def launch(
        self, plan: StaticRoot, packed: PreparedRootBatch, items: Sequence[PreparedRecipeDecision],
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
            draws, context, keys, visible = entry.outputs
            # Another replay can overwrite this bucket before the host knows
            # the selected ordinal. Preserve only scenes that can need a prefix.
            continuations = {}
            for i, item in enumerate(items):
                if any(item.choices):
                    start, stop = packed.plan.output_spans[i]
                    lo, hi = packed.scene.starts[i:i + 2]
                    continuations[i] = (context[start:stop].clone(), keys[lo:hi].clone())
            if visible_round is not None:
                visible_round.append(items, visible)
            host.results.copy_(draws, non_blocking=True)
            host.done.record()
        except BaseException:
            with self._slot_lock:
                host.busy = False
            raise
        return InFlight(host=host, entry=entry, continuations=continuations, items=items)

    def finish(self, in_flight: InFlight) -> list[tuple[int, float, RecipePolicyDecision]]:
        try:
            in_flight.host.done.synchronize()
            items = in_flight.items
            ordinals, logps = in_flight.host.results[:, :len(items)].tolist()
            draws, context, keys, _ = in_flight.entry.outputs
            samples = []
            empty_tokens, empty_keys, empty_scores = context[:0], keys[:0], draws[1, :0]
            for i, item in enumerate(items):
                ordinal = int(ordinals[i])
                if item.choices[ordinal] is not None:
                    tokens, preview = in_flight.continuations[i]
                else:
                    tokens, preview = empty_tokens, empty_keys
                state = RecipePolicyDecision(
                    empty_scores, 0, 0, item.choices, item, None, tokens, 0, len(tokens), preview, 0, len(preview),
                )
                samples.append((ordinal, logps[i], state))
            return samples
        finally:
            with self._slot_lock:
                in_flight.host.busy = False

    def sample(
        self, plan: StaticRoot, packed: PreparedRootBatch, items: Sequence[PreparedRecipeDecision],
        visible_round: VisibleRound | None,
    ) -> list[tuple[int, float, RecipePolicyDecision]] | None:
        in_flight = self.launch(plan, packed, items, visible_round)
        if in_flight is None:
            return None
        return self.finish(in_flight)
