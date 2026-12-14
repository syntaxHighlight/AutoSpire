"""Static root plans. Packing owns the next host slab while the Actor stream owns the current one."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch
from numpy.typing import NDArray

from kernels.torch_device import DeviceColumns, cuda_capture_lock, cuda_graph_capture

from .history import HistoryPool
from .layers import cuda_graph_enabled
from .recipe_policy import PreparedRootBatch, RecipePolicy, RecipePolicyDecision
from .scene_encoder import PreparedScene, pad_scene
from .static_actions import prepare_actions, sample_actions
from .static_backbone import prepare_backbone, run_backbone
from .static_history import advance_static_history, prepare_static_history

if TYPE_CHECKING:
    from autospire.representation.recipe_steps import PreparedRecipeDecision

    from .visible_round import VisibleRound


@dataclass(slots=True)
class _Host:
    inputs: torch.Tensor
    results: torch.Tensor
    done: torch.cuda.Event

    @classmethod
    def allocate(cls, words: int, batch: int) -> _Host:
        with cuda_capture_lock:
            return cls(
                torch.empty(words, dtype=torch.int32, device="cpu", pin_memory=True),
                torch.empty((2, batch), dtype=torch.float32, device="cpu", pin_memory=True),
                torch.cuda.Event(),
            )


@dataclass(slots=True)
class StaticRoot:
    batch: int
    scene: PreparedScene
    host: _Host
    layout: tuple[tuple[int, torch.dtype], ...]
    history_end: int
    backbone_end: int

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


def _gathers(root: PreparedRootBatch, slots: int, batch: int) -> tuple[NDArray[np.int32], NDArray[np.int32]]:
    plan = root.plan
    n = len(plan.output_spans)
    gather = np.zeros(batch * 64, dtype=np.int32)
    source = gather[:len(plan.gather)]
    source[:] = plan.gather
    source[source >= 1 + slots * n] += (batch - n) * slots
    # Experts reorder entire scenes. Undo that permutation and skip History
    # tokens before committing the public view to this round's Critic.
    visible = np.zeros_like(gather)
    cursor = 0
    for start, stop in plan.output_spans:
        visible[cursor] = start
        length = stop - start - slots
        visible[cursor + 1:cursor + length] = np.arange(start + 1 + slots, stop, dtype=np.int32)
        cursor += length
    return gather, visible


class ActorGraphs:
    def __init__(self, model: RecipePolicy, concurrency: int) -> None:
        self.model = model
        self.peers: list[ActorGraphs] = []
        self.pool = HistoryPool(model.history, concurrency)
        self._hosts: dict[int, tuple[_Host, _Host]] = {}
        self._turn: dict[int, int] = {}

    def prepare(self, root: PreparedRootBatch, slots: Sequence[int], *, dedicated: bool = False) -> StaticRoot | None:
        model = self.model
        if (not model.scene.allow_cuda_graphs or not cuda_graph_enabled() or model._head_width > 64
                or model.entities.compute_dtype != torch.bfloat16 or len(slots) > 32):
            return None
        batch = 16 if len(slots) <= 16 else 32
        rows, terms = batch * 96, batch * 1536
        # Dedicated reference replays can also supply one pre-packed slab.
        parts = root.entities if isinstance(root.entities, tuple) else (root.entities,)
        size = sum(part.indices.size for part in parts)
        if size > terms or root.plan.starts[-1] > batch * 64:
            return None
        scene = pad_scene(root.scene, rows)
        if scene is None:
            return None
        assert scene.indices is not None and scene.weights is not None
        actions = prepare_actions(root, batch)
        backbone = prepare_backbone(model, root.plan, batch, batch * 64)
        records = root.history.records if root.history is not None else None
        history = prepare_static_history(root.settled, batch, records=records)
        if actions is None or backbone is None or history is None:
            return None
        gather, visible = _gathers(root, model.history.slots, batch)
        fields = (scene.indices, scene.weights, gather, visible, *history, *backbone, *actions)
        # Write the largest CSR directly into the reusable host allocation.
        # No kernel reads beyond offsets[-1], even if old terms remain there.
        layout = (
            (batch, torch.int32), (terms, torch.int32), (rows + 1, torch.int32), (terms, torch.float32),
            *((a.size, torch.float32 if a.dtype.kind == "f" else torch.int32) for a in fields),
        )
        words = sum(n for n, _ in layout)
        if dedicated:
            # Offline benchmarks keep many independently replayable batches.
            host = _Host.allocate(words, batch)
        else:
            # The scheduler permits exactly one packing job and one device
            # job. The previous use has fenced D2H by the time we wrap.
            if batch not in self._hosts:
                self._hosts[batch] = _Host.allocate(words, batch), _Host.allocate(words, batch)
                self._turn[batch] = 0
            turn = self._turn[batch]
            host = self._hosts[batch][turn]
            self._turn[batch] = 1 - turn
        data = host.inputs.numpy()
        data[:len(slots)] = slots
        data[len(slots):batch] = -1
        start = batch + terms
        indices = data[batch:start]
        offsets = data[start:start + rows + 1]
        start += rows + 1
        weights = data[start:start + terms].view(np.float32)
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
        np.concatenate([a.reshape(-1).view(np.int32) for a in fields], out=data[start + terms:])
        return StaticRoot(batch, scene, host, layout, 8 + len(history), 8 + len(history) + len(backbone))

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

    def sample(
        self, plan: StaticRoot, packed: PreparedRootBatch, items: Sequence[PreparedRecipeDecision],
        visible_round: VisibleRound | None,
    ) -> list[tuple[int, float, RecipePolicyDecision]] | None:
        model = self.model
        cache = model.scene._cuda_graphs
        # Negative length separates whole-Actor entries from standalone backbone graphs.
        key = (-plan.batch, 0, tuple(model._actor_order), True, self.pool.latest.data_ptr())
        entry: _Captured | None = cache.get(key)
        if entry is None:
            if model.scene.graph_replay_only:
                cache.fallbacks += 1
                return None
            entry = self._capture(plan)
            cache.put(key, entry)
            # Capture the same bucket with each version's own immutable graph
            # addresses during serial warmup. No global capture during learning.
            for peer in self.peers:
                peer_key = (*key[:-1], peer.pool.latest.data_ptr())
                peer.model.scene._cuda_graphs.put(peer_key, peer._capture(plan))
        host = plan.host
        entry.inputs.copy_(host.inputs, non_blocking=True)
        entry.graph.replay()
        draws, context, keys, visible = entry.outputs
        if visible_round is not None:
            visible_round.append(items, visible)
        host.results.copy_(draws, non_blocking=True)
        host.done.record()
        host.done.synchronize()
        ordinals, logps = host.results[:, :len(items)].tolist()
        samples = []
        empty_tokens, empty_keys, empty_scores = context[:0], keys[:0], draws[1, :0]
        for i, item in enumerate(items):
            ordinal = int(ordinals[i])
            start, stop = packed.plan.output_spans[i]
            lo, hi = packed.scene.starts[i:i + 2]
            # Only a selected multi-pick continues to use these tensors after
            # replay. Never let that continuation alias the next graph output.
            if item.choices[ordinal] is not None:
                tokens = context[start:stop].clone()
                preview = keys[lo:hi].clone()
            else:
                tokens, preview = empty_tokens, empty_keys
            state = RecipePolicyDecision(
                empty_scores, 0, 0, item.choices, item, None, tokens, 0, len(tokens), preview, 0, len(preview),
            )
            samples.append((ordinal, logps[i], state))
        return samples
