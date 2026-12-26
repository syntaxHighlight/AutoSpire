"""Value head over shared trunk rows and privileged inputs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from autospire.config import DEFAULT_CRITIC_LAYERS
from autospire.critic_inputs import CriticInputs
from autospire.engine import packing as native_slab
from autospire.representation.packing import (
    CriticTokenKind,
    PackedCriticAnchors,
    PackedCriticBatch,
    pack_critic_batch,
    plan_critic_anchors,
)
from autospire.representation.recipe_steps import PreparedRecipeDecision, RecipeStep
from kernels.torch_device import ColumnTransfer, DeviceColumns, pack_indices_to_device, to_device
from kernels.torch_scene_attention import (
    PackedAttention,
    PackedSceneAttention,
    PackedSelfAttention,
    prepare_readout_attention,
)

from .frozen_weights import ComputeBuffer, FrozenLinear
from .layers import PackedReadout, TransformerStack, _swiglu, policy_linear, policy_norm, select_rows
from .recipe_embedding import EntityRecipeEncoder
from .visible_round import VisibleRound


def _rle_slices(
    characters: Sequence[str],
    spans: Sequence[tuple[int, int]],
) -> tuple[tuple[str, int, int], ...]:
    """Compress consecutive decisions sharing the same character into contiguous slices."""
    if not characters:
        return ()
    slices: list[tuple[str, int, int]] = []
    cur_char = characters[0]
    cur_start, cur_stop = spans[0]
    for char, (start, stop) in zip(characters[1:], spans[1:], strict=True):
        if char == cur_char and start == cur_stop:
            cur_stop = stop
        else:
            slices.append((cur_char, cur_start, cur_stop))
            cur_char, cur_start, cur_stop = char, start, stop
    slices.append((cur_char, cur_start, cur_stop))
    return tuple(slices)


@dataclass(frozen=True, slots=True, eq=False)
class PreparedCriticBatch:
    """Device columns and attention layout in the original decision order."""

    packed: PackedCriticBatch
    availability: torch.Tensor
    gather: torch.Tensor
    character_ids: torch.Tensor
    columns: tuple[torch.Tensor, ...]
    kinds: torch.Tensor
    attention: PackedSelfAttention | None
    readout: PackedReadout
    inv_order: torch.Tensor | None = None
    body_character_slices: tuple[tuple[str, int, int], ...] | None = None
    readout_character_slices: tuple[tuple[str, int, int], ...] | None = None


@dataclass(frozen=True, slots=True, eq=False)
class CriticLayout:
    """Host-only columns and attention plan, reusable on the learner stream."""

    packed: PackedCriticBatch
    integers: tuple[NDArray[np.integer] | Sequence[int], ...]
    attention: PackedSceneAttention | None
    readout: Callable[[], PackedAttention]
    body_character_slices: tuple[tuple[str, int, int], ...] | None = None
    readout_character_slices: tuple[tuple[str, int, int], ...] | None = None

    def stage(
        self, device: torch.device, indices: Sequence[native_slab.Integer] = (), values: Sequence[native_slab.Float] = (),
    ) -> ColumnTransfer | None:
        """Stage private records and any public or hidden anchors in the same upload."""
        slab = native_slab.pack(device, (*self.integers, *indices), (self.packed.availability, *values))
        return None if slab is None else slab.transfer

    def bind(self, device: torch.device, uploaded: DeviceColumns | None) -> PreparedCriticBatch:
        if uploaded is None:
            transferred = pack_indices_to_device(self.integers, device)
            availability = to_device(self.packed.availability, device, dtype=torch.float32)
        else:
            transferred = tuple(uploaded[col] for col in self.integers)
            availability = uploaded[self.packed.availability].view(self.packed.availability.shape)
        gather, query_rows, kinds, character_ids, inv_order_t, *indices = transferred
        inv_order = inv_order_t if len(inv_order_t) else None
        return PreparedCriticBatch(
            self.packed, availability, gather, character_ids,
            tuple(indices), kinds,
            self.attention.bind() if self.attention is not None else None,
            PackedReadout(query_rows, self.readout()),
            inv_order, self.body_character_slices, self.readout_character_slices,
        )


class CriticHead(nn.Module):
    def __init__(
        self, width: int, move_count: int, *, heads: int, layers: int = DEFAULT_CRITIC_LAYERS, feed_forward_width: int,
        definition_width: int | None = None, compute_dtype: torch.dtype = torch.float32,
        readout_hidden_width: int | None = None, readout_layers: int = 1,
        characters: Sequence[str] = (),
        shared_hidden: int | None = None,
        expert_hidden: int | None = None,
    ) -> None:
        super().__init__()
        if type(layers) is not int or layers < 1:
            raise ValueError("Critic layers must be an integer of at least 1")
        definition_width = width if definition_width is None else definition_width
        readout_width = feed_forward_width if readout_hidden_width is None else readout_hidden_width
        self._compute_dtype = compute_dtype
        self.query = nn.Parameter(torch.randn(1, width) * width**-0.5)
        self._query_buf = ComputeBuffer()
        self._character_ids = {name: i for i, name in enumerate(characters)}
        self.character_embedding = nn.Embedding(len(characters), width) if characters else None
        if self.character_embedding is not None:
            nn.init.normal_(self.character_embedding.weight, std=width**-0.5)
        self.definition_projection: nn.Module = (
            nn.Identity() if definition_width == width
            else FrozenLinear(definition_width, width, bias=False)
        )
        self.entity_projection = FrozenLinear(width, width, bias=False)
        self.availability = FrozenLinear(2 * len(CriticTokenKind), width, bias=False)
        self.token_kind = nn.Embedding(len(CriticTokenKind), width)
        self.draw_position = nn.Embedding(8, width)
        self.encounter_position = nn.Embedding(3, width)
        self.upgrade_projection = FrozenLinear(1, width, bias=False)
        self.anchor_position = FrozenLinear(1, width, bias=False)
        self.enemy_move = nn.Embedding(move_count, width)
        self.room_kind = nn.Embedding(5, width)
        use_experts = bool(characters) and shared_hidden is not None and expert_hidden is not None
        self.transformer = TransformerStack(
            width, heads, layers, feed_forward_width,
            expert_layers=tuple(range(layers)) if use_experts else (),
            shared_hidden=shared_hidden if use_experts else None,
            expert_hidden=expert_hidden if use_experts else None,
            characters=characters if use_experts else (),
        )
        self._has_character_experts = use_experts
        self.readout_norm = nn.RMSNorm(width, eps=1e-5) if readout_layers > 0 else None
        self.readout_blocks: nn.ModuleList = nn.ModuleList()
        in_w = width
        for _ in range(readout_layers):
            self.readout_blocks.append(FrozenLinear(in_w, 2 * readout_width, bias=False))
            in_w = readout_width
        output_width = readout_width if readout_layers else width
        self._per_character_readout = bool(characters)
        self.readout = nn.Linear(output_width, 3 * len(characters) if self._per_character_readout else 3)
        # Keep a new critic's untrained conditional act-boss logits near zero.
        with torch.no_grad():
            self.readout.weight.mul_(0.01)
            self.readout.bias.zero_()

    @property
    def projections(self) -> tuple[FrozenLinear, ...]:
        # Transformer blocks manage their own packed projections.
        return tuple(
            layer for child in self.children() if child is not self.transformer
            for layer in child.modules() if isinstance(layer, FrozenLinear)
        )

    def publish_compute_weights(
        self, dtype: torch.dtype, *, publish_blocks: bool = True, check_versions: bool = False,
    ) -> None:
        if self.query.device.type == "cuda":
            self._query_buf.publish(self.query, dtype)
            for layer in self.projections:
                layer.publish_compute_weights(dtype)
            if publish_blocks:
                for block in self.transformer.blocks:
                    block.publish_compute_weights(dtype, frozen=True, check_versions=check_versions)
        elif publish_blocks:
            for block in self.transformer.blocks[:-1]:
                block.publish_compute_weights(dtype, frozen=True, check_versions=check_versions)

    def clear_compute_weights(self, *, release: bool = False, clear_blocks: bool = True) -> None:
        self._query_buf.clear(release=release)
        for layer in self.projections:
            layer.clear_compute_weights(release=release)
        if clear_blocks:
            for block in self.transformer.blocks:
                block.clear_compute_weights(release=release)

    def _project(self, layer: nn.Linear, values: torch.Tensor) -> torch.Tensor:
        dtype = self._compute_dtype if values.is_cuda else torch.float32
        return policy_linear(layer, values.to(dtype))

    def _definition(self, values: torch.Tensor) -> torch.Tensor:
        if isinstance(self.definition_projection, nn.Linear):
            return self._project(self.definition_projection, values)
        return values.float()

    def _lookup_definitions(
        self, definition_embedding: nn.Embedding, indices: torch.Tensor, grad_scale: float | None,
    ) -> torch.Tensor:
        values = definition_embedding(indices).float()
        if grad_scale is not None:
            values = _ScaleGrad.apply(values, grad_scale)
        return self._definition(values)

    def _anchors_projected(self, projected: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        # Row identity distinguishes otherwise identical public entities.
        positions = torch.log1p(rows.float())[:, None]
        return projected + self._project(self.anchor_position, positions)

    def plan_batch(
        self, visible_starts: Sequence[int], inputs: Sequence[CriticInputs],
        *, characters: Sequence[str] | None = None,
        hidden_map_counts: NDArray[np.int32] | Sequence[int] | None = None,
        hidden_map_local_rows: NDArray[np.uint32] | None = None,
    ) -> CriticLayout:
        packed = pack_critic_batch(
            visible_starts, inputs,
            hidden_map_counts=hidden_map_counts, hidden_map_local_rows=hidden_map_local_rows,
        )
        device = self.query.device
        query_rows = packed.starts[:-1]
        slots: list[NDArray[np.int32]] = [query_rows, query_rows + 1]
        if packed.public_slots is not None:
            slots.append(packed.public_slots)
        slots.append(packed.private_slots)
        gather = np.empty(int(packed.starts[-1]), dtype=np.int64)
        gather[np.concatenate(slots)] = np.arange(gather.size, dtype=np.int64)
        columns = (
            packed.draw_cards, packed.draw_levels, packed.draw_positions,
            packed.encounter_ids, packed.encounter_positions,
            packed.enemy_local_rows, packed.enemy_moves, packed.room_local_rows, packed.room_kinds,
            packed.hidden_map_local_rows,
        )
        character_ids: Sequence[int] = ()
        if self.character_embedding is not None:
            assert characters is not None and len(characters) == len(packed.lengths)
            character_ids = [self._character_ids[name] for name in characters]

        # Group decisions by character so MoE Critic tiles always have <= len(characters) contiguous slices.
        ordered_starts = packed.starts
        ordered_characters = characters
        inv_order_col: NDArray[np.int64] | Sequence[int] = ()
        if self._has_character_experts and characters is not None and len(characters) > 1:
            by_char: dict[str, list[int]] = {}
            for dec_idx, char_name in enumerate(characters):
                by_char.setdefault(char_name, []).append(dec_idx)
            if len(by_char) > 1 or any(
                characters[k] != characters[k - 1] for k in range(1, len(characters))
            ):
                order = [dec_idx for group in by_char.values() for dec_idx in group]
                if order != list(range(len(order))):
                    inv_order = np.empty(len(order), dtype=np.int64)
                    inv_order[order] = np.arange(len(order), dtype=np.int64)
                    inv_order_col = inv_order
                    token_perm = np.concatenate([
                        np.arange(int(packed.starts[d]), int(packed.starts[d + 1]), dtype=np.int64)
                        for d in order
                    ])
                    gather = gather[token_perm]
                    ordered_lengths = packed.lengths[order]
                    ordered_starts = np.empty(len(order) + 1, dtype=np.int32)
                    ordered_starts[0] = 0
                    np.cumsum(ordered_lengths, out=ordered_starts[1:])
                    query_rows = ordered_starts[:-1]
                    ordered_characters = [characters[d] for d in order]

        width = self.query.shape[1]
        head_width = width // self.transformer.blocks[0].self_attention.num_heads
        bounds = tuple(ordered_starts.tolist())
        attention = None
        if len(self.transformer.blocks) > 1:
            attention = PackedSceneAttention.for_layout(
                bounds, head_width=head_width, dtype=self._compute_dtype, device=device,
            ).prepare()
        readout = prepare_readout_attention(bounds, tuple(range(len(bounds))), device=device)
        body_slices = None
        readout_slices = None
        if self._has_character_experts:
            assert ordered_characters is not None
            token_spans = [(bounds[k], bounds[k + 1]) for k in range(len(ordered_characters))]
            dec_spans = [(k, k + 1) for k in range(len(ordered_characters))]
            body_slices = _rle_slices(ordered_characters, token_spans)
            readout_slices = _rle_slices(ordered_characters, dec_spans)
        integers = (
            gather, query_rows, packed.private_kinds, character_ids, inv_order_col,
            *(col if col is not None else () for col in columns),
        )
        return CriticLayout(packed, integers, attention, readout, body_slices, readout_slices)

    def _readout_context(
        self, batch: PreparedCriticBatch, packed_visible: torch.Tensor, packed_enemy_anchors: torch.Tensor | None,
        packed_room_anchors: torch.Tensor | None, definition_embedding: nn.Embedding,
        *, enemy_indices: torch.Tensor | None = None, room_visible_src: torch.Tensor | None = None,
        room_order: torch.Tensor | None = None, packed_hidden_map_anchors: torch.Tensor | None = None,
        definition_grad_scale: float | None = None,
    ) -> torch.Tensor:
        packed = batch.packed
        token_dtype = self._compute_dtype if packed_visible.is_cuda else torch.float32
        if self.character_embedding is not None:
            queries = (self.query + self.character_embedding(batch.character_ids)).to(token_dtype)
        elif self._query_buf.active and not torch.is_grad_enabled():
            assert self._query_buf.tensor is not None
            queries = self._query_buf.tensor.expand(len(packed.lengths), self.query.shape[1])
        else:
            queries = self.query.expand(len(packed.lengths), self.query.shape[1]).to(token_dtype)
        values = [queries, self._project(self.availability, batch.availability)]
        proj_visible = (
            self._project(self.entity_projection, packed_visible)
            if packed.public_slots is not None or enemy_indices is not None or room_visible_src is not None
            else None
        )
        if packed.public_slots is not None:
            assert proj_visible is not None
            values.append(proj_visible)

        records: list[torch.Tensor] = []
        if packed.private_slots.size:
            (
                cards_idx, levels_idx, draw_pos, encounter_ids, encounter_pos,
                enemies, moves, rooms, kinds, hidden_map_rows,
            ) = batch.columns
            if packed.draw_cards is not None:
                cards = self._lookup_definitions(definition_embedding, cards_idx, definition_grad_scale)
                levels = levels_idx.float()[:, None]
                records.append(
                    cards + self._project(self.upgrade_projection, levels)
                    + self.draw_position(draw_pos)
                )
            if packed.encounter_ids is not None:
                encounters = self._lookup_definitions(definition_embedding, encounter_ids, definition_grad_scale)
                records.append(encounters + self.encounter_position(encounter_pos))
            if packed.enemy_local_rows is not None:
                if enemy_indices is not None:
                    assert proj_visible is not None
                    enemy_proj = proj_visible.index_select(0, enemy_indices)
                else:
                    assert packed_enemy_anchors is not None
                    enemy_proj = self._project(self.entity_projection, packed_enemy_anchors)
                records.append(
                    self._anchors_projected(enemy_proj, enemies) + self.enemy_move(moves)
                )
            if packed.room_local_rows is not None:
                if room_visible_src is not None:
                    assert proj_visible is not None
                    room_proj = proj_visible.index_select(0, room_visible_src)
                    if packed_room_anchors is not None:
                        hidden_proj = self._project(self.entity_projection, packed_room_anchors)
                        assert room_order is not None
                        room_proj = torch.cat((room_proj, hidden_proj), dim=0).index_select(0, room_order)
                else:
                    assert packed_room_anchors is not None
                    room_proj = self._project(self.entity_projection, packed_room_anchors)
                records.append(
                    self._anchors_projected(room_proj, rooms) + self.room_kind(kinds - 1)
                )
            if packed.hidden_map_local_rows is not None:
                assert packed_hidden_map_anchors is not None
                hidden_map_proj = self._project(self.entity_projection, packed_hidden_map_anchors)
                records.append(self._anchors_projected(hidden_map_proj, hidden_map_rows))
            # Each privileged record enters the Critic Transformer as its own token.
            features = F.gelu(torch.cat(records, dim=0)) + self.token_kind(batch.kinds)
            values.append(features.to(token_dtype))

        tokens = torch.cat(values, dim=0)[batch.gather]
        body_slices = batch.body_character_slices
        char = body_slices[0][0] if body_slices is not None and len(body_slices) == 1 else None
        context = self.transformer.packed(
            tokens, batch.attention, compute_dtype=self._compute_dtype,
            readout=batch.readout, character=char,
            character_slices=body_slices,
            readout_character_slices=batch.readout_character_slices,
        )
        if batch.inv_order is not None:
            context = select_rows(context, batch.inv_order)
        if len(self.readout_blocks):
            assert self.readout_norm is not None
            h = policy_norm(self.readout_norm, context).to(token_dtype)
            for layer in self.readout_blocks:
                assert isinstance(layer, FrozenLinear)
                h = _swiglu(policy_linear(layer, h))
            context = h
        return context.float()

    def forward_prepared(
        self, batch: PreparedCriticBatch, packed_visible: torch.Tensor, packed_enemy_anchors: torch.Tensor | None,
        packed_room_anchors: torch.Tensor | None, definition_embedding: nn.Embedding,
        *, enemy_indices: torch.Tensor | None = None, room_visible_src: torch.Tensor | None = None,
        room_order: torch.Tensor | None = None, packed_hidden_map_anchors: torch.Tensor | None = None,
        definition_grad_scale: float | None = None,
    ) -> torch.Tensor:
        context = self._readout_context(
            batch, packed_visible, packed_enemy_anchors, packed_room_anchors, definition_embedding,
            enemy_indices=enemy_indices, room_visible_src=room_visible_src, room_order=room_order,
            packed_hidden_map_anchors=packed_hidden_map_anchors,
            definition_grad_scale=definition_grad_scale,
        )
        logits = self.readout(context)
        if not self._per_character_readout:
            return logits
        n = logits.shape[0]
        if n == 0:
            return logits.new_empty((0, 3))
        per_char = logits.view(n, len(self._character_ids), 3)
        return per_char[torch.arange(n, device=logits.device), batch.character_ids]


class _ScaleGrad(torch.autograd.Function):
    """Identity in the forward pass. Scale only the gradient entering the shared trunk."""

    @staticmethod
    def forward(ctx: Any, rows: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = scale
        return rows

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, None]:
        gradient, = grad_outputs
        return gradient * ctx.scale, None


@dataclass(frozen=True, slots=True, eq=False)
class PreparedCriticInputs:
    packed_visible: torch.Tensor
    batch: PreparedCriticBatch
    enemy_indices: torch.Tensor | None = None
    room_visible_src: torch.Tensor | None = None
    room_hidden: torch.Tensor | None = None
    room_order: torch.Tensor | None = None
    hidden_map_nodes: torch.Tensor | None = None
    trunk_grad_scale: float | None = None


@dataclass(frozen=True, slots=True, eq=False)
class _CriticPlan:
    anchors: PackedCriticAnchors
    layout: CriticLayout
    transfer: ColumnTransfer | None


def plan_critic_batch(
    critic: CriticHead, decisions: Sequence[RecipeStep | PreparedRecipeDecision],
    inputs: Sequence[CriticInputs], spans: Sequence[tuple[int, int]], *,
    entity_offset: int, device: torch.device,
    characters: Sequence[str] | None = None,
) -> _CriticPlan:
    anchors = plan_critic_anchors(decisions, inputs, spans, entity_offset=entity_offset)
    layout = critic.plan_batch(
        anchors.visible_starts, inputs, characters=characters,
        hidden_map_counts=anchors.hidden_map_counts, hidden_map_local_rows=anchors.hidden_map_local_rows,
    )
    extra_indices: list[native_slab.Integer] = [
        anchors.visible_gather, anchors.enemy_indices, anchors.room_visible_src, anchors.room_order, anchors.hidden_gather,
    ]
    extra_values: list[native_slab.Float] = []
    if (batch := anchors.hidden_map_batch) is not None:
        extra_indices.extend((batch.indices, batch.offsets))
        extra_values.append(batch.coefficients)
    transfer = layout.stage(device, extra_indices, extra_values)
    return _CriticPlan(anchors, layout, transfer)


def bind_critic_inputs(
    plan: _CriticPlan, source: torch.Tensor | VisibleRound, *,
    device: torch.device, final_norm: nn.RMSNorm, entities: EntityRecipeEncoder,
    trunk_grad_scale: float | None = None,
) -> PreparedCriticInputs:
    anchors = plan.anchors
    columns = (anchors.visible_gather, anchors.enemy_indices, anchors.room_visible_src, anchors.room_order, anchors.hidden_gather)
    uploaded = None if plan.transfer is None else plan.transfer.bind(device)
    if uploaded is not None:
        visible, enemies, rooms, order, hidden_gather = (uploaded[col] for col in columns)
    else:
        visible, enemies, rooms, order, hidden_gather = pack_indices_to_device(columns, device)
    if isinstance(source, VisibleRound):
        packed_visible = source.gather(visible)
        source.reused_rows += len(packed_visible)
    else:
        packed_visible = policy_norm(final_norm, select_rows(source, visible))
        if trunk_grad_scale is not None:
            packed_visible = _ScaleGrad.apply(packed_visible, trunk_grad_scale)
    enemy_indices = enemies if len(enemies) else None
    room_visible_src = rooms if len(rooms) else None
    room_hidden: torch.Tensor | None = None
    hidden_map_nodes: torch.Tensor | None = None
    if (hidden_batch := anchors.hidden_map_batch) is not None:
        with torch.no_grad():
            hidden = entities.encode_prepared(hidden_batch, uploaded)
            if len(hidden_gather):
                hidden = hidden.index_select(0, hidden_gather)
            hidden = hidden.float()
        split = anchors.hidden_room_count
        room_hidden = hidden[:split] if split else None
        hidden_map_nodes = hidden[split:] if split < len(hidden) else None
    room_order = order if room_visible_src is not None and room_hidden is not None else None

    return PreparedCriticInputs(
        packed_visible=packed_visible,
        batch=plan.layout.bind(device, uploaded),
        enemy_indices=enemy_indices,
        room_visible_src=room_visible_src,
        room_hidden=room_hidden,
        room_order=room_order,
        hidden_map_nodes=hidden_map_nodes,
        trunk_grad_scale=trunk_grad_scale,
    )


def critic_from_prepared(
    critic: CriticHead, prepared: PreparedCriticInputs,
    definition_embedding: nn.Embedding,
) -> torch.Tensor:
    extra: dict[str, Any] = {}
    if prepared.enemy_indices is not None:
        extra["enemy_indices"] = prepared.enemy_indices
    if prepared.room_visible_src is not None:
        extra["room_visible_src"] = prepared.room_visible_src
    if prepared.room_order is not None:
        extra["room_order"] = prepared.room_order
    if prepared.hidden_map_nodes is not None:
        extra["packed_hidden_map_anchors"] = prepared.hidden_map_nodes
    if prepared.trunk_grad_scale is not None:
        extra["definition_grad_scale"] = prepared.trunk_grad_scale
    return critic.forward_prepared(
        prepared.batch, prepared.packed_visible, None, prepared.room_hidden,
        definition_embedding, **extra,
    )
