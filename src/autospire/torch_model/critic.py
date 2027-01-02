"""Value head over shared trunk rows and privileged inputs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import sqrt
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray
from torch import nn

from autospire.config import (
    DEFAULT_CHARACTER_EXPERT_CHARACTERS,
    DEFAULT_CRITIC_LAYERS,
    CriticConfig,
    normalize_character_name,
)
from autospire.representation.critic_inputs import CriticInputs
from autospire.representation.critic_packing import (
    CriticTokenKind,
    PackedCriticAnchors,
    PackedCriticBatch,
    pack_critic_batch,
    pack_critic_native,
)
from autospire.representation.packing import (
    SlabFloat,
    SlabInteger,
    pack_slab,
)
from autospire.representation.recipe_steps import RecipeStep
from autospire.representation.scene_schema import SCENE_KINDS
from kernels.nn_ops import relu_squared
from kernels.torch_device import ColumnTransfer, DeviceColumns, pack_indices_to_device, to_device
from kernels.torch_scene_attention import (
    PackedAttention,
    PackedSceneAttention,
    PackedSelfAttention,
    prepare_readout_attention,
)

from .frozen_weights import FrozenLinear
from .layers import PackedReadout, TransformerStack, policy_linear, policy_norm, select_rows
from .token_encoder import StructuredTokenEncoder


class _ScaleGrad(torch.autograd.Function):
    """Identity in forward, scale gradients flowing back into shared public trunk in backward."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = scale
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, None]:
        return grad_outputs[0] * ctx.scale, None


def _scale_trunk_grad(x: torch.Tensor, scale: float) -> torch.Tensor:
    if scale <= 0.0:
        return x.detach()
    if scale >= 1.0 or not x.requires_grad:
        return x
    return _ScaleGrad.apply(x, scale)  # type: ignore[return-value]


@dataclass(frozen=True, slots=True, eq=False)
class PreparedCriticBatch:
    """Device columns and attention layout in the original decision order."""

    packed: PackedCriticBatch
    availability: torch.Tensor
    gather: torch.Tensor
    character_ids: torch.Tensor
    scene_kinds: torch.Tensor
    ascensions: torch.Tensor
    acts: torch.Tensor
    columns: tuple[torch.Tensor, ...]
    kinds: torch.Tensor
    attention: PackedSelfAttention | None
    readout: PackedReadout
    entry_readout: PackedReadout | None = None


@dataclass(frozen=True, slots=True, eq=False)
class CriticLayout:
    """Host-only columns and attention plan, reusable on the learner stream."""

    packed: PackedCriticBatch
    integers: tuple[NDArray[np.integer] | Sequence[int], ...]
    attention: PackedSceneAttention | None
    readout: Callable[[], PackedAttention]
    entry_readout: Callable[[], PackedAttention] | None = None

    def stage(
        self, device: torch.device, indices: Sequence[SlabInteger] = (), values: Sequence[SlabFloat] = (),
    ) -> ColumnTransfer | None:
        """Stage private records and any public or hidden anchors in the same upload."""
        return pack_slab(device, (*self.integers, *indices), (self.packed.availability, *values))

    def bind(self, device: torch.device, uploaded: DeviceColumns | None) -> PreparedCriticBatch:
        if uploaded is None:
            transferred = pack_indices_to_device(self.integers, device)
            availability = to_device(self.packed.availability, device, dtype=torch.float32)
        else:
            transferred = tuple(uploaded[col] for col in self.integers)
            availability = uploaded[self.packed.availability].view(self.packed.availability.shape)
        gather, entry_rows, query_rows, kinds, character_ids, scene_kinds, ascensions, acts, *indices = transferred
        return PreparedCriticBatch(
            self.packed, availability, gather, character_ids, scene_kinds, ascensions, acts,
            tuple(indices), kinds,
            self.attention.bind() if self.attention is not None else None,
            PackedReadout(query_rows, self.readout()),
            PackedReadout(entry_rows, self.entry_readout()) if self.entry_readout is not None else None,
        )


def _make_readout_mlp(
    width: int, readout_width: int, readout_layers: int,
) -> tuple[nn.RMSNorm | None, nn.ModuleList, int]:
    norm = nn.RMSNorm(width, eps=1e-5) if readout_layers > 0 else None
    blocks = nn.ModuleList()
    in_w = width
    for _ in range(readout_layers):
        blocks.append(FrozenLinear(in_w, readout_width, bias=False, cuda_only=True))
        in_w = readout_width
    output_width = readout_width if readout_layers else width
    return norm, blocks, output_width


def hl_gauss_bin_edges(value_min: float, value_max: float, bins: int) -> torch.Tensor:
    return torch.linspace(value_min, value_max, bins + 1, dtype=torch.float32)


def hl_gauss_bin_centers(value_min: float, value_max: float, bins: int) -> torch.Tensor:
    edges = hl_gauss_bin_edges(value_min, value_max, bins)
    return 0.5 * (edges[:-1] + edges[1:])


def hl_gauss_target_probs(targets: torch.Tensor, edges: torch.Tensor, sigma: float) -> torch.Tensor:
    """Farebrother et al. (ICML 2024) histogram-loss Gaussian target distribution over uniform bins."""
    edges_dev = edges.to(device=targets.device, dtype=torch.float32)
    y = torch.clamp(targets.float(), min=edges_dev[0], max=edges_dev[-1]).unsqueeze(-1)
    inv_denom = 1.0 / (sqrt(2.0) * sigma)
    cdf = 0.5 * (1.0 + torch.erf((edges_dev.unsqueeze(0) - y) * inv_denom))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-12)


def hl_gauss_expected_value(logits: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    probs = F.softmax(logits.float(), dim=-1)
    return (probs * centers.to(device=logits.device, dtype=torch.float32)).sum(dim=-1)


@dataclass(frozen=True, slots=True)
class CriticOutput:
    """Dual-timescale HL-Gauss distributional value logits (micro + macro) plus win/HP auxiliary heads."""

    value_logits: torch.Tensor
    macro_value_logits: torch.Tensor
    win_logit: torch.Tensor
    hp_logit: torch.Tensor


def _make_readout_head(in_features: int, out_features: int = 1) -> nn.Linear:
    linear = nn.Linear(in_features, out_features)
    # Keep a new critic's untrained logits near zero.
    with torch.no_grad():
        linear.weight.mul_(0.01)
        linear.bias.zero_()
    return linear


class CriticHead(nn.Module):
    bin_edges: torch.Tensor
    bin_centers: torch.Tensor

    def __init__(
        self, width: int, move_count: int, *, heads: int, layers: int = DEFAULT_CRITIC_LAYERS, feed_forward_width: int,
        definition_width: int | None = None, compute_dtype: torch.dtype = torch.float32,
        readout_hidden_width: int | None = None, readout_layers: int = 1,
        characters: Sequence[str] = DEFAULT_CHARACTER_EXPERT_CHARACTERS,
        hl_gauss_bins: int = 128,
        value_min: float = -0.5,
        value_max: float = 7.5,
        hl_gauss_sigma_ratio: float = 0.75,
        stop_gradient: bool = False,
        trunk_grad_scale: float = 0.2,
        config: CriticConfig | None = None,
    ) -> None:
        super().__init__()
        if config is not None:
            layers = config.layers
            readout_layers = config.readout_layers
            hl_gauss_bins = config.hl_gauss_bins
            value_min = config.value_min
            value_max = config.value_max
            hl_gauss_sigma_ratio = config.hl_gauss_sigma_ratio
            stop_gradient = config.stop_gradient
            trunk_grad_scale = config.effective_trunk_grad_scale
        elif stop_gradient:
            trunk_grad_scale = 0.0
        if type(layers) is not int or layers < 1:
            raise ValueError("Critic layers must be an integer of at least 1")
        if type(hl_gauss_bins) is not int or hl_gauss_bins < 2:
            raise ValueError("Critic hl_gauss_bins must be an integer of at least 2")
        if value_min >= value_max:
            raise ValueError("Critic value_min must be strictly less than value_max")
        definition_width = width if definition_width is None else definition_width
        readout_width = feed_forward_width if readout_hidden_width is None else readout_hidden_width
        self._compute_dtype = compute_dtype
        self.hl_gauss_bins = hl_gauss_bins
        self.value_min = float(value_min)
        self.value_max = float(value_max)
        self.hl_gauss_sigma = float(hl_gauss_sigma_ratio) * (self.value_max - self.value_min) / hl_gauss_bins
        self.stop_gradient = bool(stop_gradient) or float(trunk_grad_scale) <= 0.0
        self.trunk_grad_scale = 0.0 if self.stop_gradient else float(trunk_grad_scale)
        self.register_buffer("bin_edges", hl_gauss_bin_edges(self.value_min, self.value_max, hl_gauss_bins), persistent=False)
        self.register_buffer("bin_centers", hl_gauss_bin_centers(self.value_min, self.value_max, hl_gauss_bins), persistent=False)

        self.query = nn.Parameter(torch.randn(1, width) * width**-0.5)
        self._character_ids = {normalize_character_name(name): i for i, name in enumerate(characters)}
        num_char_slots = len(characters) + 1
        # A synthetic frame may omit the character. Real rollout decisions always carry one.
        self.character_embedding = nn.Embedding(num_char_slots, width, padding_idx=len(characters))
        self.scene_embedding = nn.Embedding(len(SCENE_KINDS), width)
        self.ascension_embedding = nn.Embedding(11, width)
        self.ascension_scalar = FrozenLinear(1, width, bias=False, cuda_only=True)
        # Zero-initialized per-(character, ascension) residual prevents one character's high-ascension
        # failures from poisoning another character's value baseline.
        self.character_ascension_residual = nn.Embedding(num_char_slots * 11, width)
        self.act_embedding = nn.Embedding(4, width)
        nn.init.normal_(self.character_embedding.weight[:-1], std=width**-0.5)
        for embedding in (self.scene_embedding, self.ascension_embedding, self.act_embedding):
            nn.init.normal_(embedding.weight, std=width**-0.5)
        nn.init.zeros_(self.character_ascension_residual.weight)
        self.definition_projection: nn.Module = (
            nn.Identity() if definition_width == width
            else FrozenLinear(definition_width, width, bias=False, cuda_only=True)
        )
        self.entity_projection = FrozenLinear(width, width, bias=False, cuda_only=True)
        self.availability = FrozenLinear(2 * len(CriticTokenKind), width, bias=False, cuda_only=True)
        self.token_kind = nn.Embedding(len(CriticTokenKind), width)
        self.draw_position = nn.Embedding(8, width)
        self.encounter_position = nn.Embedding(3, width)
        self.upgrade_projection = FrozenLinear(1, width, bias=False, cuda_only=True)
        self.anchor_position = FrozenLinear(1, width, bias=False, cuda_only=True)
        self.enemy_move = nn.Embedding(move_count, width)
        self.room_kind = nn.Embedding(5, width)
        self.draw_next_turn = nn.Embedding(2, width)
        nn.init.normal_(self.draw_next_turn.weight, std=width**-0.5)
        self.transformer = TransformerStack(width, heads, layers, feed_forward_width)
        self.readout_norm, self.readout_blocks, readout_out_width = _make_readout_mlp(
            width, readout_width, readout_layers,
        )
        self.readout = _make_readout_head(readout_out_width, hl_gauss_bins)
        self.macro_readout = _make_readout_head(readout_out_width, hl_gauss_bins)
        self.win_head = _make_readout_head(readout_out_width, 1)
        self.hp_head = _make_readout_head(readout_out_width, 1)

    def expected_value(self, value_logits: torch.Tensor | CriticOutput) -> torch.Tensor:
        logits = value_logits.value_logits if isinstance(value_logits, CriticOutput) else value_logits
        return hl_gauss_expected_value(logits, self.bin_centers)

    def expected_macro_value(self, value_logits: torch.Tensor | CriticOutput) -> torch.Tensor:
        logits = value_logits.macro_value_logits if isinstance(value_logits, CriticOutput) else value_logits
        return hl_gauss_expected_value(logits, self.bin_centers)

    def hl_gauss_loss(self, value_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        target_probs = hl_gauss_target_probs(targets, self.bin_edges, self.hl_gauss_sigma)
        log_probs = F.log_softmax(value_logits.float(), dim=-1)
        return -(target_probs * log_probs).sum(dim=-1)

    def preview_subnode_wiring(self) -> tuple[set[str], set[str], list[tuple[str, str]]] | None:
        """Declare parallel privileged input embeddings and readout heads for architecture preview."""
        sub_names = [name for name, _ in self.named_children()]
        present = set(sub_names)
        if "transformer" not in present:
            return None
        head_names = [n for n in ("readout", "macro_readout", "win_head", "hp_head") if n in present]
        spine = [n for n in ("transformer", "readout_norm", "readout_blocks") if n in present]
        non_input = set(spine) | set(head_names)
        entries = {n for n in sub_names if n not in non_input}
        exits = set(head_names) if head_names else {spine[-1]}
        edges = [(inp, "transformer") for inp in sub_names if inp in entries]
        for a, b in zip(spine, spine[1:], strict=False):
            edges.append((a, b))
        pre_head = spine[-1]
        for head in head_names:
            edges.append((pre_head, head))
        return (entries, exits, edges) if (entries and exits and edges) else None

    def _project(self, layer: nn.Linear, values: torch.Tensor) -> torch.Tensor:
        dtype = self._compute_dtype if values.is_cuda else torch.float32
        return policy_linear(layer, values if values.dtype == dtype else values.to(dtype))

    def _definition(self, values: torch.Tensor) -> torch.Tensor:
        if isinstance(self.definition_projection, nn.Linear):
            return self._project(self.definition_projection, values)
        return values.float()

    def _lookup_definitions(self, definition_embedding: nn.Embedding, indices: torch.Tensor) -> torch.Tensor:
        # Train the Critic projection, but never the shared Actor vocabulary.
        with torch.no_grad():
            values = definition_embedding(indices).float()
        return self._definition(values)

    def _anchors_projected(self, projected: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        # Row identity distinguishes otherwise identical public entities.
        positions = torch.log1p(rows.float())[:, None]
        return projected + self._project(self.anchor_position, positions)

    def plan_batch(
        self, visible_starts: Sequence[int], inputs: Sequence[CriticInputs] | None,
        *, characters: Sequence[str | None], scene_kinds: Sequence[int],
        ascensions: Sequence[int], acts: Sequence[int],
        hidden_map_counts: NDArray[np.int32] | Sequence[int] | None = None,
        hidden_map_local_rows: NDArray[np.uint32] | None = None,
        packed: PackedCriticBatch | None = None,
    ) -> CriticLayout:
        if packed is None:
            assert inputs is not None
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
            packed.draw_cards, packed.draw_levels, packed.draw_positions, packed.draw_next_turn,
            packed.encounter_ids, packed.encounter_positions,
            packed.enemy_local_rows, packed.enemy_moves,
            packed.room_local_rows, packed.room_kinds, packed.room_event_ids,
            packed.hidden_map_local_rows,
        )
        n_decisions = len(packed.lengths)
        if any(len(col) != n_decisions for col in (characters, scene_kinds, ascensions, acts)):
            raise ValueError(f"Critic requires one character, scene, ascension and act for each of {n_decisions} decisions")
        character_ids = [
            self._character_ids[normalize_character_name(name)] if name is not None else len(self._character_ids)
            for name in characters
        ]

        width = self.query.shape[1]
        head_width = width // self.transformer.blocks[0].self_attention.num_heads
        all_bounds = tuple(packed.starts.tolist())
        num_layers = len(self.transformer.blocks)
        attention: PackedSceneAttention | None = None
        entry_readout: Callable[[], PackedAttention] | None = None
        if num_layers >= 2:
            # Cross-Attention Critic: Layer 0 queries only privileged rows (query + availability +
            # private records) over all [private + public] keys/values, eliminating redundant
            # self-attention and FFN passes over already-encoded public Backbone tokens.
            public_lengths = (
                np.diff(np.asarray(visible_starts, dtype=np.int64))
                if packed.public_slots is not None
                else np.zeros(n_decisions, dtype=np.int64)
            )
            priv_lengths = packed.lengths.astype(np.int64) - public_lengths
            priv_starts_arr = np.empty(n_decisions + 1, dtype=np.int64)
            priv_starts_arr[0] = 0
            np.cumsum(priv_lengths, out=priv_starts_arr[1:])
            total_priv = int(priv_starts_arr[-1])
            if total_priv:
                priv_pos = np.arange(total_priv, dtype=np.int64) - np.repeat(priv_starts_arr[:-1], priv_lengths)
                base_start = np.repeat(packed.starts[:-1].astype(np.int64), priv_lengths)
                pub_skip = np.repeat(public_lengths, priv_lengths)
                entry_rows = base_start + priv_pos + np.where(priv_pos >= 2, pub_skip, 0)
            else:
                entry_rows = np.empty(0, dtype=np.int64)
            priv_bounds = tuple(priv_starts_arr.tolist())
            entry_readout = prepare_readout_attention(all_bounds, priv_bounds, device=device)
            if num_layers >= 3:
                attention = PackedSceneAttention.for_layout(
                    priv_bounds, head_width=head_width, dtype=self._compute_dtype, device=device,
                ).prepare()
            final_query_rows: NDArray[np.integer] = priv_starts_arr[:-1]
            readout = prepare_readout_attention(priv_bounds, tuple(range(len(priv_bounds))), device=device)
        else:
            entry_rows = np.empty(0, dtype=np.int64)
            final_query_rows = query_rows
            readout = prepare_readout_attention(all_bounds, tuple(range(len(all_bounds))), device=device)
        integers = (
            gather, entry_rows, final_query_rows, packed.private_kinds, character_ids, scene_kinds, ascensions, acts,
            *(col if col is not None else () for col in columns),
        )
        return CriticLayout(packed, integers, attention, readout, entry_readout)

    def _readout_context(
        self, batch: PreparedCriticBatch, packed_visible: torch.Tensor, packed_enemy_anchors: torch.Tensor | None,
        packed_room_anchors: torch.Tensor | None, definition_embedding: nn.Embedding,
        *, enemy_indices: torch.Tensor | None = None, room_visible_src: torch.Tensor | None = None,
        room_order: torch.Tensor | None = None, packed_hidden_map_anchors: torch.Tensor | None = None,
        stop_gradient: bool | None = None,
    ) -> torch.Tensor:
        packed = batch.packed
        detach_trunk = self.stop_gradient if stop_gradient is None else stop_gradient
        trunk_scale = 0.0 if detach_trunk else self.trunk_grad_scale
        token_dtype = self._compute_dtype if packed_visible.is_cuda else torch.float32
        asc_scaled = (batch.ascensions.float() * 0.1)[:, None]
        char_asc_idx = batch.character_ids * 11 + batch.ascensions
        queries = (
            self.query + self.character_embedding(batch.character_ids)
            + self.scene_embedding(batch.scene_kinds)
            + self.ascension_embedding(batch.ascensions)
            + self._project(self.ascension_scalar, asc_scaled).float()
            + self.character_ascension_residual(char_asc_idx)
            + self.act_embedding(batch.acts)
        ).to(token_dtype)
        values = [queries, self._project(self.availability, batch.availability)]
        visible_src = _scale_trunk_grad(packed_visible, trunk_scale)
        proj_visible = (
            self._project(self.entity_projection, visible_src)
            if packed.public_slots is not None or enemy_indices is not None or room_visible_src is not None
            else None
        )
        if packed.public_slots is not None:
            assert proj_visible is not None
            values.append(proj_visible)

        records: list[torch.Tensor] = []
        if packed.private_slots.size:
            (
                cards_idx, levels_idx, draw_pos, draw_next_turn_idx,
                encounter_ids, encounter_pos,
                enemies, moves, rooms, kinds, room_event_ids, hidden_map_rows,
            ) = batch.columns
            if packed.draw_cards is not None:
                cards = self._lookup_definitions(definition_embedding, cards_idx)
                levels = levels_idx.float()[:, None]
                draw_rec = (
                    cards + self._project(self.upgrade_projection, levels)
                    + self.draw_position(draw_pos)
                )
                if packed.draw_next_turn is not None:
                    draw_rec = draw_rec + self.draw_next_turn(draw_next_turn_idx)
                records.append(draw_rec)
            if packed.encounter_ids is not None:
                encounters = self._lookup_definitions(definition_embedding, encounter_ids)
                records.append(encounters + self.encounter_position(encounter_pos))
            if packed.enemy_local_rows is not None:
                if enemy_indices is not None:
                    assert proj_visible is not None
                    enemy_proj = proj_visible.index_select(0, enemy_indices)
                else:
                    assert packed_enemy_anchors is not None
                    enemy_src = _scale_trunk_grad(packed_enemy_anchors, trunk_scale)
                    enemy_proj = self._project(self.entity_projection, enemy_src)
                records.append(
                    self._anchors_projected(enemy_proj, enemies) + self.enemy_move(moves)
                )
            if packed.room_local_rows is not None:
                if room_visible_src is not None:
                    assert proj_visible is not None
                    room_proj = proj_visible.index_select(0, room_visible_src)
                    if packed_room_anchors is not None:
                        hidden_proj = self._project(self.entity_projection, packed_room_anchors.detach())
                        assert room_order is not None
                        room_proj = torch.cat((room_proj, hidden_proj), dim=0).index_select(0, room_order)
                else:
                    assert packed_room_anchors is not None
                    room_src = _scale_trunk_grad(packed_room_anchors, trunk_scale)
                    room_proj = self._project(self.entity_projection, room_src)
                room_rec = self._anchors_projected(room_proj, rooms) + self.room_kind(kinds - 1)
                if packed.room_event_ids is not None:
                    # Zero-sync masked lookup: room_event_ids == 0 marks absent event IDs and
                    # maps to padding row 0; multiplying by the boolean mask avoids torch.nonzero
                    # host-device synchronization on every microbatch.
                    event_emb = self._lookup_definitions(
                        definition_embedding, room_event_ids,
                    )
                    event_mask = (room_event_ids > 0).to(room_rec.dtype).unsqueeze(-1)
                    room_rec = room_rec + event_emb.to(room_rec.dtype) * event_mask
                records.append(room_rec)
            if packed.hidden_map_local_rows is not None:
                assert packed_hidden_map_anchors is not None
                hidden_map_proj = self._project(self.entity_projection, packed_hidden_map_anchors.detach())
                records.append(self._anchors_projected(hidden_map_proj, hidden_map_rows))
            # Each privileged record enters the Critic Transformer as its own token.
            features = F.gelu(torch.cat(records, dim=0)) + self.token_kind(batch.kinds)
            values.append(features.to(token_dtype))

        tokens = torch.cat(values, dim=0)[batch.gather]
        return self.transformer.packed(
            tokens, batch.attention, compute_dtype=self._compute_dtype,
            entry_readout=batch.entry_readout, readout=batch.readout,
        ).float()

    def _readout_hidden(self, context: torch.Tensor, token_dtype: torch.dtype) -> torch.Tensor:
        h = context
        if len(self.readout_blocks):
            assert self.readout_norm is not None
            h = policy_norm(self.readout_norm, h, out_dtype=token_dtype)
            for layer in self.readout_blocks:
                assert isinstance(layer, FrozenLinear)
                h = relu_squared(policy_linear(layer, h))
        return h.float()

    def _readout_tail(
        self, context: torch.Tensor, token_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_fp32 = self._readout_hidden(context, token_dtype)
        return (
            self.readout(h_fp32),
            self.macro_readout(h_fp32),
            self.win_head(h_fp32).squeeze(-1),
            self.hp_head(h_fp32).squeeze(-1),
        )

    @torch.no_grad()
    def forward_values_only(
        self, batch: PreparedCriticBatch, packed_visible: torch.Tensor, packed_enemy_anchors: torch.Tensor | None,
        packed_room_anchors: torch.Tensor | None, definition_embedding: nn.Embedding,
        *, enemy_indices: torch.Tensor | None = None, room_visible_src: torch.Tensor | None = None,
        room_order: torch.Tensor | None = None, packed_hidden_map_anchors: torch.Tensor | None = None,
        stop_gradient: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sampling-time fast path: compute expected micro & macro values only (skip win/hp heads)."""
        token_dtype = self._compute_dtype if packed_visible.is_cuda else torch.float32
        context = self._readout_context(
            batch, packed_visible, packed_enemy_anchors, packed_room_anchors, definition_embedding,
            enemy_indices=enemy_indices, room_visible_src=room_visible_src, room_order=room_order,
            packed_hidden_map_anchors=packed_hidden_map_anchors,
            stop_gradient=stop_gradient,
        )
        h_fp32 = self._readout_hidden(context, token_dtype)
        return self.expected_value(self.readout(h_fp32)), self.expected_macro_value(self.macro_readout(h_fp32))

    def forward_prepared(
        self, batch: PreparedCriticBatch, packed_visible: torch.Tensor, packed_enemy_anchors: torch.Tensor | None,
        packed_room_anchors: torch.Tensor | None, definition_embedding: nn.Embedding,
        *, enemy_indices: torch.Tensor | None = None, room_visible_src: torch.Tensor | None = None,
        room_order: torch.Tensor | None = None, packed_hidden_map_anchors: torch.Tensor | None = None,
        stop_gradient: bool | None = None,
    ) -> CriticOutput:
        token_dtype = self._compute_dtype if packed_visible.is_cuda else torch.float32
        context = self._readout_context(
            batch, packed_visible, packed_enemy_anchors, packed_room_anchors, definition_embedding,
            enemy_indices=enemy_indices, room_visible_src=room_visible_src, room_order=room_order,
            packed_hidden_map_anchors=packed_hidden_map_anchors,
            stop_gradient=stop_gradient,
        )
        value_logits, macro_value_logits, win_logit, hp_logit = self._readout_tail(
            context, token_dtype,
        )
        return CriticOutput(
            value_logits=value_logits,
            macro_value_logits=macro_value_logits,
            win_logit=win_logit,
            hp_logit=hp_logit,
        )


@dataclass(frozen=True, slots=True, eq=False)
class PreparedCriticInputs:
    packed_visible: torch.Tensor
    batch: PreparedCriticBatch
    enemy_indices: torch.Tensor | None = None
    room_visible_src: torch.Tensor | None = None
    room_hidden: torch.Tensor | None = None
    room_order: torch.Tensor | None = None
    hidden_map_nodes: torch.Tensor | None = None


@dataclass(frozen=True, slots=True, eq=False)
class _CriticPlan:
    anchors: PackedCriticAnchors
    layout: CriticLayout
    transfer: ColumnTransfer | None
    uploaded: DeviceColumns | None = None
    visible_is_identity: bool = False


def _anchor_slab_columns(
    anchors: PackedCriticAnchors,
) -> tuple[tuple[SlabInteger, ...], tuple[SlabFloat, ...]]:
    integers: list[SlabInteger] = [
        anchors.visible_gather,
        anchors.enemy_indices,
        anchors.room_visible_src,
        anchors.room_order,
        anchors.hidden_gather,
    ]
    values: list[SlabFloat] = []
    if (batch := anchors.hidden_map_batch) is not None:
        integers.extend((batch.cat_ids, batch.num_ids))
        values.append(batch.num_vals)
    return tuple(integers), tuple(values)


def critic_plan_slab_columns(
    plan: _CriticPlan,
) -> tuple[tuple[SlabInteger, ...], tuple[SlabFloat, ...]]:
    """Return all host integer and float columns needed to upload a _CriticPlan in a joint slab."""
    anchor_integers, anchor_values = _anchor_slab_columns(plan.anchors)
    return (*plan.layout.integers, *anchor_integers), (plan.layout.packed.availability, *anchor_values)


def plan_critic_from_native(
    critic: CriticHead,
    anchors: PackedCriticAnchors,
    packed: PackedCriticBatch,
    *,
    device: torch.device,
    characters: Sequence[str | None], scene_kinds: Sequence[int],
    ascensions: Sequence[int], acts: Sequence[int],
    stage: bool = True,
) -> _CriticPlan:
    layout = critic.plan_batch(
        anchors.visible_starts,
        None,
        characters=characters,
        scene_kinds=scene_kinds,
        ascensions=ascensions, acts=acts,
        hidden_map_counts=anchors.hidden_map_counts,
        hidden_map_local_rows=anchors.hidden_map_local_rows,
        packed=packed,
    )
    transfer: ColumnTransfer | None = None
    if stage:
        extra_indices, extra_values = _anchor_slab_columns(anchors)
        transfer = layout.stage(device, extra_indices, extra_values)
    vg = anchors.visible_gather
    visible_is_identity = (
        vg.size > 0
        and int(vg[0]) == 0
        and int(vg[-1]) == vg.size - 1
        and bool(np.all(np.diff(vg) == 1))
    )
    return _CriticPlan(anchors, layout, transfer, visible_is_identity=visible_is_identity)


def plan_critic_batch(
    critic: CriticHead, steps: Sequence[RecipeStep],
    inputs: Sequence[CriticInputs], spans: Sequence[tuple[int, int]], *,
    entity_offset: int, device: torch.device,
    stage: bool = True,
) -> _CriticPlan:
    anchors, packed = pack_critic_native(steps, inputs, spans, entity_offset=entity_offset)
    ascensions: list[int] = []
    acts: list[int] = []
    for item in steps:
        frame = item.decision.native_frame
        assert frame is not None
        ascensions.append(frame.ascension)
        acts.append(frame.act)
    return plan_critic_from_native(
        critic, anchors, packed, device=device, stage=stage,
        characters=tuple(item.character for item in steps),
        scene_kinds=tuple(item.scene_kind for item in steps),
        ascensions=ascensions, acts=acts,
    )


def bind_critic_inputs(
    plan: _CriticPlan, source: torch.Tensor, *,
    device: torch.device, final_norm: nn.RMSNorm, entities: StructuredTokenEncoder,
    pre_normalized: bool = False,
    uploaded: DeviceColumns | None = None,
    stop_gradient: bool = False,
) -> PreparedCriticInputs:
    anchors = plan.anchors
    columns = (anchors.visible_gather, anchors.enemy_indices, anchors.room_visible_src, anchors.room_order, anchors.hidden_gather)
    resolved_uploaded = (
        uploaded
        if uploaded is not None
        else (
            plan.uploaded
            if plan.uploaded is not None
            else (None if plan.transfer is None else plan.transfer.bind(device))
        )
    )
    if device.type == "cuda" and torch.is_grad_enabled() and resolved_uploaded is None:
        raise RuntimeError("CUDA training requires a bound ColumnTransfer Pinned Slab for critic inputs")
    if resolved_uploaded is not None:
        visible, enemies, rooms, order, hidden_gather = (resolved_uploaded[col] for col in columns)
    else:
        visible, enemies, rooms, order, hidden_gather = pack_indices_to_device(columns, device)
    with torch.set_grad_enabled(torch.is_grad_enabled() and not stop_gradient):
        if plan.visible_is_identity and len(source) == len(anchors.visible_gather):
            selected = source
        else:
            selected = select_rows(source, visible)
        out_dtype = entities.compute_dtype if source.is_cuda else torch.float32
        packed_visible = selected if pre_normalized else policy_norm(final_norm, selected, out_dtype=out_dtype)
    enemy_indices = enemies if len(enemies) else None
    room_visible_src = rooms if len(rooms) else None
    room_hidden: torch.Tensor | None = None
    hidden_map_nodes: torch.Tensor | None = None
    if (hidden_batch := anchors.hidden_map_batch) is not None:
        with torch.no_grad():
            if resolved_uploaded is not None:
                hm_cat = resolved_uploaded[hidden_batch.cat_ids].view(hidden_batch.cat_ids.shape)
                hm_num = resolved_uploaded[hidden_batch.num_ids].view(hidden_batch.num_ids.shape)
                hm_val = resolved_uploaded[hidden_batch.num_vals].view(hidden_batch.num_vals.shape)
            else:
                hm_cat, hm_num = pack_indices_to_device(
                    (hidden_batch.cat_ids.reshape(-1), hidden_batch.num_ids.reshape(-1)), device,
                )
                hm_cat = hm_cat.view(hidden_batch.cat_ids.shape)
                hm_num = hm_num.view(hidden_batch.num_ids.shape)
                hm_val = to_device(hidden_batch.num_vals.reshape(-1), device, dtype=torch.float32).view(
                    hidden_batch.num_vals.shape,
                )
            hidden = entities.encode_flat(hm_cat, hm_num, hm_val)
            if len(hidden_gather):
                hidden = hidden.index_select(0, hidden_gather)
            if not hidden.is_cuda:
                hidden = hidden.float()
        split = anchors.hidden_room_count
        room_hidden = hidden[:split] if split else None
        hidden_map_nodes = hidden[split:] if split < len(hidden) else None
    room_order = order if room_visible_src is not None and room_hidden is not None else None

    return PreparedCriticInputs(
        packed_visible=packed_visible,
        batch=plan.layout.bind(device, resolved_uploaded),
        enemy_indices=enemy_indices,
        room_visible_src=room_visible_src,
        room_hidden=room_hidden,
        room_order=room_order,
        hidden_map_nodes=hidden_map_nodes,
    )


def critic_from_prepared(
    critic: CriticHead, prepared: PreparedCriticInputs,
    definition_embedding: nn.Embedding,
    *, stop_gradient: bool | None = None,
) -> CriticOutput:
    return critic.forward_prepared(
        prepared.batch, prepared.packed_visible, None, prepared.room_hidden,
        definition_embedding, enemy_indices=prepared.enemy_indices,
        room_visible_src=prepared.room_visible_src, room_order=prepared.room_order,
        packed_hidden_map_anchors=prepared.hidden_map_nodes,
        stop_gradient=stop_gradient,
    )
