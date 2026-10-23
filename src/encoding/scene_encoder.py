"""Encode all observable entities, block states and summaries in one Transformer.

References only route relation bias and output rows; they are never learned
features. Maps remain separately addressable for temporal map-version handling.
"""

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from encoding.arrays import ArraySceneInput, batch_arrays
from encoding.owner_layout import OwnerLayout, prepare_owner_layout
from encoding.prepared import PreparedSceneInput
from encoding.scene_input import BLOCK_ORDER, BlockStatus, SceneInput
from encoding.swiglu import swiglu
from encoding.tensors import EntityBatch, EntityEncoder, Vocabulary
from game.observation import ProtocolError


def swiglu_dimension(dimension: int) -> int:
    """Round the parameter-matched 8d/3 gated FFN width up to eight."""
    return ((8 * dimension + 23) // 24) * 8


def scene_entity_width(entities: int, summary_tokens: int) -> int:
    """Align the actual Scene token axis, including its always-valid headers."""
    offset = summary_tokens + len(BLOCK_ORDER) + 1
    return ((entities + offset + 31) // 32) * 32 - offset


class SceneTransformerLayer(nn.TransformerEncoderLayer):
    """Post-LayerNorm encoder with a gated, bias-free feed-forward block."""

    def __init__(self, dimension: int, heads: int, ffn_dimension: int) -> None:
        super().__init__(dimension, heads, dim_feedforward=ffn_dimension,
                         activation=F.silu, dropout=0.0, batch_first=True, bias=False)
        self.value = nn.Linear(dimension, ffn_dimension, bias=False)

    def _ff_block(self, x: Tensor) -> Tensor:
        # SiLU activation and bias=False both disable the fused encoder path,
        # preserving floating relation bias in evaluation as well as training.
        activated = swiglu(self.linear1(x), self.value(x))
        result = self.dropout2(self.linear2(self.dropout(activated)))
        if not isinstance(result, Tensor):
            raise TypeError('Scene feed-forward block must return a tensor')
        return result


@dataclass(frozen=True)
class SceneVectors:
    records: Tensor
    mask: Tensor
    references: tuple[tuple[str, ...], ...]
    maps: Tensor
    map_mask: Tensor
    map_references: tuple[tuple[str, ...], ...]
    block_headers: Tensor
    block_kinds: tuple[str, ...]
    attachments: Tensor
    attachment_references: tuple[tuple[str, ...], ...]
    summaries: Tensor


def _gather_scene_rows(values: Tensor, indices: Sequence[Tensor]) -> tuple[Tensor, Tensor]:
    """Route CPU entity indices with a fixed number of device operations per batch."""
    selected = nn.utils.rnn.pad_sequence(list(indices), batch_first=True).to(values.device)
    lengths = torch.tensor([len(row) for row in indices], device=values.device)
    mask = torch.arange(selected.shape[1], device=values.device)[None, :] < lengths[:, None]
    vectors = values.gather(1, selected[..., None].expand(-1, -1, values.shape[-1]))
    return vectors.masked_fill(~mask[..., None], 0), mask


def _gather_scene_row_groups(
    values: Tensor, groups: Sequence[Sequence[Tensor]],
) -> tuple[tuple[Tensor, Tensor], ...]:
    """Gather independently padded output groups in one bounded Scene batch."""
    selections = [nn.utils.rnn.pad_sequence(list(indices), batch_first=True) for indices in groups]
    widths = [selected.shape[1] for selected in selections]
    selected = torch.cat(selections, dim=1).to(values.device)
    # Routing metadata is CPU-owned. Build the masks before transferring them,
    # avoiding per-output device dispatch while preserving independent padding.
    masks = [torch.arange(width)[None, :] < torch.tensor([len(row) for row in indices])[:, None]
             for width, indices in zip(widths, groups, strict=True)]
    mask = torch.cat(masks, dim=1).to(values.device)
    vectors = values.gather(1, selected[..., None].expand(-1, -1, values.shape[-1]))
    vectors = vectors.masked_fill(~mask[..., None], 0)
    return tuple(zip(torch.split(vectors, widths, dim=1), torch.split(mask, widths, dim=1),
                     strict=True))


class SceneInputEncoder(nn.Module):
    """One shared bidirectional stack for entities, block states and summaries.

    Ordinary attributes are encoded in bulk and summed into immediate owners.
    Legal targets and cross-linked attributes retain independent pointer rows.
    Typed attention biases encode both directions of remaining observed edges.
    Inputs are already normalized by SceneInputAdapter.encode or SceneInput.from_dict.
    """

    def __init__(
        self, vocabulary: Vocabulary, *, dimension: int = 64,
        heads: int = 4, layers: int = 2, max_entities: int = 4096, loops: int = 1,
        summary_tokens: int = 1, ffn_dimension: int = 0,
        owner_slots: int = 1, field_dimension: int = 0,
    ) -> None:
        super().__init__()
        if dimension < 1 or heads < 1 or dimension % heads or layers < 1:
            raise ValueError("positive dimension divisible by heads and positive layers required")
        if max_entities < 1:
            raise ValueError("max_entities must be positive")
        if type(loops) is not int or loops < 1:
            raise ValueError("Scene loops must be a positive integer")
        if type(summary_tokens) is not int or summary_tokens < 1:
            raise ValueError("summary_tokens must be a positive integer")
        if type(ffn_dimension) is not int or ffn_dimension < 0:
            raise ValueError("Scene FFN dimension must be a nonnegative integer")
        if type(owner_slots) is not int or owner_slots not in (1, 2):
            raise ValueError("owner_slots must be one or two")
        if type(field_dimension) is not int or field_dimension < 0:
            raise ValueError("field_dimension must be a nonnegative integer")
        self.owner_slots = owner_slots
        self.field_dimension = field_dimension or dimension
        self.ffn_dimension = ffn_dimension or swiglu_dimension(dimension)
        self.vocabulary = vocabulary
        self.max_entities = max_entities
        self.dimension = dimension
        self.heads = heads
        self.loops = loops
        self.activation_checkpointing = False
        self.fields = EntityEncoder(vocabulary, dimension=self.field_dimension)
        self.main_projection = (nn.Identity() if self.field_dimension == dimension else
                                nn.Linear(self.field_dimension, dimension, bias=False))
        self.owner_fields = nn.Sequential(
            nn.Linear(self.field_dimension, self.field_dimension), nn.SiLU(),
            nn.Linear(self.field_dimension, dimension, bias=False),
        )
        self.attribute_slot = nn.Parameter(torch.randn(dimension) / math.sqrt(dimension))
        self.block_types = nn.Embedding(len(BLOCK_ORDER) + 1, dimension)
        self.block_states = nn.Embedding(len(BlockStatus), dimension)
        self.summary_queries = nn.Parameter(torch.randn(summary_tokens, dimension) / math.sqrt(dimension))
        # The two head groups distinguish source attending target from target
        # attending source. Project the existing typed relation embeddings once.
        self.relation_bias = nn.Linear(self.field_dimension, 2 * heads, bias=False)
        self.interaction = nn.TransformerEncoder(
            SceneTransformerLayer(dimension, heads, self.ffn_dimension),
            layers, enable_nested_tensor=False,
        )

    def forward(self, scenes: Sequence[SceneInput], *,
                referenced_refs: Sequence[Collection[str]] | None = None) -> SceneVectors:
        if not scenes:
            raise ProtocolError("empty scene batch")
        inputs = [ArraySceneInput.from_scene(scene, self.vocabulary,
                                            max_entities=len(scene.all_entities))
                  for scene in scenes]
        return self.forward_arrays(inputs, referenced_refs=referenced_refs)

    def forward_prepared(self, scenes: Sequence[SceneInput],
                         prepared: Sequence[PreparedSceneInput], *,
                         referenced_refs: Sequence[Collection[str]] | None = None) -> SceneVectors:
        """Convert validated legacy prepared records without changing raw fields."""
        if len(scenes) != len(prepared):
            raise ProtocolError('prepared scene count mismatch')
        for scene, item in zip(scenes, prepared, strict=True):
            item.validate_scene(scene)
        return self.forward_arrays(
            [ArraySceneInput.from_prepared(scene, item)
             for scene, item in zip(scenes, prepared, strict=True)],
            referenced_refs=referenced_refs,
        )

    def forward_arrays(self, inputs: Sequence[ArraySceneInput], *,
                       padded_entities: int | None = None,
                       referenced_refs: Sequence[Collection[str]] | None = None,
                       layouts: Sequence[OwnerLayout] | None = None) -> SceneVectors:
        """Encode exact raw arrays using a public-observation/legal-space layout."""
        if not inputs:
            raise ProtocolError('empty array scene batch')
        if referenced_refs is not None and len(referenced_refs) != len(inputs):
            raise ProtocolError('legal reference scene count mismatch')
        if layouts is None:
            layouts = [prepare_owner_layout(
                item, self.vocabulary, owner_slots=self.owner_slots,
                referenced_refs=() if referenced_refs is None else referenced_refs[index],
            ) for index, item in enumerate(inputs)]
        if len(layouts) != len(inputs):
            raise ProtocolError('owner layout scene count mismatch')
        for item, layout in zip(inputs, layouts, strict=True):
            if layout.references != item.references or layout.owner_slots != self.owner_slots:
                raise ProtocolError('owner layout does not match scene or configuration')
        width = max(layout.interaction_count for layout in layouts)
        if width > self.max_entities:
            raise ProtocolError('entity resource limit exceeded')
        if padded_entities is not None:
            if type(padded_entities) is not int or padded_entities < width:
                raise ProtocolError('Scene padding must retain every interaction token')
            if padded_entities > scene_entity_width(self.max_entities, len(self.summary_queries)):
                raise ProtocolError('padded Scene entity resource limit exceeded')
            width = padded_entities
        # The raw field axis is independent of the bounded global interaction
        # axis: folding changes K/V capacity, not the lossless source arrays.
        batch = batch_arrays(inputs, self.vocabulary,
                             max_entities=max(len(item.references) for item in inputs))
        block_ids = nn.utils.rnn.pad_sequence(
            [layout.block_ids for layout in layouts], batch_first=True)
        block_ids = F.pad(block_ids, (0, width - block_ids.shape[1]))
        return self._encode_layout(
            batch, layouts=layouts, width=width,
            state_ids=torch.stack([item.block_states for item in inputs]), block_ids=block_ids,
            record_indices=[layout.record_indices for layout in layouts],
            map_indices=[layout.map_indices for layout in layouts],
            attachment_indices=[layout.attachment_indices for layout in layouts],
            references=tuple(layout.record_references for layout in layouts),
            map_references=tuple(layout.map_references for layout in layouts),
            attachment_references=tuple(layout.attachment_references for layout in layouts),
        )

    def forward_tokens(self, fields: Tensor) -> tuple[Tensor, Tensor]:
        """Interact pre-encoded rows with the ordinary shared summary queries.

        Spatial branches supply their own identity and position features. This
        interface has no block headers or padding: all supplied rows are valid.
        """
        if fields.shape[1] > self.max_entities:
            raise ProtocolError('entity resource limit exceeded')
        summaries = self.summary_queries[None].expand(fields.shape[0], -1, -1)
        tokens = torch.cat((summaries, fields), dim=1).to(fields.dtype)
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            tokens = checkpoint(self._injected_interaction, tokens, use_reentrant=False)
        else:
            tokens = self._injected_interaction(tokens)
        return tokens[:, :summaries.shape[1]], tokens[:, summaries.shape[1]:]

    def _injected_interaction(self, tokens: Tensor) -> Tensor:
        for _ in range(self.loops):
            tokens = self.interaction(tokens)
        return tokens

    def _attention_bias(self, batch: EntityBatch, valid: Tensor, offset: int) -> Tensor:
        """Allocate one additive mask, including padding and summed typed edges."""
        count, length = valid.shape
        edges = batch.relations
        # A relation contributes in both directions, with independent learned
        # biases. index_put accumulation also preserves overlapping edge types.
        relation_values: Tensor = self.relation_bias(self.fields.relation_embedding.weight)
        bias = relation_values.new_zeros((count, self.heads, length, length))
        values = relation_values[edges[:, 2]].reshape(-1, 2, self.heads)
        head_ids = torch.arange(self.heads, device=bias.device)[None, :]
        rows = edges[:, 0, None]
        sources = edges[:, 1, None] + offset
        targets = edges[:, 3, None] + offset
        bias.index_put_((rows, head_ids, sources, targets), values[:, 0], accumulate=True)
        bias.index_put_((rows, head_ids, targets, sources), values[:, 1], accumulate=True)
        # This mask is newly owned here; index_put backward needs its indices,
        # not the unmasked buffer. Avoid a second dense attention allocation.
        bias.masked_fill_(~valid[:, None, None, :], float("-inf"))
        return bias.reshape(count * self.heads, length, length)

    def _interaction_stack(self, tokens: Tensor, batch: EntityBatch, valid: Tensor,
                           offset: int) -> Tensor:
        # Construct the dense, differentiable relation mask inside the region:
        # retaining it as a checkpoint input would keep a quadratic allocation
        # for every Scene bucket until backward.
        bias = self._attention_bias(batch, valid, offset)
        for _ in range(self.loops):
            tokens = self.interaction(tokens, mask=bias)
            tokens = tokens.masked_fill(~valid[..., None], 0)
        return tokens

    def _encode_layout(self, batch: EntityBatch, *, layouts: Sequence[OwnerLayout],
                       width: int, state_ids: Tensor, block_ids: Tensor,
                       record_indices: Sequence[Tensor], map_indices: Sequence[Tensor],
                       attachment_indices: Sequence[Tensor],
                       references: tuple[tuple[str, ...], ...],
                       map_references: tuple[tuple[str, ...], ...],
                       attachment_references: tuple[tuple[str, ...], ...]) -> SceneVectors:
        """Shared learned core with tensor routing and static reference metadata.

        Callers resolve reference names before this boundary. Extracting Python
        indices from tensors here introduces data-dependent symbols in export.
        """
        batch = batch.to(self.block_types.weight.device)
        raw_fields = self.fields(batch)
        device = raw_fields.device
        # Flatten all scenes into a single index space. Neural field encoding
        # and owner aggregation each run once for the whole batch.
        raw_width = raw_fields.shape[1]
        main_sources = torch.cat([layout.main_indices + index * raw_width
                                  for index, layout in enumerate(layouts)]).to(device)
        main_targets = torch.cat([torch.arange(len(layout.main_indices)) + index * width
                                  for index, layout in enumerate(layouts)]).to(device)
        field_sources = torch.cat([layout.field_indices + index * raw_width
                                   for index, layout in enumerate(layouts)]).to(device)
        field_targets = torch.cat([layout.field_owners + index * width
                                   for index, layout in enumerate(layouts)]).to(device)
        flattened = raw_fields.reshape(-1, self.field_dimension)
        fields = raw_fields.new_zeros((len(layouts) * width, self.dimension))
        fields = fields.index_copy(0, main_targets, self.main_projection(flattened[main_sources]))
        if len(field_sources):
            aggregate = fields.new_zeros(fields.shape).index_add(
                0, field_targets, self.owner_fields(flattened[field_sources]))
            if self.owner_slots == 1:
                fields = fields + aggregate
            else:
                summary_sources = torch.cat([
                    layout.summary_owners + index * width
                    for index, layout in enumerate(layouts)]).to(device)
                summary_targets = torch.cat([
                    torch.arange(len(layout.summary_owners)) + len(layout.main_indices) + index * width
                    for index, layout in enumerate(layouts)]).to(device)
                fields = fields.index_copy(0, summary_targets,
                                           aggregate[summary_sources] + self.attribute_slot)
        fields = fields.reshape(len(layouts), width, self.dimension)
        mask = torch.arange(width)[None] < torch.tensor([
            layout.interaction_count for layout in layouts])[:, None]
        edges = torch.cat([torch.cat((torch.full((len(layout.relations), 1), index,
                                                 dtype=torch.int64), layout.relations), dim=1)
                           for index, layout in enumerate(layouts)])
        batch = replace(batch, mask=mask.to(device), relations=edges.to(device))
        kinds = (*BLOCK_ORDER, "map_node")
        state_ids = state_ids.to(fields.device)
        block_ids = block_ids.to(fields.device)
        headers = self.block_types(torch.arange(len(kinds), device=fields.device))[None] + (
            self.block_states(state_ids)
        )
        # Root block identity also tags its entire ownership subtree. Explicit
        # typed edges below preserve the individual immediate parent links.
        count = len(batch.references)
        summaries = self.summary_queries[None].expand(count, -1, -1)
        offset = summaries.shape[1] + len(kinds)
        tokens = torch.cat((summaries, headers, fields + self.block_types(block_ids)), dim=1).to(
            fields.dtype)
        valid = torch.cat((batch.mask.new_ones((count, offset)), batch.mask), dim=1)
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            tokens = checkpoint(self._interaction_stack, tokens, batch, valid, offset,
                                use_reentrant=False)
        else:
            tokens = self._interaction_stack(tokens, batch, valid, offset)
        entity_rows = tokens[:, offset:]
        (records, mask), (maps, map_mask), (attachments, _) = _gather_scene_row_groups(
            entity_rows, (record_indices, map_indices, attachment_indices))
        return SceneVectors(
            records, mask, references, maps, map_mask, map_references,
            tokens[:, summaries.shape[1]:offset], kinds, attachments, attachment_references,
            tokens[:, :summaries.shape[1]],
        )
