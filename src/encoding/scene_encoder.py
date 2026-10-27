"""Encode all observable entities, block states and summaries in one Transformer.

References only route observed relationships and output rows; they are never learned
features. Maps remain separately addressable for temporal map-version handling.
"""

import math
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from encoding.arrays import ArraySceneInput, batch_arrays
from encoding.attachment_fusion import (
    AttachmentGates,
    AttachmentRouting,
    prepare_attachment_routing,
)
from encoding.compilation import (
    compile_inference_function,
    compile_training_function,
    inference_input,
)
from encoding.normalization import RMSNorm
from encoding.owner_layout import OwnerLayout, prepare_owner_layout
from encoding.prepared import PreparedSceneInput
from encoding.scene_attention import AttentionBackend, scene_attention
from encoding.scene_input import BLOCK_ORDER, BlockStatus, SceneInput
from encoding.subject_relations import SubjectRelationEncoder
from encoding.swiglu import swiglu
from encoding.tensors import EntityBatch, EntityEncoder, Vocabulary
from game.observation import ProtocolError


def swiglu_dimension(dimension: int) -> int:
    """Round the parameter-matched 8d/3 gated FFN width up to eight."""
    return ((8 * dimension + 23) // 24) * 8


def scene_entity_width(entities: int, summary_tokens: int) -> int:
    """Align subjects plus summary queries to the Scene token bucket."""
    offset = summary_tokens
    return ((entities + offset + 31) // 32) * 32 - offset


class SceneTransformerLayer(nn.TransformerEncoderLayer):
    """Pre-RMSNorm encoder with depth-scaled residual updates."""

    def __init__(self, dimension: int, heads: int, ffn_dimension: int, *,
                 residual_scale: float = 1.0) -> None:
        super().__init__(dimension, heads, dim_feedforward=ffn_dimension,
                         activation=F.silu, dropout=0.0, batch_first=True, bias=False,
                         norm_first=True)
        if not math.isfinite(residual_scale) or not 0 < residual_scale <= 1:
            raise ValueError('Scene residual scale must be finite and in (0, 1]')
        self.residual_scale = residual_scale
        # The inherited attribute annotations require LayerNorm, while our
        # explicit forward supports the shared RMSNorm modules instead.
        self.add_module('norm1', RMSNorm(dimension, eps=1e-6))
        self.add_module('norm2', RMSNorm(dimension, eps=1e-6))
        self.value = nn.Linear(dimension, ffn_dimension, bias=False)
        self.attention_backend: AttentionBackend = 'auto'

    def forward(self, src: Tensor, src_mask: Tensor | None = None,
                src_key_padding_mask: Tensor | None = None, is_causal: bool = False) -> Tensor:
        """Keep QKV/projection weights shared across the SDPA and Metal paths."""
        if src_mask is not None or is_causal:
            raise ValueError('Scene attention is noncausal and accepts only key padding')
        valid = None
        if src_key_padding_mask is not None:
            if src_key_padding_mask.dtype != torch.bool:
                raise ValueError('Scene key padding must be boolean')
            valid = ~src_key_padding_mask
        x = src
        normalized = self.norm1(x)
        batch, length, dimension = normalized.shape
        heads = self.self_attn.num_heads
        width = dimension // heads
        packed = F.linear(normalized, self.self_attn.in_proj_weight,
                          self.self_attn.in_proj_bias)
        q, k, v = (part.reshape(batch, length, heads, width).transpose(1, 2)
                   for part in packed.chunk(3, dim=-1))
        attended = scene_attention(q, k, v, valid, backend=self.attention_backend)
        attended = attended.transpose(1, 2).reshape(batch, length, dimension)
        update = self.dropout1(self.self_attn.out_proj(attended))
        x = x + self.residual_scale * update
        result: Tensor = x + self.residual_scale * self._ff_block(self.norm2(x))
        return result

    def _ff_block(self, x: Tensor) -> Tensor:
        # SiLU activation and bias=False disable the standard fused encoder
        # path, preserving the explicit pre-RMSNorm and residual-scale contract.
        activated = swiglu(self.linear1(x), self.value(x))
        result = self.dropout2(self.linear2(self.dropout(activated)))
        if not isinstance(result, Tensor):
            raise TypeError('Scene feed-forward block must return a tensor')
        return result


class SceneInteraction(nn.Module):
    """Own independently initialized layers without cloning the first layer."""

    def __init__(self, dimension: int, heads: int, ffn_dimension: int, *,
                 layers: int, loops: int) -> None:
        super().__init__()
        # Two residual branches per executed layer. Shared passes count toward
        # depth even though they do not add independently trainable parameters.
        scale = 1 / math.sqrt(2 * layers * loops)
        self.layers = nn.ModuleList(
            SceneTransformerLayer(dimension, heads, ffn_dimension, residual_scale=scale)
            for _ in range(layers)
        )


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

    Typed attachments are encoded bottom-up within their immediate owners.
    Only real subjects retain independent pointer rows.
    Remaining observed relationships enter the subjects before interaction.
    Inputs are already normalized by SceneInputAdapter.encode or SceneInput.from_dict.
    """

    def __init__(
        self, vocabulary: Vocabulary, *, dimension: int = 64,
        heads: int = 4, layers: int = 2, max_entities: int = 4096, loops: int = 1,
        summary_tokens: int = 1, ffn_dimension: int = 0,
        field_dimension: int = 0, identity_embedding_dim: int = 8,
        category_embedding_dim: int = 8, number_embedding_dim: int = 8,
        attribute_dimension: int = 32,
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
        if type(field_dimension) is not int or field_dimension < 0:
            raise ValueError("field_dimension must be a nonnegative integer")
        self.field_dimension = field_dimension or dimension
        self.ffn_dimension = ffn_dimension or swiglu_dimension(dimension)
        self.vocabulary = vocabulary
        self.max_entities = max_entities
        self.dimension = dimension
        self.heads = heads
        self.loops = loops
        self.activation_checkpointing = False
        self.attention_backend: AttentionBackend = 'auto'
        self._compiled_interaction: Callable[[Tensor, Tensor | None, Tensor | None], Tensor] | None = None
        self._compiled_inference: Callable[[Tensor, Tensor | None, Tensor | None], Tensor] | None = None
        if type(attribute_dimension) is not int or attribute_dimension < 1:
            raise ValueError('attribute dimension must be a positive integer')
        self.attribute_dimension = attribute_dimension
        self.number_embedding_dim = number_embedding_dim
        self.fields = EntityEncoder(
            vocabulary, dimension=self.field_dimension, identity_embedding_dim=identity_embedding_dim,
            category_embedding_dim=category_embedding_dim, number_embedding_dim=number_embedding_dim,
            attribute_dimension=attribute_dimension)
        self.main_projection = (nn.Identity() if self.field_dimension == dimension else
                                nn.Linear(self.field_dimension, dimension, bias=False))
        self.attachment_gates = AttachmentGates(dimension, attribute_dimension)
        self.attribute_projection = (nn.Identity() if attribute_dimension == dimension else
                                     nn.Linear(attribute_dimension, dimension, bias=False))
        self.block_types = nn.Embedding(len(BLOCK_ORDER) + 1, dimension)
        self.block_states = nn.Embedding(len(BlockStatus), dimension)
        self.block_projection = nn.Linear((len(BLOCK_ORDER) + 1) * dimension, dimension, bias=False)
        self.summary_queries = nn.Parameter(torch.randn(summary_tokens, dimension) / math.sqrt(dimension))
        self.subject_relations = SubjectRelationEncoder(dimension, number_embedding_dim=number_embedding_dim)
        self.interaction = SceneInteraction(dimension, heads, self.ffn_dimension,
                                            layers=layers, loops=loops)
        self.input_norm = RMSNorm(dimension, eps=1e-6, elementwise_affine=False)
        self.output_norm = RMSNorm(dimension, eps=1e-6)

    def set_attention_backend(self, backend: str) -> None:
        """Backend changes invalidate compiled closures but preserve all weights."""
        if backend not in ('auto', 'sdpa', 'tilelang'):
            raise ValueError(f'unsupported Scene attention backend: {backend}')
        if backend == self.attention_backend:
            return
        selected: AttentionBackend = ('tilelang' if backend == 'tilelang' else
                                      'sdpa' if backend == 'sdpa' else 'auto')
        self.attention_backend = selected
        for layer in self.interaction.layers:
            assert isinstance(layer, SceneTransformerLayer)
            layer.attention_backend = selected
        if self._compiled_interaction is not None or self._compiled_inference is not None:
            self.set_compilation(True)

    def set_compilation(self, enabled: bool) -> None:
        """Compile only the tensor stack, preserving the original module weights."""
        self._compiled_interaction = (compile_training_function(
            self._tensor_interaction, device=self.summary_queries.device, retain_graph=True,
        ) if enabled else None)
        self._compiled_inference = (compile_inference_function(
            self._tensor_interaction, device=self.summary_queries.device,
        ) if enabled else None)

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
                item, self.vocabulary,
                referenced_refs=() if referenced_refs is None else referenced_refs[index],
            ) for index, item in enumerate(inputs)]
        if len(layouts) != len(inputs):
            raise ProtocolError('owner layout scene count mismatch')
        for item, layout in zip(inputs, layouts, strict=True):
            if layout.references != item.references:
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
            attachment_routing=prepare_attachment_routing(layouts, batch.mask.shape[1]),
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
        return self._run_interaction(tokens, None, None)

    def _tensor_interaction(self, tokens: Tensor, padding: Tensor | None,
                            valid: Tensor | None) -> Tensor:
        # The direct input path retains object identity even if contextual
        # updates become identical across rows. Separate normalization keeps
        # a large common stack update from rescaling this path away.
        identity: Tensor = self.input_norm(tokens)
        for _ in range(self.loops):
            for layer in self.interaction.layers:
                assert isinstance(layer, SceneTransformerLayer)
                tokens = layer(tokens, src_key_padding_mask=padding, is_causal=False)
            if valid is not None:
                tokens = tokens.masked_fill(~valid[..., None], 0)
        output: Tensor = (identity + self.output_norm(tokens)) / math.sqrt(2)
        return output if valid is None else output.masked_fill(~valid[..., None], 0)

    def _run_interaction(self, tokens: Tensor, padding: Tensor | None,
                         valid: Tensor | None) -> Tensor:
        if (torch.is_autocast_enabled(tokens.device.type)
                and torch.get_autocast_dtype(tokens.device.type) == torch.bfloat16):
            tokens = tokens.to(torch.bfloat16)
        stack: Callable[[Tensor, Tensor | None, Tensor | None], Tensor] = self._tensor_interaction
        if self.training and torch.is_grad_enabled() and self._compiled_interaction is not None:
            stack = self._compiled_interaction
        elif not self.training and not torch.is_grad_enabled() and self._compiled_inference is not None:
            stack = self._compiled_inference
        if stack is self._compiled_inference:
            count, length = tokens.shape[:2]
            if valid is None:
                valid = (torch.ones(tokens.shape[:2], dtype=torch.bool, device=tokens.device)
                         if padding is None else ~padding)
            tokens = inference_input(tokens, (0, 1))
            valid = inference_input(valid, (0, 1))
            # Dummy batch rows are isolated; keep their softmax readable rather
            # than running an all-masked attention and slicing away NaNs later.
            valid[count:, 0] = True
            padding = inference_input(~valid, (0, 1))
            return stack(tokens, padding, valid)[:count, :length]
        if tokens.device.type == 'mps' and stack != self._tensor_interaction:
            # Batch and token axes vary independently, even when both happen to
            # be 32. Duck shaping otherwise aliases them through the masks and
            # MPS SDPA lowering can fail to split its symbolic iteration ranges.
            # Mark every input: an unmarked mask can merge the axes again.
            for inputs in (tokens, padding, valid):
                if inputs is not None:
                    torch._dynamo.mark_dynamic(inputs, [0, 1])
        return stack(tokens, padding, valid)

    def _interaction_stack(self, tokens: Tensor, valid: Tensor) -> Tensor:
        # A linear-size boolean key mask carries no learned pairwise bias and
        # has no cross-layer gradient accumulation.
        return self._run_interaction(tokens, ~valid, valid)

    def _encode_layout(self, batch: EntityBatch, *, layouts: Sequence[OwnerLayout],
                       width: int, state_ids: Tensor, block_ids: Tensor,
                       attachment_routing: AttachmentRouting,
                       record_indices: Sequence[Tensor], map_indices: Sequence[Tensor],
                       attachment_indices: Sequence[Tensor],
                       references: tuple[tuple[str, ...], ...],
                       map_references: tuple[tuple[str, ...], ...],
                       attachment_references: tuple[tuple[str, ...], ...]) -> SceneVectors:
        """Shared learned core with tensor routing and static reference metadata.

        Callers resolve reference names before this boundary. Extracting Python
        indices from tensors here introduces data-dependent symbols in export.
        """
        device = self.block_types.weight.device
        raw_width = batch.mask.shape[1]
        banks = attachment_routing
        raw_to_subject = banks.raw_to_subject.to(device)
        raw_to_attribute = banks.raw_to_attribute.to(device)
        batch = batch.to(device)
        encoded, relation_numbers = self.fields.forward_groups_with_numbers(
            batch, banks.relations.numbers)
        # Assemble actual object rows once; attributes never occupy a D-wide
        # slot in this bank, including while their ownership tree is completed.
        object_parts = [vectors for kind, vectors in encoded.items() if kind != 'attribute']
        locations = torch.cat([group.locations for kind, group in batch.groups.items()
                               if kind != 'attribute']).to(device)
        raw_locations = locations[:, 0] * raw_width + locations[:, 1]
        compact_fields = torch.cat(object_parts)
        compact_fields = compact_fields.new_zeros((len(banks.raw_subject_indices),
                                                   self.field_dimension)).index_copy(
            0, raw_to_subject[raw_locations], compact_fields)
        flattened = self.main_projection(compact_fields)
        completed = flattened
        completed_attributes = flattened.new_empty((0, self.attribute_dimension))
        if 'attribute' in encoded:
            attribute_locations = batch.groups['attribute'].locations.to(device)
            indices = attribute_locations[:, 0] * raw_width + attribute_locations[:, 1]
            completed_attributes = encoded['attribute'].new_zeros(
                (len(banks.raw_attribute_indices), self.attribute_dimension)).index_copy(
                    0, raw_to_attribute[indices], encoded['attribute'])
        main_raw_sources = torch.cat([layout.main_indices + index * raw_width
                                      for index, layout in enumerate(layouts)]).to(device)
        main_sources = raw_to_subject[main_raw_sources]
        main_targets = torch.cat([torch.arange(len(layout.main_indices)) + index * width
                                  for index, layout in enumerate(layouts)]).to(device)
        for route in banks.levels:
            # Dependency order is required; within each level all attachment
            # kinds with the same real width share one gate invocation.
            by_width: dict[int, list[tuple[int, Tensor]]] = {}
            for edge_index, edge in enumerate(route.edges):
                source = completed_attributes if edge.source_attribute else completed
                values = source[edge.sources.to(device)]
                by_width.setdefault(values.shape[-1], []).append((edge_index, values))
            gated: dict[int, Tensor] = {}
            for grouped in by_width.values():
                values = self.attachment_gates(torch.cat([value for _, value in grouped]))
                parts = values.split([len(value) for _, value in grouped])
                gated.update((index, part) for (index, _), part in zip(grouped, parts, strict=True))
            for edge_index, edge in enumerate(route.edges):
                values = gated[edge_index]
                # Use the activation dtype; only actual owners have pooled
                # rows and a width adapter. Backend accumulation is native.
                pooled = values.new_zeros((len(edge.owners), values.shape[-1])).index_add(
                    0, edge.targets.to(device), values)
                if edge.source_attribute and not edge.target_attribute:
                    pooled = self.attribute_projection(pooled)
                owners = edge.owners.to(device)
                if edge.target_attribute:
                    completed_attributes = completed_attributes.index_add(
                        0, owners, pooled.to(completed_attributes.dtype))
                else:
                    completed = completed.index_add(0, owners, pooled.to(completed.dtype))
        completed = self.subject_relations(completed, banks.relations, relation_numbers)
        fields = flattened.new_zeros((len(layouts) * width, self.dimension))
        fields = fields.index_copy(0, main_targets, completed[main_sources])
        fields = fields.reshape(len(layouts), width, self.dimension)
        mask = torch.arange(width)[None] < torch.tensor([
            layout.interaction_count for layout in layouts])[:, None]
        entity_mask = mask.to(device)
        state_ids = state_ids.to(fields.device)
        block_ids = block_ids.to(fields.device)
        state_values = self.block_states(state_ids).flatten(1)
        context_values = self.block_projection(state_values).to(fields.dtype)
        context_indices = torch.tensor([layout.context_index for layout in layouts], device=device)
        context_update = fields.new_zeros(fields.shape)
        context_update[torch.arange(len(layouts), device=device), context_indices] = context_values
        fields = fields + context_update
        count = len(batch.references)
        summaries = self.summary_queries[None].expand(count, -1, -1)
        offset = summaries.shape[1]
        tokens = torch.cat((summaries, fields + self.block_types(block_ids)), dim=1).to(fields.dtype)
        valid = torch.cat((entity_mask.new_ones((count, offset)), entity_mask), dim=1)
        if self.activation_checkpointing and self.training and torch.is_grad_enabled():
            tokens = checkpoint(self._interaction_stack, tokens, valid, use_reentrant=False)
        else:
            tokens = self._interaction_stack(tokens, valid)
        entity_rows = tokens[:, offset:]
        (records, mask), (maps, map_mask), (attachments, _) = _gather_scene_row_groups(
            entity_rows, (record_indices, map_indices, attachment_indices))
        return SceneVectors(
            records, mask, references, maps, map_mask, map_references,
            tokens.new_empty((count, 0, self.dimension)), (), attachments, attachment_references,
            tokens[:, :summaries.shape[1]],
        )
