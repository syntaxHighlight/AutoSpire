"""Encode all observable entities, block states and summaries in one Transformer.

References only route relation bias and output rows; they are never learned
features. Maps remain separately addressable for temporal map-version handling.
"""

import math
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from encoding.arrays import ArraySceneInput, batch_arrays
from encoding.compilation import compile_inference_function, compile_training_function
from encoding.owner_layout import ATTACHMENT_TYPES, OwnerLayout, prepare_owner_layout
from encoding.prepared import PreparedSceneInput
from encoding.scene_input import BLOCK_ORDER, BlockStatus, SceneInput
from encoding.swiglu import swiglu
from encoding.tensors import EntityBatch, EntityEncoder, Vocabulary
from game.numbers import NumberFeatures, SemanticNumberEmbedding
from game.observation import ProtocolError
from game.wire import Availability


def swiglu_dimension(dimension: int) -> int:
    """Round the parameter-matched 8d/3 gated FFN width up to eight."""
    return ((8 * dimension + 23) // 24) * 8


def scene_entity_width(entities: int, summary_tokens: int) -> int:
    """Align subjects plus summary queries to the Scene token bucket."""
    offset = summary_tokens
    return ((entities + offset + 31) // 32) * 32 - offset


class SceneLayerNorm(nn.LayerNorm):
    """Accumulate normalization in FP32 without widening the residual stream."""

    def forward(self, inputs: Tensor) -> Tensor:
        if inputs.dtype != torch.bfloat16:
            return super().forward(inputs)
        with torch.autocast(inputs.device.type, enabled=False):
            weight = None if self.weight is None else self.weight.float()
            bias = None if self.bias is None else self.bias.float()
            output = F.layer_norm(inputs.float(), self.normalized_shape, weight, bias, self.eps)
        return output.to(inputs.dtype)


class SceneTransformerLayer(nn.TransformerEncoderLayer):
    """Post-LayerNorm encoder with a gated, bias-free feed-forward block."""

    def __init__(self, dimension: int, heads: int, ffn_dimension: int) -> None:
        super().__init__(dimension, heads, dim_feedforward=ffn_dimension,
                         activation=F.silu, dropout=0.0, batch_first=True, bias=False)
        self.norm1 = SceneLayerNorm(dimension, eps=self.norm1.eps, bias=False)
        self.norm2 = SceneLayerNorm(dimension, eps=self.norm2.eps, bias=False)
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

    Typed attachments are encoded bottom-up within their immediate owners.
    Only real subjects retain independent pointer rows.
    Typed attention biases encode both directions of remaining observed edges.
    Inputs are already normalized by SceneInputAdapter.encode or SceneInput.from_dict.
    """

    def __init__(
        self, vocabulary: Vocabulary, *, dimension: int = 64,
        heads: int = 4, layers: int = 2, max_entities: int = 4096, loops: int = 1,
        summary_tokens: int = 1, ffn_dimension: int = 0,
        field_dimension: int = 0,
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
        self._compiled_interaction: Callable[[Tensor, Tensor | None, Tensor | None], Tensor] | None = None
        self._compiled_inference: Callable[[Tensor, Tensor | None, Tensor | None], Tensor] | None = None
        self.fields = EntityEncoder(vocabulary, dimension=self.field_dimension)
        self.main_projection = (nn.Identity() if self.field_dimension == dimension else
                                nn.Linear(self.field_dimension, dimension, bias=False))
        self.attachment_mappings = nn.ModuleDict({
            kind: nn.Sequential(nn.Linear(dimension, dimension), nn.SiLU(),
                                nn.Linear(dimension, dimension, bias=False))
            for kind in ATTACHMENT_TYPES
        })
        self.attachment_counts = SemanticNumberEmbedding(dimension, discrete_max=32)
        self.owner_fusion = nn.Sequential(
            nn.Linear(9 * dimension + 8, dimension), nn.SiLU(),
            nn.Linear(dimension, dimension, bias=False),
        )
        self.block_types = nn.Embedding(len(BLOCK_ORDER) + 1, dimension)
        self.block_states = nn.Embedding(len(BlockStatus), dimension)
        self.block_projection = nn.Linear((len(BLOCK_ORDER) + 1) * dimension, dimension, bias=False)
        self.summary_queries = nn.Parameter(torch.randn(summary_tokens, dimension) / math.sqrt(dimension))
        # The two head groups distinguish source attending target from target
        # attending source. Project the existing typed relation embeddings once.
        self.relation_bias = nn.Linear(self.field_dimension, 2 * heads, bias=False)
        self.interaction = nn.TransformerEncoder(
            SceneTransformerLayer(dimension, heads, self.ffn_dimension),
            layers, enable_nested_tensor=False,
        )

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

    def _tensor_interaction(self, tokens: Tensor, bias: Tensor | None,
                            valid: Tensor | None) -> Tensor:
        for _ in range(self.loops):
            tokens = self.interaction(tokens, mask=bias, is_causal=False)
            if valid is not None:
                tokens = tokens.masked_fill(~valid[..., None], 0)
        return tokens

    def _run_interaction(self, tokens: Tensor, bias: Tensor | None,
                         valid: Tensor | None) -> Tensor:
        if (torch.is_autocast_enabled(tokens.device.type)
                and torch.get_autocast_dtype(tokens.device.type) == torch.bfloat16):
            tokens = tokens.to(torch.bfloat16)
        stack: Callable[[Tensor, Tensor | None, Tensor | None], Tensor] = self._tensor_interaction
        if self.training and torch.is_grad_enabled() and self._compiled_interaction is not None:
            stack = self._compiled_interaction
        elif not self.training and not torch.is_grad_enabled() and self._compiled_inference is not None:
            stack = self._compiled_inference
        return stack(tokens, bias, valid)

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
        return self._run_interaction(tokens, bias, valid)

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
        flattened = self.main_projection(raw_fields.reshape(-1, self.field_dimension))
        completed = flattened.new_zeros(flattened.shape)
        # CPU routing groups all nodes at the same depth, across all scenes.
        # Each neural operation is batched by type/depth, never by object.
        maximum_depth = max(len(layout.levels) for layout in layouts)
        for depth in range(maximum_depth - 1, -1, -1):
            selected = [(index, layout.levels[len(layout.levels) - 1 - depth])
                        for index, layout in enumerate(layouts) if depth < len(layout.levels)]
            indices = torch.cat([level.indices + index * raw_width
                                 for index, level in selected]).to(device)
            counts = torch.cat([level.counts for _, level in selected]).to(device)
            applicable = torch.cat([level.applicable for _, level in selected]).to(device)
            magnitude = counts.flatten().float()
            count_features = NumberFeatures(
                counts.flatten(),
                torch.where(applicable.flatten(), int(Availability.KNOWN),
                            int(Availability.NOT_APPLICABLE)),
                torch.stack((magnitude, magnitude.log1p()), dim=-1),
            )
            count_values = self.attachment_counts(count_features).reshape(len(indices), -1)
            sums = []
            for type_index, kind in enumerate(ATTACHMENT_TYPES):
                sources = torch.cat([level.child_indices[type_index] + index * raw_width
                                     for index, level in selected]).to(device)
                offsets = []
                offset = 0
                for _, level in selected:
                    offsets.append(level.child_owners[type_index] + offset)
                    offset += len(level.indices)
                targets = torch.cat(offsets).to(device)
                aggregate = flattened.new_zeros((len(indices), self.dimension))
                if len(sources):
                    aggregate = aggregate.index_add(
                        0, targets, self.attachment_mappings[kind](completed[sources]))
                sums.append(aggregate)
            subject = flattened[indices]
            fused = self.owner_fusion(torch.cat((subject, *sums, count_values,
                                                 (counts > 0).to(subject.dtype),
                                                 applicable.to(subject.dtype)), dim=-1))
            completed = completed.index_copy(0, indices, subject + fused)
        fields = flattened.new_zeros((len(layouts) * width, self.dimension))
        fields = fields.index_copy(0, main_targets, completed[main_sources])
        fields = fields.reshape(len(layouts), width, self.dimension)
        mask = torch.arange(width)[None] < torch.tensor([
            layout.interaction_count for layout in layouts])[:, None]
        edges = torch.cat([torch.cat((torch.full((len(layout.relations), 1), index,
                                                 dtype=torch.int64), layout.relations), dim=1)
                           for index, layout in enumerate(layouts)])
        batch = replace(batch, mask=mask.to(device), relations=edges.to(device))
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
            tokens.new_empty((count, 0, self.dimension)), (), attachments, attachment_references,
            tokens[:, :summaries.shape[1]],
        )
