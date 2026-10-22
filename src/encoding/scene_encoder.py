"""Encode all observable entities, block states and summaries in one Transformer.

References only route relation bias and output rows; they are never learned
features. Maps remain separately addressable for temporal map-version handling.
"""

import math
from dataclasses import dataclass, replace
from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from encoding.arrays import ArraySceneInput, batch_arrays
from encoding.prepared import PreparedSceneInput, batch_prepared
from encoding.scene_input import BLOCK_ORDER, BlockStatus, SceneInput
from encoding.tensors import EntityBatch, EntityEncoder, Vocabulary, collate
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
        result = self.dropout2(self.linear2(self.dropout(F.silu(self.linear1(x)) * self.value(x))))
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

    All original fields and attachment positions survive input projection. Typed
    attention biases encode both directions of each observed relation. No token
    is truncated; vocabulary and entity limits are checked when collating fields.
    Inputs are already normalized by SceneInputAdapter.encode or SceneInput.from_dict.
    """

    def __init__(
        self, vocabulary: Vocabulary, *, dimension: int = 64,
        heads: int = 4, layers: int = 2, max_entities: int = 4096, loops: int = 1,
        summary_tokens: int = 1, ffn_dimension: int = 0,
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
        self.ffn_dimension = ffn_dimension or swiglu_dimension(dimension)
        self.vocabulary = vocabulary
        self.max_entities = max_entities
        self.dimension = dimension
        self.heads = heads
        self.loops = loops
        self.activation_checkpointing = False
        self.fields = EntityEncoder(vocabulary, dimension=dimension)
        self.block_types = nn.Embedding(len(BLOCK_ORDER) + 1, dimension)
        self.block_states = nn.Embedding(len(BlockStatus), dimension)
        self.summary_queries = nn.Parameter(torch.randn(summary_tokens, dimension) / math.sqrt(dimension))
        # The two head groups distinguish source attending target from target
        # attending source. Project the existing typed relation embeddings once.
        self.relation_bias = nn.Linear(dimension, 2 * heads, bias=False)
        self.interaction = nn.TransformerEncoder(
            SceneTransformerLayer(dimension, heads, self.ffn_dimension),
            layers, enable_nested_tensor=False,
        )

    def forward(self, scenes: Sequence[SceneInput]) -> SceneVectors:
        if not scenes:
            raise ProtocolError("empty scene batch")
        observations = [s.to_observation() for s in scenes]
        batch = collate(observations, self.vocabulary, max_entities=self.max_entities)
        return self._encode(scenes, batch)

    def forward_prepared(self, scenes: Sequence[SceneInput],
                         prepared: Sequence[PreparedSceneInput]) -> SceneVectors:
        """Run learned fields and the shared stack on vocabulary-bound CPU inputs."""
        if len(scenes) != len(prepared):
            raise ProtocolError('prepared scene count mismatch')
        batch = batch_prepared(prepared, self.vocabulary, max_entities=self.max_entities)
        for scene, item in zip(scenes, prepared, strict=True):
            item.validate_scene(scene)
        return self._encode(scenes, batch)

    def forward_arrays(self, inputs: Sequence[ArraySceneInput], *,
                       padded_entities: int | None = None) -> SceneVectors:
        """Encode standalone CPU arrays without rebuilding scenes or observations."""
        batch = batch_arrays(inputs, self.vocabulary, max_entities=self.max_entities)
        width = batch.mask.shape[1]
        if padded_entities is not None:
            if type(padded_entities) is not int or padded_entities < width:
                raise ProtocolError('Scene padding must retain every entity')
            if padded_entities > scene_entity_width(self.max_entities, len(self.summary_queries)):
                raise ProtocolError('padded Scene entity resource limit exceeded')
            if padded_entities != width:
                batch = replace(batch, mask=F.pad(batch.mask, (0, padded_entities - width)))
        block_ids = nn.utils.rnn.pad_sequence(
            [item.block_ids for item in inputs], batch_first=True)
        if block_ids.shape[1] != batch.mask.shape[1]:
            block_ids = F.pad(block_ids, (0, batch.mask.shape[1] - block_ids.shape[1]))
        return self._encode_layout(
            batch, state_ids=torch.stack([item.block_states for item in inputs]),
            block_ids=block_ids,
            record_indices=[item.record_indices for item in inputs],
            map_indices=[item.map_indices for item in inputs],
            attachment_indices=[item.attachment_indices for item in inputs],
            references=tuple(tuple(item.references[i] for i in item.record_indices.tolist())
                             for item in inputs),
            map_references=tuple(tuple(item.references[i] for i in item.map_indices.tolist())
                                 for item in inputs),
            attachment_references=tuple(
                tuple(item.references[i] for i in item.attachment_indices.tolist()) for item in inputs),
        )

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

    def _encode(self, scenes: Sequence[SceneInput], batch: EntityBatch) -> SceneVectors:
        """Encode canonically grouped inputs with their already collated fields."""
        kinds = (*BLOCK_ORDER, "map_node")
        statuses = list(BlockStatus)
        state_ids = torch.tensor([
            [statuses.index(s.block(kind).status) for kind in kinds] for s in scenes
        ])
        block_ids = torch.tensor([
            [i for i, kind in enumerate(kinds)
             for root in scene.block(kind).records for _ in root.entities]
            + [0] * (batch.mask.shape[1] - len(scene.all_entities))
            for scene in scenes
        ])
        record_indices = []
        map_indices = []
        attachment_indices = []
        for scene in scenes:
            positions = {entity.ref: i for i, entity in enumerate(scene.all_entities)}
            record_indices.append(torch.tensor([positions[r.entity.ref] for r in scene.records],
                                               dtype=torch.int64))
            map_indices.append(torch.tensor([positions[r.entity.ref] for r in scene.map_block.records],
                                            dtype=torch.int64))
            attachment_indices.append(torch.tensor(
                [positions[e.ref] for r in scene.records for e in r.entities[1:]], dtype=torch.int64))
        return self._encode_layout(batch, state_ids=state_ids, block_ids=block_ids,
                                   record_indices=record_indices, map_indices=map_indices,
                                   attachment_indices=attachment_indices,
                                   references=tuple(tuple(r.entity.ref for r in scene.records)
                                                    for scene in scenes),
                                   map_references=tuple(
                                       tuple(r.entity.ref for r in scene.map_block.records)
                                       for scene in scenes),
                                   attachment_references=tuple(
                                       tuple(e.ref for r in scene.records for e in r.entities[1:])
                                       for scene in scenes))

    def _encode_layout(self, batch: EntityBatch, *, state_ids: Tensor, block_ids: Tensor,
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
        fields = self.fields(batch)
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
