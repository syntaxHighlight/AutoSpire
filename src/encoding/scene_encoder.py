"""Encode all observable entities, block states and summaries in one Transformer.

References only route relation bias and output rows; they are never learned
features. Maps remain separately addressable for temporal map-version handling.
"""

import math
from dataclasses import dataclass
from typing import Sequence

import torch
from torch import Tensor, nn

from encoding.scene_input import BLOCK_ORDER, BlockStatus, SceneInput, SceneInputAdapter
from encoding.tensors import EntityBatch, EntityEncoder, Vocabulary, collate
from game.observation import ProtocolError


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


class SceneInputEncoder(nn.Module):
    """One shared bidirectional stack for entities, block states and summaries.

    All original fields and attachment positions survive input projection. Typed
    attention biases encode both directions of each observed relation. No token
    is truncated; vocabulary and entity limits are checked at the input boundary.
    """

    def __init__(
        self, vocabulary: Vocabulary, *, dimension: int = 64,
        heads: int = 4, layers: int = 2, max_entities: int = 4096, loops: int = 1,
        summary_tokens: int = 1,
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
        self.vocabulary = vocabulary
        self.max_entities = max_entities
        self.dimension = dimension
        self.heads = heads
        self.loops = loops
        self.fields = EntityEncoder(vocabulary, dimension=dimension)
        self.block_types = nn.Embedding(len(BLOCK_ORDER) + 1, dimension)
        self.block_states = nn.Embedding(len(BlockStatus), dimension)
        self.summary_queries = nn.Parameter(torch.randn(summary_tokens, dimension) / math.sqrt(dimension))
        # The two head groups distinguish source attending target from target
        # attending source. Project the existing typed relation embeddings once.
        self.relation_bias = nn.Linear(dimension, 2 * heads, bias=False)
        self.interaction = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                dimension, heads, dim_feedforward=4 * dimension,
                # The fused inference layer converts additive float masks into
                # boolean exclusions. This supported configuration keeps the
                # standard attention path and preserves learned relation bias.
                dropout=0.0, batch_first=True, bias=False,
            ), layers, enable_nested_tensor=False,
        )

    def forward(self, scenes: Sequence[SceneInput]) -> SceneVectors:
        if not scenes:
            raise ProtocolError("empty scene batch")
        observations = [s.to_observation() for s in scenes]
        for scene, observation in zip(scenes, observations, strict=True):
            if SceneInputAdapter().encode(observation) != scene:
                raise ProtocolError("scene does not match canonical input grouping")
        batch = collate(observations, self.vocabulary, max_entities=self.max_entities)
        return self._encode(scenes, batch)

    def _attention_bias(self, batch: EntityBatch, valid: Tensor, offset: int) -> Tensor:
        """Allocate one additive mask, including padding and summed typed edges."""
        count, length = valid.shape
        bias = self.summary_queries.new_zeros((count, self.heads, length, length))
        edges = batch.relations
        # A relation contributes in both directions, with independent learned
        # biases. index_put accumulation also preserves overlapping edge types.
        relation_values = self.relation_bias(self.fields.relation_embedding.weight)
        values = relation_values[edges[:, 2]].reshape(-1, 2, self.heads)
        head_ids = torch.arange(self.heads, device=bias.device)[None, :]
        rows = edges[:, 0, None]
        sources = edges[:, 1, None] + offset
        targets = edges[:, 3, None] + offset
        bias.index_put_((rows, head_ids, sources, targets), values[:, 0], accumulate=True)
        bias.index_put_((rows, head_ids, targets, sources), values[:, 1], accumulate=True)
        bias = bias.masked_fill(~valid[:, None, None, :], float("-inf"))
        return bias.reshape(count * self.heads, length, length)

    def _encode(self, scenes: Sequence[SceneInput], batch: EntityBatch) -> SceneVectors:
        """Encode canonically grouped inputs with their already collated fields."""
        batch = batch.to(self.block_types.weight.device)
        fields = self.fields(batch)
        kinds = (*BLOCK_ORDER, "map_node")
        statuses = list(BlockStatus)
        state_ids = torch.tensor([
            [statuses.index(s.block(kind).status) for kind in kinds] for s in scenes
        ], device=fields.device)
        headers = self.block_types(torch.arange(len(kinds), device=fields.device))[None] + (
            self.block_states(state_ids)
        )
        # Root block identity also tags its entire ownership subtree. Explicit
        # typed edges below preserve the individual immediate parent links.
        block_ids = torch.tensor([
            [i for i, kind in enumerate(kinds)
             for root in scene.block(kind).records for _ in root.entities]
            + [0] * (fields.shape[1] - len(scene.all_entities))
            for scene in scenes
        ], device=fields.device)
        summaries = self.summary_queries[None].expand(len(scenes), -1, -1)
        offset = summaries.shape[1] + len(kinds)
        tokens = torch.cat((summaries, headers, fields + self.block_types(block_ids)), dim=1)
        valid = torch.cat((batch.mask.new_ones((len(scenes), offset)), batch.mask), dim=1)
        bias = self._attention_bias(batch, valid, offset)
        for _ in range(self.loops):
            tokens = self.interaction(tokens, mask=bias)
            tokens = tokens.masked_fill(~valid[..., None], 0)
        entity_rows = tokens[:, offset:].unbind(0)
        references = tuple(tuple(r.entity.ref for r in s.records) for s in scenes)
        map_refs = tuple(tuple(r.entity.ref for r in s.map_block.records) for s in scenes)
        attachment_refs = tuple(
            tuple(e.ref for r in s.records for e in r.entities[1:]) for s in scenes
        )

        def select(refs: tuple[tuple[str, ...], ...]) -> tuple[Tensor, Tensor]:
            rows = []
            for scene, values, selected in zip(scenes, entity_rows, refs, strict=True):
                positions = {entity.ref: i for i, entity in enumerate(scene.all_entities)}
                indices = torch.tensor([positions[ref] for ref in selected],
                                       device=fields.device, dtype=torch.int64)
                rows.append(values.index_select(0, indices))
            vectors = nn.utils.rnn.pad_sequence(rows, batch_first=True)
            lengths = torch.tensor([len(row) for row in refs], device=fields.device)
            mask = torch.arange(vectors.shape[1], device=fields.device)[None, :] < lengths[:, None]
            return vectors, mask

        records, mask = select(references)
        maps, map_mask = select(map_refs)
        attachments, _ = select(attachment_refs)
        return SceneVectors(
            records, mask, references, maps, map_mask, map_refs,
            tokens[:, summaries.shape[1]:offset], kinds, attachments, attachment_refs,
            tokens[:, :summaries.shape[1]],
        )
