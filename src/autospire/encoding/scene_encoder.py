"""Trainable record encoding over the deterministic scene input contract.

Ownership is folded bottom-up before scene interaction. Map records are returned
separately; callers decide when an observed map version enters temporal history.
"""

from dataclasses import dataclass, replace
from typing import Sequence, cast

import torch
from torch import Tensor, nn

from autospire.encoding.scene_input import (
    ATTACHMENT_RELATIONS,
    BLOCK_ORDER,
    BlockStatus,
    SceneInput,
    SceneInputAdapter,
    SceneRecord,
)
from autospire.encoding.tensors import EntityEncoder, Vocabulary, collate
from autospire.game.observation import Observation, ProtocolError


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


class SceneInputEncoder(nn.Module):
    """One vector per record, with variable record counts and no truncation.

This is an input module, not a Trace policy or a next-scene prediction head.
The vocabulary must be built/frozen before constructing this module.
"""

    def __init__(
        self, vocabulary: Vocabulary, *, dimension: int = 64,
        heads: int = 4, layers: int = 1, max_entities: int = 4096, loops: int = 1,
    ) -> None:
        super().__init__()
        if dimension < 1 or heads < 1 or dimension % heads or layers < 1:
            raise ValueError("positive dimension divisible by heads and positive layers required")
        if max_entities < 1:
            raise ValueError("max_entities must be positive")
        if type(loops) is not int or loops < 1:
            raise ValueError("Scene loops must be a positive integer")
        self.vocabulary = vocabulary
        self.max_entities = max_entities
        self.dimension = dimension
        self.loops = loops
        self.fields = EntityEncoder(vocabulary, dimension=dimension)
        self.block_types = nn.Embedding(len(BLOCK_ORDER) + 1, dimension)
        self.block_states = nn.Embedding(len(BlockStatus), dimension)
        self.message = nn.Sequential(
            nn.Linear(2 * dimension, dimension), nn.GELU(),
            nn.Linear(dimension, dimension),
        )
        self.update = nn.GRUCell(dimension, dimension)
        self.interaction = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                dimension, heads, dim_feedforward=4 * dimension,
                dropout=0.0, batch_first=True,
            ), layers, enable_nested_tensor=False,
        )

    def forward(self, scenes: Sequence[SceneInput]) -> SceneVectors:
        if not scenes:
            raise ProtocolError("empty scene batch")
        observations = [
            Observation(s.game_build, s.protocol, s.all_entities, s.relations) for s in scenes
        ]
        for scene, observation in zip(scenes, observations):
            if SceneInputAdapter().encode(observation) != scene:
                raise ProtocolError("scene does not match canonical input grouping")
        batch = collate(observations, self.vocabulary, max_entities=self.max_entities).to(
            self.block_types.weight.device
        )
        # Field encoding only: owner aggregation below follows the complete tree,
        # rather than depending on the old encoder's fixed number of graph rounds.
        bare = replace(batch, relations=batch.relations.new_empty((0, 4)))
        fields = self.fields(bare)
        # Shared unbind nodes join object gradients once per scene and batch,
        # instead of scattering a full batch gradient for each object lookup.
        field_rows = [row.unbind(0) for row in fields.unbind(0)]
        record_rows: list[Tensor] = []
        map_rows: list[Tensor] = []
        attached_rows: list[list[tuple[str, Tensor, int]]] = []
        for b, scene in enumerate(scenes):
            indices = {e.ref: i for i, e in enumerate(scene.all_entities)}

            folded: dict[str, Tensor] = {}

            def fold(record: SceneRecord) -> Tensor:
                value = field_rows[b][indices[record.entity.ref]]
                messages = []
                for child in record.attachments:
                    kind = ATTACHMENT_RELATIONS[child.entity.entity_type]
                    kind_id = self.vocabulary.relations.index(kind)
                    relation = self.fields.relation_embedding.weight[kind_id]
                    messages.append(self.message(torch.cat((fold(child), relation))))
                if messages:
                    value = self.update(torch.stack(messages).sum(0), value)
                folded[record.entity.ref] = value
                return cast(Tensor, value)

            roots = [*scene.records, *scene.map_block.records]
            values = {r.entity.ref: fold(r) for r in roots}
            attached: list[tuple[str, Tensor, int]] = []

            def collect(record: SceneRecord, root: int) -> None:
                for child in record.attachments:
                    attached.append((child.entity.ref, folded[child.entity.ref], root))
                    collect(child, root)

            for root, record in enumerate(scene.records):
                collect(record, root)
            attached_rows.append(attached)
            # Typed cross-record links bind candidates, bundles and offers before
            # scene attention. Ownership links were already handled recursively.
            incoming: dict[str, list[int]] = {}
            message_inputs: list[Tensor] = []
            for edge in scene.relations:
                source_type = observations[b].entities[indices[edge.source]].entity_type
                if source_type in ATTACHMENT_RELATIONS and (
                    edge.kind == ATTACHMENT_RELATIONS[source_type]
                ):
                    continue
                if edge.source not in values or edge.target not in values:
                    raise ProtocolError("non-ownership attachment relation needs explicit encoding")
                if edge.source in values and edge.target in values:
                    relation = self.fields.relation_embedding.weight[
                        self.vocabulary.relations.index(edge.kind)
                    ]
                    incoming.setdefault(edge.target, []).append(len(message_inputs))
                    message_inputs.append(torch.cat((values[edge.source], relation)))
            if message_inputs:
                messages = self.message(torch.stack(message_inputs))
                targets = list(incoming)
                aggregated = torch.stack([messages[incoming[target]].sum(0) for target in targets])
                updated = self.update(aggregated, torch.stack([values[target] for target in targets]))
                values.update(zip(targets, updated.unbind(0), strict=True))
            record_rows.append(torch.stack([values[r.entity.ref] for r in scene.records]))
            map_values = [values[r.entity.ref] for r in scene.map_block.records]
            map_rows.append(
                torch.stack(map_values) if map_values else fields.new_zeros((0, self.dimension))
            )

        def pad(rows: list[Tensor]) -> tuple[Tensor, Tensor]:
            vectors = nn.utils.rnn.pad_sequence(rows, batch_first=True)
            lengths = torch.tensor([len(r) for r in rows], device=fields.device)
            mask = torch.arange(vectors.shape[1], device=fields.device)[None, :] < lengths[:, None]
            return vectors, mask

        records, mask = pad(record_rows)
        # Reuse the entire stack, preserving each pass in the gradient graph.
        # Field/relationship encoding and summary pooling remain single-pass.
        for _ in range(self.loops):
            records = self.interaction(records, src_key_padding_mask=~mask)
            records = records.masked_fill(~mask[..., None], 0)
        maps, map_mask = pad(map_rows)
        attachment_rows = [
            self.update(torch.stack([value for _, value, _ in row]),
                        records[b, [root for _, _, root in row]])
            if row else fields.new_zeros((0, self.dimension))
            for b, row in enumerate(attached_rows)
        ]
        attachments, _ = pad(attachment_rows)
        kinds = (*BLOCK_ORDER, "map_node")
        statuses = list(BlockStatus)
        state_ids = torch.tensor([
            [statuses.index(s.block(kind).status) for kind in kinds] for s in scenes
        ], device=fields.device)
        headers = self.block_types(torch.arange(len(kinds), device=fields.device))[None] + (
            self.block_states(state_ids)
        )
        return SceneVectors(
            records, mask, tuple(tuple(r.entity.ref for r in s.records) for s in scenes),
            maps, map_mask,
            tuple(tuple(r.entity.ref for r in s.map_block.records) for s in scenes),
            headers, kinds, attachments,
            tuple(tuple(ref for ref, _, _ in row) for row in attached_rows),
        )
