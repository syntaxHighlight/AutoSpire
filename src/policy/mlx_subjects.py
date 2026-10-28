"""Bottom-up local attachments and public subject relations before query attention."""

from collections.abc import Collection

import mlx.core as mx
from mlx.nn.layers.activations import silu
from mlx.nn.layers.base import Module
from mlx.nn.layers.embedding import Embedding
from mlx.nn.layers.linear import Linear

from encoding.mlx_fields import SharedNumberEmbedding
from encoding.scene_input import ATTACHMENT_RELATIONS, SceneInput, SceneRecord
from game.observation import ProtocolError
from game.wire import Availability

ATTACHMENTS = tuple(ATTACHMENT_RELATIONS)
_OWNERS = {'power': {'player', 'enemy', 'pet'}, 'card_effect': {'card'}, 'intent': {'enemy'}}


class Message(Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        self.input = Linear(dimension, dimension)
        self.output = Linear(dimension, dimension, bias=False)

    def __call__(self, value: mx.array) -> mx.array:
        return self.output(silu(self.input(value)))


class SubjectEncoder(Module):
    def __init__(self, dimension: int) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # MLX Module lacks annotations.
        self.attachments = {kind: Message(dimension) for kind in ATTACHMENTS}
        self.numbers = SharedNumberEmbedding(8)
        self.attachment_counts = Linear(9 * len(ATTACHMENTS), dimension, bias=False)
        self.candidate = Embedding(2, dimension)
        self.content = {kind: Message(dimension) for kind in ('offered_by', 'member_of')}
        self.content_count = Linear(8, dimension, bias=False)
        self.map_destination = Linear(16, dimension, bias=False)
        self.map_count = Linear(8, dimension, bias=False)

    def __call__(self, scene: SceneInput, fields: mx.array, required_refs: Collection[str]
                 ) -> tuple[mx.array, tuple[str, ...]]:
        entities = {entity.ref: entity for entity in scene.all_entities}
        indices = {entity.ref: index for index, entity in enumerate(scene.all_entities)}
        attachments = {ref for ref, entity in entities.items() if entity.entity_type in ATTACHMENTS}
        if any(ref in attachments for ref in required_refs):
            raise ProtocolError('direct attachment action references are unsupported')
        candidates: set[str] = set()
        content: dict[str, list[tuple[str, str]]] = {kind: [] for kind in self.content}
        maps: dict[str, list[tuple[int, int]]] = {}
        for edge in scene.relations:
            source, target = entities[edge.source], entities[edge.target]
            if edge.source in attachments:
                if (edge.kind != ATTACHMENT_RELATIONS[source.entity_type]
                        or source.entity_type in _OWNERS and target.entity_type not in _OWNERS[source.entity_type]):
                    raise ProtocolError('unsupported attachment owner or cross-link')
            elif edge.target in attachments or edge.kind in ATTACHMENT_RELATIONS.values():
                raise ProtocolError('non-ownership attachment cross-links are unsupported')
            elif edge.kind == 'owned_by':
                continue
            elif edge.kind == 'choice_in':
                if source.entity_type not in {'choice', 'reward'} or target.entity_type != 'context':
                    raise ProtocolError('choice relation requires the current context')
            elif edge.kind == 'candidate_for':
                if target.entity_type != 'prompt':
                    raise ProtocolError('candidate relation requires a prompt')
                candidates.add(edge.source)
            elif edge.kind in content:
                allowed = {'choice', 'reward'} if edge.kind == 'offered_by' else {'bundle'}
                if source.entity_type != 'card' or target.entity_type not in allowed:
                    raise ProtocolError('content relation requires a card and its selectable subject')
                content[edge.kind].append((edge.source, edge.target))
            elif edge.kind == 'map_edge':
                if source.entity_type != 'map_node' or target.entity_type != 'map_node':
                    raise ProtocolError('map relation requires map nodes')
                row, column = target.numbers['row'], target.numbers['col']
                if (row.status != Availability.KNOWN or column.status != Availability.KNOWN
                        or type(row.value) is not int or type(column.value) is not int):
                    raise ProtocolError('map topology requires known integer coordinates')
                maps.setdefault(edge.source, []).append((row.value, column.value))
            else:
                raise ProtocolError('unsupported subject relation')

        def complete(record: SceneRecord) -> mx.array:
            value = fields[indices[record.entity.ref]]
            if record.attachments:
                counts = [0] * len(ATTACHMENTS)
                updates = []
                for child in record.attachments:
                    kind = child.entity.entity_type
                    counts[ATTACHMENTS.index(kind)] += 1
                    updates.append(self.attachments[kind](complete(child)))
                quantities = mx.array(counts, dtype=mx.float32)
                count_vectors = self.numbers(quantities, mx.zeros_like(quantities, dtype=mx.int32))
                metadata = mx.concatenate([count_vectors.reshape(-1), (quantities > 0).astype(mx.float32)])
                value = value + mx.sum(mx.stack(updates), axis=0) + self.attachment_counts(metadata)
            return value

        roots = (*scene.records, *scene.map_block.records)
        completed = {record.entity.ref: complete(record) for record in roots}
        subjects = {ref: value + self.candidate.weight[int(ref in candidates)]
                    for ref, value in completed.items()}
        result = dict(subjects)
        for kind, edges in content.items():
            by_owner: dict[str, list[mx.array]] = {}
            for source_ref, target_ref in edges:
                by_owner.setdefault(target_ref, []).append(self.content[kind](subjects[source_ref]))
            for owner, children in by_owner.items():
                count = self.numbers(mx.array([len(children)], dtype=mx.float32), mx.array([0]))[0]
                result[owner] = result[owner] + mx.sum(mx.stack(children), axis=0) + self.content_count(count)
        for owner, coordinates in maps.items():
            values = mx.array(coordinates, dtype=mx.float32)
            numbers = self.numbers(values, mx.zeros_like(values, dtype=mx.int32)).reshape(len(coordinates), -1)
            count = self.numbers(mx.array([len(coordinates)], dtype=mx.float32), mx.array([0]))[0]
            result[owner] = result[owner] + self.map_destination(numbers).sum(axis=0) + self.map_count(count)
        folded = {source for edges in content.values() for source, _ in edges
                  if source not in required_refs and source not in candidates}
        refs = tuple(record.entity.ref for record in roots if record.entity.ref not in folded)
        return mx.stack([result[ref] for ref in refs]), refs
