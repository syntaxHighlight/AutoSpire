"""Bottom-up local attachments and public subject relations before query attention."""

from collections.abc import Collection

import mlx.core as mx
import numpy as np
from mlx.nn.layers.activations import silu
from mlx.nn.layers.base import Module
from mlx.nn.layers.embedding import Embedding
from mlx.nn.layers.linear import Linear

from encoding.arrays import ArrayNumber, ArraySceneInput
from encoding.mlx_field_inputs import capacity
from encoding.mlx_fields import SharedNumberEmbedding
from encoding.owner_layout import CONTENT_RELATIONS, OwnerLayout
from encoding.packed_layout import PackedOwnerLayout, pack_owner_layouts
from encoding.scene_input import ATTACHMENT_RELATIONS, SceneInput, SceneRecord
from game.observation import ProtocolError
from game.wire import Availability
from policy.mlx_precision import embedding_lookup, embedding_weight
from policy.mlx_scene_inputs import SubjectArrayInputs, prepare_subject_inputs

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

    def encode_layout(self, scene: ArraySceneInput, fields: mx.array,
                      layout: OwnerLayout) -> tuple[mx.array, tuple[str, ...]]:
        """Use the same packed reductions for a single scene and a Scene batch."""
        packed = pack_owner_layouts([layout])
        return self.encode_packed(fields, packed), packed.references[0]

    def encode_packed(self, fields: mx.array, layout: PackedOwnerLayout) -> mx.array:
        """Prepare CPU routing once, then use the same array-only numerical core."""
        entities, subjects = capacity(fields.shape[0]), capacity(len(layout.main_indices))
        inputs = prepare_subject_inputs(layout, entity_capacity=entities, subject_capacity=subjects)
        padded = mx.pad(fields, [(0, entities + 1 - fields.shape[0]), (0, 0)])
        return self.forward_prepared(padded, inputs)[:len(layout.main_indices)]

    def candidate_values(self, candidates: mx.array) -> mx.array:
        return embedding_lookup(self.candidate, candidates)

    def attachment_metadata(self, quantities: mx.array) -> mx.array:
        counts = self.numbers(quantities, mx.zeros_like(quantities, dtype=mx.int32))
        metadata = mx.concatenate([counts.reshape(-1, 8 * len(ATTACHMENTS)),
                                   (quantities > 0).astype(mx.float32)], axis=-1)
        return self.attachment_counts(metadata) * mx.any(quantities > 0, axis=-1)[:, None]

    def content_metadata(self, quantities: mx.array) -> mx.array:
        metadata = self.numbers(quantities, mx.zeros_like(quantities, dtype=mx.int32))
        return self.content_count(metadata) * (quantities > 0)[:, None]

    def map_messages(self, coordinates: mx.array) -> mx.array:
        numbers = self.numbers(coordinates, mx.zeros_like(coordinates, dtype=mx.int32))
        return self.map_destination(numbers.reshape(-1, 16)).astype(mx.float32)

    def map_metadata(self, quantities: mx.array) -> mx.array:
        metadata = self.numbers(quantities, mx.zeros_like(quantities, dtype=mx.int32))
        return self.map_count(metadata) * (quantities > 0)[:, None]

    @staticmethod
    def add_messages(values: mx.array, messages: mx.array, owners: mx.array,
                     valid: mx.array) -> mx.array:
        return values.at[owners].add(messages.astype(mx.float32) * valid[:, None])

    @staticmethod
    def replace_level(completed: mx.array, indices: mx.array, values: mx.array) -> mx.array:
        return mx.put_along_axis(completed, indices[:, None], values.astype(completed.dtype), axis=0)

    @staticmethod
    def add_relation(result: mx.array, messages: mx.array, owners: mx.array,
                     valid: mx.array, targets: mx.array, metadata: mx.array) -> mx.array:
        aggregate = mx.zeros_like(result[targets], dtype=mx.float32)
        aggregate = SubjectEncoder.add_messages(aggregate, messages, owners, valid)
        return result.at[targets].add(aggregate + metadata)

    def forward_prepared(self, fields: mx.array, inputs: SubjectArrayInputs) -> mx.array:
        """Reduce explicit masked routing arrays with FP32 scatter accumulation."""
        levels, candidates, content, maps, main_indices, main_valid = inputs
        completed = fields
        for indices, children, quantities in levels:
            values = fields[indices].astype(mx.float32)
            for kind, (sources, owners, valid) in zip(ATTACHMENTS, children, strict=True):
                messages = self.attachments[kind](completed[sources])
                values = self.add_messages(values, messages, owners, valid)
            values = values + self.attachment_metadata(quantities)
            completed = self.replace_level(completed, indices, values)
        subjects: mx.array = completed + self.candidate_values(candidates)
        result = subjects.astype(mx.float32)
        for kind, (sources, owners, valid, targets, quantities) in zip(
            CONTENT_RELATIONS, content, strict=True,
        ):
            messages = self.content[kind](subjects[sources])
            result = self.add_relation(result, messages, owners, valid, targets,
                                       self.content_metadata(quantities))
        coordinates, owners, valid, targets, quantities = maps
        result = self.add_relation(result, self.map_messages(coordinates), owners, valid,
                                   targets, self.map_metadata(quantities))
        return result[main_indices].astype(fields.dtype) * main_valid[:, None]

    def encode_arrays(self, scene: ArraySceneInput, fields: mx.array,
                      required_refs: Collection[str], relations: tuple[str, ...]
                      ) -> tuple[mx.array, tuple[str, ...]]:
        """Fold archived ownership directly; never rebuild observation records."""
        kinds = [''] * len(scene.references)
        local_rows: dict[int, tuple[str, int]] = {}
        for kind, group in scene.groups.items():
            for row, location in enumerate(np.asarray(group.locations).tolist()):
                kinds[location] = kind
                local_rows[location] = (kind, row)
        attachment_indices = {index for index, kind in enumerate(kinds) if kind in ATTACHMENTS}
        positions = {ref: index for index, ref in enumerate(scene.references)}
        if any(ref not in positions for ref in required_refs):
            raise ProtocolError('legal MLX command references an unencoded entity')
        required = {positions[ref] for ref in required_refs}
        if required & attachment_indices:
            raise ProtocolError('direct attachment action references are unsupported')
        children: dict[int, list[int]] = {}
        candidates: set[int] = set()
        content: dict[str, list[tuple[int, int]]] = {kind: [] for kind in self.content}
        maps: dict[int, list[tuple[int, int]]] = {}
        for source, relation, target in np.asarray(scene.relations).tolist():
            edge = relations[relation]
            source_kind, target_kind = kinds[source], kinds[target]
            if source in attachment_indices:
                if (edge != ATTACHMENT_RELATIONS[source_kind]
                        or source_kind in _OWNERS and target_kind not in _OWNERS[source_kind]):
                    raise ProtocolError('unsupported attachment owner or cross-link')
                children.setdefault(target, []).append(source)
            elif target in attachment_indices or edge in ATTACHMENT_RELATIONS.values():
                raise ProtocolError('non-ownership attachment cross-links are unsupported')
            elif edge == 'owned_by':
                continue
            elif edge == 'choice_in':
                if source_kind not in {'choice', 'reward'} or target_kind != 'context':
                    raise ProtocolError('choice relation requires the current context')
            elif edge == 'candidate_for':
                if target_kind != 'prompt':
                    raise ProtocolError('candidate relation requires a prompt')
                candidates.add(source)
            elif edge in content:
                allowed = {'choice', 'reward'} if edge == 'offered_by' else {'bundle'}
                if source_kind != 'card' or target_kind not in allowed:
                    raise ProtocolError('content relation requires a card and its selectable subject')
                content[edge].append((source, target))
            elif edge == 'map_edge':
                if source_kind != 'map_node' or target_kind != 'map_node':
                    raise ProtocolError('map relation requires map nodes')
                kind, row = local_rows[target]
                columns = scene.groups[kind].numbers
                destination = []
                for name in ('row', 'col'):
                    number = columns[name]
                    if not isinstance(number, ArrayNumber) or int(np.asarray(number.status)[row]) != 0:
                        raise ProtocolError('map topology requires known integer coordinates')
                    destination.append(int(np.asarray(number.values)[row]))
                maps.setdefault(source, []).append((destination[0], destination[1]))
            else:
                raise ProtocolError('unsupported subject relation')

        active: set[int] = set()
        def complete(index: int) -> mx.array:
            if index in active:
                raise ProtocolError('cyclic attachment ownership')
            active.add(index)
            value = fields[index]
            owned = children.get(index, [])
            if owned:
                counts = [sum(kinds[child] == kind for child in owned) for kind in ATTACHMENTS]
                quantities = mx.array(counts, dtype=mx.float32)
                count_vectors = self.numbers(quantities, mx.zeros_like(quantities, dtype=mx.int32))
                metadata = mx.concatenate([count_vectors.reshape(-1), (quantities > 0).astype(mx.float32)])
                value = value + mx.stack([self.attachments[kinds[child]](complete(child))
                                         for child in owned]).sum(axis=0) + self.attachment_counts(metadata)
            active.remove(index)
            return value

        roots = np.concatenate([np.asarray(scene.record_indices), np.asarray(scene.map_indices)]).tolist()
        subjects = {index: complete(index) + embedding_weight(self.candidate)[int(index in candidates)]
                    for index in roots}
        result = dict(subjects)
        for kind, edges in content.items():
            by_owner: dict[int, list[mx.array]] = {}
            for source, target in edges:
                by_owner.setdefault(target, []).append(self.content[kind](subjects[source]))
            for owner, updates in by_owner.items():
                count = self.numbers(mx.array([len(updates)], dtype=mx.float32), mx.array([0]))[0]
                result[owner] = result[owner] + mx.stack(updates).sum(axis=0) + self.content_count(count)
        for owner, coordinates in maps.items():
            values = mx.array(coordinates, dtype=mx.float32)
            numbers = self.numbers(values, mx.zeros_like(values, dtype=mx.int32)).reshape(len(coordinates), -1)
            count = self.numbers(mx.array([len(coordinates)], dtype=mx.float32), mx.array([0]))[0]
            result[owner] = result[owner] + self.map_destination(numbers).sum(axis=0) + self.map_count(count)
        folded = {source for edges in content.values() for source, _ in edges
                  if source not in required and source not in candidates}
        indices = [index for index in roots if index not in folded]
        return mx.stack([result[index] for index in indices]), tuple(scene.references[index] for index in indices)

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
        subjects = {ref: value + embedding_weight(self.candidate)[int(ref in candidates)]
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
