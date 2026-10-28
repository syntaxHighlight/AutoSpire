"""Independent, vocabulary-bound CPU arrays for storage and learned encoding.

Constructors consume normalized scenes or an already validated scene/prepared
pair. Archive readers must preserve the documented shapes and dtypes; neither
batching nor encoding reconstructs observations, scene trees or scene hashes.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from encoding.prepared import PreparedNumber, PreparedSceneInput
from encoding.scene_input import BLOCK_ORDER, BlockStatus, SceneInput
from encoding.vocabulary import LAYOUTS, Vocabulary
from game.number_schema import decimal_components
from game.observation import ProtocolError

DECIMAL_BASE = 10**15


@dataclass(frozen=True)
class ArrayNumber:
    """Exact int32 values [N] and uint8 availability [N]; unavailable values are 0."""

    values: NDArray[np.generic]
    status: NDArray[np.generic]


@dataclass(frozen=True)
class ArrayDecimal:
    """96-bit coefficient as int64 [N,2] base-10**15 limbs, low limb first.

    Sign (negative=0, zero=1, positive=2), scale and availability are uint8 [N].
    Coefficients follow exact source normalization, including zero's source scale.
    """

    coefficient: NDArray[np.generic]
    sign: NDArray[np.generic]
    scale: NDArray[np.generic]
    status: NDArray[np.generic]


@dataclass(frozen=True)
class ArrayGroup:
    """Local int64 locations [N], category IDs [N,C], and exact numeric columns."""

    locations: NDArray[np.generic]
    categories: NDArray[np.generic]
    numbers: dict[str, ArrayNumber | ArrayDecimal]


def _number_arrays(number: PreparedNumber, *, field: str) -> ArrayNumber | ArrayDecimal:
    status = np.array(number.status, dtype=np.uint8)
    if field != 'amount':
        return ArrayNumber(np.array(
            [0 if value is None else value for value in number.values], dtype=np.int32,
        ), status)
    components = [decimal_components(0 if value is None else value) for value in number.values]
    return ArrayDecimal(
        np.array([(coefficient % DECIMAL_BASE, coefficient // DECIMAL_BASE)
                  for coefficient, _, _ in components], dtype=np.int64).reshape(-1, 2),
        np.array([sign for _, sign, _ in components], dtype=np.uint8),
        np.array([scale for _, _, scale in components], dtype=np.uint8),
        status,
    )


@dataclass(frozen=True)
class ArraySceneInput:
    """Standalone scene layout; all arrays are contiguous NumPy CPU arrays.

    References and indices use canonical SceneInput.all_entities order. Block
    states follow (*BLOCK_ORDER, 'map_node'); each entity inherits its root's
    block ID. Output indices preserve the existing encoder's pointer order:
    non-map roots, map roots, and recursive non-map attachments respectively.
    Direct construction is for trusted archive readers, not an input parser.
    """

    vocabulary_fingerprint: str
    references: tuple[str, ...]
    groups: dict[str, ArrayGroup]
    relations: NDArray[np.generic]
    block_states: NDArray[np.generic]
    block_ids: NDArray[np.generic]
    record_indices: NDArray[np.generic]
    map_indices: NDArray[np.generic]
    attachment_indices: NDArray[np.generic]
    scene_type: str

    @classmethod
    def from_scene(cls, scene: SceneInput, vocabulary: Vocabulary, *,
                   max_entities: int = 4096) -> 'ArraySceneInput':
        """Prepare exact arrays once, without serializing or hashing the scene."""
        if scene.protocol != vocabulary.protocol or scene.game_build != vocabulary.game_build:
            raise ProtocolError('batch version mismatch')
        entities = scene.all_entities
        references = tuple(entity.ref for entity in entities)
        if len(entities) > max_entities:
            raise ProtocolError('entity resource limit exceeded')
        if not references or any(not isinstance(ref, str) or not ref for ref in references):
            raise ProtocolError('invalid array reference')
        if len(set(references)) != len(references):
            raise ProtocolError('duplicate entity reference')
        rows: dict[str, list[int]] = {}
        for index, entity in enumerate(entities):
            if entity.entity_type not in LAYOUTS:
                raise ProtocolError('unknown entity type')
            rows.setdefault(entity.entity_type, []).append(index)
        groups = {}
        for kind, locations in rows.items():
            layout = LAYOUTS[kind]
            categories = []
            for index in locations:
                entity = entities[index]
                if (set(entity.categories) != set(layout.categories) or
                        set(entity.numbers) != set(layout.numbers)):
                    raise ProtocolError('entity fields do not match layout')
                ids = []
                for field in layout.categories:
                    indices = vocabulary.category_indices.get(f'{kind}:{field}', {})
                    if entity.categories[field] not in indices:
                        raise ProtocolError(f'unknown category: {kind}:{field}')
                    ids.append(indices[entity.categories[field]])
                categories.append(ids)
            groups[kind] = ArrayGroup(
                np.array(locations, dtype=np.int64),
                np.array(categories, dtype=np.int64).reshape(len(locations),
                                                              len(layout.categories)),
                {field: _number_arrays(PreparedNumber.from_numbers(
                    [entities[index].numbers[field] for index in locations], field=field,
                ), field=field) for field in layout.numbers},
            )
        positions = {ref: index for index, ref in enumerate(references)}
        relation_ids = {name: index for index, name in enumerate(vocabulary.relations)}
        relations = []
        for edge in scene.relations:
            if edge.source not in positions or edge.target not in positions:
                raise ProtocolError('dangling relation reference')
            if edge.kind not in relation_ids:
                raise ProtocolError('unknown relation')
            relations.append((positions[edge.source], relation_ids[edge.kind], positions[edge.target]))
        return cls._with_layout(scene, vocabulary.fingerprint(), references, groups,
                                np.array(relations, dtype=np.int64).reshape(-1, 3))

    @classmethod
    def from_prepared(cls, scene: SceneInput, prepared: PreparedSceneInput) -> 'ArraySceneInput':
        """Convert a validated matching pair; do not revalidate or hash either input."""
        groups = {
            kind: ArrayGroup(
                np.array(group.locations, dtype=np.int64),
                np.array(group.categories, dtype=np.int64).reshape(
                    len(group.locations), len(LAYOUTS[kind].categories)),
                {field: _number_arrays(number, field=field)
                 for field, number in group.numbers.items()},
            ) for kind, group in prepared.groups.items()
        }
        return cls._with_layout(scene, prepared.vocabulary_fingerprint, prepared.references,
                                groups, np.array(prepared.relations,
                                                 dtype=np.int64).reshape(-1, 3))

    @classmethod
    def _with_layout(cls, scene: SceneInput, fingerprint: str, references: tuple[str, ...],
                     groups: dict[str, ArrayGroup], relations: NDArray[np.generic]) -> 'ArraySceneInput':
        block_ids: list[int] = []
        records = []
        maps = []
        attachments: list[int] = []
        states = []
        statuses = list(BlockStatus)
        for block_id, kind in enumerate((*BLOCK_ORDER, 'map_node')):
            block = scene.block(kind)
            states.append(statuses.index(block.status))
            for root in block.records:
                start = len(block_ids)
                count = len(root.entities)
                block_ids.extend([block_id] * count)
                if kind == 'map_node':
                    maps.append(start)
                else:
                    records.append(start)
                    attachments.extend(range(start + 1, start + count))
        return cls(fingerprint, references, groups, relations,
                   np.array(states, dtype=np.int64),
                   np.array(block_ids, dtype=np.int64),
                   np.array(records, dtype=np.int64),
                   np.array(maps, dtype=np.int64),
                   np.array(attachments, dtype=np.int64), scene.scene_type)
