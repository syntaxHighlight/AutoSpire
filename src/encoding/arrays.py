"""Independent, vocabulary-bound CPU arrays for storage and learned encoding.

Constructors consume normalized scenes or an already validated scene/prepared
pair. Archive readers must preserve the documented shapes and dtypes; neither
batching nor encoding reconstructs observations, scene trees or scene hashes.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from encoding.prepared import PreparedNumber, PreparedSceneInput
from encoding.scene_input import BLOCK_ORDER, BlockStatus, SceneInput
from encoding.tensors import LAYOUTS, SCALES, EntityBatch, EntityGroup, Vocabulary
from game.numbers import PackedDecimal, PackedNumber, decimal_components
from game.observation import ProtocolError

DECIMAL_BASE = 10**15


@dataclass(frozen=True)
class ArrayNumber:
    """Exact int32 values [N] and uint8 availability [N]; unavailable values are 0."""

    values: Tensor
    status: Tensor


@dataclass(frozen=True)
class ArrayDecimal:
    """96-bit coefficient as int64 [N,2] base-10**15 limbs, low limb first.

    Sign (negative=0, zero=1, positive=2), scale and availability are uint8 [N].
    Coefficients follow DecimalCodec normalization, including zero's source scale.
    """

    coefficient: Tensor
    sign: Tensor
    scale: Tensor
    status: Tensor


@dataclass(frozen=True)
class ArrayGroup:
    """Local int64 locations [N], category IDs [N,C], and exact numeric columns."""

    locations: Tensor
    categories: Tensor
    numbers: dict[str, ArrayNumber | ArrayDecimal]


def _number_arrays(number: PreparedNumber, *, field: str) -> ArrayNumber | ArrayDecimal:
    status = torch.tensor(number.status, dtype=torch.uint8)
    if field != 'amount':
        return ArrayNumber(torch.tensor(
            [0 if value is None else value for value in number.values], dtype=torch.int32,
        ), status)
    components = [decimal_components(0 if value is None else value) for value in number.values]
    return ArrayDecimal(
        torch.tensor([(coefficient % DECIMAL_BASE, coefficient // DECIMAL_BASE)
                      for coefficient, _, _ in components], dtype=torch.int64).reshape(-1, 2),
        torch.tensor([sign for _, sign, _ in components], dtype=torch.uint8),
        torch.tensor([scale for _, _, scale in components], dtype=torch.uint8),
        status,
    )


@dataclass(frozen=True)
class ArraySceneInput:
    """Standalone scene layout; all tensors are contiguous and live on CPU.

    References and indices use canonical SceneInput.all_entities order. Block
    states follow (*BLOCK_ORDER, 'map_node'); each entity inherits its root's
    block ID. Output indices preserve the existing encoder's pointer order:
    non-map roots, map roots, and recursive non-map attachments respectively.
    Direct construction is for trusted archive readers, not an input parser.
    """

    vocabulary_fingerprint: str
    references: tuple[str, ...]
    groups: dict[str, ArrayGroup]
    relations: Tensor
    block_states: Tensor
    block_ids: Tensor
    record_indices: Tensor
    map_indices: Tensor
    attachment_indices: Tensor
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
                torch.tensor(locations, dtype=torch.int64),
                torch.tensor(categories, dtype=torch.int64).reshape(len(locations),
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
                                torch.tensor(relations, dtype=torch.int64).reshape(-1, 3))

    @classmethod
    def from_prepared(cls, scene: SceneInput, prepared: PreparedSceneInput) -> 'ArraySceneInput':
        """Convert a validated matching pair; do not revalidate or hash either input."""
        groups = {
            kind: ArrayGroup(
                torch.tensor(group.locations, dtype=torch.int64),
                torch.tensor(group.categories, dtype=torch.int64).reshape(
                    len(group.locations), len(LAYOUTS[kind].categories)),
                {field: _number_arrays(number, field=field)
                 for field, number in group.numbers.items()},
            ) for kind, group in prepared.groups.items()
        }
        return cls._with_layout(scene, prepared.vocabulary_fingerprint, prepared.references,
                                groups, torch.tensor(prepared.relations,
                                                     dtype=torch.int64).reshape(-1, 3))

    @classmethod
    def _with_layout(cls, scene: SceneInput, fingerprint: str, references: tuple[str, ...],
                     groups: dict[str, ArrayGroup], relations: Tensor) -> 'ArraySceneInput':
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
                   torch.tensor(states, dtype=torch.int64),
                   torch.tensor(block_ids, dtype=torch.int64),
                   torch.tensor(records, dtype=torch.int64),
                   torch.tensor(maps, dtype=torch.int64),
                   torch.tensor(attachments, dtype=torch.int64), scene.scene_type)


def _pack_numbers(numbers: Sequence[ArrayNumber | ArrayDecimal], *,
                  field: str) -> PackedNumber | PackedDecimal:
    """Generate field features in bulk; no Number/Decimal objects in this path."""
    status = torch.cat([number.status for number in numbers]).to(torch.int64)
    scale = SCALES.get(field, 10.0)
    if field == 'amount':
        decimals = [number for number in numbers if isinstance(number, ArrayDecimal)]
        if len(decimals) != len(numbers):
            raise ProtocolError('array decimal field requires decimal columns')
        coefficient = torch.cat([number.coefficient for number in decimals])
        sign = torch.cat([number.sign for number in decimals]).to(torch.int64)
        scales = torch.cat([number.scale for number in decimals]).to(torch.int64)
        digits = coefficient[:, :, None] // (10 ** torch.arange(15, dtype=torch.int64))
        digits.remainder_(10)
        # Parsing scientific notation rounds the exact rational to binary64 just
        # as float(Decimal) does. Converting limbs separately through float64 can
        # double-round, changing float32 features at rounding boundaries.
        magnitudes = [
            float(f'{"-" if direction == 0 else ""}{high * DECIMAL_BASE + low}e-{places}')
            / scale
            for (low, high), direction, places in zip(
                coefficient.tolist(), sign.tolist(), scales.tolist(), strict=True)
        ]
        magnitude = torch.tensor(magnitudes, dtype=torch.float32)
        return PackedDecimal(status, digits.reshape(-1, 30)[:, :29], sign, scales,
                             torch.stack((magnitude, magnitude.sign() * magnitude.abs().log1p()), -1))
    integers = [number for number in numbers if isinstance(number, ArrayNumber)]
    if len(integers) != len(numbers):
        raise ProtocolError('array integer field requires integer columns')
    values = torch.cat([number.values for number in integers]).to(torch.int64)
    digits = values.abs()[:, None] // (10 ** torch.arange(10, dtype=torch.int64))
    digits.remainder_(10)
    magnitude = values.to(torch.float32) / scale
    return PackedNumber(values, status, digits, values.sign() + 1,
                        torch.stack((magnitude, magnitude.sign() * magnitude.abs().log1p()), -1))


def batch_arrays(inputs: Sequence[ArraySceneInput], vocabulary: Vocabulary, *,
                 max_entities: int = 4096) -> EntityBatch:
    """Batch trusted CPU arrays, checking vocabulary identity and resource limits."""
    if not inputs:
        raise ProtocolError('empty array scene batch')
    fingerprint = vocabulary.fingerprint()
    largest = max(len(item.references) for item in inputs)
    if largest > max_entities:
        raise ProtocolError('entity resource limit exceeded')
    rows: dict[str, list[tuple[int, ArrayGroup]]] = {}
    edges = []
    for b, item in enumerate(inputs):
        if item.vocabulary_fingerprint != fingerprint:
            raise ProtocolError('array vocabulary fingerprint mismatch')
        for kind, group in item.groups.items():
            if kind not in LAYOUTS:
                raise ProtocolError('unknown array entity type')
            # Empty archived groups are equivalent to absent kinds. Passing an
            # empty projection through autograd would create zero parameter
            # gradients instead of None, changing optimizer weight decay.
            if not len(group.locations):
                continue
            rows.setdefault(kind, []).append((b, group))
        edges.append(torch.cat((torch.full((len(item.relations), 1), b, dtype=torch.int64),
                                item.relations), dim=1))
    # Pack each numeric field once across kinds, retaining contiguous kind views.
    numeric_rows: dict[str, list[tuple[str, ArrayNumber | ArrayDecimal]]] = {}
    for kind, entries in rows.items():
        for field in LAYOUTS[kind].numbers:
            numeric_rows.setdefault(field, []).extend(
                (kind, group.numbers[field]) for _, group in entries)
    by_kind: dict[str, dict[str, PackedNumber | PackedDecimal]] = {kind: {} for kind in rows}
    for field, numeric_entries in numeric_rows.items():
        packed = _pack_numbers([number for _, number in numeric_entries], field=field)
        counts: dict[str, int] = {}
        for kind, number in numeric_entries:
            counts[kind] = counts.get(kind, 0) + len(number.status)
        offset = 0
        for kind, count in counts.items():
            part = slice(offset, offset + count)
            if isinstance(packed, PackedNumber):
                by_kind[kind][field] = PackedNumber(
                    packed.values[part], packed.status[part], packed.digits[part],
                    packed.sign[part], packed.quantity[part])
            else:
                by_kind[kind][field] = PackedDecimal(
                    packed.status[part], packed.digits[part], packed.sign[part],
                    packed.scale[part], packed.quantity[part])
            offset += count
    groups = {
        kind: EntityGroup(
            torch.cat([torch.stack((torch.full_like(group.locations, b), group.locations), dim=1)
                       for b, group in entries]),
            torch.cat([group.categories for _, group in entries]), by_kind[kind],
        ) for kind, entries in rows.items()
    }
    lengths = torch.tensor([len(item.references) for item in inputs])
    mask = torch.arange(largest)[None] < lengths[:, None]
    return EntityBatch(groups, mask, torch.cat(edges), tuple(item.references for item in inputs),
                       fingerprint)
