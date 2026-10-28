"""Frozen categorical vocabulary, variable-size collation and entity projections."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, cast

import torch
from torch import Tensor, nn

from encoding.vocabulary import DISCRETE_NUMBER_LIMITS as DISCRETE_NUMBER_LIMITS
from encoding.vocabulary import IDENTITY_FIELDS as IDENTITY_FIELDS
from encoding.vocabulary import IDENTITY_SCHEMA as IDENTITY_SCHEMA
from encoding.vocabulary import LAYOUTS as LAYOUTS
from encoding.vocabulary import PROTOCOL_CATEGORIES as PROTOCOL_CATEGORIES
from encoding.vocabulary import PROTOCOL_RELATIONS as PROTOCOL_RELATIONS
from encoding.vocabulary import RATIO_FIELDS as RATIO_FIELDS
from encoding.vocabulary import SCALES as SCALES
from encoding.vocabulary import Layout as Layout
from encoding.vocabulary import Vocabulary as Vocabulary
from encoding.vocabulary import identity_key as identity_key
from game.numbers import (
    DecimalCodec,
    DecimalFeatures,
    NumberCodec,
    NumberFeatures,
    SharedNumberEmbedding,
    ratio_features,
    shared_number_features,
)
from game.observation import Observation, ProtocolError
from game.wire import Availability

if TYPE_CHECKING:
    from encoding.arrays import ArrayDecimal, ArrayGroup, ArrayNumber, ArraySceneInput
    from encoding.prepared import PreparedGroup, PreparedNumber, PreparedSceneInput


@dataclass(frozen=True)
class EntityGroup:
    locations: Tensor
    categories: Tensor
    numbers: dict[str, NumberFeatures | DecimalFeatures]


@dataclass(frozen=True)
class EntityBatch:
    groups: dict[str, EntityGroup]
    mask: Tensor
    relations: Tensor
    references: tuple[tuple[str, ...], ...]
    vocabulary_fingerprint: str

    def to(self, device: str | torch.device) -> "EntityBatch":
        destination = torch.device(device)
        if destination.type != 'cpu' and self.mask.device.type == 'cpu':
            return self._pooled_to(destination)
        return EntityBatch(
            {
                kind: EntityGroup(
                    group.locations.to(device),
                    group.categories.to(device),
                    {field: value.to(device) for field, value in group.numbers.items()},
                )
                for kind, group in self.groups.items()
            },
            self.mask.to(device),
            self.relations.to(device),
            self.references,
            self.vocabulary_fingerprint,
        )

    def _pooled_to(self, device: torch.device) -> "EntityBatch":
        """Copy CPU fields together, avoiding hundreds of small device copies."""
        def number_tensors(value: NumberFeatures | DecimalFeatures) -> tuple[Tensor, ...]:
            if isinstance(value, NumberFeatures):
                return value.values, value.status, value.quantity
            return value.status, value.quantity

        tensors = [self.mask, self.relations]
        for group in self.groups.values():
            tensors.extend((group.locations, group.categories))
            for number in group.numbers.values():
                tensors.extend(number_tensors(number))
        # Preserve each field's exact dtype, including exact int64 identities and integer values.
        # The resulting views own the transferred pool through their storage.
        by_dtype: dict[tuple[torch.device, torch.dtype], list[Tensor]] = {}
        for tensor in tensors:
            by_dtype.setdefault((tensor.device, tensor.dtype), []).append(tensor)
        moved: dict[int, Tensor] = {}
        for values in by_dtype.values():
            pool = torch.cat([value.reshape(-1) for value in values]).to(device)
            for original, part in zip(values, torch.split(pool, [value.numel() for value in values]),
                                      strict=True):
                moved[id(original)] = part.reshape(original.shape)
        return EntityBatch(
            {kind: EntityGroup(
                moved[id(group.locations)], moved[id(group.categories)],
                {field: type(number)(*(moved[id(tensor)] for tensor in number_tensors(number)))
                 for field, number in group.numbers.items()},
            ) for kind, group in self.groups.items()},
            moved[id(self.mask)], moved[id(self.relations)], self.references,
            self.vocabulary_fingerprint,
        )


def collate(
    observations: Sequence[Observation], vocabulary: Vocabulary, *, max_entities: int = 4096
) -> EntityBatch:
    if not observations:
        raise ProtocolError("empty observation batch")
    largest = max(len(o.entities) for o in observations)
    if largest > max_entities:
        raise ProtocolError("entity resource limit exceeded")
    mask = torch.zeros((len(observations), largest), dtype=torch.bool)
    rows: dict[str, list[tuple[int, int]]] = {}
    edges: list[list[int]] = []
    for batch_index, observation in enumerate(observations):
        if (
            observation.protocol != vocabulary.protocol
            or observation.game_build != vocabulary.game_build
        ):
            raise ProtocolError("batch version mismatch")
        observation.validate()
        mask[batch_index, : len(observation.entities)] = True
        indices = {e.ref: i for i, e in enumerate(observation.entities)}
        for entity_index, entity in enumerate(observation.entities):
            if entity.entity_type not in LAYOUTS:
                raise ProtocolError("unknown entity type")
            rows.setdefault(entity.entity_type, []).append((batch_index, entity_index))
        for edge in observation.relations:
            if edge.kind not in vocabulary.relations:
                raise ProtocolError("unknown relation")
            edges.append(
                [
                    batch_index,
                    indices[edge.source],
                    vocabulary.relations.index(edge.kind),
                    indices[edge.target],
                ]
            )
    groups = {}
    for entity_type, locations in rows.items():
        layout = LAYOUTS[entity_type]
        entities = [observations[b].entities[i] for b, i in locations]
        category_rows = []
        for entity in entities:
            if set(entity.categories) != set(layout.categories) or set(entity.numbers) != set(
                layout.numbers
            ):
                raise ProtocolError("entity fields do not match layout")
            ids = []
            for field in layout.categories:
                values = vocabulary.category_indices.get(f"{entity_type}:{field}", {})
                if entity.categories[field] not in values:
                    raise ProtocolError(
                        f"unknown category: {entity_type}:{field}:{entity.categories[field]}"
                    )
                ids.append(values[entity.categories[field]])
            category_rows.append(ids)
        numeric: dict[str, NumberFeatures | DecimalFeatures] = {}
        for field in layout.numbers:
            number_values = [e.numbers[field] for e in entities]
            if field == "ascension" and any(
                v.status != Availability.KNOWN or v.value is None or not 0 <= v.value <= 10
                for v in number_values
            ):
                raise ProtocolError("ascension outside exact embedding range")
            if field == "amount":
                numeric[field] = DecimalCodec(SCALES.get(field, 10.0)).features(
                    [v.value for v in number_values], [v.status for v in number_values]
                )
            else:
                if any(v.value is not None and type(v.value) is not int for v in number_values):
                    raise ProtocolError("non-integer in integer field")
                numeric[field] = NumberCodec(SCALES.get(field, 10.0)).features(
                    [cast(int | None, v.value) for v in number_values],
                    [v.status for v in number_values],
                )
        groups[entity_type] = EntityGroup(
            torch.tensor(locations, dtype=torch.int64),
            torch.tensor(category_rows, dtype=torch.int64),
            numeric,
        )
    return EntityBatch(
        groups,
        mask,
        torch.tensor(edges, dtype=torch.int64).reshape(-1, 4),
        tuple(tuple(e.ref for e in o.entities) for o in observations),
        vocabulary.fingerprint(),
    )


class EntityEncoder(nn.Module):
    """Encode fields with shared numerical meaning and compact attribute rows."""

    def __init__(
        self, vocabulary: Vocabulary, dimension: int = 64, *,
        identity_embedding_dim: int = 8, category_embedding_dim: int = 8,
        number_embedding_dim: int = 8, attribute_dimension: int = 0,
    ) -> None:
        super().__init__()
        if any(type(width) is not int or width < 1 for width in (
            dimension, identity_embedding_dim, category_embedding_dim, number_embedding_dim,
        )) or type(attribute_dimension) is not int or attribute_dimension < 0:
            raise ProtocolError("embedding dimensions must be positive integers")
        self.dimension = dimension
        self.attribute_dimension = attribute_dimension or dimension
        self.category_embeddings = nn.ModuleDict()
        self.category_embeddings["identity"] = nn.Embedding(
            max(1, len(vocabulary.identities)), identity_embedding_dim,
        )
        self.number_embedding = SharedNumberEmbedding(number_embedding_dim)
        self.projections = nn.ModuleDict()
        for kind, layout in LAYOUTS.items():
            for field in layout.categories:
                key = f"{kind}:{field}"
                if key not in IDENTITY_FIELDS:
                    self.category_embeddings[key] = nn.Embedding(
                        max(1, len(vocabulary.categories.get(key, ()))), category_embedding_dim)
            self.projections[kind] = nn.Linear(
                sum(identity_embedding_dim if f"{kind}:{field}" in IDENTITY_FIELDS
                    else category_embedding_dim for field in layout.categories)
                + number_embedding_dim * len(layout.numbers)
                + 2 * len(RATIO_FIELDS.get(kind, ())),
                self.attribute_dimension if kind == 'attribute' else dimension,
            )
        self.map_act_projection = nn.Linear(number_embedding_dim, dimension, bias=False)
        self._category_keys = {
            kind: tuple("identity" if f"{kind}:{field}" in IDENTITY_FIELDS else f"{kind}:{field}"
                        for field in layout.categories)
            for kind, layout in LAYOUTS.items()
        }

    def forward_groups(self, batch: EntityBatch) -> dict[str, Tensor]:
        output, _ = self.forward_groups_with_numbers(batch)
        return output

    def forward_groups_with_numbers(
        self, batch: EntityBatch, extra: DecimalFeatures | None = None,
    ) -> tuple[dict[str, Tensor], Tensor]:
        """Return actual kind rows; attributes never expand to the object width.

        Fixed field positions retain semantics. Variable attribute kind/source
        and amount stay together for the owning attachment gate. Extra numbers
        already use the shared coordinate and join the same scalar projection.
        """
        device = self.map_act_projection.weight.device
        categories = {kind: group.categories.to(device) for kind, group in batch.groups.items()}
        identity_fields = [(kind, index) for kind in batch.groups
                           for index, key in enumerate(self._category_keys[kind])
                           if key == "identity"]
        identities: dict[tuple[str, int], Tensor] = {}
        if identity_fields:
            ids = [categories[kind][:, index] for kind, index in identity_fields]
            encoded = self.category_embeddings["identity"](torch.cat(ids))
            identities = dict(zip(identity_fields, encoded.split([len(part) for part in ids]),
                                  strict=True))
        if 'map_node' in batch.groups and 'context' not in batch.groups:
            raise ProtocolError('map coordinates require current Act context')
        # Group by transport convention before the shared projection. This
        # converts integer/decimal scales in a handful of batched operations,
        # rather than launching normalization kernels for every field.
        numeric_groups: dict[tuple[bool, float], list[tuple[str, NumberFeatures | DecimalFeatures]]] = {}
        for kind, group in batch.groups.items():
            for field in LAYOUTS[kind].numbers:
                value = group.numbers[field]
                convention = (isinstance(value, NumberFeatures),
                              1.0 if isinstance(value, NumberFeatures) else SCALES.get(field, 10.0))
                numeric_groups.setdefault(convention, []).append((f'{kind}:{field}', value))
        number_keys: list[str] = []
        number_lengths: list[int] = []
        packed_numbers: list[NumberFeatures | DecimalFeatures] = []
        for (integer, scale), items in numeric_groups.items():
            number_keys.extend(key for key, _ in items)
            number_lengths.extend(len(value.status) for _, value in items)
            statuses = torch.cat([value.status for _, value in items]).to(device)
            if integer:
                integer_values = [value.values for _, value in items
                                  if isinstance(value, NumberFeatures)]
                packed_number: NumberFeatures | DecimalFeatures = NumberFeatures(
                    torch.cat(integer_values).to(device), statuses,
                    torch.empty((0, 2), device=device))
            else:
                packed_number = DecimalFeatures(
                    statuses, torch.cat([value.quantity for _, value in items]).to(device))
            packed_numbers.append(shared_number_features(packed_number, source_scale=scale))
        numbers: dict[str, Tensor] = {}
        field_count = sum(number_lengths)
        if extra is not None:
            packed_numbers.append(extra.to(device))
        extra_encoded = self.map_act_projection.weight.new_empty((0, self.number_embedding.projection.out_features))
        if packed_numbers:
            packed = DecimalFeatures(torch.cat([value.status for value in packed_numbers]),
                                     torch.cat([value.quantity for value in packed_numbers]))
            encoded_numbers = self.number_embedding(packed)
            numbers = dict(zip(number_keys, encoded_numbers[:field_count].split(number_lengths), strict=True))
            extra_encoded = encoded_numbers[field_count:]
        act_vectors = numbers.get('context:act')
        output: dict[str, Tensor] = {}
        for kind, group in batch.groups.items():
            components = [
                identities[kind, i] if key == "identity"
                else self.category_embeddings[key](categories[kind][:, i])
                for i, key in enumerate(self._category_keys[kind])
            ]
            components.extend(numbers[f'{kind}:{field}'] for field in LAYOUTS[kind].numbers)
            for numerator, denominator in RATIO_FIELDS.get(kind, ()):
                num, denom = group.numbers[numerator], group.numbers[denominator]
                assert isinstance(num, NumberFeatures) and isinstance(denom, NumberFeatures)
                components.append(ratio_features(num.to(device), denom.to(device)))
            vectors = self.projections[kind](torch.cat(components, dim=-1))
            if kind == 'map_node':
                context = batch.groups.get('context')
                assert context is not None and act_vectors is not None
                by_scene = vectors.new_zeros((batch.mask.shape[0], act_vectors.shape[-1]))
                by_scene[context.locations[:, 0].to(device)] = act_vectors.to(by_scene.dtype)
                vectors = vectors + self.map_act_projection(by_scene[group.locations[:, 0].to(device)])
            output[kind] = vectors
        return output, extra_encoded

    def forward(self, batch: EntityBatch) -> Tensor:
        """Dense convenience API; Scene uses forward_groups without attribute padding.

        Standalone callers use the default attribute_dimension=dimension. An
        explicit compact layout must be consumed through forward_groups.
        """
        if self.attribute_dimension != self.dimension and 'attribute' in batch.groups:
            raise ProtocolError('compact attribute fields require forward_groups')
        device = self.map_act_projection.weight.device
        dtype = (torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type)
                 else self.map_act_projection.weight.dtype)
        output = torch.zeros((*batch.mask.shape, self.dimension), device=device, dtype=dtype)
        for kind, vectors in self.forward_groups(batch).items():
            locations = batch.groups[kind].locations.to(device)
            output[locations[:, 0], locations[:, 1]] = vectors
        return output * batch.mask.to(device).unsqueeze(-1)




def _array_pack_numbers(numbers: Sequence[ArrayNumber | ArrayDecimal], *,
                  field: str) -> NumberFeatures | DecimalFeatures:
    """Temporary old-model adapter, removed with the Torch production model."""
    from encoding.arrays import DECIMAL_BASE, ArrayDecimal, ArrayNumber
    status = torch.cat([torch.as_tensor(number.status) for number in numbers]).to(torch.int64)
    scale = SCALES.get(field, 10.0)
    if field == 'amount':
        decimals = [number for number in numbers if isinstance(number, ArrayDecimal)]
        if len(decimals) != len(numbers):
            raise ProtocolError('array decimal field requires decimal columns')
        coefficient = torch.cat([torch.as_tensor(number.coefficient) for number in decimals])
        sign = torch.cat([torch.as_tensor(number.sign) for number in decimals])
        scales = torch.cat([torch.as_tensor(number.scale) for number in decimals])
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
        return DecimalFeatures(status,
                               torch.stack((magnitude, magnitude.sign() * magnitude.abs().log1p()), -1))
    integers = [number for number in numbers if isinstance(number, ArrayNumber)]
    if len(integers) != len(numbers):
        raise ProtocolError('array integer field requires integer columns')
    values = torch.cat([torch.as_tensor(number.values) for number in integers]).to(torch.int64)
    magnitude = values.to(torch.float32) / scale
    return NumberFeatures(values, status,
                          torch.stack((magnitude, magnitude.sign() * magnitude.abs().log1p()), -1))


def batch_arrays(inputs: Sequence[ArraySceneInput], vocabulary: Vocabulary, *,
                 max_entities: int = 4096) -> EntityBatch:
    """Temporary old-model batching, removed with the Torch production model."""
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
                                torch.as_tensor(item.relations)), dim=1))
    # Pack each numeric field once across kinds, retaining contiguous kind views.
    numeric_rows: dict[str, list[tuple[str, ArrayNumber | ArrayDecimal]]] = {}
    for kind, entries in rows.items():
        for field in LAYOUTS[kind].numbers:
            numeric_rows.setdefault(field, []).extend(
                (kind, group.numbers[field]) for _, group in entries)
    by_kind: dict[str, dict[str, NumberFeatures | DecimalFeatures]] = {kind: {} for kind in rows}
    for field, numeric_entries in numeric_rows.items():
        packed = _array_pack_numbers([number for _, number in numeric_entries], field=field)
        counts: dict[str, int] = {}
        for kind, number in numeric_entries:
            counts[kind] = counts.get(kind, 0) + len(number.status)
        offset = 0
        for kind, count in counts.items():
            part = slice(offset, offset + count)
            if isinstance(packed, NumberFeatures):
                by_kind[kind][field] = NumberFeatures(
                    packed.values[part], packed.status[part], packed.quantity[part])
            else:
                by_kind[kind][field] = DecimalFeatures(
                    packed.status[part], packed.quantity[part])
            offset += count
    groups = {
        kind: EntityGroup(
            torch.cat([torch.stack((torch.full_like(torch.as_tensor(group.locations), b), torch.as_tensor(group.locations)), dim=1)
                       for b, group in entries]),
            torch.cat([torch.as_tensor(group.categories) for _, group in entries]), by_kind[kind],
        ) for kind, entries in rows.items()
    }
    lengths = torch.tensor([len(item.references) for item in inputs])
    mask = torch.arange(largest)[None] < lengths[:, None]
    return EntityBatch(groups, mask, torch.cat(edges), tuple(item.references for item in inputs),
                       fingerprint)


def batch_prepared(inputs: Sequence[PreparedSceneInput], vocabulary: Vocabulary, *,
                   max_entities: int = 4096) -> EntityBatch:
    """Temporary old-model batching, removed with the Torch production model."""
    if not inputs:
        raise ProtocolError('empty prepared scene batch')
    fingerprint = vocabulary.fingerprint()
    largest = max(len(item.references) for item in inputs)
    if largest > max_entities:
        raise ProtocolError('entity resource limit exceeded')
    rows: dict[str, list[tuple[int, PreparedGroup]]] = {}
    edges = []
    for b, item in enumerate(inputs):
        if item.vocabulary_fingerprint != fingerprint:
            raise ProtocolError('prepared vocabulary fingerprint mismatch')
        for kind, group in item.groups.items():
            for i, field in enumerate(LAYOUTS[kind].categories):
                key = f'{kind}:{field}'
                valid_ids = set(vocabulary.category_indices.get(key, {}).values())
                if any(row[i] not in valid_ids for row in group.categories):
                    raise ProtocolError('prepared category outside vocabulary')
            rows.setdefault(kind, []).append((b, group))
        for source, relation, target in item.relations:
            if not 0 <= relation < len(vocabulary.relations):
                raise ProtocolError('prepared relation outside vocabulary')
            edges.append((b, source, relation, target))
    # A field has a fixed codec/scale independent of entity kind. Keep its rows
    # contiguous by kind so each EntityGroup can use views of the packed tensors.
    numeric_rows: dict[str, list[tuple[str, PreparedNumber]]] = {}
    for kind, values in rows.items():
        for field in LAYOUTS[kind].numbers:
            numeric_rows.setdefault(field, []).extend(
                (kind, group.numbers[field]) for _, group in values)
    numbers_by_kind: dict[str, dict[str, NumberFeatures | DecimalFeatures]] = {
        kind: {} for kind in rows
    }
    for field, entries in numeric_rows.items():
        statuses = [status for _, number in entries for status in number.status]
        raw = [value for _, number in entries for value in number.values]
        packed: NumberFeatures | DecimalFeatures
        if field == 'amount':
            packed = DecimalCodec(SCALES.get(field, 10.0)).features(raw, statuses)
        else:
            integers: list[int | None] = []
            for value in raw:
                if value is not None and type(value) is not int:
                    raise ProtocolError('non-integer in prepared integer field')
                integers.append(value)
            packed = NumberCodec(SCALES.get(field, 10.0)).features(integers, statuses)
        offset = 0
        counts: dict[str, int] = {}
        for kind, number in entries:
            counts[kind] = counts.get(kind, 0) + len(number.status)
        for kind, count in counts.items():
            part = slice(offset, offset + count)
            if isinstance(packed, NumberFeatures):
                numbers_by_kind[kind][field] = NumberFeatures(
                    packed.values[part], packed.status[part], packed.quantity[part])
            else:
                numbers_by_kind[kind][field] = DecimalFeatures(
                    packed.status[part], packed.quantity[part])
            offset += count
    groups = {
        kind: EntityGroup(
            torch.tensor([(b, i) for b, group in values for i in group.locations], dtype=torch.int64),
            torch.tensor([row for _, group in values for row in group.categories], dtype=torch.int64),
            numbers_by_kind[kind],
        ) for kind, values in rows.items()
    }
    mask = torch.arange(largest)[None] < torch.tensor([len(i.references) for i in inputs])[:, None]
    return EntityBatch(groups, mask, torch.tensor(edges, dtype=torch.int64).reshape(-1, 4),
                       tuple(i.references for i in inputs), fingerprint)
