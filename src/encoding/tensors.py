"""Frozen categorical vocabulary, variable-size collation and entity projections."""

import hashlib
import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import Any, cast

import torch
from torch import Tensor, nn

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


@dataclass(frozen=True)
class Layout:
    categories: tuple[str, ...]
    numbers: tuple[str, ...]


# Semantic identities share parameters; role-local labels (e.g. "unknown") do not.
IDENTITY_FIELDS = {
    "card:kind": ("CARD.",),
    "relic:kind": ("RELIC.",),
    "potion:kind": ("POTION.",),
    "power:kind": ("POWER.",),
    "enemy:kind": ("MONSTER.",),
    "pet:kind": ("MONSTER.",),
    "orb:kind": ("ORB.",),
    "player:kind": ("CHARACTER.",),
    "card_effect:kind": ("ENCHANTMENT.", "AFFLICTION."),
    "choice:kind": ("CARD.", "RELIC.", "POTION."),
    "prompt:source": ("CARD.", "RELIC.", "POTION."),
    "reward:model_id": ("CARD.", "RELIC.", "POTION."),
}
IDENTITY_SCHEMA = "semantic-identity-sharing-v1"


def identity_key(field: str, value: str) -> str:
    if value.startswith(IDENTITY_FIELDS[field]) or (
        field in {"choice:kind", "prompt:source"} and ".pages." in value and ".options." in value
    ):
        return value
    return f"{field}={value}"


LAYOUTS = {
    "reward": Layout(("kind", "model_id"), ("amount", "enabled")),
    "terminal": Layout(("kind",), ()),
    "choice": Layout(("kind", "action", "context"), ("enabled", "price")),
    "bundle": Layout((), ("size",)),
    "reward_alternative": Layout(("kind", "after_selected"), ()),
    "prompt": Layout(("kind", "source"), ("min_select", "max_select", "cancelable")),
    "map_node": Layout(("kind",), ("row", "col", "visited", "current")),
    "relic": Layout(("kind", "status"), ("counter", "stack_count")),
    "power": Layout(("kind", "stack_type", "power_type"), ("amount",)),
    "card_effect": Layout(("kind", "effect_type"), ("amount",)),
    "pet": Layout(("kind",), ("hp", "max_hp", "block")),
    "orb": Layout(("kind",), ("position", "passive", "evoke")),
    "potion": Layout(("kind", "target_type", "usage"), ("position",)),
    "context": Layout(("phase", "boss", "room_type"), ("ascension", "act", "floor", "round")),
    "player": Layout(
        ("kind",),
        (
            "hp",
            "max_hp",
            "block",
            "gold",
            "energy",
            "max_energy",
            "stars",
            "orb_slots",
            "player_turn",
        ),
    ),
    "card": Layout(
        (
            "kind",
            "zone",
            "card_type",
            "rarity",
            "target_type",
            "cost_kind",
            "star_cost_kind",
            "exhaust_on_next_play",
            "retain_this_turn",
            "sly_this_turn",
        ),
        ("cost", "star_cost", "upgrade", "position"),
    ),
    "enemy": Layout(("kind",), ("hp", "max_hp", "block", "position")),
    "attribute": Layout(("kind", "source"), ("amount",)),
    "intent": Layout(("kind",), ("damage", "hits")),
}

# Fixed field scales, independent of batch; schema changes require a protocol revision.
SCALES = {
    "hp": 100.0,
    "max_hp": 100.0,
    "block": 100.0,
    "gold": 100.0,
    "price": 100.0,
    "damage": 100.0,
    "amount": 100.0,
}

# These are common-range buckets, not protocol bounds: tails retain magnitude.
DISCRETE_NUMBER_LIMITS = {
    "ascension": 10, "enabled": 1, "cancelable": 1, "visited": 1,
    "current": 1, "player_turn": 1, "cost": 10, "star_cost": 16,
    "upgrade": 8, "position": 63, "act": 4, "row": 32, "col": 16,
    "energy": 16, "max_energy": 16, "stars": 32, "orb_slots": 16,
    "min_select": 32, "max_select": 32, "size": 32, "hits": 16,
    "stack_count": 32, "floor": 64, "round": 32,
}
RATIO_FIELDS = {
    "player": (("hp", "max_hp"), ("energy", "max_energy")),
    "enemy": (("hp", "max_hp"),),
    "pet": (("hp", "max_hp"),),
}

# Protocol-defined values must not depend on which examples happened to be sampled.
PROTOCOL_CATEGORIES = {
    "context:phase": (
        "combat_play",
        "map_select",
        "card_select",
        "card_reward",
        "bundle_select",
        "shop",
        "event_choice",
        "rest_site",
        "game_over",
        "reward_screen",
    ),
    "context:boss": ("unknown",),
    "card:zone": ("hand", "deck", "draw", "discard", "exhaust", "play", "offer"),
    "card:cost_kind": ("fixed", "x", "unplayable"),
    "card:star_cost_kind": ("fixed", "x", "not_applicable", "unknown"),
    **{
        f"card:{flag}": ("false", "true")
        for flag in ("exhaust_on_next_play", "retain_this_turn", "sly_this_turn")
    },
    "terminal:kind": ("victory", "defeat"),
    "prompt:kind": ("card_select", "card_reward", "bundle_select"),
    "prompt:source": (
        "unknown",
        "choose_option",
        "select_map_node",
        "take_reward",
        "buy_card",
        "buy_relic",
        "buy_potion",
        "remove_card",
        "end_turn",
    ),
    "choice:action": (
        "choose_option",
        "buy_card",
        "buy_relic",
        "buy_potion",
        "remove_card",
        "leave_room",
    ),
    "choice:context": ("shop", "rest_site", "event_choice"),
    "attribute:source": ("instance", "visible", "keyword", "preview"),
    "card_effect:effect_type": ("enchantment", "affliction"),
    "reward:kind": ("gold", "potion", "relic", "card", "special_card", "card_removal"),
    "reward:model_id": ("none",),
}
PROTOCOL_RELATIONS = (
    "owned_by",
    "effect_of",
    "attribute_of",
    "intent_of",
    "choice_in",
    "candidate_for",
    "member_of",
    "map_edge",
    "offered_by",
)


@dataclass(frozen=True)
class Vocabulary:
    categories: dict[str, tuple[str, ...]]
    relations: tuple[str, ...]
    protocol: str = "autospire-v1"
    game_build: str = "24724944"
    catalog_fingerprint: str | None = None

    def __post_init__(self) -> None:
        categories = {key: set(values) for key, values in self.categories.items()}
        identities = {
            identity_key(field, value)
            for field in IDENTITY_FIELDS
            for value in categories.get(field, ())
        }
        # One observed semantic ID is known in all roles which can legally contain it.
        for field in IDENTITY_FIELDS:
            for value in identities:
                if "=" not in value and identity_key(field, value) == value:
                    categories.setdefault(field, set()).add(value)
        object.__setattr__(
            self,
            "categories",
            {key: tuple(sorted(values)) for key, values in sorted(categories.items())},
        )

        # Bind once at the construction boundary, never inside a model forward.
        _ = self._fingerprint

    @cached_property
    def identities(self) -> tuple[str, ...]:
        return tuple(
            sorted(
                {
                    identity_key(field, value)
                    for field in IDENTITY_FIELDS
                    for value in self.categories.get(field, ())
                }
            )
        )

    @cached_property
    def category_indices(self) -> dict[str, dict[str, int]]:
        shared = {value: index for index, value in enumerate(self.identities)}
        return {
            field: {
                value: shared[identity_key(field, value)] if field in IDENTITY_FIELDS else index
                for index, value in enumerate(values)
            }
            for field, values in self.categories.items()
        }

    def missing_categories(self, observation: Observation) -> tuple[tuple[str, str], ...]:
        """Return every unknown field/value pair, once per observation."""
        return tuple(
            sorted(
                {
                    (f"{entity.entity_type}:{field}", value)
                    for entity in observation.entities
                    for field, value in entity.categories.items()
                    if value not in self.category_indices.get(f"{entity.entity_type}:{field}", {})
                }
            )
        )

    def fingerprint(self) -> str:
        """Return the identity bound when this frozen vocabulary was constructed."""
        return self._fingerprint

    @cached_property
    def _fingerprint(self) -> str:
        payload = {
            "categories": self.categories,
            "relations": self.relations,
            "protocol": self.protocol,
            "game_build": self.game_build,
            "catalog": self.catalog_fingerprint,
            "identity_schema": IDENTITY_SCHEMA,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def with_catalog(self, catalog: dict[str, Any]) -> "Vocabulary":
        if (
            catalog.get("schema") != "autospire-catalog-v1"
            or catalog.get("game_build") != self.game_build
        ):
            raise ProtocolError("incompatible static catalogue")
        categories = dict(self.categories)
        supported = {
            f"{kind}:{field}" for kind, layout in LAYOUTS.items() for field in layout.categories
        }
        for field, values in catalog["categories"].items():
            if (
                field not in supported
                or not isinstance(values, list)
                or any(not isinstance(v, str) or not v for v in values)
            ):
                raise ProtocolError("invalid catalogue categories")
            categories[field] = tuple(sorted(set(categories.get(field, ())) | set(values)))
        digest = hashlib.sha256(json.dumps(catalog, sort_keys=True).encode()).hexdigest()
        return Vocabulary(categories, self.relations, self.protocol, self.game_build, digest)

    @classmethod
    def from_observations(cls, observations: Iterable[Observation]) -> "Vocabulary":
        """Build a frozen snapshot for a declared corpus; unseen categories fail closed."""
        categories = {key: set(values) for key, values in PROTOCOL_CATEGORIES.items()}
        relations = set(PROTOCOL_RELATIONS)
        for observation in observations:
            if observation.protocol != "autospire-v1" or observation.game_build != "24724944":
                raise ProtocolError("vocabulary version mismatch")
            observation.validate()
            for entity in observation.entities:
                if entity.entity_type not in LAYOUTS:
                    raise ProtocolError(f"unknown entity type: {entity.entity_type}")
                layout = LAYOUTS[entity.entity_type]
                if set(entity.categories) != set(layout.categories) or set(entity.numbers) != set(
                    layout.numbers
                ):
                    raise ProtocolError("entity fields do not match layout")
                for field, value in entity.categories.items():
                    categories.setdefault(f"{entity.entity_type}:{field}", set()).add(value)
            relations.update(r.kind for r in observation.relations)
        return cls(
            {key: tuple(sorted(values)) for key, values in sorted(categories.items())},
            tuple(sorted(relations)),
        )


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
