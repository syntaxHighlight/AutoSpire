"""Frozen vocabulary and observable field schema, independent of tensor runtimes."""

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from functools import cached_property
from typing import Any

from game.observation import Observation, ProtocolError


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


