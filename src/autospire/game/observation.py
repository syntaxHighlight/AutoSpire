"""Explicit observable protocol. Raw engine JSON is never a tensor input."""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from autospire.game.numbers import Availability
from autospire.game.wire import ProtocolError as ProtocolError
from autospire.game.wire import decision_response


@dataclass(frozen=True)
class Number:
    value: int | Decimal | None
    status: Availability = Availability.KNOWN


@dataclass(frozen=True)
class Entity:
    ref: str
    entity_type: str
    categories: dict[str, str]
    numbers: dict[str, Number]


@dataclass(frozen=True)
class Relation:
    source: str
    kind: str
    target: str


@dataclass(frozen=True)
class Observation:
    game_build: str
    protocol: str
    entities: tuple[Entity, ...]
    relations: tuple[Relation, ...]

    def validate(self) -> None:
        refs = [e.ref for e in self.entities]
        if len(refs) != len(set(refs)):
            raise ProtocolError("duplicate entity reference")
        for edge in self.relations:
            if edge.source not in refs or edge.target not in refs:
                raise ProtocolError("dangling relation reference")


NA = Number(None, Availability.NOT_APPLICABLE)
UNKNOWN = Number(None, Availability.UNKNOWN)


def integer(value: Any) -> Number:
    if type(value) is not int:
        raise ProtocolError("expected exact integer")
    if not -(2**31) <= value < 2**31:
        raise ProtocolError("integer outside source int32 range")
    return Number(value)


def optional_integer(source: dict[str, Any], key: str) -> Number:
    if key not in source:
        return UNKNOWN
    return NA if source[key] is None else integer(source[key])


class ObservationAdapter:
    """Pinned combat seam; later phases and mechanics extend this explicit schema."""

    def __init__(self, *, game_build: str, ascension: int) -> None:
        if game_build != "24724944":
            raise ProtocolError("unsupported game build")
        if type(ascension) is not int or not 0 <= ascension <= 10:
            raise ProtocolError("invalid ascension")
        self.game_build = game_build
        self.ascension = ascension

    def encode(self, raw: dict[str, Any]) -> Observation:
        raw = decision_response(raw)
        extension = raw.get("autospire")
        if not isinstance(extension, dict) or extension.get("schema") not in {
            "autospire-observation-v1",
            "autospire-observation-v2",
        }:
            raise ProtocolError("missing or unsupported observation extension")
        required = {
            "character",
            "cards",
            "enemies",
            "effects",
            "pets",
            "relics",
            "orbs",
            "orb_slots",
            "stars",
            "player_turn",
            "potions",
            "legal_actions",
            "revision",
            "schema",
        }
        if required - set(extension) or set(extension) - required - {
            "map",
            "prompt",
            "choices",
            "rewards",
            "state",
        }:
            raise ProtocolError("unsupported or incomplete observation extension fields")
        phase = raw.get("decision")
        if phase not in {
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
        }:
            raise ProtocolError("unsupported decision")
        in_combat = phase == "combat_play" or (
            phase in {"card_select", "card_reward", "bundle_select"} and "round" in raw
        )
        player = raw["player"]
        context = raw["context"]
        entities = [
            Entity(
                "context",
                "context",
                {
                    "phase": phase,
                    "boss": (context.get("boss") or {}).get("id", "unknown"),
                    "room_type": context["room_type"],
                },
                {
                    "ascension": integer(self.ascension),
                    "act": integer(context["act"]),
                    "floor": integer(context["floor"]),
                    "round": integer(raw["round"]) if in_combat else NA,
                },
            ),
            Entity(
                "player",
                "player",
                {"kind": extension["character"]},
                {
                    **{k: integer(player[k]) for k in ("hp", "max_hp", "block", "gold")},
                    "energy": integer(raw["energy"]) if in_combat else NA,
                    "max_energy": integer(raw["max_energy"]) if in_combat else NA,
                    "stars": optional_integer(extension, "stars"),
                    "orb_slots": optional_integer(extension, "orb_slots"),
                    "player_turn": optional_integer(extension, "player_turn"),
                },
            ),
        ]
        relations: list[Relation] = []
        if phase == "reward_screen":
            from autospire.game.actions import ActionSpace

            ActionSpace.from_response(raw)
            if not isinstance(extension.get("rewards"), list):
                raise ProtocolError("missing reward entries")
            for reward in extension["rewards"]:
                if (
                    reward["kind"]
                    not in {"gold", "potion", "relic", "card", "special_card", "card_removal"}
                    or type(reward["enabled"]) is not bool
                ):
                    raise ProtocolError("invalid reward entry")
                entities.append(
                    Entity(
                        reward["ref"],
                        "reward",
                        {"kind": reward["kind"], "model_id": reward["model_id"]},
                        {
                            "amount": optional_integer(reward, "amount"),
                            "enabled": integer(int(reward["enabled"])),
                        },
                    )
                )
                relations.append(Relation(reward["ref"], "choice_in", "context"))
                if reward["kind"] == "special_card":
                    offered = [c for c in extension["cards"] if c["ref"] == reward.get("card")]
                    if (
                        len(offered) != 1
                        or offered[0]["zone"] != "offer"
                        or offered[0]["kind"] != reward["model_id"]
                    ):
                        raise ProtocolError("invalid special card reward instance")
                    relations.append(Relation(offered[0]["ref"], "offered_by", reward["ref"]))
        if phase == "game_over":
            if type(raw.get("victory")) is not bool:
                raise ProtocolError("missing terminal result")
            entities.append(
                Entity(
                    "terminal", "terminal", {"kind": "victory" if raw["victory"] else "defeat"}, {}
                )
            )
        if phase == "bundle_select":
            from autospire.game.actions import ActionSpace

            ActionSpace.from_response(raw)
            prompt = extension.get("prompt")
            if not isinstance(prompt, dict) or prompt.get("kind") != "bundle_select":
                raise ProtocolError("missing bundle prompt")
            entities.append(
                Entity(
                    "prompt",
                    "prompt",
                    {"kind": phase, "source": prompt["source"]},
                    {"min_select": integer(1), "max_select": integer(1), "cancelable": integer(0)},
                )
            )
            for bundle in prompt["candidates"]:
                entities.append(
                    Entity(bundle["ref"], "bundle", {}, {"size": integer(len(bundle["cards"]))})
                )
                relations.append(Relation(bundle["ref"], "candidate_for", "prompt"))
                relations.extend(
                    Relation(ref, "member_of", bundle["ref"]) for ref in bundle["cards"]
                )
        if phase == "card_reward":
            from autospire.game.actions import ActionSpace

            ActionSpace.from_response(raw)
            prompt = extension.get("prompt")
            if not isinstance(prompt, dict) or prompt.get("kind") != "card_reward":
                raise ProtocolError("missing reward prompt")
            entities.append(
                Entity(
                    "prompt",
                    "prompt",
                    {"kind": "card_reward", "source": prompt["source"]},
                    {"min_select": integer(1), "max_select": integer(1), "cancelable": integer(0)},
                )
            )
            relations.extend(
                Relation(c["ref"], "candidate_for", "prompt") for c in prompt["candidates"]
            )
            for alternative in prompt["alternatives"]:
                entities.append(
                    Entity(
                        alternative["ref"],
                        "reward_alternative",
                        {
                            "kind": alternative["kind"],
                            "after_selected": alternative["after_selected"],
                        },
                        {},
                    )
                )
                relations.append(Relation(alternative["ref"], "candidate_for", "prompt"))
        if phase == "card_select":
            # Validate the same bounds and candidate identities consumed by the decoder.
            from autospire.game.actions import ActionSpace

            space = ActionSpace.from_response(raw)
            if space.selection is None:
                raise ProtocolError("missing selection prompt")
            entities.append(
                Entity(
                    "prompt",
                    "prompt",
                    {"kind": "card_select", "source": extension["prompt"]["source"]},
                    {
                        "min_select": integer(space.selection.minimum),
                        "max_select": integer(space.selection.maximum),
                        "cancelable": integer(int(space.selection.cancelable)),
                    },
                )
            )
            relations.extend(
                Relation(ref, "candidate_for", "prompt") for ref in space.selection.candidates
            )
        for node in extension.get("map", []):
            if type(node["visited"]) is not bool or type(node["current"]) is not bool:
                raise ProtocolError("expected map state booleans")
            entities.append(
                Entity(
                    node["ref"],
                    "map_node",
                    {"kind": node["kind"]},
                    {
                        "row": integer(node["row"]),
                        "col": integer(node["col"]),
                        "visited": integer(int(node["visited"])),
                        "current": integer(int(node["current"])),
                    },
                )
            )
            relations.extend(
                Relation(node["ref"], "map_edge", target) for target in node["children"]
            )

        def attributes(owner: str, source: str, values: dict[str, Any]) -> None:
            for key, value in sorted(values.items()):
                if type(value) not in (str, int):
                    raise ProtocolError("expected exact decimal string or integer attribute")
                try:
                    amount = Decimal(value)
                except InvalidOperation as error:
                    raise ProtocolError("invalid decimal attribute") from error
                if not amount.is_finite():
                    raise ProtocolError("nonfinite decimal attribute")
                ref = f"{owner}:{source}:{key}"
                entities.append(
                    Entity(
                        ref,
                        "attribute",
                        {"kind": key, "source": source},
                        {"amount": Number(amount)},
                    )
                )
                relations.append(Relation(ref, "attribute_of", owner))

        if phase in {"shop", "event_choice", "rest_site"}:
            from autospire.game.actions import ActionSpace

            ActionSpace.from_response(raw)
            if "choices" not in extension:
                raise ProtocolError("missing visible choices")
            for choice in extension["choices"]:
                if type(choice["enabled"]) is not bool:
                    raise ProtocolError("invalid choice availability")
                entities.append(
                    Entity(
                        choice["ref"],
                        "choice",
                        {
                            "kind": choice["kind"],
                            "action": choice["action"],
                            "context": choice["context"],
                        },
                        {
                            "enabled": integer(int(choice["enabled"])),
                            "price": optional_integer(choice, "price"),
                        },
                    )
                )
                relations.append(Relation(choice["ref"], "choice_in", "context"))
                if choice["card"] is not None:
                    relations.append(Relation(choice["card"], "offered_by", choice["ref"]))
                attributes(choice["ref"], "visible", choice["stats"])
        for relic in extension.get("relics", []):
            entities.append(
                Entity(
                    relic["ref"],
                    "relic",
                    {"kind": relic["kind"], "status": relic["status"]},
                    {
                        "counter": optional_integer(relic, "counter"),
                        "stack_count": integer(relic["stack_count"]),
                    },
                )
            )
            relations.append(Relation(relic["ref"], "owned_by", "player"))
            attributes(relic["ref"], "instance", relic["stats"])
        for effect in extension.get("effects", []):
            entities.append(
                Entity(
                    effect["ref"],
                    "power",
                    {
                        "kind": effect["kind"],
                        "stack_type": effect["stack_type"],
                        "power_type": effect["power_type"],
                    },
                    {"amount": integer(effect["amount"])},
                )
            )
            relations.append(Relation(effect["ref"], "effect_of", effect["owner"]))
            attributes(effect["ref"], "instance", effect["stats"])
        for pet in extension.get("pets") or []:
            entities.append(
                Entity(
                    pet["ref"],
                    "pet",
                    {"kind": pet["kind"]},
                    {key: integer(pet[key]) for key in ("hp", "max_hp", "block")},
                )
            )
            relations.append(Relation(pet["ref"], "owned_by", "player"))
        for orb in extension.get("orbs") or []:
            entities.append(
                Entity(
                    orb["ref"],
                    "orb",
                    {"kind": orb["kind"]},
                    {key: integer(orb[key]) for key in ("position", "passive", "evoke")},
                )
            )
            relations.append(Relation(orb["ref"], "owned_by", "player"))
        for potion in extension.get("potions", []):
            entities.append(
                Entity(
                    potion["ref"],
                    "potion",
                    {
                        "kind": potion["kind"],
                        "target_type": potion["target_type"],
                        "usage": potion["usage"],
                    },
                    {"position": integer(potion["index"])},
                )
            )
            relations.append(Relation(potion["ref"], "owned_by", "player"))
        hand = {c["index"]: c for c in raw.get("hand", [])}
        for card in extension["cards"]:
            if (
                not {
                    "stats",
                    "keywords",
                    "star_cost_kind",
                    "exhaust_on_next_play",
                    "retain_this_turn",
                    "sly_this_turn",
                    "enchantment",
                    "affliction",
                }
                <= card.keys()
            ):
                raise ProtocolError("incomplete card mechanism fields")
            zone = card["zone"]
            if zone not in {"hand", "deck", "draw", "discard", "exhaust", "play", "offer"}:
                raise ProtocolError(f"unsupported card zone: {zone}")
            if card["cost_kind"] not in {"fixed", "x", "unplayable"}:
                raise ProtocolError("unsupported cost semantics")
            entities.append(
                Entity(
                    card["ref"],
                    "card",
                    {
                        "kind": card["kind"],
                        "zone": zone,
                        "card_type": card["card_type"],
                        "rarity": card["rarity"],
                        "target_type": card["target_type"],
                        "cost_kind": card["cost_kind"],
                        "star_cost_kind": card.get("star_cost_kind", "unknown"),
                        **{
                            flag: str(card[flag]).lower()
                            for flag in (
                                "exhaust_on_next_play",
                                "retain_this_turn",
                                "sly_this_turn",
                            )
                        },
                    },
                    {
                        "cost": integer(card["cost"]) if card["cost"] is not None else NA,
                        "star_cost": integer(card["star_cost"])
                        if card["star_cost"] is not None
                        else NA,
                        "upgrade": integer(card["upgrade"]),
                        "position": integer(card["index"]) if zone == "hand" else NA,
                    },
                )
            )
            relations.append(Relation(card["ref"], "owned_by", "player"))
            attributes(card["ref"], "instance", card.get("stats", {}))
            attributes(card["ref"], "keyword", {key: 1 for key in card.get("keywords", [])})
            for flag in ("exhaust_on_next_play", "retain_this_turn", "sly_this_turn"):
                if flag in card:
                    if type(card[flag]) is not bool:
                        raise ProtocolError("expected card flag boolean")
            for kind in ("enchantment", "affliction"):
                effect = card.get(kind)
                if effect is not None:
                    entities.append(
                        Entity(
                            effect["ref"],
                            "card_effect",
                            {"kind": effect["kind"], "effect_type": kind},
                            {"amount": integer(effect["amount"])},
                        )
                    )
                    relations.append(Relation(effect["ref"], "effect_of", card["ref"]))
            if zone == "hand":
                source = hand[card["index"]]
                if source["id"] != card["kind"]:
                    raise ProtocolError("hand reference mismatch")
                for key, value in sorted((source.get("stats") or {}).items()):
                    ref = f"{card['ref']}:preview:{key}"
                    entities.append(
                        Entity(
                            ref,
                            "attribute",
                            {"kind": key, "source": "preview"},
                            {"amount": integer(value)},
                        )
                    )
                    relations.append(Relation(ref, "attribute_of", card["ref"]))
        enemies = {e["index"]: e for e in raw.get("enemies", [])}
        for identity in extension["enemies"] or []:
            enemy = enemies[identity["index"]]
            entities.append(
                Entity(
                    identity["ref"],
                    "enemy",
                    {"kind": identity["kind"]},
                    {
                        **{k: integer(enemy[k]) for k in ("hp", "max_hp", "block")},
                        "position": integer(identity["index"]),
                    },
                )
            )
            for i, intent in enumerate(enemy.get("intents") or []):
                ref = f"{identity['ref']}:intent:{i}"
                entities.append(
                    Entity(
                        ref,
                        "intent",
                        {"kind": intent["type"]},
                        {
                            "damage": integer(intent["damage"]) if "damage" in intent else NA,
                            "hits": integer(intent.get("hits", 1)) if "damage" in intent else NA,
                        },
                    )
                )
                relations.append(Relation(ref, "intent_of", identity["ref"]))
        # Sorting opaque IDs is a canonicalization only, never a learned position.
        observation = Observation(
            self.game_build,
            "autospire-v1",
            tuple(sorted(entities, key=lambda e: e.ref)),
            tuple(sorted(relations, key=lambda e: (e.source, e.kind, e.target))),
        )
        observation.validate()
        return observation


# Preserve the first public seam while extending to non-combat decisions.
CombatAdapter = ObservationAdapter
