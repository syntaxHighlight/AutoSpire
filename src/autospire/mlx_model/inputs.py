"""Public scene records and the fixed vocabulary shared by policy and training."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache
from hashlib import sha256
from math import asinh, isfinite
from struct import pack
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from autospire.identity import canonical_json, digest_bytes
from autospire.json_types import JSONObject, JSONValue

from .row_dedup import HostPreparationBackend, first_unique_rows, require_numba

if TYPE_CHECKING:
    from autospire.actions import ActionToken
    from autospire.typed_publication import ProjectedEntityColumns, PublicColumnBlock


class ModelInputError(ValueError):
    """The projected observation or action cannot be encoded."""


def _member(value: JSONValue, name: str) -> JSONValue:
    return value.get(name) if isinstance(value, dict) else None


def _string(value: JSONValue) -> str | None:
    return value if isinstance(value, str) else None


def _integer(value: JSONValue) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _object(value: JSONValue, description: str) -> JSONObject:
    if not isinstance(value, dict):
        raise ModelInputError(f"Expected {description}")
    return value


def _strings(value: JSONValue, description: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ModelInputError(f"Expected {description}")
    return tuple(item for item in value if isinstance(item, str))


def public_value(value: JSONValue) -> JSONValue:
    state = _member(value, "state")
    if isinstance(state, str):
        return _member(value, "value") if state == "known" else None
    return value


def known(value: JSONValue) -> JSONObject:
    return {"state": "known", "value": value}


def _resolved_public_value(value: JSONValue) -> JSONValue:
    payload = public_value(value)
    if isinstance(payload, dict):
        if payload.get("kind") == "inline":
            if "value" not in payload:
                raise ModelInputError("Inline shared record has no value")
            return payload["value"]
        if payload.get("kind") == "reference":
            raise ModelInputError("Scene input still contains an unresolved shared reference")
    return payload


_METADATA_FIELDS = frozenset({
    "key", "audit_text", "run_id", "revision", "card_key", "ref", "original_ref",
    "source_ref", "target_ref", "producer_id", "catalog_id", "publication_id",
})

_MODEL_KIND_OMISSIONS = {
    "enemy": "position", "card": "group", "card_group": "group",
    "intent": "index", "power": "index", "relic": "index",
}


def _map_list(values: list[JSONValue], transform: Callable[[JSONValue], JSONValue]) -> list[JSONValue]:
    projected = values
    for index, value in enumerate(values):
        updated = transform(value)
        if updated is not value:
            if projected is values:
                projected = values.copy()
            projected[index] = updated
    return projected


def _fields_for_model(fields: JSONObject, kind: str | None) -> JSONObject:
    omitted = _MODEL_KIND_OMISSIONS.get(kind) if kind is not None else None
    orb_index = kind == "orb" and "index" in fields
    collection = fields.get("collection")
    location = "entity_type" in fields and isinstance(collection, str)
    projected = fields
    for key, value in fields.items():
        if key in _METADATA_FIELDS or key == omitted or (key == "index" and (orb_index or location)):
            if projected is fields:
                projected = fields.copy()
            del projected[key]
            continue
        if orb_index and key == "position":
            continue
        updated = _value_for_model(value)
        if key == "collection" and location and isinstance(value, str) and value.endswith(".powers"):
            owner, _, subcollection = value.partition(".")
            if subcollection != "powers":
                updated = owner + ".powers"
        if updated is not value:
            if projected is fields:
                projected = fields.copy()
            projected[key] = updated
    if orb_index:
        projected["position"] = _value_for_model(fields["index"])
    return projected


def _value_for_model(value: JSONValue) -> JSONValue:
    if isinstance(value, dict):
        kind = value.get("entity_kind")
        fields = value.get("fields")
        if isinstance(kind, str) and isinstance(fields, dict):
            projected = _fields_for_model(fields, kind)
            return value if projected is fields else {**value, "fields": projected}
        return _fields_for_model(value, _string(value.get("kind")))
    if isinstance(value, list):
        return _map_list(value, _value_for_model)
    return value


@dataclass(frozen=True, slots=True)
class MapNodeColumnSource:
    layout: bytes
    ordinal: int
    visited: bool

    def key(self) -> bytes:
        return b"\x00map-node\x00" + self.layout + pack("<I?", self.ordinal, self.visited)


@dataclass(frozen=True, slots=True)
class EntityColumnSource:
    block: PublicColumnBlock
    content: bytes

    def key(self) -> bytes:
        return self.content


@dataclass(frozen=True, slots=True)
class EntityRecord:
    """A published record whose fields and nested values are read-only."""

    kind: str
    fields: JSONObject
    column_source: MapNodeColumnSource | EntityColumnSource | None = field(default=None, compare=False, repr=False)

    @property
    def model_content(self) -> EntityRecord:
        fields = _fields_for_model(self.fields, self.kind)
        return self if fields is self.fields else replace(self, fields=fields)

    @property
    def primary_definition_id(self) -> str | None:
        definition = _string(public_value(self.fields.get("definition")))
        if definition is not None:
            return definition
        if self.kind in ("card", "card_group"):
            return _string(public_value(_member(self.fields.get("description"), "definition")))
        if self.kind == "player":
            return _string(public_value(self.fields.get("character")))
        if self.kind == "scene" and self.fields.get("type") == "event":
            return _string(public_value(self.fields.get("event")))
        if self.kind == "map_node":
            return (_string(public_value(self.fields.get("encounter")))
                    or _string(public_value(self.fields.get("ancient_icon_id"))))
        return None


@dataclass(frozen=True, order=True, slots=True)
class EntityAddress:
    collection: str
    index: int


@dataclass(frozen=True, slots=True)
class SceneEntity:
    address: EntityAddress
    record: EntityRecord
    owner: EntityAddress | None = None
    native_reference: str | None = None
    card_group_identity: bytes | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True, slots=True)
class SceneRelation:
    source: int
    target: int
    kind: int


@dataclass(frozen=True, slots=True, init=False)
class TokenComponent:
    record: EntityRecord
    role: str | None
    scene_row: bool = field(compare=False, repr=False)

    def __init__(self, record: EntityRecord, role: str | None = None, *, scene_row: bool = False) -> None:
        object.__setattr__(self, "record", record.model_content)
        object.__setattr__(self, "role", role)
        object.__setattr__(self, "scene_row", scene_row)

    def scene_key(self) -> bytes:
        if (source := self.record.column_source) is not None:
            return source.key()
        return _token_content_key([(self.record.kind, None, self.record.fields)])


def _token_content_key(parts: list[tuple[str, str | None, JSONObject]]) -> bytes:
    encoded = json.dumps(parts, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return sha256(encoded.encode()).digest()


@dataclass(frozen=True, slots=True, init=False)
class ModelToken:
    components: tuple[TokenComponent, ...]

    def __init__(
        self, record: EntityRecord | None = None, *, components: tuple[TokenComponent, ...] = (),
    ) -> None:
        if record is not None and components:
            raise ValueError("Provide a model token record or components")
        object.__setattr__(self, "components", (TokenComponent(record),) if record is not None else components)

    def content_key(self) -> bytes:
        """Key the same projected records that field preparation consumes."""
        return _token_content_key([(part.record.kind, part.role, part.record.fields) for part in self.components])


@dataclass(frozen=True, slots=True)
class KeyedSceneTokens:
    """Ordered entity keys and projections for materializing missing scene rows."""

    tokens: tuple[EntityRecord | ModelToken, ...]
    keys: tuple[bytes, ...]


@dataclass(frozen=True, slots=True, weakref_slot=True)
class SceneRecords:
    entities: tuple[SceneEntity, ...]
    scene_type: str
    map_layout: JSONValue
    attention_relations: tuple[SceneRelation, ...]
    known_collections: frozenset[str]
    _bindings: dict[str, EntityAddress] = field(repr=False)
    _positions: dict[EntityAddress, int] = field(repr=False)
    public_columns: tuple[PublicColumnBlock, ...] = field(default=(), compare=False, repr=False)

    @classmethod
    def from_observation(
        cls, observation: JSONObject, *, map_columns: tuple[bytes, frozenset[int]] | None = None,
    ) -> SceneRecords:
        """Index a projected, read-only observation with resolved shared assets."""
        player = _object(observation.get("player"), "the canonical player record")
        scene = _object(observation.get("scene"), "the canonical scene record")
        return cls.from_sections(player, scene, observation.get("card_refs"), observation.get("inspections"),
                                 map_columns=map_columns)

    @classmethod
    def from_sections(
        cls, player: JSONObject, scene: JSONObject, card_refs: JSONValue, inspections: JSONValue,
        *, map_columns: tuple[bytes, frozenset[int]] | None = None,
    ) -> SceneRecords:
        """Index the model sections without constructing a public observation envelope."""
        scene_type = _string(scene.get("type"))
        if scene_type is None:
            raise ModelInputError("Missing scene type")
        layout = SceneRecordBuilder()
        layout.scene_header(scene)
        layout.player(player)
        layout.battle(scene.get("battle"))
        layout.add_map(scene.get("map"), columns=map_columns)
        layout.scene_rows(scene_type, scene, card_refs)
        layout.append_rows("inspections", "inspection", inspections)
        return layout.finish(scene_type, scene.get("map"), scene.get("slots"))

    def entity(self, referenced_by: str) -> SceneEntity:
        return self.entities[self._reference_position(referenced_by)]

    def _reference_position(self, referenced_by: str) -> int:
        address = self._bindings.get(referenced_by)
        position = self._positions.get(address) if address is not None else None
        if position is None:
            raise ModelInputError(f"Unresolved scene reference {referenced_by!r}")
        return position

    def entity_at(self, address: EntityAddress) -> SceneEntity | None:
        position = self.position(address)
        return self.entities[position] if position is not None else None

    def position(self, address: EntityAddress) -> int | None:
        return self._positions.get(address)

    def feature(self, entity: SceneEntity) -> ModelToken:
        return ModelToken(entity.record)

    def keyed_features(self) -> Iterator[tuple[bytes, EntityRecord | ModelToken]]:
        for entity in self.entities:
            if (source := entity.record.column_source) is not None:
                yield source.key(), entity.record
            else:
                token = self.feature(entity)
                yield token.components[0].scene_key(), token

    @property
    def tokens(self) -> tuple[ModelToken, ...]:
        return tuple(self.feature(entity) for entity in self.entities)

    def targeted_previews(self, source: EntityAddress, target: EntityAddress) -> tuple[JSONValue, ...]:
        entity = self.entity_at(source)
        previews = public_value(_member(entity.record.fields.get("description"), "previews")) if entity else None
        if not isinstance(previews, list):
            return ()
        result: list[JSONValue] = []
        for preview in previews:
            location = _member(_member(preview, "target"), "location")
            if (_member(preview, "scope") == "targeted_preview"
                    and _member(location, "collection") == target.collection
                    and _integer(_member(location, "index")) == target.index):
                result.append(preview)
        return tuple(result)


class SceneRecordBuilder:
    def __init__(
        self, inventory_columns: Mapping[str, ProjectedEntityColumns] | None = None, *,
        card_group_identities: Mapping[str, tuple[bytes, ...]] | None = None,
    ) -> None:
        self.rows: list[SceneEntity] = []
        self.bindings: dict[str, EntityAddress] = {}
        self.known: set[str] = set()
        self.card_memberships: dict[EntityAddress, str] = {}
        self.inventory_columns = inventory_columns if inventory_columns is not None else {}
        self.card_group_identities = card_group_identities if card_group_identities is not None else {}

    def scene_header(self, scene: JSONObject) -> None:
        self.singleton("scene", scene, (
            "battle", "map", "entries", "options", "relics", "cards", "alternatives", "bundles", "cells", "selection",
        ))

    def player(self, player: JSONObject) -> None:
        self.singleton("player", player, ("combat", "deck", "relics", "potions", "powers"))
        self.append_rows("player.powers", "power", player.get("powers"), EntityAddress("player", 0))
        self.append_rows("inventory.relics", "relic", player.get("relics"), columns=self.inventory_columns.get("relics"))
        self.potions(player)
        self.card_collection("deck", player.get("deck"))
        combat = public_value(player.get("combat"))
        if isinstance(combat, dict):
            self.singleton("combat", combat, ("hand", "play", "draw", "discard", "exhaust", "pets", "orbs"))
            self.append_rows("hand", "card", combat.get("hand"))
            self.append_rows("play", "card", combat.get("play"))
            for zone in ("draw", "discard", "exhaust"):
                self.card_collection(zone, combat.get(zone))
            self.creatures("pets", "pet", combat.get("pets"))
            self.append_rows("orbs", "orb", combat.get("orbs"), columns=self.inventory_columns.get("orbs"))

    def battle(self, source: JSONValue) -> None:
        battle = public_value(source)
        if isinstance(battle, dict):
            self.singleton("battle", battle, ("enemies", "retained_enemy_bodies"))
            self.creatures("enemies", "enemy", battle.get("enemies"))
            self.append_rows("fallen", "retained_enemy_body", battle.get("retained_enemy_bodies"))

    def scene_rows(self, scene_type: str, scene: JSONObject, card_refs: JSONValue) -> None:
        entry_kind = "reward" if scene_type == "rewards" else "scene_entry"
        self.append_rows("scene.entries", entry_kind, scene.get("entries"))
        for name, kind in (
            ("options", "event_option"), ("relics", "reward"), ("alternatives", "reward_alternative"),
            ("bundles", "bundle"), ("cells", "crystal_cell"),
        ):
            self.append_rows("scene." + name, kind, scene.get(name))
        self.card_aliases(card_refs)
        self.card_uses("scene.cards", scene.get("cards"))
        selection = scene.get("selection")
        if isinstance(selection, dict):
            self.singleton("selection", selection, ("candidates",))
            self.card_uses("selection.cards", selection.get("candidates"))

    def finish(self, scene_type: str, map_state: JSONValue, slots: JSONValue) -> SceneRecords:
        self.register_nested_cards()
        entities = self.resolve(slots if scene_type == "shop" else None)
        positions = {entity.address: index for index, entity in enumerate(entities)}
        relations: list[SceneRelation] = []
        for index, entity in enumerate(entities):
            if entity.owner is not None:
                owner = positions.get(entity.owner)
                if owner is None:
                    raise ModelInputError("Power owner did not resolve to a scene row")
                relations.extend((SceneRelation(index, owner, 1), SceneRelation(owner, index, 0)))
        map_layout = _resolved_public_value(_member(public_value(map_state), "layout"))
        return SceneRecords(entities, scene_type, map_layout, tuple(relations), frozenset(self.known), self.bindings, positions)

    def append(
        self, collection: str, index: int, kind: str, record: JSONObject, *,
        excluding: tuple[str, ...] = (), owner: EntityAddress | None = None,
        column_source: MapNodeColumnSource | EntityColumnSource | None = None,
        card_group_identity: bytes | None = None,
    ) -> None:
        address = EntityAddress(collection, index)
        reference = _string(record.get("key"))
        if reference is not None:
            if reference in self.bindings:
                raise ModelInputError(f"Duplicate scene reference {reference!r}")
            self.bindings[reference] = address
        fields = record
        if excluding:
            fields = {key: value for key, value in record.items() if key not in excluding}
            for name in excluding:
                child = record.get(name)
                if isinstance(child, dict) and "state" in child:
                    fields[name] = {"state": child["state"]}
        self.rows.append(SceneEntity(
            address, EntityRecord(kind, fields, column_source), owner, reference, card_group_identity,
        ))

    def singleton(self, collection: str, fields: JSONObject, excluding: tuple[str, ...] = ()) -> None:
        self.known.add(collection)
        self.append(collection, 0, collection, fields, excluding=excluding)

    def append_rows(
        self, collection: str, kind: str, source: JSONValue, owner: EntityAddress | None = None, *,
        columns: ProjectedEntityColumns | None = None,
    ) -> None:
        values = public_value(source)
        if not isinstance(values, list):
            return
        self.known.add(collection)
        for index, value in enumerate(values):
            record = _object(value, f"an object in {collection}[{index}]")
            if kind == "card" and "zone" not in record:
                record = {**record, "zone": collection}
            column_source = self.inventory_source(columns, index, kind, record) if columns is not None else None
            self.append(collection, index, kind, record, owner=owner, column_source=column_source)

    @staticmethod
    def inventory_source(
        columns: ProjectedEntityColumns, index: int, kind: str, record: JSONObject,
    ) -> EntityColumnSource:
        # Inventory fields have no scene links. Cache the ordinary model content key
        # so unchanged rows remain reusable when another row in the asset changes.
        location = index, kind
        key = columns.model_keys.get(location)
        if key is None:
            key = columns.model_keys.setdefault(location, _token_content_key([(kind, None, _fields_for_model(record, kind))]))
        return EntityColumnSource(columns.block, key)

    def creatures(self, collection: str, kind: str, source: JSONValue) -> None:
        values = public_value(source)
        if not isinstance(values, list):
            return
        self.known.add(collection)
        for index, value in enumerate(values):
            record = _object(value, f"a creature in {collection}[{index}]")
            self.append(collection, index, kind, record, excluding=("powers",))
            self.append_rows(f"{collection}.{index}.powers", "power", record.get("powers"),
                             EntityAddress(collection, index))

    def card_collection(self, zone: str, source: JSONValue) -> None:
        public = _resolved_public_value(source)
        if public is None:
            return
        collection = _object(public, f"a public card collection in {zone}")
        groups = collection.get("groups")
        if not isinstance(groups, list):
            raise ModelInputError(f"Missing public card groups in {zone}")
        self.known.add(zone)
        display = public_value(collection.get("display_order"))
        sequence = public_value(collection.get("sequence"))
        display_positions: dict[int, list[JSONValue]] | None = None
        if display is not None:
            if not isinstance(display, list):
                raise ModelInputError(f"Invalid display order in {zone}")
            display_positions = _order_positions(list(enumerate(display)), len(groups), zone)
        sequence_positions: dict[int, list[JSONValue]] | None = None
        if sequence is not None:
            rows: list[tuple[int, JSONValue]] = []
            sequence_kind = _member(sequence, "kind")
            if sequence_kind == "complete" and isinstance(values := _member(sequence, "groups"), list):
                rows = list(enumerate(values))
            elif sequence_kind == "sparse" and isinstance(positions := _member(sequence, "positions"), list):
                for value in positions:
                    if not isinstance(value, dict) or "group" not in value:
                        raise ModelInputError(f"Invalid disclosed sequence position in {zone}")
                    position = _integer(value.get("position"))
                    if position is None or position < 0:
                        raise ModelInputError(f"Invalid disclosed sequence position in {zone}")
                    rows.append((position, value["group"]))
                rows.sort(key=lambda row: row[0])
            else:
                raise ModelInputError(f"Invalid disclosed sequence in {zone}")
            sequence_positions = _order_positions(rows, len(groups), zone)
        summary: JSONObject = {}
        for key in ("display_order", "sequence"):
            value = collection.get(key)
            if isinstance(value, dict) and "state" in value:
                summary[key] = value["state"]
        if isinstance(sequence, dict) and "kind" in sequence:
            summary["sequence_kind"] = sequence["kind"]
        self.singleton(zone + ".order", summary)
        identities = self.card_group_identities.get(zone)
        for index, value in enumerate(groups):
            fields = {**_object(value, f"a card group in {zone}[{index}]"), "zone": zone}
            if display_positions is not None:
                fields["display_positions"] = display_positions.get(index, [])
            if sequence_positions is not None:
                fields["sequence_positions"] = sequence_positions.get(index, [])
            self.append(zone, index, "card_group", fields,
                        card_group_identity=identities[index] if identities is not None else None)

    def card_uses(self, collection: str, source: JSONValue) -> None:
        values = public_value(source)
        if not isinstance(values, list):
            return
        self.known.add(collection)
        for index, value in enumerate(values):
            match _member(value, "kind"):
                case "inline":
                    card = _object(_member(value, "card"), f"an inline card record in {collection}")
                    self.append(collection, index, "card", card)
                case "reference":
                    key = _string(_member(value, "key"))
                    if key is None:
                        raise ModelInputError(f"Missing card reference in {collection}")
                    self.append(collection, index, "card", {})
                    self.card_memberships[EntityAddress(collection, index)] = key
                case _:
                    raise ModelInputError(f"Invalid card use in {collection}")

    def card_aliases(self, source: JSONValue) -> None:
        if not isinstance(source, list):
            return
        groups = {row.address: row for row in self.rows if row.record.kind == "card_group"}
        for index, value in enumerate(source):
            fields = dict(_object(value, "a public card reference"))
            zone, group = _string(fields.get("zone")), _integer(fields.get("group"))
            entity = groups.get(EntityAddress(zone, group)) if zone is not None and group is not None else None
            if _string(fields.get("key")) is None or entity is None:
                raise ModelInputError("Card reference has no declared public group")
            for name in ("description", "views"):
                if name in entity.record.fields:
                    fields[name] = entity.record.fields[name]
                else:
                    fields.pop(name, None)
            self.append("card_refs", index, "card", fields)

    def register_nested_cards(self) -> None:
        nested: list[JSONObject] = []

        def collect(value: JSONValue) -> None:
            if isinstance(value, list):
                for item in value:
                    collect(item)
            elif isinstance(value, dict):
                if value.get("kind") == "inline" and isinstance(card := value.get("card"), dict):
                    nested.append(card)
                for key in sorted(value):
                    collect(value[key])

        for row in self.rows:
            if not isinstance(row.record.column_source, MapNodeColumnSource):
                collect(row.record.fields)
        for index, card in enumerate(nested):
            self.append("scene.inline_cards", index, "card", card)

    def resolve(self, shop_slots: JSONValue) -> tuple[SceneEntity, ...]:
        resolver = _ReferenceResolver({row.address: row for row in self.rows}, self.bindings)
        shelf_positions = resolver.shelf_positions(shop_slots)
        result: list[SceneEntity] = []
        for row in self.rows:
            if isinstance(row.record.column_source, MapNodeColumnSource):
                # Canonical typed map nodes contain only layout facts and their visit flag.
                result.append(row)
                continue
            key = self.card_memberships.get(row.address)
            if key is not None:
                card = resolver.target(key, "card")
                fields = {
                    **resolver.fields(card.record.fields), "card_reference": resolver.location(card),
                }
            else:
                fields = resolver.fields(row.record.fields)
            if row.address in shelf_positions:
                fields = {**fields, "shelf_position": shelf_positions[row.address]}
            if fields is not row.record.fields:
                row = replace(row, record=replace(row.record, fields=fields), card_group_identity=None)
            result.append(row)
        return tuple(result)

    def add_map(self, source: JSONValue, *, columns: tuple[bytes, frozenset[int]] | None = None) -> None:
        public = public_value(source)
        if not isinstance(public, dict):
            return
        self.singleton("map", public, ("layout", "visited"))
        nodes = _member(_resolved_public_value(public.get("layout")), "nodes")
        if not isinstance(nodes, list):
            raise ModelInputError("Expected a public map layout")
        self.known.add("map.nodes")
        visits = public_value(public.get("visited"))
        for index, value in enumerate(nodes):
            node = dict(_object(value, "a positioned map node"))
            if "position" not in node:
                raise ModelInputError("Expected a positioned map node")
            column_source = None
            if columns is not None:
                layout, visited = columns
                column_source = MapNodeColumnSource(layout, index, index in visited)
                node["visited"] = known(column_source.visited)
            elif isinstance(visits, list):
                node["visited"] = known(node["position"] in visits)
            elif "visited" in public:
                node["visited"] = public["visited"]
            self.append("map.nodes", index, "map_node", node, column_source=column_source)

    def potions(self, player: JSONObject) -> None:
        potions = public_value(player.get("potions"))
        if not isinstance(potions, list):
            return
        occupied: set[int] = set()
        capacity = _integer(public_value(player.get("max_potion_count")))
        verified_slots = capacity is not None and capacity >= 0
        columns = self.inventory_columns.get("potions")
        for index, value in enumerate(potions):
            record = _object(value, "a potion record")
            position = _integer(public_value(record.get("position")))
            if position is not None and capacity is not None and 0 <= position < capacity and position not in occupied:
                occupied.add(position)
                collection, address, kind = "inventory.potion_slots", position, "potion_slot"
            else:
                verified_slots = False
                collection, address, kind = "inventory.potions", index, "potion"
            column_source = self.inventory_source(columns, index, kind, record) if columns is not None else None
            self.append(collection, address, kind, record, column_source=column_source)
        if capacity is not None and verified_slots:
            self.known.add("inventory.potion_slots")
            for index in range(capacity):
                if index not in occupied:
                    self.append("inventory.potion_slots", index, "potion_slot", {
                        "position": known(index), "definition": known(None),
                    })


def _order_positions(order: list[tuple[int, JSONValue]], group_count: int, zone: str) -> dict[int, list[JSONValue]]:
    groups: dict[int, list[JSONValue]] = {}
    visited: set[int] = set()
    for position, value in order:
        group = _integer(value)
        if group is None or not 0 <= group < group_count or position in visited:
            raise ModelInputError(f"Unexpected position or group reference in {zone} order")
        visited.add(position)
        groups.setdefault(group, []).append(position)
    return groups


@dataclass(slots=True)
class _ReferenceResolver:
    entities: dict[EntityAddress, SceneEntity]
    bindings: dict[str, EntityAddress]

    def target(self, value: JSONValue, kind: str) -> SceneEntity:
        if not isinstance(value, str) or not value:
            raise ModelInputError("Expected a scene object reference")
        address = self.bindings.get(value)
        entity = self.entities.get(address) if address is not None else None
        if entity is None:
            raise ModelInputError(f"Unresolved scene reference {value!r}")
        matches = (kind == "object"
                   or kind == entity.record.kind
                   or kind == "creature" and entity.record.kind in ("enemy", "pet")
                   or kind == "shop_entry" and entity.address.collection == "scene.entries")
        if not matches:
            raise ModelInputError(f"Scene reference {value!r} does not name a {kind}")
        return entity

    def shelf_positions(self, slots: JSONValue) -> dict[EntityAddress, JSONObject]:
        result: dict[EntityAddress, JSONObject] = {}
        if not isinstance(slots, dict):
            return result
        for shelf, availability in slots.items():
            rows = public_value(availability)
            if not isinstance(rows, list):
                continue
            for slot in rows:
                if not isinstance(slot, dict) or "entry" not in slot:
                    continue
                address = self.target(slot["entry"], "shop_entry").address
                ordinal = _integer(slot.get("ordinal"))
                if ordinal is None or ordinal < 0 or address in result:
                    raise ModelInputError("Invalid or duplicate shop shelf position")
                result[address] = {"shelf": shelf, "ordinal": ordinal}
        return result

    @staticmethod
    def location(entity: SceneEntity) -> JSONObject:
        fields = entity.record.fields
        location: JSONObject = {
            "collection": entity.address.collection, "index": entity.address.index, "entity_type": entity.record.kind,
        }
        if "slot" in fields:
            location["slot"] = fields["slot"]
        if entity.record.kind == "card":
            if "display_position" in fields:
                location["display_position"] = fields["display_position"]
            elif isinstance(description := fields.get("description"), dict) and "position" in description:
                location["display_position"] = description["position"]
            if "sequence_position" in fields:
                location["sequence_position"] = fields["sequence_position"]
        if "definition" in fields:
            definition = fields["definition"]
        elif isinstance(description := fields.get("description"), dict) and "definition" in description:
            definition = description["definition"]
        else:
            definition = _member(_member(_member(fields.get("card"), "card"), "description"), "definition")
        state = _member(definition, "state")
        if isinstance(state, str):
            public_definition: JSONObject = {"state": state}
            if state == "known" and isinstance(definition, dict) and "value" in definition:
                value = definition["value"]
                if value is None or isinstance(value, str):
                    public_definition["value"] = value
            location["definition"] = public_definition
        elif isinstance(definition, str):
            location["definition"] = definition
        return location

    def fields(self, record: JSONObject) -> JSONObject:
        kind = record.get("kind")
        result = record
        for name, child in record.items():
            if name in _METADATA_FIELDS:
                if result is record:
                    result = record.copy()
                del result[name]
                continue
            if name == "card_argument":
                argument = _object(child, "a public card argument")
                if "candidates" in argument:
                    body = {key: value for key, value in argument.items() if key != "candidates"}
                    updated = {**self.fields(body), "candidates": self.card_references(argument["candidates"])}
                else:
                    updated = self.fields(argument)
            elif name == "sly_gold_candidates":
                updated = self.card_references(child)
            elif name == "card" and isinstance(child, str):
                updated = self.location(self.target(child, "card"))
            elif name == "entry" and isinstance(child, str):
                updated = self.location(self.target(child, "shop_entry"))
            elif name == "enemy" and kind == "intent":
                updated = self.location(self.target(child, "enemy"))
            else:
                updated = self.value(child)
            if updated is not child:
                if result is record:
                    result = record.copy()
                result[name] = updated
        if kind == "reference" and "id" in record:
            raise ModelInputError("Scene input still contains an unresolved shared reference")
        subject: SceneEntity | None = None
        if kind in ("reference", "creature", "object"):
            target_kind = "card" if kind == "reference" else kind
            subject = self.target(record.get("key"), target_kind)
        elif kind == "inline" and "card" in record:
            subject = self.target(_member(record["card"], "key"), "card")
        elif kind == "player" and len(record) == 1:
            subject = self.entities.get(EntityAddress("player", 0))
        if subject is not None:
            if result is record:
                result = record.copy()
            result["location"] = self.location(subject)
        return result

    def card_references(self, value: JSONValue) -> JSONValue:
        state = _member(value, "state")
        if isinstance(state, str):
            if state == "known" and isinstance(value, dict) and "value" in value:
                return known(self.card_references(value["value"]))
            return {"state": state}
        if value is None:
            return None
        if not isinstance(value, list):
            raise ModelInputError("Expected a list of public card references")
        return [self.location(self.target(reference, "card")) for reference in value]

    def value(self, value: JSONValue) -> JSONValue:
        if isinstance(value, dict):
            return self.fields(value)
        if isinstance(value, list):
            return _map_list(value, self.value)
        return value


_ACTION_ROLES = (
    "source", "target", "reward", "shop_entry", "choice_item", "selected_card",
    "argument_card", "map_position", "crystal_cell",
)


@dataclass(frozen=True, slots=True)
class ActionSceneRelation:
    action_position: int
    scene_position: int
    role: int


@dataclass(frozen=True, slots=True)
class ModelActionToken:
    token: ModelToken
    scene_position: int | None
    reference_role: int | None = None


def _action_fields(token: ActionToken) -> JSONObject:
    fields = token.json
    fields.pop("key", None)
    return fields


def _action_reference(token: ActionToken, scene: SceneRecords) -> tuple[int | None, str | None]:
    if token.kind == "object":
        if token.key is None:
            raise ModelInputError("An object action requires a scene reference")
        return scene._reference_position(token.key), token.role
    if token.kind == "map_position":
        for index, row in enumerate(scene.entities):
            if (row.address.collection == "map.nodes"
                and _integer(_member(row.record.fields.get("position"), "row")) == token.row
                and _integer(_member(row.record.fields.get("position"), "col")) == token.col):
                return index, token.kind
        raise ModelInputError(f"Unresolved map node ({token.row}, {token.col})")
    if token.kind == "crystal_cell":
        for index, row in enumerate(scene.entities):
            if (row.address.collection == "scene.cells"
                and _integer(row.record.fields.get("x")) == token.x
                and _integer(row.record.fields.get("y")) == token.y):
                return index, token.kind
        raise ModelInputError(f"Unresolved crystal cell ({token.x}, {token.y})")
    return None, None


def action_feature(token: ActionToken, scene: SceneRecords, ordinal: int | None = None) -> ModelActionToken:
    fields = _action_fields(token)
    if ordinal is not None:
        fields["selection_ordinal"] = ordinal
    action = TokenComponent(EntityRecord("action_token", fields))
    position, role = _action_reference(token, scene)
    if position is None:
        return ModelActionToken(ModelToken(components=(action,)), None)
    components = (action, TokenComponent(scene.entities[position].record, role, scene_row=True))
    role_index = _ACTION_ROLES.index(role) if role in _ACTION_ROLES else None
    return ModelActionToken(ModelToken(components=components), position, role_index)


def complete_action_features(
    sequence: Sequence[ActionToken], scene: SceneRecords, *, ordered: bool,
) -> tuple[ModelActionToken, ...]:
    selected = 0
    features: list[ModelActionToken] = []
    for token in sequence:
        ordinal = None
        if token.kind == "object" and token.role in ("selected_card", "argument_card"):
            ordinal = selected if ordered else None
            selected += 1
        features.append(action_feature(token, scene, ordinal))
    return tuple(features)


def action_attention_relations(tokens: tuple[ModelActionToken, ...]) -> tuple[ActionSceneRelation, ...]:
    return tuple(
        ActionSceneRelation(index, token.scene_position, token.reference_role)
        for index, token in enumerate(tokens)
        if token.scene_position is not None and token.reference_role is not None
    )


# Fixed names and closed domains from the scene/action schema and its model projection.
_FIELD_NAMES = frozenset("""
act act_definition affliction after after_selected alive allow_repeated alternatives amount ancient_icon_id
ascension attack_summary battle before big_gold binding_kind block boss bundles can_play cancelable
candidate_display_order candidates canonical_parameters card card_argument card_refs card_type cards cells
certainty character children col combat complete confirmation content control cost count counter current
damage deck definition description description_key description_parameters discard display_order display_position
display_text divinations_remaining draw emphasis enabled enchantment encounter enemies enemy energy entries
entry event event_id event_page evoke exhaust exhaust_on_next_play face floor from_event gold grid_height
grid_width group groups hand held_card_faces hits hp hp_display icon icon_variant id index inspections instance
instance_base instruction intends_attack intents item key keywords kind label language layout lethal_cues
lethal_warning loc_key loc_table map max_energy max_hp max_potion_count maximum melted minimum native_name
native_type nodes notes numeric_labels on_sale option_identity option_kind options orb_slots orbs order ordinal
original_ref owner page page_key parameters passive per_hit pets phase pile_counts pile_inspection play player
player_turn position positions potions power_type powers previews price producer quest_markers rarity relics
resource result retain_this_turn retained_enemy_bodies room_type round row scene scope selection sequence
sequence_position shop_entry shop_relic slot slots sly_gold_candidates sly_this_turn source speaker stack_count
stack_type stage star_cost stars state status status_card_count stocked subject subjects submission
submission_order_normalization target target_highlights target_type text tips title top_bar_bosses total_damage
total_floor transform_previews transform_source type ui upgrade usage used value value_kind variant views
visibility visible_queue visited wax x y zone

destination legal operation option reward rules selected tool

accepted_tag_vocabulary accepted_tags action actions argument_base assets audit_text automatic behavior
binding_rule boolean bosses_by_act boundary_cases calculated_base canonical_source card_ref_scope case
catalog_id categories code continuity coverage_kind decision definitions detail disclosures emitter_paths end
energy_cost evidence field floors_by_act game_build generic_dynamic_types group_slot history initial
inventory_values_source key_rule length locale log_probability name_sources native native_dynamic_types
native_kind native_source native_tags next
number observation observed outcome_source parameter_sources_id path pending plan_id policy_id pool_ids
power_values_source producer_id producers progress publication_id reason receipt references request_id resolution revision rule
run_id run_ids schema scopes score sha256 sources start_id substantive symbols transitions type_inventory
type_rule unprovided_fields unresolved value_rules values

add at battle_round battle_state change combat_state counts edit from insert remove update

card_reference collection display_positions entity_kind entity_type fields location power_count role
selection_ordinal sequence_kind sequence_positions shelf shelf_position symbol
""".split())

_RECORD_KINDS = frozenset("""
scene player combat battle map map_node selection
card card_group deck.order draw.order discard.order exhaust.order
power relic potion potion_slot orb pet enemy retained_enemy_body
scene_entry event_option reward reward_alternative bundle crystal_cell inspection
action_token role difference_symbol difference.add difference.remove difference.replace
difference.replace_collection difference.collection_member
""".split())

_CLOSED_VALUES = frozenset("""
known unknown not_applicable not_provided unavailable inline reference integer decimal

Boss Elite Event Map Monster RestSite Shop Treasure Unassigned Unknown Ancient
Attack Curse None Power Quest Skill Status Basic Common Uncommon Rare Token Starter
AllAllies AllEnemies AnyAlly AnyEnemy AnyPlayer Osty RandomEnemy Self TargetedNoCreature
Exhaust Ethereal Innate Unplayable Retain Sly Eternal Strike Defend Minion OstyAttack Shiv
Buff Debuff Escape Heal Hidden Summon Sleep Stun StatusCard CardDebuff DeathBlow
Active Disabled Normal Counter Single CombatOnly AnyTime Automatic
CLONE COOK DIG HATCH HEAL KINDLE LIFT MEND SMITH Skip REROLL SACRIFICE
EndSelectionAndDoNotCompleteReward EndSelectionAndCompleteReward DoNothing
EVENT.NEOW EVENT.DARV EVENT.NONUPEIPE EVENT.OROBAS EVENT.PAEL EVENT.TANX EVENT.TEZCATARA EVENT.VAKUU

audit_text boolean number canonical instance instance_base untargeted_preview targeted_preview
fixed x none unplayable normal multi_creature_targeting
plain highlight positive negative disabled text icon
hidden infinite_with_numbers infinite_without_numbers poison doom passive passive_and_evoke
available blocked deck draw discard exhaust hand play offer complete sparse
gold card relic potion orb power curse empty creature object resolving ended
card_group map_node top_bar_boss intent resource control hp block energy stars potion_slots orb_slots
active combat shop event rest treasure rewards card_reward card_select bundle_select map crystal terminal
player enemy victory defeat exit rest_option removal_service special_card card_removal
standard uncommon rare unopened revealed locked undiscovered visible
big small room submit cancel ordered unordered open_selection native unverified grid enchanted_card
selected_cards native_deck_enchant_v1 definition_ordinal_v1 RELIC.ASTROLABE
detail help notice confirmation availability tooltip shop_relic_preview intent_hover orb_hover
event_option_focus potion_holder_hover potion_reward_hover potion_shop_hover current base upgrade
enchantment transform exact_preview illustration canonical_preview dialogue
RELIC.WHISPERING_EARRING RELIC.PANDORAS_BOX WHISPERING_EARRING.approval WHISPERING_EARRING.warning
relics en zh merchant_purchase_failure FailureForbidden FailureSpace card_result card_result_batch

operation use buy choose travel divine leave end_turn open_chest take_reward skip_reward divine_small divine_big
finite pending_cards purchase_cards option_cards
implicit_target list_end map_position divination_tool crystal_cell leave_scope
source target reward shop_entry choice_item selected_card argument_card before after owner

fallen pets orbs scene.entries scene.options scene.relics scene.alternatives scene.bundles scene.cells
scene.cards scene.inline_cards selection.cards card_refs inspections map.nodes
player.powers enemies.powers pets.powers inventory.relics inventory.potion_slots inventory.potions

24724944 scene-action-v2 combat_decision_v1 actions observation advanced rejected interrupted
engine_failure invalid_observation unsupported_decision result_unconfirmed illegal_action stale_decision
request_id_conflict run_ended_victory run_ended_defeat player_death_completed abandoned cut
resolved partial unresolved other autospire-native-parameter-sources-v1 dynamic_var_name
current_visible_locstring_key dynamic_var localization_value producer_type_name
native_inventory_tooltip_v1 native_power_tooltip_v1 native_power_tooltip_v2 map_layout public_face
scene-action-live-run-v1 remaining-progress-v1 victory-binary-v1 scene-action-change-v1 set edit
""".split())

_DEFINITION_FIELDS = frozenset("""
definition character act_definition encounter top_bar_bosses event event_id ancient_icon_id transform_source
references pool_ids
""".split())


@dataclass(frozen=True, order=True, slots=True)
class FieldAddress:
    kind: str
    path: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class EntityVocabulary:
    definition_catalog_id: str | None
    fields: dict[FieldAddress, int]
    categories: dict[str, int]
    definitions: dict[str, int]
    mechanism_tag_names: tuple[str, ...]
    tag_ids_by_definition: dict[str, tuple[int, ...]]

    @classmethod
    def from_catalog(cls, catalog: JSONObject, catalog_id: str) -> EntityVocabulary:
        categories: set[str] = set()
        definitions: set[str] = set()
        tag_names = tuple(sorted(set(_strings(catalog.get("accepted_tag_vocabulary", []), "a tag vocabulary"))))
        tag_ids = {name: index for index, name in enumerate(tag_names, 1)}
        tag_associations: dict[str, tuple[int, ...]] = {}
        category_rows = catalog.get("categories", [])
        if not isinstance(category_rows, list):
            raise ModelInputError("Expected verified catalog categories")
        for value in category_rows:
            categories.update(_strings(_member(value, "values"), "a catalog category"))
        definition_rows = catalog.get("definitions", [])
        if not isinstance(definition_rows, list):
            raise ModelInputError("Expected verified catalog definitions")
        for definition in definition_rows:
            identifier = _string(_member(definition, "id"))
            if identifier is None:
                raise ModelInputError("Expected a verified catalog definition ID")
            definitions.add(identifier)
            tags = _member(definition, "accepted_tags")
            if _member(tags, "state") == "known":
                names = _strings(_member(tags, "value"), "a definition tag list")
                tag_associations[identifier] = tuple(sorted({tag_ids[tag] for tag in names if tag in tag_ids}))

        fields = {FieldAddress("", (name,)) for name in _FIELD_NAMES | {"[]"}}
        fields.update(FieldAddress(kind, ()) for kind in _RECORD_KINDS)
        categories.update(_CLOSED_VALUES)
        categories.update(_RECORD_KINDS)
        categories.update(("DELETE", "IDLE", "close_combat"))
        words = {"text:" + value for value in categories}
        words.update(_RESERVED_CATEGORIES)
        return cls(
            catalog_id, {key: index for index, key in enumerate(sorted(fields), 1)},
            {key: index for index, key in enumerate(sorted(words), 1)},
            {key: index for index, key in enumerate(sorted(definitions), 1)}, tag_names, tag_associations,
        )

    @classmethod
    def from_json(cls, value: JSONObject) -> EntityVocabulary:
        addresses: list[FieldAddress] = []
        fields = value.get("fields")
        if not isinstance(fields, list):
            raise ModelInputError("Expected ordered vocabulary fields")
        for raw in fields:
            record = _object(raw, "a vocabulary field")
            kind = _string(record.get("kind"))
            if kind is None:
                raise ModelInputError("Expected a vocabulary field kind")
            addresses.append(FieldAddress(kind, _strings(record.get("path"), "a vocabulary field path")))
        categories = _strings(value.get("categories"), "ordered vocabulary categories")
        definitions = _strings(value.get("definitions"), "ordered vocabulary definitions")
        tags = _strings(value.get("mechanismTagNames"), "ordered vocabulary tags")
        if any(len(entries) != len(set(entries)) for entries in (addresses, categories, definitions, tags)):
            raise ModelInputError("Vocabulary entries must be unique")
        associations: dict[str, tuple[int, ...]] = {}
        for definition, positions in _object(value.get("tagIDsByDefinition"), "tag associations").items():
            if definition not in definitions or not isinstance(positions, list):
                raise ModelInputError("Invalid vocabulary tag association")
            indices: list[int] = []
            for position in positions:
                index = _integer(position)
                if index is None or not 0 < index <= len(tags) or (indices and index <= indices[-1]):
                    raise ModelInputError("Invalid vocabulary tag index")
                indices.append(index)
            associations[definition] = tuple(indices)
        catalog_id = _string(value.get("definitionCatalogID"))
        if value.get("definitionCatalogID") is not None and catalog_id is None:
            raise ModelInputError("Invalid vocabulary definition catalog ID")
        return cls(
            catalog_id, {key: index for index, key in enumerate(addresses, 1)},
            {key: index for index, key in enumerate(categories, 1)},
            {key: index for index, key in enumerate(definitions, 1)}, tags, associations,
        )

    def to_json(self) -> JSONObject:
        result: JSONObject = {
            "fields": [
                {"kind": key.kind, "path": list(key.path)}
                for key in sorted(self.fields, key=self.fields.__getitem__)
            ],
            "categories": sorted(self.categories, key=self.categories.__getitem__),
            "definitions": sorted(self.definitions, key=self.definitions.__getitem__),
            "mechanismTagNames": list(self.mechanism_tag_names),
            "tagIDsByDefinition": {key: list(values) for key, values in self.tag_ids_by_definition.items()},
        }
        if self.definition_catalog_id is not None:
            result["definitionCatalogID"] = self.definition_catalog_id
        return result


_RESERVED_CATEGORIES = {
    "null", "true", "false", "array", "record", "number:integer", "number:decimal",
    "state:unknown", "state:not_provided", "state:not_applicable",
    *("text:" + symbol for symbol in (
        "operation", "use", "buy", "choose", "travel", "divine", "discard", "leave", "end_turn",
        "open_chest", "take_reward", "skip_reward", "implicit_target", "list_end", "cancel",
        "divination_tool", "small", "big", "leave_scope", "room", "rewards",
        "map_position", "crystal_cell", "object", *_ACTION_ROLES[:7],
        "DELETE", "IDLE", "close_combat",
    )),
    *("role:" + role for role in (*_ACTION_ROLES, "before", "after", "owner")),
}


# Float scalars and categorical IDs use independent columns. A masked zero and
# a present zero must remain distinct, including when projecting repeated rows.
FIELD_NAMES = (
    "field", "record_kind", "enclosing_field", "element_position",
    "category", "definition", "role", "value",
)
_NUMERIC_COLUMNS = frozenset({3, 7})
_ROLE_COLUMN = FIELD_NAMES.index("role")
_NUMERIC_BOUND = float(np.finfo(np.float32).max)
_FIELD_STATE_MARKERS = ("unknown", "not_provided", "not_applicable")
type _Column = NDArray[np.int32] | NDArray[np.float32]
type _Scalar = None | int | float


def _array_index(key: str) -> int | None:
    digits = key[1:] if key.startswith(("+", "-")) else key
    return int(key) if digits.isascii() and digits.isdecimal() else None


def _definition_field(name: str | None) -> int:
    if name in _DEFINITION_FIELDS:
        return 2
    if name == "source":
        return 1
    return 0


def _exact_number(value: JSONObject) -> int | float | None:
    kind = value.get("kind")
    if len(value) != 2 or "kind" not in value or "value" not in value:
        return None
    number = value["value"]
    if kind == "integer":
        integer = _integer(number)
        if integer is not None and -(2**63) <= integer < 2**63:
            return integer
    if kind == "decimal" and isinstance(number, str):
        try:
            numeric = float(number)
        except ValueError:
            return None
        if isfinite(numeric):
            return numeric
    return None


@dataclass(slots=True)
class _ExactFieldPath:
    field_id: int | None = None
    children: dict[str, _ExactFieldPath] = field(default_factory=dict)


@dataclass(frozen=True, slots=True, eq=False)
class _FieldCursor:
    exact: _ExactFieldPath | None
    field_id: int
    enclosing_field: int | None = None
    element_position: float | None = None
    last_name_id: int | None = None
    definition_style: int = 0


class _VocabularyPaths:
    def __init__(self, fields: dict[FieldAddress, int]) -> None:
        self.names = {
            address.path[0]: index for address, index in fields.items()
            if not address.kind and len(address.path) == 1
        }
        self.array_field = self.names.get("[]", 0)
        roots: dict[str, _ExactFieldPath] = {}
        for address, field_id in fields.items():
            node = roots.get(address.kind)
            if node is None:
                roots[address.kind] = node = _ExactFieldPath()
            for key in address.path:
                child = node.children.get(key)
                if child is None:
                    node.children[key] = child = _ExactFieldPath()
                node = child
            node.field_id = field_id
        self.roots = {kind: _FieldCursor(node, node.field_id or 0) for kind, node in roots.items()}
        self.unknown_root = _FieldCursor(None, 0)
        # Unknown keys and array lengths are data-dependent. Keep resolved paths bounded.
        self.child = lru_cache(maxsize=8192)(self._child)

    def root(self, kind: str) -> _FieldCursor:
        return self.roots.get(kind, self.unknown_root)

    def _child(self, parent: _FieldCursor, key: str | int) -> _FieldCursor:
        name = str(key) if isinstance(key, int) else key
        index = key if isinstance(key, int) else _array_index(key)
        exact = parent.exact.children.get(name) if parent.exact is not None else None
        name_id = self.names.get(name, 0) if index is None else self.array_field
        field_id = exact.field_id if exact is not None and exact.field_id is not None else name_id
        position = parent.element_position if index is None else asinh(index)
        last_name_id = parent.last_name_id
        definition_style = parent.definition_style
        if index is None and name != "value":
            last_name_id = name_id
            definition_style = _definition_field(name)
        return _FieldCursor(exact, field_id, parent.last_name_id, position, last_name_id, definition_style)


class _FieldCollector:
    def __init__(
        self, paths: _VocabularyPaths, vocabulary: EntityVocabulary, columns: tuple[list[_Scalar], ...],
    ) -> None:
        self.paths = paths
        self.categories = vocabulary.categories
        self.definitions = vocabulary.definitions
        self.columns = columns
        self.record_kind = 0
        self.role: int | None = None

    def component(self, component: TokenComponent) -> None:
        cursor = self.paths.root(component.record.kind)
        self.record_kind = cursor.field_id
        self.role = self.categories.get("role:" + component.role, 0) if component.role is not None else None
        self.walk(component.record.fields, cursor, root=True)

    def append(
        self, cursor: _FieldCursor, category: str | None = None, number: float | None = None,
        definition_value: str | None = None, *, root: bool = False,
    ) -> None:
        definition = self.definitions.get(definition_value) if definition_value is not None else None
        if definition_value is not None and category is None and definition is None:
            definition = 0
        code = self.categories.get(category, 0) if definition is None and category is not None else None
        row = (
            cursor.field_id, None if root else self.record_kind, cursor.enclosing_field,
            cursor.element_position, code, definition, self.role, number,
        )
        for column, value in zip(self.columns, row, strict=True):
            column.append(value)

    def walk(self, value: JSONValue, cursor: _FieldCursor, *, root: bool = False) -> None:
        if value is None:
            self.append(cursor, "null", root=root)
        elif isinstance(value, bool):
            self.append(cursor, "true" if value else "false", root=root)
        elif isinstance(value, (int, float)):
            self.append(cursor, number=asinh(value), root=root)
        elif isinstance(value, str):
            style = cursor.definition_style
            self.append(cursor, "text:" + value if style < 2 else None,
                        definition_value=value if style else None, root=root)
        elif isinstance(value, list):
            self.append(cursor, "array", float(len(value)), root=root)
            for index, item in enumerate(value):
                self.walk(item, self.paths.child(cursor, index))
        elif isinstance(value, dict):
            state = value.get("state")
            if not root and isinstance(state, str):
                if len(value) == 1 and state in _FIELD_STATE_MARKERS:
                    self.append(cursor, "state:" + state)
                    return
                if state == "known" and len(value) == 2 and "value" in value:
                    payload = value["value"]
                    if not isinstance(payload, (dict, list)):
                        self.walk(payload, cursor)
                        return
                    if isinstance(payload, dict) and (number := _exact_number(payload)) is not None:
                        category = "number:integer" if isinstance(number, int) else "number:decimal"
                        self.append(cursor, category, asinh(number))
                        return
            self.append(cursor, "record", root=root)
            for key in sorted(value):
                self.walk(value[key], self.paths.child(cursor, key))


def _field_rows(value: JSONValue) -> int:
    if isinstance(value, dict):
        state = value.get("state")
        if isinstance(state, str):
            if len(value) == 1 and state in _FIELD_STATE_MARKERS:
                return 1
            if state == "known" and len(value) == 2 and "value" in value:
                payload = value["value"]
                if not isinstance(payload, (dict, list)):
                    return 1
                if isinstance(payload, dict) and _exact_number(payload) is not None:
                    return 1
        children = value.values()
    elif isinstance(value, list):
        children = value
    else:
        return 1

    rows = 1
    for child in children:
        rows += _field_rows(child)
    return rows


def _indices(values: Sequence[int]) -> NDArray[np.int32]:
    result = np.asarray(values, dtype=np.int32)
    result.setflags(write=False)
    return result


def _counts(values: Sequence[float]) -> NDArray[np.float32]:
    result = np.asarray(values, dtype=np.float32)
    result.setflags(write=False)
    return result


def _routed_rows(
    offsets: NDArray[np.intp], components: NDArray[np.intp],
) -> tuple[NDArray[np.intp], NDArray[np.intp]]:
    """Gather the variable-length row spans of components in output order."""
    starts = offsets[components]
    lengths = offsets[components + 1] - starts
    output_starts = np.cumsum(lengths, dtype=np.intp) - lengths
    rows = np.repeat(starts - output_starts, lengths)
    rows += np.arange(len(rows), dtype=np.intp)
    return rows, lengths


@dataclass(frozen=True, slots=True, eq=False)
class PreparedRecordColumns:
    columns: tuple[_Column, ...]
    present: NDArray[np.bool_]

    @property
    def record_count(self) -> int:
        return self.present.shape[0]

    @property
    def estimated_packed_bytes(self) -> int:
        return self.present.nbytes + sum(column.nbytes for column in self.columns)

    def select(self, selection: slice | NDArray[np.intp]) -> PreparedRecordColumns:
        columns = tuple(column[selection] for column in self.columns)
        present = self.present[selection]
        for column in columns:
            column.setflags(write=False)
        present.setflags(write=False)
        return PreparedRecordColumns(columns, present)

    def distinct_rows(
        self, limit: int, *, backend: HostPreparationBackend = "numpy",
    ) -> tuple[PreparedRecordColumns, NDArray[np.int32]] | None:
        columns = tuple(column.view(np.uint32) for column in self.columns)
        distinct = first_unique_rows(columns, self.present, limit, backend)
        if distinct is None:
            return None
        representatives, inverse = distinct
        inverse.setflags(write=False)
        return self.select(representatives), inverse


@dataclass(frozen=True, slots=True, eq=False)
class PreparedEntityTokens:
    vocabulary_id: str
    records: PreparedRecordColumns
    field_owners: NDArray[np.int32]
    field_counts: NDArray[np.float32]
    tag_rows: NDArray[np.int32]
    tag_components: NDArray[np.int32]
    tag_counts: NDArray[np.float32]
    tagged_token_positions: NDArray[np.int32]

    @property
    def count(self) -> int:
        return len(self.field_counts)

    @property
    def record_count(self) -> int:
        return self.records.record_count

    @property
    def estimated_packed_bytes(self) -> int:
        return self.records.estimated_packed_bytes + sum(array.nbytes for array in (
            self.field_owners, self.field_counts, self.tag_rows, self.tag_components,
            self.tag_counts, self.tagged_token_positions,
        ))


@dataclass(frozen=True, slots=True)
class PreparedTokenSource:
    tokens: PreparedEntityTokens
    index: int

    @property
    def record_count(self) -> int:
        if self.tokens.count == 1:
            return self.tokens.record_count
        owners = self.tokens.field_owners
        return int(owners.searchsorted(self.index + 1) - owners.searchsorted(self.index))


def _prepared_token_bounds(prepared: PreparedEntityTokens, start: int, end: int) -> tuple[slice, slice, slice]:
    if start == 0 and end == prepared.count:
        return slice(0, prepared.record_count), slice(0, len(prepared.tag_counts)), slice(0, len(prepared.tag_rows))
    field_start, field_end = prepared.field_owners.searchsorted((start, end))
    component_start, component_end = prepared.tagged_token_positions.searchsorted((start, end))
    tag_start, tag_end = prepared.tag_components.searchsorted((component_start, component_end))
    return slice(int(field_start), int(field_end)), slice(int(component_start), int(component_end)), slice(int(tag_start), int(tag_end))


def prepared_token_key(tokens: PreparedEntityTokens, index: int) -> bytes:
    """Identify one token's numeric input independently of its position or enclosing asset."""
    fields, components, tags = _prepared_token_bounds(tokens, index, index + 1)
    prefix = b"\x00prepared-entity-v1\x00"
    digest = sha256(prefix)
    digest.update(tokens.vocabulary_id.encode("ascii"))
    digest.update(pack("<III", fields.stop - fields.start, components.stop - components.start, tags.stop - tags.start))
    for column in tokens.records.columns:
        digest.update(column[fields])
    digest.update(tokens.records.present[fields])
    digest.update(tokens.field_counts[index:index + 1])
    digest.update(tokens.tag_rows[tags])
    tag_components = tokens.tag_components[tags]
    if components.start and len(tag_components):
        tag_components = tag_components - components.start
    digest.update(tag_components)
    digest.update(tokens.tag_counts[components])
    return prefix + digest.digest()


def _prepared_token_slice(prepared: PreparedEntityTokens, start: int, end: int) -> PreparedEntityTokens:
    if start == 0 and end == prepared.count:
        return prepared
    field_slice, component_slice, tag_slice = _prepared_token_bounds(prepared, start, end)

    def rebase(array: NDArray[np.int32], selection: slice, offset: int) -> NDArray[np.int32]:
        view = array[selection]
        if offset and len(view):
            view = view - offset
            view.setflags(write=False)
        return view

    return PreparedEntityTokens(
        prepared.vocabulary_id, prepared.records.select(field_slice),
        rebase(prepared.field_owners, field_slice, start), prepared.field_counts[start:end],
        prepared.tag_rows[tag_slice], rebase(prepared.tag_components, tag_slice, component_slice.start),
        prepared.tag_counts[component_slice], rebase(prepared.tagged_token_positions, component_slice, start),
    )


def prepared_token_segments(sources: Sequence[PreparedTokenSource]) -> list[PreparedEntityTokens]:
    """Take ordered source spans, copying only indices that need rebasing."""
    if not sources:
        return []
    first = sources[0]
    batch, start, end = first.tokens, first.index, first.index + 1
    segments: list[PreparedEntityTokens] = []
    for position in range(1, len(sources)):
        source = sources[position]
        if source.tokens is batch and source.index == end:
            end += 1
        else:
            segments.append(_prepared_token_slice(batch, start, end))
            batch, start, end = source.tokens, source.index, source.index + 1
    segments.append(_prepared_token_slice(batch, start, end))
    return segments


def _copy_rows[T: (np.int32, np.float32, np.bool_)](array: NDArray[T], selection: slice) -> NDArray[T]:
    result = array[selection].copy()
    result.setflags(write=False)
    return result


def copy_prepared_token_prefix(prepared: PreparedEntityTokens, count: int) -> PreparedEntityTokens:
    """Keep a packed action prefix independently of the rest of its settled history."""
    fields, components, tags = _prepared_token_bounds(prepared, 0, count)
    records = PreparedRecordColumns(
        tuple(_copy_rows(column, fields) for column in prepared.records.columns),
        _copy_rows(prepared.records.present, fields),
    )
    return PreparedEntityTokens(
        prepared.vocabulary_id, records, _copy_rows(prepared.field_owners, fields),
        _copy_rows(prepared.field_counts, slice(count)), _copy_rows(prepared.tag_rows, tags),
        _copy_rows(prepared.tag_components, tags), _copy_rows(prepared.tag_counts, components),
        _copy_rows(prepared.tagged_token_positions, components),
    )


def split_prepared_tokens(
    prepared: PreparedEntityTokens, *, include: Callable[[int, int], bool] | None = None,
) -> Iterator[tuple[int, PreparedEntityTokens]]:
    """Yield independently owned token columns, optionally filtering by position and packed bytes."""
    positions = np.arange(prepared.count + 1, dtype=np.intp)
    fields = np.searchsorted(prepared.field_owners, positions)
    components = np.searchsorted(prepared.tagged_token_positions, positions)
    tags = np.searchsorted(prepared.tag_components, components)
    field_width = (prepared.field_owners.itemsize + prepared.records.present.shape[1] * prepared.records.present.itemsize
                   + sum(column.itemsize for column in prepared.records.columns))
    tag_width = prepared.tag_rows.itemsize + prepared.tag_components.itemsize
    component_width = prepared.tag_counts.itemsize + prepared.tagged_token_positions.itemsize
    for index in range(prepared.count):
        field_start, field_end = int(fields[index]), int(fields[index + 1])
        component_start, component_end = int(components[index]), int(components[index + 1])
        tag_start, tag_end = int(tags[index]), int(tags[index + 1])
        field_count = field_end - field_start
        component_count = component_end - component_start
        size = (field_count * field_width + (tag_end - tag_start) * tag_width
                + component_count * component_width + prepared.field_counts.itemsize)
        if include is not None and not include(index, size):
            continue
        field_slice = slice(field_start, field_end)
        component_slice = slice(component_start, component_end)
        tag_slice = slice(tag_start, tag_end)
        records = PreparedRecordColumns(
            tuple(_copy_rows(column, field_slice) for column in prepared.records.columns),
            _copy_rows(prepared.records.present, field_slice),
        )
        field_owners = np.zeros(field_count, dtype=np.int32)
        tagged_positions = np.zeros(component_count, dtype=np.int32)
        tag_components = prepared.tag_components[tag_slice] - component_start
        for array in (field_owners, tagged_positions, tag_components):
            array.setflags(write=False)
        yield index, PreparedEntityTokens(
            prepared.vocabulary_id, records, field_owners, _copy_rows(prepared.field_counts, slice(index, index + 1)),
            _copy_rows(prepared.tag_rows, tag_slice), tag_components, _copy_rows(prepared.tag_counts, component_slice),
            tagged_positions,
        )


@dataclass(frozen=True, slots=True)
class PreparedEntityGroups:
    tokens: PreparedEntityTokens
    group_counts: tuple[int, ...]


class EntityTokenPreparation:
    """Materialize columns on the host with no device or model-parameter dependency."""

    def __init__(self, vocabulary: EntityVocabulary, *, backend: HostPreparationBackend = "numpy") -> None:
        self.vocabulary = vocabulary
        self.vocabulary_id = digest_bytes(canonical_json(vocabulary.to_json()))
        self._paths = _VocabularyPaths(vocabulary.fields)
        self.set_backend(backend)

    @property
    def backend(self) -> HostPreparationBackend:
        return self._backend

    def set_backend(self, backend: str) -> None:
        if backend == "numpy":
            self._backend = "numpy"
        elif backend == "numba":
            require_numba()
            self._backend = "numba"
        else:
            raise ModelInputError(f"Unsupported host preparation backend {backend!r}")

    @property
    def field_cardinalities(self) -> tuple[int | None, ...]:
        vocabulary = self.vocabulary
        return (
            len(vocabulary.fields) + 1, len(vocabulary.fields) + 1, len(vocabulary.fields) + 1, None,
            len(vocabulary.categories) + 1, len(vocabulary.definitions) + 1, len(vocabulary.categories) + 1, None,
        )

    def count_rows(self, tokens: Iterable[ModelToken]) -> int:
        """Count rows for projected tokens without visiting the vocabulary or encoding values."""
        rows = 0
        for token in tokens:
            for component in token.components:
                # A component's root always emits a record row, even if it resembles a state wrapper.
                rows += 1
                for value in component.record.fields.values():
                    rows += _field_rows(value)
        return rows

    def prepare(self, tokens: Sequence[ModelToken]) -> PreparedEntityTokens:
        tags = self.vocabulary.tag_ids_by_definition
        columns: tuple[list[_Scalar], ...] = tuple([] for _ in FIELD_NAMES)
        collector = _FieldCollector(self._paths, self.vocabulary, columns)
        field_owners: list[int] = []
        field_counts: list[float] = []
        tag_rows: list[int] = []
        tag_components: list[int] = []
        tag_counts: list[float] = []
        tagged_token_positions: list[int] = []
        for index, token in enumerate(tokens):
            start = len(field_owners)
            for component in token.components:
                collector.component(component)
                field_owners.extend([index] * (len(columns[0]) - len(field_owners)))

                definition_id = component.record.primary_definition_id
                component_tags = tags.get(definition_id, ()) if definition_id is not None else ()
                if component_tags:
                    tag_components.extend([len(tagged_token_positions)] * len(component_tags))
                    tag_rows.extend(component_tags)
                    tag_counts.append(float(len(component_tags)))
                    tagged_token_positions.append(index)
            field_counts.append(float(max(len(field_owners) - start, 1)))
        values: list[_Column] = []
        mask = np.empty((len(field_owners), len(columns)), dtype=np.bool_)
        for index, column in enumerate(columns):
            mask[:, index] = [value is not None for value in column]
            if index in _NUMERIC_COLUMNS:
                numeric = [0.0 if value is None else float(value) for value in column]
                if any(not (-_NUMERIC_BOUND <= value <= _NUMERIC_BOUND) for value in numeric):
                    raise ModelInputError(f"{FIELD_NAMES[index]} is not representable as finite float32")
                values.append(_counts(numeric))
            else:
                values.append(_indices([0 if value is None else int(value) for value in column]))
        mask.setflags(write=False)
        return PreparedEntityTokens(
            self.vocabulary_id, PreparedRecordColumns(tuple(values), mask),
            _indices(field_owners), _counts(field_counts), _indices(tag_rows), _indices(tag_components),
            _counts(tag_counts), _indices(tagged_token_positions),
        )

    def prepare_actions(
        self, tokens: Sequence[ActionToken], scene: SceneRecords,
        *, scene_source: Callable[[int], PreparedTokenSource | None] | None = None,
    ) -> tuple[PreparedEntityTokens, tuple[int | None, ...]]:
        """Prepare distinct action and scene components, then route them to candidates."""
        if len(tokens) < 2 and (scene_source is None or not tokens):
            features = [action_feature(token, scene) for token in tokens]
            return self.prepare([feature.token for feature in features]), tuple(
                feature.scene_position for feature in features
            )

        facts: dict[tuple[object, ...], int] = {}
        references: dict[tuple[int, str | None], int] = {}
        parts: list[TokenComponent] = []
        borrowed: list[tuple[int, PreparedEntityTokens]] = []
        component_rows: list[int] = []
        component_owners: list[int] = []
        scene_positions: list[int | None] = []
        for candidate, token in enumerate(tokens):
            fields = _action_fields(token)
            # The map destination is the only nested value in the action facts.
            fact = tuple((name, tuple(value.items()) if isinstance(value, dict) else value)
                         for name, value in fields.items())
            fact_row = facts.get(fact)
            if fact_row is None:
                facts[fact] = fact_row = len(parts) + len(borrowed)
                parts.append(TokenComponent(EntityRecord("action_token", fields)))
            component_rows.append(fact_row)
            component_owners.append(candidate)

            position, role = _action_reference(token, scene)
            scene_positions.append(position)
            if position is not None:
                reference = (position, role)
                reference_row = references.get(reference)
                if reference_row is None:
                    references[reference] = reference_row = len(parts) + len(borrowed)
                    source = scene_source(position) if scene_source is not None else None
                    if source is None:
                        parts.append(TokenComponent(scene.entities[position].record, role))
                    else:
                        row = _prepared_token_slice(source.tokens, source.index, source.index + 1)
                        borrowed.append((reference_row, self._with_role(row, role) if role is not None else row))
                component_rows.append(reference_row)
                component_owners.append(candidate)

        if not borrowed and len(parts) == len(component_rows):
            ordered = iter(parts)
            candidates = [
                ModelToken(components=(next(ordered),) if position is None else (next(ordered), next(ordered)))
                for position in scene_positions
            ]
            return self.prepare(candidates), tuple(scene_positions)

        packed = self.prepare([ModelToken(components=(part,)) for part in parts])
        rows = np.asarray(component_rows, dtype=np.intp)
        if borrowed:
            # The fresh rows were batched together. Route borrowed positions to the appended rows.
            borrowed_positions, borrowed_rows = zip(*borrowed, strict=True)
            fresh_positions = np.ones(len(parts) + len(borrowed), dtype=np.bool_)
            fresh_positions[list(borrowed_positions)] = False
            packed_positions = np.empty(len(fresh_positions), dtype=np.intp)
            packed_positions[fresh_positions] = np.arange(len(parts))
            packed_positions[~fresh_positions] = np.arange(len(parts), len(fresh_positions))
            rows = packed_positions[rows]
            combined = self._combine((packed, *borrowed_rows))
            assert combined is not None
            packed = combined.tokens
        owners = np.asarray(component_owners, dtype=np.int32)
        edges = np.arange(packed.count + 1, dtype=np.intp)
        field_rows, field_lengths = _routed_rows(packed.field_owners.searchsorted(edges), rows)
        field_owners = _indices(np.repeat(owners, field_lengths))
        field_counts = _counts(np.bincount(owners, weights=field_lengths, minlength=len(tokens)))
        packed = replace(packed, records=packed.records.select(field_rows),
                         field_owners=field_owners, field_counts=field_counts)

        if len(packed.tag_rows):
            # Each source token holds one component, so it has at most one tag group.
            tag_groups = packed.tagged_token_positions.searchsorted(edges)
            tag_rows, tag_lengths = _routed_rows(packed.tag_components.searchsorted(tag_groups), rows)
            tagged = tag_lengths != 0
            tag_counts = tag_lengths[tagged]
            tag_components = np.repeat(np.arange(len(tag_counts), dtype=np.int32), tag_counts)
            packed = replace(packed, tag_rows=_indices(packed.tag_rows[tag_rows]),
                             tag_components=_indices(tag_components), tag_counts=_counts(tag_counts),
                             tagged_token_positions=_indices(owners[tagged]))
        return packed, tuple(scene_positions)

    def prepare_shared_components(
        self, tokens: Sequence[ModelToken], source: Callable[[TokenComponent], PreparedEntityTokens | None],
    ) -> PreparedEntityTokens:
        """Bind canonical scene rows to tokens, adding role and ownership at packing time."""
        components: list[PreparedTokenSource | None] = []
        fresh_positions: list[int] = []
        fresh: list[TokenComponent] = []
        token_positions: list[int] = []
        for index, token in enumerate(tokens):
            for component in token.components:
                columns = source(component) if component.scene_row else None
                if columns is None:
                    fresh_positions.append(len(components))
                    fresh.append(component)
                    components.append(None)
                else:
                    if component.role is not None:
                        columns = self._with_role(columns, component.role)
                    components.append(PreparedTokenSource(columns, 0))
                token_positions.append(index)
        if len(fresh) == len(components):
            return self.prepare(tokens)
        if fresh:
            packed = self.prepare([ModelToken(components=(component,)) for component in fresh])
            for index, position in enumerate(fresh_positions):
                components[position] = PreparedTokenSource(packed, index)
        segments = prepared_token_segments([part for part in components if part is not None])
        combined = self._combine(segments)
        assert combined is not None
        columns = combined.tokens
        if all(len(token.components) == 1 for token in tokens):
            return columns
        positions = _indices(token_positions)
        counts = np.bincount(positions, weights=columns.field_counts, minlength=len(tokens))
        return replace(columns, field_owners=_indices(positions[columns.field_owners]),
                       field_counts=_counts(np.maximum(counts, 1)),
                       tagged_token_positions=_indices(positions[columns.tagged_token_positions]))

    def _with_role(self, columns: PreparedEntityTokens, role: str) -> PreparedEntityTokens:
        values = np.full(columns.record_count, self.vocabulary.categories.get("role:" + role, 0), dtype=np.int32)
        values.setflags(write=False)
        present = columns.records.present.copy()
        present[:, _ROLE_COLUMN] = True
        present.setflags(write=False)
        parts = columns.records.columns
        records = PreparedRecordColumns((*parts[:_ROLE_COLUMN], values, *parts[_ROLE_COLUMN + 1:]), present)
        return replace(columns, records=records)

    def combine(self, batches: Sequence[PreparedEntityTokens]) -> PreparedEntityGroups | None:
        if any(batch.vocabulary_id != self.vocabulary_id for batch in batches):
            raise ModelInputError("Prepared entities use a different vocabulary")
        return self._combine(batches)

    def _combine(self, batches: Sequence[PreparedEntityTokens]) -> PreparedEntityGroups | None:
        """Combine columns already known to share this preparation vocabulary."""
        if not batches:
            return None
        counts = tuple(batch.count for batch in batches)
        if len(batches) == 1:
            return PreparedEntityGroups(batches[0], counts)

        def concatenated[T: (np.int32, np.float32, np.bool_)](arrays: Sequence[NDArray[T]]) -> NDArray[T]:
            buffer = np.concatenate(arrays, axis=0)
            buffer.setflags(write=False)
            return buffer

        def join_columns(columns: Sequence[_Column]) -> _Column:
            array = np.concatenate(columns, axis=0)
            array.setflags(write=False)
            return array

        token_offsets = np.cumsum((0, *counts[:-1]), dtype=np.int32)
        component_offsets = np.cumsum(
            (0, *(len(batch.tagged_token_positions) for batch in batches[:-1])), dtype=np.int32,
        )
        columns = tuple(join_columns(parts) for parts in zip(*(batch.records.columns for batch in batches), strict=True))
        present = concatenated([batch.records.present for batch in batches])
        combined = PreparedEntityTokens(
            self.vocabulary_id, PreparedRecordColumns(columns, present),
            concatenated([batch.field_owners + token_offset for batch, token_offset in zip(batches, token_offsets)]),
            concatenated([batch.field_counts for batch in batches]),
            concatenated([batch.tag_rows for batch in batches]),
            concatenated([
                batch.tag_components + component_offset for batch, component_offset in zip(batches, component_offsets)
            ]),
            concatenated([batch.tag_counts for batch in batches]),
            concatenated([
                batch.tagged_token_positions + token_offset for batch, token_offset in zip(batches, token_offsets)
            ]),
        )
        return PreparedEntityGroups(combined, counts)
