"""Deterministic, lossless grouping of observable records before learned encoding.

References are transport metadata, not categorical features. Record order retains
source order within each type; it does not assert persistent object identity or
hidden draw order. Map records are separate but never discarded. This seam cannot
recover omitted/unknown collections from the legacy Observation adapter.
"""

from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from typing import Any

from game.observation import Entity, Number, Observation, ProtocolError, Relation
from game.wire import Availability

SCENE_INPUT_SCHEMA = "autospire-scene-input-v1"
SCENE_TYPES = (
    "combat_play", "map_select", "card_select", "card_reward", "bundle_select",
    "shop", "event_choice", "rest_site", "reward_screen", "game_over",
)
BLOCK_ORDER = (
    "context", "player", "card", "enemy", "pet", "orb", "relic", "potion",
    "prompt", "choice", "bundle", "reward_alternative", "reward", "terminal",
)
ATTACHMENT_RELATIONS = {
    "attribute": "attribute_of", "power": "effect_of",
    "card_effect": "effect_of", "intent": "intent_of",
}
_PHASE_BLOCKS = {
    "card_select": {"prompt"}, "card_reward": {"prompt", "reward_alternative"},
    "bundle_select": {"prompt", "bundle"}, "shop": {"choice"},
    "event_choice": {"choice"}, "rest_site": {"choice"},
    "reward_screen": {"reward"}, "game_over": {"terminal"},
}


class BlockStatus(StrEnum):
    PRESENT = "present"
    EMPTY = "empty"
    NOT_APPLICABLE = "not_applicable"
    UNKNOWN = "unknown"
    NO_UPDATE = "no_update"


@dataclass(frozen=True)
class SceneRecord:
    entity: Entity
    attachments: tuple["SceneRecord", ...] = ()

    @property
    def entities(self) -> tuple[Entity, ...]:
        return (self.entity, *(e for child in self.attachments for e in child.entities))


@dataclass(frozen=True)
class SceneBlock:
    kind: str
    status: BlockStatus
    records: tuple[SceneRecord, ...]


@dataclass(frozen=True)
class SceneInput:
    """Normalized scene produced by SceneInputAdapter.encode or from_dict.

    Those input boundaries validate grouping and ownership. Direct construction
    and dataclasses.replace are internal operations, not external input parsers;
    consumers use the resulting canonical layout without rebuilding its trees.
    """

    game_build: str
    protocol: str
    scene_type: str
    blocks: tuple[SceneBlock, ...]
    map_block: SceneBlock
    relations: tuple[Relation, ...]

    @property
    def records(self) -> tuple[SceneRecord, ...]:
        """Non-map top-level records, in template order."""
        return tuple(record for block in self.blocks for record in block.records)

    @property
    def all_entities(self) -> tuple[Entity, ...]:
        return tuple(e for r in (*self.records, *self.map_block.records) for e in r.entities)

    def block(self, kind: str) -> SceneBlock:
        if kind == "map_node":
            return self.map_block
        for block in self.blocks:
            if block.kind == kind:
                return block
        raise KeyError(kind)

    def to_observation(self) -> Observation:
        return Observation(self.game_build, self.protocol, self.all_entities, self.relations)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe cache; Decimal values stay exact and refs remain metadata."""
        def record_data(record: SceneRecord) -> dict[str, Any]:
            entity = record.entity
            return {
                "ref": entity.ref, "type": entity.entity_type,
                "categories": dict(sorted(entity.categories.items())),
                "numbers": {
                    key: {"status": int(number.status),
                          "value": str(number.value) if isinstance(number.value, Decimal)
                          else number.value,
                          "decimal": isinstance(number.value, Decimal)}
                    for key, number in sorted(entity.numbers.items())
                },
                "attachments": [record_data(child) for child in record.attachments],
            }
        def block_data(block: SceneBlock) -> dict[str, Any]:
            return {"kind": block.kind, "status": block.status.value,
                    "records": [record_data(record) for record in block.records]}
        return {
            "schema": SCENE_INPUT_SCHEMA, "game_build": self.game_build,
            "protocol": self.protocol, "scene_type": self.scene_type,
            "blocks": [block_data(block) for block in self.blocks],
            "map_block": block_data(self.map_block),
            "relations": [{"source": edge.source, "kind": edge.kind, "target": edge.target}
                          for edge in self.relations],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SceneInput":
        """Reload and revalidate the grouping rather than trust cached ownership."""
        if not isinstance(data, dict) or data.get("schema") != SCENE_INPUT_SCHEMA:
            raise ProtocolError("unsupported scene input cache schema")
        entities: list[Entity] = []
        def read_record(record: dict[str, Any]) -> None:
            numbers = {}
            for key, item in record["numbers"].items():
                status = Availability(item["status"])
                value = Decimal(item["value"]) if item["decimal"] else item["value"]
                if status == Availability.KNOWN:
                    if type(value) is not int and not isinstance(value, Decimal):
                        raise ProtocolError("invalid cached known number")
                    if isinstance(value, Decimal) and not value.is_finite():
                        raise ProtocolError("invalid cached decimal")
                elif value is not None:
                    raise ProtocolError("unavailable cached number has value")
                numbers[key] = Number(value, status)
            entities.append(Entity(record["ref"], record["type"], record["categories"], numbers))
            for child in record["attachments"]:
                read_record(child)
        try:
            for block in [*data["blocks"], data["map_block"]]:
                for record in block["records"]:
                    read_record(record)
            observation = Observation(
                data["game_build"], data["protocol"], tuple(entities),
                tuple(Relation(**edge) for edge in data["relations"]),
            )
            result = SceneInputAdapter().encode(observation)
            if result.to_dict() != data:
                raise ProtocolError("scene input cache does not match canonical grouping")
            return result
        except (KeyError, TypeError, ValueError, ArithmeticError, AttributeError) as error:
            raise ProtocolError(f"invalid scene input cache: {error}") from error


class SceneInputAdapter:
    """Group every input entity exactly once, rejecting ambiguous ownership."""

    def encode(self, observation: Observation) -> SceneInput:
        observation.validate()
        entities = {entity.ref: entity for entity in observation.entities}
        supported = set(BLOCK_ORDER) | {"map_node"} | set(ATTACHMENT_RELATIONS)
        for entity in observation.entities:
            if not isinstance(entity.ref, str) or not entity.ref:
                raise ProtocolError("invalid entity reference")
            if not isinstance(entity.categories, dict) or not all(
                isinstance(key, str) and isinstance(value, str)
                for key, value in entity.categories.items()
            ):
                raise ProtocolError("invalid categorical fields")
            if entity.entity_type not in supported:
                raise ProtocolError(f"unsupported scene record type: {entity.entity_type}")
        contexts = [e for e in observation.entities if e.entity_type == "context"]
        players = [e for e in observation.entities if e.entity_type == "player"]
        if len(contexts) != 1 or len(players) != 1:
            raise ProtocolError("scene requires exactly one context and player")
        phase = contexts[0].categories.get("phase")
        if phase not in SCENE_TYPES:
            raise ProtocolError("unsupported scene type")
        owners: dict[str, str] = {}
        for entity in observation.entities:
            if entity.entity_type not in ATTACHMENT_RELATIONS:
                continue
            edges = [edge for edge in observation.relations
                     if edge.source == entity.ref and edge.kind in set(ATTACHMENT_RELATIONS.values())]
            if len(edges) != 1 or edges[0].kind != ATTACHMENT_RELATIONS[entity.entity_type]:
                raise ProtocolError(f"attachment requires exactly one typed owner: {entity.ref}")
            owners[entity.ref] = edges[0].target
        # Validate all chains before constructing trees, including rootless cycles.
        for ref in owners:
            visited: set[str] = set()
            cursor = ref
            while cursor in owners:
                if cursor in visited:
                    raise ProtocolError("cycle in attachment ownership")
                visited.add(cursor)
                if len(visited) > 128:
                    raise ProtocolError("attachment nesting exceeds supported traversal depth")
                cursor = owners[cursor]
        children: dict[str, list[str]] = {}
        for ref, owner in owners.items():
            children.setdefault(owner, []).append(ref)
        def record(ref: str) -> SceneRecord:
            return SceneRecord(entities[ref], tuple(record(child) for child in children.get(ref, [])))
        roots: dict[str, list[SceneRecord]] = {}
        for entity in observation.entities:
            if entity.ref not in owners:
                roots.setdefault(entity.entity_type, []).append(record(entity.ref))
        applicable = {"context", "player", "card", "relic", "potion"} | _PHASE_BLOCKS.get(phase, set())
        round_number = contexts[0].numbers.get("round")
        in_combat = phase == "combat_play" or (
            round_number is not None and round_number.status == Availability.KNOWN
        ) or any(roots.get(kind) for kind in ("enemy", "pet", "orb")) or any(
            r.entity.categories.get("zone") in {"hand", "draw", "discard", "exhaust", "play"}
            for r in roots.get("card", [])
        )
        if in_combat:
            applicable.update(("enemy", "pet", "orb"))
        for kind in ("prompt", "terminal"):
            expected = 1 if kind in _PHASE_BLOCKS.get(phase, set()) else 0
            if len(roots.get(kind, [])) != expected:
                raise ProtocolError(f"unexpected {kind} record count for {phase}")
        def block(kind: str) -> SceneBlock:
            records = tuple(roots.get(kind, []))
            status = BlockStatus.PRESENT if records else (
                BlockStatus.EMPTY if kind in applicable else BlockStatus.NOT_APPLICABLE
            )
            if kind == "map_node" and not records:
                status = BlockStatus.UNKNOWN
            return SceneBlock(kind, status, records)
        # The adapter cannot distinguish an absent map from a known empty map.
        # UNKNOWN expresses that ambiguity rather than invent map visibility.
        applicable.add("map_node")
        return SceneInput(observation.game_build, observation.protocol, phase,
                          tuple(block(kind) for kind in BLOCK_ORDER), block("map_node"),
                          observation.relations)


@dataclass(frozen=True)
class SceneInputBatch:
    scenes: tuple[SceneInput, ...]
    record_offsets: tuple[int, ...]
    record_refs: tuple[tuple[int, str], ...]


def collate_scene_inputs(scenes: tuple[SceneInput, ...] | list[SceneInput]) -> SceneInputBatch:
    """Ragged top-level scene indexing, without padding or capacity truncation.

    Map and attachment indices remain available through each scene. References
    are qualified by batch index because the same ref can occur across scenes.
    """
    offsets = [0]
    refs: list[tuple[int, str]] = []
    for index, scene in enumerate(scenes):
        refs.extend((index, record.entity.ref) for record in scene.records)
        offsets.append(len(refs))
    return SceneInputBatch(tuple(scenes), tuple(offsets), tuple(refs))
