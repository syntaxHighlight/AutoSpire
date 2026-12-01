"""Factual, settled history and covered difference targets."""

from __future__ import annotations

from collections.abc import Callable, Hashable
from dataclasses import dataclass, field
from enum import StrEnum
from hashlib import sha256
from itertools import pairwise
from typing import TYPE_CHECKING

from autospire.identity import canonical_json
from autospire.json_types import JSONObject
from autospire.publication import ArchiveContinuity

from .inputs import (
    EntityAddress,
    EntityRecord,
    MapNodeColumnSource,
    ModelActionToken,
    ModelInputError,
    ModelToken,
    SceneEntity,
    SceneRecords,
    TokenComponent,
    _integer,
    _member,
    complete_action_features,
    known,
    public_value,
)

if TYPE_CHECKING:
    from autospire.actions import ActionSpace, CompleteAction
    from autospire.history import DecisionRef


@dataclass(frozen=True, slots=True)
class CombatLabelCoverage:
    """Deterministic coverage obtained without reading the successor."""

    fields: dict[EntityAddress, frozenset[str]] = field(default_factory=dict)
    closes_combat: bool | None = None


class DifferenceSymbol(StrEnum):
    DELETE = "DELETE"
    IDLE = "IDLE"
    CLOSE_COMBAT = "close_combat"


type DifferenceLabel = EntityRecord | DifferenceSymbol


@dataclass(frozen=True, slots=True)
class EntityChange:
    address: EntityAddress
    before: EntityRecord | None
    after: EntityRecord | None

    @property
    def kind(self) -> str:
        if self.before is None:
            return "difference.add"
        if self.after is None:
            return "difference.remove"
        return "difference.replace"

    @property
    def history_record(self) -> EntityRecord:
        values: JSONObject = {"collection": self.address.collection}
        if self.before is not None:
            values["before"] = _history_value(self.before)
        if self.after is not None:
            values["after"] = _history_value(self.after)
        if self.before is not None and self.after is None:
            values["symbol"] = DifferenceSymbol.DELETE.value
        return EntityRecord(self.kind, values)


@dataclass(frozen=True, slots=True)
class CollectionChange:
    collection: str
    before: tuple[EntityRecord, ...] | None
    after: tuple[EntityRecord, ...] | None

    @property
    def history_record(self) -> EntityRecord:
        return EntityRecord("difference.replace_collection", {
            "collection": self.collection,
            "before": _history_collection(self.before),
            "after": _history_collection(self.after),
        })


type TransitionEdit = EntityChange | CollectionChange


@dataclass(frozen=True, slots=True)
class TransitionRecords:
    changes: tuple[TransitionEdit, ...]
    labels: dict[EntityAddress, DifferenceLabel]

    @property
    def history_records(self) -> tuple[EntityRecord, ...]:
        return tuple(change.history_record for change in self.changes)


def _history_value(record: EntityRecord) -> JSONObject:
    return {"entity_kind": record.kind, "fields": record.fields}


def _history_collection(records: tuple[EntityRecord, ...] | None) -> JSONObject:
    return {"state": "unavailable"} if records is None else known([_history_value(row) for row in records])


_ROW_BY_ORDINAL = frozenset({"scene", "player", "combat", "battle", "inventory.potion_slots", "map"})
_CARD_GROUPS = frozenset({"deck", "draw", "discard", "exhaust"})
_LABEL_SCOPE = {
    "player": frozenset({"hp", "max_hp", "block", "gold", "max_potion_count", "act", "floor", "total_floor"}),
    "combat": frozenset({"player_turn", "energy", "max_energy", "stars", "orb_slots", "pile_counts"}),
    "battle": frozenset({"round"}),
    "deck": frozenset({"count"}),
    "enemies": frozenset({"hp", "max_hp", "block"}),
    "map": frozenset({"current"}),
    "map.nodes": frozenset({"visited"}),
}
_EMPTY_FIELDS: frozenset[str] = frozenset()
_NO_CONTINUITY = ArchiveContinuity()


@dataclass(frozen=True, slots=True)
class _Collection:
    rows: tuple[SceneEntity, ...]
    records: tuple[EntityRecord, ...]
    index: dict[Hashable, int] | None


@dataclass(frozen=True, slots=True, init=False)
class PolicyTransitionFrame:
    scene: SceneRecords
    _collections: dict[str, _Collection]

    def __init__(self, scene: SceneRecords) -> None:
        grouped: dict[str, list[SceneEntity]] = {}
        for row in scene.entities:
            grouped.setdefault(row.address.collection, []).append(row)
        for rows in grouped.values():
            rows.sort(key=lambda row: row.address.index)
        collections: dict[str, _Collection] = {}
        for name in scene.known_collections:
            if name.startswith(("enemies.", "pets.")) and name.endswith(".powers"):
                continue
            rows = tuple(grouped.get(name, ()))
            records = tuple(_observed_record(row, grouped, scene.known_collections) for row in rows)
            key = _alignment_key(name)
            index = _index_rows(rows, key) if key is not None else None
            collections[name] = _Collection(rows, records, index)
        object.__setattr__(self, "scene", scene)
        object.__setattr__(self, "_collections", collections)


def _observed_record(
    row: SceneEntity, grouped: dict[str, list[SceneEntity]], known_collections: frozenset[str],
) -> EntityRecord:
    collection = row.address.collection
    if collection in ("enemies", "pets"):
        powers = f"{collection}.{row.address.index}.powers"
        if powers in known_collections:
            fields = {**row.record.fields, "powers": known([_history_value(power.record)
                                                           for power in grouped.get(powers, ())])}
            return EntityRecord(row.record.kind, fields)
    return row.record


def _alignment_key(collection: str) -> Callable[[SceneEntity], Hashable | None] | None:
    if collection in _ROW_BY_ORDINAL:
        return lambda row: row.address.index
    if collection in _CARD_GROUPS:
        return _grouped_card_identity
    if collection == "map.nodes":
        return _map_position_identity
    return None


def _grouped_card_identity(row: SceneEntity) -> bytes | None:
    fields = row.record.fields
    count = _integer(public_value(fields.get("count")))
    definition = public_value(_member(fields.get("description"), "definition"))
    if count is None or count <= 0 or not isinstance(definition, str):
        return None
    if row.card_group_identity is not None:
        return row.card_group_identity
    return sha256(canonical_json({
        name: value for name, value in fields.items()
        if name not in ("count", "display_positions", "sequence_positions")
    })).digest()


def _map_position_identity(row: SceneEntity) -> tuple[int, int] | None:
    position = row.record.fields.get("position")
    y = _integer(_member(position, "row"))
    x = _integer(_member(position, "col"))
    return (y, x) if y is not None and x is not None else None


def _index_rows(
    rows: tuple[SceneEntity, ...], key: Callable[[SceneEntity], Hashable | None],
) -> dict[Hashable, int] | None:
    result: dict[Hashable, int] = {}
    for index, row in enumerate(rows):
        identity = key(row)
        if identity is None or identity in result:
            return None
        result[identity] = index
    return result


def _ordered_changes(
    collection: str, old: _Collection, new: _Collection, pairs: tuple[tuple[int, int], ...],
    removed: tuple[int, ...], changes: list[TransitionEdit],
) -> None:
    # Archive pairs are sorted by their distinct source ordinals. Sparse
    # evidence cannot explain what happened to an unmatched source row.
    if not (pairs or removed) or len(pairs) + len(removed) != len(old.rows) or any(
        left >= right for (_, left), (_, right) in pairwise(pairs)
    ):
        if old.records != new.records:
            changes.append(CollectionChange(collection, old.records, new.records))
        return
    by_source = dict(pairs)
    for position, row in enumerate(old.rows):
        prior = old.records[position]
        if position not in by_source:
            changes.append(EntityChange(row.address, prior, None))
        elif prior != (later := new.records[by_source[position]]):
            changes.append(EntityChange(row.address, prior, later))
    paired_targets = set(by_source.values())
    for position, row in enumerate(new.rows):
        if position not in paired_targets:
            changes.append(EntityChange(row.address, None, new.records[position]))


def _publicly_outside_combat(scene: SceneRecords) -> bool:
    player = scene.entity_at(EntityAddress("player", 0))
    context = scene.entity_at(EntityAddress("scene", 0))
    return (scene.scene_type != "combat" and player is not None and context is not None
            and _member(player.record.fields.get("combat"), "state") == "not_applicable"
            and _member(context.record.fields.get("battle"), "state") == "not_applicable")


def _public_field(fields: JSONObject, name: str) -> bool:
    value = fields.get(name)
    state = _member(value, "state")
    if isinstance(state, str):
        return state == "known" and isinstance(value, dict) and "value" in value
    return name in fields


def _covered_label(prior: EntityRecord, later: EntityRecord, scope: frozenset[str]) -> EntityRecord | None:
    old_node, new_node = prior.column_source, later.column_source
    if (scope == _LABEL_SCOPE["map.nodes"] and isinstance(old_node, MapNodeColumnSource)
            and isinstance(new_node, MapNodeColumnSource)
            and old_node.layout == new_node.layout and old_node.ordinal == new_node.ordinal):
        # The layout proves every non-visit field is identical. The typed
        # binding guarantees both visited values are present public booleans.
        return later
    # Retain origin values outside scope. Unsupported successor data must not
    # alter the target vector or make an uncovered decision look trainable.
    fields = dict(prior.fields)
    has_target = False
    for name in sorted(scope):
        if name == "pile_counts":
            old_counts = prior.fields.get(name)
            if not isinstance(old_counts, dict):
                continue
            counts = dict(old_counts)
            new_counts = later.fields.get(name)
            for zone in ("draw", "discard", "exhaust"):
                if _integer(public_value(old_counts.get(zone))) is None:
                    continue
                if isinstance(new_counts, dict) and _integer(public_value(new_counts.get(zone))) is not None:
                    counts[zone] = new_counts[zone]
                    has_target = True
                else:
                    counts.pop(zone, None)
            if counts:
                fields[name] = counts
            else:
                fields.pop(name, None)
        elif _public_field(prior.fields, name):
            if _public_field(later.fields, name):
                fields[name] = later.fields[name]
                has_target = True
            else:
                fields.pop(name, None)
    return EntityRecord(prior.kind, fields) if has_target else None


def _card_cost_label(prior: EntityRecord, later: EntityRecord) -> EntityRecord | None:
    prior_description = prior.fields.get("description")
    if not isinstance(prior_description, dict):
        return None
    old_cost = prior_description.get("cost")
    new_cost = _member(later.fields.get("description"), "cost")
    if not isinstance(new_cost, dict) or any(
        not isinstance(public_value(_member(cost, "kind")), str)
        or _integer(public_value(_member(cost, "amount"))) is None
        for cost in (old_cost, new_cost)
    ):
        return None
    return EntityRecord(prior.kind, {**prior.fields, "description": {**prior_description, "cost": new_cost}})


def _paired_label(
    collection: str, prior: SceneEntity, later: SceneEntity, coverage: CombatLabelCoverage | None,
) -> EntityRecord | None:
    if collection == "enemies":
        scope = _LABEL_SCOPE["enemies"]
        if coverage is not None:
            scope &= coverage.fields.get(prior.address, _EMPTY_FIELDS)
        return _covered_label(prior.record, later.record, scope)
    return _card_cost_label(prior.record, later.record)


def _changed_potion_slot(
    acquisition: str, old: _Collection, new: _Collection,
    prior: dict[Hashable, int], later: dict[Hashable, int],
) -> EntityAddress | None:
    matched = False
    address = None
    for identity, index in later.items():
        new_definition = public_value(new.rows[index].record.fields.get("definition"))
        if new_definition != acquisition:
            continue
        previous = old.rows[prior[identity]] if identity in prior else None
        if previous is not None and public_value(previous.record.fields.get("definition")) == new_definition:
            continue
        if matched:
            return None
        matched = True
        if previous is not None and _public_field(previous.record.fields, "definition"):
            address = previous.address
    return address


def _scene_label(
    before: PolicyTransitionFrame, after: PolicyTransitionFrame, continuity: ArchiveContinuity,
    coverage: CombatLabelCoverage | None, known_relic_acquisition: str | None,
) -> DifferenceLabel | None:
    later_scene = after.scene.entity_at(EntityAddress("scene", 0))
    closes_combat = coverage.closes_combat if coverage is not None else None
    if (closes_combat is True and "battle" in before.scene.known_collections
            and "battle" not in after.scene.known_collections and later_scene is not None
            and _member(later_scene.record.fields.get("battle"), "state") == "not_applicable"):
        return DifferenceSymbol.CLOSE_COMBAT
    if (closes_combat is False and continuity.enemy_pairs
            and "battle" in before.scene.known_collections and "battle" in after.scene.known_collections):
        return DifferenceSymbol.IDLE
    if known_relic_acquisition is None or before.scene.scene_type not in ("shop", "rewards", "treasure"):
        return None
    inventory = "inventory.relics"
    origin = before._collections.get(inventory)
    destination = after._collections.get(inventory)
    if origin is None or destination is None:
        return None
    old_defs = [public_value(row.record.fields.get("definition")) for row in origin.rows]
    new_defs = [public_value(row.record.fields.get("definition")) for row in destination.rows]
    if not all(isinstance(definition, str) for definition in (*old_defs, *new_defs)):
        return None
    if known_relic_acquisition in old_defs:
        return None
    matches = [index for index, definition in enumerate(new_defs) if definition == known_relic_acquisition]
    if not matches and before.scene.scene_type == after.scene.scene_type:
        return DifferenceSymbol.IDLE
    if len(matches) == 1:
        record = destination.rows[matches[0]].record
        if "definition" in record.fields:
            return EntityRecord(record.kind, {"definition": record.fields["definition"]})
    return None


def transition_records(
    before: SceneRecords | PolicyTransitionFrame,
    after: SceneRecords | PolicyTransitionFrame,
    continuity: ArchiveContinuity = _NO_CONTINUITY,
    *,
    known_potion_acquisition: str | None = None,
    known_relic_acquisition: str | None = None,
    combat_coverage: CombatLabelCoverage | None = None,
    include_changes: bool = True,
    include_labels: bool = True,
) -> TransitionRecords:
    origin = before if isinstance(before, PolicyTransitionFrame) else PolicyTransitionFrame(before)
    destination = after if isinstance(after, PolicyTransitionFrame) else PolicyTransitionFrame(after)
    old_scene, new_scene = origin.scene, destination.scene
    changes: list[TransitionEdit] = []
    labels: dict[EntityAddress, DifferenceLabel] = {}
    ordered_pairs = {"hand": continuity.hand_pairs, "play": continuity.play_pairs, "enemies": continuity.enemy_pairs}
    if include_labels and continuity.removed_enemies:
        enemies = origin._collections["enemies"]
        for position in continuity.removed_enemies:
            labels[enemies.rows[position].address] = DifferenceSymbol.DELETE

    for collection in sorted(old_scene.known_collections | new_scene.known_collections):
        old, new = origin._collections.get(collection), destination._collections.get(collection)
        pairs = ordered_pairs.get(collection)
        if pairs is not None and old is not None and new is not None:
            if include_labels:
                for old_position, new_position in pairs:
                    prior, later = old.rows[old_position], new.rows[new_position]
                    label = _paired_label(collection, prior, later, combat_coverage)
                    if label is not None:
                        labels[prior.address] = label
            if include_changes:
                removed = continuity.removed_enemies if collection == "enemies" else ()
                _ordered_changes(collection, old, new, pairs, removed, changes)
            continue
        can_align = True
        if collection in ("map", "map.nodes"):
            can_align = old_scene.map_layout is not None and (
                old_scene.map_layout is new_scene.map_layout or old_scene.map_layout == new_scene.map_layout
            )
        if not can_align or old is None or new is None or old.index is None or new.index is None:
            old_records = old.records if old is not None else None
            new_records = new.records if new is not None else None
            if include_changes and old_records != new_records:
                changes.append(CollectionChange(collection, old_records, new_records))
            continue

        acquired = None
        if include_labels and collection == "inventory.potion_slots" and known_potion_acquisition is not None:
            acquired = _changed_potion_slot(known_potion_acquisition, old, new, old.index, new.index)
        for identity, position in old.index.items():
            prior = old.rows[position]
            if identity not in new.index:
                if include_changes:
                    changes.append(EntityChange(prior.address, old.records[position], None))
                if include_labels and collection == "deck":
                    labels[prior.address] = DifferenceSymbol.DELETE
                continue
            next_position = new.index[identity]
            later = new.rows[next_position]
            if include_changes and old.records[position] != new.records[next_position]:
                changes.append(EntityChange(prior.address, old.records[position], new.records[next_position]))
            if not include_labels:
                continue
            scope = _LABEL_SCOPE.get(collection, _EMPTY_FIELDS)
            if collection == "inventory.potion_slots":
                old_fields, new_fields = prior.record.fields, later.record.fields
                if _public_field(old_fields, "definition") and _public_field(new_fields, "definition") and (
                    public_value(old_fields["definition"]) == public_value(new_fields["definition"])
                    or public_value(new_fields["definition"]) is None or prior.address == acquired
                ):
                    scope = frozenset({"definition"})
            if collection in ("combat", "battle") or (
                collection == "player" and not (_publicly_outside_combat(old_scene) and _publicly_outside_combat(new_scene))
            ):
                scope &= combat_coverage.fields.get(prior.address, _EMPTY_FIELDS) if combat_coverage else _EMPTY_FIELDS
            label = _covered_label(prior.record, later.record, scope)
            if label is not None:
                labels[prior.address] = label
        if include_changes:
            for identity, position in new.index.items():
                if identity not in old.index:
                    changes.append(EntityChange(new.rows[position].address, None, new.records[position]))

    if include_labels and "scene" in origin._collections:
        label = _scene_label(origin, destination, continuity, combat_coverage, known_relic_acquisition)
        if label is not None:
            labels[EntityAddress("scene", 0)] = label
    return TransitionRecords(tuple(changes), labels)


def difference_symbol_token(symbol: DifferenceSymbol) -> ModelToken:
    return ModelToken(EntityRecord("difference_symbol", {"symbol": symbol.value}))


def history_difference_tokens(changes: TransitionRecords) -> tuple[ModelToken, ...]:
    tokens: list[ModelToken] = []
    for edit in changes.changes:
        if isinstance(edit, CollectionChange):
            summary = ModelToken(EntityRecord("difference.replace_collection", {
                "collection": edit.collection,
                "before": known(len(edit.before)) if edit.before is not None else "unavailable",
                "after": known(len(edit.after)) if edit.after is not None else "unavailable",
            }))
            tokens.append(summary)
            tokens.extend(_history_members(edit.before, edit.collection, "before"))
            tokens.extend(_history_members(edit.after, edit.collection, "after"))
        else:
            fields: JSONObject = {"collection": edit.address.collection}
            if edit.address.collection == "play" and edit.before is None:
                fields["position"] = edit.address.index
            location = TokenComponent(EntityRecord(edit.kind, fields))
            components = [location]
            effects: list[ModelToken] = []
            for record, role in ((edit.before, "before"), (edit.after, "after")):
                if record is not None:
                    entity, related = _history_entity(record, role, location)
                    components.append(entity)
                    effects.extend(related)
            tokens.append(ModelToken(components=tuple(components)))
            tokens.extend(effects)
    return tuple(tokens)


def _history_members(
    records: tuple[EntityRecord, ...] | None, collection: str, role: str,
) -> list[ModelToken]:
    tokens: list[ModelToken] = []
    for index, record in enumerate(records or ()):
        fields: JSONObject = {"collection": collection}
        if collection == "play":
            fields["position"] = index
        location = TokenComponent(EntityRecord("difference.collection_member", fields), role)
        member, effects = _history_entity(record, role, location)
        tokens.append(ModelToken(components=(location, member)))
        tokens.extend(effects)
    return tokens


def _history_entity(
    record: EntityRecord, role: str, location: TokenComponent,
) -> tuple[TokenComponent, list[ModelToken]]:
    powers = public_value(record.fields.get("powers"))
    if record.kind not in ("enemy", "pet") or not isinstance(powers, list):
        return TokenComponent(record, role, scene_row=True), []
    member = TokenComponent(EntityRecord(record.kind, {
        **record.fields, "powers": {"state": "known"}, "power_count": len(powers),
    }), role)
    owner_reference: TokenComponent | None = None
    effects = []
    for effect in powers:
        kind, fields = _member(effect, "entity_kind"), _member(effect, "fields")
        if isinstance(kind, str) and isinstance(fields, dict):
            if owner_reference is None:
                owner_reference = TokenComponent(member.record, "owner")
            effect_component = TokenComponent(EntityRecord(kind, fields), role, scene_row=True)
            effects.append(ModelToken(components=(location, owner_reference, effect_component)))
    return member, effects


@dataclass(frozen=True, slots=True, weakref_slot=True)
class PolicyTrainingStep:
    scene: SceneRecords
    space: ActionSpace
    action: CompleteAction
    action_tokens: tuple[ModelActionToken, ...]
    history_tokens: tuple[ModelToken, ...]
    targets: dict[EntityAddress, ModelToken]
    decision_ref: DecisionRef | None = field(default=None, compare=False, repr=False)
    scene_keys: tuple[bytes, ...] | None = field(default=None, compare=False, repr=False)

    @classmethod
    def from_transition(
        cls,
        before: SceneRecords | PolicyTransitionFrame,
        after: SceneRecords | PolicyTransitionFrame,
        space: ActionSpace,
        action: CompleteAction,
        continuity: ArchiveContinuity = _NO_CONTINUITY,
        *,
        settled: SettledHistoryTokens | None = None,
        decision_ref: DecisionRef | None = None,
        scene_keys: tuple[bytes, ...] | None = None,
    ) -> PolicyTrainingStep:
        scene = before.scene if isinstance(before, PolicyTransitionFrame) else before
        action_tokens = settled.action if settled is not None else settled_action_tokens(scene, space, action)
        acquisition = _known_acquisition(action, scene)
        changes = transition_records(
            before, after, continuity,
            known_potion_acquisition=acquisition[1] if acquisition is not None and acquisition[0] == "potion" else None,
            known_relic_acquisition=acquisition[1] if acquisition is not None and acquisition[0] == "relic" else None,
            include_changes=settled is None,
        )
        history = settled.history if settled is not None else _history_tokens(action_tokens, changes)
        targets = {
            address: difference_symbol_token(label) if isinstance(label, DifferenceSymbol) else
            ModelToken(components=(TokenComponent(label, scene_row=True),))
            for address, label in changes.labels.items()
        }
        return cls(scene, space, action, action_tokens, history, targets, decision_ref, scene_keys)


def settled_action_tokens(
    scene: SceneRecords, space: ActionSpace, action: CompleteAction,
) -> tuple[ModelActionToken, ...]:
    binding = space.root_and_tokens_for(action)
    if binding is None:
        raise ModelInputError("Settled action has no legal root in its original observation")
    root, tokens = binding
    return complete_action_features(tokens, scene, ordered=space.is_ordered(root))


@dataclass(frozen=True, slots=True)
class SettledHistoryTokens:
    action: tuple[ModelActionToken, ...]
    history: tuple[ModelToken, ...]


def prepare_settled_history(
    before: SceneRecords | PolicyTransitionFrame,
    after: SceneRecords | PolicyTransitionFrame,
    space: ActionSpace,
    action: CompleteAction,
    continuity: ArchiveContinuity,
) -> SettledHistoryTokens:
    scene = before.scene if isinstance(before, PolicyTransitionFrame) else before
    tokens = settled_action_tokens(scene, space, action)
    changes = transition_records(before, after, continuity, include_labels=False)
    return SettledHistoryTokens(tokens, _history_tokens(tokens, changes))


def _history_tokens(
    action: tuple[ModelActionToken, ...], changes: TransitionRecords,
) -> tuple[ModelToken, ...]:
    return tuple(feature.token for feature in action) + history_difference_tokens(changes)


def _known_acquisition(action: CompleteAction, scene: SceneRecords) -> tuple[str, str] | None:
    if action.operation == "buy":
        reference = action.shop_entry
    elif action.operation == "take_reward":
        reference = action.reward
    else:
        return None
    if reference is None:
        raise ModelInputError("An acquisition requires its published item")
    record = scene.entity(reference).record
    kind = record.fields.get("kind")
    definition = public_value(record.fields.get("definition"))
    if isinstance(kind, str) and isinstance(definition, str):
        return kind, definition
    return None
