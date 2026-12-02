"""Read the revision-owned public domains from length-delimited Protobuf replies."""

from __future__ import annotations

import re
from base64 import b64encode
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import chain
from math import isfinite
from struct import unpack_from
from threading import Lock
from types import MappingProxyType
from weakref import WeakValueDictionary

import numpy as np
from protobuf import DescFieldValueList, Message
from protobuf.wkt import Struct

from autospire.engine.card_parameters import (
    CardParameter,
    ObservationProjectionError,
    read_card_column_values,
)

from . import public_decision_pb as wire
from .combat_action_pb import CombatActionIr
from .json_types import JSONObject, JSONValue
from .recipe_wire import RecipeWireReply
from .recipes import RecipeError


class TypedPublicationError(ValueError):
    """A typed publication does not satisfy the native reply contract."""


@dataclass(frozen=True, slots=True, eq=False, weakref_slot=True)
class PublicColumnBlock:
    """Shared read-only numeric buffers independent of their live IPC asset."""

    kind: str
    identity: bytes
    numeric: Mapping[str, np.ndarray]

    @property
    def nbytes(self) -> int:
        return sum(array.nbytes for array in self.numeric.values())


_COLUMN_BUFFERS: WeakValueDictionary[tuple[str, bytes], PublicColumnBlock] = WeakValueDictionary()
_COLUMN_BUFFERS_LOCK = Lock()


def public_column_residency() -> JSONObject:
    """Count live exact buffers once for a diagnostic snapshot."""
    with _COLUMN_BUFFERS_LOCK:
        blocks = tuple(_COLUMN_BUFFERS.values())
    return {"blocks": len(blocks), "numeric_bytes": sum(block.nbytes for block in blocks)}


def _share_column_block(
    kind: str, identity: bytes, read: Callable[[], dict[str, np.ndarray]],
) -> PublicColumnBlock:
    # Reply decoders for separate engines may install the same content on
    # different threads. Only an asset installation consults this index.
    key = (kind, identity)
    with _COLUMN_BUFFERS_LOCK:
        if (block := _COLUMN_BUFFERS.get(key)) is None:
            block = PublicColumnBlock(kind, identity, MappingProxyType(read()))
            _COLUMN_BUFFERS[key] = block
    return block


def _column_block(kind: str, identity: bytes, **buffers: tuple[str, bytes]) -> PublicColumnBlock:
    # Each NumPy view owns its backing bytes. The typed asset can release its
    # decoded Protobuf and metadata when no live publication needs them.
    return _share_column_block(kind, identity,
                               lambda: {name: np.frombuffer(data, dtype=dtype) for name, (dtype, data) in buffers.items()})


_FIELDS = {message.name: {field.number: field for field in message.fields} for message in wire.desc().messages}
_MARKERS = {"null_fields", "empty_fields"}
_CARD_COLUMNS = frozenset({"parameter_columns_v1"})
_MISSING_FIELD = object()


def _present(message: Message, *, excluding: frozenset[str] = frozenset()) -> Iterator[tuple[str, object]]:
    fields = _FIELDS[type(message).__name__]
    nulls = getattr(message, "null_fields", ())
    empties = getattr(message, "empty_fields", ())
    numbers = set(nulls) | set(empties)
    if len(numbers) != len(nulls) + len(empties):
        raise TypedPublicationError("Duplicate public field presence marker")
    for number in nulls:
        field = fields.get(number)
        if field is None or field.name in _MARKERS or field in message:
            raise TypedPublicationError("Conflicting or unknown null public field")
        if field.name not in excluding:
            yield field.name, None
    for number in empties:
        field = fields.get(number)
        if field is None or field.name in _MARKERS or field in message or not isinstance(field.value, DescFieldValueList):
            raise TypedPublicationError("Conflicting or unknown empty public list")
        if field.name not in excluding:
            yield field.name, []
    for field in message:
        if field.name not in _MARKERS and field.name not in excluding:
            yield field.name, message[field]


def _decoded(value: object) -> JSONValue:
    match value:
        case None | bool() | int() | str():
            return value
        case float() if isfinite(value):
            return value
        case list():
            return [_decoded(item) for item in value]
        case wire.PublicCommand():
            return {"cmd": "action", **_row(value)}
        case wire.MoveParameter():
            argument = value.argument
            if argument is None or not value.role:
                raise TypedPublicationError("Public action parameter lacks its role or argument")
            return {"role": value.role, "ref" if argument.field == "ref" else "value": argument.value}
        case wire.ExecutionProgress():
            change = value.change
            if change is None:
                raise TypedPublicationError("Missing native progress branch")
            if change.field == "zero":
                return 0
            return {"floors_by_act": list(change.value.floors_by_act), "bosses_by_act": list(change.value.bosses_by_act)}
        case wire.PublicDisclosure():
            row = _row(value)
            if "speech_source" in row:
                if "source" in row:
                    raise TypedPublicationError("Duplicate native disclosure source")
                row["source"] = row.pop("speech_source")
            return row
        case wire.DecimalStats() | wire.ExactStats():
            return {key: _decoded(item) for key, item in value.values.items()}
        case wire.OptionalText():
            return value.value if value.has_field("value") else None
        case wire.CardParameters():
            return {
                "name": list(value.name), "type": list(value.type), "field": list(value.field),
                "tags": b64encode(value.tags).decode("ascii"),
                "target": [_decoded(item) for item in value.target], "value": [_decoded(item) for item in value.value],
            }
        case Message():
            return _row(value)
        case _:
            raise TypedPublicationError("Invalid public field value")


def _row(message: Message) -> JSONObject:
    return {name: _decoded(value) for name, value in _present(message)}


def _layout_digest(layout: wire.MapLayout) -> bytes:
    return _column_identity(b"autospire.map_columns.v1\0", layout)


MAP_ANCIENT_ICONS = frozenset(("EVENT.NEOW", "EVENT.DARV", "EVENT.NONUPEIPE", "EVENT.OROBAS",
                               "EVENT.PAEL", "EVENT.TANX", "EVENT.TEZCATARA", "EVENT.VAKUU"))


@dataclass(frozen=True, slots=True)
class _MapDefinition:
    refs: tuple[str, ...]
    kinds: tuple[str, ...]
    encounters: tuple[str, ...]
    ancients: tuple[str, ...]
    block: PublicColumnBlock
    _projections: dict[int, tuple[JSONObject, tuple[JSONObject, ...]]] = field(default_factory=dict, compare=False)
    _lock: Lock = field(default_factory=Lock, compare=False)

    def projection(self, act: int) -> tuple[JSONObject, tuple[JSONObject, ...]]:
        with self._lock:
            if act in self._projections:
                return self._projections[act]
            numeric = self.block.numeric
            rows, cols = numeric["row"], numeric["col"]
            positions: tuple[JSONObject, ...] = tuple(
                {"row": int(row), "col": int(col)} for row, col in zip(rows, cols, strict=True)
            )
            child_start = 0
            nodes: list[JSONValue] = []
            for position, kind, encounter, icon, end in zip(
                positions, self.kinds, self.encounters, self.ancients, numeric["child_end"], strict=True,
            ):
                node: JSONObject = {
                    "position": position, "kind": {"state": "known", "value": kind},
                    "children": [positions[index] for index in numeric["child"][child_start:end]],
                    "encounter": {"state": "known", "value": encounter} if encounter else {
                        "state": "not_provided" if kind == "Boss" else "not_applicable",
                    },
                }
                if kind == "Ancient":
                    node["ancient_icon_id"] = {"state": "known", "value": icon} if icon else {"state": "not_provided"}
                nodes.append(node)
                child_start = end
            layout: JSONObject = {"kind": "inline", "value": {"act": act, "nodes": nodes}}
            self._projections[act] = projection = (layout, positions)
            return projection


@dataclass(frozen=True, slots=True)
class _Map:
    _definition: _MapDefinition = field(compare=False)
    identity: bytes
    visited: frozenset[int]
    current: int | None
    quest_markers: frozenset[int]

    def action_rows(self) -> Iterator[Mapping[str, JSONValue]]:
        numeric = self._definition.block.numeric
        for ref, row, col in zip(self._definition.refs, numeric["row"], numeric["col"], strict=True):
            yield {"ref": ref, "row": int(row), "col": int(col)}

    def rows(self) -> list[JSONValue]:
        layout = self._definition
        refs, numeric = layout.refs, layout.block.numeric
        children = numeric["child"]
        result: list[JSONValue] = []
        first_child = 0
        for index, (ref, kind, row, col, child_end, encounter, ancient) in enumerate(zip(
            refs, layout.kinds, numeric["row"], numeric["col"], numeric["child_end"], layout.encounters,
            layout.ancients, strict=True,
        )):
            node: JSONObject = {"ref": ref, "kind": kind, "row": int(row), "col": int(col),
                                "visited": index in self.visited, "current": index == self.current,
                                "quest_marker_visible": index in self.quest_markers,
                                "children": [refs[child] for child in children[first_child:child_end]]}
            first_child = child_end
            if encounter:
                node["encounter_id"] = encounter
            if ancient:
                node["ancient_icon_id"] = ancient
            result.append(node)
        return result

    def projection(self, act: int) -> JSONObject:
        if not self._definition.refs:
            return {"state": "not_provided"}
        layout, positions = self._definition.projection(act)
        return {"state": "known", "value": {
            "layout": layout,
            "current": {"state": "known", "value": positions[self.current] if self.current is not None else None},
            "visited": {"state": "known", "value": [positions[index] for index in sorted(self.visited)]},
            "quest_markers": {"state": "known", "value": [positions[index] for index in sorted(self.quest_markers)]},
        }}

    def diagnostic_choices(self, moves: Sequence[wire.LegalMove]) -> list[JSONValue]:
        layout = self._definition
        kinds = dict(zip(layout.refs, layout.kinds, strict=True))
        choices: list[JSONValue] = []
        for move in moves:
            command = move.command
            if command is None or command.action != "select_map_node":
                continue
            args = command.args
            parameter = move.parameters[0].argument if len(move.parameters) == 1 else None
            if (args is None or not args.has_field("col") or not args.has_field("row")
                    or parameter is None or parameter.field != "ref" or parameter.value not in kinds):
                raise TypedPublicationError("Public map move lacks its map node")
            choices.append({"col": args.col, "row": args.row, "type": kinds[parameter.value]})
        return choices


class _MapLayouts:
    """Per-process layout identities with a retained current layout."""

    def __init__(self) -> None:
        self._layouts: dict[bytes, _MapDefinition] = {}
        self._last: bytes | None = None

    def reset(self) -> None:
        self._layouts.clear()
        self._last = None

    def install(self, identity: bytes, layout: wire.MapLayout | None) -> None:
        if layout is None or len(identity) != 32 or _layout_digest(layout) != identity:
            raise TypedPublicationError("Public map layout identity mismatch")
        if identity in self._layouts:
            raise TypedPublicationError("Repeated public map layout installation")
        refs, rows, cols = layout.refs, layout.rows, layout.cols
        child_ends, children = layout.child_ends, layout.children
        count = len(refs)
        positions = tuple(zip(rows, cols, strict=False))
        if ({len(values) for values in (layout.kinds, rows, cols, child_ends, layout.encounter_ids,
                layout.ancient_icon_ids)} != {count} or not all(refs) or len(set(refs)) != count
                or not all(layout.kinds)
                or len(set(positions)) != count or any(not (0 <= y < 18 and 0 <= x < 7) for y, x in positions)
                or child_ends != sorted(child_ends) or (child_ends[-1] if child_ends else 0) != len(children)
                or any(child >= count for child in children)):
            raise TypedPublicationError("Invalid public map column layout")
        icons = [(kind, row, icon) for kind, row, icon in zip(layout.kinds, rows, layout.ancient_icon_ids, strict=True) if icon]
        if len(icons) > 1 or any(kind != "Ancient" or row != 0 or icon not in MAP_ANCIENT_ICONS for kind, row, icon in icons):
            raise TypedPublicationError("Invalid Ancient starting map icon")
        # Repeated Protobuf integers are decoded by the runtime. Freeze a
        # contiguous snapshot once for all borrowers of this installed layout.
        texts = (tuple(refs), tuple(layout.kinds), tuple(layout.encounter_ids), tuple(layout.ancient_icon_ids))
        self._layouts[identity] = _MapDefinition(*texts, _column_block("map_layout", identity,
            row=("<i4", np.asarray(rows, dtype="<i4").tobytes()), col=("<i4", np.asarray(cols, dtype="<i4").tobytes()),
            child_end=("<u4", np.asarray(child_ends, dtype="<u4").tobytes()), child=("<u4", np.asarray(children, dtype="<u4").tobytes()),
        ))

    def resolve(self, state: wire.PublicMap) -> _Map:
        identity = state.layout_id
        definition = self._layouts.get(identity)
        if definition is None:
            raise TypedPublicationError("Unresolved public map layout")
        size = len(definition.refs)
        current = state.current if state.has_field("current") else None

        def indices(values: Sequence[int]) -> frozenset[int]:
            items = frozenset(values)
            if len(items) != len(values) or any(item >= size for item in items):
                raise TypedPublicationError("Invalid public map node indices")
            return items

        if current is not None and current >= size:
            raise TypedPublicationError("Invalid current map node index")
        result = _Map(definition, identity, indices(state.visited), current, indices(state.quest_markers))
        self._last = identity
        return result

    def finish_reply(self) -> None:
        if self._last is not None:
            self._layouts = {self._last: self._layouts[self._last]}


_CRYSTAL_EDGE = 11
_CRYSTAL_COUNT = _CRYSTAL_EDGE**2
_CRYSTAL_KINDS = (None, "empty", "gold", "potion", "card", "relic", "curse")


def _column_identity(domain: bytes, value: Message | bytes) -> bytes:
    digest = sha256(domain)
    digest.update(value if isinstance(value, bytes) else value.to_binary())
    return digest.digest()


@dataclass(frozen=True, slots=True)
class _CrystalCellValues:
    hidden: bytes
    kinds: bytes
    rarities: tuple[str, ...]
    big_gold: bytes
    block: PublicColumnBlock


@dataclass(frozen=True, slots=True)
class CrystalColumns:
    """A board borrows both buffers after their identities and layout are checked."""

    references: tuple[str, ...]
    layout_block: PublicColumnBlock
    _cells: _CrystalCellValues
    divinations_remaining: int
    visibility_source: str

    def matches_hidden(self, ref: str, x: int, y: int) -> bool:
        row = y * _CRYSTAL_EDGE + x
        return self.references[row] == ref and bool(self._cells.hidden[row])

    def diagnostic_rows(self) -> list[JSONValue]:
        return [
            {"ref": ref, "x": i % _CRYSTAL_EDGE, "y": i // _CRYSTAL_EDGE,
             "hidden": bool(self._cells.hidden[i]), "visible_item_kind": _CRYSTAL_KINDS[self._cells.kinds[i]],
             "visible_rarity": self._cells.rarities[i] or None,
             "visible_big_gold": (None, False, True)[self._cells.big_gold[i]]}
            for i, ref in enumerate(self.references)
        ]

    def project(self) -> JSONObject:
        cells: list[JSONValue] = []
        for index, hidden in enumerate(self._cells.hidden):
            cell: JSONObject = {"x": index % _CRYSTAL_EDGE, "y": index // _CRYSTAL_EDGE,
                                "visibility": "hidden" if hidden else "revealed"}
            if not hidden:
                kind = _CRYSTAL_KINDS[self._cells.kinds[index]]
                if kind is None:
                    cell["item"] = {"state": "unknown"}
                else:
                    item: JSONObject = {"kind": kind}
                    if kind == "gold":
                        item["big_gold"] = {"state": "known", "value": self._cells.big_gold[index] == 2}
                    elif kind in ("potion", "card"):
                        item["rarity"] = {"state": "known", "value": self._cells.rarities[index]}
                    cell["item"] = {"state": "known", "value": item}
            cells.append(cell)
        return {"grid_width": _CRYSTAL_EDGE, "grid_height": _CRYSTAL_EDGE, "cells": cells,
                "divinations_remaining": {"state": "known", "value": self.divinations_remaining}}


class _CrystalBoards:
    def __init__(self) -> None:
        self._layouts: dict[bytes, tuple[tuple[str, ...], PublicColumnBlock]] = {}
        self._cells: dict[bytes, _CrystalCellValues] = {}

    def reset(self) -> None:
        self._layouts.clear()
        self._cells.clear()

    def receive(self, reply: wire.PublicReply) -> None:
        for asset in reply.crystal_layouts:
            layout = asset.layout
            identity = asset.layout_id
            if (layout is None or identity in self._layouts
                    or identity != _column_identity(b"autospire.crystal_layout.v1\0", layout)
                    or len(layout.refs) != _CRYSTAL_COUNT or len(set(layout.refs)) != _CRYSTAL_COUNT
                    or not all(layout.refs)):
                raise TypedPublicationError("Invalid crystal layout asset")
            refs = tuple(layout.refs)
            self._layouts[identity] = refs, _column_block("crystal_layout", identity)
        for asset in reply.crystal_cells:
            state, identity = asset.cells, asset.cells_id
            if (state is None or identity in self._cells
                    or identity != _column_identity(b"autospire.crystal_cells.v1\0", state)
                    or {len(state.hidden), len(state.item_kind), len(state.big_gold), len(state.rarity)} != {_CRYSTAL_COUNT}):
                raise TypedPublicationError("Invalid crystal cell asset identity or dimensions")
            for hidden, kind, rarity, gold in zip(state.hidden, state.item_kind, state.rarity, state.big_gold, strict=True):
                if (hidden > 1 or kind >= len(_CRYSTAL_KINDS) or gold > 2 or (hidden and kind)
                        or bool(rarity) != (kind in (3, 4)) or bool(gold) != (kind == 2)):
                    raise TypedPublicationError("Invalid crystal cell column value")
            hidden, kinds, rarities, big_gold = state.hidden, state.item_kind, tuple(state.rarity), state.big_gold
            block = _column_block("crystal_cells", identity,
                                  hidden=("u1", hidden), item_kind=("u1", kinds), big_gold=("u1", big_gold))
            self._cells[identity] = _CrystalCellValues(hidden, kinds, rarities, big_gold, block)

    def resolve(self, decision: wire.PublicDecision) -> CrystalColumns | None:
        board, context = decision.crystal_board, decision.crystal_context
        if board is None:
            if context is not None or decision.minigame == "crystal_sphere":
                raise TypedPublicationError("Missing crystal board references")
            return None
        if (decision.decision != "event_choice" or decision.minigame != "crystal_sphere" or context is None
                or context.grid_width != _CRYSTAL_EDGE or context.grid_height != _CRYSTAL_EDGE
                or not context.has_field("divinations_remaining") or context.divinations_remaining < 0
                or context.null_fields or context.cell_visibility_source not in ("native_mask_border_clipped", "fully_revealed_items")):
            raise TypedPublicationError("Invalid crystal board context")
        layout, state = self._layouts.get(board.layout_id), self._cells.get(board.cells_id)
        if layout is None or state is None:
            raise TypedPublicationError("Unknown crystal board reference")
        if context.cell_visibility_source == "fully_revealed_items" and 1 in state.kinds:
            raise TypedPublicationError("Crystal board lacks a visibility mask for a known empty cell")
        references, layout_block = layout
        return CrystalColumns(references, layout_block, state, context.divinations_remaining, context.cell_visibility_source)


class PublicAssets:
    """The assets the producer may address during this process's current epoch."""

    def __init__(self) -> None:
        self._epoch = 0
        self.maps = _MapLayouts()
        self.crystal = _CrystalBoards()
        self.enemies = _EnemyAssets()
        self.cards = _CardAssets()
        self.entities = _SceneEntityAssets()

    def begin_reply(self, reply: wire.PublicReply, *, control: bool) -> None:
        epoch = reply.public_column_epoch
        if control:
            if (epoch or reply.layouts or reply.crystal_layouts or reply.crystal_cells or reply.enemy_columns
                    or reply.card_definitions or reply.card_columns or reply.scene_entity_columns):
                raise TypedPublicationError("Control reply cannot carry a public column epoch or assets")
            return
        if not epoch or epoch < self._epoch:
            raise TypedPublicationError("Stale or missing public column epoch")
        if epoch != self._epoch:
            self._epoch = epoch
            self.maps.reset()
            self.crystal.reset()
            self.enemies.reset()
            self.cards.reset()
            self.entities.reset()
        self.crystal.receive(reply)
        self.enemies.receive(reply)
        self.cards.receive(reply)
        self.entities.receive(reply)
        for installed in reply.layouts:
            self.maps.install(installed.layout_id, installed.layout)


@dataclass(frozen=True, slots=True)
class _EnemyColumns:
    _facts: wire.EnemyColumns
    block: PublicColumnBlock

    def iter_rows(self) -> Iterator[Mapping[str, JSONValue]]:
        facts = self._facts
        held_cards = iter(facts.held_cards)
        intent_start = cue_start = 0
        for index, presence in enumerate(facts.presence):
            yield _EnemyColumnRow(self, index, presence, intent_start, cue_start,
                                  next(held_cards) if presence & 64 else None)
            intent_start = facts.intent_ends[index]
            cue_start = facts.cue_ends[index]

    def rows(self) -> list[JSONValue]:
        facts = self._facts
        refs, indices, kinds, slots, visibility = facts.refs, facts.indices, facts.kinds, facts.slots, facts.hp_visibility
        hp, max_hp, block = (self.block.numeric[name] for name in ("hp", "max_hp", "block"))
        intents, intent_ends, cues, cue_ends = facts.intents, facts.intent_ends, facts.cues, facts.cue_ends
        held_cards = iter(facts.held_cards)
        rows: list[JSONValue] = []
        intent_start = cue_start = 0
        for row, presence in enumerate(facts.presence):
            intent_end, cue_end = intent_ends[row], cue_ends[row]
            fields: JSONObject = {
                "ref": refs[row], "index": indices[row], "kind": kinds[row] if presence & 1 else None,
                "slot": slots[row] if presence & 2 else None, "hp_visibility": visibility[row],
                "hp": int(hp[row]) if presence & 4 else None,
                "max_hp": int(max_hp[row]) if presence & 8 else None,
                "block": int(block[row]),
                "intents": [_row(intent) for intent in intents[intent_start:intent_end]] if presence & 16 else None,
            }
            if presence & 32:
                fields["lethal_cues"] = list(cues[cue_start:cue_end])
            if presence & 64:
                fields["held_card_faces"] = _row(next(held_cards))
            rows.append(fields)
            intent_start, cue_start = intent_end, cue_end
        return rows


_ENEMY_FIELDS = ("ref", "index", "kind", "slot", "hp_visibility", "hp", "max_hp", "block", "intents")


@dataclass(frozen=True, slots=True)
class _EnemyColumnRow(Mapping[str, JSONValue]):
    columns: _EnemyColumns
    index: int
    presence: int
    intent_start: int
    cue_start: int
    held_card: Message | None

    def get[T](self, name: str, default: T = None) -> JSONValue | T:
        facts = self.columns._facts
        index = self.index
        match name:
            case "ref":
                return facts.refs[index]
            case "index":
                return facts.indices[index]
            case "kind":
                return facts.kinds[index] if self.presence & 1 else None
            case "slot":
                return facts.slots[index] if self.presence & 2 else None
            case "hp_visibility":
                return facts.hp_visibility[index]
            case "hp" | "max_hp" | "block":
                present = 4 if name == "hp" else 8 if name == "max_hp" else 0
                return int(self.columns.block.numeric[name][index]) if not present or self.presence & present else None
            case "intents":
                return ([_row(intent) for intent in facts.intents[self.intent_start:facts.intent_ends[index]]]
                        if self.presence & 16 else None)
            case "lethal_cues" if self.presence & 32:
                return list(facts.cues[self.cue_start:facts.cue_ends[index]])
            case "held_card_faces" if self.held_card is not None:
                return _row(self.held_card)
        return default

    def __getitem__(self, name: str) -> JSONValue:
        value = self.get(name, _MISSING_FIELD)
        if value is _MISSING_FIELD:
            raise KeyError(name)
        return value

    def __iter__(self) -> Iterator[str]:
        yield from _ENEMY_FIELDS
        if self.presence & 32:
            yield "lethal_cues"
        if self.held_card is not None:
            yield "held_card_faces"

    def __contains__(self, name: object) -> bool:
        return name in _ENEMY_FIELDS or (name == "lethal_cues" and bool(self.presence & 32)) or (
            name == "held_card_faces" and self.held_card is not None
        )

    def __len__(self) -> int:
        return len(_ENEMY_FIELDS) + bool(self.presence & 32) + (self.held_card is not None)


class _EnemyAssets:
    """Only the latest engine decision may republish its installed enemy block."""

    def __init__(self) -> None:
        self._last: bytes | None = None
        self._columns: dict[bytes, _EnemyColumns] = {}

    def reset(self) -> None:
        self._columns.clear()
        self._last = None

    def receive(self, reply: wire.PublicReply) -> None:
        for entry in reply.enemy_columns:
            identity, facts = entry.columns_id, entry.columns
            if facts is None or identity in self._columns:
                raise TypedPublicationError("Missing or duplicate enemy columns")
            refs, indices, kinds, slots = facts.refs, facts.indices, facts.kinds, facts.slots
            hp, max_hp, block, presence = facts.hp, facts.max_hp, facts.block, facts.presence
            intent_ends, cue_ends = facts.intent_ends, facts.cue_ends
            intents_count, cues_count = len(facts.intents), len(facts.cues)
            count = len(refs)
            lengths = {len(values) for values in (indices, kinds, slots, facts.hp_visibility, presence, intent_ends, cue_ends)}
            if (lengths != {count} or len(hp) != 4 * count or len(max_hp) != 4 * count
                    or len(block) != 4 * count or len(set(refs)) != count or not all(refs)
                    or any(index > 0x7FFFFFFF for index in indices) or len(set(indices)) != count):
                raise TypedPublicationError("Invalid enemy column layout")
            previous_intent = previous_cue = held_count = 0
            for row, value in enumerate(presence):
                end_intent, end_cue = intent_ends[row], cue_ends[row]
                if (value & 128 or not previous_intent <= end_intent <= intents_count
                        or not previous_cue <= end_cue <= cues_count
                        or (not value & 16 and previous_intent != end_intent)
                        or (not value & 32 and previous_cue != end_cue)
                        or bool(value & 1) != bool(kinds[row]) or (not value & 2 and slots[row])
                        or (not value & 4 and unpack_from("<i", hp, 4 * row)[0])
                        or (not value & 8 and unpack_from("<i", max_hp, 4 * row)[0])):
                    raise TypedPublicationError("Invalid enemy column presence or child range")
                previous_intent, previous_cue = end_intent, end_cue
                held_count += bool(value & 64)
            if (previous_intent != intents_count or previous_cue != cues_count
                    or held_count != len(facts.held_cards)
                    or identity != _column_identity(b"autospire.enemy_columns.v1\0", facts)):
                raise TypedPublicationError("Invalid enemy column identity or child layout")
            block_view = _column_block("enemies", identity, hp=("<i4", hp), max_hp=("<i4", max_hp),
                                       block=("<i4", block), presence=("u1", presence))
            self._columns[identity] = _EnemyColumns(facts, block_view)

    def resolve(self, scene: wire.PublicScene) -> _EnemyColumns | None:
        self._last = scene.enemy_columns_id if scene.has_field("enemy_columns_id") else None
        if self._last is None:
            return None
        if self._last not in self._columns:
            raise TypedPublicationError("Unknown enemy column reference")
        return self._columns[self._last]

    def finish_reply(self) -> None:
        self._columns = {} if self._last is None else {self._last: self._columns[self._last]}


_CARD_INT_NAMES = ("index", "upgrade", "cost", "star_cost", "replay_count")
_CARD_BOOL_NAMES = ("can_play", "exhaust_on_next_play", "retain_this_turn", "sly_this_turn")
_CARD_FIELD_BITS = {name: 1 << index for index, name in enumerate((*_CARD_INT_NAMES, *_CARD_BOOL_NAMES))}
_CARD_ZONES = frozenset(("deck", "hand", "draw", "discard", "exhaust", "play", "offer"))


@dataclass(frozen=True, slots=True)
class _CardColumnRow(Mapping[str, JSONValue]):
    block: PublicColumnBlock
    index: int
    ref: str
    zone: str
    definition: JSONObject
    detail_fields: dict[str, object]
    known: int
    nulls: int

    def get[T](self, name: str, default: T = None) -> JSONValue | T:
        if name == "ref":
            return self.ref
        if name == "zone":
            return self.zone
        if name in self.definition:
            return self.definition[name]
        if name == "parameter_columns_v1":
            return None  # The trusted parameter table is read separately.
        if bit := _CARD_FIELD_BITS.get(name):
            if self.known & bit:
                if name in _CARD_INT_NAMES:
                    return int(self.block.numeric[name][self.index])
                return bool(int(self.block.numeric["flags"][self.index]) & (bit >> len(_CARD_INT_NAMES)))
            if self.nulls & bit:
                return None
        if name in self.detail_fields:
            return _decoded(self.detail_fields[name])
        return default

    def __getitem__(self, name: str) -> JSONValue:
        value = self.get(name, _MISSING_FIELD)
        if value is _MISSING_FIELD:
            raise KeyError(name)
        return value

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        return (name in ("ref", "zone", "parameter_columns_v1") or name in self.definition or name in self.detail_fields
                or bool((self.known | self.nulls) & _CARD_FIELD_BITS.get(name, 0)))

    def __iter__(self) -> Iterator[str]:
        yield "ref"
        yield "zone"
        yield "parameter_columns_v1"
        yield from self.definition
        yield from self.detail_fields
        present = self.known | self.nulls
        yield from (name for name, bit in _CARD_FIELD_BITS.items() if present & bit)

    def __len__(self) -> int:
        return 3 + len(self.definition) + len(self.detail_fields) + (self.known | self.nulls).bit_count()


@dataclass(frozen=True, slots=True)
class _CardColumns:
    refs: tuple[str, ...]
    zones: tuple[str, ...]
    definitions: tuple[JSONObject, ...]
    details: tuple[wire.CardDetail, ...]
    parameters: tuple[tuple[CardParameter, ...], ...]
    ref_set: frozenset[str]
    block: PublicColumnBlock
    model_rows: tuple[_CardColumnRow, ...]

    def kind(self, row: int) -> JSONValue:
        return self.definitions[self.block.numeric["definition_row"][row]].get("kind")

    def rows(self, *, diagnostic: bool = False) -> list[JSONValue]:
        result: list[JSONValue] = []
        numeric = self.block.numeric
        definition_rows, known, nulls, flags = (numeric[key] for key in ("definition_row", "known", "nulls", "flags"))
        values = tuple(numeric[name] for name in _CARD_INT_NAMES)
        for index, (ref, zone, detail) in enumerate(zip(self.refs, self.zones, self.details, strict=True)):
            active, absent, flag = int(known[index]), int(nulls[index]), int(flags[index])
            row: JSONObject = {"ref": ref, "zone": zone, **self.definitions[definition_rows[index]]}
            for bit, (name, column) in enumerate(zip(_CARD_INT_NAMES, values, strict=True)):
                if active & (1 << bit):
                    row[name] = int(column[index])
                elif absent & (1 << bit):
                    row[name] = None
            for bit, name in enumerate(_CARD_BOOL_NAMES):
                mask = 1 << (len(_CARD_INT_NAMES) + bit)
                if active & mask:
                    row[name] = bool(flag & (1 << bit))
                elif absent & mask:
                    row[name] = None
            if diagnostic:
                row.update(_row(detail))
            else:
                row.update((name, _decoded(value)) for name, value in _present(detail, excluding=_CARD_COLUMNS))
                row["parameter_columns_v1"] = None  # Resolved once when the card asset is installed.
            result.append(row)
        return result


@dataclass(frozen=True, slots=True)
class _CardScene:
    deck: _CardColumns
    current: _CardColumns

    def rows(self, *, diagnostic: bool = False) -> list[JSONValue]:
        return self.deck.rows(diagnostic=diagnostic) + self.current.rows(diagnostic=diagnostic)

    def location(self, row: int) -> tuple[_CardColumns, int]:
        if row < len(self.deck.refs):
            return self.deck, row
        row -= len(self.deck.refs)
        if row >= len(self.current.refs):
            raise TypedPublicationError("Invalid public card upgrade reference")
        return self.current, row

    def parameters_by_ref(self) -> dict[str, tuple[CardParameter, ...]]:
        return dict(chain(zip(self.deck.refs, self.deck.parameters, strict=True),
                          zip(self.current.refs, self.current.parameters, strict=True)))


class _CardAssets:
    """The current two card blocks and reusable definitions for this run."""

    def __init__(self) -> None:
        self._definitions: dict[bytes, JSONObject] = {}
        self._columns: dict[bytes, _CardColumns] = {}
        self._last: tuple[bytes, ...] = ()

    def reset(self) -> None:
        self._definitions.clear()
        self._columns.clear()
        self._last = ()

    def receive(self, reply: wire.PublicReply) -> None:
        for item in reply.card_definitions:
            identity, definition = item.definition_id, item.definition
            if (definition is None or identity in self._definitions
                    or identity != _column_identity(b"autospire.card_definition.v1\0", definition)):
                raise TypedPublicationError("Invalid or repeated card definition")
            self._definitions[identity] = _row(definition)
        for item in reply.card_columns:
            identity, data = item.columns_id, item.data
            if identity in self._columns or identity != _column_identity(b"autospire.card_columns.v1\0", data):
                raise TypedPublicationError("Invalid or repeated card column asset")
            try:
                facts = wire.CardColumns.from_binary(data)
            except ValueError as error:
                raise TypedPublicationError("Malformed card column asset") from error
            self._columns[identity] = self._read(identity, facts)

    def _read(self, identity: bytes, facts: wire.CardColumns) -> _CardColumns:
        refs, zones = tuple(facts.refs), tuple(facts.zones)
        definition_rows = facts.definition_rows
        ids = facts.definition_ids
        details = tuple(facts.details)
        count = len(refs)
        refs_set = frozenset(refs)
        ints = (facts.indices, facts.upgrades, facts.costs, facts.star_costs, facts.replay_counts)
        known, nulls, flags = facts.known, facts.nulls, facts.flags
        if ({len(zones), len(definition_rows), len(details), len(flags)} != {count}
                or len(refs_set) != count or not all(refs) or set(zones) - _CARD_ZONES
                or len(known) != 2 * count or len(nulls) != 2 * count
                or any(len(column) != 4 * count for column in ints)
                or len(set(ids)) != len(ids) or set(definition_rows) != set(range(len(ids)))):
            raise TypedPublicationError("Invalid card column layout")
        try:
            definitions = tuple(self._definitions[key] for key in ids)
        except KeyError as error:
            raise TypedPublicationError("Unknown card definition reference") from error
        parameters: list[tuple[CardParameter, ...]] = []
        for row, (zone, detail, flag) in enumerate(zip(zones, details, flags, strict=True)):
            active = unpack_from("<H", known, 2 * row)[0]
            absent = unpack_from("<H", nulls, 2 * row)[0]
            if (active & absent or (active | absent) > 0x1FF or flag & ~(active >> 5)
                    or any(not active & (1 << bit) and unpack_from("<i", column, 4 * row)[0]
                           for bit, column in enumerate(ints))):
                raise TypedPublicationError("Invalid card column presence")
            columns = detail.parameter_columns_v1
            if columns is None:
                raise TypedPublicationError("Public card lacks its parameter columns")
            try:
                row_parameters = read_card_column_values(
                    columns.name, columns.type, columns.field, columns.tags,
                    [item.value if item.has_field("value") else None for item in columns.target],
                    [item.value if item.has_field("value") else None for item in columns.value],
                )
            except ObservationProjectionError as error:
                raise TypedPublicationError(str(error)) from error
            if zone != "hand" and any(stat.scope.endswith("_preview") for stat in row_parameters):
                raise TypedPublicationError("Card parameter preview outside the public hand")
            parameters.append(row_parameters)
        frozen_parameters = tuple(parameters)
        block = _column_block(
            "cards", identity, known=("<u2", known), nulls=("<u2", nulls), flags=("u1", flags),
            definition_row=("<u4", np.asarray(definition_rows, dtype="<u4").tobytes()),
            **{name: ("<i4", column) for name, column in zip(_CARD_INT_NAMES, ints, strict=True)},
        )
        model_rows = tuple(_CardColumnRow(
            block, index, ref, zone, definitions[definition_rows[index]], dict(_present(detail, excluding=_CARD_COLUMNS)),
            int(block.numeric["known"][index]), int(block.numeric["nulls"][index]),
        ) for index, (ref, zone, detail) in enumerate(zip(refs, zones, details, strict=True)))
        return _CardColumns(refs, zones, definitions, details, frozen_parameters, refs_set, block, model_rows)

    def resolve(self, columns: wire.CardSceneColumns | None) -> _CardScene | None:
        if columns is None:
            self._last = ()
            return None
        self._last = (columns.deck_id, columns.current_id)
        try:
            deck, current = (self._columns[key] for key in self._last)
        except KeyError as error:
            raise TypedPublicationError("Unknown card scene column reference") from error
        if any(zone != "deck" for zone in deck.zones) or "deck" in current.zones or deck.ref_set & current.ref_set:
            raise TypedPublicationError("Card scene deck and current columns disagree")
        return _CardScene(deck, current)

    def finish_reply(self) -> None:
        self._columns = {key: self._columns[key] for key in self._last}


type _SceneEntityFacts = (
    wire.PowerColumns | wire.PotionColumns | wire.PetColumns | wire.RelicColumns | wire.OrbColumns
    | wire.RewardColumns | wire.ChoiceColumns | wire.CandidateColumns | wire.RetainedEnemyBodyColumns
)


@dataclass(frozen=True, slots=True)
class _SceneEntityFamily:
    section: str
    message: type[_SceneEntityFacts]
    strings: tuple[str, ...]
    integers: tuple[str, ...]
    flags: tuple[str, ...] = ()
    lists: tuple[str, ...] = ()
    objects: tuple[str, ...] = ()
    mask_dtype: str = "u1"


_SCENE_ENTITY_FAMILIES = {
    wire.InstalledSceneEntityColumns.Family.POWER: _SceneEntityFamily(
        "effects", wire.PowerColumns, ("ref", "kind", "owner", "stack_type", "power_type"), ("amount",), lists=("stats",),
    ),
    wire.InstalledSceneEntityColumns.Family.POTION: _SceneEntityFamily(
        "potions", wire.PotionColumns, ("ref", "kind", "target_type", "usage"), ("index", "slot"),
        lists=("stats",), objects=("holder_hover_tips",),
    ),
    wire.InstalledSceneEntityColumns.Family.PET: _SceneEntityFamily(
        "pets", wire.PetColumns, ("ref", "kind", "hp_visibility"), ("hp", "max_hp", "block"),
        flags=("alive",), lists=("lethal_cues",),
    ),
    wire.InstalledSceneEntityColumns.Family.RELIC: _SceneEntityFamily(
        "relics", wire.RelicColumns, ("ref", "kind", "status"), ("counter",),
        flags=("wax", "melted"), lists=("stats",), objects=("inspection_title",),
    ),
    wire.InstalledSceneEntityColumns.Family.ORB: _SceneEntityFamily(
        "orbs", wire.OrbColumns, ("ref", "kind", "numeric_labels"), ("position", "passive", "evoke"),
        flags=("activation_glow",), objects=("hover_tip",),
    ),
    wire.InstalledSceneEntityColumns.Family.REWARD: _SceneEntityFamily(
        "rewards", wire.RewardColumns, ("ref", "kind", "model_id", "card", "icon_variant", "display_text"),
        ("index", "amount"), flags=("enabled",), objects=("potion_hover_tips", "inspection_title"), mask_dtype="<u2",
    ),
    wire.InstalledSceneEntityColumns.Family.CHOICE: _SceneEntityFamily(
        "choices", wire.ChoiceColumns, ("ref", "kind", "action", "context", "event_id", "page_key", "option_key",
                                       "offer_kind", "definition_id", "argument", "card", "title", "description", "tool", "cell_ref"),
        ("index", "price"), flags=("enabled", "used", "lethal_warning"), lists=("stats",),
        objects=("card_argument", "potion_hover_tips", "hover_tips"), mask_dtype="<u4",
    ),
    wire.InstalledSceneEntityColumns.Family.CANDIDATE: _SceneEntityFamily(
        "candidates", wire.CandidateColumns, ("ref", "kind", "after_selected"), ("index",), lists=("cards",),
    ),
    wire.InstalledSceneEntityColumns.Family.ALTERNATIVE: _SceneEntityFamily(
        "alternatives", wire.CandidateColumns, ("ref", "kind", "after_selected"), ("index",), lists=("cards",),
    ),
    wire.InstalledSceneEntityColumns.Family.RETAINED_ENEMY_BODY: _SceneEntityFamily(
        "retained_enemy_bodies", wire.RetainedEnemyBodyColumns, ("ref", "kind", "slot"), (),
    ),
}
_RETAINED_BODY_SOURCE = "native_visible_body_v1"
_RETAINED_BODY_KIND = re.compile(r"MONSTER\.[A-Z][A-Z0-9_]*")
_PROMPT_SECTIONS = frozenset(("candidates", "alternatives"))
_ALWAYS_PUBLISHED_SECTIONS = frozenset(("effects", "potions", "pets", "relics", "orbs"))
_PHASE_SECTIONS = {
    "rewards": frozenset(("reward_screen", "treasure")),
    "choices": frozenset(("shop", "event_choice", "rest_site", "reward_screen")),
}
_SCENE_ENTITY_BITS = {
    family.section: {
        field.name: 1 << (field.number - 1) for field in _FIELDS[family.message.__name__].values()
        if field.name != "presence"
    }
    for family in _SCENE_ENTITY_FAMILIES.values()
}


type EntityProjector = Callable[[Mapping[str, JSONValue], bool], JSONValue]


@dataclass(frozen=True, slots=True)
class ProjectedEntityColumns:
    block: PublicColumnBlock
    rows: list[JSONValue]
    model_keys: dict[tuple[int, str], bytes] = field(default_factory=dict, compare=False)


@dataclass(frozen=True, slots=True)
class _EntityColumnRow(Mapping[str, JSONValue]):
    columns: _SceneEntityColumns
    bits: dict[str, int]
    index: int
    known: int
    nulls: int
    empty: int
    children: dict[str, Message]

    def get[T](self, name: str, default: T = None) -> JSONValue | T:
        bit = self.bits.get(name, 0)
        if self.known & bit:
            if name in self.columns.texts:
                return self.columns.texts[name][self.index]
            if name in self.children:
                child = self.children[name]
                if isinstance(child, (wire.InventoryParameters, wire.InventoryHealthCues, wire.CandidateCardRefs)):
                    return _decoded(child.entries)
                return _row(child)
            value = self.columns.block.numeric[name][self.index]
            return bool(value) if name in self.columns.family.flags else int(value)
        if self.nulls & bit:
            return None
        if self.empty & bit:
            return []
        return default

    def __getitem__(self, name: str) -> JSONValue:
        value = self.get(name, _MISSING_FIELD)
        if value is _MISSING_FIELD:
            raise KeyError(name)
        return value

    def __iter__(self) -> Iterator[str]:
        present = self.known | self.nulls | self.empty
        return (name for name, bit in self.bits.items() if present & bit)

    def __contains__(self, name: object) -> bool:
        return isinstance(name, str) and bool((self.known | self.nulls | self.empty) & self.bits.get(name, 0))

    def __len__(self) -> int:
        return (self.known | self.nulls | self.empty).bit_count()


@dataclass(frozen=True, slots=True)
class _SceneEntityColumns:
    family: _SceneEntityFamily
    texts: dict[str, tuple[str, ...]]
    children: dict[str, tuple[Message, ...]]
    block: PublicColumnBlock
    _projected_rows: dict[tuple[EntityProjector, bool], ProjectedEntityColumns] = field(default_factory=dict, compare=False)

    def iter_rows(self) -> Iterator[Mapping[str, JSONValue]]:
        numeric = self.block.numeric
        bits = _SCENE_ENTITY_BITS[self.family.section]
        children = {name: iter(values) for name, values in self.children.items()}
        for index, states in enumerate(zip(numeric["known"], numeric["nulls"], numeric["empty"], strict=True)):
            present, nulls, empty = map(int, states)
            yield _EntityColumnRow(self, bits, index, present, nulls, empty,
                                   {name: next(items) for name, items in children.items() if present & bits[name]})

    def project(self, projector: EntityProjector, include_parameters: bool) -> ProjectedEntityColumns:
        """Read model fields from verified columns and share unchanged projections."""
        key = projector, include_parameters
        if (cached := self._projected_rows.get(key)) is not None:
            return cached
        rows = [projector(row, include_parameters) for row in self.iter_rows()]
        # The session may publish the same immutable asset for another decision.
        return self._projected_rows.setdefault(key, ProjectedEntityColumns(self.block, rows))

    def rows(self) -> list[JSONValue]:
        bits = _SCENE_ENTITY_BITS[self.family.section]
        numeric = self.block.numeric
        sparse = {name: iter(values) for name, values in self.children.items()}
        result: list[JSONValue] = []
        ints = tuple((name, numeric[name]) for name in self.family.integers)
        flags = tuple((name, numeric[name]) for name in self.family.flags)
        lists = frozenset(self.family.lists)
        for index, states in enumerate(zip(numeric["known"], numeric["nulls"], numeric["empty"], strict=True)):
            active, null, empty = map(int, states)
            row: JSONObject = {name: None for name, bit in bits.items() if null & bit}
            row.update((name, []) for name in lists if empty & bits[name])
            row.update((name, column[index]) for name, column in self.texts.items() if active & bits[name])
            row.update((name, int(column[index])) for name, column in ints if active & bits[name])
            row.update((name, bool(column[index])) for name, column in flags if active & bits[name])
            for name, column in sparse.items():
                if active & bits[name]:
                    child = next(column)
                    row[name] = (_decoded(child.entries)
                                 if isinstance(child, (wire.InventoryParameters, wire.InventoryHealthCues, wire.CandidateCardRefs))
                                 else _row(child))
            if self.family.section == "rewards" and "kind" in row:
                row["reward_type"] = row["kind"]
            result.append(row)
        return result


_NumberFacts = wire.PlayerNumberColumns | wire.CombatNumberColumns | wire.SceneNumberColumns


@dataclass(frozen=True, slots=True)
class _NumberFamily:
    section: str
    message: type[_NumberFacts]
    fields: tuple[str, ...]


_NUMBER_FAMILIES = {
    code: _NumberFamily(section, message, tuple(column.name.lower() for column in message.Column))
    for code, section, message in (
        (wire.InstalledSceneEntityColumns.Family.PLAYER_NUMBERS, "player_numbers", wire.PlayerNumberColumns),
        (wire.InstalledSceneEntityColumns.Family.COMBAT_NUMBERS, "combat_numbers", wire.CombatNumberColumns),
        (wire.InstalledSceneEntityColumns.Family.SCENE_NUMBERS, "scene_numbers", wire.SceneNumberColumns),
    )
}
_NUMBER_SECTIONS = tuple(family.section for family in _NUMBER_FAMILIES.values())


@dataclass(frozen=True, slots=True)
class _NumberColumns:
    family: _NumberFamily
    block: PublicColumnBlock
    known: int
    nulls: int

    @classmethod
    def read(cls, identity: bytes, family: _NumberFamily, facts: _NumberFacts) -> _NumberColumns:
        mask = (1 << len(family.fields)) - 1
        known, nulls = facts.known, facts.nulls
        if len(facts.values) != 4 * len(family.fields) or (known | nulls) & ~mask or known & nulls:
            raise TypedPublicationError(f"Invalid {family.section} column layout or presence")
        values = np.frombuffer(facts.values, dtype="<i4")
        if any(value and not known & (1 << index) for index, value in enumerate(values)):
            raise TypedPublicationError(f"Invalid {family.section} absent column value")
        block = _share_column_block(family.section, identity, lambda: {
            name: values[index:index + 1] for index, name in enumerate(family.fields)
        })
        return cls(family, block, known, nulls)

    def project(self) -> JSONObject:
        result: JSONObject = {}
        for index, name in enumerate(self.family.fields):
            bit = 1 << index
            if self.known & bit:
                result[name] = int(self.block.numeric[name][0])
            elif self.nulls & bit:
                result[name] = None
        return result


_SceneColumns = _SceneEntityColumns | _NumberColumns


class _SceneEntityAssets:
    def __init__(self) -> None:
        self._columns: dict[bytes, _SceneColumns] = {}
        self._last: tuple[bytes, ...] = ()

    def reset(self) -> None:
        self._columns.clear()
        self._last = ()

    def receive(self, reply: wire.PublicReply) -> None:
        for asset in reply.scene_entity_columns:
            family = _SCENE_ENTITY_FAMILIES.get(asset.family) or _NUMBER_FAMILIES.get(asset.family)
            if (family is None or asset.columns_id in self._columns
                    or asset.columns_id != _column_identity(bytes((asset.family,)), asset.data)):
                raise TypedPublicationError("Invalid or repeated scene entity column identity")
            try:
                facts = family.message.from_binary(asset.data)
            except ValueError as error:
                raise TypedPublicationError(f"Malformed {family.section} columns") from error
            self._columns[asset.columns_id] = (
                _NumberColumns.read(asset.columns_id, family, facts) if isinstance(family, _NumberFamily)
                else self._read(asset.columns_id, family, facts)
            )

    @staticmethod
    def _read(identity: bytes, family: _SceneEntityFamily, facts: _SceneEntityFacts) -> _SceneEntityColumns:
        presence = facts.presence
        if presence is None:
            raise TypedPublicationError(f"Missing {family.section} column presence")
        known, nulls, empty = presence.known, presence.nulls, presence.empty
        texts = {name: tuple(getattr(facts, name)) for name in family.strings}
        refs = texts["ref"]
        count = len(refs)
        ints = {name: getattr(facts, name) for name in family.integers}
        flags = {name: getattr(facts, name) for name in family.flags}
        width = np.dtype(family.mask_dtype).itemsize
        if (len(known) != width * count or len(nulls) != width * count or len(empty) != width * count
                or any(len(column) != count for column in (*texts.values(), *flags.values()))
                or any(len(column) != 4 * count for column in ints.values())
                or len(set(refs)) != count or not all(refs)):
            raise TypedPublicationError(f"Invalid {family.section} column layout")
        bits = _SCENE_ENTITY_BITS[family.section]
        mask = sum(bits.values())
        empty_mask = sum(bits[name] for name in family.lists)
        required = bits["ref"]
        if family.section == "potions":
            required |= bits["index"] | bits["slot"]
        elif family.section == "orbs":
            required |= bits["position"]
        block = _column_block(
            family.section, identity, known=(family.mask_dtype, known), nulls=(family.mask_dtype, nulls),
            empty=(family.mask_dtype, empty), **{name: ("<i4", column) for name, column in ints.items()},
            **{name: ("u1", column) for name, column in flags.items()},
        )
        known_rows, null_rows, empty_rows = (block.numeric[name] for name in ("known", "nulls", "empty"))
        for row, states in enumerate(zip(known_rows, null_rows, empty_rows, strict=True)):
            active, absent, zero = map(int, states)
            if ((active | absent | zero) & ~mask or active & (absent | zero) or absent & zero
                    or zero & ~empty_mask or active & required != required
                    or any(not active & bits[name] and column[row] for name, column in texts.items())
                    or any(not active & bits[name] and unpack_from("<i", column, 4 * row)[0]
                           for name, column in ints.items())
                    or any(column[row] > 1 or (not active & bits[name] and column[row]) for name, column in flags.items())):
                raise TypedPublicationError(f"Invalid {family.section} column presence")
        if family.section == "retained_enemy_bodies" and any(
            (int(active), int(absent)) not in ((3, 4), (7, 0))
            or _RETAINED_BODY_KIND.fullmatch(kind) is None or (int(active) == 7 and not slot)
            for active, absent, kind, slot in zip(known_rows, null_rows, texts["kind"], texts["slot"], strict=True)
        ):
            raise TypedPublicationError("Invalid retained enemy body identity or slot")
        children = {name: tuple(getattr(facts, name)) for name in (*family.lists, *family.objects)}
        if any(len(children[name]) != sum(bool(int(active) & bits[name]) for active in known_rows) for name in children):
            raise TypedPublicationError(f"Invalid {family.section} child column layout")
        return _SceneEntityColumns(family, texts, children, block)

    def resolve(self, directory: wire.SceneEntityColumns | None, phase: str) -> dict[str, _SceneColumns | None]:
        if directory is None:
            raise TypedPublicationError("Missing scene entity directory")
        sections = dict(_present(directory))
        if missing := _ALWAYS_PUBLISHED_SECTIONS - sections.keys():
            raise TypedPublicationError(f"Missing scene entity sections: {', '.join(sorted(missing))}")
        for name, phases in _PHASE_SECTIONS.items():
            if phase in phases:
                if sections.get(name) is None:
                    raise TypedPublicationError(f"Missing known {name} columns for {phase}")
            elif name in sections:
                raise TypedPublicationError(f"Unexpected {name} columns for {phase}")
        if missing_numbers := [name for name in _NUMBER_SECTIONS if sections.get(name) is None]:
            raise TypedPublicationError(f"Missing scene number columns: {', '.join(missing_numbers)}")
        refs: list[bytes] = []
        result: dict[str, _SceneColumns | None] = {}
        for name, identity in sections.items():
            block = self._columns.get(identity) if isinstance(identity, bytes) else None
            if identity is not None and (block is None or block.family.section != name):
                raise TypedPublicationError(f"Unknown or misassigned {name} column reference")
            if block is not None:
                refs.append(block.block.identity)
            result[name] = block
        self._last = tuple(refs)
        return result

    def finish_reply(self) -> None:
        self._columns = {key: self._columns[key] for key in self._last}


@dataclass(frozen=True, slots=True)
class _DisplayBindings:
    """Pair native display order with positions from the exact block."""

    decision: wire.PublicDecision
    potions: tuple[np.ndarray, np.ndarray] | None
    enemies: _EnemyColumns | None
    orbs: np.ndarray | None
    hand: tuple[tuple[int, str], ...]
    powers: dict[str, list[int | None]]
    shelf_prices: dict[str, dict[int, int]]

    @classmethod
    def read(
        cls, decision: wire.PublicDecision, enemies: _EnemyColumns | None, cards: _CardScene | None,
        entities: Mapping[str, _SceneEntityColumns | None],
    ) -> _DisplayBindings | None:
        potion_positions = enemy_display = orb_positions = None
        if (player := decision.player) is not None and player.potions:
            potions = entities["potions"]
            if potions is None or len(potions.texts["ref"]) != len(player.potions):
                raise TypedPublicationError("Potion display does not match the exact holder rows")
            for face in player.potions:
                cls._reject_reserved(face, (3, 4), "Potion display duplicates an exact slot or index")
            numeric = potions.block.numeric
            potion_positions = numeric["index"], numeric["slot"]
        if decision.enemies:
            if enemies is None or len(enemies._facts.indices) != len(decision.enemies):
                raise TypedPublicationError("Enemy display does not match the exact enemy rows")
            enemy_display = enemies
        if decision.orbs:
            orbs = entities["orbs"]
            if orbs is None or len(orbs.texts["ref"]) != len(decision.orbs):
                raise TypedPublicationError("Orb display does not match the exact orb rows")
            for face in decision.orbs:
                cls._reject_reserved(face, (1,), "Orb display duplicates an exact index")
            orb_positions = orbs.block.numeric["position"]
        hand = cls._hand(decision.hand, cards) if decision.hand else ()
        power_owners: dict[str, int] = {}
        if decision.player_powers:
            power_owners["player"] = len(decision.player_powers)
            for face in decision.player_powers:
                cls._reject_reserved(face, (3,), "Power display duplicates an exact counter")
        if enemy_display is not None:
            for face, owner in zip(decision.enemies, enemy_display._facts.refs, strict=True):
                cls._reject_reserved(face, (1, 3, 4, 5, 6), "Enemy display duplicates an exact enemy field")
                if face.powers:
                    power_owners[owner] = len(face.powers)
                    for power_face in face.powers:
                        cls._reject_reserved(power_face, (3,), "Power display duplicates an exact counter")
        powers = cls._power_amounts(entities["effects"], power_owners) if power_owners else {}
        shelf_prices = {}
        if decision.decision == "shop":
            cls._reject_reserved(decision, (25,), "Shop display duplicates an exact card removal price")
            choices = entities["choices"]
            assert choices is not None  # The phase directory requires a choice block.
            shelf_prices = cls._shelf_prices(decision, choices)
        if potion_positions is None and enemy_display is None and orb_positions is None and not (hand or powers or shelf_prices):
            return None
        return cls(decision, potion_positions, enemy_display, orb_positions, hand, powers, shelf_prices)

    @staticmethod
    def _reject_reserved(
        face: wire.InventoryFace | wire.EnemyFace | wire.OrbFace | wire.PowerFace | wire.PublicDecision,
        numbers: tuple[int, ...], error: str,
    ) -> None:
        # Buf retains reserved wire tags as unknown fields.
        unknown = face._unknown_fields
        nulls = face.null_fields
        if ((unknown and any(number in unknown for number in numbers))
                or (nulls and any(number in nulls for number in numbers))):
            raise TypedPublicationError(error)

    @staticmethod
    def _hand(faces: Sequence[wire.CardFace], cards: _CardScene | None) -> tuple[tuple[int, str], ...]:
        if any(face.has_field("index") or face.has_field("id") or 1 in face.null_fields or 2 in face.null_fields
               for face in faces):
            raise TypedPublicationError("Hand display duplicates an exact card identity or index")
        result: list[tuple[int, str]] = []
        if cards is not None:
            current = cards.current
            numeric = current.block.numeric
            for row, zone in enumerate(current.zones):
                if zone != "hand":
                    continue
                kind = current.kind(row)
                if not int(numeric["known"][row]) & 1 or not isinstance(kind, str):
                    raise TypedPublicationError("Hand display lacks a known exact card identity and index")
                result.append((int(numeric["index"][row]), kind))
        if len(result) != len(faces):
            raise TypedPublicationError("Hand display does not match the exact card rows")
        return tuple(result)

    @staticmethod
    def _power_amounts(effects: _SceneEntityColumns | None, counts: Mapping[str, int]) -> dict[str, list[int | None]]:
        amounts: dict[str, list[int | None]] = {owner: [] for owner in counts}
        if effects is not None:
            numeric = effects.block.numeric
            bit = _SCENE_ENTITY_BITS["effects"]["amount"]
            for row, owner in enumerate(effects.texts["owner"]):
                if owner not in amounts:
                    continue
                if int(numeric["known"][row]) & bit:
                    amounts[owner].append(int(numeric["amount"][row]))
                elif int(numeric["nulls"][row]) & bit:
                    amounts[owner].append(None)
                else:
                    raise TypedPublicationError("Power display lacks an exact counter state")
        if any(len(amounts[owner]) != count for owner, count in counts.items()):
            raise TypedPublicationError("Power display does not match the exact owner rows")
        return amounts

    def _power_faces(self, faces: Sequence[wire.PowerFace], owner: str) -> list[JSONValue]:
        return [{**_row(face), "amount": amount} for face, amount in zip(faces, self.powers[owner], strict=True)]

    @staticmethod
    def _shelf_prices(decision: wire.PublicDecision, choices: _SceneEntityColumns) -> dict[str, dict[int, int]]:
        names = {"card": "cards", "relic": "relics", "potion": "potions"}
        prices: dict[str, dict[int, int]] = {}
        number = choices.block.numeric
        bits = _SCENE_ENTITY_BITS["choices"]
        required = bits["index"] | bits["price"]
        for row, kind in enumerate(choices.texts["offer_kind"]):
            if (name := names.get(kind)) is None:
                continue
            index = int(number["index"][row])
            shelf = prices.setdefault(name, {})
            if int(number["known"][row]) & required != required or index in shelf:
                raise TypedPublicationError("Shelf offer lacks a unique exact price and index")
            shelf[index] = int(number["price"][row])
        for name, faces in (("cards", decision.cards), ("relics", decision.relics), ("potions", decision.potions)):
            cost_number = 9 if name == "cards" else 4
            stocked = set()
            for face in faces:
                if face.is_stocked:
                    if face.has_field("cost") or cost_number in face.null_fields:
                        raise TypedPublicationError("Stocked shelf display duplicates an exact price")
                    stocked.add(face.index)
            if stocked != prices.get(name, {}).keys():
                raise TypedPublicationError("Stocked shelf display does not match the exact offers")
        return prices

    def decode(self, name: str, value: object) -> JSONValue:
        if name == "player" and self.potions is not None and isinstance(value, wire.PublicPlayer):
            result = {name: _decoded(field) for name, field in _present(value, excluding=frozenset({"potions"}))}
            result["potions"] = [
                {**_row(face), "index": int(index), "slot": int(slot)}
                for face, index, slot in zip(value.potions, *self.potions, strict=True)
            ]
            return result
        if name == "enemies" and self.enemies is not None:
            result = []
            facts = self.enemies._facts
            for face, index, ref in zip(self.decision.enemies, facts.indices, facts.refs, strict=True):
                if face.powers:
                    row = {key: _decoded(field) for key, field in _present(face, excluding=frozenset({"powers"}))}
                    row["powers"] = self._power_faces(face.powers, ref)
                else:
                    row = _row(face)
                row["index"] = index
                result.append(row)
            return result
        if name == "orbs" and self.orbs is not None:
            return [{**_row(face), "index": int(index)} for face, index in zip(self.decision.orbs, self.orbs, strict=True)]
        if name == "hand" and self.hand:
            return [{**_row(face), "index": index, "id": kind}
                    for face, (index, kind) in zip(self.decision.hand, self.hand, strict=True)]
        if name == "player_powers" and self.decision.player_powers:
            return self._power_faces(self.decision.player_powers, "player")
        if (prices := self.shelf_prices.get(name)) is not None:
            faces = self.decision.cards if name == "cards" else self.decision.relics if name == "relics" else self.decision.potions
            return [{**_row(face), "cost": prices[face.index]} if face.is_stocked else _row(face) for face in faces]
        return _decoded(value)


def _shop_removal_cost(choices: _SceneEntityColumns) -> int | None:
    service = [index for index, action in enumerate(choices.texts["action"]) if action == "remove_card"]
    if not service:
        return None
    if len(service) != 1:
        raise TypedPublicationError("Duplicate exact card removal offers")
    index = service[0]
    bits = _SCENE_ENTITY_BITS["choices"]
    numeric = choices.block.numeric
    known, nulls, used = int(numeric["known"][index]), int(numeric["nulls"][index]), bool(numeric["used"][index])
    if not known & bits["used"] or not (nulls if used else known) & bits["price"]:
        raise TypedPublicationError("Card removal offer lacks its exact service price state")
    return None if used else int(numeric["price"][index])


class _Fields(Mapping[str, JSONValue]):
    """Resolve a domain field once, on its first use by a validator or projector."""

    def __init__(
        self, message: Message, *, excluding: frozenset[str] = frozenset(),
        fixed: Mapping[str, JSONValue] | None = None, map_state: _Map | None = None,
        cards: _CardScene | None = None, crystal: CrystalColumns | None = None, enemies: _EnemyColumns | None = None,
        entities: Mapping[str, _SceneEntityColumns | None] | None = None,
        nested: Mapping[str, JSONObject] | None = None,
        display: _DisplayBindings | None = None,
    ) -> None:
        self._wire = dict(_present(message, excluding=excluding))
        self._values = dict(fixed) if fixed is not None else {}
        self._nested = nested or {}
        self._entities = entities if entities is not None else {}
        self.enemy_columns = enemies
        self._display = display
        self._prompt_header: JSONObject | None = None
        if cards is not None:
            self._wire["cards"] = cards
        self._prompt_entities: dict[str, _SceneEntityColumns | None] = {}
        if entities is not None:
            for name, columns in entities.items():
                if name in _PROMPT_SECTIONS:
                    self._prompt_entities[name] = columns
                else:
                    self._wire[name] = columns
        if self._prompt_entities and not isinstance(self._wire.get("prompt"), wire.PublicPrompt):
            raise TypedPublicationError("Selection assets require their current public prompt")
        if map_state is not None:
            self._wire["map"] = map_state
        if isinstance(message, wire.PublicDecision) and (crystal is not None or 37 in message.null_fields):
            self._wire["crystal_cells"] = crystal
        if isinstance(message, wire.PublicScene) and (enemies is not None or 36 in message.null_fields):
            self._wire["enemies"] = enemies

    def entity_columns(self, name: str) -> _SceneEntityColumns | None:
        return self._entities.get(name)

    def has_row_collection(self, name: str) -> bool:
        return isinstance(self._wire.get(name), (_SceneEntityColumns, _EnemyColumns, _CardScene))

    def prompt_header(self) -> JSONObject | None:
        if self._prompt_header is None and isinstance(value := self._wire.get("prompt"), wire.PublicPrompt):
            self._prompt_header = _row(value)
        return self._prompt_header

    def __contains__(self, key: object) -> bool:
        return key in self._values or key in self._wire

    def __getitem__(self, key: str) -> JSONValue:
        if key in self._values:
            return self._values[key]
        value = self._wire[key]
        if isinstance(value, _SceneEntityColumns) and key == "retained_enemy_bodies":
            result: JSONValue = {"source": _RETAINED_BODY_SOURCE, "bodies": value.rows()}
        elif isinstance(value, (_Map, _EnemyColumns, _CardScene, _SceneEntityColumns)):
            result = value.rows()
        elif isinstance(value, wire.PublicPrompt):
            header = self.prompt_header()
            assert header is not None
            result = {**header, **{name: columns.rows() if columns is not None else None
                                   for name, columns in self._prompt_entities.items()}}
        elif isinstance(value, CrystalColumns):
            result = value.diagnostic_rows()
        elif self._display is not None:
            result = self._display.decode(key, value)
        else:
            result = _decoded(value)
        if isinstance(result, dict) and key in self._nested:
            result.update(self._nested[key])
        self._values[key] = result
        return result

    def __iter__(self) -> Iterator[str]:
        yield from self._wire
        yield from (key for key in self._values if key not in self._wire)

    def __len__(self) -> int:
        return len(self._wire) + sum(key not in self._wire for key in self._values)


_DECISION_EVIDENCE = frozenset({"run_start", "disclosures", "execution_progress", "entity_continuity"})
_DECISION_DOMAIN = frozenset({"autospire"})
_DECISION_PROJECTION = _DECISION_DOMAIN | {"crystal_board"}
_SCENE_DOMAIN = frozenset({"combat_action_ir_v1", "map", "enemy_columns_id", "card_columns", "entity_columns"})


def _restore_enemy_display(fields: JSONObject, enemies: JSONValue) -> None:
    faces = fields.get("enemies")
    if not isinstance(faces, list) or not isinstance(enemies, list):
        return
    by_index = {row["index"]: row for row in enemies if isinstance(row, dict) and type(row.get("index")) is int}
    for face in faces:
        if isinstance(face, dict) and type(index := face.get("index")) is int and index in by_index:
            row = by_index[index]
            face.update((name, row[name]) for name in ("hp", "max_hp", "hp_visibility", "block"))


def _same_message(first: Message, last: Message, excluding: frozenset[str]) -> bool:
    start = {field: first[field] for field in first if field.name not in excluding}
    end = {field: last[field] for field in last if field.name not in excluding}
    return start == end


def _validate_upgrade_links(
    decision: wire.PublicDecision, scene: wire.PublicScene, cards: _CardScene | None, prompt: JSONValue,
) -> None:
    def has_reference(face: wire.CardFace) -> bool:
        if 12 in face.null_fields:
            raise TypedPublicationError("Public card upgrade reference cannot be null")
        return face.has_field("upgrade_card_row")

    def validate(face: wire.CardFace, expected: int | None, *, deck: bool = False) -> None:
        ordinal = face.upgrade_card_row
        if ordinal != expected or cards is None or face.after_upgrade is not None or 7 in face.null_fields:
            raise TypedPublicationError("Invalid public card upgrade reference")
        block, row = cards.location(ordinal)
        if block.details[row].after_upgrade is None or not deck and (not face.id or face.id != block.kind(row)):
            raise TypedPublicationError("Public card upgrade reference disagrees with its card")

    player = decision.player
    if player is not None:
        for ordinal, face in enumerate(player.deck):
            if has_reference(face):
                if cards is None or ordinal >= len(cards.deck.refs):
                    raise TypedPublicationError("Invalid public deck card upgrade reference")
                validate(face, ordinal, deck=True)

    if any(has_reference(face) for face in decision.hand) or any(
        has_reference(face) for bundle in decision.bundles for face in bundle.cards
    ):
        raise TypedPublicationError("Card upgrade reference is outside a supported display row")
    candidates = [face for face in decision.cards if has_reference(face)]
    if not candidates:
        return
    if decision.decision != "card_select" or scene.prompt is None or cards is None:
        raise TypedPublicationError("Card upgrade reference is outside a public selection")
    combat = scene.combat_action_ir_v1
    picker = combat.picker if combat is not None else None
    if picker is not None:
        candidate_rows = dict(enumerate(picker.card_row))
    else:
        card_rows = {ref: index for index, ref in enumerate(chain(cards.deck.refs, cards.current.refs))}
        known = prompt.get("candidates") if isinstance(prompt, dict) else None
        candidate_rows = {index: card_rows[ref] for candidate in known if isinstance(candidate, dict)
                          and type(index := candidate.get("index")) is int and isinstance(ref := candidate.get("ref"), str)
                          and ref in card_rows} if isinstance(known, list) else {}
    for face in candidates:
        expected = candidate_rows.get(face.index) if face.has_field("index") else None
        validate(face, expected)


def _restore_upgrade_faces(frame: JSONObject, scene: JSONObject) -> None:
    cards = scene.get("cards")
    if not isinstance(cards, list):
        return
    player = frame.get("player")
    deck = player.get("deck") if isinstance(player, dict) else None
    if isinstance(deck, list):
        deck_rows = (row for row in cards if isinstance(row, dict) and row.get("zone") == "deck")
        for face, card in zip(deck, deck_rows, strict=False):
            if isinstance(face, dict) and "kind" in card:
                face["id"] = card["kind"]
    for rows in (deck, frame.get("cards")):
        if not isinstance(rows, list):
            continue
        for face in rows:
            if not isinstance(face, dict) or "upgrade_card_row" not in face:
                continue
            ordinal = face.pop("upgrade_card_row")
            if type(ordinal) is not int or not isinstance(card := cards[ordinal], dict):
                raise TypedPublicationError("Public upgrade face lost its resolved card")
            face["after_upgrade"] = card["after_upgrade"]


@dataclass(frozen=True, slots=True)
class _DecisionNumbers:
    nested: Mapping[str, JSONObject]
    combat: JSONObject
    scene: JSONObject

    @classmethod
    def project(cls, assets: Mapping[str, _NumberColumns], cards: _CardScene | None) -> _DecisionNumbers:
        player = assets["player_numbers"].project()
        if cards is not None:
            player["deck_size"] = len(cards.deck.refs)
        combat = assets["combat_numbers"].project()
        context = assets["scene_numbers"].project()
        scene = {name: combat.pop(name) for name in ("player_turn", "stars", "orb_slots") if name in combat}
        if "top_bar_floor" in context:
            scene["top_bar_floor"] = context.pop("top_bar_floor")
        return cls({"player": player, "context": context}, combat, scene)


@dataclass(frozen=True, slots=True)
class TypedDecision:
    _decision: wire.PublicDecision
    _scene: wire.PublicScene
    _map: _Map | None
    fields: Mapping[str, JSONValue]
    extensions: _Fields
    _numbers: _DecisionNumbers = field(compare=False, repr=False)
    crystal: CrystalColumns | None = field(default=None, repr=False)
    retained_public_columns: tuple[PublicColumnBlock, ...] = field(default=(), compare=False, repr=False)
    _cards: _CardScene | None = field(default=None, compare=False, repr=False)
    _retained_bodies: _SceneEntityColumns | None = field(default=None, compare=False, repr=False)
    _display: _DisplayBindings | None = field(default=None, compare=False, repr=False)

    @classmethod
    def read(
        cls, decision: wire.PublicDecision | None, assets: PublicAssets,
    ) -> TypedDecision:
        if decision is None or decision.autospire is None or not decision.decision:
            raise TypedPublicationError("Missing public decision or scene")
        scene = decision.autospire
        if (not scene.revision or scene.schema != "autospire-observation-v5"
                or scene.action_ir_schema != "autospire-action-ir-v2" or scene.card_parameter_format != "columns_v1"):
            raise TypedPublicationError("Invalid typed public decision identity")
        map_state = assets.maps.resolve(scene.map) if scene.map is not None else None
        crystal = assets.crystal.resolve(decision)
        enemies = assets.enemies.resolve(scene)
        cards = assets.cards.resolve(scene.card_columns)
        published = assets.entities.resolve(scene.entity_columns, decision.decision)
        entities = {name: columns for name, columns in published.items() if not isinstance(columns, _NumberColumns)}
        numbers = _DecisionNumbers.project(
            {name: columns for name, columns in published.items() if isinstance(columns, _NumberColumns)}, cards,
        )
        retained_bodies = entities.get("retained_enemy_bodies")
        if "retained_enemy_bodies" in entities:
            if (retained_bodies is None or decision.decision != "combat_play" or enemies is None
                    or decision.has_field("recovered_from") or 32 in decision.null_fields
                    or 21 not in scene.empty_fields or scene.visible_queue):
                raise TypedPublicationError("Invalid retained enemy body scope")
            if not set(retained_bodies.texts["ref"]).isdisjoint(enemies._facts.refs):
                raise TypedPublicationError("A retained enemy body is still an active enemy in this revision")
        fixed: JSONObject = {"type": "decision", **numbers.combat}
        if decision.decision == "card_reward" and scene.prompt is not None and scene.prompt.has_field("from_event"):
            fixed["from_event"] = scene.prompt.from_event
        if decision.decision == "shop":
            choices = entities["choices"]
            assert choices is not None  # The phase directory requires a choice block.
            fixed["card_removal_cost"] = _shop_removal_cost(choices)
        display = _DisplayBindings.read(decision, enemies, cards, entities)
        fields = _Fields(decision, excluding=_DECISION_PROJECTION, fixed=fixed,
                         crystal=crystal, nested=numbers.nested, display=display)
        retained: list[PublicColumnBlock] = []
        if map_state is not None:
            retained.append(map_state._definition.block)
        if enemies is not None:
            retained.append(enemies.block)
        if crystal is not None:
            retained.extend((crystal.layout_block, crystal._cells.block))
        if cards is not None:
            retained.append(cards.deck.block)
            if cards.current.block is not cards.deck.block:
                retained.append(cards.current.block)
        retained.extend(column.block for column in published.values() if column is not None)
        return cls(decision, scene, map_state, fields,
                   _Fields(scene, excluding=_SCENE_DOMAIN, fixed=numbers.scene, map_state=map_state, cards=cards,
                           enemies=enemies, entities=entities),
                   numbers, crystal, tuple(retained), cards, retained_bodies, display)

    @property
    def combat(self) -> CombatActionIr | None:
        return self._scene.combat_action_ir_v1

    @property
    def revision(self) -> str:
        return self._scene.revision

    def card_parameters(self) -> dict[str, tuple[CardParameter, ...]]:
        return self._cards.parameters_by_ref() if self._cards is not None else {}

    def model_card_rows(self) -> Iterator[_CardColumnRow]:
        return chain(self._cards.deck.model_rows, self._cards.current.model_rows) if self._cards is not None else iter(())

    @property
    def deck_columns_id(self) -> bytes | None:
        return self._cards.deck.block.identity if self._cards is not None else None

    def retained_enemy_bodies(self) -> Iterator[tuple[str, str, str | None]] | None:
        bodies = self._retained_bodies
        if bodies is None:
            return None
        return ((ref, kind, None if is_null else slot) for ref, kind, slot, is_null in zip(
            bodies.texts["ref"], bodies.texts["kind"], bodies.texts["slot"], bodies.block.numeric["nulls"], strict=True,
        ))

    def project_entity_rows(
        self, section: str, projector: EntityProjector, *, include_parameters: bool,
    ) -> ProjectedEntityColumns | None:
        columns = self.extensions.entity_columns(section)
        if columns is not None:
            return columns.project(projector, include_parameters)
        return None

    def entity_rows(self, section: str) -> Iterator[Mapping[str, JSONValue]]:
        if section == "enemies":
            enemies = self.extensions.enemy_columns
            return enemies.iter_rows() if enemies is not None else iter(())
        columns = self.extensions.entity_columns(section)
        return columns.iter_rows() if columns is not None else iter(())

    def has_row_collection(self, section: str) -> bool:
        return self.extensions.has_row_collection(section)

    def action_rows(self, group: str) -> Iterator[Mapping[str, JSONValue]] | None:
        if group == "cards":
            return self.model_card_rows() if self._cards is not None else None
        if group == "enemies":
            enemies = self.extensions.enemy_columns
            return enemies.iter_rows() if enemies is not None else None
        if group == "map":
            return self._map.action_rows() if self._map is not None else None
        columns = self.extensions.entity_columns(group)
        return columns.iter_rows() if columns is not None else None

    def combat_card_references(self) -> tuple[str, ...] | None:
        return (*self._cards.deck.refs, *self._cards.current.refs) if self._cards is not None else None

    def combat_hand_indices(self) -> dict[int, str]:
        assert self._cards is not None
        cards = self._cards.current
        numeric = cards.block.numeric
        refs: dict[int, str] = {}
        for ordinal, zone in enumerate(cards.zones):
            if zone == "hand":
                index = int(numeric["index"][ordinal])
                if not numeric["known"][ordinal] & 1 or index < 0 or index in refs:
                    raise TypedPublicationError("invalid or duplicate combat entity index")
                refs[index] = cards.refs[ordinal]
        return refs

    def combat_enemy_indices(self) -> dict[int, str] | None:
        columns = self.extensions.enemy_columns
        if columns is None:
            return None
        return dict(zip(columns._facts.indices, columns._facts.refs, strict=True))

    def combat_potion_indices(self) -> dict[int, str] | None:
        columns = self.extensions.entity_columns("potions")
        if columns is None:
            return None
        numeric = columns.block.numeric
        bit = _SCENE_ENTITY_BITS["potions"]["index"]
        refs: dict[int, str] = {}
        for index, presence, ref in zip(numeric["index"], numeric["known"], columns.texts["ref"], strict=True):
            if not int(presence) & bit or index < 0 or int(index) in refs:
                raise TypedPublicationError("invalid or duplicate combat entity index")
            refs[int(index)] = ref
        return refs

    def same_state(self, other: TypedDecision) -> bool:
        return (
            self._map == other._map
            and _same_message(self._scene, other._scene, frozenset({"revision", "map"}))
            and _same_message(self._decision, other._decision, _DECISION_EVIDENCE | _DECISION_DOMAIN)
        )

    def project_map(self, act: int | None) -> JSONObject:
        if self._map is None or not self._map._definition.refs:
            return {"state": "not_provided"}
        if act is None or not 1 <= act <= 3:
            raise TypedPublicationError("invalid map act")
        return self._map.projection(act)

    @property
    def map_column_binding(self) -> tuple[bytes, frozenset[int]] | None:
        layout = self._map
        if layout is not None and layout._definition.refs:
            return layout.identity, layout.visited
        return None

    def diagnostic(self) -> JSONObject:
        prompt = self.extensions.get("prompt")
        _validate_upgrade_links(self._decision, self._scene, self._cards, prompt)
        scene = {name: _decoded(value) for name, value in _present(self._scene, excluding=_SCENE_DOMAIN | {"prompt"})}
        scene.update(self._numbers.scene)
        if "prompt" in self.extensions:
            scene["prompt"] = prompt
        if self._map is not None:
            scene["map"] = self._map.rows()
        if "enemies" in self.extensions:
            scene["enemies"] = self.extensions["enemies"]
        if self._cards is not None:
            scene["cards"] = self._cards.rows(diagnostic=True)
        for name in _SCENE_ENTITY_BITS:
            if name in self.extensions:
                scene[name] = self.extensions[name]
        combat = self.combat
        if combat is not None:
            scene["combat_action_ir_v1"] = b64encode(combat.to_binary()).decode("ascii")
        fields = {name: self._display.decode(name, value) if self._display is not None else _decoded(value)
                  for name, value in _present(self._decision, excluding=_DECISION_PROJECTION)}
        fields.update(self._numbers.combat)
        if self._decision.decision == "map_select" and self._map is not None:
            fields["choices"] = self._map.diagnostic_choices(self._scene.legal_actions)
        for restored in ("from_event", "card_removal_cost"):
            if restored in self.fields:
                fields[restored] = self.fields[restored]
        for name, numbers in self._numbers.nested.items():
            if isinstance(row := fields.get(name), dict):
                row.update(numbers)
        if self.crystal is not None or "crystal_cells" in self.fields:
            fields["crystal_cells"] = self.crystal.diagnostic_rows() if self.crystal is not None else None
        _restore_enemy_display(fields, scene.get("enemies"))
        _restore_upgrade_faces(fields, scene)
        return {"type": "decision", **fields, "autospire": scene}


@dataclass(frozen=True, slots=True)
class TypedStep:
    after: TypedDecision
    command: JSONObject
    completed: bool
    evidence: JSONObject

    @classmethod
    def read(cls, step: wire.DecisionStep, maps: PublicAssets) -> TypedStep:
        command = _decoded(step.command)
        if not isinstance(command, dict) or not step.has_field("completed") or step.null_fields:
            raise TypedPublicationError("Invalid public continuation step")
        evidence = {name: _decoded(value) for name, value in _present(step, excluding=frozenset({"after", "command", "completed"}))}
        return cls(TypedDecision.read(step.after, maps), command, step.completed, evidence)

    def diagnostic(self) -> JSONObject:
        return {"after": self.after.diagnostic(), "command": self.command, "completed": self.completed, **self.evidence}


@dataclass(frozen=True, slots=True)
class TypedAdvance:
    version: int
    start_revision: str
    steps: tuple[TypedStep, ...]
    stop: str
    failure: JSONObject | None

    @classmethod
    def read(cls, advance: wire.PublicAdvance, maps: PublicAssets) -> TypedAdvance:
        if (advance.version != 2 or not advance.start_revision or not advance.stop or advance.null_fields
                or (advance.empty_fields != [3] if not advance.steps else bool(advance.empty_fields))
                or len(advance.steps) > 32):
            raise TypedPublicationError("Invalid typed advance receipt")
        return cls(advance.version, advance.start_revision, tuple(TypedStep.read(step, maps) for step in advance.steps),
                   advance.stop, _row(advance.failure) if advance.failure is not None else None)

    def diagnostic(self) -> JSONObject:
        result: JSONObject = {
            "type": "advance_result", "version": self.version, "start_revision": self.start_revision,
            "steps": [step.diagnostic() for step in self.steps], "stop": self.stop,
        }
        if self.failure is not None:
            result["failure"] = self.failure
        return result


@dataclass(frozen=True, slots=True)
class TypedActionAdvance:
    after: TypedDecision
    advance: TypedAdvance | JSONObject

    @classmethod
    def read(cls, combined: wire.ActionAdvance, maps: PublicAssets) -> TypedActionAdvance:
        after = TypedDecision.read(combined.action_after, maps)
        outcome = combined.outcome
        if outcome is None:
            raise TypedPublicationError("Missing fused continuation outcome")
        advance = TypedAdvance.read(outcome.value, maps) if outcome.field == "advance" else _row(outcome.value)
        return cls(after, advance)

    def diagnostic(self) -> JSONObject:
        return {"type": "action_advance_result", "action_after": self.after.diagnostic(),
                "advance": diagnostic_reply(self.advance)}


type ReplyBody = JSONObject | TypedDecision | TypedAdvance | TypedActionAdvance | RecipeWireReply


def reply_type(body: ReplyBody) -> str:
    match body:
        case TypedDecision():
            return "decision"
        case TypedAdvance():
            return "advance_result"
        case TypedActionAdvance():
            return "action_advance_result"
        case RecipeWireReply():
            return body.response_type
        case dict():
            value = body.get("type")
            if isinstance(value, str) and value:
                return value
            raise TypedPublicationError("Engine reply lacks a nonempty type")


def diagnostic_reply(body: ReplyBody) -> JSONObject:
    return body if isinstance(body, dict) else body.diagnostic()


def decode_public_reply(
    payload: bytes, decode_control: Callable[[Struct], JSONObject], maps: PublicAssets,
) -> ReplyBody:
    try:
        reply = wire.PublicReply.from_binary(payload)
    except ValueError as error:
        raise TypedPublicationError(f"Invalid engine public Protobuf payload: {error}") from error
    if reply.archive_recipe is not None or reply.archive_actions:
        raise TypedPublicationError("Archive recipe attachments are not valid on the live channel")
    return decode_public_message(reply, decode_control, maps, online=True)


def decode_public_message(
    reply: wire.PublicReply, decode_control: Callable[[Struct], JSONObject], maps: PublicAssets, *, online: bool = False,
) -> ReplyBody:
    body = reply.body
    if body is None:
        raise TypedPublicationError("Engine publication lacks a reply branch")
    if reply.critic_inputs is not None and (not online or body.field != "recipe"):
        raise TypedPublicationError("Critic inputs require an online recipe reply")
    if body.field == "recipe":
        if (reply.public_column_epoch or reply.layouts or reply.crystal_layouts or reply.crystal_cells
                or reply.enemy_columns or reply.card_definitions or reply.card_columns or reply.scene_entity_columns):
            raise TypedPublicationError("Recipe reply must not carry public field assets")
        try:
            return RecipeWireReply.read(body.value, critic_inputs=reply.critic_inputs)
        except RecipeError as error:
            raise TypedPublicationError(str(error)) from error
    maps.begin_reply(reply, control=body.field == "control")
    match body.field:
        case "control":
            result = decode_control(body.value)
            if result.get("type") in ("decision", "advance_result", "action_advance_result"):
                raise TypedPublicationError("Decision data requires a typed reply branch")
        case "decision":
            result = TypedDecision.read(body.value, maps)
        case "advance":
            result = TypedAdvance.read(body.value, maps)
        case "action_advance":
            result = TypedActionAdvance.read(body.value, maps)
    maps.maps.finish_reply()
    maps.enemies.finish_reply()
    maps.cards.finish_reply()
    maps.entities.finish_reply()
    return result
