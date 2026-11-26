"""Read the revision-owned public domains from length-delimited Protobuf replies."""

from __future__ import annotations

from base64 import b64encode
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from math import isfinite
from struct import pack
from threading import Lock

from protobuf import DescFieldValueList, Message
from protobuf.wkt import Struct

from . import public_decision_pb as wire
from .card_parameters import CardParameter, read_card_column_values
from .combat_action_pb import CombatActionIr
from .json_types import JSONObject, JSONValue
from .model_columns import ModelColumnBindings, ModelColumns, ModelColumnsError


class TypedPublicationError(ValueError):
    """A typed publication does not satisfy the native reply contract."""


_FIELDS = {message.name: {field.number: field for field in message.fields} for message in wire.desc().messages}
_MARKERS = {"null_fields", "empty_fields"}
_CARD_COLUMNS = frozenset({"parameter_columns_v1"})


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
    digest = sha256(b"autospire.map_layout.v1\0")

    def integer(value: int) -> None:
        digest.update(pack("<i", value))

    def string(value: str | None) -> None:
        data = value.encode("utf-8") if value is not None else None
        integer(-1 if data is None else len(data))
        if data is not None:
            digest.update(data)

    integer(len(layout.nodes))
    for node in layout.nodes:
        string(node.ref)
        string(node.kind)
        integer(node.row)
        integer(node.col)
        integer(len(node.children))
        for child in node.children:
            string(child)
        string(node.encounter_id if node.has_field("encounter_id") else None)
        string(node.ancient_icon_id if node.has_field("ancient_icon_id") else None)
    return digest.digest()


@dataclass(frozen=True, slots=True)
class _MapDefinition:
    _layout: wire.MapLayout
    _projections: dict[int, tuple[JSONObject, tuple[JSONObject, ...]]] = field(default_factory=dict, compare=False)
    _lock: Lock = field(default_factory=Lock, compare=False)

    def projection(
        self, act: int, build: Callable[[], JSONObject],
    ) -> tuple[JSONObject, tuple[JSONObject, ...]]:
        with self._lock:
            if act in self._projections:
                return self._projections[act]
            result = build().get("value")
            layout = result.get("layout") if isinstance(result, dict) else None
            if not isinstance(layout, dict):
                raise TypedPublicationError("Public map lacks a projected layout")
            positions: tuple[JSONObject, ...] = tuple({"row": node.row, "col": node.col} for node in self._layout.nodes)
            self._projections[act] = projection = (layout, positions)
            return projection


@dataclass(frozen=True, slots=True)
class _Map:
    _definition: _MapDefinition
    identity: bytes
    visited: frozenset[int]
    current: int | None
    quest_markers: frozenset[int]

    def rows(self) -> list[JSONValue]:
        return [
            {**_row(node), "visited": index in self.visited, "current": index == self.current,
             "quest_marker_visible": index in self.quest_markers, "children": list(node.children),
             "row": node.row, "col": node.col}
            for index, node in enumerate(self._definition._layout.nodes)
        ]

    def projection(self, act: int, build: Callable[[], JSONObject]) -> JSONObject:
        if not self._definition._layout.nodes:
            return build()
        layout, positions = self._definition.projection(act, build)
        return {"state": "known", "value": {
            "layout": layout,
            "current": {"state": "known", "value": positions[self.current] if self.current is not None else None},
            "visited": {"state": "known", "value": [positions[index] for index in sorted(self.visited)]},
            "quest_markers": {"state": "known", "value": [positions[index] for index in sorted(self.quest_markers)]},
        }}


class MapLayouts:
    """Per-process layout identities with a retained current layout."""

    def __init__(self) -> None:
        self._layouts: dict[bytes, _MapDefinition] = {}
        self._last: bytes | None = None

    def install(self, identity: bytes, layout: wire.MapLayout | None) -> None:
        if layout is None or len(identity) != 32 or _layout_digest(layout) != identity:
            raise TypedPublicationError("Public map layout identity mismatch")
        if identity not in self._layouts:
            self._layouts[identity] = _MapDefinition(layout)

    def resolve(self, state: wire.PublicMap) -> _Map:
        identity = state.layout_id
        if state.layout is not None:
            self.install(identity, state.layout)
        definition = self._layouts.get(identity)
        if definition is None:
            raise TypedPublicationError("Unresolved public map layout")
        size = len(definition._layout.nodes)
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


class _Fields(Mapping[str, JSONValue]):
    """Resolve a domain field once, on its first use by a validator or projector."""

    def __init__(
        self, message: Message, *, excluding: frozenset[str] = frozenset(),
        fixed: Mapping[str, JSONValue] | None = None, map_state: _Map | None = None,
        card_rows: bool = False,
    ) -> None:
        self._wire = dict(_present(message, excluding=excluding))
        self._values = dict(fixed) if fixed is not None else {}
        self._card_rows = card_rows
        if map_state is not None:
            self._wire["map"] = map_state

    def __contains__(self, key: object) -> bool:
        return key in self._values or key in self._wire

    def __getitem__(self, key: str) -> JSONValue:
        if key in self._values:
            return self._values[key]
        value = self._wire[key]
        if isinstance(value, _Map):
            result: JSONValue = value.rows()
        elif self._card_rows and key == "cards" and isinstance(value, list):
            result = [self._card_row(card) for card in value]
        else:
            result = _decoded(value)
        self._values[key] = result
        return result

    @staticmethod
    def _card_row(card: wire.PublicCard) -> JSONObject:
        values = {name: _decoded(value) for name, value in _present(card, excluding=_CARD_COLUMNS)}
        if card.parameter_columns_v1 is not None:
            values["parameter_columns_v1"] = None  # Retained by TypedDecision until card projection.
        return values

    def __iter__(self) -> Iterator[str]:
        yield from self._wire
        yield from (key for key in self._values if key not in self._wire)

    def __len__(self) -> int:
        return len(self._wire) + sum(key not in self._wire for key in self._values)


_DECISION_EVIDENCE = frozenset({"run_start", "disclosures", "execution_progress"})
_DECISION_DOMAIN = frozenset({"autospire", "prepared_model"})
_SCENE_DOMAIN = frozenset({"combat_action_ir_v1", "map"})


def _same_message(first: Message, last: Message, excluding: frozenset[str]) -> bool:
    start = {field: first[field] for field in first if field.name not in excluding}
    end = {field: last[field] for field in last if field.name not in excluding}
    return start == end


def _validate_upgrade_links(decision: wire.PublicDecision, scene: wire.PublicScene) -> None:
    def has_reference(face: wire.CardFace) -> bool:
        if 12 in face.null_fields:
            raise TypedPublicationError("Public card upgrade reference cannot be null")
        return face.has_field("upgrade_card_row")

    def validate(face: wire.CardFace, expected: int | None) -> None:
        ordinal = face.upgrade_card_row
        if ordinal != expected or ordinal >= len(scene.cards) or face.after_upgrade is not None or 7 in face.null_fields:
            raise TypedPublicationError("Invalid public card upgrade reference")
        card = scene.cards[ordinal]
        if card.after_upgrade is None or not face.id or face.id != card.kind:
            raise TypedPublicationError("Public card upgrade reference disagrees with its card")

    player = decision.player
    if player is not None:
        deck_rows = (ordinal for ordinal, card in enumerate(scene.cards) if card.zone == "deck")
        for face in player.deck:
            ordinal = next(deck_rows, None)
            if has_reference(face):
                validate(face, ordinal)

    if any(has_reference(face) for face in decision.hand) or any(
        has_reference(face) for bundle in decision.bundles for face in bundle.cards
    ):
        raise TypedPublicationError("Card upgrade reference is outside a supported display row")
    candidates = [face for face in decision.cards if has_reference(face)]
    if not candidates:
        return
    if decision.decision != "card_select" or scene.prompt is None:
        raise TypedPublicationError("Card upgrade reference is outside a public selection")
    combat = scene.combat_action_ir_v1
    picker = combat.picker if combat is not None else None
    if picker is not None:
        candidate_rows = dict(enumerate(picker.card_row))
    else:
        card_rows = {card.ref: index for index, card in enumerate(scene.cards)}
        candidate_rows = {candidate.index: card_rows[candidate.ref] for candidate in scene.prompt.candidates
                          if candidate.ref in card_rows}
    for face in candidates:
        expected = candidate_rows.get(face.index) if face.has_field("index") else None
        validate(face, expected)


def _restore_upgrade_faces(frame: JSONObject, scene: JSONObject) -> None:
    cards = scene.get("cards")
    if not isinstance(cards, list):
        return
    player = frame.get("player")
    deck = player.get("deck") if isinstance(player, dict) else None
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
class TypedDecision:
    _decision: wire.PublicDecision
    _scene: wire.PublicScene
    _map: _Map | None
    fields: Mapping[str, JSONValue]
    extensions: Mapping[str, JSONValue]
    model_columns: ModelColumnBindings | None = field(default=None, compare=False, repr=False)

    @classmethod
    def read(
        cls, decision: wire.PublicDecision | None, maps: MapLayouts, columns: ModelColumns | None = None,
    ) -> TypedDecision:
        if decision is None or decision.autospire is None or not decision.decision:
            raise TypedPublicationError("Missing public decision or scene")
        scene = decision.autospire
        if (not scene.revision or scene.schema != "autospire-observation-v5"
                or scene.action_ir_schema != "autospire-action-ir-v2" or scene.card_parameter_format != "columns_v1"):
            raise TypedPublicationError("Invalid typed public decision identity")
        map_state = maps.resolve(scene.map) if scene.map is not None else None
        prepared = None
        if decision.prepared_model is not None:
            if columns is None:
                raise TypedPublicationError("Native model references lack their session index")
            try:
                prepared = columns.resolve(decision.prepared_model, scene.revision)
            except ModelColumnsError as error:
                raise TypedPublicationError(str(error)) from error
        return cls(decision, scene, map_state, _Fields(decision, excluding=_DECISION_DOMAIN, fixed={"type": "decision"}),
                   _Fields(scene, excluding=_SCENE_DOMAIN, map_state=map_state, card_rows=True), prepared)

    @property
    def combat(self) -> CombatActionIr | None:
        return self._scene.combat_action_ir_v1

    def card_parameters(self) -> dict[str, tuple[CardParameter, ...]]:
        result: dict[str, tuple[CardParameter, ...]] = {}
        for card in self._scene.cards:
            columns = card.parameter_columns_v1
            if columns is None:
                raise TypedPublicationError("Public card lacks its parameter columns")
            parameters = read_card_column_values(
                columns.name, columns.type, columns.field, columns.tags,
                [item.value if item.has_field("value") else None for item in columns.target],
                [item.value if item.has_field("value") else None for item in columns.value],
            )
            if card.zone != "hand" and any(stat.scope.endswith("_preview") for stat in parameters):
                raise TypedPublicationError("Card parameter preview outside the public hand")
            result[card.ref] = parameters
        return result

    def same_state(self, other: TypedDecision) -> bool:
        return (
            self._map == other._map
            and _same_message(self._scene, other._scene, frozenset({"revision", "map"}))
            and _same_message(self._decision, other._decision, _DECISION_EVIDENCE | _DECISION_DOMAIN)
        )

    def project_map(self, act: int | None, build: Callable[[], JSONObject]) -> JSONObject:
        if self._map is not None and act is not None and 1 <= act <= 3:
            return self._map.projection(act, build)
        return build()

    def diagnostic(self) -> JSONObject:
        _validate_upgrade_links(self._decision, self._scene)
        scene = {name: _decoded(value) for name, value in _present(self._scene, excluding=_SCENE_DOMAIN)}
        if self._map is not None:
            scene["map"] = self._map.rows()
        combat = self.combat
        if combat is not None:
            scene["combat_action_ir_v1"] = b64encode(combat.to_binary()).decode("ascii")
        fields = {name: _decoded(value) for name, value in _present(self._decision, excluding=_DECISION_DOMAIN)}
        _restore_upgrade_faces(fields, scene)
        return {"type": "decision", **fields, "autospire": scene}


@dataclass(frozen=True, slots=True)
class TypedStep:
    after: TypedDecision
    command: JSONObject
    completed: bool
    evidence: JSONObject

    @classmethod
    def read(cls, step: wire.DecisionStep, maps: MapLayouts, columns: ModelColumns | None = None) -> TypedStep:
        command = _decoded(step.command)
        if not isinstance(command, dict) or not step.has_field("completed") or step.null_fields:
            raise TypedPublicationError("Invalid public continuation step")
        evidence = {name: _decoded(value) for name, value in _present(step, excluding=frozenset({"after", "command", "completed"}))}
        return cls(TypedDecision.read(step.after, maps, columns), command, step.completed, evidence)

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
    def read(cls, advance: wire.PublicAdvance, maps: MapLayouts, columns: ModelColumns | None = None) -> TypedAdvance:
        if (advance.version != 2 or not advance.start_revision or not advance.stop or advance.null_fields
                or (advance.empty_fields != [3] if not advance.steps else bool(advance.empty_fields))
                or len(advance.steps) > 32):
            raise TypedPublicationError("Invalid typed advance receipt")
        return cls(advance.version, advance.start_revision, tuple(TypedStep.read(step, maps, columns) for step in advance.steps),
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
    def read(cls, combined: wire.ActionAdvance, maps: MapLayouts, columns: ModelColumns | None = None) -> TypedActionAdvance:
        after = TypedDecision.read(combined.action_after, maps, columns)
        outcome = combined.outcome
        if outcome is None:
            raise TypedPublicationError("Missing fused continuation outcome")
        advance = TypedAdvance.read(outcome.value, maps, columns) if outcome.field == "advance" else _row(outcome.value)
        return cls(after, advance)

    def diagnostic(self) -> JSONObject:
        return {"type": "action_advance_result", "action_after": self.after.diagnostic(),
                "advance": diagnostic_reply(self.advance)}


type ReplyBody = JSONObject | TypedDecision | TypedAdvance | TypedActionAdvance


def reply_type(body: ReplyBody) -> str:
    match body:
        case TypedDecision():
            return "decision"
        case TypedAdvance():
            return "advance_result"
        case TypedActionAdvance():
            return "action_advance_result"
        case dict():
            value = body.get("type")
            if isinstance(value, str) and value:
                return value
            raise TypedPublicationError("Engine reply lacks a nonempty type")


def diagnostic_reply(body: ReplyBody) -> JSONObject:
    return body if isinstance(body, dict) else body.diagnostic()


def decode_public_reply(
    payload: bytes, decode_control: Callable[[Struct], JSONObject], maps: MapLayouts, columns: ModelColumns | None = None,
) -> ReplyBody:
    try:
        reply = wire.PublicReply.from_binary(payload)
    except ValueError as error:
        raise TypedPublicationError(f"Invalid engine public Protobuf payload: {error}") from error
    body = reply.body
    if body is None:
        raise TypedPublicationError("Engine publication lacks a reply branch")
    if (columns is not None and columns.plan is not None and body.field != "control"
            and reply.model_columns_epoch == 0):
        raise TypedPublicationError("A typed model reply lacks its cache epoch")
    if columns is not None:
        try:
            columns.receive(reply.model_columns, reply.model_columns_epoch)
        except ModelColumnsError as error:
            raise TypedPublicationError(str(error)) from error
    elif reply.model_columns or reply.model_columns_epoch:
        raise TypedPublicationError("Native model assets lack their session index")
    for installed in reply.layouts:
        maps.install(installed.layout_id, installed.layout)
    match body.field:
        case "control":
            result = decode_control(body.value)
            if result.get("type") in ("decision", "advance_result", "action_advance_result"):
                raise TypedPublicationError("Decision data requires a typed reply branch")
        case "decision":
            result = TypedDecision.read(body.value, maps, columns)
        case "advance":
            result = TypedAdvance.read(body.value, maps, columns)
        case "action_advance":
            result = TypedActionAdvance.read(body.value, maps, columns)
    maps.finish_reply()
    return result
