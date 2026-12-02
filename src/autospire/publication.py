"""Validation of native v5 decisions and execution receipts."""

from __future__ import annotations

import re
from collections import ChainMap
from collections.abc import Callable, Iterator, Mapping
from copy import copy
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import TYPE_CHECKING

from .json_types import JSONObject, JSONValue

if TYPE_CHECKING:
    from autospire.engine.card_parameters import CardParameter

    from .combat_action_ir import CombatDomain
    from .mlx_model.inputs import SceneRecords
    from .typed_publication import (
        CrystalColumns,
        PublicColumnBlock,
        TypedAdvance,
        TypedDecision,
    )


class PublicationError(ValueError):
    """A native frame or execution receipt contradicts the protocol."""


def as_object(value: JSONValue) -> JSONObject | None:
    return value if isinstance(value, dict) else None


def as_rows(value: JSONValue) -> list[JSONValue] | None:
    return value if isinstance(value, list) else None


def get(value: JSONValue | Mapping[str, JSONValue], key: str) -> JSONValue:
    return value.get(key) if isinstance(value, (dict, Mapping)) else None


def wire_string(value: JSONValue) -> str | None:
    return value if isinstance(value, str) and value else None


def wire_integer(value: JSONValue) -> int | None:
    if type(value) is int:
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def wire_index(value: JSONValue) -> int | None:
    number = wire_integer(value)
    return number if number is not None and 0 <= number <= 2**31 - 1 else None


def wire_fields(value: JSONValue, *fields: str) -> bool:
    return isinstance(value, dict) and value.keys() == set(fields)


def only_reference(parameters: list[JSONValue], role: str) -> str | None:
    if len(parameters) != 1:
        return None
    row = parameters[0]
    if not wire_fields(row, "role", "ref") or get(row, "role") != role:
        return None
    return wire_string(get(row, "ref"))


def _exact(left: JSONValue, right: JSONValue) -> bool:
    """Compare wire values with booleans distinct from JSON numbers."""
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, dict):
        return (
            isinstance(right, dict) and left.keys() == right.keys()
            and all(_exact(value, right[key]) for key, value in left.items())
        )
    if isinstance(left, list):
        return (
            isinstance(right, list) and len(left) == len(right)
            and all(_exact(a, b) for a, b in zip(left, right))
        )
    return left == right


def _same_field(left: Mapping[str, JSONValue], right: Mapping[str, JSONValue], key: str) -> bool:
    return (key in left) == (key in right) and _exact(left.get(key), right.get(key))


@dataclass(frozen=True, slots=True)
class Publication:
    frame: Mapping[str, JSONValue]
    _typed: TypedDecision | None = field(default=None, repr=False)
    extensions: Mapping[str, JSONValue] = field(init=False)
    prompt_header: JSONObject | None = field(init=False, repr=False)
    revision: str = field(init=False)
    phase: str = field(init=False)
    _legacy_actions: list[JSONValue] = field(init=False, repr=False)
    combat_domain: CombatDomain | None = field(init=False, repr=False)
    card_ref_scope: str | None = field(init=False)
    inventory_values_source: str | None = field(init=False)
    power_values_source: str | None = field(init=False)
    collection_issues: tuple[str, ...] = field(init=False)

    def bind_public_scene(self, scene: SceneRecords) -> SceneRecords:
        if self._typed is None:
            return scene
        blocks = self._typed.retained_public_columns
        return replace(scene, public_columns=blocks) if blocks else scene

    schema = "autospire-observation-v5"
    action_ir_schema = "autospire-action-ir-v2"

    def __post_init__(self) -> None:
        typed = self._typed
        ext = typed.extensions if typed is not None else as_object(self.frame.get("autospire"))
        if (self.frame.get("type") != "decision" or ext is None
                or ext.get("schema") != self.schema or ext.get("action_ir_schema") != self.action_ir_schema):
            raise PublicationError("Expected a v5 decision with action IR v2")
        phase = wire_string(self.frame.get("decision"))
        revision = wire_string(ext.get("revision"))
        if phase is None or revision is None:
            raise PublicationError("Malformed CLI decision state or revision")
        domain: CombatDomain | None = None
        prompt_header = typed.extensions.prompt_header() if typed is not None else as_object(ext.get("prompt"))
        legal = as_rows(ext.get("legal_actions"))
        combat = typed.combat if typed is not None else None
        if combat is not None or "combat_action_ir_v1" in ext:
            from .combat_action_ir import CombatDomain

            if "legal_actions" in ext:
                raise PublicationError("combat action IR has two sources")
            domain = (CombatDomain.read_message(combat, phase, ext, typed=typed) if combat is not None
                      else CombatDomain.read(ext["combat_action_ir_v1"], phase, ext))
            if domain.picker_fields is not None:
                assert prompt_header is not None
                prompt_header = {**prompt_header, **domain.picker_fields}
                ext = ChainMap({"prompt": prompt_header}, ext)
        elif legal is None:
            raise PublicationError("Malformed CLI legal_actions")
        if "disclosures" in ext or "execution_progress" in ext:
            raise PublicationError("Execution disclosures and progress must be outside the decision publication")
        if "entity_continuity" in ext or ("entity_continuity" in self.frame and (
            "run_start" in self.frame or self.is_recovered
        )):
            raise PublicationError("Entity continuity must belong to a command receipt")
        boulder = "rolling_boulder_multi_target_batch_v1"
        if ("collection_issues" in self.frame or
                "collection_issues" in ext and ext["collection_issues"] != [boulder]):
            raise PublicationError("Invalid CLI collection issues")
        markers = (
            ("card_ref_scope", "combat_decision_v1", ("enemies",)),
            ("inventory_values_source", "native_inventory_tooltip_v1", ("relics", "potions")),
            ("power_values_source", "native_power_tooltip_v2", ("effects",)),
        )
        for key, expected, required in markers:
            if key in self.frame or key in ext and (
                ext[key] != expected or any(
                    not typed.has_row_collection(name) if typed is not None else as_rows(ext.get(name)) is None
                    for name in required
                )
            ):
                raise PublicationError(f"Invalid CLI publication marker {key}")
            object.__setattr__(self, key, expected if key in ext and not self.is_recovered else None)
        object.__setattr__(self, "extensions", ext)
        object.__setattr__(self, "prompt_header", prompt_header)
        object.__setattr__(self, "revision", revision)
        object.__setattr__(self, "phase", phase)
        object.__setattr__(self, "_legacy_actions", legal if legal is not None else [])
        object.__setattr__(self, "combat_domain", domain)
        issues = (boulder,) if "collection_issues" in ext and not self.is_recovered else ()
        object.__setattr__(self, "collection_issues", issues)

    @classmethod
    def from_frame(cls, frame: JSONValue) -> Publication:
        value = as_object(frame)
        if value is None:
            raise PublicationError("Expected a CLI decision object")
        return cls(value)

    @classmethod
    def from_typed(cls, decision: TypedDecision) -> Publication:
        return cls(decision.fields, decision)

    @property
    def is_typed(self) -> bool:
        return self._typed is not None

    @property
    def map_column_binding(self) -> tuple[bytes, frozenset[int]] | None:
        return self._typed.map_column_binding if self._typed is not None else None

    def diagnostic(self) -> JSONObject:
        if self._typed is not None:
            return self._typed.diagnostic()
        return dict(self.frame)

    def typed_card_parameters(self) -> dict[str, tuple[CardParameter, ...]] | None:
        return self._typed.card_parameters() if self._typed is not None else None

    @property
    def deck_columns_id(self) -> bytes | None:
        return self._typed.deck_columns_id if self._typed is not None else None

    def typed_retained_enemy_bodies(self) -> Iterator[tuple[str, str, str | None]] | None:
        return self._typed.retained_enemy_bodies() if self._typed is not None else None

    @property
    def typed_decision(self) -> TypedDecision | None:
        return self._typed

    @property
    def crystal_columns(self) -> CrystalColumns | None:
        return self._typed.crystal if self._typed is not None else None

    @property
    def retained_public_columns(self) -> tuple[PublicColumnBlock, ...]:
        return self._typed.retained_public_columns if self._typed is not None else ()

    def project_map(self, act: int | None, build: Callable[[], JSONObject]) -> JSONObject:
        return self._typed.project_map(act) if self._typed is not None else build()

    @property
    def legal_actions(self) -> list[JSONValue]:
        if self.combat_domain is not None:
            return [move.diagnostic() for move in self.combat_domain.moves]
        return self._legacy_actions

    @property
    def has_finite_actions(self) -> bool:
        return bool(self._legacy_actions if self.combat_domain is None else self.combat_domain.moves)

    @property
    def is_terminal(self) -> bool:
        return self.phase == "game_over"

    @property
    def is_recovered(self) -> bool:
        return "recovered_from" in self.frame

    def is_direct_successor(self, after: Publication) -> bool:
        return (
            self.revision != after.revision
            and not after.is_recovered
            and _same_field(self.extensions, after.extensions, "character")
            and _same_field(
                as_object(self.frame.get("context")) or {}, as_object(after.frame.get("context")) or {}, "ascension",
            )
        )

    @property
    def forced_command(self) -> JSONObject | None:
        if self.combat_domain is not None or len(self._legacy_actions) != 1:
            return None
        row = self._legacy_actions[0]
        if not wire_fields(row, "command", "parameters"):
            return None
        parameters = as_rows(get(row, "parameters"))
        command = as_object(get(row, "command"))
        if parameters is None or command is None or not wire_fields(command, "cmd", "action", "args"):
            return None
        if command["cmd"] != "action":
            return None
        args = command["args"]
        match self.phase, command["action"]:
            case "map_select", "select_map_node":
                if (wire_fields(args, "col", "row") and wire_index(get(args, "col")) is not None
                        and wire_index(get(args, "row")) is not None and only_reference(parameters, "map_node")):
                    return command
            case "reward_screen", "leave_rewards":
                if wire_fields(args) and not parameters and self.extensions.get("rewards") == []:
                    return command
            case "event_choice", "choose_option":
                choices = as_rows(self.extensions.get("choices"))
                index = wire_index(get(args, "option_index"))
                if not wire_fields(args, "option_index") or choices is None or index is None:
                    return None
                enabled = [choice for choice in choices if get(choice, "enabled") is True]
                if len(enabled) != 1:
                    return None
                option = enabled[0]
                ref = only_reference(parameters, "choice")
                if (get(option, "kind") == "PROCEED" and get(option, "action") == "choose_option"
                        and get(option, "argument") == "option_index" and wire_index(get(option, "index")) == index
                        and ref is not None and ref == get(option, "ref")):
                    return command
        return None

    def carrying_issues_from(self, previous: Publication) -> Publication:
        if self.collection_issues or not previous.collection_issues:
            return self
        after = copy(self)
        object.__setattr__(after, "collection_issues", previous.collection_issues)
        return after

    def has_same_public_state(self, other: Publication) -> bool:
        if self._typed is not None and other._typed is not None:
            return self._typed.same_state(other._typed)

        def comparable(publication: Publication) -> JSONObject:
            frame = {key: value for key, value in publication.frame.items()
                     if key not in {"run_start", "disclosures", "execution_progress", "entity_continuity"}}
            frame["autospire"] = {key: value for key, value in publication.extensions.items() if key != "revision"}
            return frame

        return _exact(comparable(self), comparable(other))


@dataclass(frozen=True, slots=True)
class NativeMilestones:
    floors_by_act: tuple[int, int, int]
    bosses_by_act: tuple[int, int, int]

    @property
    def value(self) -> JSONObject:
        return {"floors_by_act": list(self.floors_by_act), "bosses_by_act": list(self.bosses_by_act)}


@dataclass(frozen=True, slots=True)
class NativeProgress:
    milestones: NativeMilestones | None = None

    @property
    def value(self) -> JSONObject:
        if self.milestones is None:
            return {"state": "unknown"}
        return {"state": "known", "value": self.milestones.value}

    @classmethod
    def from_receipt(
        cls, owner: Mapping[str, JSONValue], before: Publication, command: JSONObject, after: Publication,
    ) -> NativeProgress:
        if "execution_progress" not in owner:
            return cls()
        progress = owner["execution_progress"]
        context = before.frame.get("context")
        act = wire_index(get(context, "act"))
        if act is None or not 1 <= act <= 3:
            raise PublicationError("Invalid native progress act")
        if wire_integer(progress) == 0:
            return cls(NativeMilestones((0, 0, 0), (0, 0, 0)))
        if not wire_fields(progress, "floors_by_act", "bosses_by_act"):
            raise PublicationError("Invalid native execution progress")

        def counts(key: str) -> tuple[int, int, int]:
            values = as_rows(get(progress, key))
            if values is None or len(values) != 3:
                raise PublicationError("Invalid native execution progress")
            parsed: list[int] = []
            for index, value in enumerate(values):
                count = wire_integer(value)
                if count != 0 and (count != 1 or index != act - 1):
                    raise PublicationError("Invalid native execution progress")
                parsed.append(1 if count == 1 else 0)
            return parsed[0], parsed[1], parsed[2]

        floors = counts("floors_by_act")
        bosses = counts("bosses_by_act")
        floor, boss = floors[act - 1], bosses[act - 1]
        after_act = wire_index(get(after.frame.get("context"), "act"))
        if (floor and (command.get("action") != "select_map_node" or after_act != act)
                or boss and not floor and get(context, "room_type") != "Boss"):
            raise PublicationError("Native milestone disagrees with its execution")
        if not (floor or boss):
            raise PublicationError("Invalid empty native execution progress")
        return cls(NativeMilestones(floors, bosses))


type _RowPairs = tuple[tuple[int, int], ...]


def _continuity_index(value: JSONValue) -> int:
    index = wire_integer(value)
    if index is None or not 0 <= index <= 2**32 - 1:
        raise PublicationError("Invalid entity continuity row index")
    return index


def _continuity_rows(receipt: JSONObject, name: str) -> list[JSONValue]:
    rows = as_rows(receipt.get(name, []))
    if rows is None:
        raise PublicationError("Invalid entity continuity rows")
    return rows


def _continuity_pairs(receipt: JSONObject, name: str) -> _RowPairs:
    pairs: list[tuple[int, int]] = []
    sources: set[int] = set()
    destinations: set[int] = set()
    for row in _continuity_rows(receipt, name):
        if not wire_fields(row, "before", "after"):
            raise PublicationError("Invalid entity continuity row pair")
        before, after = _continuity_index(get(row, "before")), _continuity_index(get(row, "after"))
        if before in sources or after in destinations:
            raise PublicationError("Duplicate entity continuity row")
        pairs.append((before, after))
        sources.add(before)
        destinations.add(after)
    return tuple(sorted(pairs))


def _projected_value(value: JSONValue) -> JSONValue:
    return get(value, "value") if get(value, "state") == "known" else None


def _projected_rows(record: JSONValue, name: str) -> int:
    rows = as_rows(_projected_value(get(record, name)))
    return len(rows) if rows is not None else 0


def _join_pairs(before: _RowPairs, after: dict[int, int]) -> _RowPairs:
    return tuple((source, after[middle]) for source, middle in before if middle in after)


@dataclass(frozen=True, slots=True)
class ArchiveContinuity:
    """Partial correspondences of continuously observable rows within a command or settled step."""

    hand_pairs: _RowPairs = ()
    play_pairs: _RowPairs = ()
    enemy_pairs: _RowPairs = ()
    removed_enemies: tuple[int, ...] = ()

    @classmethod
    def from_receipt(cls, value: JSONValue, before_revision: str, after_revision: str) -> ArchiveContinuity:
        receipt = as_object(value)
        if (receipt is None or not receipt.keys() <= {
            "from_revision", "to_revision", "hand", "play", "enemies", "removed_enemies",
        } or receipt.get("from_revision") != before_revision or receipt.get("to_revision") != after_revision):
            raise PublicationError("Entity continuity does not bind the native revisions")
        enemies = _continuity_pairs(receipt, "enemies")
        removed = tuple(sorted(_continuity_index(row) for row in _continuity_rows(receipt, "removed_enemies")))
        unique_removals = set(removed)
        if len(unique_removals) != len(removed) or any(source in unique_removals for source, _ in enemies):
            raise PublicationError("Duplicate or contradictory enemy removal in entity continuity")
        return cls(_continuity_pairs(receipt, "hand"), _continuity_pairs(receipt, "play"), enemies, removed)

    def to_receipt(self, before_revision: str, after_revision: str) -> JSONObject:
        value: JSONObject = {"from_revision": before_revision, "to_revision": after_revision}
        for name, pairs in (("hand", self.hand_pairs), ("play", self.play_pairs), ("enemies", self.enemy_pairs)):
            if pairs:
                value[name] = [{"before": before, "after": after} for before, after in pairs]
        if self.removed_enemies:
            value["removed_enemies"] = list(self.removed_enemies)
        return value

    def validate_rows(self, before: JSONObject, after: JSONObject) -> None:
        if self.hand_pairs or self.play_pairs:
            old_combat = _projected_value(get(before.get("player"), "combat"))
            new_combat = _projected_value(get(after.get("player"), "combat"))
            for name, pairs in (("hand", self.hand_pairs), ("play", self.play_pairs)):
                if pairs:
                    self._validate_pairs(pairs, _projected_rows(old_combat, name), _projected_rows(new_combat, name))
        if self.enemy_pairs or self.removed_enemies:
            old_battle = _projected_value(get(before.get("scene"), "battle"))
            new_battle = _projected_value(get(after.get("scene"), "battle"))
            old_count, new_count = _projected_rows(old_battle, "enemies"), _projected_rows(new_battle, "enemies")
            self._validate_pairs(self.enemy_pairs, old_count, new_count)
            if any(not 0 <= source < old_count for source in self.removed_enemies):
                raise PublicationError("Entity continuity removal is outside the published rows")

    @staticmethod
    def _validate_pairs(pairs: _RowPairs, old_count: int, new_count: int) -> None:
        if any(not (0 <= source < old_count and 0 <= target < new_count) for source, target in pairs):
            raise PublicationError("Entity continuity pair is outside the published rows")

    def joined(self, after: ArchiveContinuity) -> ArchiveContinuity:
        removed = set(after.removed_enemies)
        current_removals = tuple(source for source, middle in self.enemy_pairs if middle in removed)
        return ArchiveContinuity(
            _join_pairs(self.hand_pairs, dict(after.hand_pairs)),
            _join_pairs(self.play_pairs, dict(after.play_pairs)),
            _join_pairs(self.enemy_pairs, dict(after.enemy_pairs)),
            tuple(sorted(self.removed_enemies + current_removals)),
        )


@dataclass(frozen=True, slots=True)
class ExecutionEvidence:
    progress: NativeProgress
    disclosures: tuple[JSONObject, ...] = ()
    disclosure_coverage: str = "not_provided"
    disclosure_sources: tuple[str, ...] = ()
    collection_issues: tuple[str, ...] = ()
    continuity: ArchiveContinuity = ArchiveContinuity()

    @classmethod
    def from_receipt(
        cls, before: Publication, command: JSONObject, after: Publication, owner: JSONObject | None = None,
    ) -> ExecutionEvidence:
        record = after.frame if owner is None else owner
        progress = NativeProgress.from_receipt(record, before, command, after)
        continuity = ArchiveContinuity()
        if "entity_continuity" in record:
            continuity = ArchiveContinuity.from_receipt(record["entity_continuity"], before.revision, after.revision)
        if "disclosures" not in record:
            return cls(progress, collection_issues=after.collection_issues, continuity=continuity)
        records, sources = _decode_disclosures(record["disclosures"], before, command, after,
                                               record.get("completed") is not False)
        return cls(progress, records, "partial", sources, after.collection_issues, continuity)


class AdvanceStop(StrEnum):
    PENDING = "pending"
    TERMINAL = "terminal"
    NO_PROGRESS = "no_progress"
    EMPTY = "empty"
    EXTERNAL = "external"
    BUDGET = "budget"
    INTERRUPTED = "interrupted"


@dataclass(frozen=True, slots=True)
class AdvanceTransition:
    before: Publication
    after: Publication
    command: JSONObject
    completed: bool
    evidence: ExecutionEvidence


@dataclass(frozen=True, slots=True)
class AdvanceReceipt:
    transitions: tuple[AdvanceTransition, ...]
    final: Publication
    stop: AdvanceStop
    failure: JSONObject | None

    @classmethod
    def parse(cls, start: Publication, frame: JSONObject | TypedAdvance, request: JSONObject | None = None) -> AdvanceReceipt:
        typed = not isinstance(frame, dict)
        if typed:
            version, start_revision, steps = frame.version, frame.start_revision, frame.steps
            stop_name, failure = frame.stop, frame.failure
        else:
            version, start_revision, steps = wire_integer(frame.get("version")), frame.get("start_revision"), as_rows(frame.get("steps"))
            stop_name, failure = wire_string(frame.get("stop")), as_object(frame.get("failure"))
            fields = {"type", "version", "start_revision", "steps", "stop"}
            if stop_name == AdvanceStop.INTERRUPTED:
                fields.add("failure")
            if frame.get("type") != "advance_result" or frame.keys() != fields:
                raise PublicationError("Invalid CLI advance receipt fields")
        if (version != 2 or start_revision != start.revision or steps is None or len(steps) > 32
                or stop_name not in AdvanceStop):
            raise PublicationError("Invalid CLI advance receipt")
        stop = AdvanceStop(stop_name)
        if stop is AdvanceStop.INTERRUPTED:
            if (failure is None or failure.get("type") != "error" or failure.get("error_kind") not in ("fault", "unconfirmed")
                    or wire_string(failure.get("message")) is None):
                raise PublicationError("Invalid interrupted CLI advance receipt")
        elif failure is not None:
            raise PublicationError("Unexpected failure on a completed CLI advance receipt")
        if request is not None:
            budget = wire_integer(request.get("max_steps"))
            if (request.get("cmd") != "advance" or request.get("revision") != start.revision
                    or budget is None or not 1 <= budget <= 32 or len(steps) > budget
                    or stop is AdvanceStop.BUDGET and len(steps) != budget):
                raise PublicationError("CLI advance receipt does not match the submitted request")

        previous = start
        seen = {start.revision}
        transitions: list[AdvanceTransition] = []
        unchanged = False
        from .typed_publication import TypedStep

        for value in steps:
            if transitions and not transitions[-1].completed:
                raise PublicationError("CLI advance continued past a pending operation")
            if unchanged:
                raise PublicationError("CLI advance continued past an unchanged publication")
            if isinstance(value, TypedStep):
                command, completed, step = value.command, value.completed, value.evidence
                after = Publication.from_typed(value.after)
            else:
                step = as_object(value)
                command = as_object(get(value, "command"))
                completed = get(value, "completed")
                if (step is None or command is None or not isinstance(completed, bool)
                        or not step.keys() <= {
                            "command", "completed", "after", "disclosures", "execution_progress", "entity_continuity",
                        }):
                    raise PublicationError("Invalid or disconnected CLI advance step")
                after = Publication.from_frame(step.get("after"))
            if not _exact(previous.forced_command, command):
                raise PublicationError("Invalid or disconnected CLI advance step")
            if "disclosures" in after.frame or "execution_progress" in after.frame:
                raise PublicationError("CLI advance disclosures and progress belong to the step")
            if "entity_continuity" in after.frame:
                raise PublicationError("CLI advance entity continuity belongs to the step")
            if not completed and "entity_continuity" in step:
                raise PublicationError("Unfinished command carries entity continuity")
            if after.revision in seen or not previous.is_direct_successor(after):
                raise PublicationError("CLI advance step has no unique direct successor in this run")
            unchanged = completed and not after.is_terminal and previous.phase == after.phase and previous.has_same_public_state(after)
            after = after.carrying_issues_from(previous)
            evidence = ExecutionEvidence.from_receipt(previous, command, after, step)
            transitions.append(AdvanceTransition(previous, after, command, completed, evidence))
            seen.add(after.revision)
            previous = after
        last = transitions[-1] if transitions else None
        if not _valid_stop(stop, previous, last, unchanged):
            raise PublicationError("Invalid CLI advance stop for this decision")
        return cls(tuple(transitions), previous, stop, failure)


def _valid_stop(stop: AdvanceStop, final: Publication, last: AdvanceTransition | None, unchanged: bool) -> bool:
    if stop is AdvanceStop.INTERRUPTED:
        return last is not None and last.completed and not final.is_terminal and not unchanged
    if last is not None and not last.completed:
        return stop is AdvanceStop.PENDING
    if final.is_terminal:
        return stop is AdvanceStop.TERMINAL
    if unchanged:
        return stop is AdvanceStop.NO_PROGRESS
    match stop:
        case AdvanceStop.PENDING:
            return True
        case AdvanceStop.EMPTY:
            return not final.has_finite_actions
        case AdvanceStop.EXTERNAL:
            return final.has_finite_actions and final.forced_command is None
        case AdvanceStop.BUDGET:
            return last is not None and final.forced_command is not None
        case _:
            return False


def _check_disclosure(condition: bool, message: str) -> None:
    if not condition:
        raise PublicationError(message)


def _visible(value: JSONValue) -> bool:
    return isinstance(value, str) and bool(value.strip()) and not any(
        (ord(char) < 32 and char not in "\t\n\r") or ord(char) == 127 for char in value
    )


def _objects(value: JSONValue) -> list[JSONObject]:
    return [item for item in as_rows(value) or [] if isinstance(item, dict)]


_CARD_FIELDS = {
    "kind", "card_type", "rarity", "target_type", "upgrade", "cost_kind", "cost", "star_cost_kind",
    "star_cost", "keywords", "replay_count", "name", "description",
}


def _card_face(card: JSONValue, *, pandora: bool = False) -> JSONObject:
    from .observation import MISSING, ObservationProjectionError, _detached_card_facts

    if not isinstance(card, dict):
        raise PublicationError("Invalid disclosed card face")
    mapped = dict(card)
    enchantment = MISSING
    if pandora:
        enchantment = mapped.pop("enchantment", None)
        if "enchantment" in card:
            if (
                not wire_fields(enchantment, "kind", "amount", "status", "description_key", "name")
                or not re.fullmatch(r"ENCHANTMENT\.[A-Z0-9_]+", wire_string(get(enchantment, "kind")) or "")
                or get(enchantment, "amount") is not None and wire_integer(get(enchantment, "amount")) is None
                or not _visible(get(enchantment, "status")) or not _visible(get(enchantment, "description_key"))
                or get(enchantment, "name") is not None and (
                    not _visible(get(enchantment, "name")) or "{" in (wire_string(get(enchantment, "name")) or "")
                )
            ):
                raise PublicationError("Invalid Pandora’s Box public card enchantment")
    if mapped.keys() != _CARD_FIELDS:
        raise PublicationError("Invalid disclosed card face fields")
    try:
        return _detached_card_facts(mapped, enchantment)
    except ObservationProjectionError as error:
        raise PublicationError("Invalid disclosed card face") from error


def _card_result(card: JSONValue, *, original: JSONObject | None = None, reference: str | None = None) -> JSONObject:
    from .observation import absent, known

    result: JSONObject = {
        "kind": "card_result", "before": known(_card_face(original)) if original is not None else absent(),
        "after": known(_card_face(card)), "content": absent(),
    }
    if reference is not None:
        result["original_ref"] = reference
    return result


def _pandora_face(card: JSONValue) -> JSONObject:
    from .observation import absent, known

    if not isinstance(card, dict):
        raise PublicationError("Invalid Pandora’s Box card")
    current = {key: value for key, value in card.items() if key not in {"unupgraded_preview", "upgrade_preview"}}
    result = _card_face(current, pandora=True)
    level = wire_index(get(result["upgrade"], "value"))
    if level is None:
        raise PublicationError("Invalid Pandora’s Box upgrade level")
    views: list[JSONValue] = []
    for variant, key, expected in (("base", "unupgraded_preview", 0), ("upgrade", "upgrade_preview", level + 1)):
        if key not in card:
            continue
        comparison = _card_face(card[key], pandora=True)
        if expected == level or comparison["definition"] != result["definition"] or get(comparison["upgrade"], "value") != expected:
            raise PublicationError("Pandora’s Box preview disagrees with its result card")
        views.append({"variant": variant, "certainty": "exact_preview", "card": comparison, "tips": absent()})
    result["views"] = known(views) if views else absent()
    return result


def _disclosure_content(title: JSONValue, description: JSONValue) -> JSONObject:
    from .observation import _face

    content = as_object(_face(title, description).get("value"))
    if content is None or not as_rows(get(get(content.get("value"), "description"), "value")):
        raise PublicationError("Invalid disclosure text")
    if title is not None and not as_rows(get(get(content.get("value"), "title"), "value")):
        raise PublicationError("Invalid disclosure title")
    return content


def _notice(page: JSONObject) -> JSONObject:
    event, key, language, description = (page.get(field) for field in ("event_id", "page_key", "language", "description"))
    title = page.get("title")
    if (
        not isinstance(event, str) or not isinstance(key, str) or not isinstance(language, str)
        or not _visible(description) or description == key
        or "title" in page and (not _visible(title) or title == event.removeprefix("EVENT.") + ".title")
    ):
        raise PublicationError("Invalid event completion face")
    return {
        "kind": "notice",
        "content": _disclosure_content(title, description),
        "event_page": {"event_id": event, "page_key": key, "language": language},
    }


def _bound_completion_keys(event: str, origin: str, option: str, page: str) -> bool:
    if not re.fullmatch(r"EVENT\.[A-Z][A-Z0-9_]*", event):
        return False
    entry = event.removeprefix("EVENT.")
    initial = entry + ".pages.INITIAL.description"
    match entry:
        case "THE_LANTERN_KEY":
            return (
                origin == initial and option == "THE_LANTERN_KEY.pages.INITIAL.options.RETURN_THE_KEY"
                and page == "THE_LANTERN_KEY.pages.DONE.options.RETURN_THE_KEY.description"
            )
        case "SUNKEN_TREASURY":
            return origin == initial and any(
                option == f"SUNKEN_TREASURY.pages.INITIAL.options.{key}" and page == f"SUNKEN_TREASURY.pages.{key}.description"
                for key in ("FIRST_CHEST", "SECOND_CHEST")
            )
        case "TRIAL":
            return (
                origin == "TRIAL.trialFormat" and page == "TRIAL.trialResult"
                and bool(re.fullmatch(r"TRIAL\.pages\.(MERCHANT|NOBLE|NONDESCRIPT)\.options\.(GUILTY|INNOCENT)", option))
            )
        case "SLIPPERY_BRIDGE":
            return (
                (origin == initial or bool(re.fullmatch(r"SLIPPERY_BRIDGE\.pages\.HOLD_ON_([0-6]|LOOP)\.description", origin)))
                and option == "SLIPPERY_BRIDGE.pages.INITIAL.options.OVERCOME"
                and page == "SLIPPERY_BRIDGE.pages.OVERCOME.description"
            )
        case "DARV" | "NEOW" | "NONUPEIPE" | "OROBAS" | "PAEL" | "TANX" | "TEZCATARA" | "VAKUU" | "FAKE_MERCHANT" | "PUNCH_OFF" | "THE_ARCHITECT" | "BATTLEWORN_DUMMY":
            return False
    pattern = re.escape(entry) + r"\.pages\.[A-Z0-9_]+"
    if not all(re.fullmatch(pattern + r"\.description", key) for key in (origin, page)):
        return False
    if option == "PROCEED":
        return entry == "RELIC_TRADER" and origin == initial and page == "RELIC_TRADER.pages.DONE.description"
    return bool(re.fullmatch(pattern + r"\.options\.[A-Z0-9_]+", option))


_COMPLETION_SCOPES = {
    "event_completion_page_v2", "wongo_downgrade_page_v1", "whispering_earring_talk_v1",
    "self_help_book_selection_completion_v1", "event_combat_completion_page_v1", "event_combat_upgrade_previews_v1",
    "card_preview_and_event_combat_completion_v1", "event_combat_disclosures_v2", "pandoras_box_cards_view_v1",
}
_PREVIEW_SCOPES = ("card_cmd_preview_single_combat_v1", "card_cmd_preview_combat_v2")


def _decode_disclosures(
    value: JSONValue, before: Publication, command: JSONObject, after: Publication, completed: bool,
) -> tuple[tuple[JSONObject, ...], tuple[str, ...]]:
    batch = as_object(value)
    if batch is None:
        raise PublicationError("Invalid native disclosure batch")
    scope = wire_string(batch.get("scope"))
    if scope in _COMPLETION_SCOPES and not completed:
        raise PublicationError("Disclosure requires a completed CLI step")
    decoder = _DisclosureBoundary(before, command, after)
    match scope:
        case "merchant_purchase_failure_v1":
            return (decoder.merchant_failure(batch),), ()
        case "card_cmd_preview_single_combat_v1" | "card_cmd_preview_combat_v2":
            return decoder.card_previews(batch)
        case "event_completion_page_v2":
            return (decoder.event_completion(batch),), ()
        case "wongo_downgrade_page_v1":
            return decoder.wongo_completion(batch), ()
        case "whispering_earring_talk_v1":
            return (decoder.earring_dialogue(batch),), ()
        case "self_help_book_selection_completion_v1":
            return (decoder.book_completion(batch),), ()
        case "event_combat_completion_page_v1":
            return (decoder.dummy_completion(batch),), ()
        case "event_combat_upgrade_previews_v1":
            return decoder.dummy_upgrades(batch), ()
        case "card_preview_and_event_combat_completion_v1" | "event_combat_disclosures_v2":
            return decoder.combined_dummy(batch)
        case "pandoras_box_cards_view_v1":
            return (decoder.pandora_cards(batch),), ()
        case "card_cmd_transform_astrolabe_v1":
            return decoder.astrolabe_transforms(batch), ()
        case _:
            raise PublicationError("Invalid native disclosure scope")


class _DisclosureBoundary:
    def __init__(self, before: Publication, command: JSONObject, after: Publication) -> None:
        self.before = before
        self.after = after
        self.prior = before.extensions
        self.next = after.extensions
        self.from_room = as_object(before.frame.get("context")) or {}
        self.to_room = as_object(after.frame.get("context")) or {}
        self.command = command
        self.args = as_object(command.get("args")) or {}
        self.action = wire_string(command.get("action"))
        self.is_action = wire_fields(command, "cmd", "action", "args") and command["cmd"] == "action"
        domain = before.combat_domain
        if domain is None:
            self.routes = [row for row in _objects(before.legal_actions) if _exact(row.get("command"), command)]
        else:
            self.routes = [move.diagnostic() for move in domain.moves if
                           move.name == self.action and _exact(move.command(), command)]
            if domain.picker_fields is not None:
                prompt = as_object(self.prior.get("prompt")) or {}
                self.prior = ChainMap({"prompt": {**prompt, "candidates": [
                    {"ref": candidate.ref, "index": candidate.index} for candidate in domain.candidates
                ]}}, self.prior)
        self.params = (as_rows(self.routes[0].get("parameters")) or []) if len(self.routes) == 1 else []

    def same_context(self, *fields: str) -> bool:
        return all(
            wire_index(self.from_room.get(key)) is not None and _exact(self.from_room.get(key), self.to_room.get(key))
            for key in fields
        )

    def same_map_node(self) -> bool:
        nodes = [
            [row for row in _objects(extensions.get("map")) if row.get("current") is True]
            for extensions in (self.prior, self.next)
        ]
        if any(len(rows) != 1 for rows in nodes):
            return False
        prior, next_node = nodes[0][0], nodes[1][0]
        return (
            wire_string(prior.get("ref")) is not None and all(
                wire_index(row.get(axis)) is not None for row in (prior, next_node) for axis in ("row", "col")
            ) and all(_exact(prior.get(key), next_node.get(key)) for key in ("ref", "row", "col"))
        )

    def matches_receipt(self, batch: JSONObject) -> bool:
        return (
            batch.get("before_revision") == self.before.revision and batch.get("after_revision") == self.after.revision
            and _exact(batch.get("command"), self.command)
        )

    def merchant_failure(self, batch: JSONObject) -> JSONObject:
        entry, status = batch.get("shop_entry"), batch.get("status")
        index = wire_index(self.args.get("potion_index"))
        _check_disclosure(
            wire_fields(batch, "scope", "shop_entry", "status") and wire_string(entry) is not None
            and status in ("FailureForbidden", "FailureSpace") and self.before.phase == self.after.phase == "shop"
            and self.before.is_direct_successor(self.after) and self.is_action and self.action == "buy_potion"
            and wire_fields(self.args, "potion_index") and index is not None,
            "Invalid merchant purchase failure or direct shop successor",
        )

        def offers(extensions: Mapping[str, JSONValue]) -> list[JSONObject]:
            return [
                row for row in _objects(extensions.get("choices"))
                if row.get("action") == "buy_potion" and row.get("argument") == "potion_index"
                and row.get("offer_kind") == "potion" and wire_index(row.get("index")) == index
            ]

        old, new = offers(self.prior), offers(self.next)
        _check_disclosure(
            len(old) == len(new) == 1 and old[0].get("ref") == new[0].get("ref") == entry
            and old[0].get("enabled") is True and wire_string(old[0].get("definition_id")) is not None
            and old[0].get("definition_id") == new[0].get("definition_id")
            and only_reference(self.params, "shop_entry") == entry,
            "Merchant decline disagrees with its published offer and remaining potion",
        )
        return {"kind": "merchant_purchase_failure", "shop_entry": entry, "status": status}

    def bound_card_play(self) -> bool:
        index = wire_index(self.args.get("card_index"))
        target = wire_index(self.args.get("target_index"))
        if (
            self.before.phase != "combat_play" or not self.before.is_direct_successor(self.after)
            or not self.is_action or self.action != "play_card" or index is None
            or (not wire_fields(self.args, "card_index") if target is None else not wire_fields(self.args, "card_index", "target_index"))
            or len(self.params) != (1 if target is None else 2)
        ):
            return False
        ref = only_reference(self.params[:1], "source")
        if ref is None or not any(
            row.get("ref") == ref and row.get("zone") == "hand" and wire_index(row.get("index")) == index
            and row.get("can_play") is not False for row in _objects(self.prior.get("cards"))
        ):
            return False
        if target is None:
            return True
        ref = only_reference(self.params[1:], "target")
        return ref is not None and any(
            row.get("ref") == ref and wire_index(row.get("index")) == target
            for row in _objects(self.prior.get("enemies"))
        )

    def card_previews(self, batch: JSONObject) -> tuple[tuple[JSONObject, ...], tuple[str, ...]]:
        _check_disclosure(self.bound_card_play(), "Card preview lacks a bound combat play and direct successor")
        if batch.get("scope") == _PREVIEW_SCOPES[0]:
            cards = as_rows(batch.get("cards"))
            if not wire_fields(batch, "scope", "cards") or cards is None or not 1 <= len(cards) <= 51:
                raise PublicationError("Invalid single combat preview")
            return tuple(_card_result(card) for card in cards), ()
        reveals = as_rows(batch.get("reveals"))
        if (
            not wire_fields(batch, "scope", "before_revision", "after_revision", "args", "reveals")
            or reveals is None or not 1 <= len(reveals) <= 51 or self.before.is_recovered
            or batch.get("before_revision") != self.before.revision or batch.get("after_revision") != self.after.revision
            or not _exact(batch.get("args"), self.args) or wire_string(self.prior.get("character")) is None
            or not self.same_context("act", "floor", "ascension") or self.from_room.get("act_id") != self.to_room.get("act_id")
        ):
            raise PublicationError("Ordered combat preview crosses its action or run context")
        records: list[JSONObject] = []
        sources: list[str] = []
        for reveal in reveals:
            source = wire_string(get(reveal, "source"))
            if not wire_fields(reveal, "source", "card") or source not in ("preview", "pile_add"):
                raise PublicationError("Invalid combat card preview source")
            records.append(_card_result(get(reveal, "card")))
            sources.append(source)
        if "pile_add" not in sources:
            raise PublicationError("Ordered combat preview lacks a pile-add display")
        return tuple(records), tuple(sources)

    def completion_page(self, batch: JSONObject, *extra: str) -> JSONObject:
        pages = _objects(batch.get("pages"))
        if (
            not wire_fields(batch, "scope", "pages", "source", "before_revision", "after_revision", *extra)
            or len(pages) != 1 or len(as_rows(batch.get("pages")) or []) != 1
            or not (
                wire_fields(pages[0], "event_id", "page_key", "language", "description")
                or wire_fields(pages[0], "event_id", "page_key", "language", "description", "title")
            )
        ):
            raise PublicationError("Invalid CLI completion disclosure")
        return pages[0]

    def completion_map_successor(self, batch: JSONObject) -> bool:
        return (
            not self.before.is_recovered and self.before.is_direct_successor(self.after)
            and batch.get("before_revision") == self.before.revision and batch.get("after_revision") == self.after.revision
            and self.after.phase == "map_select" and "event_page" not in self.next and "prompt" not in self.next
            and self.from_room.get("room_type") == "Event" and self.to_room.get("room_type") == "Map"
            and self.same_context("act", "floor") and wire_string(self.prior.get("character")) is not None
        )

    def event_option(self) -> JSONObject | None:
        source = as_object(self.prior.get("event_page"))
        index = wire_index(self.args.get("option_index"))
        if (
            self.before.phase != "event_choice" or source is None or not self.is_action or self.action != "choose_option"
            or not wire_fields(self.args, "option_index") or index is None
        ):
            return None
        choices = _objects(self.prior.get("choices"))
        matching = [row for row in choices if wire_index(row.get("index")) == index]
        if len(matching) != 1:
            return None
        option = matching[0]
        ref = wire_string(option.get("ref"))
        if (
            ref is None or option.get("enabled") is not True or sum(row.get("ref") == ref for row in choices) != 1
            or any(option.get(key) != source.get(key) for key in ("event_id", "page_key"))
            or wire_string(option.get("option_key")) is None or option.get("kind") != option.get("option_key")
            or option.get("action") != self.action or option.get("argument") != "option_index"
            or only_reference(self.params, "choice") != ref
        ):
            return None
        return option

    def event_completion(self, batch: JSONObject, *extra: str) -> JSONObject:
        page = self.completion_page(batch, *extra)
        option = self.event_option()
        source = as_object(self.prior.get("event_page")) or {}
        origin = as_object(batch.get("source")) or {}
        event = wire_string(page.get("event_id"))
        key = wire_string(page.get("page_key"))
        source_key = wire_string(origin.get("page_key"))
        option_key = wire_string(origin.get("option_key"))
        title_matches = (
            "title" not in page if event == "EVENT.THE_LANTERN_KEY"
            else "title" in page and page["title"] == source.get("title")
        )
        if (
            option is None or "prompt" in self.prior or not self.completion_map_successor(batch)
            or not wire_fields(origin, "event_id", "page_key", "option_key", "option_ref", "option_index")
            or any(origin[key] != source.get(key) for key in ("event_id", "page_key"))
            or origin["option_key"] != option.get("option_key") or origin["option_ref"] != option.get("ref")
            or not _exact(origin["option_index"], option.get("index"))
            or event is None or key is None or source_key is None or option_key is None
            or event != origin["event_id"] or key == source_key or not _bound_completion_keys(event, source_key, option_key, key)
            or page.get("language") not in ("en", "zh") or page["language"] != source.get("language") or not title_matches
        ):
            raise PublicationError("Event completion disagrees with its source or direct map successor")
        return _notice(page)

    def wongo_completion(self, batch: JSONObject) -> tuple[JSONObject, ...]:
        notice = self.event_completion(batch, "card")
        origin = batch.get("source")
        card = batch["card"]
        _check_disclosure(
            get(origin, "event_id") == "EVENT.WELCOME_TO_WONGOS"
            and get(origin, "page_key") == "WELCOME_TO_WONGOS.pages.INITIAL.description"
            and get(origin, "option_key") == "WELCOME_TO_WONGOS.pages.INITIAL.options.LEAVE"
            and get(notice["event_page"], "page_key") == "WELCOME_TO_WONGOS.pages.LEAVE.description"
            and wire_index(self.from_room.get("act")) == 2 and _visible(self.from_room.get("act_id"))
            and self.from_room["act_id"] == self.to_room.get("act_id") and wire_index(self.from_room.get("ascension")) is not None
            and (wire_integer(get(self.after.frame.get("player"), "hp")) or 0) > 0
            and self.same_map_node() and wire_index(get(card, "upgrade")) == 0,
            "Wongo downgrade disagrees with its direct Leave settlement",
        )
        return _card_result(card), notice

    def earring_dialogue(self, batch: JSONObject) -> JSONObject:
        relic = "RELIC.WHISPERING_EARRING"
        key, language, dialogue = batch.get("loc_key"), batch.get("language"), batch.get("text")
        row, col = wire_index(self.args.get("row")), wire_index(self.args.get("col"))
        ref = only_reference(self.params, "map_node")

        def owns(extensions: Mapping[str, JSONValue]) -> bool:
            return any(item.get("kind") == relic for item in _objects(extensions.get("relics")))

        def at_destination(node: JSONObject) -> bool:
            return (
                node.get("ref") == ref and node.get("kind") == "Monster"
                and wire_index(node.get("row")) == row and wire_index(node.get("col")) == col
            )

        _check_disclosure(
            wire_fields(batch, "scope", "source", "speaker", "loc_table", "loc_key", "language", "text")
            and batch["source"] == relic and batch["speaker"] == "player" and batch["loc_table"] == "relics"
            and key in ("WHISPERING_EARRING.approval", "WHISPERING_EARRING.warning")
            and language in ("en", "zh") and _visible(dialogue) and dialogue != key
            and self.before.phase == "map_select" and self.after.phase == "combat_play"
            and self.before.is_direct_successor(self.after) and self.is_action and self.action == "select_map_node"
            and wire_fields(self.args, "row", "col") and row is not None and col is not None and ref is not None
            and wire_string(self.prior.get("character")) is not None and self.to_room.get("room_type") == "Monster"
            and wire_integer(self.after.frame.get("round")) == 1 and wire_integer(self.next.get("player_turn")) == 1
            and (wire_integer(get(self.after.frame.get("player"), "hp")) or 0) > 0 and owns(self.prior) and owns(self.next)
            and any(at_destination(node) for node in _objects(self.prior.get("map")))
            and any(node.get("current") is True and at_destination(node) for node in _objects(self.next.get("map"))),
            "Whispering Earring disagrees with its direct first-turn combat entry",
        )
        return {
            "kind": "dialogue", "source": relic, "speaker": "player", "loc_table": "relics",
            "loc_key": key, "language": language, "content": _disclosure_content(None, dialogue),
        }

    def submitted_indices(self) -> tuple[int, ...] | None:
        csv = self.args.get("indices")
        if not self.is_action or self.action != "select_cards" or not wire_fields(self.args, "indices") or not isinstance(csv, str):
            return None
        if not csv:
            return ()
        pieces = csv.split(",")
        if any(not piece.isascii() or not piece.isdecimal() or len(piece) > 10 for piece in pieces):
            return None
        result = tuple(int(piece) for piece in pieces)
        if len(set(result)) != len(result) or any(value > 2**31 - 1 for value in result) or ",".join(map(str, result)) != csv:
            return None
        return result

    def book_completion(self, batch: JSONObject) -> JSONObject:
        page = self.completion_page(batch)
        prompt = as_object(self.prior.get("prompt")) or {}
        origin = as_object(prompt.get("event_origin")) or {}
        claim = as_object(batch.get("source")) or {}
        prefix = "SELF_HELP_BOOK.pages.INITIAL.options."
        option = wire_string(origin.get("option_key")) or ""
        suffix = option[len(prefix):] if option.startswith(prefix) else ""
        result = {
            "READ_THE_BACK": ("Attack", "ENCHANTMENT.SHARP"),
            "READ_PASSAGE": ("Skill", "ENCHANTMENT.NIMBLE"),
            "READ_ENTIRE_BOOK": ("Power", "ENCHANTMENT.SWIFT"),
        }.get(suffix)
        indices = self.submitted_indices()
        candidates = as_rows(prompt.get("candidates")) or []
        if (
            self.before.phase != "card_select" or "event_page" in self.prior
            or not self.completion_map_successor(batch) or not self.same_map_node()
            or not wire_fields(origin, "event_id", "page_key", "option_key", "language", "title")
            or origin.get("event_id") != "EVENT.SELF_HELP_BOOK"
            or origin.get("page_key") != "SELF_HELP_BOOK.pages.INITIAL.description" or result is None
            or origin.get("language") not in ("en", "zh") or not _visible(origin.get("title"))
            or not _valid_grid_prompt(prompt, "unordered", 1, 1) or prompt.get("source") != option
            or len(candidates) <= 1 or not wire_fields(claim, "event_id", "page_key", "option_key", "selected_ref")
            or any(claim[key] != origin[key] for key in ("event_id", "page_key", "option_key"))
            or indices is None or len(indices) != 1 or indices[0] >= len(candidates)
        ):
            raise PublicationError("Self Help Book lacks its native selection and direct successor")
        index = indices[0]
        ref = wire_string(get(candidates[index], "ref"))
        if (
            ref is None or wire_index(get(candidates[index], "index")) != index or claim["selected_ref"] != ref
            or sum(get(card, "ref") == ref for card in candidates) != 1
        ):
            raise PublicationError("Self Help Book disclosure disagrees with the selected card")
        earlier, later = (
            [row for row in _objects(extensions.get("cards")) if row.get("zone") == "deck" and row.get("ref") == ref]
            for extensions in (self.prior, self.next)
        )
        if len(earlier) != 1 or len(later) != 1:
            raise PublicationError("Self Help Book requires a unique deck card")
        old, new = earlier[0], later[0]
        _check_disclosure(
            old.get("card_type") == new.get("card_type") == result[0] and "enchantment" in old and old["enchantment"] is None
            and (wire_string(old.get("kind")) or "").startswith("CARD.") and wire_index(old.get("upgrade")) is not None
            and old["kind"] == new.get("kind") and _exact(old["upgrade"], new.get("upgrade"))
            and get(new.get("enchantment"), "kind") == result[1] and wire_index(get(new.get("enchantment"), "amount")) == 2
            and all(page.get(key) == origin[key] for key in ("event_id", "language", "title"))
            and page.get("page_key") == f"SELF_HELP_BOOK.pages.{suffix}.description",
            "Self Help Book disclosure disagrees with deck enchantment or finished page",
        )
        return _notice(page)

    def dummy_boundary(self) -> tuple[JSONObject, str, bool]:
        actions = {
            "combat_play": ("play_card", "end_turn", "use_potion"),
            "reward_screen": ("take_reward", "leave_rewards"), "card_select": ("select_cards",),
            "card_reward": ("select_card_reward", "select_reward_alternative"), "bundle_select": ("select_bundle",),
        }
        origin = as_object(self.prior.get("event_combat_origin"))
        encounter = wire_string(get(origin, "encounter_id"))
        if (
            not wire_fields(origin, "event_id", "encounter_id") or get(origin, "event_id") != "EVENT.BATTLEWORN_DUMMY"
            or encounter is None or not re.fullmatch(r"ENCOUNTER\.BATTLEWORN_DUMMY_EVENT_V[123]_ENCOUNTER", encounter)
            or self.before.is_recovered or not self.before.is_direct_successor(self.after) or not self.is_action
            or self.action not in actions.get(self.before.phase, ()) or not self.same_context("floor", "act")
            or self.from_room.get("act_id") != self.to_room.get("act_id") or wire_string(self.prior.get("character")) is None
            or not self.same_map_node() or "event_page" in self.prior or "event_page" in self.next or "prompt" in self.next
            or (wire_integer(get(self.after.frame.get("player"), "hp")) or 0) <= 0
        ):
            raise PublicationError("Battleworn Dummy receipt lacks a direct event-combat successor")
        assert origin is not None
        selection = False
        if self.before.phase == "card_select":
            prompt = as_object(self.prior.get("prompt")) or {}
            indices = self.submitted_indices()
            order, candidates = prompt.get("selection_order"), as_rows(prompt.get("candidates"))
            low, high = wire_index(prompt.get("min_select")), wire_index(prompt.get("max_select"))
            if (
                indices is not None and prompt.get("kind") == "card_select" and prompt.get("allow_repeated") is False
                and order in ("ordered", "unordered") and candidates is not None and low is not None and high is not None
            ):
                selection = (
                    len(indices) <= high and (len(indices) >= low or not indices and prompt.get("cancelable") is True)
                    and all(index < len(candidates) and wire_index(get(candidates[index], "index")) == index for index in indices)
                    and (order == "ordered" or tuple(sorted(indices)) == indices)
                )
        if len(self.routes) != 1 and not selection:
            raise PublicationError("Battleworn Dummy disclosure lacks a bound route")
        return origin, encounter, selection

    def dummy_completion(self, batch: JSONObject) -> JSONObject:
        page = self.completion_page(batch, "command")
        origin, encounter, _ = self.dummy_boundary()
        source = as_object(batch.get("source")) or {}
        result = wire_string(source.get("result"))
        page_key = {
            "victory": "BATTLEWORN_DUMMY.pages.VICTORY.description",
            "timeout": "BATTLEWORN_DUMMY.pages.DEFEAT.description",
        }.get(result)
        _check_disclosure(
            self.matches_receipt(batch) and wire_fields(source, "event_id", "encounter_id", "result")
            and source["event_id"] == origin["event_id"] and source["encounter_id"] == encounter
            and page_key is not None and page.get("page_key") == page_key and page.get("event_id") == source["event_id"]
            and page.get("language") in ("en", "zh") and "title" in page,
            "Battleworn Dummy completion disagrees with its combat or overlay",
        )
        room = self.from_room.get("room_type")
        eligible = (
            room == "Monster" and self.before.phase in ("combat_play", "card_select")
            or room == "Event" and result == "victory"
            and self.before.phase in ("reward_screen", "card_reward", "card_select", "bundle_select")
        )
        _check_disclosure(
            eligible and self.after.phase == "map_select" and self.to_room.get("room_type") == "Map"
            and "event_combat_origin" not in self.next,
            "Battleworn Dummy completion lacks an eligible direct successor",
        )
        return _notice(page)

    def dummy_upgrades(self, batch: JSONObject) -> tuple[JSONObject, ...]:
        origin, encounter, selection = self.dummy_boundary()
        cards = as_rows(batch.get("cards"))
        if (
            not wire_fields(batch, "scope", "command", "source", "cards", "before_revision", "after_revision")
            or cards is None or not 1 <= len(cards) <= 2 or not self.matches_receipt(batch)
            or encounter != "ENCOUNTER.BATTLEWORN_DUMMY_EVENT_V2_ENCOUNTER" or batch["source"] != origin
            or self.from_room.get("room_type") != "Monster"
        ):
            raise PublicationError("Battleworn Dummy upgrades are not bound to a second-setting action")
        eligible = (
            selection if self.before.phase == "card_select"
            else self.before.phase == "combat_play" and (self.action != "play_card" or self.bound_card_play())
        )
        linked = (
            self.after.phase == "map_select" and self.to_room.get("room_type") == "Map" and "event_combat_origin" not in self.next
            or self.after.phase == "reward_screen" and self.to_room.get("room_type") == "Event"
            and as_rows(self.next.get("rewards")) is not None and self.next.get("event_combat_origin") == origin
        )
        if not eligible or not linked or any(not wire_index(get(card, "upgrade")) for card in cards):
            raise PublicationError("Invalid Battleworn Dummy upgraded card face or successor")
        return tuple(_card_result(card) for card in cards)

    def combined_dummy(self, batch: JSONObject) -> tuple[tuple[JSONObject, ...], tuple[str, ...]]:
        batches = _objects(batch.get("batches"))
        if (
            not wire_fields(batch, "scope", "batches") or not 2 <= len(batches) <= 3
            or len(batches) != len(as_rows(batch["batches"]) or [])
        ):
            raise PublicationError("Invalid combined combat disclosure")
        with_preview = batches[0].get("scope") in _PREVIEW_SCOPES
        if batch["scope"] == "card_preview_and_event_combat_completion_v1":
            if len(batches) != 2 or not with_preview or batches[1].get("scope") != "event_combat_completion_page_v1":
                raise PublicationError("Invalid combined combat preview and completion")
            records, sources = self.card_previews(batches[0])
            return (*records, self.dummy_completion(batches[1])), sources

        upgrade = batches[1 if with_preview else 0]
        completion = batches[-1] if not with_preview or len(batches) == 3 else None
        if upgrade.get("scope") != "event_combat_upgrade_previews_v1" or not with_preview and len(batches) != 2:
            raise PublicationError("Invalid combined combat upgrades")
        records, sources = self.card_previews(batches[0]) if with_preview else ((), ())
        combined = (*records, *self.dummy_upgrades(upgrade))
        if completion is not None:
            if completion.get("scope") != "event_combat_completion_page_v1" or get(completion.get("source"), "result") != "victory":
                raise PublicationError("Invalid combined combat victory")
            combined = (*combined, self.dummy_completion(completion))
        return combined, sources

    def bound_darv_option(self, suffix: str) -> bool:
        page = self.prior.get("event_page")
        return (
            get(page, "event_id") == "EVENT.DARV" and get(page, "page_key") == "DARV.pages.INITIAL.description"
            and get(self.event_option(), "option_key") == "DARV.pages.INITIAL.options." + suffix
        )

    def pandora_cards(self, batch: JSONObject) -> JSONObject:
        relic = "RELIC.PANDORAS_BOX"
        source = as_object(batch.get("source")) or {}
        cards = as_rows(batch.get("cards"))
        before_relics = as_rows(self.prior.get("relics"))
        if (
            not wire_fields(batch, "scope", "command", "source", "cards", "before_revision", "after_revision")
            or not wire_fields(source, "event_id", "option_key", "relic_id") or source["event_id"] != "EVENT.DARV"
            or source["relic_id"] != relic or source["option_key"] != "DARV.pages.INITIAL.options.PANDORAS_BOX"
            or not cards or not self.bound_darv_option("PANDORAS_BOX") or not self.matches_receipt(batch)
            or not self.completion_map_successor(batch) or "prompt" in self.prior or wire_index(self.from_room.get("act")) not in (2, 3)
            or self.from_room.get("act_id") != self.to_room.get("act_id")
            or get(self.prior.get("event_page"), "language") not in ("en", "zh") or not self.same_map_node()
            or before_relics is None or any(get(row, "kind") == relic for row in before_relics)
            or not any(get(row, "kind") == relic for row in as_rows(self.next.get("relics")) or [])
        ):
            raise PublicationError("Pandora’s Box card results disagree with the direct Darv option and relic acquisition")
        return {"kind": "card_result_batch", "source": relic, "cards": [_pandora_face(card) for card in cards]}

    def astrolabe_transforms(self, batch: JSONObject) -> tuple[JSONObject, ...]:
        pairs, prior, later = (
            as_rows(value) for value in (batch.get("pairs"), self.prior.get("cards"), self.next.get("cards"))
        )
        if (
            not wire_fields(batch, "scope", "pairs") or pairs is None or not 1 <= len(pairs) <= 3
            or not self.before.is_direct_successor(self.after) or self.after.phase != "map_select"
            or prior is None or later is None
        ):
            raise PublicationError("Astrolabe disclosure lacks its deck or direct map successor")
        deck = [row for row in _objects(prior) if row.get("zone") == "deck"]
        if self.bound_darv_option("ASTROLABE"):
            if any(wire_string(row.get("card_type")) is None or as_rows(row.get("keywords")) is None for row in deck):
                raise PublicationError("Astrolabe requires the published deck types and keywords")
            selected = [
                wire_string(row.get("ref")) for row in deck
                if row.get("card_type") != "Quest" and "Eternal" not in (as_rows(row.get("keywords")) or [])
            ]
        else:
            prompt = as_object(self.prior.get("prompt")) or {}
            candidates, indices = as_rows(prompt.get("candidates")), self.submitted_indices()
            if (
                self.before.phase != "card_select" or not _valid_grid_prompt(prompt, "ordered", 3, 3)
                or prompt.get("source") != "DARV.pages.INITIAL.options.ASTROLABE"
                or prompt.get("transform_source") != "RELIC.ASTROLABE" or candidates is None or len(candidates) <= 3
                or indices is None or len(indices) != 3
                or any(index >= len(candidates) or wire_index(get(candidates[index], "index")) != index for index in indices)
            ):
                raise PublicationError("Astrolabe is not bound to a direct Darv transform selection")
            selected = [wire_string(get(candidates[index], "ref")) for index in indices]
        if len(selected) != len(pairs) or len(set(selected)) != len(selected) or None in selected:
            raise PublicationError("Astrolabe disclosure differs from the selected cards")

        def deck_by_ref(rows: list[JSONObject]) -> dict[str, JSONObject]:
            indexed: dict[str, JSONObject] = {}
            for row in rows:
                ref = wire_string(row.get("ref"))
                if ref is None or ref in indexed:
                    raise PublicationError("Invalid Astrolabe deck identity")
                indexed[ref] = row
            return indexed

        old_cards = deck_by_ref(deck)
        new_cards = deck_by_ref([row for row in _objects(later) if row.get("zone") == "deck"])
        additions = iter(row for ref, row in new_cards.items() if ref not in old_cards)

        def matches(row: JSONObject, face: JSONObject) -> bool:
            return all(_exact(row.get(key), face.get(key)) for key in ("kind", "card_type", "upgrade"))

        records: list[JSONObject] = []
        for pair, reference in zip(pairs, selected, strict=True):
            assert reference is not None
            original, replacement = as_object(get(pair, "original")), as_object(get(pair, "replacement"))
            old = old_cards.get(reference)
            if (
                not wire_fields(pair, "original_ref", "original", "replacement") or get(pair, "original_ref") != reference
                or original is None or replacement is None or old is None or not matches(old, original)
                or original.get("card_type") == "Quest" or not isinstance(original.get("keywords"), list)
                or "Eternal" in original["keywords"] or reference in new_cards
            ):
                raise PublicationError("Astrolabe disclosure differs from the selected deck card")
            if not any(matches(added, replacement) for added in additions):
                raise PublicationError("Astrolabe replacements disagree with successor deck order")
            records.append(_card_result(replacement, original=original, reference=reference))
        return tuple(records)


def _valid_grid_prompt(prompt: JSONObject, order: str, minimum: int, maximum: int) -> bool:
    return (
        prompt.get("kind") == "card_select" and prompt.get("selection_order_schema") == "autospire-selection-order-v3"
        and prompt.get("selection_order") == order and prompt.get("selection_ui") == "grid"
        and prompt.get("allow_repeated") is False and prompt.get("parameter_role") == "selected"
        and wire_index(prompt.get("min_select")) == minimum and wire_index(prompt.get("max_select")) == maximum
        and prompt.get("cancelable") is False
    )
