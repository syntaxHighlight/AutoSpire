"""Resolve a revision's typed combat action domain against its public entities."""

import base64
import binascii
from collections.abc import Mapping
from dataclasses import dataclass

from .combat_action_pb import CombatActionIr
from .json_types import JSONObject, JSONValue
from .publication import (
    PublicationError,
    as_object,
    as_rows,
    get,
    wire_index,
    wire_string,
)
from .typed_publication import TypedDecision, TypedPublicationError

_MOVE_NAMES = {
    CombatActionIr.Move.PLAY_CARD: "play_card", CombatActionIr.Move.END_TURN: "end_turn",
    CombatActionIr.Move.USE_POTION: "use_potion", CombatActionIr.Move.DISCARD_POTION: "discard_potion",
}


@dataclass(frozen=True, slots=True)
class CombatMove:
    name: str
    source_index: int
    source: str | None
    target_index: int
    target: str | None

    def command(self) -> JSONObject:
        args: JSONObject = {}
        if self.source is not None:
            args["card_index" if self.name == "play_card" else "potion_index"] = self.source_index
        if self.target is not None:
            args["target_index"] = self.target_index
        return {"cmd": "action", "action": self.name, "args": args}

    def diagnostic(self) -> JSONObject:
        parameters: list[JSONValue] = []
        if self.source is not None:
            parameters.append({"role": "source", "ref": self.source})
        if self.target is not None:
            parameters.append({"role": "target", "ref": self.target})
        return {"command": self.command(), "parameters": parameters}


@dataclass(frozen=True, slots=True)
class PickerCandidate:
    ref: str
    index: int


@dataclass(frozen=True, slots=True)
class CombatDomain:
    moves: tuple[CombatMove, ...]
    candidates: tuple[PickerCandidate, ...]
    picker_fields: JSONObject | None

    @classmethod
    def read(cls, encoded: JSONValue, phase: str, ext: Mapping[str, JSONValue]) -> CombatDomain:
        if not isinstance(encoded, str):
            raise PublicationError("invalid combat action IR payload")
        try:
            data = base64.b64decode(encoded, validate=True)
            message = CombatActionIr.from_binary(data)
        except (ValueError, binascii.Error) as error:
            raise PublicationError("invalid combat action IR payload") from error
        return cls.read_message(message, phase, ext)

    @classmethod
    def read_message(
        cls, message: CombatActionIr, phase: str, ext: Mapping[str, JSONValue], *,
        typed: TypedDecision | None = None,
    ) -> CombatDomain:
        if phase not in ("combat_play", "card_select") or not (
            isinstance(ext.get("enemies"), list) if typed is None else typed.has_row_collection("enemies")
        ):
            raise PublicationError("combat action IR is outside a public combat decision")

        moves, sources, targets = message.move, message.source, message.target
        if len(moves) != len(sources) or len(sources) != len(targets):
            raise PublicationError("combat action columns have unequal lengths")
        raw_cards = as_rows(ext.get("cards")) if typed is None else None
        if not (raw_cards is not None if typed is None else typed.has_row_collection("cards")):
            raise PublicationError("combat action IR lacks its card table")
        picker = message.picker
        if phase == "card_select":
            prompt = as_object(ext.get("prompt"))
            if moves or picker is None or prompt is None or prompt.get("kind") != "card_select":
                raise PublicationError("combat picker disagrees with its decision")
            if not (picker.has_field("minimum") and picker.has_field("maximum") and picker.has_field("cancelable")
                    and picker.has_field("hand_ui") and picker.has_field("ordered")):
                raise PublicationError("combat picker lacks a required field")
            header: JSONObject = {
                "min_select": picker.minimum, "max_select": picker.maximum, "cancelable": picker.cancelable,
                "selection_ui": "hand" if picker.hand_ui else "grid", "selection_order": "ordered" if picker.ordered else "unordered",
                "allow_repeated": False, "parameter_role": "selected", "selection_order_schema": "autospire-selection-order-v3",
            }
            if picker.has_field("candidate_display_order_known"):
                header["candidate_display_order_known"] = picker.candidate_display_order_known
            if header.keys() & prompt.keys() or "candidate_display_order_known" in prompt or "candidates" in prompt:
                raise PublicationError("combat picker duplicates its public contract")
            if typed is None:
                assert raw_cards is not None
                references = (
                    wire_string(get(raw_cards[ordinal], "ref")) if ordinal < len(raw_cards) else None
                    for ordinal in picker.card_row
                )
            else:
                cards = typed.combat_card_references()
                assert cards is not None
                references = (cards[ordinal] if ordinal < len(cards) else None for ordinal in picker.card_row)
            candidates: list[PickerCandidate] = []
            for index, ref in enumerate(references):
                if ref is None:
                    raise PublicationError("combat picker references an unknown card")
                candidates.append(PickerCandidate(ref, index))
            return cls((), tuple(candidates), header)

        if picker is not None or "prompt" in ext:
            raise PublicationError("ordinary combat has a selection prompt")
        if typed is None:
            hand = _references(raw_cards, hand_only=True)
            enemies = _references(as_rows(ext.get("enemies")))
            potions = _references(as_rows(ext.get("potions")))
        else:
            try:
                hand = typed.combat_hand_indices()
                enemies = typed.combat_enemy_indices()
                potions = typed.combat_potion_indices()
            except TypedPublicationError as error:
                raise PublicationError(str(error)) from error
            assert enemies is not None
            if potions is None:
                raise PublicationError("combat action IR lacks its entity table")
        rows: list[CombatMove] = []
        seen: set[tuple[str, int, int]] = set()
        for move, source_index, target_index in zip(moves, sources, targets, strict=True):
            name = _MOVE_NAMES.get(move)
            if name is None:
                raise PublicationError("unknown combat operation")
            key = (name, source_index, target_index)
            if key in seen:
                raise PublicationError("duplicate combat action")
            seen.add(key)
            if name == "end_turn":
                if source_index != -1 or target_index != -1:
                    raise PublicationError("end turn cannot have a source or target")
                rows.append(CombatMove(name, -1, None, -1, None))
                continue
            source = (hand if name == "play_card" else potions).get(source_index)
            if source is None:
                raise PublicationError("combat action references an unknown source")
            target = enemies.get(target_index)
            if target_index != -1 and (target is None or name == "discard_potion"):
                raise PublicationError("combat action has an invalid target")
            rows.append(CombatMove(name, source_index, source, target_index, target))
        if ("end_turn", -1, -1) not in seen:
            raise PublicationError("combat action IR lacks end turn")
        return cls(tuple(rows), (), None)


def _references(rows: list[JSONValue] | None, *, hand_only: bool = False) -> dict[int, str]:
    if rows is None:
        raise PublicationError("combat action IR lacks its entity table")
    result: dict[int, str] = {}
    seen: set[str] = set()
    for row in rows:
        ref = wire_string(get(row, "ref"))
        if ref is None or ref in seen:
            raise PublicationError("invalid combat entity reference")
        seen.add(ref)
        if hand_only and get(row, "zone") != "hand":
            continue
        index = wire_index(get(row, "index"))
        if index is None or index in result:
            raise PublicationError("invalid or duplicate combat entity index")
        result[index] = ref
    return result
