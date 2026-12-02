"""Typed public card parameters consumed from the native column publication."""

import base64
import binascii
import re
from collections.abc import Sequence
from dataclasses import dataclass

from autospire.json_types import JSONObject, JSONValue
from autospire.publication import wire_index


class ObservationProjectionError(ValueError):
    def __init__(self, detail: str) -> None:
        super().__init__(f"Invalid CLI observation: {detail}")


def exact_decimal(value: object) -> str:
    if not isinstance(value, str) or re.fullmatch(r"-?[0-9]+(?:\.[0-9]+)?", value) is None:
        raise ObservationProjectionError("invalid exact numeric parameter")
    separator = value.removeprefix("-").partition(".")
    integral = separator[0].lstrip("0")
    fractional = separator[2].rstrip("0")
    coefficient = (integral + fractional).lstrip("0")
    limit = "79228162514264337593543950335"
    if len(fractional) > 28 or len(coefficient) > len(limit) or (
        len(coefficient) == len(limit) and coefficient > limit
    ):
        raise ObservationProjectionError("numeric parameter is outside CLR Decimal")
    sign = "-" if coefficient and value.startswith("-") else ""
    return sign + (integral or "0") + ("." + fractional if fractional else "")


def public_parameter(
    producer: str, name: str, native_type: str, scope: str, availability: str, kind: str, raw: object,
) -> JSONObject:
    if availability not in {"known", "unknown", "not_provided", "not_applicable"}:
        raise ObservationProjectionError("invalid public parameter availability")
    if kind == "audit_text":
        if not isinstance(raw, str):
            raise ObservationProjectionError("invalid public audit text")
        value: JSONObject = {"state": "known", "value": raw}
    elif availability != "known":
        value = {"state": availability}
    elif kind == "boolean":
        if raw not in ("0", "1"):
            raise ObservationProjectionError("invalid public boolean parameter")
        value = {"state": "known", "value": raw == "1"}
    else:
        decimal = exact_decimal(raw)
        if native_type == "System.Int32":
            if "." in decimal or not -(2**31) <= int(decimal) < 2**31:
                raise ObservationProjectionError("invalid Int32 parameter")
            value = {"state": "known", "value": {"kind": "integer", "value": int(decimal)}}
        else:
            value = {"state": "known", "value": {"kind": "decimal", "value": decimal}}
    return {
        "producer": producer, "native_name": name, "native_type": native_type,
        "binding_kind": "none", "scope": scope, "value_kind": kind, "value": value,
    }


@dataclass(frozen=True, slots=True)
class CardParameter:
    scope: str
    target: str | None
    preview: str | None
    field: JSONObject


_SCOPES = (
    ("instance_base", "none"), ("canonical", "none"), ("untargeted_preview", "normal"),
    ("targeted_preview", "normal"), ("targeted_preview", "multi_creature_targeting"),
)
_KINDS = ("number", "boolean", "audit_text")


def read_card_columns(block: JSONValue) -> tuple[CardParameter, ...]:
    if not isinstance(block, dict) or block.keys() != {"name", "type", "field", "tags", "target", "value"}:
        raise ObservationProjectionError("invalid card parameter columns")
    names, types = block["name"], block["type"]
    fields, encoded, targets, values = block["field"], block["tags"], block["target"], block["value"]
    if (not isinstance(names, list) or not isinstance(types, list) or not isinstance(encoded, str)
            or not isinstance(fields, list) or not isinstance(targets, list) or not isinstance(values, list)):
        raise ObservationProjectionError("invalid card parameter columns")
    try:
        tags = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as error:
        raise ObservationProjectionError("invalid card parameter tags") from error
    return read_card_column_values(names, types, fields, tags, targets, values)


def read_card_column_values(
    names: Sequence[JSONValue], types: Sequence[JSONValue], fields: Sequence[JSONValue], tags: bytes,
    targets: Sequence[JSONValue], values: Sequence[JSONValue],
) -> tuple[CardParameter, ...]:
    if len(names) != len(types):
        raise ObservationProjectionError("invalid card parameter declarations")
    declarations: list[tuple[str, str]] = []
    for name, native_type in zip(names, types, strict=True):
        if not isinstance(name, str) or not name or not isinstance(native_type, str) or not native_type:
            raise ObservationProjectionError("invalid card parameter declaration")
        declarations.append((name, native_type))
    if len(set(declarations)) != len(declarations):
        raise ObservationProjectionError("duplicate card parameter declaration")
    if not len(fields) == len(tags) == len(targets) == len(values):
        raise ObservationProjectionError("card parameter columns have unequal lengths")
    rows: list[CardParameter] = []
    for index, tag, target, raw in zip(fields, tags, targets, values, strict=True):
        declaration = wire_index(index)
        if declaration is None or declaration >= len(declarations):
            raise ObservationProjectionError("invalid card parameter declaration reference")
        kind_index, scope_index = divmod(tag, 8)
        if kind_index >= len(_KINDS) or scope_index >= len(_SCOPES):
            raise ObservationProjectionError("unknown card parameter tag")
        kind, (scope, preview) = _KINDS[kind_index], _SCOPES[scope_index]
        if scope == "targeted_preview":
            if not isinstance(target, str) or not target:
                raise ObservationProjectionError("missing card parameter target")
        elif target is not None:
            raise ObservationProjectionError("unexpected card parameter target")
        if raw is not None and not isinstance(raw, str):
            raise ObservationProjectionError("invalid card parameter value")
        name, native_type = declarations[declaration]
        value = public_parameter("sts2.dynamic_vars", name, native_type, scope,
                                 "unknown" if raw is None else "known", kind, raw)
        rows.append(CardParameter(scope, target, preview, value))
    return tuple(rows)
