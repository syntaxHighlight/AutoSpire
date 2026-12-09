"""JSON values shared by the engine and policy boundaries."""

import json
from typing import cast

type JSONValue = None | bool | int | float | str | list[JSONValue] | JSONObject
type JSONObject = dict[str, JSONValue]


def utf16_key(value: str) -> bytes:
    return value.encode("utf-16-be")


def _reject_constant(value: str) -> JSONValue:
    raise ValueError(f"Invalid JSON numeric literal {value}")


def load_json(data: str | bytes) -> JSONValue:
    return cast(JSONValue, json.loads(data, parse_constant=_reject_constant))


def json_object(value: JSONValue, name: str) -> JSONObject:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an object")  # noqa: TRY004
    return value


def wire_integer(value: JSONValue) -> int | None:
    if type(value) is int:
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None
