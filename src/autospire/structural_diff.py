"""Structural differences in ordered, acyclic public JSON observations."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import copysign, isfinite, isnan
from typing import Literal, TypedDict

from .json_types import JSONValue


class Add(TypedDict):
    kind: Literal["add"]
    path: list[str]
    after: JSONValue


class Remove(TypedDict):
    kind: Literal["remove"]
    path: list[str]
    before: JSONValue


class Replace(TypedDict):
    kind: Literal["replace"]
    path: list[str]
    before: JSONValue
    after: JSONValue


type StructuralEdit = Add | Remove | Replace
type RowKey = str | int | float


@dataclass(frozen=True, slots=True)
class IndexedRow:
    key: RowKey
    index: int
    value: JSONValue


@dataclass(frozen=True, slots=True)
class KeyedRowUpdate:
    key: RowKey
    before_index: int
    after_index: int
    changes: list[StructuralEdit]


@dataclass(frozen=True, slots=True)
class KeyedRowDiff:
    added: list[IndexedRow]
    removed: list[IndexedRow]
    updated: list[KeyedRowUpdate]
    order: list[RowKey] | None


def utf16_key(value: str) -> bytes:
    return value.encode("utf-16-be")


def json_equal(left: JSONValue, right: JSONValue) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return left is right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        if isinstance(left, float) and isinstance(right, float) and isnan(left) and isnan(right):
            return True
        return left == right and (left != 0 or copysign(1, left) == copysign(1, right))
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(json_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(json_equal(value, right[key]) for key, value in left.items())
    return left == right


def diff_values(before: JSONValue, after: JSONValue) -> list[StructuralEdit]:
    """Visit object fields in UTF-16 order. Treat arrays as indivisible values."""
    edits: list[StructuralEdit] = []
    field_path: list[str] = []

    def visit(old: JSONValue, new: JSONValue) -> None:
        if not (isinstance(old, dict) and isinstance(new, dict)):
            if not json_equal(old, new):
                edits.append({"kind": "replace", "path": field_path.copy(), "before": old, "after": new})
            return
        for field in sorted(old, key=utf16_key):
            field_path.append(field)
            if field in new:
                visit(old[field], new[field])
            else:
                edits.append({"kind": "remove", "path": field_path.copy(), "before": old[field]})
            field_path.pop()
        for field in sorted(new.keys() - old.keys(), key=utf16_key):
            edits.append({"kind": "add", "path": [*field_path, field], "after": new[field]})

    visit(before, after)
    return edits


def diff_keyed_rows(
    before: Sequence[JSONValue],
    after: Sequence[JSONValue],
    key_of: Callable[[JSONValue, int], RowKey | None],
) -> KeyedRowDiff:
    def index(rows: Sequence[JSONValue], side: str) -> dict[RowKey, IndexedRow]:
        result: dict[RowKey, IndexedRow] = {}
        for position, row in enumerate(rows):
            key = key_of(row, position)
            if not isinstance(key, str) and (
                isinstance(key, bool) or not isinstance(key, (int, float))
                or (isinstance(key, float) and not isfinite(key))
            ):
                raise ValueError(f"invalid row key at {side}[{position}]")
            if isinstance(key, (int, float)) and key == 0:
                key = 0
            if key in result:
                raise ValueError(f"duplicate row key at {side}[{position}] (first at {result[key].index})")
            result[key] = IndexedRow(key, position, row)
        return result

    first = index(before, "before")
    last = index(after, "after")
    removed = [row for key, row in first.items() if key not in last]
    added: list[IndexedRow] = []
    updated: list[KeyedRowUpdate] = []
    previous_index = -1
    reordered = False
    for key, row in last.items():
        prior = first.get(key)
        if prior is None:
            added.append(row)
            continue
        reordered |= prior.index < previous_index
        previous_index = prior.index
        if changes := diff_values(prior.value, row.value):
            updated.append(KeyedRowUpdate(key, prior.index, row.index, changes))
    return KeyedRowDiff(added, removed, updated, list(last) if reordered else None)
