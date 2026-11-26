from math import copysign

import pytest

from autospire.json_types import JSONValue
from autospire.structural_diff import diff_keyed_rows, diff_values


def _key(row: JSONValue, index: int) -> str | None:
    if isinstance(row, dict) and isinstance(key := row.get("id"), str):
        return key
    return None


def test_structural_diff_visits_utf16_paths_and_replaces_arrays_as_units() -> None:
    before = {"\ue000": 0.0, "😀": {"z": [True], "a": 1}, "gone": None}
    after = {"\ue000": -0.0, "😀": {"z": [1], "new": None}, "added": 1}
    changes = diff_values(before, after)
    assert [(change["kind"], change["path"]) for change in changes] == [
        ("remove", ["gone"]), ("remove", ["😀", "a"]), ("replace", ["😀", "z"]),
        ("add", ["😀", "new"]), ("replace", ["\ue000"]), ("add", ["added"]),
    ]
    zero = changes[-2]
    assert zero["kind"] == "replace" and zero["before"] == zero["after"] == 0
    assert copysign(1, zero["before"]) != copysign(1, zero["after"])
    assert changes[2] == {"kind": "replace", "path": ["😀", "z"], "before": [True], "after": [1]}


def test_keyed_diff_retains_prior_and_later_ordinals() -> None:
    before = [{"id": "a", "count": 1}, {"id": "drop"}, {"id": "b"}]
    after = [{"id": "new"}, {"id": "b"}, {"id": "a", "count": 2}]
    changes = diff_keyed_rows(before, after, _key)
    assert changes.order == ["new", "b", "a"]
    assert [(item.key, item.index) for item in changes.added] == [("new", 0)]
    assert [(item.key, item.index) for item in changes.removed] == [("drop", 1)]
    assert [(item.key, item.before_index, item.after_index) for item in changes.updated] == [("a", 0, 2)]
    assert changes.updated[0].changes == [{"kind": "replace", "path": ["count"], "before": 1, "after": 2}]
    assert diff_keyed_rows(before, [after[0], before[0], before[2]], _key).order is None


def test_keyed_diff_rejects_duplicate_signed_zero_and_invalid_json_keys() -> None:
    with pytest.raises(ValueError, match=r"duplicate row key at before\[1\]"):
        diff_keyed_rows([0.0, -0.0], [], lambda row, index: row)
    with pytest.raises(ValueError, match=r"invalid row key at after\[0\]"):
        diff_keyed_rows([], [True], lambda row, index: row)
