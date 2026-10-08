"""Compare recorded relic state with the owned native SavedProperties.

Recorder contract: spire-codex-mod 46f0669, ReplayRecorder.RelicState/StateValue:
CLR names use the recorder's character-wise Snake conversion.
Only recorded fields are asserted; the complete native save remains authoritative.
In particular the recorder loses numeric array elements, and omitted properties
must never be reconstructed from defaults.
"""

from typing import Any


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError("saved properties: " + message)


def _snake(name: str) -> str:
    return "".join(("_" if i else "") + c.lower() if c.isupper() else c
                   for i, c in enumerate(name))


def _bare(value: Any) -> str:
    _require(type(value) is str and "." in value, "native model id")
    return str(value).split(".", 1)[1]


def recorded_relic_properties(props: object) -> dict[str, Any]:
    """Project native properties exactly as supported recorder telemetry does."""
    if props is None:
        return {}
    _require(type(props) is dict, "native property object")
    assert isinstance(props, dict)
    _require(not props.keys() - {"ints", "bools", "strings", "int_arrays", "model_ids",
                                "cards", "card_arrays"}, "unknown native property group")
    result: dict[str, Any] = {}
    for group, entries in props.items():
        _require(type(entries) is list, "native property group list")
        for entry in entries:
            _require(type(entry) is dict and entry.keys() == {"name", "value"},
                     "native property fields")
            name, value = entry["name"], entry["value"]
            _require(type(name) is str and bool(name), "native property name")
            key = _snake(name)
            _require(key not in result, "duplicate native property name")
            if group in ("ints", "bools", "strings"):
                _require(type(value) is {"ints": int, "bools": bool, "strings": str}[group],
                         "native property value type")
            elif group == "model_ids":
                value = _bare(value)
            elif group == "int_arrays":
                _require(type(value) is list and all(type(x) is int for x in value),
                         "native integer array")
                # StateValue(IEnumerable).OfType<string>() drops all integer elements.
                value = []
            else:
                # SerializableCard lacks the runtime Id reflection contract; do not
                # guess an equivalence from its save JSON representation.
                raise ValueError("saved properties: unsupported recorded card property")
            result[key] = value
    return result


def validate_source_relics(source: object, native: object) -> None:
    """Validate ordered IDs and every supplied persistent-state field."""
    _require(type(source) is list and type(native) is list, "relic snapshot lists")
    assert isinstance(source, list) and isinstance(native, list)
    _require(len(source) == len(native), "relic snapshot length")
    for recorded, saved in zip(source, native, strict=True):
        _require(type(recorded) is dict and recorded.keys() in ({"id"}, {"id", "state"}),
                 "unsupported source relic attributes")
        _require(type(saved) is dict and type(recorded["id"]) is str
                 and saved.get("id") == "RELIC." + recorded["id"], "relic ID mismatch")
        if "state" not in recorded:
            continue
        state = recorded["state"]
        _require(type(state) is dict and all(type(k) is str for k in state), "source state object")
        represented = recorded_relic_properties(saved.get("props"))
        for key, value in state.items():
            _require(key in represented and type(value) is type(represented[key])
                     and value == represented[key], "source relic state mismatch: " + key)
