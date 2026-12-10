"""Build the entity definition and canonical card parameter catalog."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from autospire.engine import GAME_BUILD
from autospire.json_types import JSONObject, JSONValue, utf16_key


class CatalogError(ValueError):
    def __init__(self, detail: str) -> None:
        super().__init__(f"Invalid CLI definition catalog: {detail}")


@dataclass(frozen=True, slots=True)
class CatalogSources:
    categories: bytes
    parameter_sources: bytes
    mechanism_tags: bytes

    @classmethod
    def read(cls, repository: Path) -> Self:
        data = repository / "data"
        static = data / "static"
        return cls(
            (data / f"catalog-{GAME_BUILD}.json").read_bytes(),
            (static / "native-parameter-sources.json").read_bytes(),
            (static / f"reviewed-mechanism-tags-{GAME_BUILD}.json").read_bytes(),
        )


@dataclass(frozen=True, slots=True)
class DefinitionCatalog:
    record: JSONObject
    canonical_card_parameters: dict[str, JSONValue]


def _object(value: object, subject: str) -> JSONObject:
    if not isinstance(value, dict):
        raise CatalogError(f"invalid {subject}")
    return value


def _text(value: object, subject: str) -> str:
    if not isinstance(value, str) or not value:
        raise CatalogError(f"missing or invalid {subject}")
    return value


def _json(value: bytes, subject: str) -> JSONObject:
    try:
        decoded: object = json.loads(value)
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise CatalogError(f"invalid {subject}") from error
    return _object(decoded, subject)


def _rows(value: object, subject: str) -> list[JSONObject]:
    if not isinstance(value, list):
        raise CatalogError(f"invalid {subject}")
    return [_object(row, subject) for row in value]


def _strings(value: object, subject: str) -> set[str]:
    if not isinstance(value, list):
        raise CatalogError(f"invalid {subject}")
    result = {_text(row, subject) for row in value}
    if len(result) != len(value):
        raise CatalogError(f"duplicate {subject}")
    return result


def _index(value: object, key: str, subject: str) -> dict[str, JSONObject]:
    indexed: dict[str, JSONObject] = {}
    for entry in _rows(value, subject):
        identity = _text(entry.get(key), subject)
        if identity in indexed:
            raise CatalogError(f"duplicate {subject} identity")
        indexed[identity] = entry
    return indexed


def _require_same(expected: set[str], actual: set[str], subject: str) -> None:
    missing = expected - actual
    unexpected = actual - expected
    if missing:
        raise CatalogError(f"{subject} missing {min(missing, key=utf16_key)}")
    if unexpected:
        raise CatalogError(f"{subject} has unexpected {min(unexpected, key=utf16_key)}")


def _native_parameter_types(data: bytes) -> set[str]:
    raw = _json(data, "parameter source manifest")
    if raw.get("schema") != "autospire-native-parameter-sources-v1" or raw.get("game_build") != GAME_BUILD:
        raise CatalogError("parameter source manifest build or schema")
    types = _strings(raw.get("native_dynamic_types"), "native dynamic types")
    if not types:
        raise CatalogError("empty native dynamic types")
    return types


def _reviewed_labels(data: bytes, ids: set[str]) -> tuple[list[str], dict[str, set[str]]]:
    raw = _json(data, "reviewed mechanism labels")
    if raw.get("schema") != "autospire-reviewed-mechanism-tags-v1" or raw.get("game_build") != GAME_BUILD:
        raise CatalogError("mechanism label build or schema")
    vocab_obj = _object(raw.get("vocabulary"), "mechanism vocabulary")
    codes = _index(vocab_obj.get("labels"), "code", "mechanism vocabulary")
    positions: dict[int, str] = {}
    for code, row in codes.items():
        position = row.get("id")
        if type(position) is not int or position in positions:
            raise CatalogError("invalid mechanism vocabulary positions")
        positions[position] = code
    if not positions or positions.keys() != set(range(len(codes))):
        raise CatalogError("invalid mechanism vocabulary positions")
    vocabulary = [positions[i] for i in range(len(positions))]
    by_model: dict[str, set[str]] = {}
    for entry in _rows(raw.get("accepted_labels"), "accepted labels"):
        model = _text(entry.get("model_id"), "accepted model")
        code = _text(entry.get("code"), "accepted code")
        if model not in ids or code not in codes:
            raise CatalogError("accepted label is outside the catalog or vocabulary")
        tags = by_model.setdefault(model, set())
        if code in tags:
            raise CatalogError(f"duplicate accepted label {model}/{code}")
        tags.add(code)
    return vocabulary, by_model


def _canonical_card_parameters(row: JSONObject, native_types: set[str]) -> JSONObject:
    canonical = _object(row.get("canonical_variables"), "static profile variables")
    state = canonical.get("state")
    if state == "unknown":
        return {"state": "unknown"}
    if state != "known":
        raise CatalogError("invalid canonical parameter availability")
    fields = _index(canonical.get("value"), "name", "canonical parameter")
    result: list[JSONValue] = []
    for name in sorted(fields, key=utf16_key):
        field = fields[name]
        native_type = _text(field.get("native_type"), "canonical parameter type")
        if native_type not in native_types:
            raise CatalogError(f"unreviewed native parameter type {native_type}")
        base = _object(field.get("base_value"), "canonical parameter value")
        availability = base.get("state")
        if availability not in ("known", "unknown"):
            raise CatalogError("invalid canonical parameter declaration")
        entry: JSONObject = {
            "producer": "sts2.dynamic_vars",
            "native_name": name,
            "native_type": native_type,
            "binding_kind": "canonical",
        }
        if availability == "known":
            entry["value"] = {
                "state": "known",
                "value": {"kind": "decimal", "value": _text(base.get("value"), "canonical exact decimal value")},
            }
        else:
            entry["value"] = {"state": "unknown"}
        result.append(entry)
    return {"state": "known", "value": result}


def build_definition_catalog(native_profiles: list[JSONValue], sources: CatalogSources) -> DefinitionCatalog:
    """Build the minimal entity and canonical card parameter catalog for vocabulary construction."""
    labels_raw = _json(sources.categories, "category catalog")
    if (
        labels_raw.get("schema") != "autospire-catalog-v1"
        or labels_raw.get("type") != "catalog"
        or labels_raw.get("game_build") != GAME_BUILD
    ):
        raise CatalogError("category catalog build or schema")
    ids = _strings(labels_raw.get("model_ids"), "registered model")
    if not ids:
        raise CatalogError("empty model registry")
    categories = {
        name: _strings(value, f"category member {name}")
        for name, value in _object(labels_raw.get("categories"), "categories").items()
    }
    native_types = _native_parameter_types(sources.parameter_sources)
    vocabulary, labels = _reviewed_labels(sources.mechanism_tags, ids)

    profiles = _index(native_profiles, "model_id", "native static profile")
    _require_same(ids, set(profiles), "native static catalog")
    definitions: list[JSONValue] = []
    cards: dict[str, JSONValue] = {}
    for identity in sorted(ids, key=utf16_key):
        profile = profiles[identity]
        kind = _text(profile.get("kind"), "native static kind")
        if not identity.startswith(kind + ".") or identity == kind + ".":
            raise CatalogError("invalid canonical definition")
        if kind == "CARD":
            cards[identity] = _canonical_card_parameters(profile, native_types)
        tags = labels.get(identity)
        accepted_tags: JSONObject = (
            {"state": "unknown"} if tags is None
            else {"state": "known", "value": list[JSONValue](sorted(tags, key=utf16_key))}
        )
        definitions.append({"id": identity, "accepted_tags": accepted_tags})
    if not cards:
        raise CatalogError("canonical card catalog is empty")
    category_rows: list[JSONValue] = [
        {"field": name, "values": list[JSONValue](sorted(categories[name], key=utf16_key))}
        for name in sorted(categories, key=utf16_key)
    ]
    record: JSONObject = {
        "game_build": GAME_BUILD,
        "definitions": definitions,
        "categories": category_rows,
        "accepted_tag_vocabulary": list[JSONValue](vocabulary),
    }
    return DefinitionCatalog(record, cards)
