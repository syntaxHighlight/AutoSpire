"""Project current native v5 publications into the public scene schema."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from enum import Enum, auto
from hashlib import sha256
from math import isfinite
from typing import TYPE_CHECKING

from autospire.engine.card_parameters import (
    CardParameter,
    ObservationProjectionError,
    exact_decimal,
    public_parameter,
    read_card_columns,
)

from .identity import canonical_json, content_id
from .json_types import JSONObject, JSONValue
from .structural_diff import utf16_key
from .typed_publication import MAP_ANCIENT_ICONS

if TYPE_CHECKING:
    from .actions import BoundActions
    from .mlx_model.inputs import SceneRecords
    from .publication import Publication
    from .typed_publication import (
        CrystalColumns,
        EntityProjector,
        ProjectedEntityColumns,
        TypedDecision,
    )


class _Missing(Enum):
    value = auto()


MISSING = _Missing.value
type Field = JSONValue | _Missing

MODEL_OBSERVATION_SCHEMA = "scene-action-model-v1"
_DISPLAYS = {"content", "description_key", "display_text", "face", "instruction", "title"}
_NO_CANONICAL_PARAMETERS: Mapping[str, JSONValue] = {}


def absent() -> JSONObject:
    return {"state": "not_provided"}


def unknown() -> JSONObject:
    return {"state": "unknown"}


def inapplicable() -> JSONObject:
    return {"state": "not_applicable"}


def known(value: JSONValue) -> JSONObject:
    return {"state": "known", "value": value}


def _inline(value: JSONValue) -> JSONObject:
    return {"kind": "inline", "value": value}


def at(value: Field | Mapping[str, JSONValue], first: str, *keys: str) -> Field:
    if isinstance(value, dict):
        field: Field = value.get(first, MISSING)
    elif isinstance(value, Mapping):
        field = value.get(first, MISSING)
    else:
        return MISSING
    for key in keys:
        if not isinstance(field, dict):
            return MISSING
        field = field.get(key, MISSING)
    return field


def _coalesce(*values: Field) -> Field:
    return next((value for value in values if value is not MISSING and value is not None), MISSING)


def _when_present(value: Field, other: Field) -> Field:
    return other if value is MISSING else value


def json_object(value: Field, subject: str) -> JSONObject:
    if not isinstance(value, dict):
        raise ObservationProjectionError(f"invalid {subject}")
    return value


def _object(value: Field) -> JSONObject:
    return value if isinstance(value, dict) else {}


def _array(value: Field) -> list[JSONValue]:
    return value if isinstance(value, list) else []


def object_rows(value: Field, subject: str) -> list[JSONObject]:
    if not isinstance(value, list):
        raise ObservationProjectionError(f"invalid {subject}")
    return [json_object(row, subject) for row in value]


def _object_rows(value: Field, subject: str) -> list[JSONObject]:
    return [] if value is MISSING or value is None else object_rows(value, subject)


def integer(value: Field) -> int | None:
    if type(value) is int:
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return None


def _string(value: Field) -> str:
    return value if isinstance(value, str) else ""


def required_string(value: Field, subject: str) -> str:
    if not isinstance(value, str) or not value:
        raise ObservationProjectionError(f"missing or invalid {subject}")
    return value


def _string_field(value: Field) -> JSONObject:
    if value is MISSING:
        return absent()
    return unknown() if value is None else known(required_string(value, "nonempty string"))


def _int_field(value: Field, null_state: str = "unknown") -> JSONObject:
    if value is MISSING:
        return absent()
    if value is None:
        return {"state": null_state}
    result = integer(value)
    if result is None or not -(2**31) <= result < 2**31:
        raise ObservationProjectionError("expected an Int32")
    return known(result)


def _bool_field(value: Field) -> JSONObject:
    if value is MISSING:
        return absent()
    if value is None:
        return unknown()
    if not isinstance(value, bool):
        raise ObservationProjectionError("expected a boolean")
    return known(value)


def _entries(value: Field, transform: Callable[[JSONObject], JSONValue], subject: str = "public rows") -> JSONObject:
    return known([transform(row) for row in object_rows(value, subject)]) if isinstance(value, list) else absent()


def _references(rows: Sequence[JSONObject], field: str = "ref") -> dict[str, JSONObject]:
    indexed: dict[str, JSONObject] = {}
    for row in rows:
        key = required_string(at(row, field), field)
        if key in indexed:
            raise ObservationProjectionError(f"duplicate {field}")
        indexed[key] = row
    return indexed


def _indexed[Row: Mapping[str, JSONValue]](rows: Iterable[Row]) -> dict[int, Row]:
    indexed: dict[int, Row] = {}
    for row in rows:
        key = integer(at(row, "index"))
        if key is None or key < 0 or key in indexed:
            raise ObservationProjectionError("missing or duplicate index")
        indexed[key] = row
    return indexed


def _display(index: dict[int, JSONObject], row: Mapping[str, JSONValue]) -> JSONObject | None:
    key = integer(at(row, "index"))
    return index.get(key) if key is not None else None


def parameter(row: JSONObject, scope: str) -> JSONObject:
    producer = required_string(at(row, "namespace"), "parameter namespace")
    name = required_string(at(row, "field_key"), "parameter field")
    native_type = required_string(at(row, "native_type"), "parameter type")
    availability = _string(at(row, "availability"))
    metadata_kind = at(row, "metadata", "value_kind")
    kind = "audit_text" if metadata_kind == "text" else "boolean" if metadata_kind == "boolean" else "number"
    raw = at(row, "metadata", "text_value") if kind == "audit_text" else at(row, "value")
    return public_parameter(producer, name, native_type, scope, availability, kind, raw)


def _parameter_set(
    rows: Sequence[JSONObject], scope: str, target: Field = MISSING, kind: str | None = None,
) -> JSONObject:
    return _sorted_parameters(parameter(row, scope) for row in rows if
                              row.get("scope") == scope and _coalesce(at(row, "target_ref")) == target
                              and (kind is None or row.get("preview_kind") == kind))


def _sorted_parameters(items: Iterable[JSONObject]) -> JSONObject:
    values: dict[bytes, JSONObject] = {}
    for item in items:
        key = canonical_json([item[name] for name in ("producer", "native_name", "native_type", "binding_kind")])
        if key in values:
            raise ObservationProjectionError("duplicate public parameter")
        values[key] = item
    return known([values[key] for key in sorted(values, key=lambda key: utf16_key(key.decode()))]) if values else absent()


def _parameters(value: Field, owner: str | None, complete_base: bool = False) -> JSONObject:
    rows = _object_rows(value, "public parameter rows")
    if owner is not None and any(row.get("source_ref") != owner for row in rows):
        raise ObservationProjectionError("public parameter references a different owner")
    base = _parameter_set(rows, "instance_base")
    return {
        "instance_base": known([]) if complete_base and isinstance(value, list) and base == absent() else base,
        "instance": _parameter_set(rows, "instance"),
    }


_MARKUP = re.compile(r"\[(/?)([a-z][a-z0-9_-]*)(?:=[^\]]*)?\]", re.IGNORECASE | re.ASCII)
_EMPHASIS = {
    "gold": "highlight", "blue": "highlight", "purple": "highlight", "green": "positive",
    "red": "negative", "gray": "disabled", "grey": "disabled",
}


def public_text(value: Field) -> JSONObject:
    if not isinstance(value, str) or re.search(r"\{[^}]+\}", value):
        return absent()
    runs: list[JSONObject] = []
    tags: list[str] = []

    def append(text: str) -> None:
        if not text:
            return
        style = next((_EMPHASIS[tag] for tag in reversed(tags) if tag in _EMPHASIS), "plain")
        if runs and runs[-1]["kind"] == "text" and runs[-1]["emphasis"] == style:
            runs[-1]["text"] = _string(runs[-1]["text"]) + text
        else:
            runs.append({"kind": "text", "text": text, "emphasis": style})

    cursor = 0
    for marker in _MARKUP.finditer(value):
        if marker.start() < cursor:
            continue
        append(value[cursor:marker.start()])
        closing, name = marker.groups()
        tag = name.lower()
        cursor = marker.end()
        end = value.find(f"[/{name}]", cursor)
        if closing and tag in tags:
            tags.pop(len(tags) - 1 - tags[::-1].index(tag))
        elif not closing and end >= 0:
            if tag in ("img", "icon"):
                if icon := value[cursor:end]:
                    runs.append({"kind": "icon", "icon": icon, "label": absent()})
                cursor = end + len(name) + 3
            else:
                tags.append(tag)
        else:
            append(marker[0])
    append(value[cursor:])
    return known([*runs])


def _face(title: Field, description: Field = MISSING, notes: JSONObject | None = None) -> JSONObject:
    cells: JSONObject = {
        "title": public_text(title), "description": public_text(description),
        "notes": notes if notes is not None else absent(),
    }
    return absent() if all(item == absent() for item in cells.values()) else known(_inline(cells))


def _project(value: JSONValue) -> Field:
    if isinstance(value, list):
        result: list[JSONValue] | None = None
        for index, row in enumerate(value):
            cleaned = _project(row)
            if cleaned is not row and result is None:
                result = value[:index]
            if result is not None and cleaned is not MISSING:
                result.append(cleaned)
        return value if result is None else result
    if not isinstance(value, dict):
        return value
    if value.get("kind") == "text" or value.get("value_kind") == "audit_text":
        return MISSING
    copy: JSONObject | None = None
    for key, row in value.items():
        cleaned = MISSING if key in _DISPLAYS or (
            key == "before" and isinstance(row, dict) and row.keys() == {"face"}
        ) else _project(row)
        if cleaned is row:
            continue
        if copy is None:
            copy = value.copy()
        if cleaned is MISSING:
            del copy[key]
        else:
            copy[key] = cleaned
    projected = value if copy is None else copy
    original_value = value.get("value")
    if isinstance(original_value, list) and original_value and projected.get("value") == [] and value.get("state") == "known":
        return absent()
    tips = projected.get("tips")
    if isinstance(tips, dict) and tips.get("state") == "known" and tips.get("value") == []:
        return {**projected, "tips": absent()}
    return projected


def project_structured(source: JSONValue) -> JSONValue | None:
    result = _project(source)
    return None if result is MISSING else result


def project_disclosures(source: Sequence[JSONValue]) -> list[JSONValue]:
    result: list[JSONValue] = []
    for disclosure in source:
        kind = at(disclosure, "kind")
        if kind == "dialogue" and not isinstance(at(disclosure, "source"), str):
            continue
        if kind == "notice" and at(disclosure, "event_page") is MISSING:
            continue
        projected = _project(disclosure)
        if projected is not MISSING:
            result.append(projected)
    return result


def _keep_inspection(value: JSONValue) -> bool:
    match at(value, "kind"):
        case "detail":
            return at(value, "shop_relic") is not MISSING
        case "tooltip":
            return bool(_array(at(value, "tips")))
        case "help" | "notice" | "confirmation" | "availability":
            return False
        case _:
            return True


def project_model_observation(observation: JSONObject) -> JSONObject:
    projected = _project(observation)
    if not isinstance(projected, dict):
        return observation
    wrapper = _object(at(projected, "inspections"))
    inspections = _model_inspections(wrapper)
    return projected if inspections is wrapper else {**projected, "inspections": inspections}


def _model_inspections(wrapper: JSONObject) -> JSONObject:
    rows = wrapper.get("value")
    if not isinstance(rows, list):
        return wrapper
    inspected = [row for row in rows if _keep_inspection(row)]
    if inspected and len(inspected) == len(rows) and wrapper.keys() == {"state", "value"} and wrapper["state"] == "known":
        return wrapper
    return known(inspected) if inspected else absent()


def validate_model_observation(observation: JSONObject) -> None:
    if project_model_observation(observation) is not observation:
        raise ObservationProjectionError("observation contains presentation data")


def _card_group_key(description: JSONObject, views: JSONObject) -> bytes:
    def rewrite(value: JSONValue) -> JSONValue:
        if isinstance(value, list):
            return [rewrite(row) for row in value]
        if not isinstance(value, dict):
            return value
        output: JSONObject = {}
        for key, row in value.items():
            if key == "face" and at(row, "state") == "known":
                raw = at(row, "value", "value")
                if raw is MISSING:
                    raise ObservationProjectionError("invalid inline card face")
                output[key] = known({"kind": "reference", "id": content_id("public_face", rewrite(raw))})
            else:
                output[key] = rewrite(row)
        return output

    return canonical_json(rewrite({"description": description, "views": views}))


def _model_card_group_key(description: JSONObject, views: JSONObject) -> bytes:
    # Projected cards have fixed ASCII field names, integer amounts, and exact
    # decimals stored as strings. Compact sorted UTF-8 JSON therefore matches
    # the canonical key byte for byte, preserving both grouping and group order.
    return json.dumps(
        {"description": description, "views": views},
        ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode()


def _model_card_group_identity(key: bytes, zone_suffix: bytes) -> bytes:
    # Zone sorts after the two existing canonical keys. Hash without rebuilding the full record.
    digest = sha256(memoryview(key)[:-1])
    digest.update(zone_suffix)
    return digest.digest()


_PILE_ZONES = ("draw", "discard", "exhaust")
_RARITY = ("None", "Basic", "Common", "Uncommon", "Rare", "Ancient", "Event", "Token", "Status", "Curse", "Quest")
_KEYWORDS = {"Exhaust", "Ethereal", "Innate", "Unplayable", "Retain", "Sly", "Eternal"}
_PARAMETER_ORDER = ("producer", "native_name", "native_type", "binding_kind")


def _check_display(display: JSONObject | None, row: Mapping[str, JSONValue]) -> None:
    identity = display.get("id") if display is not None else None
    if identity is not None and identity != row.get("kind", MISSING):
        raise ObservationProjectionError("card display identity does not match its row")


def _card_cost(row: Mapping[str, JSONValue], prefix: str = "") -> JSONObject:
    kind = row.get(prefix + "cost_kind", MISSING)
    if prefix and kind == "not_applicable":
        return {"kind": inapplicable(), "amount": inapplicable()}
    amount = unknown() if kind == "x" and row.get("zone") != "hand" else _int_field(
        row.get(prefix + "cost", MISSING), "not_applicable" if kind == "unplayable" else "unknown",
    )
    return {"kind": _string_field(kind), "amount": amount}


def _card_effect(value: Field, display: Field, *, enchantment: bool, model_view: bool) -> JSONObject:
    if value is MISSING:
        return absent()
    if value is None:
        return known(None)
    row = json_object(value, "card effect")
    fields: JSONObject = {
        "definition": _string_field(at(row, "kind")),
        "amount": _int_field(at(row, "amount"), "not_applicable"),
    }
    if not model_view:
        fields["title"] = public_text(display)
    if enchantment:
        state = at(row, "stats_availability")
        if state == "unknown":
            if _array(at(row, "stats")):
                raise ObservationProjectionError("unknown enchantment description includes parameters")
            parameters = unknown()
        elif state == "known":
            stats = object_rows(at(row, "stats"), "enchantment parameters")
            if any(stat.get("scope") != "instance" or stat.get("source_ref") != row.get("ref") for stat in stats):
                raise ObservationProjectionError("enchantment parameters disagree with their public description")
            parameters = _parameter_set(stats, "instance") if stats else known([])
        elif state is MISSING:
            parameters = absent()
        else:
            raise ObservationProjectionError("invalid enchantment description availability")
        fields["status"] = _string_field(at(row, "status"))
        if not model_view:
            fields["description_key"] = _string_field(at(row, "description_key"))
        fields["description_parameters"] = parameters
    return known(fields)


def _card_parameters(row: Mapping[str, JSONValue]) -> tuple[CardParameter, ...]:
    if "parameter_columns_v1" in row:
        parameters = read_card_columns(row["parameter_columns_v1"])
        if row.get("zone") != "hand" and any(stat.scope.endswith("_preview") for stat in parameters):
            raise ObservationProjectionError("card parameter preview outside the public hand")
        return parameters
    owner = row.get("ref")
    result: list[CardParameter] = []
    for stat in _object_rows(at(row, "stats"), "card parameters"):
        if isinstance(owner, str) and stat.get("source_ref") != owner:
            raise ObservationProjectionError("public parameter references a different owner")
        scope = required_string(at(stat, "scope"), "parameter scope")
        target, preview = stat.get("target_ref"), stat.get("preview_kind")
        if target is not None and not isinstance(target, str):
            raise ObservationProjectionError("invalid card parameter target")
        result.append(CardParameter(scope, target, preview if isinstance(preview, str) else None, parameter(stat, scope)))
    return tuple(result)


def _card_facts(
    row: Mapping[str, JSONValue],
    display: JSONObject | None,
    replay_count: Field = MISSING,
    canonical: JSONValue = None, parameters: Sequence[CardParameter] = (), *, model_view: bool = False,
) -> JSONObject:
    base = _sorted_parameters(stat.field for stat in parameters if stat.scope == "instance_base" and stat.target is None)
    complete = "parameter_columns_v1" in row or isinstance(row.get("stats"), list)
    live: JSONObject = {
        "instance_base": known([]) if complete and base == absent() else base,
        "instance": _sorted_parameters(stat.field for stat in parameters if stat.scope == "instance" and stat.target is None),
    }
    if replay_count is not MISSING:
        amount = _int_field(replay_count, "not_applicable")
        number = amount.get("value")
        if isinstance(number, int) and number <= 0:
            raise ObservationProjectionError("invalid public Replay count")
        replay: JSONObject = {
            "producer": "sts2.card_replay", "native_name": "GetEnchantedReplayCount",
            "native_type": "System.Int32", "binding_kind": "none", "scope": "instance",
            "value_kind": "number",
            "value": known({"kind": "integer", "value": number}) if number is not None else amount,
        }
        instance = object_rows(at(live, "instance", "value"), "card instance parameters") if (
            at(live, "instance", "state") == "known"
        ) else []
        instance.append(replay)
        instance.sort(key=lambda item: tuple(utf16_key(_string(item.get(field))) for field in _PARAMETER_ORDER))
        live["instance"] = known([*instance])
    keywords = row.get("keywords")
    fields: JSONObject = {
        "definition": _string_field(row.get("kind", MISSING)), "card_type": _string_field(row.get("card_type", MISSING)),
        "rarity": _string_field(row.get("rarity", MISSING)), "target_type": _string_field(row.get("target_type", MISSING)),
        "cost": _card_cost(row), "star_cost": _card_cost(row, "star_"), "upgrade": _int_field(row.get("upgrade", MISSING)),
        "exhaust_on_next_play": _bool_field(row.get("exhaust_on_next_play", MISSING)),
        "retain_this_turn": _bool_field(row.get("retain_this_turn", MISSING)),
        "sly_this_turn": _bool_field(row.get("sly_this_turn", MISSING)),
        "keywords": known(sorted((required_string(item, "card keyword") for item in keywords), key=utf16_key))
        if isinstance(keywords, list) else absent(),
        "enchantment": _card_effect(row.get("enchantment", MISSING), at(display, "enchantment"),
                                    enchantment=True, model_view=model_view),
        "affliction": _card_effect(row.get("affliction", MISSING), at(display, "affliction"),
                                   enchantment=False, model_view=model_view),
        "parameters": live,
    }
    if not model_view:
        fields["face"] = _face(at(display, "name"), at(display, "description"))
    rows = [stat for stat in parameters if stat.scope == "canonical"]
    if rows:
        seen: set[str] = set()
        expected = {item.get("native_name"): item for item in _object_rows(at(canonical, "value"), "canonical parameters")
                    if isinstance(item.get("native_name"), str)}
        retain = False
        for stat in rows:
            actual = stat.field
            name = required_string(at(actual, "native_name"), "canonical card field")
            if name in seen or stat.target is not None or actual["producer"] != "sts2.dynamic_vars":
                raise ObservationProjectionError("invalid canonical card parameter binding")
            seen.add(name)
            declared = expected.get(name)
            if declared is None:
                retain = True
                continue
            comparable = at(actual, "value", "state") == at(declared, "value", "state") == "known"
            if comparable and (actual["native_type"], actual["value"]) != (declared["native_type"], declared["value"]):
                raise ObservationProjectionError(f"canonical card parameter disagrees with the bound definition {name}")
            if actual["native_type"] != declared["native_type"] or at(actual, "value", "state") != at(declared, "value", "state"):
                retain = True
        if retain:
            fields["canonical_parameters"] = _sorted_parameters(stat.field for stat in rows)
    return fields


def _keywords(value: Field, *, allow_absent: bool = True) -> set[str]:
    if value is MISSING and allow_absent:
        return set()
    if not isinstance(value, list) or any(not isinstance(word, str) or word not in _KEYWORDS for word in value):
        raise ObservationProjectionError("invalid upgrade preview keywords")
    words = {required_string(word, "card keyword") for word in value}
    if len(words) != len(value):
        raise ObservationProjectionError("invalid upgrade preview keywords")
    return words


def _card_views(
    row: Mapping[str, JSONValue], description: JSONObject, display: JSONObject | None, parameters: Sequence[CardParameter],
    *, model_view: bool,
) -> JSONObject:
    native = _coalesce(at(row, "after_upgrade"))
    preview = _coalesce(native, at(display, "after_upgrade"))
    if preview is MISSING:
        return known([]) if at(display, "after_upgrade") is None else absent()
    upgraded = json_object(preview, "upgrade preview")
    added = _keywords(_coalesce(at(upgraded, "added_keywords")))
    removed = _keywords(_coalesce(at(upgraded, "removed_keywords")))
    prior = at(description, "keywords", "value")
    delta = (_keywords(prior) - removed) | added if isinstance(prior, list) else None
    full = _keywords(upgraded["keywords"]) if "keywords" in upgraded else None
    if full is not None and delta is not None and ("added_keywords" in upgraded or "removed_keywords" in upgraded) and full != delta:
        raise ObservationProjectionError("upgrade keyword list and changes disagree")
    keywords = full if full is not None else delta
    fields = json_object(_coalesce(at(upgraded, "stats"), {}), "upgrade stats")
    overrides = json_object(_coalesce(at(upgraded, "exact_stats"), {}), "upgrade exact stats")
    exact = upgraded.get("stats_encoding") == "decimal_number_with_overrides_v1"
    if not exact and ("stats_encoding" in upgraded or "exact_stats" in upgraded):
        raise ObservationProjectionError("invalid upgrade preview encoding")
    for key, raw in overrides.items():
        number = fields.get(key)
        if type(number) not in (int, float) or float(exact_decimal(raw)) != number:
            raise ObservationProjectionError("upgrade exact parameter disagrees with its compatibility number")
    variables: list[JSONObject] = []
    for stat in parameters:
        field = stat.field
        if stat.scope != "instance_base" or stat.target is not None or field["value_kind"] != "number":
            continue
        name = _string(field["native_name"]).lower()
        if name not in fields:
            continue
        number = fields[name]
        if not isinstance(number, (int, float)) or isinstance(number, bool) or not isfinite(number):
            raise ObservationProjectionError("invalid upgrade preview parameter")
        if not exact:
            variables.append({**field, "value": unknown()})
            continue
        if name in overrides:
            value = overrides[name]
        else:
            safe_integer = integer(number) is not None and abs(number) <= 9_007_199_254_740_991
            scaled_fraction = abs(number) <= 1_000_000_000 and int(number * 16) == number * 16
            if not (safe_integer or scaled_fraction):
                raise ObservationProjectionError("missing exact upgrade parameter override")
            value = canonical_json(number).decode()
        variables.append(public_parameter(_string(field["producer"]), _string(field["native_name"]),
                                          _string(field["native_type"]), stat.scope, "known", "number", value))
    previous = integer(at(description, "upgrade", "value"))
    result: JSONObject = {
        **description,
        "cost": {"kind": _string_field(at(upgraded, "cost_kind")), "amount": _int_field(at(upgraded, "cost"),
                 "not_applicable" if upgraded.get("cost_kind") == "unplayable" else "unknown")},
        "star_cost": ({"kind": inapplicable(), "amount": inapplicable()}
                      if upgraded.get("star_cost_kind") == "not_applicable"
                      else {"kind": _string_field(at(upgraded, "star_cost_kind")), "amount": _int_field(at(upgraded, "star_cost"))}),
        "upgrade": known(previous + 1) if previous is not None else absent(),
        "keywords": known(sorted(keywords, key=utf16_key)) if keywords is not None else absent(),
        "parameters": {"instance_base": _sorted_parameters(variables), "instance": absent()},
        "enchantment": absent(), "affliction": absent(),
    }
    if not model_view:
        result["face"] = _face(at(display, "name"), at(upgraded, "description"))
    return known([{
        "variant": "upgrade", "certainty": "canonical_preview" if native is MISSING else "exact_preview",
        "card": result, "tips": absent(),
    }])


def _creature_ref(reference: str) -> JSONObject:
    return {"kind": "player"} if reference == "player" else {"kind": "creature", "key": reference}


def _highlights(row: Mapping[str, JSONValue], pets: set[str]) -> JSONObject:
    if row.get("zone") != "hand":
        return inapplicable()
    if "target_highlights" not in row:
        return absent()
    values = row["target_highlights"]
    if not isinstance(values, list):
        raise ObservationProjectionError("invalid card target highlights")
    targets = [required_string(item, "target highlight reference") for item in values]
    if len(set(targets)) != len(targets) or set(targets) - {"player"} - pets:
        raise ObservationProjectionError("card highlight references a duplicate or nonpublic creature")
    return known([_creature_ref(target) for target in targets])


def _card_previews(
    row: Mapping[str, JSONValue], display: JSONObject | None, enemies: dict[int, str], pets: set[str],
    parameters: Sequence[CardParameter],
) -> JSONObject:
    if row.get("zone") != "hand":
        return inapplicable()
    summaries: dict[str, JSONObject] = {}
    rows = _coalesce(at(row, "damage_by_target"), at(display, "damage_by_target"))
    for summary in _object_rows(rows, "public attack summaries"):
        index = integer(at(summary, "target_index"))
        target = enemies.get(index) if index is not None else None
        if not isinstance(target, str) or ("target_ref" in summary and summary["target_ref"] not in (None, target)) or target in summaries:
            raise ObservationProjectionError("attack summary target does not match a public enemy")
        summaries[target] = known({
            "per_hit": _int_field(at(summary, "damage")),
            "hits": _int_field(_when_present(_coalesce(at(summary, "repeat")), at(summary, "hits"))),
            "total_damage": _int_field(at(summary, "total_damage")),
        })
    creatures = set(enemies.values()) | pets | {"player"}
    groups: dict[tuple[str, str | None, str], list[JSONObject]] = {}
    for stat in parameters:
        if stat.scope not in ("untargeted_preview", "targeted_preview"):
            continue
        if stat.preview not in ("normal", "multi_creature_targeting"):
            raise ObservationProjectionError("invalid public preview kind")
        groups.setdefault((stat.scope, stat.target, stat.preview), []).append(stat.field)
    previews: list[JSONValue] = []
    for (scope, target, kind), group in groups.items():
        fields: JSONObject = {"kind": kind, "scope": scope, "face": absent()}
        if scope == "untargeted_preview":
            if target is not None:
                raise ObservationProjectionError("untargeted preview has a target")
        else:
            if target is None or target not in creatures:
                if "parameter_columns_v1" in row:
                    raise ObservationProjectionError("card parameter target is not a public creature")
                continue
            fields["target"] = _creature_ref(target)
            fields["attack_summary"] = summaries.pop(target, absent()) if kind == "multi_creature_targeting" else absent()
        fields["parameters"] = _sorted_parameters(group)
        previews.append(fields)
    previews.extend({
        "kind": "multi_creature_targeting", "scope": "targeted_preview", "target": _creature_ref(target),
        "face": absent(), "parameters": absent(), "attack_summary": summary,
    } for target, summary in summaries.items())
    return known(previews) if previews else absent()


def _inline_card(
    row: Mapping[str, JSONValue], display: JSONObject | None, canonical: JSONValue, parameters: Sequence[CardParameter],
    *, show_replay: bool = False, enemies: dict[int, str] | None = None, pets: set[str] | None = None,
    model_view: bool,
) -> JSONObject:
    reference = required_string(row.get("ref", MISSING), "card reference")
    zone = required_string(row.get("zone", MISSING), "card zone")
    facts = _card_facts(row, display, row.get("replay_count", MISSING) if show_replay else MISSING, canonical, parameters,
                        model_view=model_view)
    description: JSONObject = {
        **facts,
        "can_play": _bool_field(row.get("can_play", MISSING)) if zone == "hand" else inapplicable(),
        "position": _int_field(row.get("index", MISSING)) if zone == "hand" else inapplicable(),
        "target_highlights": _highlights(row, pets or set()),
        "previews": _card_previews(row, display, enemies or {}, pets or set(), parameters),
        "views": _card_views(row, facts, display, parameters, model_view=model_view),
    }
    return {"key": reference, "zone": zone, "description": description}


@dataclass(slots=True)
class _Group:
    description: JSONObject
    views: JSONObject
    count: int = 0


@dataclass(frozen=True, slots=True)
class ModelDeckProjection:
    """Share a rollout's model deck and its per-instance bindings."""

    key: tuple[bytes, int, bool] | None
    canonical_parameters: Mapping[str, JSONValue]
    deck: JSONObject
    members: dict[str, JSONObject]
    upgrades: dict[str, JSONObject]
    group_identities: tuple[bytes, ...]


def _deck_display_nulls(display: list[JSONValue] | None, count: int) -> int | None:
    # With a full positional display, model views use authoritative upgrade
    # facts and only distinguish an explicitly empty display upgrade.
    if display is None or len(display) != count:
        return None
    nulls = 0
    for index, face in enumerate(display):
        if not isinstance(face, dict) or face.get("id") is not None or face.get("after_upgrade") is not None:
            return None
        if "after_upgrade" in face:
            nulls |= 1 << index
    return nulls


class _Cards:
    def __init__(
        self, source: _Observation, model_view: bool, typed_parameters: dict[str, tuple[CardParameter, ...]] | None,
        *, index_scene: bool, deck_columns_id: bytes | None = None, previous_model_deck: ModelDeckProjection | None = None,
    ) -> None:
        self.source = source
        self.model_view = model_view
        self.index_scene = index_scene
        self.raw_rows: dict[str, Mapping[str, JSONValue]]
        if source.model_columns is not None:
            if not source.model_columns.has_row_collection("cards"):
                raise ObservationProjectionError("invalid card publication")
            columns = True
            self.raw_rows = {row.ref: row for row in source.model_columns.model_card_rows()}
        else:
            raw = object_rows(at(source.wire, "cards"), "card publication")
            columns = "card_parameter_format" in source.wire
            if columns and source.wire["card_parameter_format"] != "columns_v1":
                raise ObservationProjectionError("unknown card parameter format")
            if any(("parameter_columns_v1" in row) != columns or columns and "stats" in row for row in raw):
                raise ObservationProjectionError("card parameter fields disagree with the published format")
            self.raw_rows = _references(raw)
        self._parameters = typed_parameters if typed_parameters is not None else {
            ref: _card_parameters(row) for ref, row in self.raw_rows.items()
        }
        self.resolved: list[JSONValue] = []
        self._seen: set[str] = set()
        self._deck_members: dict[str, JSONObject] = {}
        self._members: dict[str, JSONObject] = {}
        self._inline_cards: dict[str, JSONObject] = {}
        self._upgrades: dict[str, JSONObject] = {}
        self.group_identities: dict[str, tuple[bytes, ...]] = {}
        inspection = at(source.wire, "combat_pile_inspection")
        if inspection is not MISSING and (not source.active_combat or inspection not in ("available", "blocked", "unknown")):
            raise ObservationProjectionError("invalid combat pile inspection availability")
        can_inspect = inspection == "available"
        zones: dict[str, list[Mapping[str, JSONValue]]] = {}
        for row in self.raw_rows.values():
            zone = required_string(row.get("zone", MISSING), "card zone")
            if zone not in ("deck", "hand", "play", "offer", *_PILE_ZONES):
                raise ObservationProjectionError("unknown card zone")
            if zone in _PILE_ZONES:
                if not source.active_combat:
                    raise ObservationProjectionError("combat cards outside a published combat")
                if not can_inspect:
                    if columns:
                        raise ObservationProjectionError("hidden combat pile in compact card publication")
                    continue
            if zone == "draw" and _coalesce(row.get("index", MISSING), row.get("can_play", MISSING)) is not MISSING:
                raise ObservationProjectionError("draw pile exposes private placement or playability")
            zones.setdefault(zone, []).append(row)
        deck = zones.get("deck", [])
        deck_size = source.player.get("deck_size")
        if deck_size is not None and integer(deck_size) != len(deck):
            raise ObservationProjectionError("published deck size disagrees with its instances")
        deck_display = source.player.get("deck")
        self.deck, self.model_deck = self._project_deck(
            deck, deck_display if isinstance(deck_display, list) else None, deck_columns_id, previous_model_deck,
        )
        display_hand = _indexed(_object_rows(at(source.frame, "hand"), "displayed hand"))
        enemies = source.enemy_indices()
        pets = {_string(at(row, "ref")) for row in source.public_entity_rows("pets", "pets") if row.get("alive") is True}
        hand: list[JSONValue] = []
        play: list[JSONValue] = []
        for zone, cards in (("hand", hand), ("play", play)):
            for row in zones.get(zone, []):
                shown = _display(display_hand, row) if zone == "hand" else None
                _check_display(shown, row)
                ref = required_string(row.get("ref", MISSING), "inline card reference")
                card = _inline_card(row, shown, self.canonical(row), self._parameters[ref],
                                    show_replay=zone == "hand" and source.phase == "combat_play", enemies=enemies, pets=pets,
                                    model_view=model_view)
                self._inline_cards[ref] = card
                cards.append(card)
        self._displayed_candidates = _indexed(_object_rows(at(source.frame, "cards"), "displayed candidates")) if (
            source.phase in ("card_select", "card_reward")
        ) else {}
        if not source.active_combat:
            if hand or play:
                raise ObservationProjectionError("combat cards outside a published combat")
            self.combat: JSONObject | None = None
            return
        self.combat = {
            "hand": known(hand), "play": known(play),
            "pile_inspection": unknown() if inspection == "unknown" else _string_field(inspection),
        }
        counts: JSONObject = {}
        for zone in _PILE_ZONES:
            pile = zones.get(zone, [])
            count = _int_field(MISSING if zone == "exhaust" else at(source.frame, zone + "_pile_count"))
            reported = integer(at(count, "value"))
            if reported is not None and (reported < 0 or (can_inspect and reported != len(pile))):
                raise ObservationProjectionError("invalid or inconsistent combat pile count")
            counts[zone] = known(len(pile)) if can_inspect else count
            self.combat[zone] = known(self._collection(zone, pile)) if can_inspect else (
                unknown() if inspection == "blocked" else absent()
            )
        self.combat["pile_counts"] = counts

    def canonical(self, row: Mapping[str, JSONValue]) -> JSONValue:
        return self.source.canonical_parameters.get(_string(row.get("kind", MISSING)))

    def _project_deck(
        self, rows: Sequence[Mapping[str, JSONValue]], display: list[JSONValue] | None, columns_id: bytes | None,
        previous: ModelDeckProjection | None,
    ) -> tuple[JSONObject, ModelDeckProjection | None]:
        parameters = self.source.canonical_parameters
        key = None
        if self.model_view and columns_id is not None and (nulls := _deck_display_nulls(display, len(rows))) is not None:
            key = (columns_id, nulls, self.source.phase == "rest_site")
            # The rollout borrows its verified catalog's stable parameter mapping.
            if previous is not None and previous.key == key and previous.canonical_parameters is parameters:
                self._deck_members = previous.members
                self._upgrades = previous.upgrades
                self.group_identities["deck"] = previous.group_identities
                return previous.deck, previous
        deck = known(_inline(self._collection("deck", rows, display)))
        if not self.model_view:
            return deck, None
        if previous is not None and deck == previous.deck:
            deck = previous.deck
        return deck, ModelDeckProjection(
            key, parameters, deck, self._deck_members, self._upgrades, self.group_identities.get("deck", ()),
        )

    def _collection(self, zone: str, rows: Sequence[Mapping[str, JSONValue]], display: list[JSONValue] | None = None) -> JSONObject:
        groups: dict[bytes, _Group] = {}
        members: list[tuple[str, bytes]] = []
        for index, row in enumerate(rows):
            shown = _object(display[index]) if display is not None and index < len(display) else None
            _check_display(shown, row)
            ref = required_string(at(row, "ref"), "collection member")
            parameters = self._parameters[ref]
            replay = at(row, "replay_count") if zone in _PILE_ZONES else MISSING
            facts = _card_facts(row, shown, replay, self.canonical(row), parameters, model_view=self.model_view)
            views = _card_views(row, facts, shown, parameters, model_view=self.model_view)
            if self.model_view:
                facts = json_object(_project(facts), "model card facts")
                views = json_object(_project(views), "model card views")
                group_key = _model_card_group_key(facts, views)
            else:
                group_key = _card_group_key(facts, views)
            if group_key not in groups:
                groups[group_key] = _Group(facts, views)
            groups[group_key].count += 1
            members.append((ref, group_key))
            if self.source.phase == "rest_site" and zone == "deck":
                for row_view in _array(at(views, "value")):
                    if at(row_view, "variant") == "upgrade" and at(row_view, "certainty") == "exact_preview":
                        card = at(row_view, "card")
                        if card is not MISSING:
                            self._upgrades[ref] = {"card": ref, "description": card}
                        break
        order = sorted(groups)
        if self.source.model_columns is not None and (zone == "deck" or self.index_scene):
            suffix = f',"zone":"{zone}"}}'.encode()
            self.group_identities[zone] = tuple(_model_card_group_identity(key, suffix) for key in order)
        ordered = [groups[key] for key in order]
        indices = {key: index for index, key in enumerate(order)}
        real_display = (display is not None and len(display) == len(rows)) if zone == "deck" else zone in ("discard", "exhaust")
        sequence = inapplicable() if zone == "deck" else unknown() if zone == "draw" else absent()
        members_by_ref = self._deck_members if zone == "deck" else self._members
        display_order: list[JSONValue] = []
        for position, (ref, key) in enumerate(members):
            group = indices[key]
            display_order.append(group)
            members_by_ref.setdefault(ref, {
                "key": ref, "zone": zone, "group": group,
                "display_position": known(position) if real_display else absent(), "sequence_position": sequence,
            })
        return {
            "groups": [{"description": group.description, "views": group.views, "count": group.count} for group in ordered],
            "display_order": self._draw_order(ordered) if zone == "draw" else known(display_order) if real_display else absent(),
            "sequence": sequence,
        }

    @staticmethod
    def _draw_order(groups: list[_Group]) -> JSONObject:
        rows: list[tuple[int, bytes, int, int]] = []
        seen: set[tuple[int, bytes]] = set()
        for index, group in enumerate(groups):
            rarity = at(group.description, "rarity", "value")
            definition = at(group.description, "definition", "value")
            if rarity not in _RARITY or not isinstance(definition, str) or not definition.startswith("CARD."):
                return absent()
            key = (_RARITY.index(str(rarity)), utf16_key(definition))
            if key in seen:
                return absent()
            seen.add(key)
            rows.append((*key, index, group.count))
        return known([index for _, _, index, count in sorted(rows) for _ in range(count)])

    def use(self, ref: str, display: JSONObject | None = None) -> JSONObject:
        if member := self._deck_members.get(ref) or self._members.get(ref):
            if ref not in self._seen:
                self._seen.add(ref)
                self.resolved.append(member)
        elif ref not in self._inline_cards:
            row = self.raw_rows.get(ref)
            if row is None or row.get("zone") != "offer":
                raise ObservationProjectionError("unpublished card candidate")
            return {"kind": "inline", "card": _inline_card(
                row, display, self.canonical(row), self._parameters[ref], model_view=self.model_view,
            )}
        return {"kind": "reference", "key": ref}

    def prompt_card(self, ref: str, index: int | None) -> JSONObject:
        shown = self._displayed_candidates.get(index) if index is not None else None
        known_row = self.raw_rows.get(ref)
        if known_row is None:
            raise ObservationProjectionError("unknown prompt card candidate")
        _check_display(shown, known_row)
        return self.use(ref, shown)

    def deck_arguments(self, candidates: Sequence[JSONValue], *, show_previews: bool) -> JSONObject:
        previews: list[JSONValue] = []
        for key in candidates:
            ref = required_string(key, "deck argument reference")
            if ref not in self._deck_members:
                raise ObservationProjectionError("card argument candidate is outside the permanent deck")
            self.use(ref)
            if show_previews and ref in self._upgrades:
                previews.append(self._upgrades[ref])
        return (known(previews) if previews else absent()) if show_previews else inapplicable()


def _inventory_parameters(row: Mapping[str, JSONValue], include_parameters: bool) -> JSONObject:
    if not include_parameters:
        return _empty_parameters()
    ref = required_string(at(row, "ref"), "inventory reference")
    stats = object_rows(at(row, "stats"), "held inventory parameters")
    if any(stat.get("source_ref") != ref or stat.get("scope") != "instance_base" or (
        stat.get("namespace") != "sts2.dynamic_vars" or stat.get("target_ref") is not None
    ) for stat in stats):
        raise ObservationProjectionError("invalid native held inventory parameters")
    return {"instance_base": _parameter_set(stats, "instance_base") if stats else known([]), "instance": absent()}


def _relic(row: Mapping[str, JSONValue], include_parameters: bool) -> JSONObject:
    wax, melted = at(row, "wax"), at(row, "melted")
    if not (wax is melted is MISSING or isinstance(wax, bool) and isinstance(melted, bool)):
        raise ObservationProjectionError("invalid native relic appearance")
    return {"definition": _string_field(at(row, "kind")), "status": _string_field(at(row, "status")),
            "counter": _int_field(at(row, "counter"), "not_applicable"), "stack_count": absent(),
            "wax": _bool_field(wax), "melted": _bool_field(melted),
            "parameters": _inventory_parameters(row, include_parameters)}


def _potion(row: Mapping[str, JSONValue], include_parameters: bool) -> JSONObject:
    return {
        "key": required_string(at(row, "ref"), "potion reference"), "definition": _string_field(at(row, "kind")),
        "target_type": _string_field(at(row, "target_type")), "usage": _string_field(at(row, "usage")),
        "position": _int_field(at(row, "slot")), "parameters": _inventory_parameters(row, include_parameters),
    }


def _orb(row: Mapping[str, JSONValue], _include_parameters: bool) -> JSONObject:
    return {
        "definition": _string_field(at(row, "kind")),
        **{field: _int_field(at(row, field)) for field in ("position", "passive", "evoke")},
        "numeric_labels": _string_field(at(row, "numeric_labels")),
    }


@dataclass(slots=True)
class _Observation:
    frame: Mapping[str, JSONValue]
    wire: Mapping[str, JSONValue]
    player: JSONObject
    context: JSONObject
    phase: str
    canonical_parameters: Mapping[str, JSONValue]
    crystal: CrystalColumns | None = None
    retained_bodies: Iterable[tuple[str, str, str | None]] | None = None
    model_columns: TypedDecision | None = None
    inventory_columns: dict[str, ProjectedEntityColumns] = dataclass_field(default_factory=dict)

    @property
    def active_combat(self) -> bool:
        if self.model_columns is not None:
            return self.model_columns.has_row_collection("enemies")
        return isinstance(self.wire.get("enemies"), list)

    def enemy_indices(self) -> dict[int, str]:
        if self.model_columns is not None:
            return self.model_columns.combat_enemy_indices() or {}
        return {index: _string(at(row, "ref")) for index, row in
                _indexed(_object_rows(at(self.wire, "enemies"), "enemies")).items()}

    @property
    def recovered(self) -> bool:
        return "recovered_from" in self.frame

    def _lethal(self, row: Mapping[str, JSONValue], hp: Field, max_hp: Field) -> JSONObject:
        if "lethal_cues" not in row:
            return absent()
        cues = row["lethal_cues"]
        amount = integer(hp)
        if self.wire.get("health_bar_cues_source") != "native_health_bar_v1" or row.get("hp_visibility") != "numbers" or (
            row.get("alive") is False or amount is None or amount <= 0 or integer(max_hp) is None
            or not isinstance(cues, list) or len(cues) > 1 or any(cue not in ("poison", "doom") for cue in cues)
        ):
            raise ObservationProjectionError("invalid native health bar warning")
        return absent() if self.recovered else known(cues)

    def _player_health(self) -> JSONObject:
        hp, maximum = at(self.player, "hp"), at(self.player, "max_hp")
        cues = absent()
        if "player_health" in self.wire:
            bar = json_object(at(self.wire, "player_health"), "native player health bar")
            if bar.keys() != {"hp_visibility", "lethal_cues"}:
                raise ObservationProjectionError("invalid native player health bar")
            cues = self._lethal(bar, hp, maximum)
        return {"hp": _int_field(hp), "max_hp": _int_field(maximum), "lethal_cues": cues,
                "hp_display": absent() if cues == absent() else known("normal")}

    def _creature_health(self, row: Mapping[str, JSONValue], display: JSONObject | None) -> JSONObject:
        cues = self._lethal(row, at(row, "hp"), at(row, "max_hp"))
        hp = _coalesce(at(row, "hp"), at(display, "hp"))
        max_hp = _coalesce(at(row, "max_hp"), at(display, "max_hp"))
        visibility = _when_present(_coalesce(at(row, "hp_visibility")), at(display, "hp_visibility"))
        if visibility is MISSING:
            return dict.fromkeys(("hp", "max_hp", "hp_display", "lethal_cues"), absent())
        if visibility in ("dead", "hidden", "infinite_without_numbers"):
            if hp is not MISSING or max_hp is not MISSING:
                raise ObservationProjectionError("numbers supplied on a hidden creature health bar")
            if visibility == "dead":
                return dict.fromkeys(("hp", "max_hp", "hp_display", "lethal_cues"), inapplicable())
            return {"hp": unknown(), "max_hp": unknown(), "hp_display": known(str(visibility)), "lethal_cues": absent()}
        if visibility in ("numbers", "normal", "infinite_with_numbers"):
            return {"hp": _int_field(_when_present(hp, at(display, "hp"))),
                    "max_hp": _int_field(_when_present(max_hp, at(display, "max_hp"))),
                    "hp_display": known("infinite_with_numbers" if visibility == "infinite_with_numbers" else "normal"),
                    "lethal_cues": cues}
        raise ObservationProjectionError("unknown creature health visibility")

    def _power_parameters(self, row: Mapping[str, JSONValue]) -> JSONObject:
        if "power_values_source" not in self.wire or self.recovered:
            return _empty_parameters()
        ref = required_string(at(row, "ref"), "native power reference")
        stats = object_rows(at(row, "stats"), "native power parameters")
        for stat in stats:
            if stat.get("source_ref") != ref or stat.get("target_ref") is not None:
                raise ObservationProjectionError("invalid native power tooltip parameter")
            if stat.get("namespace") == "sts2.power_tooltip":
                if (stat.get("field_key"), stat.get("native_type"), stat.get("scope"), stat.get("availability")) != (
                    "Amount", "System.Int32", "instance", "known"
                ) or at(stat, "metadata", "value_kind") is not MISSING:
                    raise ObservationProjectionError("invalid native power tooltip Amount")
            elif stat.get("namespace") != "sts2.dynamic_vars" or stat.get("scope") != "instance_base" or (
                row.get("kind") == "POWER.THIEVERY_POWER" and stat.get("field_key") == "Gold"
            ):
                raise ObservationProjectionError("invalid native power tooltip parameter")
        return _parameters([*stats], ref, complete_base=True)

    def powers(self) -> dict[str, list[JSONValue]]:
        owners: dict[str, list[JSONValue]] = {}
        for row in self.public_entity_rows("effects", "power effects"):
            owner = required_string(at(row, "owner"), "power owner")
            owners.setdefault(owner, []).append({
                "definition": _string_field(at(row, "kind")), "stack_type": _string_field(at(row, "stack_type")),
                "power_type": _string_field(at(row, "power_type")),
                "amount": _int_field(at(row, "amount")) if row.get("stack_type") == "Counter" else inapplicable(),
                "parameters": self._power_parameters(row),
            })
        return owners

    def _owned_powers(self, powers: dict[str, list[JSONValue]], owner: str) -> JSONObject:
        return known(powers.get(owner, [])) if self.has_entity_rows("effects") else absent()

    def _inventory_rows(self, section: str, projector: EntityProjector, *, include_parameters: bool) -> JSONObject:
        if self.model_columns is not None:
            rows = self.model_columns.project_entity_rows(section, projector, include_parameters=include_parameters)
            if rows is None:
                return absent()
            self.inventory_columns[section] = rows
            return known(rows.rows)
        return _entries(at(self.wire, section), lambda row: projector(row, include_parameters))

    def public_entity_rows(self, section: str, subject: str) -> Iterable[Mapping[str, JSONValue]]:
        if self.model_columns is not None:
            return self.model_columns.entity_rows(section)
        return _object_rows(at(self.wire, section), subject)

    def prompt_entity_rows(
        self, prompt: JSONObject, section: str, subject: str,
    ) -> Iterable[Mapping[str, JSONValue]]:
        if self.model_columns is None:
            return object_rows(at(prompt, section), subject)
        rows = self.model_columns.action_rows(section)
        if rows is None:
            raise ObservationProjectionError(f"invalid {subject}")
        return rows

    def has_entity_rows(self, section: str) -> bool:
        if self.model_columns is not None:
            return self.model_columns.has_row_collection(section)
        return isinstance(self.wire.get(section), list)

    def project_rows(
        self, section: str, subject: str, project: Callable[[Mapping[str, JSONValue]], JSONValue],
    ) -> JSONObject:
        if not self.has_entity_rows(section):
            return absent()
        return known([project(row) for row in self.public_entity_rows(section, subject)])

    def _top_floor(self) -> JSONObject:
        if "top_bar_floor" in self.frame:
            raise ObservationProjectionError("top-bar floor belongs to the authoritative publication")
        if "top_bar_floor" not in self.wire:
            return absent()
        result = _int_field(self.wire["top_bar_floor"])
        room = self.context.get("room_type")
        allowed = self.phase == "map_select" and room == "Map" or (
            self.phase == "combat_play" and room in ("Monster", "Elite", "Boss")
        )
        value = integer(at(result, "value"))
        if value is None or value < 0 or not allowed:
            raise ObservationProjectionError("invalid native top-bar floor")
        return absent() if self.recovered else result

    def top_boss(self) -> JSONObject | None:
        if "top_bar_boss" in self.frame:
            raise ObservationProjectionError("top-bar boss belongs to the authoritative publication")
        if "top_bar_boss" not in self.wire:
            return None
        boss = json_object(self.wire["top_bar_boss"], "native top-bar boss")
        rows = boss.get("icons")
        if self.phase not in ("map_select", "combat_play") or boss.keys() - {"icons", "title", "description"} or (
            not isinstance(rows, list) or len(rows) > 2 or
            (not rows and not (self.phase == "combat_play" and self.context.get("room_type") == "Boss"))
        ):
            raise ObservationProjectionError("invalid native top-bar boss icons")
        icons = {required_string(row, "boss icon") for row in rows}
        glory = {"ENCOUNTER.AEONGLASS_BOSS", "ENCOUNTER.QUEEN_BOSS", "ENCOUNTER.TEST_SUBJECT_BOSS"}
        allowed = glory | {
            "ENCOUNTER.CEREMONIAL_BEAST_BOSS", "ENCOUNTER.THE_KIN_BOSS", "ENCOUNTER.VANTOM_BOSS",
            "ENCOUNTER.LAGAVULIN_MATRIARCH_BOSS", "ENCOUNTER.SOUL_FYSH_BOSS", "ENCOUNTER.WATERFALL_GIANT_BOSS",
            "ENCOUNTER.KAISER_CRAB_BOSS", "ENCOUNTER.KNOWLEDGE_DEMON_BOSS", "ENCOUNTER.THE_INSATIABLE_BOSS",
        }
        if len(icons) != len(rows) or not icons <= (glory if len(icons) == 2 else allowed):
            raise ObservationProjectionError("invalid native top-bar boss icons")
        for field in ("title", "description"):
            if field in boss:
                if not icons:
                    raise ObservationProjectionError("invalid native top-bar boss tooltip")
                _displayed_text(boss[field], "invalid native top-bar boss tooltip")
        return None if self.recovered else boss

    def player_fields(self, cards: _Cards, powers: dict[str, list[JSONValue]]) -> JSONObject:
        inventory_parameters = "inventory_values_source" in self.wire and not self.recovered
        return {
            **self._player_health(),
            "character": _string_field(at(self.wire, "character")),
            **{name: _int_field(at(self.context, name)) for name in ("ascension", "act", "floor")},
            "act_definition": _string_field(at(self.context, "act_id")), "total_floor": self._top_floor(),
            **{name: _int_field(at(self.player, name)) for name in ("block", "gold", "max_potion_count")},
            "relics": self._inventory_rows("relics", _relic, include_parameters=inventory_parameters),
            "potions": self._inventory_rows("potions", _potion, include_parameters=inventory_parameters),
            "powers": self._owned_powers(powers, "player"), "deck": cards.deck, "combat": self._combat(cards, powers),
        }

    def _combat(self, cards: _Cards, powers: dict[str, list[JSONValue]]) -> JSONObject:
        if "visible_queue" in self.frame:
            raise ObservationProjectionError("visible queue belongs to the authoritative combat publication")
        queue = at(self.wire, "visible_queue")
        if queue is not MISSING and (self.phase != "combat_play" or not self.active_combat or queue != []):
            raise ObservationProjectionError("invalid native visible combat queue")
        if cards.combat is None:
            return inapplicable()

        def pet(row: Mapping[str, JSONValue]) -> JSONObject:
            key = required_string(at(row, "ref"), "pet reference")
            return {
                **self._creature_health(row, None), "key": key, "definition": _string_field(at(row, "kind")),
                "block": _int_field(at(row, "block")), "alive": _bool_field(at(row, "alive")),
                "powers": self._owned_powers(powers, key),
            }

        return known({
            **cards.combat,
            "visible_queue": known([]) if queue == [] and not self.recovered else absent(),
            "player_turn": _int_field(at(self.wire, "player_turn")), "energy": _int_field(at(self.frame, "energy")),
            "max_energy": _int_field(at(self.frame, "max_energy")), "stars": _int_field(at(self.wire, "stars"), "not_applicable"),
            "orb_slots": _int_field(at(self.wire, "orb_slots")),
            "pets": known([pet(row) for row in self.public_entity_rows("pets", "combat pets")])
            if self.has_entity_rows("pets") else absent(),
            "orbs": self._inventory_rows("orbs", _orb, include_parameters=False),
        })

    def _retained(self, enemies: Iterable[Mapping[str, JSONValue]]) -> JSONObject:
        if self.retained_bodies is not None:
            return known([{"key": ref, "definition": known(kind), "slot": known(slot)}
                          for ref, kind, slot in self.retained_bodies])
        if "retained_enemy_bodies" in self.frame:
            raise ObservationProjectionError("retained enemy bodies belong to the authoritative combat publication")
        if "retained_enemy_bodies" not in self.wire:
            return absent()
        retained = json_object(self.wire["retained_enemy_bodies"], "native retained enemy body scope")
        if self.phase != "combat_play" or self.recovered or self.wire.get("visible_queue") != [] or (
            not self.active_combat or retained.keys() != {"source", "bodies"} or retained.get("source") != "native_visible_body_v1"
        ):
            raise ObservationProjectionError("invalid native retained enemy body scope")
        seen = {_string(at(row, "ref")) for row in enemies}
        output: list[JSONValue] = []
        for row in object_rows(at(retained, "bodies"), "native retained enemy bodies"):
            ref = required_string(at(row, "ref"), "retained enemy reference")
            kind = required_string(at(row, "kind"), "retained enemy kind")
            slot = at(row, "slot")
            if len(row) != 3 or ref in seen or not re.fullmatch(r"MONSTER\.[A-Z][A-Z0-9_]*", kind) or (
                slot is not None and (not isinstance(slot, str) or not slot)
            ):
                raise ObservationProjectionError("invalid native retained enemy body")
            seen.add(ref)
            output.append({"key": ref, "definition": known(kind), "slot": known(slot)})
        return known(output)

    def _hopper_cards(self, row: Mapping[str, JSONValue]) -> JSONObject:
        publication = json_object(at(row, "held_card_faces"), "native Hopper held card scope")
        if self.phase != "combat_play" or self.recovered or self.wire.get("visible_queue") != [] or (
            row.get("kind") != "MONSTER.THIEVING_HOPPER" or publication.keys() != {"source", "cards"} or
            publication.get("source") != "native_local_swipe_v1"
        ):
            raise ObservationProjectionError("invalid native Hopper held card scope")
        cards = object_rows(at(publication, "cards"), "Hopper held cards")
        swipes = sum(
            power.get("kind") == "POWER.SWIPE_POWER" and power.get("owner") == row.get("ref")
            for power in self.public_entity_rows("effects", "power effects")
        )
        if len(cards) > swipes:
            raise ObservationProjectionError("native Hopper held cards lack their current Swipe instance")
        allowed = {"kind", "card_type", "rarity", "target_type", "upgrade", "cost_kind", "cost",
                   "star_cost_kind", "star_cost", "keywords", "replay_count", "name", "description"}
        for card in cards:
            if card.keys() != allowed or any(card[field] is not None and public_text(card[field]) == absent()
                                            for field in ("name", "description")):
                raise ObservationProjectionError("invalid native Hopper held card face")
        return known([_detached_card_facts(card) for card in cards])

    def battle(self, powers: dict[str, list[JSONValue]]) -> JSONObject:
        enemies = tuple(self.public_entity_rows("enemies", "enemy publication"))
        retained = self._retained(enemies)
        if not self.active_combat:
            if self.phase == "combat_play":
                raise ObservationProjectionError("combat has no enemy publication")
            return inapplicable()
        displayed = _indexed(_object_rows(at(self.frame, "enemies"), "displayed enemies"))
        result: list[JSONValue] = []
        for row in enemies:
            key = required_string(at(row, "ref"), "enemy reference")
            display = _display(displayed, row)
            slot = at(row, "slot")
            facts: JSONObject = {
                **self._creature_health(row, display), "key": key, "definition": _string_field(at(row, "kind")),
                "block": _int_field(_when_present(_coalesce(at(row, "block")), at(display, "block"))),
                "position": _int_field(at(row, "index")), "slot": known(None) if slot is None else _string_field(slot),
                "powers": self._owned_powers(powers, key),
                "intents": _entries(_coalesce(at(row, "intents"), at(display, "intents")), _intent),
                "intends_attack": _bool_field(_when_present(_coalesce(at(row, "intends_attack")), at(display, "intends_attack"))),
            }
            if "held_card_faces" in row:
                facts["held_card_faces"] = self._hopper_cards(row)
            result.append(facts)
        return known({"round": _int_field(at(self.frame, "round")),
                      "phase": known("player") if self.phase == "combat_play" else absent(),
                      "retained_enemy_bodies": retained, "enemies": known(result)})

    def map(self) -> JSONObject:
        rows = _object_rows(at(self.wire, "map"), "published map")
        if not rows:
            return absent()
        act = integer(at(self.context, "act"))
        if act not in (1, 2, 3):
            raise ObservationProjectionError("invalid map act")
        coordinates: dict[str, JSONObject] = {}
        positions: set[tuple[int, int]] = set()
        for entry in rows:
            ref = required_string(at(entry, "ref"), "map node reference")
            position = _coordinate(entry)
            if position is None or not isinstance(entry.get("children"), list) or not (
                isinstance(entry.get("visited"), bool) and isinstance(entry.get("current"), bool)
            ):
                raise ObservationProjectionError("invalid map node, visibility or edge list")
            if ref in coordinates or position in positions:
                raise ObservationProjectionError("duplicate map node")
            positions.add(position)
            coordinates[ref] = {"row": position[0], "col": position[1]}
        current: JSONValue = None
        visited: list[JSONValue] = []
        quest_markers: list[JSONValue] = []
        nodes: list[JSONValue] = []
        marked_rows = 0
        has_ancient_icon = False
        for entry in rows:
            position = coordinates[required_string(at(entry, "ref"), "map reference")]
            if entry["visited"] is True:
                visited.append(position)
            if entry["current"] is True:
                if current is not None:
                    raise ObservationProjectionError("multiple current map coordinates")
                current = position
            if "quest_marker_visible" in entry:
                marker = entry["quest_marker_visible"]
                if not isinstance(marker, bool):
                    raise ObservationProjectionError("invalid map quest marker visibility")
                marked_rows += 1
                if marker:
                    quest_markers.append(position)
            children: list[JSONValue] = []
            for raw in _array(at(entry, "children")):
                if not isinstance(raw, str) or raw not in coordinates:
                    raise ObservationProjectionError("unknown map edge endpoint")
                children.append(coordinates[raw])
            encounter = at(entry, "encounter_id")
            fields: JSONObject = {
                "position": position, "kind": _string_field(at(entry, "kind")), "children": children,
                "encounter": inapplicable() if encounter in (None, MISSING) and entry.get("kind") != "Boss"
                else _string_field(encounter),
            }
            if "ancient_icon_id" in entry:
                icon = required_string(at(entry, "ancient_icon_id"), "Ancient starting map icon")
                if (has_ancient_icon or entry.get("kind") != "Ancient" or position["row"] != 0
                        or icon not in MAP_ANCIENT_ICONS):
                    raise ObservationProjectionError("invalid Ancient starting map icon")
                fields["ancient_icon_id"] = known(icon)
                has_ancient_icon = True
            elif entry.get("kind") == "Ancient":
                fields["ancient_icon_id"] = absent()
            nodes.append(fields)
        if marked_rows not in (0, len(rows)):
            raise ObservationProjectionError("incomplete map quest marker publication")
        return known({
            "layout": _inline({"act": act, "nodes": nodes}), "current": known(current), "visited": known(visited),
            "quest_markers": known(quest_markers) if marked_rows else absent(),
        })


def _empty_parameters() -> JSONObject:
    return {"instance_base": absent(), "instance": absent()}


def _displayed_text(value: Field, error: str) -> JSONObject:
    if not isinstance(value, str) or not value.strip() or re.search(r"\{[^}]+\}", value):
        raise ObservationProjectionError(error)
    return public_text(value)


def _intent(row: JSONObject) -> JSONObject:
    kind = "Debuff" if row.get("type") == "DebuffStrong" else at(row, "type")
    attack = kind in ("Attack", "DeathBlow")
    damage = _int_field(at(row, "damage")) if attack else inapplicable()
    hits = known(1) if "hits" not in row and at(damage, "state") == "known" else _int_field(at(row, "hits"))
    has_status = "card_count" in row or "status_card_count" in row or kind == "StatusCard"
    return {
        "kind": _string_field(kind), "damage": damage, "hits": hits if attack else inapplicable(),
        "total_damage": _int_field(at(row, "total_damage")) if attack else inapplicable(),
        "status_card_count": _int_field(_when_present(_coalesce(at(row, "card_count")), at(row, "status_card_count")))
        if has_status else inapplicable(),
    }


def _coordinate(row: Field) -> tuple[int, int] | None:
    y, x = integer(at(row, "row")), integer(at(row, "col"))
    return (y, x) if y is not None and x is not None and 0 <= y < 18 and 0 <= x < 7 else None


def _detached_card_facts(card: JSONObject, enchantment: Field = MISSING) -> JSONObject:
    enums = {
        "card_type": ("Attack", "Curse", "None", "Power", "Quest", "Skill", "Status"),
        "rarity": _RARITY,
        "target_type": ("AllAllies", "AllEnemies", "AnyAlly", "AnyEnemy", "AnyPlayer", "None", "Osty",
                        "RandomEnemy", "Self", "TargetedNoCreature"),
        "cost_kind": ("fixed", "x", "unplayable"),
        "star_cost_kind": ("fixed", "x", "not_applicable"),
    }
    kind = required_string(at(card, "kind"), "detached card kind")
    if not kind.startswith("CARD.") or len(kind) <= 5 or any(card.get(field) not in choices for field, choices in enums.items()) or (
        any(field not in card or (card[field] is not None and not isinstance(card[field], str))
            for field in ("name", "description"))
    ):
        raise ObservationProjectionError("invalid public card result")
    _keywords(at(card, "keywords"), allow_absent=False)
    replay = integer(at(card, "replay_count"))
    upgrade = integer(at(card, "upgrade"))
    if replay is None or upgrade is None or not (0 <= replay < 2**31 and 0 <= upgrade < 2**31):
        raise ObservationProjectionError("invalid public card result amount")
    for prefix in ("", "star_"):
        amount = at(card, prefix + "cost")
        if card[prefix + "cost_kind"] == "fixed":
            number = integer(amount)
            if number is None or not 0 <= number < 2**31:
                raise ObservationProjectionError("invalid public card result cost")
        elif amount is not None:
            raise ObservationProjectionError("invalid public card result cost")
    row = {field: card[field] for field in (*enums, "kind", "upgrade", "cost", "star_cost", "keywords")}
    display = {key: card[key] for key in ("name", "description")}
    if enchantment is not MISSING:
        row["enchantment"] = enchantment
        title = at(enchantment, "name")
        if title is not MISSING:
            display["enchantment"] = title
    return _card_facts(row, display, replay or None)


def _reward(row: Mapping[str, JSONValue], cards: _Cards, *, displayed: bool = False) -> JSONObject:
    kind = required_string(at(row, "kind"), "reward kind")
    entry: JSONObject = {
        "key": required_string(at(row, "ref"), "reward reference"), "enabled": _bool_field(at(row, "enabled")), "kind": kind,
    }
    if "potion_hover_tips" in row and (not displayed or kind != "potion"):
        raise ObservationProjectionError("potion reward tips belong to the displayed potion offer")
    if "icon_variant" in row and (
        not displayed or kind != "card" or row["icon_variant"] not in ("standard", "uncommon", "rare")
    ):
        raise ObservationProjectionError("invalid native card reward icon")
    if displayed:
        if "display_text" in row and not _string(row["display_text"]).strip():
            raise ObservationProjectionError("invalid native reward display text")
        entry["display_text"] = public_text(at(row, "display_text"))
    match kind:
        case "gold":
            entry["amount"] = _int_field(at(row, "amount"))
        case "potion" | "relic":
            entry["definition"] = _string_field(at(row, "model_id"))
        case "special_card":
            entry["card"] = cards.use(required_string(at(row, "card"), "reward card"))
        case "card":
            entry["icon_variant"] = _string_field(at(row, "icon_variant"))
        case "card_removal":
            pass
        case _:
            raise ObservationProjectionError("unknown reward kind")
    return entry


def _priced(row: Mapping[str, JSONValue], stats: Field) -> JSONObject:
    key = required_string(at(row, "ref"), "priced entry reference")
    return {"key": key, "enabled": _bool_field(at(row, "enabled")),
            "price": _int_field(at(row, "price"), "not_applicable"), "parameters": _parameters(stats, key)}


type _Shelves = dict[str, dict[int, JSONObject]]


def _shop_shelves(source: _Observation) -> tuple[JSONObject, _Shelves]:
    slots: JSONObject = {}
    displays: _Shelves = {}
    room = source.context.get("room_type")
    marker = at(source.frame, "shop_relic_inspection_source")
    fake_inventory = marker == "fake_merchant_inventory_v1"
    if marker is not MISSING and not (fake_inventory and room == "Event" and source.phase == "shop" and not source.recovered):
        raise ObservationProjectionError("invalid native shop relic inspection source")
    choices = tuple(source.public_entity_rows("choices", "shop choices"))
    removal = next((row for row in choices if row.get("action") == "remove_card"), {})
    if source.model_columns is None and "used" in removal and "card_removal_cost" in source.frame:
        expected = None if removal["used"] is True else at(removal, "price")
        if source.frame["card_removal_cost"] != expected:
            raise ObservationProjectionError("shop removal price disagrees with the authoritative service status")
    for kind in ("card", "relic", "potion"):
        field = kind + "s"
        offers = _indexed([entry for entry in choices if entry.get("offer_kind") == kind])
        for offer in offers.values():
            if offer.get("action") != "buy_" + kind or offer.get("argument") != kind + "_index" or (
                not _string(at(offer, "definition_id")).startswith(kind.upper() + ".") or offer.get("kind") != offer["definition_id"]
            ):
                raise ObservationProjectionError("shop offer has a mismatched identity")
        if field not in source.frame:
            slots[field] = absent()
            continue
        display = _indexed(object_rows(source.frame[field], f"shop {kind} shelf"))
        displays[kind] = display
        rows: list[JSONValue] = []
        for index in sorted(display):
            row = display[index]
            offer = offers.get(index)
            if "potion_hover_tips" in row:
                raise ObservationProjectionError("potion shop hover belongs to the authoritative shop choice")
            if row.get("is_stocked") is not (offer is not None):
                raise ObservationProjectionError(f"shop {kind} slot stock disagrees with its offer")
            if source.model_columns is None and offer is not None and "cost" in row and row["cost"] != at(offer, "price"):
                raise ObservationProjectionError(f"shop {kind} slot price disagrees with its offer")
            if "relic_inspection" in row and (kind != "relic" or offer is None or (room != "Shop" and not fake_inventory)):
                raise ObservationProjectionError("relic inspection outside an occupied native merchant slot")
            slot: JSONObject = {"ordinal": index, "stocked": offer is not None}
            if offer is not None:
                slot["entry"] = required_string(at(offer, "ref"), "shop offer reference")
            rows.append(slot)
        if offers.keys() - display.keys():
            raise ObservationProjectionError(f"shop {kind} offer has no published slot")
        slots[field] = known(rows)
    return slots, displays


def _deck_argument(row: Mapping[str, JSONValue], bound: JSONObject | None, cards: _Cards) -> JSONObject | None:
    original = at(row, "card_argument")
    matched = at(bound, "card_argument")
    if row.get("enabled") is not False and (original is MISSING or matched is MISSING):
        raise ObservationProjectionError("enabled entry has no bound CLI card argument")
    source = _when_present(matched, original)
    if source is MISSING:
        return None
    candidates = at(source, "candidates")
    minimum, maximum = integer(at(source, "minimum")), integer(at(source, "maximum"))
    order = at(source, "order")
    if not isinstance(candidates, list) or any(not isinstance(ref, str) for ref in candidates) or (
        len({_string(ref) for ref in candidates}) != len(candidates) or minimum is None or minimum < 1 or
        maximum is None or maximum < minimum or at(source, "allow_repeated") is not False or
        (order != "unordered" and not (order == "ordered" and row.get("kind") == "COOK"))
    ):
        raise ObservationProjectionError("invalid public deck card argument")
    result: JSONObject = {
        "candidates": candidates, "minimum": minimum, "maximum": maximum, "allow_repeated": False, "order": str(order),
        "previews": cards.deck_arguments(candidates, show_previews=row.get("kind") == "SMITH"),
    }
    if at(source, "submission") == "open_selection":
        result["submission"] = "open_selection"
    return result


def _shop_or_rest(
    scene: str, row: Mapping[str, JSONValue], shelves: _Shelves, bound: JSONObject | None, cards: _Cards,
) -> JSONObject:
    if row.get("action") == "leave_room":
        return {"key": required_string(at(row, "ref"), f"{scene} exit reference"),
                "enabled": _bool_field(at(row, "enabled")), "kind": "exit"}
    fields = _priced(row, at(row, "stats"))
    uses_argument = False
    if scene == "rest":
        option = required_string(at(row, "kind"), "rest option")
        fields["kind"] = "rest_option"
        fields["option_kind"] = option
        uses_argument = option in ("COOK", "SMITH")
    else:
        match row.get("offer_kind"):
            case "card":
                shown = _display(shelves.get("card", {}), row)
                card = cards.use(required_string(at(row, "card"), "shop card"), shown)
                if card["kind"] != "inline" or at(card, "card", "description", "definition", "value") != at(row, "definition_id"):
                    raise ObservationProjectionError("shop card does not match its offer definition")
                fields.update({"kind": "card", "card": card, "on_sale": _bool_field(at(shown, "on_sale"))})
            case "potion" | "relic" as kind:
                fields.update({"kind": kind, "definition": _string_field(at(row, "definition_id"))})
            case "service":
                fields["kind"] = "removal_service"
                if row.get("used") is True:
                    fields.update({"used": known(True), "price": inapplicable()})
                elif "used" not in row and row.get("enabled") is False:
                    fields["price"] = absent()
                else:
                    if row.get("used") is False:
                        fields["used"] = known(False)
                    uses_argument = True
            case _:
                raise ObservationProjectionError("unknown shop entry")
    if uses_argument:
        argument = _deck_argument(row, bound, cards)
        if argument is not None:
            fields["card_argument"] = argument
    return fields


_EVENT_CONTROLS = {
    "OROBAS.pages.INITIAL.options.ARCHAIC_TOOTH": {"StarterCard", "AncientCard"},
    "OROBAS.pages.INITIAL.options.TOUCH_OF_OROBAS": {"StarterRelic", "UpgradedRelic"},
    "DARV.pages.INITIAL.options.DUSTY_TOME": {"AncientCard"},
    "PAEL.pages.INITIAL.options.PAELS_TOOTH": {"CardTitles"},
}
_EVENT_ECHOES = {
    ("WELCOME_TO_WONGOS.pages.INITIAL.options.FEATURED_ITEM", "description"): r"\b[A-Z][A-Z0-9_]*\.title\b",
    ("THE_FUTURE_OF_POTIONS.pages.INITIAL.options.POTION", "title"): r"\bPOTION_RARITY\.[A-Z_]+\b",
    ("THE_FUTURE_OF_POTIONS.pages.INITIAL.options.POTION", "description"):
        r"\b(?:[A-Z][A-Z0-9_]*\.title|(?:CARD_RARITY|CARD_TYPE)\.[A-Z_]+)\b",
}


def _authentic_option(row: Mapping[str, JSONValue]) -> str:
    option = _string(at(row, "option_key"))
    return option if option and row.get("event_id") == "EVENT." + option.split(".")[0] else ""


def _event_options(source: _Observation) -> JSONObject:
    choices = tuple(source.public_entity_rows("choices", "event choices"))
    page = at(source.wire, "event_page")
    if page is MISSING:
        page = choices[0] if choices else {}
    if any(at(row, "event_id") != at(page, "event_id") or at(row, "page_key") != at(page, "page_key") for row in choices):
        raise ObservationProjectionError("event option disagrees with current page")

    def option(row: Mapping[str, JSONValue]) -> JSONObject:
        if "lethal_warning" in row and (
            not isinstance(row["lethal_warning"], bool) or row.get("action") != "choose_option" or
            row.get("argument") != "option_index" or row.get("page_key") == "ABANDON_RUN_CONFIRMATION.header" or
            (row["lethal_warning"] is True and row.get("enabled") is not True)
        ):
            raise ObservationProjectionError("invalid native event button warning")
        stats: Field = at(row, "stats")
        if stats is not MISSING:
            key = _authentic_option(row)
            controls = _EVENT_CONTROLS.get(key, set())
            names = {"RandomRelic"} if row.get("event_id") == "EVENT.WELCOME_TO_WONGOS" else {"Potion", "Rarity", "Type"}
            prepared: list[JSONValue] = []
            for stat in object_rows(stats, "event option parameters"):
                producer, name = stat.get("namespace"), _string(at(stat, "field_key"))
                if producer == "sts2.localization.option" and name in controls:
                    continue
                field = "description" if producer == "sts2.localization.option" else "title" if (
                    producer == "sts2.localization.option_title"
                ) else ""
                pattern = _EVENT_ECHOES.get((key, field), "")
                text = at(stat, "metadata", "text_value")
                if pattern and name in names and isinstance(text, str) and re.search(pattern, text):
                    continue
                prepared.append(stat)
            stats = prepared
        return {
            **_priced(row, stats), "option_identity": _string_field(at(row, "option_key")),
            "lethal_warning": _bool_field(at(row, "lethal_warning")), "subjects": absent(),
        }

    language = at(source.wire, "event_page", "language")
    return {
        "event": _string_field(at(page, "event_id")), "page": _string_field(at(page, "page_key")),
        "language": known("") if language == "" else _string_field(language),
        "options": known([option(row) for row in choices]) if source.has_entity_rows("choices") else absent(),
    }


def _crystal(source: _Observation) -> JSONObject:
    context = at(source.frame, "crystal_context")
    rows = object_rows(at(source.frame, "crystal_cells"), "crystal cells")
    if at(context, "grid_width") != 11 or at(context, "grid_height") != 11 or len(rows) != 121:
        raise ObservationProjectionError("crystal board must have 121 cells")
    visibility = at(context, "cell_visibility_source")
    mask = visibility == "native_mask_border_clipped"
    if not mask and visibility != "fully_revealed_items":
        raise ObservationProjectionError("invalid crystal cell visibility source")
    cells: list[JSONValue] = []
    coords: set[tuple[int, int]] = set()
    for row in rows:
        x, y = integer(at(row, "x")), integer(at(row, "y"))
        hidden = row.get("hidden")
        if x is None or y is None or not (0 <= x < 11 and 0 <= y < 11) or (x, y) in coords or not isinstance(hidden, bool):
            raise ObservationProjectionError("invalid or duplicate crystal coordinate")
        coords.add((x, y))
        cell: JSONObject = {"x": x, "y": y, "visibility": "hidden" if hidden else "revealed"}
        kind = _coalesce(at(row, "visible_item_kind"))
        if hidden:
            if _coalesce(kind, at(row, "visible_rarity"), at(row, "visible_big_gold")) is not MISSING:
                raise ObservationProjectionError("hidden crystal cell contains item attributes")
        elif kind is MISSING or (not mask and kind == "empty"):
            cell["item"] = unknown()
        else:
            name = required_string(kind, "crystal item kind")
            item: JSONObject = {"kind": name}
            if name == "gold":
                item["big_gold"] = _bool_field(at(row, "visible_big_gold"))
            elif name in ("potion", "card"):
                item["rarity"] = _string_field(at(row, "visible_rarity"))
            elif name not in ("empty", "relic", "curse"):
                raise ObservationProjectionError("unknown crystal item kind")
            cell["item"] = known(item)
        cells.append(cell)
    return {"grid_width": 11, "grid_height": 11, "divinations_remaining":
            _int_field(at(context, "divinations_remaining")), "cells": cells}


def _scene_fields(
    scene: str, source: _Observation, binding: BoundActions, cards: _Cards,
    slots: JSONObject | None, shelves: _Shelves, prompt: JSONObject,
) -> JSONObject:
    if scene != "card_select" and (
        {"enchantment_selection", "hand_instruction", "combat_pile_instruction", "sly_gold_candidates"} & prompt.keys()
    ):
        raise ObservationProjectionError("native selection information outside a card selection")
    match scene:
        case "combat" | "map":
            return {}
        case "terminal":
            victory = source.frame.get("victory")
            if not isinstance(victory, bool):
                raise ObservationProjectionError("missing terminal outcome")
            return {"result": "victory" if victory else "defeat"}
        case "event":
            return _event_options(source)
        case "shop" | "rest":
            entries = _references(_object_rows(at(binding.scene, "entries", "value"), "bound entries"), "key")

            def entry(row: Mapping[str, JSONValue]) -> JSONObject:
                ref = required_string(at(row, "ref"), "choice reference")
                return _shop_or_rest(scene, row, shelves, entries.get(ref), cards)

            result: JSONObject = {"entries": source.project_rows("choices", "shop or rest choices", entry)}
            if slots is not None:
                result["slots"] = slots
            return result
        case "rewards":
            return {"entries": source.project_rows("rewards", "rewards", lambda row: _reward(row, cards, displayed=True))}
        case "treasure":
            rows = tuple(source.public_entity_rows("rewards", "chest relics"))
            stage = source.frame.get("treasure_stage")
            if stage == "unopened" and not rows:
                return {"stage": "unopened"}
            if stage != "revealed" or not rows or any(row.get("kind") != "relic" for row in rows):
                raise ObservationProjectionError("invalid chest reveal")
            return {"stage": "revealed", "relics": [_reward(row, cards) for row in rows]}
        case "card_reward":
            candidates = source.prompt_entity_rows(prompt, "candidates", "card reward candidates")
            alternatives = source.prompt_entity_rows(prompt, "alternatives", "card reward alternatives")
            source_event = at(prompt, "from_event")
            if source_event is not MISSING and (
                not isinstance(source_event, bool) or ("from_event" in source.frame and source.frame["from_event"] is not source_event)
            ):
                raise ObservationProjectionError("event reward source disagrees with its display copy")
            rows: list[JSONValue] = []
            for row in alternatives:
                if not {"kind", "after_selected"} <= row.keys():
                    raise ObservationProjectionError("missing card reward alternative")
                rows.append({"key": required_string(at(row, "ref"), "reward alternative"),
                             "kind": row["kind"], "after_selected": row["after_selected"]})
            return {"source": _string_field(at(prompt, "source")), "from_event": _bool_field(source_event),
                    "cards": [cards.prompt_card(required_string(at(row, "ref"), "reward card reference"), integer(at(row, "index")))
                              for row in candidates], "alternatives": rows}
        case "card_select":
            return {"selection": _selection(source, prompt, binding, cards)}
        case "bundle_select":
            displayed = _indexed(_object_rows(at(source.frame, "bundles"), "displayed bundles"))
            bundles: list[JSONValue] = []
            for row in source.prompt_entity_rows(prompt, "candidates", "bundle candidates"):
                ref = required_string(at(row, "ref"), "bundle reference")
                keys = row.get("cards")
                if not isinstance(keys, list):
                    raise ObservationProjectionError("missing bundle cards")
                shown = _array(at(_display(displayed, row), "cards"))
                bundles.append({"key": ref, "cards": [
                    cards.use(required_string(key, "bundle card"), _object(shown[index]) if index < len(shown) else None)
                    for index, key in enumerate(keys)
                ]})
            return {"source": _string_field(at(prompt, "source")), "bundles": bundles}
        case "crystal":
            return source.crystal.project() if source.crystal is not None else _crystal(source)
        case _:
            raise ObservationProjectionError(f"unhandled scene type: {scene}")


def _selection(source: _Observation, prompt: JSONObject, binding: BoundActions, cards: _Cards) -> JSONObject:
    selection = json_object(at(binding.scene, "selection"), "bound selection").copy()
    candidates = object_rows(at(selection, "candidates"), "bound selection candidates")
    rows = binding.selection_candidates
    refs = [candidate.ref for candidate in rows]
    if len(candidates) != len(refs) or any(
        _coalesce(at(candidate, "key"), at(candidate, "card", "key")) != ref
        for candidate, ref in zip(candidates, refs, strict=True)
    ):
        raise ObservationProjectionError("bound selection candidates disagree with published order")
    zones = [cards.raw_rows.get(ref, {}).get("zone") for ref in refs]
    selection.update(source=_string_field(at(prompt, "source")), candidates=[cards.prompt_card(row.ref, row.index) for row in rows],
                     instruction=absent(), sly_gold_candidates=absent(), enchantment=absent())
    special = {"enchantment_selection", "transform_source", "transform_previews"}
    order_v3 = prompt.get("selection_order_schema") == "autospire-selection-order-v3"
    is_hand = prompt.get("selection_ui") == "hand"
    picker = prompt.get("kind") == "card_select"
    hand, pile = at(prompt, "hand_instruction"), at(prompt, "combat_pile_instruction")
    if hand is not MISSING or pile is not MISSING:
        zone = zones[0] if zones else None
        concealed = zone == "offer" and source.wire.get("card_ref_scope") == "combat_decision_v1" and (
            source.wire.get("combat_pile_inspection") in ("blocked", "unknown")
        )
        valid_zone = zone == "hand" if hand is not MISSING else zone in ("hand", "play", *_PILE_ZONES) or concealed
        if (not picker or not valid_zone or any(item != zone for item in zones) or special & prompt.keys()
                or prompt.get("selection_ui") != ("hand" if hand is not MISSING else "grid")
                or (hand is not MISSING and pile is not MISSING)):
            raise ObservationProjectionError("native selection instruction disagrees with its current picker")
        selection["instruction"] = _displayed_text(hand if hand is not MISSING else pile, "invalid native selection instruction text")
    if "sly_gold_candidates" in prompt:
        highlighted = prompt["sly_gold_candidates"]
        if not isinstance(highlighted, list) or not (source.active_combat and picker and is_hand and order_v3) or special & prompt.keys():
            raise ObservationProjectionError("native Sly gold highlights disagree with their current picker")
        next_index = 0
        for ref, zone in zip(refs, zones, strict=True):
            if zone != "hand":
                raise ObservationProjectionError("native Sly gold picker has a non-hand candidate")
            if next_index < len(highlighted) and ref == highlighted[next_index]:
                if cards.raw_rows[ref].get("sly_this_turn") is not True:
                    raise ObservationProjectionError("native Sly gold card has no published Sly state")
                next_index += 1
        if next_index != len(highlighted):
            raise ObservationProjectionError("native Sly gold references are not in current candidate order")
        selection["sly_gold_candidates"] = known(highlighted)
    if "enchantment_selection" in prompt:
        if not (picker and prompt.get("selection_ui") == "grid" and order_v3) or prompt.get("max_select") == 0 or (
            {"transform_source", "transform_previews"} & prompt.keys() or any(zone != "deck" for zone in zones)
        ):
            raise ObservationProjectionError("native deck enchantment does not match its current selection")
        selection["enchantment"] = _enchantment_selection(prompt, refs, cards)
    transform = at(prompt, "transform_previews")
    if at(transform, "source") == "claws_confirm_preview_v1":
        previews = object_rows(at(transform, "candidates"), "Claws previews")
        if len(previews) != len(refs):
            raise ObservationProjectionError("Claws previews do not cover the current candidates")
        output: list[JSONValue] = []
        for preview, ref, zone in zip(previews, refs, zones, strict=True):
            if preview.get("ref") != ref or zone != "deck":
                raise ObservationProjectionError("Claws preview does not match a permanent deck candidate")
            card = json_object(at(preview, "card"), "Claws preview card")
            if card.get("kind") != "CARD.MAUL":
                raise ObservationProjectionError("unexpected Claws preview card")
            output.append({"card": ref, "description": _detached_card_facts(
                card, _preview_enchantment(at(card, "enchantment"), "Claws"))})
        selection["transform_previews"] = known(output)
    return selection


def _preview_enchantment(value: Field, subject: str) -> JSONValue:
    if value is None:
        return None
    row = json_object(value, f"{subject} preview enchantment")
    if not row.keys() <= {"kind", "amount", "status", "name", "description_key"} or (
        not _string(at(row, "kind")).startswith("ENCHANTMENT.") or
        not isinstance(row.get("status"), str) or not isinstance(row.get("description_key"), str) or
        ("name" not in row or row["name"] is not None and not isinstance(row["name"], str)) or
        ("amount" not in row or row["amount"] is not None and integer(at(row, "amount")) is None)
    ):
        raise ObservationProjectionError(f"invalid {subject} preview enchantment")
    return row


def _enchantment_selection(prompt: JSONObject, refs: list[str], cards: _Cards) -> JSONObject:
    raw = json_object(at(prompt, "enchantment_selection"), "native deck enchantment")
    confirmation = "enchanted_card" if prompt.get("max_select") == 1 else "selected_cards"
    kind = _string(at(raw, "kind"))
    if raw.get("source") != "native_deck_enchant_v1" or raw.get("confirmation") != confirmation or not (
        raw.keys() <= {"source", "kind", "title", "description", "instruction", "confirmation", "previews"}
        and re.fullmatch(r"ENCHANTMENT\.[A-Z0-9_]+", kind)
    ):
        raise ObservationProjectionError("invalid native deck enchantment selection")
    for field in ("title", "description", "instruction"):
        if field in raw:
            _displayed_text(raw[field], "invalid native deck enchantment text")
    by_ref: dict[str, JSONObject] = {}
    if "previews" in raw:
        previews = object_rows(at(raw, "previews"), "native deck enchantment previews")
        if confirmation != "enchanted_card" or not previews:
            raise ObservationProjectionError("invalid native deck enchantment previews")
        for preview in previews:
            ref = required_string(at(preview, "ref"), "enchantment preview reference")
            card = json_object(at(preview, "card"), "enchantment preview card")
            current = cards.raw_rows.get(ref, {})
            if ref not in refs or ref in by_ref or not preview.keys() <= {"ref", "card", "before"} or (
                any(at(card, key) != at(current, key) for key in ("upgrade", "kind")) or
                any(re.search(r"\{[^}]+\}", _string(at(card, field))) for field in ("name", "description"))
            ):
                raise ObservationProjectionError("native deck enchantment preview face disagrees with its current candidate")
            enchantment = _preview_enchantment(at(card, "enchantment"), "deck enchantment")
            if at(enchantment, "kind") != kind or not (_string(at(enchantment, "status")) and _string(at(enchantment, "description_key"))):
                raise ObservationProjectionError("native deck enchantment preview does not show the pending enchantment")
            name = _coalesce(at(enchantment, "name"))
            if name is not MISSING:
                _displayed_text(name, "invalid native deck enchantment name")
            before: JSONObject = {}
            if "before" in preview:
                before = json_object(at(preview, "before"), "native deck enchantment original face")
                if not before or not before.keys() <= {"name", "description"}:
                    raise ObservationProjectionError("invalid native deck enchantment original face")
                for value in before.values():
                    _displayed_text(value, "invalid native deck enchantment original face")
            by_ref[ref] = {"card": ref, "before": {"face": _face(at(before, "name"), at(before, "description"))},
                           "description": _detached_card_facts(card, enchantment)}
    views = known([by_ref[ref] for ref in refs if ref in by_ref]) if "previews" in raw else (
        absent() if confirmation == "enchanted_card" else inapplicable()
    )
    return known({"source": "native_deck_enchant_v1", "definition": known(kind),
                  "face": _face(at(raw, "title"), at(raw, "description")), "instruction": public_text(at(raw, "instruction")),
                  "confirmation": confirmation, "previews": views})


@dataclass(frozen=True, slots=True)
class ObservationSections:
    player: JSONObject
    scene: JSONObject
    card_refs: list[JSONValue]
    inspections: JSONObject
    scene_records: SceneRecords | None = None
    model_deck: ModelDeckProjection | None = dataclass_field(default=None, compare=False, repr=False)

    def canonical(self) -> JSONObject:
        return {"player": self.player, "scene": self.scene, "card_refs": self.card_refs, "inspections": self.inspections}


def project_sections(
    publication: Publication,
    binding: BoundActions,
    *,
    canonical_card_parameters: Mapping[str, JSONValue] | None = None,
    map_query: JSONObject | None = None,
    model_view: bool = False,
    index_scene: bool = False,
    previous_model_deck: ModelDeckProjection | None = None,
) -> ObservationSections:
    scene_type = binding.scene.get("type")
    if binding.revision != publication.revision or not isinstance(scene_type, str):
        raise ObservationProjectionError("requires an action binding for this decision")
    raw = publication.frame
    wire = publication.extensions
    source = _Observation(raw, wire, json_object(at(raw, "player"), "player"), json_object(at(raw, "context"), "context"),
                          publication.phase, canonical_card_parameters if canonical_card_parameters is not None else _NO_CANONICAL_PARAMETERS,
                          publication.crystal_columns, publication.typed_retained_enemy_bodies(),
                          publication.typed_decision if model_view else None)
    cards = _Cards(source, model_view, publication.typed_card_parameters(), index_scene=index_scene,
                   deck_columns_id=publication.deck_columns_id,
                   previous_model_deck=previous_model_deck)
    powers = source.powers()
    battle = source.battle(powers)
    map_state = publication.project_map(integer(at(source.context, "act")), source.map)
    if scene_type == "map" and map_state.get("state") != "known":
        raise ObservationProjectionError("map decision has no known map")
    slots, shelves = _shop_shelves(source) if scene_type == "shop" else (None, {})
    prompt = publication.prompt_header if model_view else _object(at(wire, "prompt"))
    scene = _scene_fields(scene_type, source, binding, cards, slots, shelves, prompt or {})
    scene.update(type=scene_type, room_type=_string_field(at(source.context, "room_type")),
                 boss=_string_field(at(source.context, "boss", "id")))
    if model_view:
        scene = json_object(_project(scene), "model scene")
        battle = json_object(_project(battle), "model battle")
    scene.update(map=map_state, battle=battle)
    top_bar_boss = source.top_boss()
    if source.phase in ("map_select", "combat_play"):
        scene["top_bar_bosses"] = absent() if top_bar_boss is None else known(top_bar_boss["icons"])
    if "health_bar_cues_source" in wire:
        can_peek = scene_type == "card_select" and wire.get("combat_pile_inspection") == "available"
        if (wire["health_bar_cues_source"] != "native_health_bar_v1" or not source.active_combat or
                (source.phase != "combat_play" and not can_peek)):
            raise ObservationProjectionError("invalid native health bar warning source")
    layout = None
    if index_scene:
        from .mlx_model.inputs import SceneRecordBuilder

        layout = SceneRecordBuilder(source.inventory_columns, card_group_identities=cards.group_identities)
        layout.scene_header(scene)
    player = source.player_fields(cards, powers)
    if model_view:
        deck = player.pop("deck")  # Model card grouping already projects the deck.
        player = json_object(_project(player), "model player")
        player["deck"] = deck
    if layout is not None:
        layout.player(player)
        layout.battle(scene["battle"])
        layout.add_map(scene["map"], columns=publication.map_column_binding)
        layout.scene_rows(scene_type, scene, cards.resolved)
    bosses = () if model_view and map_query is None else _boss_details(source, map_state, map_query)
    inspections = _inspections(source, scene_type, top_bar_boss, shelves, bosses, model_view=model_view)
    if model_view:
        inspections = _model_inspections(json_object(_project(inspections), "model inspections"))
    records = None
    if layout is not None:
        layout.append_rows("inspections", "inspection", inspections)
        records = layout.finish(scene_type, scene["map"], scene.get("slots"))
    return ObservationSections(player, scene, cards.resolved, inspections, records, cards.model_deck)


def project_observation(
    frame: JSONObject | Publication,
    binding: BoundActions | None = None,
    *,
    canonical_card_parameters: Mapping[str, JSONValue] | None = None,
    map_query: JSONObject | None = None,
    model_view: bool = False,
) -> JSONObject:
    """Project the authoritative decision into its canonical representation."""
    from .actions import BoundActions
    from .publication import Publication

    publication = frame if isinstance(frame, Publication) else Publication.from_frame(frame)
    return project_sections(
        publication, BoundActions.bind(publication) if binding is None else binding,
        canonical_card_parameters=canonical_card_parameters, map_query=map_query, model_view=model_view,
    ).canonical()


def _encounter(node: Field) -> Field:
    ref = _string(at(node, "encounter_id"))
    return ref.rsplit(".", 1)[-1] if ref else MISSING


def _boss_details(source: _Observation, map_state: JSONObject, query: JSONObject | None) -> list[tuple[JSONObject, JSONValue]]:
    primary = _coalesce(at(source.context, "boss"))
    nodes = _object_rows(at(source.wire, "map"), "published map")
    if query is not None:
        current, queried = at(map_state, "value", "current", "value"), at(query, "current_coord")
        same_current = current == queried if current is None or queried is None else _coordinate(current) == _coordinate(queried)
        raw_rows = query.get("rows")
        if query.get("type") != "map" or map_state.get("state") != "known" or not same_current or (
            not isinstance(raw_rows, list) or any(not isinstance(row, list) for row in raw_rows) or
            any(at(query, "context", key) != at(source.context, key) for key in ("act", "act_id", "floor", "room_type")) or
            (primary is not MISSING and at(query, "boss", "id") != at(primary, "id")) or
            (_coalesce(at(primary, "name")) is not MISSING and at(query, "boss", "name") != at(primary, "name"))
        ):
            raise ObservationProjectionError("map query disagrees with its decision")
        by_position = {position: node for node in nodes if (position := _coordinate(node)) is not None}
        icon_start = next((node for node in nodes if "ancient_icon_id" in node), None)
        has_markers = at(map_state, "value", "quest_markers", "state") == "known"
        checked: set[str] = set()

        def match_node(row: Field) -> JSONObject | None:
            position = _coordinate(row)
            node = by_position.get(position) if position is not None else None
            if node is None or at(row, "type") != node["kind"] or (
                any(at(row, key) != at(node, key) for key in ("quest_marker_visible", "ancient_icon_id"))
            ):
                return None
            if has_markers:
                checked.add(required_string(at(node, "ref"), "map node reference"))
            return node

        for row_group in raw_rows:
            for row in _array(row_group):
                node = match_node(row)
                edges = at(row, "children")
                if node is None or not isinstance(edges, list) or any(at(row, key) != node[key] for key in ("visited", "current")):
                    raise ObservationProjectionError("map query node disagrees with its decision")
                refs: list[Field] = []
                for child in edges:
                    position = _coordinate(child)
                    refs.append(at(by_position.get(position), "ref") if position is not None else MISSING)
                if refs != node["children"]:
                    raise ObservationProjectionError("map query edge disagrees with its decision")
        for field in ("boss", "second_boss"):
            boss = _coalesce(at(query, field))
            if boss is not MISSING:
                node = match_node(boss)
                if node is None or _encounter(node) != at(boss, "id"):
                    raise ObservationProjectionError("map query boss disagrees with its decision")
        if has_markers or icon_start is not None or "start" in query:
            start = match_node(at(query, "start"))
            if start is None or icon_start is not None and icon_start != start:
                raise ObservationProjectionError("map query start disagrees with its decision")
        if has_markers and len(checked) != len(nodes):
            raise ObservationProjectionError("map query quest marker coverage disagrees with its decision")

    primary_node = next((node for node in nodes if at(primary, "id") is not MISSING and _encounter(node) == at(primary, "id")), None)
    details: list[tuple[JSONObject, JSONValue]] = []
    for node, name in (
        (_coalesce(at(query, "boss"), primary_node), _coalesce(at(query, "boss", "name"), at(primary, "name"))),
        (at(query, "second_boss"), _coalesce(at(query, "second_boss", "name"))),
    ):
        if name is not MISSING:
            position = _coordinate(node)
            subject: JSONObject = ({"kind": "map_node", "position": {"row": position[0], "col": position[1]}}
                                   if position is not None else {"kind": "map"})
            details.append((subject, name))
    return details


def _object_subject(row: Mapping[str, JSONValue]) -> JSONObject:
    return {"kind": "object", "key": required_string(at(row, "ref"), "inspection reference")}


def _tooltip(subject: JSONObject, tips: list[JSONValue], source: str | None = None, complete: Field = MISSING) -> JSONObject:
    detail: JSONObject = {"kind": "tooltip", "subject": subject, "tips": tips}
    if source is not None:
        detail["source"] = source
    if complete is not MISSING:
        detail["complete"] = complete
    return detail


def _face_content(title: Field, description: Field) -> JSONValue:
    return _face(title, description).get("value", _inline({"title": absent(), "description": absent(), "notes": absent()}))


def _checked_text_tip(row: JSONObject, error: str, *, require_words: bool = True) -> JSONObject:
    for field in ("title", "description"):
        value = at(row, field)
        if not isinstance(value, str) or (require_words and not value.strip()) or public_text(value) == absent():
            raise ObservationProjectionError(error)
    return {"kind": "text", "content": _face_content(at(row, "title"), at(row, "description"))}


def _native_tips(raw: Field) -> list[JSONValue]:
    batch = json_object(raw, "native public tips")
    complete = batch.get("complete")
    if batch.keys() != {"complete", "items"} or not isinstance(complete, bool):
        raise ObservationProjectionError("invalid native event option focus or public tips")
    details: list[JSONValue] = []
    for row in object_rows(at(batch, "items"), "native public tip rows"):
        kind = row.get("kind")
        if kind == "card":
            card = json_object(at(row, "card"), "native public card tip")
            allowed = {"kind", "card_type", "rarity", "target_type", "upgrade", "cost_kind", "cost",
                       "star_cost_kind", "star_cost", "keywords", "replay_count", "name", "description"}
            if row.keys() != {"kind", "card"} or not card.keys() <= allowed or (
                not re.fullmatch(r"CARD\.[A-Z0-9_]+", _string(at(card, "kind"))) or any(
                    (value is not None or complete) and (not isinstance(value, str) or "{" in value)
                    for value in (at(card, "name"), at(card, "description"))
                )
            ):
                raise ObservationProjectionError("invalid native event option card tip")
            details.append({"kind": "card", "card": _detached_card_facts(card)})
            continue
        model = kind in ("potion", "relic")
        allowed = {"kind", "title", "description", "model_id"} if model else {"kind", "title", "description"}
        definition = at(row, "model_id")
        if not row.keys() <= allowed or (not model and kind != "text") or (
            model and not re.fullmatch(rf"{str(kind).upper()}\.[A-Z0-9_]+", _string(definition))
        ) or ("description" not in row and (complete or not model and "title" not in row)):
            raise ObservationProjectionError("invalid native event option text or object tip")
        for field in ("title", "description"):
            if field in row and (not isinstance(row[field], str) or "{" in _string(row[field])):
                raise ObservationProjectionError("invalid native event option tip content")
        tip: JSONObject = {"kind": kind, "content": _face_content(at(row, "title"), at(row, "description"))}
        if model and definition is not MISSING:
            tip["definition"] = known(definition)
        details.append(tip)
    return details


def _potion_tip(batch: Field, subject: JSONObject, definition: Field, surface: str) -> JSONObject:
    items = _array(at(batch, "items"))
    main = items[0] if items else None
    if at(main, "kind") != "potion" or at(main, "model_id") != definition or (
        at(batch, "complete") is True and not isinstance(at(main, "title"), str)
    ):
        raise ObservationProjectionError(f"unbound native potion {surface} hover")
    tips = _native_tips(batch)
    if any(at(tip, "kind") not in ("card", "text") for tip in tips[1:]):
        raise ObservationProjectionError(f"invalid native potion {surface} extra tip")
    return _tooltip(subject, tips, f"potion_{surface}_hover", at(batch, "complete"))


def _relic_title(row: Mapping[str, JSONValue], *, reward: bool) -> Field:
    if "inspection_title" not in row:
        return MISSING
    title = json_object(at(row, "inspection_title"), "native relic inspection title")
    key, raw = title.get("key"), title.get("text")
    if title.keys() != {"key", "text"} or not isinstance(key, str) or not isinstance(raw, str) or (
        not raw.strip() or raw == key or any(ord(ch) < 32 or ord(ch) == 127 for ch in raw) or public_text(raw) == absent()
    ):
        raise ObservationProjectionError("invalid native relic inspection title")
    wax = "TOY_BOX.waxRelicPrefix"
    glass = {f"SEA_GLASS.{name}.title" for name in ("DEFECT", "IRONCLAD", "NECROBINDER", "REGENT", "SILENT")}
    if reward:
        supported = row.get("kind") == "relic" and key == wax and re.fullmatch(r"RELIC\.[A-Z0-9_]+", _string(at(row, "model_id")))
    elif row.get("kind") == "RELIC.SEA_GLASS":
        supported = key in glass
    else:
        supported = row.get("wax") is True and key == wax
    if not supported:
        raise ObservationProjectionError("invalid native relic inspection title source")
    return raw


def _shop_relic(offer: JSONObject, raw: Field, subject: JSONObject) -> list[JSONValue]:
    inspection = json_object(raw, "native shop relic inspection")
    visibility, rarity = inspection.get("visibility"), inspection.get("rarity")
    allowed = {"offer_ref", "model_id", "visibility", "title", "description", "rarity", "tips"}
    rarities = ("None", "Starter", "Common", "Uncommon", "Rare", "Shop", "Event", "Ancient")
    valid_rarity = rarity in rarities if visibility == "visible" else "rarity" not in inspection
    if not inspection.keys() <= allowed or inspection.get("offer_ref") != offer.get("ref") or (
        inspection.get("model_id") != offer.get("definition_id") or not valid_rarity or
        visibility not in ("visible", "locked", "undiscovered") or (visibility == "undiscovered" and "tips" in inspection)
    ):
        raise ObservationProjectionError("invalid native shop relic inspection")
    if any(key in inspection and not isinstance(inspection[key], str) for key in ("title", "description")):
        raise ObservationProjectionError("invalid native shop relic inspection text")
    relic: JSONObject = {"visibility": visibility}
    if visibility == "visible":
        relic["rarity"] = rarity
    facts: list[JSONValue] = [{"kind": "detail", "subject": subject,
                             "content": _face_content(at(inspection, "title"), at(inspection, "description")),
                             "shop_relic": relic}]
    if "tips" in inspection:
        tips: list[JSONValue] = []
        for row in object_rows(at(inspection, "tips"), "native shop relic tips"):
            if len(row) != 2:
                raise ObservationProjectionError("invalid native shop relic tip")
            tips.append(_checked_text_tip(row, "invalid native shop relic tip", require_words=False))
        facts.append(_tooltip(subject, tips, "shop_relic_preview"))
    return facts


def _inspections(
    source: _Observation, scene_type: str, top_boss: JSONObject | None, shelves: _Shelves,
    bosses: Sequence[tuple[JSONObject, JSONValue]],
    *, model_view: bool,
) -> JSONObject:
    frame, wire = source.frame, source.wire
    if "potion_hover_tips" in frame or "potion_hover_tips" in wire or any(
        at(row, "potion_hover_tips") is not MISSING for row in _array(at(frame, "choices"))
    ):
        raise ObservationProjectionError("potion offer hover belongs to its authoritative offer row")
    details: list[JSONValue] = []

    def detail(subject: JSONObject, title: Field, description: Field = MISSING) -> None:
        if model_view:
            return
        content = at(_face(title, description), "value")
        if content is not MISSING:
            details.append({"kind": "detail", "subject": subject, "content": content})

    def display_detail(subject: JSONObject, row: Field) -> None:
        detail(subject, at(row, "name"), at(row, "description"))

    page = at(wire, "event_page")
    if page is not MISSING:
        detail({"kind": "scene"}, at(page, "title"), at(page, "description"))
    elif scene_type == "event":
        detail({"kind": "scene"}, at(frame, "event_name"), at(frame, "description"))
    detail({"kind": "player"}, at(source.player, "name"))
    detail({"kind": "map"}, at(source.context, "act_name"))
    for subject, name in bosses:
        detail(subject, name)
    if not model_view:
        content = at(_face(at(top_boss, "title"), at(top_boss, "description")), "value")
        if content is not MISSING:
            details.append(_tooltip({"kind": "top_bar_boss"}, [{"kind": "text", "content": content}]))

    displayed_relics = _array(at(source.player, "relics"))
    for index, relic in enumerate(source.public_entity_rows("relics", "relics")):
        display = displayed_relics[index] if index < len(displayed_relics) else None
        title, shown = _relic_title(relic, reward=False), _coalesce(at(display, "name"))
        if title is not MISSING and shown is not MISSING and title != shown:
            raise ObservationProjectionError("conflicting native relic inspection titles")
        detail({"kind": "relic", "index": index}, _when_present(title, at(display, "name")), at(display, "description"))
    if scene_type == "rewards":
        for reward in source.public_entity_rows("rewards", "rewards"):
            subject = _object_subject(reward)
            title = _relic_title(reward, reward=True)
            if title is not MISSING:
                detail(subject, title)
            if "potion_hover_tips" in reward:
                if source.recovered or reward.get("kind") != "potion":
                    raise ObservationProjectionError("unbound native potion reward hover")
                details.append(_potion_tip(reward["potion_hover_tips"], subject, at(reward, "model_id"), "reward"))

    displayed_potions = _indexed(_object_rows(at(source.player, "potions"), "displayed potions"))
    if any("holder_hover_tips" in row for row in displayed_potions.values()):
        raise ObservationProjectionError("potion hover tips belong to the authoritative holder row")
    holders = tuple(source.public_entity_rows("potions", "potion holders"))
    battle = scene_type == "combat" and source.phase == "combat_play" and wire.get("combat_pile_inspection") == "available"
    on_map = scene_type == "map" and source.phase == "map_select" and source.context.get("room_type") == "Map" and any(
        at(row, "command", "action") == "select_map_node" for row in _array(at(wire, "legal_actions"))
    )
    for index, holder in enumerate(holders):
        subject = _object_subject(holder)
        display = _display(displayed_potions, holder)
        if source.model_columns is None and display is not None and at(display, "slot") != at(holder, "slot"):
            raise ObservationProjectionError("potion display references a different slot")
        display_detail(subject, display)
        batch = at(holder, "holder_hover_tips")
        if batch is MISSING:
            continue
        slot, capacity = integer(at(holder, "slot")), integer(at(source.player, "max_potion_count"))
        if not (battle or on_map) or source.recovered or display is None or (
            slot is None or capacity is None or not 0 <= slot < capacity
            or not re.fullmatch(r"POTION\.[A-Z0-9_]+", _string(at(holder, "kind")))
            or any(index != position and any(at(row, key) == at(holder, key) for key in ("ref", "slot", "index"))
                   for position, row in enumerate(holders))
        ):
            raise ObservationProjectionError("unbound native potion holder hover tips")
        tips = _native_tips(batch)
        if any(at(tip, "kind") not in ("card", "text") for tip in tips):
            raise ObservationProjectionError("invalid native potion holder tip type")
        details.append(_tooltip(subject, tips, "potion_holder_hover", at(batch, "complete")))

    choices = tuple(source.public_entity_rows("choices", "choice inspections"))
    if shelves:
        for choice in choices:
            kind, index = _string(at(choice, "offer_kind")), integer(at(choice, "index"))
            display = shelves.get(kind, {}).get(index) if kind in ("relic", "potion") and index is not None else None
            if display is not None:
                subject = _object_subject(choice)
                display_detail(subject, display)
                if "relic_inspection" in display:
                    details.extend(_shop_relic(choice, display["relic_inspection"], subject))

    if source.active_combat:
        _enemy_inspections(source, details, display_detail)
    _orb_inspections(source, details, display_detail)

    option_display = _indexed(_object_rows(at(frame, "options"), "displayed options")) if scene_type == "event" else {}
    for choice in choices:
        if "potion_hover_tips" in choice:
            index = integer(at(choice, "index"))
            stocked = index is not None and at(shelves.get("potion", {}).get(index), "is_stocked") is True
            if scene_type != "shop" or source.phase != "shop" or source.context.get("room_type") != "Shop" or (
                source.recovered or choice.get("offer_kind") != "potion" or not stocked
            ):
                raise ObservationProjectionError("unbound native potion shop hover")
            details.append(_potion_tip(choice["potion_hover_tips"], _object_subject(choice), at(choice, "definition_id"), "shop"))
        batch = at(choice, "hover_tips")
        if batch is not MISSING:
            event = _string(at(page, "event_id"))
            page_key = _string(at(page, "page_key"))
            if scene_type != "event" or choice.get("enabled") is not True or choice.get("action") != "choose_option" or (
                choice.get("argument") != "option_index" or not event or not page_key or event != choice.get("event_id")
                or page_key != choice.get("page_key") or event == "EVENT.THE_ARCHITECT"
                or page_key == "ABANDON_RUN_CONFIRMATION.header"
            ):
                raise ObservationProjectionError("invalid native event option focus")
            details.append(_tooltip(_object_subject(choice), _native_tips(batch), "event_option_focus", at(batch, "complete")))
        if "lethal_warning" in choice and scene_type != "event":
            raise ObservationProjectionError("event button warning outside event")
        if _coalesce(at(choice, "event_id")) is MISSING:
            continue
        display = _display(option_display, choice)
        display_key = _coalesce(at(display, "text_key"))
        if display_key is not MISSING and display_key != at(choice, "option_key"):
            raise ObservationProjectionError("event option identity does not match its display")
        if display is not None and at(display, "lethal_warning") != at(choice, "lethal_warning"):
            raise ObservationProjectionError("conflicting native event button warning")
        if model_view:
            continue
        title = _when_present(_coalesce(at(choice, "title")), at(display, "title"))
        description = _when_present(_coalesce(at(choice, "description")), at(display, "description"))
        content = at(_face(title, description), "value")
        if content is not MISSING:
            details.append({"kind": "detail", "subject": _object_subject(choice), "content": _strip_event_echo(content, choice)})
    return known(details) if details else absent()


def _strip_event_echo(content: JSONValue, choice: JSONObject) -> JSONValue:
    option = _authentic_option(choice)
    if (option, "description") not in _EVENT_ECHOES:
        return content
    text = _object(at(content, "value")).copy()
    for field in ("title", "description"):
        pattern = _EVENT_ECHOES.get((option, field))
        if pattern is not None and any(
            at(row, "kind") == "text" and re.search(pattern, _string(at(row, "text"))) for row in _array(at(text, field, "value"))
        ):
            text[field] = absent()
    return _inline(text)


type DisplayDetail = Callable[[JSONObject, Field], None]


def _enemy_inspections(source: _Observation, details: list[JSONValue], display_detail: DisplayDetail) -> None:
    frame = source.frame
    displayed = _indexed(_object_rows(at(frame, "enemies"), "displayed enemies"))
    owners: dict[str, tuple[JSONObject, Field]] = {"player": ({"kind": "player"}, at(frame, "player_powers"))}
    intent_types = ("Attack", "Buff", "Debuff", "Defend", "Escape", "Heal", "Summon", "Sleep",
                    "Stun", "StatusCard", "CardDebuff", "DeathBlow", "Unknown")
    for position, row in enumerate(source.public_entity_rows("enemies", "enemy publication")):
        ref = required_string(at(row, "ref"), "enemy reference")
        display = _display(displayed, row)
        display_detail(_object_subject(row), display)
        if ref in owners:
            raise ObservationProjectionError("duplicate native enemy reference")
        owners[ref] = ({"kind": "creature", "key": ref}, at(display, "powers"))
        for index, intent in enumerate(_object_rows(at(row, "intents"), "native intents")):
            if "hover_tip" not in intent:
                continue
            if source.phase != "combat_play" or source.recovered or integer(at(row, "index")) != position:
                raise ObservationProjectionError("unbound native intent hover")
            tip = json_object(at(intent, "hover_tip"), "native intent hover")
            tips: list[JSONValue]
            if tip.get("state") == "none":
                if intent.get("type") != "Hidden" or len(tip) != 1:
                    raise ObservationProjectionError("invalid empty native intent hover")
                tips = []
            elif tip.get("state") == "visible" and intent.get("type") in intent_types and len(tip) == 3:
                tips = [_checked_text_tip(tip, "invalid visible native intent hover")]
            else:
                raise ObservationProjectionError("invalid visible native intent hover")
            details.append(_tooltip({"kind": "intent", "enemy": ref, "index": index}, tips, "intent_hover"))
    osty = at(frame, "osty")
    ref = at(osty, "ref")
    if isinstance(ref, str) and any(
        at(row, "ref") == ref and at(row, "kind") == "MONSTER.OSTY" for row in source.public_entity_rows("pets", "pets")
    ):
        display_detail({"kind": "object", "key": ref}, osty)
    indices: Counter[str] = Counter()
    for power in source.public_entity_rows("effects", "power effects"):
        owner = _string(at(power, "owner"))
        if owner in owners:
            subject, rows = owners[owner]
            index = indices[owner]
            indices[owner] += 1
            if isinstance(rows, list) and index < len(rows):
                display_detail({"kind": "power", "owner": subject, "index": index}, rows[index])


def _orb_inspections(source: _Observation, details: list[JSONValue], display_detail: DisplayDetail) -> None:
    frame, wire = source.frame, source.wire
    empty = "empty_orb_slot_hover_tip"
    orbs = tuple(source.public_entity_rows("orbs", "published orbs"))
    presentation = {"hover_tip", "numeric_labels"}
    if empty in frame or any(presentation & _object(row).keys() for row in _array(at(frame, "orbs"))):
        raise ObservationProjectionError("orb presentation belongs to the authoritative combat publication")
    if empty in wire or any(presentation & row.keys() for row in orbs):
        hand_peek = source.phase == "card_select" and at(wire, "prompt", "kind") == "card_select" and (
            at(wire, "prompt", "selection_ui") == "hand" and wire.get("combat_pile_inspection") == "available"
        )
        capacity = integer(at(wire, "orb_slots"))
        if not source.active_combat or not (source.phase == "combat_play" or hand_peek) or source.recovered or (
            not source.has_entity_rows("orbs") or capacity is None or capacity < len(orbs)
            or (empty in wire and capacity == len(orbs))
        ):
            raise ObservationProjectionError("unbound native orb presentation")
        labels = {"ORB.LIGHTNING_ORB": "passive", "ORB.FROST_ORB": "passive", "ORB.GLASS_ORB": "passive",
                  "ORB.DARK_ORB": "passive_and_evoke", "ORB.PLASMA_ORB": "none"}
        refs: set[str] = set()
        for index, row in enumerate(orbs):
            ref = _string(at(row, "ref"))
            if integer(at(row, "position")) != index or not ref or ref in refs:
                raise ObservationProjectionError("invalid native orb slot binding")
            refs.add(ref)
            if presentation & row.keys() and labels.get(_string(at(row, "kind"))) != at(row, "numeric_labels"):
                raise ObservationProjectionError("invalid native orb numeric labels")
    if not source.active_combat:
        return
    displayed = _indexed(_object_rows(at(frame, "orbs"), "displayed orbs"))

    def add_tip(subject: JSONObject, raw: Field) -> None:
        tip = json_object(raw, "native orb hover tip")
        if len(tip) != 2:
            raise ObservationProjectionError("invalid native orb hover tip")
        details.append(_tooltip(subject, [_checked_text_tip(tip, "invalid native orb hover tip")], "orb_hover"))

    for orb in orbs:
        index = integer(at(orb, "position"))
        if index is None:
            raise ObservationProjectionError("missing orb position")
        subject: JSONObject = {"kind": "orb", "index": index}
        if "hover_tip" in orb:
            add_tip(subject, orb["hover_tip"])
        else:
            display_detail(subject, displayed.get(index))
    if empty in wire:
        add_tip({"kind": "resource", "resource": "orb_slots"}, wire[empty])
