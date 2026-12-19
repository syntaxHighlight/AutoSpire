"""Declarative vocabulary policy loading and fail-fast schema validation."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from autospire.config import read_config
from autospire.json_types import JSONObject, JSONValue, json_object

DEFAULT_VOCAB_POLICY = Path("configs/vocab/default.yaml")

_TOP_KEYS = frozenset(("schemaVersion", "mechanisms", "numeric", "kinds", "flags", "enums"))
_MECHANISM_KEYS = frozenset(("enabled", "reviewFile"))
_NUMERIC_KEYS = frozenset((
    "defaultTransform", "scaledLogDivisor", "linearFields", "naFields", "unknownFields",
    "anchors", "profiles", "fields",
))
_SCALAR_TRANSFORMS = frozenset(("linear", "signed_log", "scaled_signed_log"))


@dataclass(frozen=True, slots=True)
class MechanismPolicy:
    enabled: bool
    review_file: Path


@dataclass(frozen=True, slots=True)
class NumericPolicy:
    fields: tuple[str, ...]
    default_transform: str
    scaled_log_divisor: float
    linear_fields: frozenset[str]
    na_fields: frozenset[str]
    unknown_fields: frozenset[str]
    anchors: dict[str, tuple[float, ...]]
    field_profiles: dict[str, str]

    def transform_for(self, field: str) -> str:
        if field in self.linear_fields:
            return "linear"
        if (profile := self.field_profiles.get(field)) is not None:
            return f"two_hot:{profile}"
        return self.default_transform


@dataclass(frozen=True, slots=True)
class VocabularyPolicy:
    mechanisms: MechanismPolicy
    numeric: NumericPolicy
    kinds: tuple[str, ...]
    flags: tuple[str, ...]
    enums: dict[str, tuple[str, ...]]


def _require_exact_keys(mapping: JSONObject, expected: frozenset[str], context: str) -> None:
    keys = set(mapping)
    if missing := sorted(expected - keys):
        raise ValueError(f"{context}: missing required keys {missing}")
    if extra := sorted(keys - expected):
        raise ValueError(f"{context}: unexpected keys {extra}")


def _string_list(value: JSONValue, context: str, *, allow_empty: bool = False) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{context}: expected a list of strings")
    if not allow_empty and not value:
        raise ValueError(f"{context}: list must not be empty")
    items: list[str] = []
    seen: set[str] = set()
    for entry in value:
        if not isinstance(entry, str) or not entry:
            raise ValueError(f"{context}: entries must be non-empty strings")
        if entry in seen:
            raise ValueError(f"{context}: duplicate entry {entry!r}")
        seen.add(entry)
        items.append(entry)
    return tuple(items)


def _positive_finite(value: JSONValue, context: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{context}: expected a positive finite number")
    number = float(value)
    if not isfinite(number) or number <= 0.0:
        raise ValueError(f"{context}: expected a positive finite number")
    return number


def _parse_anchors(raw: JSONValue) -> dict[str, tuple[float, ...]]:
    mapping = json_object(raw, "numeric.anchors")
    anchors: dict[str, tuple[float, ...]] = {}
    for name, entries in mapping.items():
        if not name:
            raise ValueError("numeric.anchors: profile name must be non-empty")
        if not isinstance(entries, list) or len(entries) < 2:
            raise ValueError(f"numeric.anchors.{name}: must contain at least 2 ascending values")
        values: list[float] = []
        for entry in entries:
            if isinstance(entry, bool) or not isinstance(entry, (int, float)) or not isfinite(float(entry)):
                raise ValueError(f"numeric.anchors.{name}: values must be finite numbers")
            values.append(float(entry))
        if any(a >= b for a, b in zip(values, values[1:], strict=False)):
            raise ValueError(f"numeric.anchors.{name}: values must be strictly ascending")
        anchors[name] = tuple(values)
    return anchors


def _parse_mechanisms(raw: JSONValue) -> MechanismPolicy:
    mapping = json_object(raw, "mechanisms")
    _require_exact_keys(mapping, _MECHANISM_KEYS, "mechanisms")
    enabled = mapping["enabled"]
    review_file = mapping["reviewFile"]
    if not isinstance(enabled, bool):
        raise ValueError("mechanisms.enabled: expected a boolean")
    if not isinstance(review_file, str) or not review_file:
        raise ValueError("mechanisms.reviewFile: expected a non-empty path string")
    return MechanismPolicy(enabled=enabled, review_file=Path(review_file))


def _parse_numeric(raw: JSONValue) -> NumericPolicy:
    mapping = json_object(raw, "numeric")
    _require_exact_keys(mapping, _NUMERIC_KEYS, "numeric")
    default_transform = mapping["defaultTransform"]
    if not isinstance(default_transform, str) or default_transform not in _SCALAR_TRANSFORMS:
        raise ValueError(f"numeric.defaultTransform: unsupported transform {default_transform!r}")
    divisor = _positive_finite(mapping["scaledLogDivisor"], "numeric.scaledLogDivisor")
    fields = _string_list(mapping["fields"], "numeric.fields")
    known_fields = set(fields)
    linear_fields = frozenset(_string_list(mapping["linearFields"], "numeric.linearFields", allow_empty=True))
    na_fields = frozenset(_string_list(mapping["naFields"], "numeric.naFields", allow_empty=True))
    unknown_fields = frozenset(_string_list(mapping["unknownFields"], "numeric.unknownFields", allow_empty=True))
    anchors = _parse_anchors(mapping["anchors"])

    profiles_raw = json_object(mapping["profiles"], "numeric.profiles")
    field_profiles: dict[str, str] = {}
    for profile, raw_fields in profiles_raw.items():
        if profile not in anchors:
            raise ValueError(f"numeric.profiles.{profile}: unknown anchor profile")
        for field in _string_list(raw_fields, f"numeric.profiles.{profile}", allow_empty=True):
            if field in field_profiles:
                raise ValueError(f"numeric.profiles: field {field!r} assigned to multiple profiles")
            if field in linear_fields:
                raise ValueError(f"numeric.profiles: field {field!r} cannot be both linear and two_hot")
            field_profiles[field] = profile

    for group_name, group in (
        ("numeric.linearFields", linear_fields),
        ("numeric.naFields", na_fields),
        ("numeric.unknownFields", unknown_fields),
        ("numeric.profiles", field_profiles.keys()),
    ):
        if unknown := sorted(f for f in group if not f.startswith("stats.") and f not in known_fields):
            raise ValueError(f"{group_name}: unknown non-stat fields {unknown}")

    return NumericPolicy(
        fields=fields,
        default_transform=default_transform,
        scaled_log_divisor=divisor,
        linear_fields=linear_fields,
        na_fields=na_fields,
        unknown_fields=unknown_fields,
        anchors=anchors,
        field_profiles=field_profiles,
    )


def parse_vocab_policy(raw: JSONObject) -> VocabularyPolicy:
    _require_exact_keys(raw, _TOP_KEYS, "vocab policy")
    if type(raw["schemaVersion"]) is not int or raw["schemaVersion"] != 1:
        raise ValueError(f"vocab policy: unsupported schemaVersion {raw['schemaVersion']!r}")
    mechanisms = _parse_mechanisms(raw["mechanisms"])
    numeric = _parse_numeric(raw["numeric"])
    kinds = _string_list(raw["kinds"], "kinds")
    flags = _string_list(raw["flags"], "flags")
    enums_raw = json_object(raw["enums"], "enums")
    enums = {name: _string_list(values, f"enums.{name}") for name, values in enums_raw.items()}
    if overlap := sorted(set(flags) & enums.keys()):
        raise ValueError(f"vocab policy: flags and enums overlap on {overlap}")
    return VocabularyPolicy(mechanisms=mechanisms, numeric=numeric, kinds=kinds, flags=flags, enums=enums)


def load_vocab_policy(repository: Path, path: Path = DEFAULT_VOCAB_POLICY) -> VocabularyPolicy:
    resolved = path if path.is_absolute() else repository / path
    return parse_vocab_policy(read_config(resolved))
