"""Validate native definition profiles against the reviewed build metadata."""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Self

from autospire.identity import canonical_json, content_id, digest_bytes, is_content_id
from autospire.json_types import JSONObject, JSONValue
from autospire.observation import (
    MISSING,
    ObservationProjectionError,
    absent,
    at,
    exact_decimal,
    inapplicable,
    integer,
    known,
    parameter,
    unknown,
)
from autospire.structural_diff import utf16_key

GAME_BUILD = "24724944"
_REVIEWED_MANIFEST = "8c2d678471e043b0fb4a412ccda00623fcc71b8dea62d1010541835be217a60f"
_ORIGINAL_GAME = "9cb4f1ad8c9f284aa8fec3122ffd6d780bbf543d875c817abdd12ff63fbf12b4"
_PATCHED_GAME = "6e142d54e4abc39298b7f5df292905c4ef4c261d6b51afbde90e61f447c05711"
_STATES = ("known", "unknown", "not_applicable")
_CANONICAL_KINDS = {"CARD", "ENCHANTMENT", "EVENT", "POTION", "POWER", "RELIC"}


class CatalogError(ValueError):
    def __init__(self, detail: str) -> None:
        super().__init__(f"Invalid CLI definition catalog: {detail}")


@dataclass(frozen=True, slots=True)
class CatalogSources:
    categories: bytes
    inventory: bytes
    parameter_sources: bytes
    mechanism_tags: bytes

    @classmethod
    def read(cls, repository: Path) -> Self:
        data = repository / "data"
        static = data / "static"
        return cls((data / "catalog-24724944.json").read_bytes(), (static / "definition-inventory.json").read_bytes(),
                   (static / "native-parameter-sources.json").read_bytes(), (static / "reviewed-mechanism-tags-24724944.json").read_bytes())


@dataclass(frozen=True, slots=True)
class RuntimeIdentity:
    engine_sha256: str
    game_sha256: str
    progress_profile: JSONObject | None
    frame: JSONObject

    @classmethod
    def read(cls, value: object) -> Self:
        raw = _object(value, "runtime identity")
        engine, game = at(raw, "headless", "sha256"), at(raw, "game", "sha256")
        if not isinstance(engine, str) or not isinstance(game, str) or not is_content_id(engine) or not is_content_id(game):
            raise CatalogError("missing runtime assembly hashes")
        profile = None
        if "progress_profile" in raw:
            profile = _object(raw["progress_profile"], "starting progress profile")
            source = profile.get("source")
            if not (source == "isolated_default" and profile.keys() == {"source"} or (
                source == "native_progress_copy" and profile.keys() == {"source", "sha256"} and is_content_id(profile["sha256"])
            )):
                raise CatalogError("invalid starting progress profile")
        return cls(engine, game, profile, raw)


@dataclass(frozen=True, slots=True)
class DefinitionCatalog:
    id: str
    record: JSONObject
    runtime_identity: RuntimeIdentity
    canonical_card_parameters: dict[str, JSONValue]
    canonical_card_parameters_id: str
    source_id: str

    @property
    def catalog(self) -> JSONObject:
        return self.record


def _object(value: object, subject: str) -> JSONObject:
    if not isinstance(value, dict):
        raise CatalogError(f"invalid {subject}")
    return value


def _text(value: object, subject: str) -> str:
    if not isinstance(value, str) or not value:
        raise CatalogError(f"missing or invalid {subject}")
    return value


def _digest(value: object, subject: str) -> str:
    digest = _text(value, subject)
    if not is_content_id(digest):
        raise CatalogError(f"invalid {subject}")
    return digest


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


@dataclass(frozen=True, slots=True)
class _ParameterSources:
    id: str
    types: set[str]
    game_sha256: str
    inventory_sha256: str
    decompiled_sha256: str


def _parameters_manifest(data: bytes) -> _ParameterSources:
    raw = _json(data, "parameter source manifest")
    if raw.get("schema") != "autospire-native-parameter-sources-v1" or raw.get("game_build") != GAME_BUILD or raw.get("unresolved") != []:
        raise CatalogError("parameter source manifest build or coverage")
    emitters = _strings(raw.get("emitter_paths"), "parameter emitter paths")
    types = _strings(raw.get("native_dynamic_types"), "native dynamic types")
    sources = _index(raw.get("sources"), "path", "parameter source")
    inventory = _object(raw.get("type_inventory"), "parameter type inventory")
    whole_game = "vendor/sts2-cli/lib/sts2.dll"
    whole_inventory = _text(inventory.get("canonical_source"), "canonical type inventory source")
    decompiled = _text(inventory.get("native_source"), "decompiled type inventory source")
    _text(inventory.get("rule"), "type inventory rule")
    _text(raw.get("coverage_kind"), "parameter coverage kind")
    if not emitters or not types or not emitters | {whole_game, whole_inventory, decompiled} <= sources.keys():
        raise CatalogError("parameter emitter or type inventory is missing its source")
    hashes: dict[str, str] = {}
    for path, row in sources.items():
        symbols = _strings(row.get("symbols"), "source symbols")
        hashes[path] = _digest(row.get("sha256"), "parameter source digest")
        if not symbols and path not in (whole_game, whole_inventory):
            raise CatalogError("missing parameter source symbols")
    producers = _index(raw.get("producers"), "id", "parameter producer")
    scopes = {"canonical", "instance_base", "instance", "untargeted_preview", "targeted_preview"}
    for identity, rule in producers.items():
        scope = _strings(rule.get("scopes"), "parameter scope")
        if not scope or not scope <= scopes or rule.get("binding_rule") != "producer_type_name" or (
            (rule.get("key_rule"), rule.get("type_rule")) not in (
                ("dynamic_var_name", "dynamic_var"), ("current_visible_locstring_key", "localization_value"))
        ):
            raise CatalogError(f"unsupported parameter producer rule {identity}")
    canonical = producers.get("sts2.dynamic_vars", {})
    if "canonical" not in _strings(canonical.get("scopes"), "canonical parameter scopes") or canonical.get("type_rule") != "dynamic_var":
        raise CatalogError("missing canonical DynamicVar source rule")
    for row in _index(raw.get("generic_dynamic_types"), "definition", "generic dynamic type").values():
        _text(row.get("argument_base"), "generic dynamic type rule")
    for row in _index(raw.get("name_sources"), "rule", "parameter name source").values():
        _text(row.get("description"), "parameter name source")
        if not _strings(row.get("symbols"), "parameter name source symbols"):
            raise CatalogError("missing parameter name source symbols")
    for row in _index(raw.get("boundary_cases"), "case", "parameter boundary case").values():
        _text(row.get("status"), "parameter boundary case status")
        _text(row.get("reason"), "parameter boundary case reason")
    for name in ("number", "boolean", "audit_text", "calculated_base"):
        _text(at(raw, "value_rules", name), "parameter value rule")
    return _ParameterSources(digest_bytes(data), types, hashes[whole_game], hashes[whole_inventory], hashes[decompiled])


@dataclass(frozen=True, slots=True)
class _Accepted:
    tags: set[str]
    evidence: set[str]


def _reviewed_labels(
    data: bytes, ids: set[str], category_hash: str, parameters: _ParameterSources,
) -> tuple[list[str], dict[str, _Accepted]]:
    raw = _json(data, "reviewed mechanism labels")
    provenance = _object(raw.get("provenance"), "mechanism label provenance")
    if raw.get("schema") != "autospire-reviewed-mechanism-tags-v1" or raw.get("game_build") != GAME_BUILD or (
        provenance.get("catalog_sha256") != category_hash or provenance.get("native_source_sha256") != parameters.decompiled_sha256
    ):
        raise CatalogError("mechanism label provenance or build mismatch")
    _digest(provenance.get("source_bundle_sha256"), "mechanism source bundle")
    labels = at(raw, "vocabulary", "labels")
    codes = _index(labels, "code", "mechanism vocabulary")
    if labels is MISSING or digest_bytes(canonical_json(labels)) != provenance.get("vocabulary_sha256"):
        raise CatalogError("mechanism vocabulary digest mismatch")
    positions: dict[int, str] = {}
    for code, row in codes.items():
        position = integer(at(row, "id"))
        if position is None or position in positions:
            raise CatalogError("invalid mechanism vocabulary positions")
        positions[position] = code
    if not positions or positions.keys() != set(range(len(codes))):
        raise CatalogError("invalid mechanism vocabulary positions")
    vocabulary = [positions[i] for i in range(len(positions))]
    reviewed = _strings(raw.get("reviewed_model_ids"), "reviewed model")
    if (outside := reviewed - ids):
        raise CatalogError(f"reviewed label model is outside the catalog: {min(outside, key=utf16_key)}")
    evidence_sources = _object(raw.get("evidence_sources"), "mechanism evidence sources")
    by_model: dict[str, _Accepted] = {}
    for entry in _rows(raw.get("accepted_labels"), "accepted labels"):
        model, code = _text(entry.get("model_id"), "accepted model"), _text(entry.get("code"), "accepted code")
        if model not in reviewed or code not in codes or not is_content_id(entry.get("result_id")):
            raise CatalogError("accepted label is outside the reviewed models or vocabulary")
        accepted = by_model.setdefault(model, _Accepted(set(), set()))
        if code in accepted.tags:
            raise CatalogError(f"duplicate accepted label {model}/{code}")
        accepted.tags.add(code)
        locators = _strings(entry.get("evidence"), "label evidence locator")
        if not locators:
            raise CatalogError("accepted label is missing evidence")
        for locator in locators:
            evidence = _object(evidence_sources.get(locator), f"label evidence {locator}")
            _text(evidence.get("origin"), f"label evidence origin {locator}")
            _text(evidence.get("role"), f"label evidence role {locator}")
            accepted.evidence.add(_digest(evidence.get("sha256"), f"label evidence digest {locator}"))
    return vocabulary, by_model


@dataclass(frozen=True, slots=True)
class _InventoryDefinition:
    kind: str
    canonical_state: str
    canonical_fields: dict[str, JSONObject]
    references: list[str]

    @classmethod
    def read(cls, definition: JSONObject, ids: set[str], identity: str) -> Self:
        kind = _text(definition.get("kind"), f"inventory kind for {identity}")
        rows = _rows(definition.get("fields"), f"inventory fields for {identity}")
        declaration = next((row for row in rows if row.get("key") == "native/canonical_variables"), None)
        position = integer(at(declaration, "status"))
        if position is None or not 0 <= position < len(_STATES):
            raise CatalogError(f"unknown inventory availability for {identity}")
        fields = _index([row for row in rows if isinstance(row.get("key"), str)
                         and str(row["key"]).startswith("native/variable/")], "key", "inventory canonical field")
        references = _strings(definition.get("direct_references"), f"direct reference for {identity}")
        if (outside := references - ids):
            raise CatalogError(f"unregistered direct reference {min(outside, key=utf16_key)}")
        return cls(kind, _STATES[position], fields, sorted(references, key=utf16_key))

    def verify(self, parameters: JSONObject, native_types: set[str], identity: str) -> None:
        state = parameters["state"]
        if (self.canonical_state == "not_applicable") != (state == "not_applicable"):
            raise CatalogError(f"canonical inventory applicability mismatch for {identity}")
        if state != "known":
            return
        rows = _rows(parameters["value"], "projected canonical parameters")
        if self.canonical_state == "known" and len(self.canonical_fields) != len(rows):
            raise CatalogError(f"canonical field set mismatch for {identity}")
        for row in rows:
            name = _text(row.get("native_name"), "canonical parameter name")
            native_type = _text(row.get("native_type"), "canonical parameter type")
            if native_type not in native_types:
                raise CatalogError(f"unreviewed native parameter type for {identity}")
            prior = self.canonical_fields.get("native/variable/" + name, {})
            if self.canonical_state == "known" and (
                prior.get("native_type") != native_type or prior.get("scope") != "canonical"
            ):
                raise CatalogError(f"canonical parameter identity mismatch for {identity}/{name}")
            if integer(at(prior, "status")) == 0 and at(row, "value", "state") == "known":
                actual = at(row, "value", "value", "value")
                if isinstance(actual, int):
                    actual = str(actual)
                if exact_decimal(at(prior, "value")) != actual:
                    raise CatalogError(f"canonical parameter value mismatch for {identity}/{name}")


def _canonical_parameters(kind: str, row: JSONObject) -> JSONObject:
    canonical = _object(row.get("canonical_variables"), "static profile variables")
    state = canonical.get("state")
    if kind not in _CANONICAL_KINDS:
        if state != "not_applicable":
            raise CatalogError("unexpected canonical definition parameters")
        return inapplicable()
    if state == "unknown":
        return unknown()
    if state != "known":
        raise CatalogError("invalid canonical parameter availability")
    fields = _index(canonical.get("value"), "name", "canonical parameter")
    result: list[JSONValue] = []
    for name in sorted(fields, key=utf16_key):
        field = fields[name]
        base = _object(field.get("base_value"), "canonical parameter value")
        availability = base.get("state")
        if availability not in ("known", "unknown"):
            raise CatalogError("invalid canonical parameter declaration")
        raw: JSONObject = {"namespace": "sts2.dynamic_vars", "field_key": name,
                           "native_type": _text(field.get("native_type"), "canonical parameter type"),
                           "availability": availability}
        if availability == "known":
            raw["value"] = _text(base.get("value"), "canonical exact decimal value")
        result.append(parameter(raw, "canonical"))
    return known(result)


def _native_fields(kind: str, fields: JSONObject, categories: dict[str, set[str]], ids: set[str]) -> JSONObject | None:
    def project(field: str, *, allowed: set[str] | None = None, collection: bool = False, mode: str = "") -> JSONObject:
        if field not in fields:
            return absent()
        raw = _object(fields[field], f"native {field} availability")
        state = raw.get("state")
        if state == "unknown":
            return unknown()
        if state == "not_applicable":
            return inapplicable()
        if state != "known" or "value" not in raw:
            raise CatalogError(f"invalid native field availability for {field}")
        value = raw["value"]
        if mode == "category":
            key = f"{kind.lower()}:{field}"
            if key not in categories:
                raise CatalogError(f"missing category {key}")
            allowed = categories[key]
        elif mode == "cost":
            raw_mode, amount = at(value, "mode"), at(value, "amount")
            fixed = integer(amount)
            if raw_mode == "fixed" and fixed is not None and 0 <= fixed < 2**31:
                return known({"kind": "fixed", "amount": fixed})
            if raw_mode in ("x", "none") and amount is None:
                return known({"kind": raw_mode})
            raise CatalogError("invalid native static cost")
        elif mode == "pools":
            pools = _strings(value, field)
            if not all(pool in ids and pool.startswith(kind + "_POOL.") for pool in pools):
                raise CatalogError(f"unsupported {field} value")
            return known(sorted(pools, key=utf16_key))
        if collection:
            values = _strings(value, field)
            if allowed is not None and not values <= allowed:
                raise CatalogError(f"unsupported {field} value")
            return known(sorted(values, key=utf16_key))
        if allowed is not None and (not isinstance(value, str) or value not in allowed):
            raise CatalogError(f"unsupported {field} value")
        return known(value)

    match kind:
        case "CARD":
            keywords = {"Exhaust", "Ethereal", "Innate", "Unplayable", "Retain", "Sly", "Eternal"}
            tags = {"Strike", "Defend", "Minion", "OstyAttack", "Shiv"}
            return {
                **{field: project(field, mode="category") for field in ("card_type", "rarity", "target_type")},
                **{field: project(field, mode="cost") for field in ("energy_cost", "star_cost")},
                "keywords": project("keywords", allowed=keywords, collection=True),
                "native_tags": project("tags", allowed=tags, collection=True), "pool_ids": project("pool_ids", mode="pools"),
            }
        case "POTION":
            return {"rarity": project("rarity", allowed={"None", "Common", "Uncommon", "Rare", "Event", "Token"}),
                    "target_type": project("target_type", mode="category"), "usage": project("usage", mode="category"),
                    "pool_ids": project("pool_ids", mode="pools")}
        case "RELIC":
            return {"rarity": project("rarity", allowed={"None", "Starter", "Common", "Uncommon", "Rare", "Shop", "Event", "Ancient"}),
                    "pool_ids": project("pool_ids", mode="pools")}
        case "POWER":
            return {"stack_type": project("stack_type", mode="category")}
        case _:
            return None


def build_definition_catalog(
    response: JSONObject, sources: CatalogSources, *, source_id: str | None = None, game_sha256: str | None = None,
) -> DefinitionCatalog:
    """Bind the native static response to the build, registry, parameters, and reviewed evidence."""
    try:
        return _build(response, sources, source_id, game_sha256)
    except ObservationProjectionError as error:
        raise CatalogError(str(error).removeprefix("Invalid CLI observation: ")) from error


def _build(response: JSONObject, sources: CatalogSources, source_id: str | None, game_sha256: str | None) -> DefinitionCatalog:
    labels_raw = _json(sources.categories, "category catalog")
    inventory_raw = _json(sources.inventory, "definition inventory")
    if labels_raw.get("schema") != "autospire-catalog-v1" or labels_raw.get("type") != "catalog" or labels_raw.get("game_build") != GAME_BUILD:
        raise CatalogError("category catalog build or schema")
    if inventory_raw.get("schema") != "wide-entity-design-source-inventory-v1" or not (
        is_content_id(inventory_raw.get("source_sha256"))
        and all(at(inventory_raw, "status_codes", str(index)) == state for index, state in enumerate(_STATES))
    ):
        raise CatalogError("definition inventory schema or availability codes")
    ids = _strings(labels_raw.get("model_ids"), "registered model")
    if not ids:
        raise CatalogError("empty model registry")
    inventory = _index(inventory_raw.get("definitions"), "model_id", "inventory definition")
    _require_same(ids, set(inventory), "definition inventory")
    categories = {name: _strings(value, f"category member {name}")
                  for name, value in _object(labels_raw.get("categories"), "categories").items()}
    manifest = _parameters_manifest(sources.parameter_sources)
    if manifest.inventory_sha256 != digest_bytes(sources.inventory):
        raise CatalogError("definition inventory digest does not match the manifest")
    vocabulary, labels = _reviewed_labels(sources.mechanism_tags, ids, digest_bytes(sources.categories), manifest)

    allowed = {manifest.game_sha256}
    if manifest.id == _REVIEWED_MANIFEST and manifest.game_sha256 == _PATCHED_GAME:
        allowed.add(_ORIGINAL_GAME)
    if game_sha256 is not None:
        if game_sha256 not in allowed:
            raise CatalogError("game SHA does not match the parameter manifest")
        allowed = {game_sha256}
    if response.get("type") != "static_catalog" or response.get("schema") != "autospire-native-static-catalog-v1" or (
        response.get("game_build") != GAME_BUILD
    ):
        raise CatalogError("static catalog has a different game build or identity")
    runtime = RuntimeIdentity.read(response.get("runtime_identity"))
    if runtime.game_sha256 not in allowed:
        raise CatalogError("static catalog has a different game build or identity")
    profiles = _index(response.get("profiles"), "model_id", "native static profile")
    _require_same(ids, set(profiles), "native static catalog")
    definitions: list[JSONValue] = []
    cards: dict[str, JSONValue] = {}
    for identity in sorted(ids, key=utf16_key):
        profile = profiles[identity]
        kind = _text(profile.get("kind"), "native static kind")
        if not identity.startswith(kind + ".") or identity == kind + ".":
            raise CatalogError("invalid canonical definition")
        inv = _InventoryDefinition.read(inventory[identity], ids, identity)
        if kind != inv.kind:
            raise CatalogError(f"definition kind mismatch for {identity}")
        parameters = _canonical_parameters(kind, profile)
        inv.verify(parameters, manifest.types, identity)
        if kind == "CARD":
            cards[identity] = parameters
        label = labels.get(identity)
        tags = unknown() if label is None else known(sorted(label.tags, key=utf16_key))
        references = known(inv.references) if inv.references else unknown()
        evidence = set() if label is None else label.evidence.copy()
        if inv.references:
            evidence.add(manifest.inventory_sha256)
        fields = _native_fields(kind, _object(profile.get("native"), f"native fields for {kind}"), categories, ids)
        states = [parameters["state"], tags["state"], references["state"]]
        if fields is not None:
            states.extend(at(row, "state") for row in fields.values() if at(row, "state") is not MISSING)
        if isinstance(rows := parameters.get("value"), list):
            states.extend(at(row, "value", "state") for row in rows if at(row, "value", "state") is not MISSING)
        resolved = all(state in ("known", "not_applicable") for state in states)
        resolution = "resolved" if resolved else "partial" if "known" in states else "unresolved"
        definition: JSONObject = {"id": identity, "native_kind": kind, "resolution": resolution,
                                  "canonical_parameters": parameters, "accepted_tags": tags, "references": references,
                                  "evidence": sorted(evidence, key=utf16_key), "kind": kind.lower() if fields is not None else "other"}
        if fields is not None:
            definition["native"] = fields
        definitions.append(definition)
    if not cards:
        raise CatalogError("canonical card catalog is empty")
    cards_id = content_id("canonical_card_parameters", {"game_build": GAME_BUILD, "game_sha256": runtime.game_sha256,
                                                       "definitions": [[name, value] for name, value in cards.items()]})
    value: JSONObject = {
        "game_build": GAME_BUILD, "definitions": definitions, "parameter_sources_id": manifest.id,
        "categories": [{"field": name, "values": sorted(categories[name], key=utf16_key)}
                       for name in sorted(categories, key=utf16_key)],
        "accepted_tag_vocabulary": vocabulary,
    }
    identity = content_id("definition_catalog", value)
    value["id"] = identity
    if source_id is None:
        source_id = digest_bytes(canonical_json(response))
    return DefinitionCatalog(identity, value, runtime, cards, cards_id, source_id)
