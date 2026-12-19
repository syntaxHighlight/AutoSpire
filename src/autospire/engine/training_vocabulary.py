"""Compile the native observation projection once per training run."""

from __future__ import annotations

import ctypes as ct
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from weakref import finalize

import numpy as np

from autospire.engine.mechanism_review import reviewed_effects
from autospire.engine.native_inventory import native_inventory
from autospire.engine.vocab_policy import DEFAULT_VOCAB_POLICY, VocabularyPolicy, load_vocab_policy
from autospire.recipes import RecipeRows
from autospire.representation.symbols import NATIVE_OPERATIONS, OPERATIONS, RELATIONS, ROLES

SECTIONS = tuple("""
player combat enemies map_nodes relics potions orbs powers intents pets event choices rewards shop parameters
piles hand draw_pile discard_pile exhaust_pile deck play cards bundle_cards memory run_memory selection previews
effects other
""".split())


def native_catalog(lib: ct.CDLL, fork: Path) -> dict[str, Any]:
    """Combine embedded public templates with the tables for the exact same build."""
    lib.training_catalog.argtypes = []
    lib.training_catalog.restype = ct.c_char_p
    catalog = json.loads(lib.training_catalog())
    inventory = native_inventory(fork, set())
    for identity in ("game", "adapter"):
        if catalog[identity] != inventory[identity]:
            raise ValueError(f"Rust library and installed snapshots disagree on {identity}")
    definitions = (set(catalog["definitions"]) | inventory["sources"].keys()) - {
        key for key in inventory["sources"] if key.startswith("ACT.")
    }
    catalog["definitions"] = sorted(definitions)
    catalog["moves"] = inventory["critic_moves"]
    catalog["categories"]["intent"] = inventory["intents"]
    catalog["stats"] = sorted(set(catalog["stats"]).union(["passive", "evoke"], *inventory["power_parameters"].values()))
    return catalog


@dataclass(frozen=True, slots=True)
class FrozenVocabulary:
    vocabulary_id: str
    payload: bytes
    table_size: int
    definitions: tuple[str, ...]
    moves: tuple[str, ...]


def compile_vocabulary(
    catalog: dict[str, Any],
    effects: dict[str, list[dict[str, str]]],
    policy: VocabularyPolicy,
    *,
    transforms: dict[str, str] | None = None,
) -> FrozenVocabulary:
    definitions = tuple(sorted(set(catalog["definitions"])))
    definition_set = set(definitions)
    moves = tuple(sorted(set(catalog["moves"])))
    if missing := effects.keys() - definition_set:
        raise ValueError(f"Effect sources absent from native catalog: {sorted(missing)}")

    stat_names = set(catalog["stats"])
    for source, records in effects.items():
        for record in records:
            if (obj := record.get("object")) is not None and obj not in definition_set:
                raise ValueError(f"Effect object {obj!r} on {source} absent from native catalog")
            if (parameter := record.get("parameter")) is not None:
                stat_names.add(parameter)

    num_policy = policy.numeric
    numeric: dict[str, str] = {field: num_policy.transform_for(field) for field in num_policy.fields}
    for name in sorted(stat_names):
        field = f"stats.{name}"
        numeric[field] = num_policy.transform_for(field)
    if transforms:
        if unknown := transforms.keys() - numeric.keys():
            raise ValueError(f"Unknown numeric fields: {sorted(unknown)}")
        numeric.update(transforms)

    categories = {key: set(values) for key, values in catalog["categories"].items()}
    page_keys = categories.setdefault("page_key", set())
    for definition in definitions:
        if definition.startswith("EVENT."):
            page_keys.add(f"{definition.removeprefix('EVENT.')}.pages.INITIAL")
    for key, values in policy.enums.items():
        categories.setdefault(key, set()).update(values)
    for key in policy.flags:
        categories[key] = {"true", "false"}

    features = {f"kind:{kind}" for kind in policy.kinds}
    for key, values in categories.items():
        features.update(f"cat:{key}:{value}" for value in values | {"?"})
    for field, transform in numeric.items():
        features.add(f"num:{field}")
        features.add(f"state:{field}:zero")
        if field in num_policy.na_fields:
            features.add(f"state:{field}:na")
        if field in num_policy.unknown_fields:
            features.add(f"state:{field}:unknown")
        if transform.startswith("two_hot:"):
            profile = transform.removeprefix("two_hot:")
            if profile not in num_policy.anchors:
                raise ValueError(f"Unknown two_hot anchor profile {profile!r} for {field}")
            features.update(f"num:{field}:bin:{k}" for k in range(len(num_policy.anchors[profile])))
    for records in effects.values():
        for record in records:
            for key, value in record.items():
                if key not in ("parameter", "object"):
                    features.add(f"effect:{key}:{value}")

    # Zero is reserved for unavailable private definitions. Published entity rows use 1..N.
    symbols = [*(f"def:{key}" for key in definitions), *sorted(features)]
    plan = {
        "game": catalog["game"], "adapter": catalog["adapter"], "rules": catalog["rules"],
        "ids": dict(zip(symbols, range(1, len(symbols) + 1), strict=True)),
        "transforms": numeric,
        "anchors": {name: list(vals) for name, vals in num_policy.anchors.items()},
        "scaled_log_divisor": num_policy.scaled_log_divisor,
        "categories": sorted(categories), "effects": effects,
        "sections": {name: i for i, name in enumerate(SECTIONS)},
        "roles": {name: i for i, name in enumerate(ROLES)},
        "relations": {name: i for i, name in enumerate(RELATIONS)},
        "moves": {name: i for i, name in enumerate(moves)},
        "verbs": {verb: OPERATIONS.index(operation) for verb, operation in NATIVE_OPERATIONS.items()},
        "operations": OPERATIONS,
    }
    payload = json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return FrozenVocabulary(hashlib.sha256(payload).hexdigest(), payload, len(symbols) + 1, definitions, moves)


class InstalledVocabulary:
    """Own a shared immutable Rust allocation for the lifetime of the policy."""

    def __init__(self, lib: ct.CDLL, plan: FrozenVocabulary) -> None:
        lib.training_install.argtypes = [ct.c_char_p]
        lib.training_install.restype = ct.c_void_p
        lib.training_error.argtypes = []
        lib.training_error.restype = ct.c_char_p
        lib.training_release.argtypes = [ct.c_void_p]
        lib.training_release.restype = None
        lib.training_inspect.argtypes = [ct.c_void_p, ct.c_char_p]
        lib.training_inspect.restype = ct.c_void_p
        lib.training_free_inspection.argtypes = [ct.c_void_p]
        lib.training_free_inspection.restype = None
        self.lib = lib
        self.plan = plan
        self.ptr = lib.training_install(plan.payload)
        if not self.ptr:
            raise ValueError(lib.training_error().decode())
        finalize(self, lib.training_release, self.ptr)

    @property
    def vocabulary_id(self) -> str:
        return self.plan.vocabulary_id

    @property
    def definitions(self) -> tuple[str, ...]:
        return self.plan.definitions

    @classmethod
    def load(
        cls, lib: ct.CDLL, repository: Path, fork: Path, *, policy_path: Path = DEFAULT_VOCAB_POLICY,
    ) -> InstalledVocabulary:
        policy = load_vocab_policy(repository, policy_path)
        effects = reviewed_effects(repository, policy.mechanisms.review_file) if policy.mechanisms.enabled else {}
        return cls(lib, compile_vocabulary(native_catalog(lib, fork), effects, policy))

    def inspect(self, record: dict[str, Any]) -> RecipeRows:
        """Diagnostic only. Project one record through the installed native encoder."""
        ptr = self.lib.training_inspect(self.ptr, json.dumps(record, allow_nan=False).encode())
        if not ptr:
            raise ValueError(self.lib.training_error().decode())
        try:
            offsets, ids, weights = json.loads(ct.string_at(ptr))
        finally:
            self.lib.training_free_inspection(ptr)
        return RecipeRows(len(offsets) - 1, np.asarray(offsets, np.uint32), np.asarray(ids, np.uint32),
                          np.asarray(weights, np.float32))
