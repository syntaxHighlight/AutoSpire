"""Read-only Python view of the Rust Scene & Vocabulary schema SSOT (`schema.rs`)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

from autospire.engine.native import load_native_extension


@dataclass(frozen=True, slots=True)
class SceneSchema:
    """Validated declarative scene contract exported from Rust `schema.rs`."""

    version: int
    sections: tuple[str, ...]
    roles: tuple[str, ...]
    relations: tuple[str, ...]
    leaf_fold_kinds: tuple[str, ...]
    owner_bind_kinds: tuple[str, ...]
    preview_source_edges: tuple[str, ...]
    preview_target_edges: tuple[str, ...]
    combat_section: str
    map_nodes_section: str
    combat_hidden_sections: tuple[str, ...]
    noncombat_hidden_sections: tuple[str, ...]
    map_origin_relation: str
    map_child_relation: str
    target_preview_role: str
    cold_pool_slots: int
    combat_cold_sections: tuple[str, ...]
    noncombat_cold_sections: tuple[str, ...]
    count_fold_sections: tuple[str, ...]
    digest: str

    @property
    def cold_pool_sections(self) -> tuple[str, ...]:
        """Deterministic ordered union of combat and noncombat cold-pool sections."""
        return tuple(dict.fromkeys((*self.combat_cold_sections, *self.noncombat_cold_sections)))

    def to_mapping(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "sections": list(self.sections),
            "roles": list(self.roles),
            "relations": list(self.relations),
            "leaf_fold_kinds": list(self.leaf_fold_kinds),
            "owner_bind_kinds": list(self.owner_bind_kinds),
            "preview_source_edges": list(self.preview_source_edges),
            "preview_target_edges": list(self.preview_target_edges),
            "combat_section": self.combat_section,
            "map_nodes_section": self.map_nodes_section,
            "combat_hidden_sections": list(self.combat_hidden_sections),
            "noncombat_hidden_sections": list(self.noncombat_hidden_sections),
            "map_origin_relation": self.map_origin_relation,
            "map_child_relation": self.map_child_relation,
            "target_preview_role": self.target_preview_role,
            "cold_pool_slots": self.cold_pool_slots,
            "combat_cold_sections": list(self.combat_cold_sections),
            "noncombat_cold_sections": list(self.noncombat_cold_sections),
            "count_fold_sections": list(self.count_fold_sections),
        }

    def compile_policy(self) -> dict[str, Any]:
        """Compile symbolic names into dense integer IDs matching Rust `ScenePolicyJson`."""
        sec_id = {name: i for i, name in enumerate(self.sections)}
        role_id = {name: i for i, name in enumerate(self.roles)}
        rel_id = {name: i for i, name in enumerate(self.relations)}
        op_id = {name: i for i, name in enumerate(OPERATIONS)}
        return {
            "version": self.version,
            "combat_section": sec_id[self.combat_section],
            "map_nodes_section": sec_id[self.map_nodes_section],
            "combat_hidden_sections": [sec_id[name] for name in self.combat_hidden_sections],
            "noncombat_hidden_sections": [sec_id[name] for name in self.noncombat_hidden_sections],
            "map_origin_relation": rel_id[self.map_origin_relation],
            "map_child_relation": rel_id[self.map_child_relation],
            "target_preview_role": role_id[self.target_preview_role],
            "travel_operation": op_id["travel"],
            "row_role": role_id["row"],
            "col_role": role_id["col"],
            "leaf_fold_kinds": [rel_id[name] for name in self.leaf_fold_kinds],
            "owner_bind_kinds": [rel_id[name] for name in self.owner_bind_kinds],
            "preview_source_edges": [rel_id[name] for name in self.preview_source_edges],
            "preview_target_edges": [rel_id[name] for name in self.preview_target_edges],
            "cold_pool_slots": self.cold_pool_slots,
            "cold_pool_sections": [sec_id[name] for name in self.cold_pool_sections],
            "combat_cold_sections": [sec_id[name] for name in self.combat_cold_sections],
            "noncombat_cold_sections": [sec_id[name] for name in self.noncombat_cold_sections],
            "count_fold_sections": [sec_id[name] for name in self.count_fold_sections],
        }


@cache
def _native_schema_metadata() -> dict[str, Any]:
    return json.loads(load_native_extension().schema_metadata())


@cache
def default_scene_schema() -> SceneSchema:
    raw = _native_schema_metadata()
    return SceneSchema(
        version=int(raw["version"]),
        sections=tuple(raw["sections"]),
        roles=tuple(raw["roles"]),
        relations=tuple(raw["relations"]),
        leaf_fold_kinds=tuple(raw["leaf_fold_kinds"]),
        owner_bind_kinds=tuple(raw["owner_bind_kinds"]),
        preview_source_edges=tuple(raw["preview_source_edges"]),
        preview_target_edges=tuple(raw["preview_target_edges"]),
        combat_section=str(raw["combat_section"]),
        map_nodes_section=str(raw["map_nodes_section"]),
        combat_hidden_sections=tuple(raw["combat_hidden_sections"]),
        noncombat_hidden_sections=tuple(raw.get("noncombat_hidden_sections", ())),
        map_origin_relation=str(raw["map_origin_relation"]),
        map_child_relation=str(raw["map_child_relation"]),
        target_preview_role=str(raw["target_preview_role"]),
        cold_pool_slots=int(raw["cold_pool_slots"]),
        combat_cold_sections=tuple(raw["combat_cold_sections"]),
        noncombat_cold_sections=tuple(raw["noncombat_cold_sections"]),
        count_fold_sections=tuple(raw["count_fold_sections"]),
        digest=str(raw["digest"]),
    )


_META = _native_schema_metadata()
_DEFAULT_SCHEMA = default_scene_schema()
SECTIONS: tuple[str, ...] = _DEFAULT_SCHEMA.sections
ROLES: tuple[str, ...] = _DEFAULT_SCHEMA.roles
RELATIONS: tuple[str, ...] = _DEFAULT_SCHEMA.relations
OPERATIONS: tuple[str, ...] = tuple(_META["operations"])
SCENE_KINDS: tuple[str, ...] = tuple(_META["scene_kinds"])
NATIVE_VERBS: list[str] = list(_META["native_verbs"])
NATIVE_OPERATIONS: dict[str, str] = dict(_META["native_operations"])


def validate_symbols(values: Sequence[str]) -> dict[str, int]:
    """Map unique nonempty symbol names to dense integer indices."""
    from autospire.recipes import RecipeError

    result = {value: index for index, value in enumerate(values)}
    if len(result) != len(values) or "" in result:
        raise RecipeError("Recipe policy vocabulary must contain unique nonempty symbols")
    return result
