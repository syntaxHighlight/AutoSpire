"""Cross-language contract tests for SceneSchema SSOT (Rust schema.rs -> Python scene_schema.py)."""

from __future__ import annotations

import asyncio
import copy
import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from autospire.engine import EngineOptions, RunTarget, load_catalog
from autospire.engine.training_vocabulary import FrozenVocabulary, InstalledVocabulary
from autospire.representation.scene_layout import scene_layout
from autospire.representation.scene_schema import (
    NATIVE_OPERATIONS,
    NATIVE_VERBS,
    OPERATIONS,
    RELATIONS,
    ROLES,
    SECTIONS,
    default_scene_schema,
)
from autospire.rollouts.native_round import _UniformActor
from autospire.rollouts.recipe_collection import RecipeCollector, recipe_vocabulary


@dataclass(frozen=True, slots=True)
class _ObservedFrame:
    has_combat: bool
    map_summary_count: int
    map_summary_retained: bool
    deck_count: int | None
    token_count: int
    cold_group_count: int


def _collect_opening_observations(
    output_dir: Path,
    *,
    decision_budget: int = 25,
    overrides: dict[str, object] | None = None,
) -> tuple[_ObservedFrame, ...]:
    from autospire.engine.native_frame import BorrowedFrame

    async def _run() -> tuple[_ObservedFrame, ...]:
        async with RecipeCollector(
            EngineOptions(fork=Path("vendor/spire-sim")),
            concurrency=1,
            vocab_overrides=overrides,
        ) as collector:
            catalog = await collector.load_catalog()
            vocabulary = recipe_vocabulary(catalog)
            frames: list[_ObservedFrame] = []

            class _InspectActor(_UniformActor):
                def drive_native_rollout(self, engine, *, on_ended, **kwargs):
                    del kwargs
                    while True:
                        batch, ended, done = engine.take_batch(1, 1, 1 << 30, 0)
                        if ended:
                            on_ended(ended)
                        if batch is None:
                            if done:
                                break
                            continue
                        for item in batch.to_eager_inputs():
                            decision = BorrowedFrame(item[7]).decision(f"obs:{item[0]}:{item[5]}")
                            layout = scene_layout(decision)
                            sec_map = {name: count for name, count in decision.sections}
                            map_summary_count = sec_map.get("map_summary", 0)
                            map_summary_retained = False
                            if map_summary_count > 0:
                                start = sum(
                                    count
                                    for name, count in decision.sections[
                                        : [n for n, _ in decision.sections].index("map_summary")
                                    ]
                                )
                                map_summary_retained = layout.row_position(start) >= 0
                            frames.append(_ObservedFrame(
                                has_combat="combat" in sec_map,
                                map_summary_count=map_summary_count,
                                map_summary_retained=map_summary_retained,
                                deck_count=sec_map.get("deck"),
                                token_count=layout.token_count,
                                cold_group_count=len(layout.cold_groups),
                            ))
                        slots = batch.slots
                        engine.submit_batch(slots, [0] * len(slots), [0.0] * len(slots), None)

            await collector.collect_recipes(
                [(output_dir, RunTarget("Ironclad", 0))],
                ["20261220"],
                vocabulary=vocabulary,
                decision_budget=decision_budget,
                policy_id="scene-schema-test",
                choose=_InspectActor(1),  # type: ignore[arg-type]
            )
            return tuple(frames)

    return asyncio.run(_run())


@pytest.fixture(scope="module")
def default_opening_observations(tmp_path_factory: pytest.TempPathFactory) -> tuple[_ObservedFrame, ...]:
    return _collect_opening_observations(tmp_path_factory.mktemp("scene_schema") / "default", decision_budget=25)


def test_default_scene_schema_exported_from_rust_ssot() -> None:
    schema = default_scene_schema()
    mapping = schema.to_mapping()

    assert schema.version == 1
    assert len(schema.digest) == 64
    assert schema.sections == SECTIONS
    assert schema.roles == ROLES
    assert schema.relations == RELATIONS
    assert len(OPERATIONS) == 19
    assert len(NATIVE_VERBS) == 19
    assert NATIVE_OPERATIONS["MOVE_TO_NODE"] == "travel"
    assert set(mapping.keys()) >= {
        "version", "sections", "roles", "relations", "leaf_fold_kinds", "owner_bind_kinds",
        "combat_section", "map_nodes_section", "cold_pool_slots", "count_fold_sections",
    }

    compiled = schema.compile_policy()
    assert compiled["version"] == schema.version
    assert len(compiled["leaf_fold_kinds"]) == len(schema.leaf_fold_kinds)
    assert len(compiled["owner_bind_kinds"]) == len(schema.owner_bind_kinds)


def test_rust_training_install_rejects_unknown_and_missing_scene_policy_fields() -> None:
    catalog = load_catalog(Path("vendor/spire-sim"))
    plan = json.loads(catalog.plan.payload)
    ext = catalog._ext

    bad_unknown = copy.deepcopy(plan)
    bad_unknown["scene_policy"]["unknown_flag"] = True
    payload_unknown = json.dumps(bad_unknown, sort_keys=True).encode()
    with pytest.raises(ValueError, match="unknown field"):
        InstalledVocabulary(
            ext,
            FrozenVocabulary("bad-unknown", payload_unknown, catalog.plan.table_size, (), ()),
        )

    bad_missing = copy.deepcopy(plan)
    del bad_missing["scene_policy"]["cold_pool_slots"]
    payload_missing = json.dumps(bad_missing, sort_keys=True).encode()
    with pytest.raises(ValueError, match="missing field"):
        InstalledVocabulary(
            ext,
            FrozenVocabulary("bad-missing", payload_missing, catalog.plan.table_size, (), ()),
        )


def test_rust_scene_layout_retains_map_summary_on_real_frames(
    default_opening_observations: tuple[_ObservedFrame, ...],
) -> None:
    assert len(default_opening_observations) >= 10
    for frame in default_opening_observations:
        assert frame.map_summary_count == 1
        assert frame.map_summary_retained


def test_scene_schema_cold_pool_policy_and_relics_hot() -> None:
    schema = default_scene_schema()
    assert schema.cold_pool_slots == 4
    assert schema.combat_cold_sections == ("draw_pile", "discard_pile", "exhaust_pile")
    assert schema.noncombat_cold_sections == ("run_memory",)
    assert schema.cold_pool_sections == ("draw_pile", "discard_pile", "exhaust_pile", "run_memory")
    assert schema.count_fold_sections == ("deck", "draw_pile", "discard_pile", "exhaust_pile")
    assert "relics" not in schema.cold_pool_sections
    assert "deck" not in schema.cold_pool_sections
    policy = schema.compile_policy()
    assert policy["cold_pool_slots"] == 4
    assert len(policy["cold_pool_sections"]) == 4
    assert len(policy["count_fold_sections"]) == 4


def test_count_folding_reduces_opening_ironclad_deck_to_three_unique_cards(
    default_opening_observations: tuple[_ObservedFrame, ...],
) -> None:
    deck_counts = [
        frame.deck_count
        for frame in default_opening_observations
        if not frame.has_combat and frame.deck_count is not None
    ]
    assert deck_counts and deck_counts[0] == 3


def test_scene_visibility_override_flows_into_rust_scene_policy(
    tmp_path: Path,
    default_opening_observations: tuple[_ObservedFrame, ...],
) -> None:
    first_default = next(frame for frame in default_opening_observations if not frame.has_combat)
    default_tokens, default_cold = first_default.token_count, first_default.cold_group_count
    # Default folds non-combat run_memory into cold_groups.
    assert default_cold >= 1

    def _first_noncombat(name: str, overrides: dict[str, object]) -> tuple[int, int]:
        frames = _collect_opening_observations(tmp_path / name, decision_budget=5, overrides=overrides)
        first = next(frame for frame in frames if not frame.has_combat)
        return first.token_count, first.cold_group_count

    # Overriding noncombat_cold_sections=[] unfolds run_memory back into hot tokens.
    hot_tokens, hot_cold = _first_noncombat("hot", {"scene_policy": {"noncombat_cold_sections": []}})
    assert hot_cold == 0
    assert hot_tokens > default_tokens

    # Overriding noncombat_hidden_sections=["run_memory"] hides run_memory completely (0 cold, fewer tokens).
    hidden_tokens, hidden_cold = _first_noncombat(
        "hidden",
        {"scene_policy": {"noncombat_hidden_sections": ["run_memory"], "noncombat_cold_sections": []}},
    )
    assert hidden_cold == 0
    assert hidden_tokens < hot_tokens
