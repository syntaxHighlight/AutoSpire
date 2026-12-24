"""Cross-language contract tests for SceneSchema SSOT (Rust schema.rs -> Python scene_schema.py)."""

from __future__ import annotations

import asyncio
import copy
import json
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


def test_default_scene_schema_exported_from_rust_ssot() -> None:
    schema = default_scene_schema()
    mapping = schema.to_mapping()

    assert schema.version == 1
    assert len(schema.digest) == 64
    assert schema.sections == SECTIONS
    assert schema.roles == ROLES
    assert schema.relations == RELATIONS
    assert len(OPERATIONS) == 20
    assert len(NATIVE_VERBS) == 20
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


def test_rust_scene_layout_retains_map_summary_on_real_frames(tmp_path: Path) -> None:
    async def _run() -> None:
        async with RecipeCollector(EngineOptions(fork=Path("vendor/spire-sim")), concurrency=1) as collector:
            catalog = await collector.load_catalog()
            vocabulary = recipe_vocabulary(catalog)
            checked = 0

            class _ParityActor(_UniformActor):
                def drive_native_rollout(self, engine, *, on_ended, **kwargs):
                    from autospire.engine.rollout import BorrowedFrame

                    del kwargs
                    while True:
                        batch, ended, done = engine.take_batch(1, 1, 1 << 30, 0)
                        if ended:
                            on_ended(ended)
                        if batch is None:
                            if done:
                                break
                            continue
                        nonlocal checked
                        for item in batch.to_eager_inputs():
                            decision = BorrowedFrame(item[7]).decision(f"parity:{item[0]}:{item[5]}")
                            rust_layout = scene_layout(decision)
                            sec_map = {name: count for name, count in decision.sections}
                            assert sec_map.get("map_summary") == 1
                            start = sum(
                                count
                                for name, count in decision.sections[
                                    : [n for n, _ in decision.sections].index("map_summary")
                                ]
                            )
                            assert rust_layout.row_position(start) >= 0
                            checked += 1
                        slots = batch.slots
                        engine.submit_batch(slots, [0] * len(slots), [0.0] * len(slots), None)

            await collector.collect_recipes(
                tmp_path / "parity",
                ["20261220"],
                vocabulary=vocabulary,
                decision_budget=25,
                policy_id="parity-test",
                choose=_ParityActor(1),  # type: ignore[arg-type]
                target=RunTarget("Ironclad", 0),
            )
            assert checked >= 10

    asyncio.run(_run())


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


def test_count_folding_reduces_opening_ironclad_deck_to_three_unique_cards(tmp_path: Path) -> None:
    async def _run() -> None:
        async with RecipeCollector(EngineOptions(fork=Path("vendor/spire-sim")), concurrency=1) as collector:
            catalog = await collector.load_catalog()
            vocabulary = recipe_vocabulary(catalog)
            deck_counts: list[int] = []

            class _FoldActor(_UniformActor):
                def drive_native_rollout(self, engine, *, on_ended, **kwargs):
                    from autospire.engine.rollout import BorrowedFrame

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
                            decision = BorrowedFrame(item[7]).decision(f"fold:{item[0]}:{item[5]}")
                            sec_map = {name: count for name, count in decision.sections}
                            if "combat" not in sec_map and "deck" in sec_map:
                                deck_counts.append(sec_map["deck"])
                        slots = batch.slots
                        engine.submit_batch(slots, [0] * len(slots), [0.0] * len(slots), None)

            await collector.collect_recipes(
                tmp_path / "fold-check",
                ["20261220"],
                vocabulary=vocabulary,
                decision_budget=5,
                policy_id="fold-test",
                choose=_FoldActor(1),  # type: ignore[arg-type]
                target=RunTarget("Ironclad", 0),
            )
            assert deck_counts and deck_counts[0] == 3

    asyncio.run(_run())


def test_scene_visibility_override_flows_into_rust_scene_policy(tmp_path: Path) -> None:
    from autospire.config import SceneVisibilityConfig
    from autospire.engine.rollout import BorrowedFrame

    async def _collect_first_noncombat_layout(name: str, overrides: dict[str, object] | None) -> tuple[int, int]:
        async with RecipeCollector(
            EngineOptions(fork=Path("vendor/spire-sim")),
            concurrency=1,
            vocab_overrides=overrides,
        ) as collector:
            catalog = await collector.load_catalog()
            vocabulary = recipe_vocabulary(catalog)
            observed: list[tuple[int, int]] = []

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
                            frame = BorrowedFrame(item[7])
                            decision = frame.decision(f"vis:{item[0]}:{item[5]}")
                            sec_map = {name: count for name, count in decision.sections}
                            if "combat" not in sec_map and not observed:
                                layout = scene_layout(decision)
                                observed.append((layout.token_count, len(layout.cold_groups)))
                        slots = batch.slots
                        engine.submit_batch(slots, [0] * len(slots), [0.0] * len(slots), None)

            await collector.collect_recipes(
                tmp_path / name,
                ["20261220"],
                vocabulary=vocabulary,
                decision_budget=5,
                policy_id="vis-test",
                choose=_InspectActor(1),  # type: ignore[arg-type]
                target=RunTarget("Ironclad", 0),
            )
            assert observed
            return observed[0]

    default_tokens, default_cold = asyncio.run(_collect_first_noncombat_layout("default", None))
    # Default folds non-combat run_memory into cold_groups.
    assert default_cold >= 1

    # Overriding noncombat_cold_sections=() unfolds run_memory back into hot tokens.
    vis_cfg = SceneVisibilityConfig(noncombat_cold_sections=())
    override_payload = vis_cfg.to_vocab_override()
    assert override_payload == {"noncombat_cold_sections": []}
    hot_tokens, hot_cold = asyncio.run(_collect_first_noncombat_layout("hot", {"scene_policy": override_payload}))
    assert hot_cold == 0
    assert hot_tokens > default_tokens

    # Overriding noncombat_hidden_sections=("run_memory",) hides run_memory completely (0 cold, fewer tokens).
    hide_cfg = SceneVisibilityConfig(noncombat_hidden_sections=("run_memory",), noncombat_cold_sections=())
    hidden_tokens, hidden_cold = asyncio.run(
        _collect_first_noncombat_layout("hidden", {"scene_policy": hide_cfg.to_vocab_override()})
    )
    assert hidden_cold == 0
    assert hidden_tokens < hot_tokens
