import asyncio
import json
import os
from pathlib import Path

import pytest

from autospire.engine import GAME_BUILD
from autospire.engine.catalog import (
    CatalogError,
    CatalogSources,
    build_definition_catalog,
)
from autospire.engine.session import EngineOptions, EnginePool
from autospire.recipes import RecipeVocabulary
from autospire.representation.vocabulary import EntityVocabulary

_ROOT = Path(__file__).resolve().parents[2]


def test_catalog_sources_skips_definition_inventory_and_builds_minimal_vocabulary() -> None:
    sources = CatalogSources(
        categories=json.dumps({
            "schema": "autospire-catalog-v1",
            "type": "catalog",
            "game_build": GAME_BUILD,
            "model_ids": ["CARD.STRIKE", "RELIC.BURNING_BLOOD"],
            "categories": {"card:rarity": ["Basic"]},
        }).encode(),
        parameter_sources=json.dumps({
            "schema": "autospire-native-parameter-sources-v1",
            "game_build": GAME_BUILD,
            "native_dynamic_types": ["DamageVar"],
        }).encode(),
        mechanism_tags=json.dumps({
            "schema": "autospire-reviewed-mechanism-tags-v1",
            "game_build": GAME_BUILD,
            "vocabulary": {"labels": [{"id": 0, "code": "damage.direct"}]},
            "accepted_labels": [{"model_id": "CARD.STRIKE", "code": "damage.direct"}],
        }).encode(),
    )
    profiles = [
        {
            "model_id": "CARD.STRIKE",
            "kind": "CARD",
            "canonical_variables": {
                "state": "known",
                "value": [{"name": "Damage", "native_type": "DamageVar", "base_value": {"state": "known", "value": "6"}}],
            },
        },
        {"model_id": "RELIC.BURNING_BLOOD", "kind": "RELIC"},
    ]
    catalog = build_definition_catalog(profiles, sources)
    assert list(catalog.canonical_card_parameters) == ["CARD.STRIKE"]
    entities = EntityVocabulary.from_catalog(catalog.record, GAME_BUILD)
    vocabulary = RecipeVocabulary.from_entities(entities, catalog.canonical_card_parameters)
    assert set(entities.definitions) == {"CARD.STRIKE", "RELIC.BURNING_BLOOD"}
    assert entities.mechanism_tag_names == ("damage.direct",)
    assert "text:Damage" in vocabulary.message.categories
    assert "text:DamageVar" in vocabulary.message.categories
    assert "text:sts2.dynamic_vars" in vocabulary.message.categories

    with pytest.raises(CatalogError, match="missing RELIC.BURNING_BLOOD"):
        build_definition_catalog(profiles[:1], sources)


def test_catalog_sources_read_loads_repo_files() -> None:
    sources = CatalogSources.read(_ROOT)
    assert sources.categories and sources.parameter_sources and sources.mechanism_tags


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_live_static_catalog_builds_card_parameters() -> None:
    async def run() -> None:
        options = EngineOptions(Path("vendor/sts2-cli"), repository=_ROOT)
        async with EnginePool(options, 1) as pool:
            async with await pool.acquire() as lease:
                profiles = await lease.session.load_catalog()
                catalog = build_definition_catalog(profiles, CatalogSources.read(_ROOT))
                assert len(catalog.canonical_card_parameters) == 603

    asyncio.run(run())
