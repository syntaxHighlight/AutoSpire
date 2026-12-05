import asyncio
import os
from dataclasses import replace
from pathlib import Path

import pytest

from autospire.engine.catalog import (
    CatalogError,
    CatalogSources,
    build_definition_catalog,
)
from autospire.engine.session import EngineOptions, EnginePool
from autospire.engine.transport import EngineError

_ROOT = Path(__file__).resolve().parents[2]
_BUILD_CATALOG = "8944b4cde0c8b6bb3ede6a3c88f7ebff390e567fee35c40770dcaecf50155689"


def test_catalog_rejects_modified_inventory_digest() -> None:
    sources = CatalogSources.read(_ROOT)
    altered = replace(sources, inventory=sources.inventory + b"\n")
    with pytest.raises(CatalogError, match="inventory digest"):
        build_definition_catalog([], altered)


def test_historical_parameter_source_requires_the_exact_reviewed_manifest() -> None:
    sources = CatalogSources.read(_ROOT)
    altered = replace(sources, parameter_sources=sources.parameter_sources + b"\n")
    with pytest.raises(CatalogError, match="original game build"):
        build_definition_catalog([], altered)


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_live_static_catalog_matches_the_build_24724944_reference() -> None:
    async def run() -> None:
        options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"), repository=_ROOT)
        async with EnginePool(options, 1) as pool:
            async with await pool.acquire() as lease:
                profiles, runtime = await lease.session.load_catalog()
                catalog = build_definition_catalog(profiles, CatalogSources.read(_ROOT))
                assert catalog.id == _BUILD_CATALOG
                assert len(catalog.canonical_card_parameters) == 603
                with pytest.raises(EngineError, match="attest the requested progress profile"):
                    lease.session.runtime.attest({**runtime.frame, "progress_profile": {"source": "unverified"}})

    asyncio.run(run())
