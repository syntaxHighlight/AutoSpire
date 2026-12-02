import asyncio
import os
from dataclasses import replace
from pathlib import Path

import pytest

from autospire.engine.catalog import (
    CatalogError,
    CatalogSources,
    RuntimeIdentity,
    build_definition_catalog,
)
from autospire.engine.session import EngineOptions, EnginePool
from autospire.identity import digest_bytes

_ROOT = Path(__file__).resolve().parents[2]
_BUILD_CATALOG = "8944b4cde0c8b6bb3ede6a3c88f7ebff390e567fee35c40770dcaecf50155689"


def test_catalog_rejects_modified_inventory_digest() -> None:
    sources = CatalogSources.read(_ROOT)
    altered = replace(sources, inventory=sources.inventory + b"\n")
    with pytest.raises(CatalogError, match="inventory digest"):
        build_definition_catalog({}, altered)


def test_static_catalog_requires_an_attestable_profile_identity() -> None:
    frame = {"headless": {"sha256": "1" * 64}, "game": {"sha256": "2" * 64},
             "progress_profile": {"source": "native_progress_copy", "sha256": "3" * 64}}
    assert RuntimeIdentity.read(frame).frame == frame
    frame["progress_profile"]["sha256"] = "unverified"
    with pytest.raises(CatalogError, match="starting progress profile"):
        RuntimeIdentity.read(frame)


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_live_static_catalog_matches_the_build_24724944_reference() -> None:
    async def run() -> None:
        options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"), repository=_ROOT)
        async with EnginePool(options, 1) as pool:
            async with await pool.acquire() as lease:
                reply = await lease.session.load_catalog()
                runtime = await lease.session.load_identity()
                source_id = digest_bytes(reply.payload)
                catalog = build_definition_catalog(reply.frame, CatalogSources.read(_ROOT),
                                                   source_id=source_id, game_sha256=runtime.game_sha256)
                assert catalog.id == _BUILD_CATALOG
                assert catalog.runtime_identity.frame == runtime.frame
                assert catalog.source_id == source_id
                assert len(catalog.canonical_card_parameters) == 603

    asyncio.run(run())
