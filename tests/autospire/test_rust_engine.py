"""Unit and integration tests for the in-process Rust STS2 v0.114.0 simulator adapter."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from autospire.critic_inputs import _FIRST_DEFINITION, _MAX_DRAW_ORDER, _MAX_ENCOUNTER_PREFIX
from autospire.engine import RunTarget
from autospire.engine.catalog import CatalogSources, build_definition_catalog
from autospire.engine.rust_session import (
    RustEngineSession,
    _load_move_vocabulary,
    build_rust_catalog_profiles,
    is_rust_sim_fork,
)
from autospire.engine.session import EngineOptions, EnginePool, EngineSession
from autospire.recipes import RecipeVocabulary
from autospire.representation.recipe_steps import forced_recipe_action
from autospire.representation.vocabulary import EntityVocabulary

REPO_ROOT = Path(__file__).resolve().parents[2]
RUST_FORK = REPO_ROOT / "vendor" / "spire-sim"


def _rust_library_ready() -> bool:
    target = RUST_FORK / "target" / "campaign" / "release"
    return any((target / name).is_file() for name in ("libspire_native.dylib", "libspire_native.so"))


@pytest.fixture(scope="module")
def rust_vocab() -> RecipeVocabulary:
    profiles = build_rust_catalog_profiles(REPO_ROOT)
    sources = CatalogSources.read(REPO_ROOT)
    catalog = build_definition_catalog(profiles, sources)
    return RecipeVocabulary.from_entities(
        EntityVocabulary.from_catalog(catalog.record, "test-rust-catalog"), catalog.canonical_card_parameters,
    )


def test_is_rust_sim_fork_detection() -> None:
    assert is_rust_sim_fork(RUST_FORK) is True
    assert is_rust_sim_fork(REPO_ROOT / "vendor" / "sts2-cli") is False
    assert is_rust_sim_fork(REPO_ROOT / "nonexistent-dir") is False


def test_move_vocabulary_loaded_from_v0114_actors() -> None:
    moves, vocab_id = _load_move_vocabulary(str(RUST_FORK))
    assert vocab_id.startswith("rust-v0114-moves-")
    assert "STUNNED" in moves
    assert "MOVE:CORPSE_SLUG.WHIP_SLAP_MOVE" in moves
    assert len(moves) >= 300


def test_rust_catalog_profiles_build_valid_vocabulary(rust_vocab: RecipeVocabulary) -> None:
    assert len(rust_vocab.message.definitions) > 500
    assert "CARD.STRIKE_IRONCLAD" in rust_vocab.message.definitions
    assert "ENCOUNTER.CORPSE_SLUGS_WEAK" in rust_vocab.message.definitions


@pytest.mark.skipif(not _rust_library_ready(), reason="compiled libspire_native not present")
def test_rust_session_lifecycle_all_characters_and_critic(rust_vocab: RecipeVocabulary) -> None:
    async def _run() -> None:
        opts = EngineOptions(fork="vendor/spire-sim", repository=REPO_ROOT)
        async with await EngineSession.launch(opts) as session:
            assert isinstance(session, RustEngineSession)
            assert session.critic_move_count >= 300
            await session.install_recipe_vocabulary(rust_vocab.message, critic_inputs=True)

            saw_travel = False
            saw_continuity = False
            saw_critic_draw = False
            saw_critic_moves = False
            saw_critic_encounters = False

            for char in ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool"):
                target = RunTarget(character=char, ascension=0)
                started = await session.start_recipe_run(f"rusttest-{char}", target=target)
                assert started.effective.character == f"CHARACTER.{char.upper()}"
                reply = started.body
                succ = reply.successors[0]
                (decision, _), = reply.bind_with_continuity(rust_vocab)
                assert decision.entities.row_count > 0
                assert len(decision.routes.actions) > 0

                for _ in range(40):
                    if succ.victory is not None or not decision.routes.actions:
                        break
                    for action in decision.routes.actions:
                        if action.operation == "travel":
                            roles = {(op.role, op.kind) for op in action.operands}
                            assert ("map_node", "row") in roles
                            assert ("row", "scalar") in roles
                            assert ("col", "scalar") in roles
                            saw_travel = True
                    critic = reply.bind_critic_inputs(
                        rust_vocab, decision, requested=True, move_count=session.critic_move_count,
                    )
                    if critic is not None:
                        def_limit = _FIRST_DEFINITION + len(rust_vocab.message.definitions)
                        if critic.draw_order is not None:
                            assert 0 < critic.draw_order.card_definition_index.size <= _MAX_DRAW_ORDER
                            assert int(critic.draw_order.card_definition_index.min()) >= _FIRST_DEFINITION
                            assert int(critic.draw_order.card_definition_index.max()) < def_limit
                            saw_critic_draw = True
                        if critic.enemy_moves is not None:
                            assert int(critic.enemy_moves.move_index.max()) < session.critic_move_count
                            saw_critic_moves = True
                        if critic.normal_definition_indices is not None:
                            assert critic.normal_definition_indices.size <= _MAX_ENCOUNTER_PREFIX
                            saw_critic_encounters = True
                        if critic.elite_definition_indices is not None:
                            assert critic.elite_definition_indices.size <= _MAX_ENCOUNTER_PREFIX
                            saw_critic_encounters = True
                    elif forced_recipe_action(decision) is None:
                        pytest.fail("Non-forced decision missing CriticInputs")

                    step_reply = await session.send_recipe_action(
                        decision.revision, decision.routes.actions[0].command_ordinal,
                    )
                    reply = step_reply.body
                    succ = reply.successors[0]
                    (decision, continuity), = reply.bind_with_continuity(rust_vocab)
                    if continuity is not None and continuity.pairs:
                        saw_continuity = True

            assert saw_travel, "expected at least one map travel decision"
            assert saw_continuity, "expected non-empty entity continuity across steps"
            assert saw_critic_draw, "expected privileged draw_order critic inputs in combat"
            assert saw_critic_moves, "expected privileged enemy_moves critic inputs in combat"
            assert saw_critic_encounters, "expected privileged normal/elite encounter critic inputs"

    asyncio.run(_run())


@pytest.mark.skipif(not _rust_library_ready(), reason="compiled libspire_native not present")
def test_engine_pool_auto_dispatches_rust_session() -> None:
    async def _run() -> None:
        opts = EngineOptions(fork="vendor/spire-sim", repository=REPO_ROOT)
        async with EnginePool(opts, 2) as pool, await pool.acquire() as lease:
            assert isinstance(lease.session, RustEngineSession)

    asyncio.run(_run())
