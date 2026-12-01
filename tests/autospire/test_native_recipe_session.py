"""Exercise the model-only native wire and the separate exact archive."""

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from autospire import public_decision_pb as wire
from autospire.catalog import CatalogSources, build_definition_catalog
from autospire.engine import EngineOptions, EngineSession
from autospire.identity import digest_bytes
from autospire.mlx_model.inputs import EntityVocabulary
from autospire.native_archive import NativeArchiveAction, iter_native_archive_packets
from autospire.recipe_wire import RecipeWireReply
from autospire.recipes import RecipeVocabulary
from autospire.typed_publication import TypedDecision


@asynccontextmanager
async def _recipe_engine() -> AsyncIterator[tuple[EngineSession, RecipeVocabulary]]:
    options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"))
    async with await EngineSession.launch(options) as engine:
        source = await engine.load_catalog()
        runtime = await engine.load_identity()
        catalog = build_definition_catalog(source.frame, CatalogSources.read(options.repository),
                                            source_id=digest_bytes(source.payload), game_sha256=runtime.game_sha256)
        vocabulary = RecipeVocabulary.from_entities(EntityVocabulary.from_catalog(catalog.record, catalog.id),
                                                     catalog.canonical_card_parameters)
        await engine.install_recipe_vocabulary(vocabulary.message)
        yield engine, vocabulary


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_recipe_only_route_and_exact_native_archive(tmp_path: Path) -> None:
    async def run() -> None:
        path = tmp_path / "exact.public.pb"
        async with _recipe_engine() as (engine, vocabulary):
            initial = await engine.start_recipe_run("RECIPE-ONLY-WIRE", native_archive=path)
            assert isinstance(initial.body, RecipeWireReply)
            decision, = initial.body.bind(vocabulary)
            assert decision.entities.row_count > 0 and decision.routes is not None
            root = next(route for route in decision.routes.actions if route.choice is None)
            last = await engine.send_recipe_action(decision.revision, root.command_ordinal)
            assert isinstance(last.body, RecipeWireReply)
            (after, live_continuity), = last.body.bind_with_continuity(vocabulary, previous=decision)
            assert after.revision != decision.revision
            rejected = await engine.send_recipe_action(decision.revision, root.command_ordinal)
            assert rejected.frame["error_kind"] == "rejection"
            unrouted = await engine.send_reply({"cmd": "action", "action": "choose_option", "args": {"option_index": 0}})
            assert unrouted.frame["error_kind"] == "rejection"
            queried = await engine.send_reply({"cmd": "get_state"})
            assert isinstance(queried.body, RecipeWireReply)
            assert queried.body.bind_with_continuity(vocabulary, previous=after)[0][1] is None
            sealed = await engine.seal_public_archive()

        for packet in (initial, last, queried):
            envelope = wire.PublicReply.from_binary(packet.payload)
            assert envelope.body is not None and envelope.body.field == "recipe"
            assert not envelope.public_column_epoch and not envelope.card_columns and not envelope.scene_entity_columns
            assert envelope.archive_recipe is None and not envelope.archive_actions
        byte_count, frame_count, digest = (sealed[name] for name in ("byte_count", "frame_count", "prefix_sha256"))
        assert isinstance(byte_count, int) and isinstance(frame_count, int) and isinstance(digest, str)
        assert frame_count == 2
        (exact_before, recipe_before, opening_actions), (exact_after, recipe_after, action_witnesses) = iter_native_archive_packets(
            path, byte_count=byte_count, frame_count=frame_count, prefix_sha256=digest,
        )
        assert isinstance(exact_before, TypedDecision) and isinstance(exact_after, TypedDecision)
        assert (exact_before.revision, exact_after.revision) == (decision.revision, after.revision)
        assert exact_before.diagnostic()["run_start"]["seed"] == "RECIPE-ONLY-WIRE"
        assert "player" in exact_before.diagnostic()
        assert recipe_before is not None and recipe_after is not None
        assert recipe_before == initial.body and recipe_after == last.body
        assert opening_actions == ()
        assert action_witnesses == (NativeArchiveAction(decision.revision, root.command_ordinal, None),)
        cold_before, = recipe_before.bind(vocabulary)
        (cold_after, cold_continuity), = recipe_after.bind_with_continuity(vocabulary, cold_before)
        assert cold_after.revision == after.revision and cold_continuity == live_continuity

    asyncio.run(run())


@pytest.mark.metal
@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_recipe_policy_updates_from_an_actual_native_action() -> None:
    import mlx.core as mx
    from mlx import nn, optimizers

    from autospire.mlx_model.recipe_policy import RecipePolicy
    from autospire.recipes import DecisionRecipes

    def player_row(frame: DecisionRecipes) -> int:
        offset = 0
        for name, count in frame.sections:
            if name == "player":
                assert count == 1
                return offset
            offset += count
        raise AssertionError("Missing recipe player row")

    async def run() -> None:
        async with _recipe_engine() as (engine, vocabulary):
            start = await engine.start_recipe_run("RECIPE-POLICY-NATIVE")
            assert isinstance(start.body, RecipeWireReply)
            before, = start.body.bind(vocabulary)
            assert before.routes is not None
            routes = before.routes.actions
            model = RecipePolicy(
                vocabulary.table_size, 32, operations=sorted({route.operation for route in routes}),
                roles=sorted({operand.role for route in routes for operand in route.operands}),
                categories=sorted({str(operand.value) for route in routes for operand in route.operands
                                   if operand.kind == "category"}),
                relation_kinds=sorted({edge.kind for edge in before.relations}), compute_dtype=mx.bfloat16,
            )
            sampled = model.sample(model(before), mx.random.key(7))
            reply = await engine.send_recipe_action(before.revision, sampled.command_ordinal, sampled.selection)
            assert isinstance(reply.body, RecipeWireReply)
            after, = reply.body.bind(vocabulary, previous=before)

            def loss(policy: RecipePolicy) -> mx.array:
                decision = policy(before)
                policy_loss = -policy.action_logp(decision, sampled.command_ordinal, sampled.selection)
                world_loss = policy.next_row_loss(decision, sampled.command_ordinal, sampled.selection,
                                                  (player_row(before),), after.entities, (player_row(after),))
                return policy_loss + world_loss

            old_weight = model.entities.embedding.weight
            value, gradients = nn.value_and_grad(model, loss)(model)
            optimizer = optimizers.SGD(0.001)
            optimizer.update(model, gradients)
            mx.eval(value, model.parameters())
            assert mx.isfinite(value).item()
            assert mx.any(old_weight != model.entities.embedding.weight).item()

    asyncio.run(run())
