"""Exercise the model-only native wire and the separate exact archive."""

import asyncio
import os
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from struct import pack

import pytest

from autospire import public_decision_pb as wire
from autospire.engine.catalog import CatalogSources, build_definition_catalog
from autospire.engine.session import EngineOptions, EngineSession, RecipeChoicePrefix
from autospire.engine.transport import CommandTrace, EngineError, EngineReply
from autospire.identity import digest_bytes
from autospire.json_types import JSONObject, JSONValue
from autospire.mlx_model.inputs import EntityVocabulary
from autospire.recipe_wire import RecipeWireReply
from autospire.recipes import DecisionRecipes, RecipeVocabulary
from autospire.rollouts.native_archive import (
    NativeArchiveAction,
    iter_native_archive_packets,
)
from autospire.typed_publication import TypedDecision


@asynccontextmanager
async def _recipe_engine(*, critic_inputs: bool = False) -> AsyncIterator[tuple[EngineSession, RecipeVocabulary]]:
    options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"))
    async with await EngineSession.launch(options) as engine:
        source = await engine.load_catalog()
        runtime = await engine.load_identity()
        catalog = build_definition_catalog(source.frame, CatalogSources.read(options.repository),
                                            source_id=digest_bytes(source.payload), game_sha256=runtime.game_sha256)
        vocabulary = RecipeVocabulary.from_entities(EntityVocabulary.from_catalog(catalog.record, catalog.id),
                                                     catalog.canonical_card_parameters)
        await engine.install_recipe_vocabulary(vocabulary.message, critic_inputs=critic_inputs)
        yield engine, vocabulary


@pytest.mark.parametrize(("override", "error"), [
    ({}, None),
    ({"revision": "stale"}, "different decision or route"),
    ({"selection": [0]}, "different selection"),
    ({"selected_rows": [1]}, "selected rows"),
    ({"legal_add_ordinals": [True]}, "coordinate"),
    ({"legal_add_ordinals": [1, 0]}, "add ordinals"),
    ({"legal_add_ordinals": [0, 0]}, "add ordinals"),
    ({"legal_add_ordinals": [2]}, "add ordinals"),
    ({"can_confirm": 1}, "completion flags"),
    ({"can_cancel": None}, "completion flags"),
    ({"legal_add_ordinals": [], "can_confirm": False}, "no legal successor"),
])
def test_recipe_prefix_checks_authoritative_reply(
    monkeypatch: pytest.MonkeyPatch, override: JSONObject, error: str | None,
) -> None:
    message = wire.DecisionRecipes(
        revision="current", vocabulary_id="test",
        entities=wire.RecipeRows(row_count=2, offsets_u32=pack("<III", 0, 1, 2), indices_u32=pack("<II", 1, 2)),
        routes=wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(rows=[1, 0], maximum=2, ordered=True)),
    )
    decision = DecisionRecipes.from_wire(message, revision="current", vocabulary_id="test", table_size=3)
    trace = CommandTrace("autospire_recipe_prefix", 2, "recipe_prefix", 1, 1.0, 1.0, 1.0, None)
    frame: JSONObject = {
        "type": "recipe_prefix", "revision": "current", "recipe_route": 0.0, "selection": [1.0],
        "selected_rows": [0.0], "legal_add_ordinals": [0.0], "can_confirm": True, "can_cancel": False,
        **override,
    }

    async def send_reply(_session: EngineSession, command: Mapping[str, JSONValue]) -> EngineReply:
        assert command == {"cmd": "autospire_recipe_prefix", "revision": "current", "recipe_route": 0,
                           "selection": [], "target": 1}
        return EngineReply(frame, b"", trace)

    monkeypatch.setattr(EngineSession, "send_reply", send_reply)
    session = EngineSession.__new__(EngineSession)
    if error is None:
        prefix, returned_trace = asyncio.run(session.publish_recipe_prefix(decision, 0, (), 1))
        assert prefix.selection == (1,) and prefix.legal == ("submit", 0)
        assert returned_trace == trace
    else:
        with pytest.raises(EngineError, match=error):
            asyncio.run(session.publish_recipe_prefix(decision, 0, (), 1))


@pytest.mark.metal
@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_native_recipe_prefix_publications_leave_the_complete_action_unsettled() -> None:
    import mlx.core as mx

    from autospire.config import ModelConfig
    from autospire.mlx_model.recipe_runtime import RecipeActor, recipe_policy
    from autospire.mlx_model.recipe_steps import (
        RecipeStep,
        RecipeTargets,
        bind_choice_prefixes,
    )

    async def run() -> None:
        async with _recipe_engine(critic_inputs=True) as (engine, vocabulary):
            opened = await engine.start_recipe_run("RECIPE-ONLY-WIRE")
            assert isinstance(opened.body, RecipeWireReply)
            scene, = opened.body.bind(vocabulary)
            for _ in range(5):
                assert scene.routes is not None
                if any(action.operation == "travel" for action in scene.routes.actions):
                    break
                root = next(action for action in scene.routes.actions if action.choice is None)
                moved = await engine.send_recipe_action(scene.revision, root.command_ordinal)
                assert isinstance(moved.body, RecipeWireReply)
                scene, = moved.body.bind(vocabulary, scene)
            else:
                pytest.fail("the fixed opening did not reach the map")

            entered = await engine.send_reply({"cmd": "enter_room", "type": "event", "event": "LUMINOUS_CHOIR"})
            assert isinstance(entered.body, RecipeWireReply)
            event, = entered.body.bind(vocabulary, scene)
            opened_picker = await engine.send_recipe_action(event.revision, 0)
            assert isinstance(opened_picker.body, RecipeWireReply)
            picker, = opened_picker.body.bind(vocabulary, event)
            assert picker.routes is not None and picker.routes.choice is not None
            choice = picker.routes.choice
            route = choice.command_ordinal
            assert len(choice.rows) >= 2 and choice.ordered and choice.minimum == choice.maximum == 2

            initial, trace = await engine.publish_recipe_prefix(picker, route, ())
            assert initial == RecipeChoicePrefix((), tuple(range(len(choice.rows))))
            assert trace.response_type == "recipe_prefix"
            first, _ = await engine.publish_recipe_prefix(picker, route, initial.selection, 1)
            assert first == RecipeChoicePrefix((1,), tuple(pick for pick in initial.legal if pick != 1))
            complete, _ = await engine.publish_recipe_prefix(picker, route, first.selection, 0)
            assert complete == RecipeChoicePrefix((1, 0), ("submit",))
            with pytest.raises(EngineError, match="selection"):
                await engine.publish_recipe_prefix(picker, route, (1, 1))
            with pytest.raises(EngineError, match="selection"):
                await engine.publish_recipe_prefix(picker, route, first.selection, 1)
            with pytest.raises(EngineError, match="current decision"):
                await engine.publish_recipe_prefix(event, route, ())

            queried = await engine.send_reply({"cmd": "get_state"})
            assert isinstance(queried.body, RecipeWireReply)
            current, = queried.body.bind(vocabulary, picker)
            assert current.revision == picker.revision and current.routes == picker.routes

            prefixes: list[RecipeChoicePrefix] = []

            async def publish_prefix(command_ordinal: int, picks: tuple[int, ...], target: int | None) -> RecipeChoicePrefix:
                published, _ = await engine.publish_recipe_prefix(picker, command_ordinal, picks, target)
                prefixes.append(published)
                return published

            mx.random.seed(3)
            model = recipe_policy(vocabulary.table_size, ModelConfig(32, 4, 2, 1, "A | A", precision="bfloat16"))
            mx.eval(model.parameters())
            async with RecipeActor(model, width=1, wait_seconds=0, work_limit=4096) as actor:
                ordinal, selected, behavior_logp, prepared = await actor("picker", picker, (), 4, publish_prefix)
            assert ordinal == route and selected is not None
            assert [prefix.selection for prefix in prefixes] == [selected[:index] for index in range(len(selected) + 1)]

            settled = await engine.send_recipe_action(picker.revision, ordinal, selected)
            assert isinstance(settled.body, RecipeWireReply)
            after, = settled.body.bind(vocabulary, picker)
            assert after.revision != picker.revision
            with pytest.raises(EngineError, match="current decision"):
                await engine.publish_recipe_prefix(picker, route, (1,))

            target = RecipeTargets((), after.entities, ())
            evidence = bind_choice_prefixes(selected, [prefix.legal for prefix in prefixes])
            step = RecipeStep(picker, ordinal, selected, target, prepared=prepared, choice_prefixes=evidence)
            (probabilities, _), = model.training_batch_losses((((step,), (0,), (True,), False),))
            (replayed_logp,) = probabilities
            assert replayed_logp is not None and replayed_logp.item() == pytest.approx(behavior_logp, abs=1e-5)

    asyncio.run(run())


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_privileged_recipe_attachment_is_opt_in_and_kept_out_of_archive(tmp_path: Path) -> None:
    async def run() -> None:
        path = tmp_path / "critic.public.pb"
        async with _recipe_engine(critic_inputs=True) as (engine, vocabulary):
            opening = await engine.start_recipe_run("RECIPE-ONLY-WIRE", native_archive=path)
            envelope = wire.PublicReply.from_binary(opening.payload)
            assert isinstance(opening.body, RecipeWireReply)
            decision, = opening.body.bind(vocabulary)
            critic = envelope.critic_inputs
            assert critic is not None
            assert critic.revision == decision.revision
            assert critic.normal_definition_index >= 4097
            assert critic.elite_definition_index >= 4097
            assert critic.draw_order is None and critic.enemy_moves is None
            assert engine.critic_move_count > 0 and engine.critic_move_vocabulary_id is not None
            assert opening.body.bind_critic_inputs(
                vocabulary, decision, requested=True, move_count=engine.critic_move_count,
            ) is not None
            queried = await engine.send_reply({"cmd": "get_state"})
            assert wire.PublicReply.from_binary(queried.payload).critic_inputs == critic
            sealed = await engine.seal_public_archive()
            noop = await engine.send_reply({"cmd": "advance", "revision": decision.revision, "max_steps": 1})
            assert wire.PublicReply.from_binary(noop.payload).critic_inputs is None

        byte_count, frame_count, digest = (sealed[name] for name in ("byte_count", "frame_count", "prefix_sha256"))
        assert isinstance(byte_count, int) and isinstance(frame_count, int) and isinstance(digest, str)
        (exact, archived_recipe, _), = iter_native_archive_packets(
            path, byte_count=byte_count, frame_count=frame_count, prefix_sha256=digest,
        )
        assert exact.revision == decision.revision
        assert archived_recipe is not None
        assert archived_recipe.bind(vocabulary)[0].revision == decision.revision

        async with _recipe_engine() as (engine, _):
            opening = await engine.start_recipe_run("RECIPE-ONLY-WIRE")
            assert wire.PublicReply.from_binary(opening.payload).critic_inputs is None

    asyncio.run(run())


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_critic_previews_preserve_same_seed_public_combat_prefix() -> None:
    async def play(enabled: bool) -> list[wire.RecipeReply]:
        async with _recipe_engine(critic_inputs=enabled) as (engine, vocabulary):
            reply = await engine.start_recipe_run("RECIPE-ONLY-WIRE")
            frames: list[wire.RecipeReply] = []
            revisions: dict[str, str] = {}

            def stable_revision(revision: str) -> str:
                return revisions.setdefault(revision, str(len(revisions)))

            previous = None
            turns = 0
            saw_draw = False
            for _ in range(25):
                message = wire.PublicReply.from_binary(reply.payload)
                assert message.body is not None and message.body.field == "recipe"
                receipt = message.body.value
                # Each run has its own revision namespace. Preserve the links for comparison.
                if receipt.start_revision:
                    receipt.start_revision = stable_revision(receipt.start_revision)
                for successor in receipt.successors:
                    recipes = successor.recipes
                    assert recipes is not None and not successor.recovered_from
                    recipes.revision = stable_revision(recipes.revision)
                    if recipes.base_revision:
                        recipes.base_revision = stable_revision(recipes.base_revision)
                    if (continuity := successor.entity_continuity) is not None:
                        continuity.from_revision = stable_revision(continuity.from_revision)
                        continuity.to_revision = stable_revision(continuity.to_revision)
                frames.append(receipt)
                assert isinstance(reply.body, RecipeWireReply)
                decision = reply.body.bind(vocabulary, previous)[-1]
                critic = reply.body.bind_critic_inputs(
                    vocabulary, decision, requested=enabled, move_count=engine.critic_move_count,
                )
                saw_draw |= critic is not None and critic.draw_order is not None
                if turns == 2:
                    break
                assert decision.routes is not None
                actions = decision.routes.actions
                end_turn = next((action for action in actions if action.operation == "end_turn"), None)
                action = end_turn or next(action for action in actions if action.choice is None)
                turns += int(end_turn is not None)
                previous = decision
                reply = await engine.send_recipe_action(decision.revision, action.command_ordinal, max_steps=16)
            assert turns == 2
            assert saw_draw == enabled
            return frames

    async def run() -> None:
        assert await play(True) == await play(False)

    asyncio.run(run())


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

    def player_row(frame: DecisionRecipes) -> int:
        offset = 0
        for name, count in frame.sections:
            if name == "player":
                assert count == 1
                return offset
            offset += count
        raise AssertionError("Missing recipe player row")

    async def run() -> None:
        async with _recipe_engine(critic_inputs=True) as (engine, vocabulary):
            start = await engine.start_recipe_run("RECIPE-POLICY-NATIVE")
            assert isinstance(start.body, RecipeWireReply)
            before, = start.body.bind(vocabulary)
            envelope = wire.PublicReply.from_binary(start.payload)
            assert envelope.body is not None and envelope.body.field == "recipe"
            assert start.body.bind_critic_inputs(
                vocabulary, before, requested=True, move_count=engine.critic_move_count,
            ) is not None
            without_critic, = RecipeWireReply.read(envelope.body.value).bind(vocabulary)
            assert before.routes is not None
            routes = before.routes.actions
            model = RecipePolicy(
                vocabulary.table_size, 32, operations=sorted({route.operation for route in routes}),
                roles=sorted({operand.role for route in routes for operand in route.operands}),
                categories=sorted({str(operand.value) for route in routes for operand in route.operands
                                   if operand.kind == "category"}),
                relation_kinds=sorted({edge.kind for edge in before.relations}), compute_dtype=mx.bfloat16,
            )
            decision = model(before)
            public_only = model(without_critic)
            assert mx.array_equal(decision.root_log_probs, public_only.root_log_probs).item()
            sampled, = model.sample_roots((decision,), (mx.random.key(7),))
            assert (
                model.action_logp(decision, sampled.command_ordinal, sampled.selection).item()
                == model.action_logp(public_only, sampled.command_ordinal, sampled.selection).item()
            )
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
