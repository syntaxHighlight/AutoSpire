"""Fixed native decisions across the public reply and diagnostic channels."""

import asyncio
import os
from dataclasses import dataclass, replace
from pathlib import Path

import pytest

from autospire.actions import BoundActions, CompleteAction
from autospire.collector import _native_outcome
from autospire.engine import EngineOptions, EngineSession
from autospire.json_types import JSONObject, JSONValue
from autospire.mlx_model.inputs import SceneEntity, SceneRecords, SceneRelation
from autospire.observation import project_observation, project_sections
from autospire.publication import AdvanceReceipt, AdvanceStop, ExecutionEvidence, NativeProgress, Publication, as_object
from autospire.transport import CommandTrace, EngineReply
from autospire.typed_publication import TypedAdvance, TypedDecision


@dataclass(frozen=True, slots=True)
class _Boundary:
    label: str
    scene_type: str
    rows: tuple[SceneEntity, ...]
    relations: tuple[SceneRelation, ...]
    known_collections: frozenset[str]
    routes: tuple[JSONObject | None, ...]
    progress: NativeProgress


def _command(action: str, **args: JSONValue) -> JSONObject:
    return {"cmd": "action", "action": action, "args": args}


def _phase(reply: EngineReply, typed: bool) -> Publication:
    assert reply.trace.response_type == "decision", reply.frame
    if typed:
        assert isinstance(reply.body, TypedDecision), reply.frame
        return Publication.from_typed(reply.body)
    return Publication.from_frame(reply.frame)


async def _boundaries(typed: bool) -> tuple[list[_Boundary], list[CommandTrace]]:
    options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"))
    flags = None if typed else ("--card-parameter-columns", "--combat-action-ir")
    async with await EngineSession.launch(options, legacy_diagnostic=flags) as session:
        start = await session.start_run("ADVANCE-PROBE")
        current = start.publication
        boundaries: list[_Boundary] = []
        traces: list[CommandTrace] = []

        async def visit(command: JSONObject, label: str, expected_phase: str | None = None) -> None:
            nonlocal current
            reply = await session.send_reply(command)
            successor = _phase(reply, typed)
            if expected_phase is not None:
                assert successor.phase == expected_phase
            progress = (ExecutionEvidence.from_receipt(current, command, successor).progress
                        if command["cmd"] == "action" else NativeProgress())
            binding = BoundActions.bind(successor)
            sections = project_sections(successor, binding, model_view=True, index_scene=typed)
            if typed and label in ("rest", "smith selection"):
                assert project_observation(successor.diagnostic(), model_view=True) == sections.canonical()
            records = sections.scene_records if typed else SceneRecords.from_observation(sections.canonical())
            assert records is not None and binding.space is not None
            routes = tuple(binding.route(root.action, successor.revision) if root.action is not None else None
                           for root in binding.space.roots)
            boundaries.append(_Boundary(
                label, records.scene_type, tuple(replace(row, native_reference=None) for row in records.entities),
                records.attention_relations, records.known_collections, routes, progress,
            ))
            traces.append(reply.trace)
            current = successor

        for _ in range(5):
            if current.phase == "map_select":
                break
            command = as_object(current.legal_actions[0]["command"])
            assert command is not None
            await visit(command, "initial")
        assert current.phase == "map_select"
        await session.send_reply({"cmd": "set_player", "gold": 200, "deck": [
            "STRIKE_IRONCLAD", "STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "DEFEND_IRONCLAD", "BASH",
        ]})
        await visit({"cmd": "enter_room", "type": "shop"}, "shop", "shop")
        await visit(_command("leave_room"), "leave shop", "map_select")
        await visit({"cmd": "enter_room", "type": "rest_site"}, "rest", "rest_site")
        smith = next(row for row in current.extensions["choices"] if row["kind"] == "SMITH")
        await visit(_command("choose_option", option_index=smith["index"]), "smith selection", "card_select")
        await visit(_command("select_cards", indices="0"), "smith completion")
        await visit({"cmd": "enter_room", "type": "event", "event": "WOOD_CARVINGS"}, "wood carvings", "event_choice")
        await visit(_command("choose_option", option_index=0), "wood carve selection", "card_select")
        pending: JSONObject = {"cmd": "advance", "revision": current.revision, "max_steps": 1}
        reply = await session.send_reply(pending)
        assert isinstance(reply.body, TypedAdvance) is typed
        receipt = AdvanceReceipt.parse(current, reply.body if isinstance(reply.body, TypedAdvance) else reply.frame, pending)
        assert receipt.stop is AdvanceStop.PENDING and receipt.final is current and receipt.transitions == ()
        binding = BoundActions.bind(current)
        command = binding.route(CompleteAction("choose", selected=(binding.selection_candidates[0].ref,), control="submit"),
                                current.revision)
        assert command is not None
        await visit(command, "wood carve completion")
        await visit({"cmd": "enter_room", "type": "treasure"}, "revealed treasure", "treasure")
        assert current.frame["treasure_stage"] == "revealed"
        await visit({"cmd": "enter_room", "type": "event", "event": "CRYSTAL_SPHERE"}, "crystal event", "event_choice")
        offer = next(row for row in current.extensions["choices"] if row["option_key"].endswith(".PAYMENT_PLAN"))
        await visit(_command("choose_option", option_index=offer["index"]), "crystal board", "event_choice")
        assert boundaries[-1].scene_type == "crystal"
        assert sum(row.record.kind == "crystal_cell" for row in boundaries[-1].rows) == 121
        return boundaries, traces


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_typed_noncombat_scenes_preserve_rows_routes_and_progress() -> None:
    reference, _ = asyncio.run(_boundaries(False))
    candidate, _ = asyncio.run(_boundaries(True))
    assert [frame.label for frame in reference] == [frame.label for frame in candidate]
    for left, right in zip(reference, candidate, strict=True):
        assert left == right, left.label


async def _defeat(typed: bool) -> tuple[str, tuple[NativeProgress, ...], tuple[SceneEntity, ...]]:
    options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"))
    flags = None if typed else ("--card-parameter-columns", "--combat-action-ir")
    async with await EngineSession.launch(options, legacy_diagnostic=flags) as session:
        await session.start_run("typed-terminal-fixture")
        await session.send_reply({"cmd": "set_player", "hp": 1})
        current = _phase(await session.send_reply({"cmd": "enter_room", "type": "combat", "encounter": "NIBBITS_NORMAL"}), typed)
        milestones: list[NativeProgress] = []
        for _ in range(4):
            before = current
            command = BoundActions.bind(before).route(CompleteAction("end_turn"), before.revision)
            assert command is not None
            current = _phase(await session.send_reply(command), typed)
            milestones.append(ExecutionEvidence.from_receipt(before, command, current).progress)
            if current.is_terminal:
                break
        outcome = _native_outcome(current)
        assert outcome in ("run_ended_defeat", "player_death_completed")
        binding = BoundActions.bind(current)
        assert binding.space is None
        sections = project_sections(current, binding, model_view=True, index_scene=typed)
        records = sections.scene_records if typed else SceneRecords.from_observation(sections.canonical())
        assert records is not None and records.scene_type == "terminal"
        return outcome, tuple(milestones), tuple(replace(row, native_reference=None) for row in records.entities)


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_typed_terminal_preserves_native_defeat_evidence() -> None:
    assert asyncio.run(_defeat(False)) == asyncio.run(_defeat(True))


async def _single_enchantment(typed: bool) -> tuple[tuple[JSONValue, ...], tuple[SceneEntity, ...], JSONObject]:
    options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"))
    flags = None if typed else ("--card-parameter-columns", "--combat-action-ir")
    async with await EngineSession.launch(options, legacy_diagnostic=flags) as session:
        await session.start_run("native-enchant-selection")
        await session.send_reply({"cmd": "set_player", "deck": ["BASH", "STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "HEADBUTT"]})
        pending = _phase(await session.send_reply({"cmd": "autospire_debug_obtain_relic", "relic": "PAELS_GROWTH"}), typed)
        assert pending.phase == "card_select"
        header = pending.extensions["prompt"]["enchantment_selection"]
        assert header["kind"] == "ENCHANTMENT.CLONE" and header["confirmation"] == "enchanted_card"
        faces = tuple(row["before"] for row in header["previews"] if "before" in row)
        assert faces and all(isinstance(face, dict) and face.keys() <= {"name", "description"} for face in faces)
        binding = BoundActions.bind(pending)
        sections = project_sections(pending, binding, model_view=True, index_scene=typed)
        records = sections.scene_records if typed else SceneRecords.from_observation(sections.canonical())
        assert records is not None
        action = CompleteAction("choose", selected=(binding.selection_candidates[0].ref,), control="submit")
        command = binding.route(action, pending.revision)
        assert command == _command("select_cards", indices="0")
        after = _phase(await session.send_reply(command), typed)
        assert after.phase == "event_choice"
        assert sum(row.get("enchantment", {}).get("kind") == "ENCHANTMENT.CLONE"
                   for row in after.extensions["cards"] if row.get("enchantment") is not None) == 1
        return faces, tuple(replace(row, native_reference=None) for row in records.entities), command


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_typed_single_enchantment_preserves_original_faces_and_submission() -> None:
    assert asyncio.run(_single_enchantment(False)) == asyncio.run(_single_enchantment(True))
