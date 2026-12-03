"""Fixed native decisions across the public reply and diagnostic channels."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, replace
from pathlib import Path
from subprocess import run
from typing import Literal

import pytest

from autospire import public_decision_pb as wire
from autospire.actions import BoundActions, CompleteAction
from autospire.engine.session import EngineOptions, EngineRuntime, EngineSession
from autospire.engine.transport import CommandTrace, EngineReply
from autospire.json_types import JSONObject, JSONValue
from autospire.observation import project_sections
from autospire.publication import (
    AdvanceReceipt,
    AdvanceStop,
    ExecutionEvidence,
    NativeProgress,
    Publication,
    _exact,
    as_object,
)
from autospire.typed_publication import TypedAdvance, TypedDecision


@dataclass(frozen=True, slots=True)
class _Boundary:
    label: str
    scene_type: str
    routes: tuple[JSONObject | None, ...]
    progress: NativeProgress
    map_choices: JSONValue
    observation: JSONObject
    action_domain: JSONObject
    evidence: ExecutionEvidence | None


def _command(action: str, **args: JSONValue) -> JSONObject:
    return {"cmd": "action", "action": action, "args": args}


def _phase(reply: EngineReply, typed: bool) -> Publication:
    assert reply.trace.response_type == "decision", reply.frame
    if typed:
        assert isinstance(reply.body, TypedDecision), reply.frame
        return Publication.from_typed(reply.body)
    return Publication.from_frame(reply.frame)


def _references(*values: JSONValue) -> dict[str, str]:
    references: dict[str, str] = {}

    def visit(value: JSONValue) -> None:
        if isinstance(value, dict):
            for field in ("key", "ref"):
                if isinstance(reference := value.get(field), str):
                    references.setdefault(reference, f"reference:{len(references)}")
            for child in value.values():
                visit(child)
        elif isinstance(value, list):
            for child in value:
                visit(child)

    # Native object references are allocated independently in each process.
    for value in values:
        visit(value)
    return references


def _normalize(value: JSONValue, references: dict[str, str]) -> JSONValue:
    if isinstance(value, str):
        return references.get(value, value)
    if isinstance(value, list):
        return [_normalize(child, references) for child in value]
    if isinstance(value, dict):
        return {name: _normalize(child, references) for name, child in value.items()}
    return value


def _boundary(
    publication: Publication, binding: BoundActions,
    label: str, evidence: ExecutionEvidence | None = None,
) -> _Boundary:
    sections = project_sections(publication, binding)
    observation = sections.canonical()
    references = _references(observation, binding.actions, publication.extensions)
    facts = _normalize(observation, references)
    domain = _normalize(binding.actions, references)
    assert isinstance(facts, dict) and isinstance(domain, dict)
    routes = () if binding.space is None else tuple(
        binding.route(root.action, publication.revision) if root.action is not None else None
        for root in binding.space.roots
    )
    return _Boundary(label, sections.scene["type"], routes,
                     evidence.progress if evidence is not None else NativeProgress(),
                     publication.diagnostic().get("choices") if publication.phase == "map_select" else None,
                     facts, domain, evidence)


def _assert_boundaries(reference: list[_Boundary], candidate: list[_Boundary]) -> None:
    for left, right in zip(reference, candidate, strict=True):
        assert _exact(left.observation, right.observation), left.label
        assert _exact(left.action_domain, right.action_domain), left.label
        if left.evidence is not None and right.evidence is not None:
            assert _exact(list(left.evidence.disclosures), list(right.evidence.disclosures)), left.label
            left = replace(left, evidence=replace(left.evidence, continuity=right.evidence.continuity))
        assert left == right, left.label


def _assert_stock_price_sources(reply: EngineReply, publication: Publication) -> wire.PublicDecision:
    body = wire.PublicReply.from_binary(reply.payload).body
    assert body is not None and isinstance(body.value, wire.PublicDecision)
    decision = body.value
    diagnostic = publication.diagnostic()
    offers = {(row["offer_kind"], row["index"]): row["price"] for row in publication.extensions["choices"]
              if row.get("offer_kind") in ("card", "relic", "potion")}
    for shelf, kind, faces in (("cards", "card", decision.cards), ("relics", "relic", decision.relics),
                               ("potions", "potion", decision.potions)):
        shown = {row["index"]: row for row in diagnostic[shelf]}
        for face in faces:
            if face.is_stocked:
                assert not face.has_field("cost") and shown[face.index]["cost"] == offers[kind, face.index]
            elif face.has_field("cost"):
                assert shown[face.index]["cost"] == face.cost
    return decision


async def _boundaries(typed: bool) -> tuple[_NativeTrace, list[CommandTrace]]:
    options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"))
    flags = None if typed else ("--card-parameter-columns", "--combat-action-ir")
    async with await EngineSession.launch(options, legacy_diagnostic=flags) as session:
        trace = _NativeTrace()
        start = await session.start_run("ADVANCE-PROBE")
        current = start.publication
        trace.reset(current, "initial start")
        if typed:
            same = await session.send_reply({"cmd": "get_state"})
            assert isinstance(same.body, TypedDecision)
            wire_same = wire.PublicReply.from_binary(same.payload)
            assert not wire_same.card_definitions and not wire_same.card_columns
            original = tuple(block for block in current.retained_public_columns if block.kind == "cards")
            assert original == tuple(block for block in same.body.retained_public_columns if block.kind == "cards")
        boundaries = trace.boundaries
        traces: list[CommandTrace] = []

        async def visit(
            command: JSONObject, label: str, expected_phase: str | None = None, *, action: CompleteAction | None = None,
        ) -> EngineReply:
            nonlocal current
            if command["cmd"] == "action" and action is None:
                action = trace.action(command)
            reply = await session.send_reply(command)
            successor = _phase(reply, typed)
            if expected_phase is not None:
                assert successor.phase == expected_phase
            if action is not None:
                trace.record(successor, command, action, label=label)
            else:
                trace.reset(successor, label)
            if typed and label in ("rest", "smith selection"):
                binding = BoundActions.bind(successor)
                sections = project_sections(successor, binding)
                diagnostic = Publication.from_frame(successor.diagnostic())
                assert project_sections(diagnostic, BoundActions.bind(diagnostic)).canonical() == sections.canonical()
                if label == "rest":
                    repeated = _phase(await session.send_reply({"cmd": "get_state"}), True)
                    warm = project_sections(repeated, BoundActions.bind(repeated))
                    smith = next(row for row in warm.scene["entries"]["value"] if row.get("option_kind") == "SMITH")
                    assert smith["card_argument"]["previews"]["value"]
                    assert warm.card_refs and warm.canonical() == sections.canonical()
            traces.append(reply.trace)
            current = trace.current.publication
            return reply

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
        store = await visit({"cmd": "enter_room", "type": "shop"}, "shop", "shop")
        if typed:
            _assert_stock_price_sources(store, current)
        removal = next(row for row in current.extensions["choices"] if row["action"] == "remove_card")
        assert removal["used"] is False and removal["price"] > 0
        selected = removal["card_argument"]["candidates"][0]
        purchase = CompleteAction("buy", shop_entry=removal["ref"], cards=(selected,))
        command = BoundActions.bind(current).route(purchase, current.revision)
        assert command == _command("remove_card", indices="0")
        await visit(command, "shop used removal", "shop", action=purchase)
        entries = boundaries[-1].observation["scene"]["entries"]["value"]
        used = next(row for row in entries if row.get("kind") == "removal_service")
        assert used["used"] == {"state": "known", "value": True}
        assert used["price"] == {"state": "not_applicable"}
        stocked = next(row for row in current.extensions["choices"] if row["action"] == "buy_potion" and row["enabled"])
        sold = await visit(_command("buy_potion", potion_index=stocked["index"]), "shop sold potion", "shop")
        if typed:
            stock = _assert_stock_price_sources(sold, current)
            sold_slot = next(face for face in stock.potions if face.index == stocked["index"])
            assert not sold_slot.is_stocked and sold_slot.has_field("cost")
        await visit(_command("leave_room"), "leave shop", "map_select")
        await visit({"cmd": "enter_room", "type": "rest_site"}, "rest", "rest_site")
        smith = next(row for row in current.extensions["choices"] if row["kind"] == "SMITH")
        assert smith["card_argument"]["submission"] == "open_selection"
        await visit(_command("choose_option", option_index=smith["index"]), "smith selection", "card_select")
        smith_pick = CompleteAction("choose", selected=(trace.current.binding.selection_candidates[0].ref,), control="submit")
        completed = await visit(_command("select_cards", indices="0"), "smith completion", action=smith_pick)
        if typed:
            changed = wire.PublicReply.from_binary(completed.payload)
            assert len(changed.card_columns) == 1
            assert not changed.card_definitions
        await visit({"cmd": "enter_room", "type": "event", "event": "WOOD_CARVINGS"}, "wood carvings", "event_choice")
        await visit(_command("choose_option", option_index=0), "wood carve selection", "card_select")
        pending: JSONObject = {"cmd": "advance", "revision": current.revision, "max_steps": 1}
        reply = await session.send_reply(pending)
        assert isinstance(reply.body, TypedAdvance) is typed
        receipt = AdvanceReceipt.parse(current, reply.body if isinstance(reply.body, TypedAdvance) else reply.frame, pending)
        assert receipt.stop is AdvanceStop.PENDING and receipt.final is current and receipt.transitions == ()
        binding = BoundActions.bind(current)
        wood_pick = CompleteAction("choose", selected=(binding.selection_candidates[0].ref,), control="submit")
        command = binding.route(wood_pick, current.revision)
        assert command is not None
        await visit(command, "wood carve completion", action=wood_pick)
        await visit({"cmd": "enter_room", "type": "treasure"}, "unopened treasure", "treasure")
        assert current.frame["treasure_stage"] == "unopened"
        await visit(_command("open_chest"), "revealed treasure", "treasure")
        assert current.frame["treasure_stage"] == "revealed"
        await visit(_command("take_reward", reward_index=0), "take treasure")
        await visit({"cmd": "enter_room", "type": "event", "event": "SLIPPERY_BRIDGE"}, "slippery bridge", "event_choice")
        for suffix, phase in ((".HOLD_ON_0", "event_choice"), (".OVERCOME", "map_select")):
            option = next(row for row in current.extensions["choices"] if row["option_key"].endswith(suffix))
            await visit(_command("choose_option", option_index=option["index"]), suffix, phase)
            evidence = boundaries[-1].evidence
            assert evidence is not None
            if phase == "event_choice":
                assert evidence.disclosure_coverage == "not_provided" and not evidence.disclosures
            else:
                assert evidence.disclosure_coverage == "partial"
                notice, = evidence.disclosures
                assert notice["kind"] == "notice"
                assert notice["event_page"]["page_key"] == "SLIPPERY_BRIDGE.pages.OVERCOME.description"
        repeated = await visit({"cmd": "get_state"}, "bridge successor read", "map_select")
        assert "disclosures" not in _phase(repeated, typed).frame
        await visit({"cmd": "enter_room", "type": "event", "event": "CRYSTAL_SPHERE"}, "crystal event", "event_choice")
        offer = next(row for row in current.extensions["choices"] if row["option_key"].endswith(".PAYMENT_PLAN"))
        opened = await visit(_command("choose_option", option_index=offer["index"]), "crystal board", "event_choice")
        assert boundaries[-1].scene_type == "crystal"
        assert len(boundaries[-1].observation["scene"]["cells"]) == 121
        first = current.crystal_columns
        if typed:
            assert first is not None
            installed = wire.PublicReply.from_binary(opened.payload)
            assert len(installed.crystal_layouts) == len(installed.crystal_cells) == 1
            reply = await session.send_reply({"cmd": "get_state"})
            assert isinstance(reply.body, TypedDecision)
            repeated = wire.PublicReply.from_binary(reply.payload)
            assert not repeated.crystal_layouts and not repeated.crystal_cells
            assert reply.body.crystal is not None
            assert reply.body.crystal.references is first.references
            assert reply.body.crystal._cells is first._cells
            first_crystal = tuple(block for block in current.retained_public_columns
                                  if block.kind.startswith("crystal_"))
            second_crystal = tuple(block for block in reply.body.retained_public_columns
                                   if block.kind.startswith("crystal_"))
            assert first_crystal == second_crystal
            assert first_crystal[-1].nbytes == 363
        binding = BoundActions.bind(current)
        assert binding.space is not None
        target = next(root.action for root in binding.space.roots if root.action is not None)
        command = binding.route(target, current.revision)
        assert command is not None
        updated = await visit(command, "crystal board after divination", action=target)
        if typed:
            assert first is not None
            delta = wire.PublicReply.from_binary(updated.payload)
            assert not delta.crystal_layouts and len(delta.crystal_cells) == 1
            assert current.crystal_columns is not None
            assert current.crystal_columns.references is first.references
            assert current.crystal_columns._cells is not first._cells
            assert current.crystal_columns.divinations_remaining < first.divinations_remaining
        return trace, traces


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_typed_noncombat_scenes_preserve_rows_routes_and_progress() -> None:
    candidate, typed_calls = asyncio.run(_boundaries(True))
    reference, legacy_calls = asyncio.run(_boundaries(False))
    assert [(call.command, call.response_type) for call in legacy_calls] == [
        (call.command, call.response_type) for call in typed_calls
    ]
    _assert_trace(reference, candidate)


@dataclass(frozen=True, slots=True)
class _Execution:
    command: JSONObject
    automatic: bool
    prefixes: tuple[JSONObject, ...]
    outcome: str | None


@dataclass(frozen=True, slots=True)
class _BoundDecision:
    publication: Publication
    binding: BoundActions


class _NativeTrace:
    def __init__(self) -> None:
        self.boundaries: list[_Boundary] = []
        self.executions: list[_Execution] = []

    def reset(self, publication: Publication, label: str) -> None:
        self.current = _BoundDecision(publication, BoundActions.bind(publication))
        self.boundaries.append(_boundary(publication, self.current.binding, label))

    def action(self, command: JSONObject) -> CompleteAction:
        current = self.current
        assert current.binding.space is not None
        action, = (root.action for root in current.binding.space.roots if root.action is not None
                   and current.binding.route(root.action, current.publication.revision) == command)
        return action

    def record(
        self, after: Publication, command: JSONObject, action: CompleteAction, *,
        automatic: bool = False, evidence: ExecutionEvidence | None = None, label: str | None = None,
    ) -> None:
        before = self.current
        space = before.binding.space
        assert space is not None and before.publication.is_direct_successor(after)
        assert before.binding.route(action, before.publication.revision) == command
        after = after.carrying_issues_from(before.publication)
        if evidence is None:
            evidence = ExecutionEvidence.from_receipt(before.publication, command, after)
        binding = space.root_and_tokens_for(action)
        assert binding is not None
        root, sequence = binding
        references = _references(project_sections(before.publication, before.binding).canonical(),
                                 before.binding.actions, before.publication.extensions)
        prefixes = []
        for index, token in enumerate(sequence):
            prefix = space.inspect(sequence[:index], root)
            domain_prefix = space.inspect(sequence[:index])
            assert prefix.kind == "branch" and token in prefix.tokens
            assert domain_prefix.kind == "branch" and token in domain_prefix.tokens
            prefixes.append({
                "root": [_normalize(candidate.json, references) for candidate in prefix.tokens],
                "domain": [_normalize(candidate.json, references) for candidate in domain_prefix.tokens],
            })
        complete = space.inspect(sequence, root)
        assert complete.kind == "complete" and complete.action == action
        assert not automatic or not space.has_choice
        outcome = after.frame["outcome_source"] if after.is_terminal else None
        assert outcome is None or isinstance(outcome, str)
        self.executions.append(_Execution(command, automatic, tuple(prefixes), outcome))
        self.current = _BoundDecision(after, BoundActions.bind(after))
        self.boundaries.append(_boundary(after, self.current.binding, label if label is not None else after.phase,
                                         evidence))


async def _confirmed_trace(typed: bool, scenario: Literal["automatic", "ordered"]) -> _NativeTrace:
    options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"))
    flags = None if typed else ("--card-parameter-columns", "--combat-action-ir")
    async with await EngineSession.launch(options, legacy_diagnostic=flags) as session:
        trace = _NativeTrace()
        seed = {"automatic": "ADVANCE-PROBE", "ordered": "jester-2nd"}[scenario]
        start = await session.start_run(seed)
        trace.reset(start.publication, "initial")

        async def submit(name: str, phase: str, **args: JSONValue) -> None:
            command = _command(name, **args)
            action = trace.action(command)
            after = _phase(await session.send_reply(command), typed)
            assert after.phase == phase
            trace.record(after, command, action)

        if scenario == "ordered":
            for _ in range(5):
                if trace.current.publication.phase == "map_select":
                    break
                command = as_object(trace.current.publication.legal_actions[0]["command"])
                assert command is not None
                trace.record(_phase(await session.send_reply(command), typed), command, trace.action(command))
            assert trace.current.publication.phase == "map_select"
            event = await session.send_reply({"cmd": "enter_room", "type": "event", "event": "LUMINOUS_CHOIR"})
            trace.reset(_phase(event, typed), "choir")
            await submit("choose_option", "card_select", option_index=0)
            current = trace.current
            chosen = tuple(current.binding.selection_candidates[index].ref for index in (1, 0))
            action = CompleteAction("choose", selected=chosen, control="submit")
            space = current.binding.space
            assert space is not None and (root := space.root_for(action)) is not None and space.is_ordered(root)
            command = current.binding.route(action, current.publication.revision)
            assert command == _command("select_cards", indices="1,0")
            trace.record(_phase(await session.send_reply(command), typed), command, action)
            assert trace.current.publication.phase == "map_select"
            return trace

        # The same opening and fixed commands as the native automatic-advance fixture.
        await submit("choose_option", "map_select", option_index=0)
        setup = await session.send_reply({"cmd": "set_player", "deck": ["BLUDGEON"] * 5, "potions": []})
        trace.reset(_phase(setup, typed), "fixed deck")
        await submit("select_map_node", "combat_play", col=0, row=1)
        player = trace.boundaries[-1].observation["player"]
        combat = player["combat"]["value"]
        assert _exact(player["block"], {"state": "known", "value": 0})
        assert {"state": "unknown"} == combat["draw"]["value"]["sequence"]
        await submit("play_card", "combat_play", card_index=0, target_index=0)
        if typed:
            proof = trace.boundaries[-1].evidence
            assert proof is not None and proof.continuity.hand_pairs == tuple((i + 1, i) for i in range(4))
            assert proof.continuity.enemy_pairs == ((0, 0),)
            repeated = _phase(await session.send_reply({"cmd": "get_state"}), typed)
            assert repeated.revision == trace.current.publication.revision
            assert "entity_continuity" not in repeated.frame
        await submit("end_turn", "combat_play")
        if typed:
            proof = trace.boundaries[-1].evidence
            assert proof is not None and not proof.continuity.hand_pairs
            assert proof.continuity.enemy_pairs == ((0, 0),)
        await submit("play_card", "reward_screen", card_index=0, target_index=0)
        await submit("take_reward", "reward_screen", reward_index=0)
        await submit("take_reward", "reward_screen", reward_index=0)
        await submit("discard_potion", "reward_screen", potion_index=0)
        await submit("take_reward", "card_reward", reward_index=0)
        await submit("select_card_reward", "reward_screen", card_index=0)
        for command_name, phase, stop in (("leave_rewards", "map_select", AdvanceStop.BUDGET),
                                          ("select_map_node", "combat_play", AdvanceStop.EXTERNAL)):
            current = trace.current.publication
            request: JSONObject = {"cmd": "advance", "revision": current.revision, "max_steps": 1}
            reply = await session.send_reply(request)
            assert isinstance(reply.body, TypedAdvance) is typed
            receipt = AdvanceReceipt.parse(current, reply.body if isinstance(reply.body, TypedAdvance) else reply.frame,
                                           request)
            transition, = receipt.transitions
            assert receipt.stop is stop and transition.before is current and transition.completed
            assert transition.command["action"] == command_name and receipt.final.phase == phase
            trace.record(transition.after, transition.command, trace.action(transition.command), automatic=True,
                         evidence=transition.evidence)
        assert trace.boundaries[-1].progress.value == {
            "state": "known", "value": {"floors_by_act": [1, 0, 0], "bosses_by_act": [0, 0, 0]},
        }
        return trace


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
@pytest.mark.parametrize("scenario", ["automatic", "ordered"])
def test_fixed_native_execution_preserves_routes_and_advance_evidence(
    scenario: Literal["automatic", "ordered"],
) -> None:
    candidate = asyncio.run(_confirmed_trace(True, scenario))
    reference = asyncio.run(_confirmed_trace(False, scenario))
    _assert_trace(reference, candidate)


def _assert_trace(reference: _NativeTrace, candidate: _NativeTrace) -> None:
    _assert_boundaries(reference.boundaries, candidate.boundaries)
    for left, right in zip(reference.executions, candidate.executions, strict=True):
        assert left == right, left.command


type _PickerOrVictory = Literal["cancel", "normalized", "victory"]


async def _picker_or_victory(
    typed: bool, scenario: _PickerOrVictory,
) -> _NativeTrace:
    options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"))
    flags = None if typed else ("--card-parameter-columns", "--combat-action-ir")
    seeds = {"cancel": "cook-removal-order", "normalized": "paels-tooth-order-1", "victory": "death-wait"}
    async with await EngineSession.launch(options, legacy_diagnostic=flags) as session:
        trace = _NativeTrace()
        start = await session.start_run(seeds[scenario])
        trace.reset(start.publication, "initial")

        async def send(command: JSONObject, action: CompleteAction | None = None) -> Publication:
            selected = trace.action(command) if action is None else action
            successor = _phase(await session.send_reply(command), typed)
            trace.record(successor, command, selected)
            return successor

        if scenario == "cancel":
            await session.send_reply({"cmd": "set_player", "hp": 40, "max_hp": 80, "gold": 100,
                                      "relics": ["MEAT_CLEAVER"], "potions": ["FRUIT_JUICE"],
                                      "deck": ["BASH", "BASH", "ASCENDERS_BANE", "DOUBT", "DEFEND_IRONCLAD"]})
            rest = _phase(await session.send_reply({"cmd": "enter_room", "type": "rest_site"}), typed)
            trace.reset(rest, "cook")
            cook = next(row for row in rest.extensions["choices"] if row["kind"] == "COOK")
            assert cook["card_argument"]["submission"] == "open_selection"
            picker = await send(_command("choose_option", option_index=cook["index"]))
            assert picker.phase == "card_select" and picker.extensions["prompt"]["cancelable"] is True
            cancel = CompleteAction("choose", control="cancel")
            command = trace.current.binding.route(cancel, picker.revision)
            assert command == _command("select_cards", indices="")
            restored = await send(command, cancel)
            assert restored.phase == "rest_site"
            assert {"kind": "cancel"} in trace.executions[-1].prefixes[-1]["root"]
            assert {"kind": "list_end"} not in trace.executions[-1].prefixes[-1]["root"]
            assert _exact(restored.frame["player"], rest.frame["player"])
            assert _exact(restored.extensions["cards"], rest.extensions["cards"])
            return trace

        if scenario == "normalized":
            await session.send_reply({"cmd": "set_player", "deck": [
                "BASH", "BASH", "ANGER", "STRIKE_IRONCLAD", "BLUDGEON", "CINDER",
            ]})
            pael = _phase(await session.send_reply({"cmd": "enter_room", "type": "event", "event": "PAEL"}), typed)
            trace.reset(pael, "pael")
            tooth = next(row for row in pael.extensions["choices"] if row["option_key"].endswith(".PAELS_TOOTH"))
            picker = await send(_command("choose_option", option_index=tooth["index"]))
            assert picker.phase == "card_select"
            assert picker.extensions["prompt"]["submission_order_normalization"] == "definition_ordinal_v1"
            binding = trace.current.binding
            refs = tuple(candidate.ref for candidate in binding.selection_candidates)
            assert len(refs) == 6 and refs[0] != refs[1]
            unsorted = CompleteAction("choose", selected=tuple(refs[index] for index in (5, 1, 3, 2, 0)), control="submit")
            assert binding.route(unsorted, picker.revision) is None
            normalized = CompleteAction("choose", selected=tuple(refs[index] for index in (2, 1, 0, 5, 3)), control="submit")
            command = binding.route(normalized, picker.revision)
            assert command == _command("select_cards", indices="2,1,0,5,3")
            other_tie_order = replace(normalized, selected=tuple(refs[index] for index in (2, 0, 1, 5, 3)))
            assert binding.route(other_tie_order, picker.revision) == _command("select_cards", indices="2,0,1,5,3")
            after = await send(command, normalized)
            assert after.phase == "map_select"
            deck = [row["kind"] for row in after.extensions["cards"] if row["zone"] == "deck"]
            assert deck == ["CARD.BLUDGEON"]
            assert any(row["kind"] == "RELIC.PAELS_TOOTH" for row in after.extensions["relics"])
            return trace

        await send(_command("choose_option", option_index=0))
        await session.send_reply({"cmd": "set_player", "hp": 45, "max_hp": 105})
        architect = _phase(await session.send_reply({"cmd": "enter_room", "type": "event", "event": "THE_ARCHITECT"}), typed)
        trace.reset(architect, "architect")
        current = architect
        for _ in range(6):
            if current.is_terminal:
                break
            assert current.phase == "event_choice" and len(current.legal_actions) == 1
            current = await send(_command("choose_option", option_index=0))
        assert current.is_terminal and current.frame["victory"] is True
        assert trace.executions[-1].outcome == "run_ended_victory"
        assert current.frame["player"]["hp"] == 45
        return trace


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
@pytest.mark.parametrize("scenario", ["cancel", "normalized", "victory"])
def test_native_picker_boundaries_and_architect_outcome(scenario: _PickerOrVictory) -> None:
    candidate = asyncio.run(_picker_or_victory(True, scenario))
    reference = asyncio.run(_picker_or_victory(False, scenario))
    _assert_trace(reference, candidate)


async def _binary_defeat(
    runtime: EngineRuntime, seed: str, setup: JSONObject, enter: JSONObject, end_turn: JSONObject,
) -> tuple[Publication, Publication]:
    async with await EngineSession.launch(runtime.options, runtime=runtime) as session:
        await session.start_run(seed)
        await session.send_reply(setup)
        before = _phase(await session.send_reply(enter), True)
        assert BoundActions.bind(before).route(CompleteAction("end_turn"), before.revision) == end_turn
        after = _phase(await session.send_reply(end_turn), True)
        return before, after


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_typed_terminal_preserves_native_defeat_evidence() -> None:
    options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"))
    runtime = EngineRuntime.resolve(options)
    seed = "typed-terminal-fixture"
    setup: JSONObject = {"cmd": "set_player", "hp": 1}
    enter: JSONObject = {"cmd": "enter_room", "type": "combat", "encounter": "NIBBITS_NORMAL"}
    end_turn = _command("end_turn")
    binary_before, binary_after = asyncio.run(_binary_defeat(runtime, seed, setup, enter, end_turn))

    # The diagnostic EngineSession uses framed Struct. Invoke the text CLI here
    # so this comparison also covers wire-level JSON.
    commands = (options.start_command(seed), setup, enter, end_turn, {"cmd": "quit"})
    result = run(
        [str(runtime.host.path), str(runtime.assembly.path), "--card-parameter-columns", "--combat-action-ir"],
        cwd=runtime.fork, env=runtime.environment, encoding="utf-8", capture_output=True, check=True,
        input="".join(json.dumps(command) + "\n" for command in commands), timeout=options.timeout,
    )
    ready, start, configured, combat, defeat, quit_reply = (
        json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")
    )
    assert [frame["type"] for frame in (ready, start, configured, combat, defeat, quit_reply)] == [
        "ready", "decision", "decision", "decision", "decision", "quit_result",
    ]

    reference, candidate = _NativeTrace(), _NativeTrace()
    for trace, before, after in (
        (reference, Publication.from_frame(combat), Publication.from_frame(defeat)),
        (candidate, binary_before, binary_after),
    ):
        assert after.is_terminal and after.frame["victory"] is False
        trace.reset(before, "low hp")
        trace.record(after, end_turn, CompleteAction("end_turn"))
        assert trace.executions[-1].outcome == "player_death_completed"
        assert trace.boundaries[-1].scene_type == "terminal"
    assert binary_after.extensions["cards"]
    player_numbers = next(block for block in binary_after.retained_public_columns if block.kind == "player_numbers")
    assert player_numbers.numeric["hp"].tolist() == [0]
    assert binary_after.diagnostic()["player"]["hp"] == binary_after.frame["player"]["hp"] == 0
    _assert_trace(reference, candidate)


async def _single_enchantment(typed: bool) -> tuple[tuple[JSONValue, ...], JSONValue, JSONObject]:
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
        observation = project_sections(pending, binding).canonical()
        action = CompleteAction("choose", selected=(binding.selection_candidates[0].ref,), control="submit")
        command = binding.route(action, pending.revision)
        assert command == _command("select_cards", indices="0")
        after = _phase(await session.send_reply(command), typed)
        assert after.phase == "event_choice"
        assert sum(row.get("enchantment", {}).get("kind") == "ENCHANTMENT.CLONE"
                   for row in after.extensions["cards"] if row.get("enchantment") is not None) == 1
        return faces, _normalize(observation, _references(observation, pending.extensions)), command


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_typed_single_enchantment_preserves_original_faces_and_submission() -> None:
    assert asyncio.run(_single_enchantment(False)) == asyncio.run(_single_enchantment(True))


async def _inventory_boundaries(typed: bool, character: str) -> tuple[JSONValue, ...]:
    options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"), character=character)
    flags = None if typed else ("--card-parameter-columns", "--combat-action-ir")
    async with await EngineSession.launch(options, legacy_diagnostic=flags) as session:
        await session.start_run("exact-inventory-columns")
        if character == "Defect":
            await session.send_reply({"cmd": "set_player", "potions": ["STRENGTH_POTION", "FIRE_POTION"]})
        else:
            await session.send_reply({"cmd": "set_player", "deck": ["BODYGUARD"] * 5})
        opened = await session.send_reply({"cmd": "enter_room", "type": "combat", "encounter": "NIBBITS_NORMAL"})
        before = _phase(opened, typed)

        def rows(publication: Publication) -> JSONValue:
            observed = project_sections(publication, BoundActions.bind(publication))
            facts = observed.canonical()
            if typed:
                diagnostic = publication.diagnostic()
                for field in ("hp", "max_hp", "block", "gold", "max_potion_count", "deck_size"):
                    assert diagnostic["player"][field] == publication.frame["player"][field]
                assert diagnostic["energy"] == publication.frame["energy"]
                assert diagnostic["autospire"]["orb_slots"] == publication.extensions["orb_slots"]
            return _normalize(facts, _references(facts, publication.extensions))

        captured = [rows(before)]
        if typed:
            repeated = await session.send_reply({"cmd": "get_state"})
            assert not wire.PublicReply.from_binary(repeated.payload).scene_entity_columns
            current_blocks = {block.kind: block for block in before.retained_public_columns}
            rebound = _phase(repeated, True)
            assert current_blocks == {block.kind: block for block in rebound.retained_public_columns if block.kind in current_blocks}

        if character == "Defect":
            assert captured[0]["player"]["combat"]["value"]["orbs"]["value"]
            assert captured[0]["player"]["relics"]["value"]
            potion = before.extensions["potions"][0]
            action = CompleteAction("use", source=potion["ref"])
        else:
            card = next(row for row in before.extensions["cards"] if row["zone"] == "hand")
            action = CompleteAction("use", source=card["ref"])
        command = BoundActions.bind(before).route(action, before.revision)
        assert command is not None
        updated = await session.send_reply(command)
        after = _phase(updated, typed)
        captured.append(rows(after))
        if character == "Defect":
            remaining, = after.extensions["potions"]
            assert (remaining["kind"], remaining["index"], remaining["slot"]) == ("POTION.FIRE_POTION", 0, 1)
            assert after.diagnostic()["player"]["potions"][0]["index"] == 0
            potion, = captured[1]["player"]["potions"]["value"]
            assert potion["position"] == {"state": "known", "value": 1}
            assert potion["definition"] == {"state": "known", "value": "POTION.FIRE_POTION"}
            assert any(power["definition"] == {"state": "known", "value": "POWER.STRENGTH_POWER"}
                       for power in captured[1]["player"]["powers"]["value"])
            if typed:
                families = {asset.family for asset in wire.PublicReply.from_binary(updated.payload).scene_entity_columns}
                assert families == {wire.InstalledSceneEntityColumns.Family.POWER, wire.InstalledSceneEntityColumns.Family.POTION}
        else:
            assert captured[1]["player"]["combat"]["value"]["pets"]["value"]
        return tuple(captured)


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
@pytest.mark.parametrize("character", ["Defect", "Necrobinder"])
def test_typed_inventory_families_preserve_exact_rows_and_change_independently(character: str) -> None:
    assert asyncio.run(_inventory_boundaries(False, character)) == asyncio.run(_inventory_boundaries(True, character))


async def _reward_boundaries(typed: bool) -> tuple[JSONValue, JSONValue]:
    options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"))
    flags = None if typed else ("--card-parameter-columns", "--combat-action-ir")
    async with await EngineSession.launch(options, legacy_diagnostic=flags) as session:
        await session.start_run("exact-reward-columns")
        await session.send_reply({"cmd": "set_player", "hp": 1000, "max_hp": 1000, "deck": ["BLUDGEON"] * 5})
        opened = await session.send_reply({"cmd": "enter_room", "type": "combat", "encounter": "NIBBITS_NORMAL"})
        current = _phase(opened, typed)
        for _ in range(12):
            if current.phase == "reward_screen":
                break
            binding = BoundActions.bind(current)
            assert binding.space is not None
            routes = [binding.route(root.action, current.revision) for root in binding.space.roots if root.action is not None]
            command = next((route for route in routes if route is not None and route["action"] == "play_card"), None)
            if command is None:
                command = binding.route(CompleteAction("end_turn"), current.revision)
            assert command is not None
            current = _phase(await session.send_reply(command), typed)
        assert current.phase == "reward_screen"
        installed = await session.send_reply({"cmd": "autospire_debug_rewards", "gold": 16_777_217,
                                              "potion": "STRENGTH_POTION", "relic": "SILVER_CRUCIBLE"})
        current = _phase(installed, typed)

        def rows(publication: Publication) -> JSONValue:
            observed = project_sections(publication, BoundActions.bind(publication))
            return _normalize(observed.scene["entries"], _references(observed.scene))

        initial = current.extensions["rewards"]
        assert [row["index"] for row in initial] == [0, 1, 2]
        assert initial[0]["kind"] == initial[0]["reward_type"] == "gold" and initial[0]["amount"] == 16_777_217
        assert current.extensions["choices"] == []
        reference = initial[0]["ref"]
        receipt = rows(current)
        command = BoundActions.bind(current).route(CompleteAction("take_reward", reward=reference), current.revision)
        assert command == _command("take_reward", reward_index=0)
        changed = await session.send_reply(command)
        next_decision = _phase(changed, typed)
        assert [row["index"] for row in next_decision.extensions["rewards"]] == [0, 1]
        if typed:
            actual = wire.PublicReply.from_binary(changed.payload)
            families = wire.InstalledSceneEntityColumns.Family
            assert {asset.family for asset in actual.scene_entity_columns} == {families.REWARD, families.PLAYER_NUMBERS}
            assert next_decision.frame["player"]["gold"] - current.frame["player"]["gold"] == 16_777_217
        return receipt, rows(next_decision)


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_typed_rewards_preserve_exact_values_and_rebased_native_indices() -> None:
    assert asyncio.run(_reward_boundaries(False)) == asyncio.run(_reward_boundaries(True))


async def _selection_prompt(
    typed: bool, phase: str,
) -> tuple[_NativeTrace, tuple[JSONObject, ...]]:
    options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"))
    flags = None if typed else ("--card-parameter-columns", "--combat-action-ir")
    bundle = phase == "bundle_select"
    async with await EngineSession.launch(options, legacy_diagnostic=flags) as session:
        trace = _NativeTrace()
        start = await session.start_run("run_5" if bundle else "jester-2nd")
        event = start.publication
        trace.reset(event, "opening prompt event")
        suffix = ".SCROLL_BOXES" if bundle else ".KALEIDOSCOPE"
        offer = next(row for row in event.extensions["choices"] if row["option_key"].endswith(suffix))
        command = _command("choose_option", option_index=offer["index"])
        current = _phase(await session.send_reply(command), typed)
        trace.record(current, command, trace.action(command))
        if not bundle:
            assert current.phase == "reward_screen"
            command = _command("take_reward", reward_index=0)
            current = _phase(await session.send_reply(command), typed)
            trace.record(current, command, trace.action(command))
        assert current.phase == phase
        prompt = current.extensions["prompt"]
        candidates = prompt["candidates"]
        if bundle:
            assert candidates and all(candidate["cards"] for candidate in candidates)
        else:
            assert prompt["alternatives"] and any(row["kind"] == "Skip" for row in prompt["alternatives"])
            assert current.diagnostic()["from_event"] is current.frame["from_event"] is prompt["from_event"]

        binding = trace.current.binding
        assert binding.space is not None
        if typed:
            assert any(block.kind == "candidates" for block in current.retained_public_columns)
            repeated = await session.send_reply({"cmd": "get_state"})
            assert not wire.PublicReply.from_binary(repeated.payload).scene_entity_columns
            assert _phase(repeated, True).extensions["prompt"] == prompt
        exact_routes: list[JSONObject] = []
        for group, action, argument in (
            (candidates, "select_bundle" if bundle else "select_card_reward", "bundle_index" if bundle else "card_index"),
            (prompt.get("alternatives", []), "select_reward_alternative", "alternative_index"),
        ):
            for row in group:
                selected = CompleteAction("choose", selected=(row["ref"],), control="submit")
                route = binding.route(selected, current.revision)
                assert route == _command(action, **{argument: row["index"]})
                exact_routes.append(route)
        result = _phase(await session.send_reply(exact_routes[0]), typed)
        assert result.phase != phase
        trace.record(result, exact_routes[0], trace.action(exact_routes[0]))
        return trace, tuple(exact_routes)


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
@pytest.mark.parametrize("phase", ["bundle_select", "card_reward"])
def test_typed_prompt_assets_preserve_bundle_and_card_reward_choices(phase: str) -> None:
    candidate, typed_routes = asyncio.run(_selection_prompt(True, phase))
    reference, legacy_routes = asyncio.run(_selection_prompt(False, phase))
    assert legacy_routes == typed_routes
    _assert_trace(reference, candidate)


async def _retained_enemy_body(typed: bool) -> JSONValue:
    options = EngineOptions(Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"))
    flags = None if typed else ("--card-parameter-columns", "--combat-action-ir")
    async with await EngineSession.launch(options, legacy_diagnostic=flags) as session:
        await session.start_run("decimillipede-retained-columns")
        await session.send_reply({"cmd": "set_player", "hp": 1000, "max_hp": 1000, "deck": ["BLUDGEON"] * 5})
        current = _phase(await session.send_reply({"cmd": "enter_room", "type": "combat", "encounter": "DECIMILLIPEDE_ELITE"}), typed)
        before = current.extensions["retained_enemy_bodies"]
        assert before == {"source": "native_visible_body_v1", "bodies": []}
        for _ in range(12):
            target = current.extensions["enemies"][0]["ref"]
            binding = BoundActions.bind(current)
            assert binding.space is not None
            action = next((root.action for root in binding.space.roots if root.action is not None and root.action.target == target), None)
            command = binding.route(action if action is not None else CompleteAction("end_turn"), current.revision)
            assert command is not None
            reply = await session.send_reply(command)
            after = _phase(reply, typed)
            evidence = ExecutionEvidence.from_receipt(current, command, after)
            current = after
            census = current.extensions["retained_enemy_bodies"]
            if census["bodies"]:
                assert evidence.continuity.removed_enemies == ()
                break
        retained, = (row["ref"] for row in census["bodies"])
        assert (retained != target) is typed
        assert all(row["ref"] != retained for row in current.extensions["enemies"])
        binding = BoundActions.bind(current)
        assert binding.space is not None and all(root.action is None or root.action.target != retained for root in binding.space.roots)
        observed = project_sections(current, binding)
        bodies = observed.scene["battle"]["value"]["retained_enemy_bodies"]
        assert [body["key"] for body in bodies["value"]] == [retained]
        if typed:
            columns = wire.PublicReply.from_binary(reply.payload).scene_entity_columns
            family = wire.InstalledSceneEntityColumns.Family.RETAINED_ENEMY_BODY
            assert sum(asset.family == family for asset in columns) == 1
            repeated = await session.send_reply({"cmd": "get_state"})
            assert not any(asset.family == family for asset in wire.PublicReply.from_binary(repeated.payload).scene_entity_columns)
            assert _phase(repeated, True).extensions["retained_enemy_bodies"] == census
        return _normalize(bodies, _references(bodies))


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_typed_retained_enemy_body_is_visible_but_not_a_legal_target() -> None:
    assert asyncio.run(_retained_enemy_body(False)) == asyncio.run(_retained_enemy_body(True))


async def _combat_boundaries(
    columns: bool, *, action_ir: bool = False, typed: bool = False,
) -> _NativeTrace:
    options = EngineOptions(
        Path("vendor/sts2-cli"), Path(".local/runtime/dotnet/dotnet"),
    )
    flags = tuple(flag for selected, flag in (
        (columns, "--card-parameter-columns"), (action_ir, "--combat-action-ir"),
    ) if selected)
    enter = {"cmd": "enter_room", "type": "combat", "encounter": "NIBBITS_NORMAL"}
    async with await EngineSession.launch(options, legacy_diagnostic=None if typed else flags) as session:
        await session.start_run("card-parameter-columns")
        await session.send({"cmd": "set_player", "deck": ["PURITY", "BASH", "STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "WOUND"]})
        publication = _phase(await session.send_reply(enter), typed)
        trace = _NativeTrace()
        trace.reset(publication, "purity combat")
        for expected in ("combat_play", "card_select", "combat_play"):
            assert publication.phase == expected
            assert ("card_parameter_format" in publication.extensions) is columns
            assert (publication.combat_domain is not None) is action_ir
            assert publication.is_typed is typed
            assert ("legal_actions" in publication.extensions) is not action_ir
            if expected == "card_select":
                prompt = publication.extensions["prompt"]
                assert isinstance(prompt, dict) and ("candidates" in prompt) is not action_ir
            if len(trace.boundaries) == 3:
                break
            if expected == "combat_play":
                cards = publication.extensions["cards"]
                assert isinstance(cards, list)
                purity = next(row for row in cards if isinstance(row, dict) and row["zone"] == "hand" and row["kind"] == "CARD.PURITY")
                ref = purity["ref"]
                assert isinstance(ref, str)
                action = CompleteAction("use", source=ref)
            else:
                action = CompleteAction("choose", control="submit", selected=())
            command = trace.current.binding.route(action, publication.revision)
            assert command is not None
            if expected == "card_select":
                assert command == _command("select_cards", indices="")
            publication = _phase(await session.send_reply(command), typed)
            trace.record(publication, command, action)
        assert {"kind": "list_end"} in trace.executions[-1].prefixes[-1]["root"]
        warm = await session.start_run("card-column-warm", reuse=True)
        assert ("card_parameter_format" in warm.publication.extensions) is columns
        if action_ir:
            warmed_combat = _phase(await session.send_reply(enter), typed)
            assert warmed_combat.combat_domain is not None
            assert "legal_actions" not in warmed_combat.extensions
        return trace


@pytest.mark.native_engine
@pytest.mark.skipif(os.getenv("AUTOSPIRE_NATIVE_TESTS") != "1", reason="requires the local C# game runtime")
def test_native_card_parameters_and_empty_hand_submission_match_public_channels() -> None:
    reference = asyncio.run(_combat_boundaries(False))
    for columns, action_ir, typed in ((True, False, False), (False, True, False), (True, True, False), (True, True, True)):
        candidate = asyncio.run(_combat_boundaries(columns, action_ir=action_ir, typed=typed))
        _assert_trace(reference, candidate)
