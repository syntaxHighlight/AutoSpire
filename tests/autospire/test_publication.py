from copy import deepcopy

import pytest

from autospire.json_types import JSONObject, JSONValue
from autospire.publication import (
    AdvanceReceipt,
    AdvanceStop,
    ExecutionEvidence,
    NativeMilestones,
    Publication,
    PublicationError,
)


def _action(name: str, **args: JSONValue) -> JSONObject:
    return {"cmd": "action", "action": name, "args": args}


def _route(command: JSONObject, **refs: str) -> JSONObject:
    return {"command": command, "parameters": [{"role": role, "ref": ref} for role, ref in refs.items()]}


def _decision(revision: str, phase: str, room: str | None = None, **extensions: JSONValue) -> JSONObject:
    return {
        "type": "decision", "decision": phase,
        "context": {"act": 1, "floor": 2, "ascension": 0, "room_type": room, "act_id": "ACT.OVERGROWTH"},
        "autospire": {
            "schema": "autospire-observation-v5", "action_ir_schema": "autospire-action-ir-v2",
            "character": "CHARACTER.IRONCLAD", "revision": revision, "legal_actions": [], **extensions,
        },
    }


def test_advance_checks_chain_budget_step_ownership_and_progress_attribution() -> None:
    leave, travel, end = _action("leave_rewards"), _action("select_map_node", row=1, col=2), _action("end_turn")
    rewards = _decision("r0", "reward_screen", "Monster", rewards=[], legal_actions=[_route(leave)])
    issue = "rolling_boulder_multi_target_batch_v1"
    map_frame = _decision("r1", "map_select", "Map", collection_issues=[issue], legal_actions=[_route(travel, map_node="node")])
    combat = _decision("r2", "combat_play", "Monster", legal_actions=[_route(end)])
    floor = NativeMilestones((1, 0, 0), (0, 0, 0))
    receipt = {
        "type": "advance_result", "version": 2, "start_revision": "r0", "stop": "external",
        "steps": [
            {"command": leave, "completed": True, "after": map_frame, "execution_progress": 0},
            {"command": travel, "completed": True, "after": combat, "execution_progress": floor.value},
        ],
    }
    parsed = AdvanceReceipt.parse(Publication(rewards), receipt, {"cmd": "advance", "revision": "r0", "max_steps": 2})
    assert parsed.stop is AdvanceStop.EXTERNAL
    assert parsed.final.revision == "r2"
    assert parsed.final.collection_issues == (issue,)
    assert parsed.transitions[0].evidence.progress.milestones == NativeMilestones((0, 0, 0), (0, 0, 0))
    assert parsed.transitions[1].evidence.progress.milestones == floor
    assert parsed.transitions[1].evidence.collection_issues == (issue,)

    invalid = deepcopy(receipt)
    invalid["steps"][1]["after"]["execution_progress"] = 0
    with pytest.raises(PublicationError, match="belong to the step"):
        AdvanceReceipt.parse(Publication(rewards), invalid)
    invalid = deepcopy(receipt)
    invalid["steps"][0]["completed"] = False
    with pytest.raises(PublicationError, match="continued past a pending"):
        AdvanceReceipt.parse(Publication(rewards), invalid)
    with pytest.raises(PublicationError, match="submitted request"):
        AdvanceReceipt.parse(Publication(rewards), receipt, {"cmd": "advance", "revision": "r0", "max_steps": 1})
    with pytest.raises(PublicationError, match="milestone disagrees"):
        ExecutionEvidence.from_receipt(Publication(map_frame), leave, Publication(combat), receipt["steps"][1])

    # Experimental travel previews have no public disclosure contract.
    disclosure = {"scope": "stone_cracker_room_upgrade_preview_v1"}
    with pytest.raises(PublicationError, match="Invalid native disclosure scope"):
        ExecutionEvidence.from_receipt(Publication(map_frame), travel, Publication({**combat, "disclosures": disclosure}))
    invalid = deepcopy(receipt)
    invalid["steps"][1]["disclosures"] = disclosure
    with pytest.raises(PublicationError, match="Invalid native disclosure scope"):
        AdvanceReceipt.parse(Publication(rewards), invalid)


def test_event_completion_requires_the_paid_option_and_exact_successor_and_preserves_markup() -> None:
    event = "EVENT.SLIPPERY_BRIDGE"
    key = "SLIPPERY_BRIDGE.pages.INITIAL.description"
    option = "SLIPPERY_BRIDGE.pages.INITIAL.options.OVERCOME"
    command = _action("choose_option", option_index=7)
    source = {"event_id": event, "page_key": key, "language": "en", "title": "Slippery Bridge"}
    before_frame = _decision(
        "before", "event_choice", "Event", event_page=source,
        choices=[{"event_id": event, "page_key": key, "kind": option, "option_key": option,
                  "ref": "choice:bridge", "index": 7, "action": "choose_option", "argument": "option_index", "enabled": True}],
        legal_actions=[_route(command, choice="choice:bridge")],
    )
    after_frame = _decision("after", "map_select", "Map")
    after_frame["disclosures"] = {
        "scope": "event_completion_page_v2", "before_revision": "before", "after_revision": "after",
        "source": {"event_id": event, "page_key": key, "option_key": option, "option_ref": "choice:bridge", "option_index": 7},
        "pages": [dict(source, page_key="SLIPPERY_BRIDGE.pages.OVERCOME.description", description="I [red]hate[/red] bridges.")],
    }
    before, after = Publication(before_frame), Publication(after_frame)
    evidence = ExecutionEvidence.from_receipt(before, command, after)
    assert evidence.disclosure_coverage == "partial"
    disclosure, = evidence.disclosures
    assert disclosure["kind"] == "notice"
    assert disclosure["content"]["value"]["description"]["value"][1]["emphasis"] == "negative"
    with pytest.raises(PublicationError, match="Event completion"):
        ExecutionEvidence.from_receipt(before, _action("choose_option", option_index=8), after)

    altered = deepcopy(after_frame)
    altered["autospire"]["revision"] = "stale"
    with pytest.raises(PublicationError, match="Event completion"):
        ExecutionEvidence.from_receipt(before, command, Publication(altered))
    altered = deepcopy(after_frame)
    del altered["disclosures"]["before_revision"]
    with pytest.raises(PublicationError, match="Invalid CLI completion disclosure"):
        ExecutionEvidence.from_receipt(before, command, Publication(altered))


def test_ordered_combat_preview_requires_its_bound_play_and_actual_pile_add() -> None:
    source = {"ref": "hand:2", "zone": "hand", "index": 2, "can_play": True}
    play = _action("play_card", card_index=2)
    card = {
        "kind": "CARD.STRIKE_IRONCLAD", "name": "Strike", "description": "Deal 6 damage.", "card_type": "Attack",
        "rarity": "Basic", "target_type": "AnyEnemy", "upgrade": 0, "cost_kind": "fixed", "cost": 1,
        "star_cost_kind": "not_applicable", "star_cost": None, "keywords": [], "replay_count": 0,
    }
    before = Publication(_decision("r0", "combat_play", "Monster", cards=[source], legal_actions=[_route(play, source="hand:2")]))
    frame = _decision("r1", "combat_play", "Monster")
    frame["disclosures"] = {
        "scope": "card_cmd_preview_combat_v2", "before_revision": "r0", "after_revision": "r1", "args": play["args"],
        "reveals": [{"source": "preview", "card": card}, {"source": "pile_add", "card": card}],
    }
    evidence = ExecutionEvidence.from_receipt(before, play, Publication(frame))
    assert evidence.disclosure_sources == ("preview", "pile_add")
    assert [row["after"]["value"]["definition"]["value"] for row in evidence.disclosures] == ["CARD.STRIKE_IRONCLAD"] * 2

    frame["disclosures"]["reveals"].pop()
    with pytest.raises(PublicationError, match="lacks a pile-add"):
        ExecutionEvidence.from_receipt(before, play, Publication(frame))
