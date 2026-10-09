"""The private plan transports identities without manufacturing recorder events."""

import copy
import json
from pathlib import Path

import pytest

import autospire.replay.execution.converter as converter
import autospire.replay.execution.restart_planning as execution_restart_planning
import autospire.replay.execution.segment as execution_segment
from autospire.replay.evidence import deck_identity as identity
from autospire.replay.execution.segment_start import NewRun

ROOT = Path(__file__).parents[3]


def recorded_chain(count=1, *, distinct=False, external=False):
    header = {"t": "header", "floor": 0, "act": 1, "replay_version": 6, "seed": "fixture",
              "character": "IRONCLAD", "ascension": 0,
              "starting_deck": [{"c": 1, "id": "STRIKE_IRONCLAD", "up": 0}],
              "starting_relics": [], "potions": []}
    room = {"t": "room", "act": 1, "floor": 2, "depth": 1, "kind": "combat",
            "room_type": "monster", "coord": "0,1", "id": "FIRST"}
    start = {"t": "combat_start", "act": 1, "floor": 2, "combat_id": "1.2:FIRST",
             "rng_state": {"shuffle": 1}, "enemies": [{"cid": 90, "id": "ENEMY", "hp": 10}]}
    events = [header, {"t": "deck", "act": 1, "floor": 0, "cards": header["starting_deck"]}]
    cid = 1
    if external:
        old_room = {**room, "floor": 1, "id": "EARLIER", "coord": "0,0"}
        old_start = {**start, "floor": 1, "combat_id": "1.1:EARLIER"}
        deck = [{"c": 11, "id": "STRIKE_IRONCLAD", "up": 0}]
        events += [old_room, old_start, {"t": "end", "terminal_reason": "left_run", "is_game_over": False},
                   {**header, "floor": 1, "starting_deck": deck},
                   {"t": "resume", "act": 1, "floor": 1, "combat_id": "1.1:EARLIER"},
                   {"t": "remap", "exact": True, "cards": [{"from": 1, "to": 11}]},
                   {"t": "deck", "act": 1, "floor": 1, "cards": deck},
                   old_room, old_start, {"t": "combat_end", "act": 1, "floor": 1}]
        cid = 11
    events += [room, start]
    for n in range(count):
        if distinct and n:
            events += [{"t": "combat_end", "act": 1, "floor": room["floor"]}]
            room = {**room, "floor": room["floor"] + 1, "id": f"ROOM{n}", "coord": f"0,{n+1}"}
            start = {**start, "floor": room["floor"], "combat_id": f"1.{room['floor']}:ROOM{n}"}
            events += [room, start]
        events += [{"t": "remap", "act": 1, "floor": room["floor"], "in_process": True,
                    "exact": True, "cards": [{"from": cid, "to": cid + 10}]},
                   {"t": "deck", "act": 1, "floor": room["floor"],
                    "cards": [{"c": cid + 10, "id": "STRIKE_IRONCLAD", "up": 0}]},
                   room.copy(), {**start, "combat_id": start["combat_id"].split("#")[0] + f"#{n+1}"}]
        cid += 10
    for index, row in enumerate(events):
        events[index] = {**row, "s": index}
    return events


@pytest.mark.parametrize("count,distinct,external", [(1, False, False), (4, False, False),
                                                   (2, True, False), (1, False, True)])
def test_schedule_preserves_every_lineage_and_existing_external_resume(count, distinct, external):
    source = recorded_chain(count, distinct=distinct, external=external)
    original = copy.deepcopy(source)
    old_branches, old_canonical = execution_restart_planning.replay_restarts(source)
    branches, canonical, prefixes, plan = execution_restart_planning._replay_restart_plan(source)
    assert branches == old_branches and canonical == old_canonical
    assert source == original
    assert sum(len(chain) for _, _, chain in plan.schedule) == count
    assert len(prefixes) == count + int(external)
    assert sum(row["t"] == "replay_resume" for row in canonical) == int(external)
    assert not any(row["t"] in identity.RESERVED_MARKERS for row in canonical)
    if not distinct:
        assert len(plan.schedule) == 1
        expected = list(range(count)) if not external else [0, 0]
        assert [len(p.schedule[0][2]) if p.schedule else 0 for p in prefixes] == expected
    native = [{"ref": "same-object", "kind": "CARD.STRIKE_IRONCLAD", "upgrade": 0}]
    bindings, retired, epoch = ({11 if external else 1: "same-object"}, frozenset(), 0)
    for _, _, chain in plan.schedule:
        candidate = identity.transition_candidate(plan, chain, native, bindings, retired, epoch,
                                                  ordered_bind=execution_restart_planning.ordered_deck_bindings)
        bindings, retired, epoch = candidate.bindings, candidate.retired, candidate.epoch
    assert epoch == count and len(bindings) == 1


def test_abandoned_validation_failure_still_blocks_final_identity_application(monkeypatch):
    calls = []
    def segment(logs, engine, **kwargs):
        calls.append(kwargs)
        return {"error": "real HP mismatch", "last_sequence": 3, "samples": 0, "actions": []}, []
    monkeypatch.setattr(execution_segment, "_convert_segment", segment)
    result, samples = converter.convert(recorded_chain(4), ROOT)
    assert result["restart_error"] == "abandoned attempt failed validation"
    assert result["error"] == "real HP mismatch" and samples == [] and calls == [{}]


@pytest.mark.parametrize("marker", list(identity.RESERVED_MARKERS))
def test_raw_internal_marker_is_rejected_before_engine_start(marker, monkeypatch):
    monkeypatch.setattr(execution_segment, "EngineClient", lambda *a, **kw: pytest.fail("no engine start"))
    rows = recorded_chain()
    rows[2]["t"] = marker
    result, samples = converter.convert(rows, ROOT)
    assert result["error"] == "excluded_internal_deck_identity_marker" and samples == []
    with pytest.raises(ValueError, match="raw internal marker"):
        execution_segment._convert_segment(rows, ROOT)


def test_segment_boundary_rejects_changed_entire_canonical_row_before_engine_start(monkeypatch):
    _, canonical, _, plan = execution_restart_planning._replay_restart_plan(recorded_chain())
    canonical[plan.schedule[0][0]]["ms"] = 999
    monkeypatch.setattr(execution_segment, "EngineClient", lambda *a, **kw: pytest.fail("no engine start"))
    with pytest.raises(ValueError, match="canonical segment changed"):
        execution_segment._convert_segment(canonical, ROOT, start=NewRun(plan))


@pytest.mark.parametrize("kind", ["external_erases_in_process", "in_process_erases_external"])
def test_same_room_mixed_erasure_is_explicitly_unsupported(kind):
    rows = recorded_chain()
    room, start = rows[-2], rows[-1]
    header = {**rows[0], "floor": 2, "starting_deck": [{"c": 21, "id": "STRIKE_IRONCLAD", "up": 0}]}
    # The existing external checkpoint proof uses identical combat_id, while
    # the separate in-process path uses a strictly increasing attempt suffix.
    rows += [{"t": "end", "terminal_reason": "left_run", "is_game_over": False}, header,
             {"t": "resume", "act": 1, "floor": 2, "combat_id": start["combat_id"]},
             {"t": "remap", "exact": True, "cards": [{"from": 11, "to": 21}]},
             {"t": "deck", "act": 1, "floor": 2, "cards": header["starting_deck"]},
             room, start]
    if kind == "in_process_erases_external":
        # Start with a full external marker at the same room, then rewind it
        # again through the deck-only path. No prior identity schedule exists.
        rows = rows[:4] + rows[8:]
        rows[6]["combat_id"] = rows[3]["combat_id"]
        rows[7]["cards"] = [{"from": 1, "to": 21}]
        rows[-1] = {**rows[-1], "combat_id": rows[3]["combat_id"]}
        rows += [{"t": "remap", "act": 1, "floor": 2, "in_process": True, "exact": True,
                  "cards": [{"from": 21, "to": 31}]},
                 {"t": "deck", "act": 1, "floor": 2, "cards": [{"c": 31, "id": "STRIKE_IRONCLAD", "up": 0}]},
                 room, {**start, "combat_id": "1.2:FIRST#2"}]
    for i, row in enumerate(rows):
        rows[i] = {**row, "s": i}
    with pytest.raises(execution_restart_planning.RestartPlanError, match="erase"):
        execution_restart_planning._replay_restart_plan(rows)


def run_identity_boundary(monkeypatch, fault=None, *, retired_event=None, capabilities=False, surface=None):
    steps = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"]
    state = copy.deepcopy(steps[0]["after"])
    if surface == "reward_screen":
        state = copy.deepcopy(json.loads((ROOT / "tests/fixtures/protocol/card-rewards.json").read_text())["steps"][0]["before"])
    elif surface == "shop":
        state = copy.deepcopy(steps[3]["before"])
    native = [c for c in state["autospire"]["cards"] if c["zone"] == "deck"]
    old = [{"c": i+1, "id": card["kind"].split(".", 1)[1], "up": card["upgrade"]}
           for i, card in enumerate(native)]
    saved = [{**card, "c": card["c"] + 100} for card in old]
    room = {"t": "room", "s": 1, "act": 1, "floor": 2, "kind": "combat", "id": "FIRST",
            "coord": "0,1", "depth": 1}
    source = [{"t": "header", "s": 0, "starting_deck": old}, room,
              {"t": "remap", "s": 2, "act": 1, "floor": 2, "in_process": True,
               "exact": True, "cards": [{"from": a["c"], "to": b["c"]} for a,b in zip(old, saved)]},
              {"t": "deck", "s": 3, "act": 1, "floor": 2, "cards": saved}, {**room, "s": 4}]
    source[0].update(replay_version=6, character="IRONCLAD", seed="fixture", ascension=0, floor=0)
    proof = identity.DeckIdentityTransition(2, identity.frozen(source[2]),
        identity.DeckSource(0, "starting_deck", identity.frozen(source[0])),
        identity.DeckSource(3, "cards", identity.frozen(source[3])),
        1, identity.frozen(source[1]), 4, identity.frozen(source[4]), identity.frozen(source[4]))
    canonical = [source[0], source[3]]
    if surface:
        canonical.append(source[4])
    if retired_event:
        canonical.append({"t": retired_event, "s": 5, "c": old[0]["c"], "id": old[0]["id"]})
    plan = identity.DeckIdentityPlan.create(source, canonical, [(1, (proof,))])
    state["replay_evidence"] = {"selections": [], "player_hp_changes": [{"test": "unowned HP journal"}],
                                "energy_changes": [{"test": "unowned energy journal"}],
                                "player_damage_received": [{"test": "unowned damage journal"}]}
    if capabilities:
        state["replay_evidence"].update({
            "creature_history_version": 3, "creature_combat_ref": None, "creature_events": [],
            "energy_player_ref": "player", "energy_pcs_ref": "pcs", "energy_combat_ref": None,
            "generated_cards": [], "drawn_cards": [], "played_cards": [], "spawned_enemies": [],
            "card_departures": [], "hand_flushes": [], "gold_changes": [],
            "turn_end_card_history_version": 4, "turn_end_card_combat_ref": None,
            "turn_end_card_player_ref": "player", "turn_end_card_events": [], "pending_turn_end_cards": [],
            "blocked_auto_history_version": 2, "blocked_auto_combat_ref": None,
            "blocked_auto_player_ref": "player", "blocked_auto_events": [], "pending_blocked_auto": [],
            "pending_energy_sets": [], "pending_creature_death_transitions": []})
    if fault in {"selections", "drawn_cards", "played_cards", "generated_cards", "spawned_enemies"}:
        state["replay_evidence"][fault] = [{"unread": True}]
    elif fault and fault.startswith("pending_"):
        state["replay_evidence"][fault] = [{"operation_id": 9, "status": "pending"}]
    elif fault == "native_ref":
        native[0]["ref"] = "mutated-ref"
    elif fault == "resource_balance":
        state["player"]["hp"] -= 1
    elif fault == "no_exit":
        state["autospire"]["legal_actions"] = [a for a in state["autospire"]["legal_actions"]
                                               if a["tokens"][0] not in {"leave_rewards", "leave_room"}]
    elif fault == "unowned_next_room":
        canonical[-1] = {**canonical[-1], "coord": "1,2"}
        plan = identity.DeckIdentityPlan.create(source, canonical, [(1, (proof,))])
    initial = copy.deepcopy(state)
    requests, submitted = [], []
    class Client:
        def __init__(self, engine):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def request(self, command):
            requests.append(command)
            return state
        def submit(self, *args, **kwargs):
            submitted.append(args)
            if surface:
                # The transaction must be finished before the original next
                # room handler submits navigation. Do not simulate a new room.
                raise ValueError("test reached original navigation input")
            pytest.fail("identity transition must not submit a command")
    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    result, samples = execution_segment._convert_segment(canonical, ROOT, start=NewRun(plan))
    assert state == initial and len(requests) == 1 and samples == []
    if submitted:
        assert surface and len(submitted) == 1
        assert submitted[0][0][0] == ("leave_rewards" if surface == "reward_screen" else "leave_room")
        assert result["error"] == "test reached original navigation input"
    return result


@pytest.mark.parametrize("capabilities", [False, True])
def test_full_converter_identity_only_preserves_unowned_resource_journals_and_all_actions(monkeypatch, capabilities):
    result = run_identity_boundary(monkeypatch, capabilities=capabilities)
    assert result["error"] == "missing terminal", result
    assert len(result["deck_identity_transitions"]) == 1
    assert result["actions"] == [] and result["samples"] == 0
    assert result["blocked_auto_cursor"] == result["turn_end_card_cursor"] == 0


@pytest.mark.parametrize("surface", ["reward_screen", "shop"])
@pytest.mark.parametrize("capabilities", [False, True])
def test_old_stable_exit_commits_only_identity_before_original_navigation(monkeypatch, surface, capabilities):
    result = run_identity_boundary(monkeypatch, surface=surface, capabilities=capabilities)
    assert result["error"] == "test reached original navigation input", result
    assert len(result["deck_identity_transitions"]) == 1 and result["deck_retired_cids"]
    assert result["actions"] == [] and result["samples"] == 0
    assert result["blocked_auto_cursor"] == result["turn_end_card_cursor"] == 0


@pytest.mark.parametrize("surface", ["reward_screen", "shop"])
@pytest.mark.parametrize("fault", ["no_exit", "unowned_next_room", "selections", "drawn_cards", "played_cards",
                                   "generated_cards", "spawned_enemies", "pending_energy_sets",
                                   "pending_turn_end_cards", "pending_blocked_auto",
                                   "pending_creature_death_transitions", "pending_selection_cause"])
def test_old_stable_exit_does_not_clear_pending_or_unread_old_streams(monkeypatch, surface, fault):
    result = run_identity_boundary(monkeypatch, fault, surface=surface, capabilities=True)
    assert result["deck_identity_transitions"] == [] and result["deck_retired_cids"] == [], result
    assert result["actions"] == [] and result["error"] != "test reached original navigation input"


@pytest.mark.parametrize("fault", ["selections", "drawn_cards", "played_cards", "generated_cards",
                                   "spawned_enemies", "pending_energy_sets", "pending_turn_end_cards",
                                   "pending_blocked_auto", "pending_creature_death_transitions", "pending_selection_cause"])
@pytest.mark.parametrize("capabilities", [False, True])
def test_full_converter_pending_and_unread_existing_consumers_block_atomic_transition(monkeypatch, fault, capabilities):
    result = run_identity_boundary(monkeypatch, fault, capabilities=capabilities)
    assert result["deck_identity_transitions"] == [], result
    assert result["deck_retired_cids"] == []
    assert result["error"] != "missing terminal"


@pytest.mark.parametrize("event", ["acquire", "remove", "upgrade", "enchant", "transform"])
def test_full_converter_rejects_retired_permanent_source_ids_after_transition(monkeypatch, event):
    result = run_identity_boundary(monkeypatch, retired_event=event)
    assert len(result["deck_identity_transitions"]) == 1
    assert "retired permanent identity" in result["error"]


@pytest.mark.parametrize("fault", [None, "native_ref", "native_order", "native_upgrade"])
@pytest.mark.parametrize("version", [6, 7])
def test_full_converter_transfers_previously_selected_objects_without_extra_commands(monkeypatch, fault, version):
    steps = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"]
    initial, after = copy.deepcopy(steps[2]["before"]), copy.deepcopy(steps[2]["after"])
    old_cards = [card for card in initial["autospire"]["cards"] if card["zone"] == "deck"]
    old = [{"c": i+1, "id": card["kind"].split(".", 1)[1], "up": card["upgrade"]}
           for i, card in enumerate(old_cards)]
    entry_cards = [card for card in after["autospire"]["cards"] if card["zone"] == "deck"]
    entry = [{"c": i+1, "id": card["kind"].split(".", 1)[1], "up": card["upgrade"]}
             for i, card in enumerate(entry_cards)]
    saved = [{**card, "c": card["c"] + 100} for card in entry]
    header = {"t": "header", "s": 0, "replay_version": version, "character": "IRONCLAD", "ascension": 0,
              "seed": "fixture", "floor": 0, "starting_deck": old}
    picked = old[0]
    room = {"t": "room", "s": 4, "act": 1, "floor": 2, "depth": 1, "kind": "combat", "id": "FIRST", "coord": "0,1"}
    source = [header, {"t": "pick", "s": 1, "selector": "human", "n_picked": 1, "cards": [picked]},
              {"t": "upgrade", "s": 2, "c": picked["c"], "id": picked["id"]},
              {"t": "deck", "s": 3, "cards": entry}, room,
              {"t": "remap", "s": 5, "act": 1, "floor": 2, "in_process": True, "exact": True,
               "cards": [{"from": a["c"], "to": b["c"]} for a,b in zip(entry, saved)]},
              {"t": "deck", "s": 6, "act": 1, "floor": 2, "cards": saved}, {**room, "s": 7}]
    proof = identity.DeckIdentityTransition(5, identity.frozen(source[5]),
        identity.DeckSource(3, "cards", identity.frozen(source[3])),
        identity.DeckSource(6, "cards", identity.frozen(source[6])),
        4, identity.frozen(source[4]), 7, identity.frozen(source[7]), identity.frozen(source[7]))
    canonical = source[:4] + [source[6]]
    plan = identity.DeckIdentityPlan.create(source, canonical, [(4, (proof,))])
    initial["replay_evidence"] = {"selections": []}
    selected = [{k: old_cards[0][k] for k in ("ref", "kind", "upgrade")}]
    after["replay_evidence"] = {"selections": [selected]}
    if fault == "native_ref":
        entry_cards[1]["ref"] = "new-ref"
    elif fault == "native_order":
        positions = [i for i, card in enumerate(after["autospire"]["cards"]) if card["zone"] == "deck"]
        i, j = positions[1:3]
        after["autospire"]["cards"][i], after["autospire"]["cards"][j] = after["autospire"]["cards"][j], after["autospire"]["cards"][i]
    elif fault == "native_upgrade":
        entry_cards[1]["upgrade"] += 1
    frozen_after, submitted = copy.deepcopy(after), []
    class Client:
        def __init__(self, engine):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def request(self, command):
            return initial
        def submit(self, prefix, **kwargs):
            submitted.append(prefix)
            return after
    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    result, samples = execution_segment._convert_segment(canonical, ROOT, start=NewRun(plan))
    assert after == frozen_after and len(submitted) == 1 and samples == []
    assert submitted[0] == ("select_cards", old_cards[0]["ref"], "finish")
    if fault:
        assert result["deck_identity_transitions"] == [] and result["deck_retired_cids"] == []
        assert result["error"] != "missing terminal"
    else:
        assert result["error"] == "missing terminal", result
        assert len(result["deck_identity_transitions"]) == 1
        assert result["actions"][0]["sequence"] == 1


def mapped_selection_run(monkeypatch, *, version, typed=True, fault=None, combat=False, acquisition=None):
    """Real event selection shape, after a privately proved permanent CID epoch."""
    steps = json.loads((ROOT / "tests/fixtures/protocol/noncombat.json").read_text())["steps"]
    initial, prompt, finished = [copy.deepcopy(frame) for frame in
                               (steps[9]["before"], steps[9]["after"], steps[10]["after"])]
    if acquisition is not None:
        reward = json.loads((ROOT / "tests/fixtures/protocol/card-rewards.json").read_text())["steps"][2]
        prompt, finished = copy.deepcopy(reward["before"]), copy.deepcopy(reward["after"])
        event = initial
        initial = copy.deepcopy(prompt)
        initial.update(decision="event_choice", event_name=event["event_name"], options=event["options"])
        initial["autospire"]["prompt"] = None
        initial["autospire"]["choices"] = copy.deepcopy(event["autospire"]["choices"])
        initial["autospire"]["legal_actions"] = copy.deepcopy([
            action for action in event["autospire"]["legal_actions"] if action["tokens"][0] == "choose_option"])
    native = [card for card in initial["autospire"]["cards"] if card["zone"] == "deck"]
    old = [{"c": i+1, "id": card["kind"].split(".", 1)[1], "up": card["upgrade"]}
           for i, card in enumerate(native)]
    saved = [{**card, "c": card["c"] + 100} for card in old]
    header = {"t": "header", "s": 0, "replay_version": version, "character": "IRONCLAD", "seed": "fixture",
              "ascension": 0, "floor": 0, "starting_deck": old}
    room = {"t": "room", "s": 1, "act": 1, "floor": 1, "depth": 1, "kind": "event",
            "id": "MORPHIC_GROVE", "coord": "0,0"}
    source = [header, room,
              {"t": "remap", "s": 2, "act": 1, "floor": 1, "in_process": True, "exact": True,
               "cards": [{"from": a["c"], "to": b["c"]} for a, b in zip(old, saved)]},
              {"t": "deck", "s": 3, "act": 1, "floor": 1, "cards": saved}, {**room, "s": 4}]
    proof = identity.DeckIdentityTransition(2, identity.frozen(source[2]),
        identity.DeckSource(0, "starting_deck", identity.frozen(header)),
        identity.DeckSource(3, "cards", identity.frozen(source[3])),
        1, identity.frozen(room), 4, identity.frozen(source[4]), identity.frozen(source[4]))
    picked = old[:2] if fault == "retired" or combat else saved[:2]
    selected_indices = [0, 1]
    if fault in {"alias", "reordered_offer"}:
        duplicate = next(i for i, card in enumerate(saved) if i > 1 and card["id"] == saved[0]["id"])
        if fault == "reordered_offer":
            selected_indices[0] = duplicate
    canonical = [header, source[3],
                 {"t": "outcome", "s": 5, "act": 1, "floor": 1, "outcome": "chosen",
                  "decision_type": "event", "option_id": "MORPHIC_GROVE.pages.INITIAL.options.GROUP"}]
    pick = {"t": "pick", "s": 7, "selector": "human", "n_picked": 2, "cards": copy.deepcopy(picked)}
    if typed:
        pick.update(decision_id=1, decision_type="deck_select_transform")
        for card, index in zip(pick["cards"], selected_indices):
            card["option_index"] = index
        offered = copy.deepcopy(old if fault == "retired" else saved)
        if fault == "reordered_offer":
            offered[0]["c"], offered[duplicate]["c"] = offered[duplicate]["c"], offered[0]["c"]
        elif fault == "alias":
            offered[duplicate]["c"] = offered[0]["c"]
        canonical.append({"t": "decision", "s": 6, "decision_id": 1, "decision_type": "deck_select_transform",
                          "options": [{"option_index": i, "option_kind": "card", "option_id": card["id"],
                                       "instance_id": card["c"], "up": card["up"],
                                       "presented": True, "selectable": True} for i, card in enumerate(offered)],
                          "n_presented": len(saved), "n_selectable": len(saved), "min_select": 2, "max_select": 2})
    canonical.append(pick)
    if acquisition is not None:
        target = next(card for card in prompt["autospire"]["cards"] if card["ref"] == reward["action"][1])
        option = next(option for option in prompt["autospire"]["prompt"]["candidates"]
                      if option["ref"] == target["ref"])
        canonical = canonical[:3]
        if acquisition == "departed":
            # The object left the current deck after its CID was bound. Its
            # ledger entry remains a tombstone; it cannot name a new reward.
            for frame in (prompt, finished):
                frame["autospire"]["cards"] = [card for card in frame["autospire"]["cards"]
                                                if card["ref"] != native[0]["ref"]]
            canonical.extend([{"t": "remove", "s": 6, **saved[0]},
                              {"t": "deck", "s": 7, "cards": saved[1:]}])
        cid = {"live": saved[0]["c"], "departed": saved[0]["c"], "retired": old[0]["c"], "fresh": 999}[acquisition]
        canonical.append({"t": "acquire", "s": 8, "source": "reward", "c": cid,
                          "id": target["kind"].split(".", 1)[1], "up": target["upgrade"],
                          "option_index": option["index"]})
    plan = identity.DeckIdentityPlan.create(source, canonical, [(1, (proof,))])
    selected = [{k: native[i][k] for k in ("ref", "kind", "upgrade")} for i in range(2)]
    initial["replay_evidence"] = prompt["replay_evidence"] = {"selections": []}
    finished["replay_evidence"] = {"selections": [] if acquisition is not None else [selected]}
    if combat:
        # A completed combat selection uses physically distinct clones even if
        # their source CIDs overlap retired permanent IDs.
        prompt["round"] = 1
        clones = [{**native[i], "ref": "combat-clone-" + str(i), "zone": "hand"} for i in range(2)]
        prompt["autospire"]["cards"].extend(clones)
        prompt["replay_evidence"] = {"selections": [copy.deepcopy(clones)]}
    commands = []

    class Client:
        def __init__(self, *args, **kwargs):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def request(self, *args, **kwargs):
            return initial
        def submit(self, prefix, **kwargs):
            commands.append(list(prefix))
            if len(commands) == 1:
                return prompt
            response = copy.deepcopy(finished)
            if prefix[0] == "select_cards":
                by_ref = {card["ref"]: card for card in prompt["autospire"]["cards"]}
                response["replay_evidence"]["selections"] = [[
                    {key: by_ref[ref][key] for key in ("ref", "kind", "upgrade")}
                    for ref in prefix[1:-1]
                ]]
            return response

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    result, samples = execution_segment._convert_segment(canonical, ROOT, start=NewRun(plan))
    assert samples == [] and len(result["deck_identity_transitions"]) == 1
    return result, commands, selected


@pytest.mark.parametrize("version", [6, 7])
@pytest.mark.parametrize("typed", [False, True])
@pytest.mark.parametrize("fault", [None, "retired"])
def test_mapped_permanent_selection_uses_ledger_before_native_input(monkeypatch, version, typed, fault):
    result, commands, selected = mapped_selection_run(monkeypatch, version=version, typed=typed, fault=fault)
    if fault:
        assert result["error"] == ("native deck offer identity mismatch" if typed
                                   else "deck identity: invalid or retired permanent identity"), result
        assert len(commands) == 1 and "native_selection" not in result["checks"]
    else:
        assert result["error"] == "missing terminal", result
        assert commands[1] == ["select_cards", *(card["ref"] for card in selected), "finish"]
        assert result["checks"]["native_selection"] == 1


@pytest.mark.parametrize("version", [6, 7])
def test_typed_mapped_permanent_selection_rejects_same_kind_native_alias(monkeypatch, version):
    result, commands, _ = mapped_selection_run(monkeypatch, version=version, fault="alias")
    assert result["error"] == "invalid deck selection instance", result
    assert len(commands) == 1


@pytest.mark.parametrize("version", [6, 7])
def test_typed_mapped_permanent_selection_follows_cid_through_reordered_offer(monkeypatch, version):
    result, commands, selected = mapped_selection_run(
        monkeypatch, version=version, fault="reordered_offer",
    )
    assert result["error"] == "missing terminal", result
    assert commands[1] == ["select_cards", *(card["ref"] for card in selected), "finish"]
    assert result["checks"]["native_selection"] == 1


@pytest.mark.parametrize("version", [6, 7])
def test_retired_permanent_cids_do_not_guard_completed_combat_clone_selection(monkeypatch, version):
    result, commands, _ = mapped_selection_run(monkeypatch, version=version, typed=False, combat=True)
    # The older native choice is consumed successfully. Its still-open nested
    # prompt has no recorded input and cannot complete the initiating event.
    assert result["error"] == "input order: unfinished source input", result
    assert len(commands) == 1 and result["checks"]["native_selection_before_nested_prompt"] == 1


@pytest.mark.parametrize("version", [6, 7])
@pytest.mark.parametrize("acquisition", ["live", "departed", "retired", "fresh"])
def test_permanent_acquisition_requires_fresh_cid_before_reward_input(monkeypatch, version, acquisition):
    result, commands, _ = mapped_selection_run(monkeypatch, version=version, acquisition=acquisition)
    if acquisition == "fresh":
        assert result["error"] == "missing terminal", result
        assert len(commands) == 2 and commands[1][0] == "select_card_reward"
    else:
        assert result["error"] == ("deck identity: invalid or retired permanent identity" if acquisition == "retired"
                                   else "permanent acquisition reused known source identity"), result
        assert len(commands) == 1
