
import gzip
import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

import autospire.replay.execution.command as execution_command
import autospire.replay.execution.segment as execution_segment
import autospire.replay.recovery.checkpoint_lifecycle as lifecycle_module
import autospire.replay.recovery.in_process_checkpoint as module
from autospire.replay.execution.segment_start import PreRoomRestore
from autospire.replay.recovery.in_process_checkpoint import InProcessCheckpointExecution
from tests.replay.recovery.reward_fixture_evidence import with_synthetic_blocked_auto_evidence


@pytest.fixture
def native():
    p = Path(__file__).parents[2] / "fixtures/replay/in-process-checkpoint/54316-native.json.gz"
    return with_synthetic_blocked_auto_evidence(json.loads(gzip.decompress(p.read_bytes())))


def owner(native, monkeypatch):
    raw = b"\n".join(json.dumps(row).encode() for row in native["source_rows"])
    session = InProcessCheckpointExecution(raw, after_sequence=674,
        build_sha256=native["entry"]["replay_evidence"]["checkpoint"]["build_sha256"])
    command = {"cmd": "action", "action": "select_map_node", "args": {"col": 3, "row": 16}}
    original_space = lifecycle_module.ActionSpace
    # The three native fixture frames do not include the preceding map screen.
    # This pure control seam supplies only its decoded real command; native
    # legality/capture causality is covered by the prior actual probe audit.
    monkeypatch.setattr(lifecycle_module, "ActionSpace", SimpleNamespace(from_response=lambda before:
        SimpleNamespace(command=lambda tokens, revision: command)))
    session.record_input(750, ("select_map_node", "map:0:16:3"),
        {"autospire": {"revision": "map"}, "replay_evidence": {"checkpoint": None}}, native["entry"])
    monkeypatch.setattr(lifecycle_module, "ActionSpace", original_space)
    bindings = {int(cid): ref for cid, ref in native["entry_deck_bindings"].items()}
    complete = {c["c"]: n["ref"] for c, n in zip(session.original_deck,
        [c for c in native["entry"]["autospire"]["cards"] if c["zone"] == "deck"], strict=True)}
    client = SimpleNamespace(restore_replay_checkpoint=lambda checkpoint_id, expected_epoch: deepcopy(native["after"]))
    labels = [{"sequence": 750, "action": ["select_map_node", "map:0:16:3"]}]
    prior_deck = next(r for r in native["source_rows"] if r["s"] == 684)
    session.enter(native["entry"], labels, bindings, complete, client,
                  source_deck=prior_deck["cards"], source_deck_sequence=684)
    return session, client, labels


@pytest.mark.parametrize("resource", ["current_hp", "max_hp", "gold"])
def test_restore_compares_resources_at_same_opening_phase(native, monkeypatch, resource):
    # Synthetic seam: an entry effect changes resources after the owned save.
    # The saved receipt and both opening responses must each remain exact.
    for frame in (native["entry"], native["before"]):
        frame["replay_evidence"]["checkpoint"]["saved_projection"]["players"][0][resource] -= 2
    native["after"]["replay_evidence"]["restored_checkpoint"]["saved_projection"]["players"][0][resource] -= 2
    session, client, labels = owner(native, monkeypatch)
    session.restore(client, native["before"], noncombat=labels, discarded_pending=25, windows_idle=True)
    assert session.lifecycle.loads[-1]["status"] == "validated_opening"


def test_actual_owned_boss_save_restores_new_epoch(native, monkeypatch):
    session, client, labels = owner(native, monkeypatch)
    epoch = session.restore(client, native["before"], noncombat=labels, discarded_pending=25, windows_idle=True)
    assert epoch.resume_source_sequence == 885 and epoch.start_source_sequence == 887
    assert json.loads(epoch.header_json)["starting_deck"] == session.deck["cards"]
    assert session.audit()["executed_reloads"] == [{"source_sequence": 885,
        "checkpoint_id": session.lifecycle.capture["id"], "expected_epoch": 2,
        "discarded_pending_samples": 25, "status": "validated_opening", "new_epoch": 3,
        "preserved_noncombat": 1}]
    with pytest.raises(ValueError, match="owned unused"):
        session.restore(client, native["before"], noncombat=labels, discarded_pending=25, windows_idle=True)


@pytest.mark.parametrize("change,match", [
    ("remap_duplicate", "ambiguous remap"), ("deck_missing", "full ordered deck"),
    ("inexact", "inexact remap"), ("different_room", "room differs"),
])
def test_no_equivalent_state_search_for_ineligible_plan(native, change, match):
    rows = native["source_rows"]
    remap = next(r for r in rows if r["s"] == 885)
    if change == "remap_duplicate":
        remap["cards"][1]["to"] = remap["cards"][0]["to"]
    elif change == "deck_missing":
        next(r for r in rows if r["s"] == 886)["cards"].pop()
    elif change == "inexact":
        remap["exact"] = False
    else:
        next(r for r in rows if r["s"] == 887)["coord"] = "2,16"
    with pytest.raises(ValueError, match=match):
        InProcessCheckpointExecution(b"\n".join(json.dumps(r).encode() for r in rows),
            after_sequence=674, build_sha256="a" * 64)


@pytest.mark.parametrize("change,match", [
    ("busy", "obligations"), ("labels", "labels changed"), ("stale", "save stale"),
    ("receipt", "receipt mismatch"), ("rng", "RNG/domain"), ("resource", "resources"),
    ("old_domain", "domain reused"), ("public_potion", "public opening"),
])
def test_old_obligations_or_wrong_restored_state_reject_without_retry(native, monkeypatch, change, match):
    session, client, labels = owner(native, monkeypatch)
    busy = change != "busy"
    if change == "labels":
        labels.append({"sequence": 884})
    elif change == "stale":
        native["before"]["replay_evidence"]["checkpoint"]["save_generation"] += 1
    elif change == "receipt":
        native["after"]["replay_evidence"]["restored_checkpoint"]["id"] = "foreign"
    elif change == "rng":
        native["after"]["replay_evidence"]["opening_rng"]["rng_state"]["niche"] += 1
    elif change == "resource":
        native["after"]["player"]["gold"] += 1
    elif change == "old_domain":
        native["after"]["replay_evidence"]["energy_player_ref"] = native["before"]["replay_evidence"]["energy_player_ref"]
    elif change == "public_potion":
        native["after"]["player"]["potions"] = ["foreign"]
    with pytest.raises(ValueError, match=match):
        session.restore(client, native["before"], noncombat=labels, discarded_pending=25, windows_idle=busy)
    if session.lifecycle.loads:
        with pytest.raises(ValueError, match="owned unused"):
            session.restore(client, native["before"], noncombat=labels, discarded_pending=25, windows_idle=True)


def test_fresh_loop_consumes_actual_opening_draws_and_rebuilds_duplicate_instances(native, monkeypatch):
    session, client, labels = owner(native, monkeypatch)
    epoch = session.restore(client, native["before"], noncombat=labels, discarded_pending=25, windows_idle=True)
    client.current = json.loads(epoch.state_json)
    monkeypatch.setattr(execution_segment, "EngineClient", lambda *a, **k: pytest.fail("fresh loop cannot start a second client"))
    result, samples = execution_segment._convert_segment(native["source_rows"], Path("unused"), include_noncombat=True,
        start=PreRoomRestore(session, epoch, client, noncombat=labels))
    assert result["error"] == "missing terminal"
    assert result["checks"]["native_drawn_instance"] == 7
    assert result["checks"]["in_process_fresh_deck_binding"] == 1
    assert samples == []  # Provisional labels await a real following combat commit.


def test_cli_requires_reward_owner_for_in_process_optin(monkeypatch, tmp_path):
    import sys
    monkeypatch.setattr(sys, "argv", ["convert", "--dataset", str(tmp_path), "--engine", str(tmp_path),
        "--in-process-checkpoint-recovery"])
    with pytest.raises(SystemExit) as error:
        execution_command.main()
    assert error.value.code == 2


def test_unseen_old_identity_in_future_remap_cannot_self_certify_new_acquisition(native, monkeypatch):
    remap = next(r for r in native["source_rows"] if r["s"] == 885)
    next(pair for pair in remap["cards"] if pair["from"] == 138)["from"] = 999
    with pytest.raises(ValueError, match="prior active source deck"):
        owner(native, monkeypatch)


def tail_owner(native, monkeypatch):
    from autospire.replay.evidence.creatures import CreatureTimeline
    # These are actual source phase markers. The preceding round5 response is
    # synthetic: the fixture captured only entry750, before885 and after885.
    # A real pilot must bind its own live before/after867 rather than this frame.
    native["source_rows"].extend([
        {"t": "end_turn", "s": 867, "act": 1, "floor": 17, "n": 5, "side": "player"},
        {"t": "turn", "s": 883, "act": 1, "floor": 17, "n": 6, "side": "player"},
        {"t": "map", "s": 884, "act": 1, "floor": 17},
    ])
    native["source_rows"].sort(key=lambda r: r["s"])
    session, client, labels = owner(native, monkeypatch)
    after = native["before"]
    before = deepcopy(after)
    before["round"] = 5
    before["replay_evidence"]["creature_events"] = before["replay_evidence"]["creature_events"][:38]
    session.record_input(867, ("end_turn",), before, after)
    ev = after["replay_evidence"]
    ledger = CreatureTimeline(ev["creature_combat_ref"], ev["energy_player_ref"], 1, 17)
    ledger.observe(ev)
    ledger.cursor = 45
    entity, stats = after["autospire"]["enemies"][0], after["enemies"][0]
    ledger.bindings = {1: entity["ref"]}
    ledger.kinds = {entity["ref"]: entity["kind"]}
    ledger.hp = {entity["ref"]: stats["hp"]}
    return session, client, labels, before, after, ledger


def test_only_abandoned_tail_is_archived_without_consuming_native_or_source(native, monkeypatch):
    session, client, labels, before, after, ledger = tail_owner(native, monkeypatch)
    with pytest.raises(ValueError, match="unmatched native creature"):
        ledger.require_idle()
    proof = session.prove_abandoned_power_tail(after, ledger, windows_idle=True)
    assert ledger.cursor == 45 and len(ledger.rows) == 46
    audit = json.loads(proof.audit_json)
    assert audit["status"] == "unverified_source_abandoned_tail"
    assert audit["before_native_count"] == 38 and audit["original_cursor"] == 45
    assert audit["native_count"] == 46 and audit["complete_tail"] == ledger.rows[45]
    assert audit["source_input"]["s"] == 867 and audit["source_player_turn"] == 883
    assert audit["command"] == {"cmd": "action", "action": "end_turn", "args": {}}
    session.restore(client, after, noncombat=labels, discarded_pending=25, windows_idle=True)
    assert session.lifecycle.loads[0]["abandoned_tail"] == audit
    assert session.lifecycle.loads[0]["discarded_pending_samples"] == 25
    # Neither the ordinary input gate nor the consumer's idle definition changed.
    with pytest.raises(ValueError, match="unmatched native creature"):
        ledger.require_idle()


@pytest.mark.parametrize("change,match", [
    ("middle_gap", "single new append-only"), ("prefix_changed", "single new append-only"),
    ("already_before", "single new append-only"), ("extra_tail", "single new append-only"),
    ("not_last_endturn", "final end_turn"), ("later_source_input", "later old input"),
    ("wrong_phase", "immediately before reload"), ("after_final_turn_input", "immediately before reload"),
    ("hp_event", "non-HP power"), ("actor", "non-HP power"), ("new_target", "non-HP power"),
    ("foreign_combat", "non-HP power"), ("foreign_player", "non-HP power"),
    ("tail_phase", "non-HP power"), ("hp_balance", "unaccounted enemy HP"),
    ("other_consumer", "idle source boundary"), ("pending_native", "pending native task"),
    ("native_state_changed", "state changed after"),
])
def test_tail_cannot_hide_gaps_inputs_hp_foreign_domains_or_other_consumers(native, monkeypatch, change, match):
    session, client, labels, before, after, ledger = tail_owner(native, monkeypatch)
    row = after["replay_evidence"]["creature_events"][-1]
    if change == "middle_gap":
        ledger.cursor = 44
    elif change == "prefix_changed":
        before["replay_evidence"]["creature_events"][0]["target_ref"] = "foreign"
    elif change == "already_before":
        before["replay_evidence"]["creature_events"] = deepcopy(ledger.rows)
    elif change == "extra_tail":
        extra = deepcopy(row)
        extra["cursor"] = 46
        after["replay_evidence"]["creature_events"].append(extra)
    elif change == "not_last_endturn":
        session.lifecycle.last_input["tokens"] = ("play_card", "foreign")
    elif change == "later_source_input":
        session.rows.insert(session.indices[883], {"t": "play", "s": 882, "auto": False})
        session.indices = {r["s"]: i for i, r in enumerate(session.rows)}
    elif change == "wrong_phase":
        before["round"] = 4
    elif change == "after_final_turn_input":
        session.rows[session.indices[884]]["t"] = "potion_start"
    elif change == "hp_event":
        row["event"] = "hit"
    elif change == "actor":
        row["actor_ref"] = "foreign"
    elif change == "new_target":
        row["target_ref"] = "new"
        ledger.hp["new"], ledger.kinds["new"] = 183, row["target_kind"]
    elif change == "foreign_combat":
        row["combat_ref"] = "foreign"
    elif change == "foreign_player":
        row["player_ref"] = "foreign"
    elif change == "tail_phase":
        row["round"] = 5
    elif change == "hp_balance":
        after["enemies"][0]["hp"] -= 1
    elif change == "pending_native":
        after["replay_evidence"]["pending_turn_end_cards"] = ["pending"]
    ledger.rows = deepcopy(after["replay_evidence"]["creature_events"])
    session.lifecycle.last_input["before_json"] = module.frozen(before)
    session.lifecycle.last_input["after_json"] = module.frozen(after)
    if change == "native_state_changed":
        after["player"]["gold"] += 1
    with pytest.raises(ValueError, match=match):
        session.prove_abandoned_power_tail(after, ledger, windows_idle=change != "other_consumer")
    assert session.tail is None and session.lifecycle.loads == []


def test_lifecycle_entry_context_is_frozen_and_has_no_strategy_inheritance(native, monkeypatch):
    from dataclasses import FrozenInstanceError

    from autospire.replay.recovery.in_process_checkpoint import ExternalCombatCheckpointExecution

    session, client, labels = owner(native, monkeypatch)
    context = session.lifecycle.context
    assert not issubclass(ExternalCombatCheckpointExecution, InProcessCheckpointExecution)
    expected = context.epoch_header
    context.epoch_header["starting_deck"].clear()
    context.rows.clear()
    assert context.epoch_header == expected and context.rows
    with pytest.raises(FrozenInstanceError):
        context.resume_sequence = 999
    epoch = session.restore(client, native["before"], noncombat=labels,
                            discarded_pending=25, windows_idle=True)
    assert json.loads(epoch.header_json) == expected


@pytest.mark.integration
def test_composed_lifecycle_restores_same_live_native_client(tmp_path):
    """Generated source envelope exercises ownership, not recorder admission."""
    import os

    from autospire.game.actions import ActionSpace
    from tests.replay.recovery.test_checkpoint import Native

    if not os.environ.get("AUTOSPIRE_ENGINE"):
        pytest.skip("requires checkpoint engine")
    native = Native(Path(os.environ["AUTOSPIRE_ENGINE"]), tmp_path / "lifecycle-native.log")
    try:
        native.call({"cmd": "start_run", "character": "Ironclad", "seed": "restart-save-roundtrip-1",
                     "replay_evidence": True, "replay_checkpoints": True, "replay_reward_checkpoints": True})
        before = native.call({"cmd": "action", "action": "choose_option", "args": {"option_index": 1}})
        action = next(a for a in before["autospire"]["legal_actions"] if a["tokens"][0] == "select_map_node")
        entry = native.call(action["command"])
        evidence = entry["replay_evidence"]
        cap, opening = evidence["checkpoint"], evidence["opening_rng"]
        saved, player = cap["saved_projection"], cap["saved_projection"]["players"][0]
        counters = {k: v["counter"] for k, v in saved["rng"]["rngs"].items()}
        counters.update({"player_" + k: v["counter"] for k, v in player["rng"]["rngs"].items()})
        old_cards = [{"c": i + 1, "id": c["id"].removeprefix("CARD."),
                      "up": c.get("current_upgrade_level", 0)} for i, c in enumerate(player["deck"])]
        new_cards = [{**c, "c": c["c"] + 100} for c in old_cards]
        room = {"t": "room", "act": cap["entry_act"], "floor": cap["entry_floor"], "kind": "combat",
                "id": cap["entry_room_kind"].removeprefix("ENCOUNTER."),
                "coord": f'{cap["coord"]["col"]},{cap["coord"]["row"]}'}
        rows = [
            {"t": "header", "s": 0, "character": player["character_id"].removeprefix("CHARACTER."),
             "ascension": saved["ascension"], "seed": saved["rng"]["seed"], "starting_deck": old_cards},
            {"t": "deck", "s": 1, "cards": old_cards}, {**room, "s": 2},
            {"t": "remap", "s": 3, "act": room["act"], "floor": room["floor"],
             "in_process": True, "exact": True, "rng_state": counters,
             "cards": [{"from": c["c"], "to": c["c"] + 100} for c in old_cards]},
            {"t": "deck", "s": 4, "cards": new_cards}, {**room, "s": 5},
            {"t": "combat_start", "s": 6, "encounter": room["id"], "rng_state": opening["rng_state"]},
            {"t": "end", "s": 7},
        ]
        raw = b"\n".join(json.dumps(r).encode() for r in rows)
        session = InProcessCheckpointExecution(raw, after_sequence=0, build_sha256=cap["build_sha256"])
        space = ActionSpace.from_response(before)
        session.record_input(2, tuple(action["tokens"]), before, entry)
        deck = [c for c in entry["autospire"]["cards"] if c["zone"] == "deck"]
        bindings = {c["c"]: n["ref"] for c, n in zip(old_cards, deck, strict=True)}
        client = SimpleNamespace(current=entry)

        def restore(checkpoint_id, *, expected_epoch):
            client.current = native.call({"cmd": "restore_replay_checkpoint", "checkpoint_id": checkpoint_id,
                                          "expected_epoch": expected_epoch})
            return client.current

        client.restore_replay_checkpoint = restore
        session.enter(entry, [], bindings, bindings, client, source_deck=old_cards, source_deck_sequence=1)
        assert space.command(tuple(action["tokens"]), revision=space.revision) == action["command"]
        epoch = session.restore(client, entry, noncombat=[], discarded_pending=0, windows_idle=True)
        assert session.lifecycle.client is client and session.lifecycle.epoch is epoch
        assert session.lifecycle.loads[-1]["status"] == "validated_opening"
        assert json.loads(epoch.state_json) == client.current
        assert client.current["replay_evidence"]["checkpoint_epoch"] == cap["epoch"] + 1
        with pytest.raises(ValueError, match="owned unused"):
            session.restore(client, entry, noncombat=[], discarded_pending=0, windows_idle=True)
    finally:
        native.close()


def test_pre_room_origin_rejects_foreign_epoch_and_client(native, monkeypatch):
    from dataclasses import replace

    session, client, labels = owner(native, monkeypatch)
    epoch = session.restore(client, native["before"], noncombat=labels,
                            discarded_pending=25, windows_idle=True)
    for wrong_epoch, wrong_client in ((replace(epoch), client), (epoch, object())):
        with pytest.raises(ValueError, match="foreign in-process checkpoint epoch/client"):
            PreRoomRestore(session, wrong_epoch, wrong_client)
    start = PreRoomRestore(session, epoch, client)
    session.lifecycle.client = object()
    with pytest.raises(ValueError, match="foreign in-process checkpoint epoch/client"):
        execution_segment.SegmentExecution(native["source_rows"], Path("unused"), start=start)


def test_pre_room_restored_origin_preserves_actual_reward_chain(native, monkeypatch):
    import hashlib

    from autospire.replay.recovery.reward_checkpoint_chain import RewardCheckpointChain
    from autospire.replay.recovery.reward_restart_plan import plan_reward_restart
    from tests.replay.recovery.test_reward_checkpoint_integration import PLAN

    # The native opening fixture retains only the relevant source rows. Supply
    # the full, hash-checked recording for the reward chain's source contract.
    native["source_rows"] = [PLAN.row(i) for i in range(len(PLAN.source_rows_json))]
    session, client, labels = owner(native, monkeypatch)
    raw = b"\n".join(json.dumps(row).encode() for row in native["source_rows"])
    plan = plan_reward_restart(raw, source_sha256=hashlib.sha256(raw).hexdigest(),
                               resume_sequence=674, listed_build="v0.111.0",
                               allow_unknown_environment=True)
    chain = RewardCheckpointChain([plan], raw, build_sha256=session.build_sha256)
    epoch = session.restore(client, native["before"], noncombat=labels,
                            discarded_pending=25, windows_idle=True)
    run = execution_segment.SegmentExecution(native["source_rows"], Path("unused"),
        start=PreRoomRestore(session, epoch, client, noncombat=labels, continuation=chain))
    assert run.reward_checkpoint_chain is chain
    assert run.in_process_checkpoint_execution is session
    assert run.segment_start_sequence == epoch.start_source_sequence
