"""Real pre-room/last-play captures; the ownership handoff is a pure seam.

The second-ready frame and the third-boundary frames were captured in separate
native sessions. Historical receipt identity and session timestamps are rebased in this fixture;
unit tests do not claim to have executed a third native restore.
"""

import gzip
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

import autospire.replay.execution.artifacts as execution_artifacts
import autospire.replay.execution.command as execution_command
import autospire.replay.execution.workers as execution_workers
from autospire.game.actions import ActionSpace
from autospire.game.wire import decision_response
from autospire.replay.recovery.in_process_checkpoint import (
    ExternalCombatCheckpointExecution,
    frozen,
)
from tests.replay.recovery.reward_fixture_evidence import (
    with_synthetic_blocked_auto_evidence,
    with_synthetic_resource_evidence,
)
from tests.replay.recovery.test_reward_checkpoint_chain import second_sealed_chain

F = Path(__file__).parents[2] / "fixtures/replay/external-combat-checkpoint"
PROVENANCE = json.loads((F / "provenance.json").read_text())
for name, key in (("native.json", "native_fixture_sha256"), ("second-ready.json", "second_ready_fixture_sha256"),
                  ("restored.json", "restored_fixture_sha256")):
    assert hashlib.sha256((F / name).read_bytes()).hexdigest() == PROVENANCE[key]
RAW = gzip.decompress((F / PROVENANCE["source_fixture"]).read_bytes())
assert hashlib.sha256(RAW).hexdigest() == PROVENANCE["source_sha256"]


def armed():
    chain, second, client, before = second_sealed_chain()
    after = with_synthetic_resource_evidence(
        decision_response(json.loads((F / "second-ready.json").read_text())))
    cap = second.saved.capture.metadata
    receipt = after["replay_evidence"]["restored_checkpoint"]
    receipt.update(id=cap["id"], save_sha256=cap["save_sha256"], saved_projection=deepcopy(cap["saved_projection"]))

    def restore(*args, **kwargs):
        client.current = deepcopy(after)
        return client.current

    client.restore_replay_checkpoint = restore
    second.restore(client, before)
    value = ExternalCombatCheckpointExecution(chain, client)
    frames = with_synthetic_resource_evidence(
        {k: decision_response(v) for k, v in json.loads((F / "native.json").read_text()).items()})
    # Receipt identity is an explicit caller seam, as in reward chain tests.
    # Captured saved projection and reload count must already be identical.
    captured = frames["map-1913-before-room1915"]["replay_evidence"]["restored_checkpoint"]
    owned = json.loads(value.prior_receipt_json)
    def omit_times(saved):
        return {k: v for k, v in saved.items() if k not in {"start_time", "save_time", "run_time"}}
    assert omit_times(captured["saved_projection"]) == omit_times(owned["saved_projection"])
    assert captured["native_reload_count"] == owned["native_reload_count"] == 2
    for frame in frames.values():
        frame["replay_evidence"]["restored_checkpoint"] = deepcopy(owned)
    return value, chain, client, frames


def entered():
    value, chain, client, frames = armed()
    before = frames["map-1913-before-room1915"]
    entry = frames["map-1913-after-room1915-entry"]
    tokens = next(c for c in ActionSpace.from_response(before).commands if c[0] == "select_map_node" and c[1] == "map:1:6:4")
    client.current = entry
    value.record_input(1913, tuple(tokens), before, entry)
    deck_row = next(r for r in value.rows if r.get("t") == "deck" and r["s"] < 1915 and r["cards"] == value.original_deck)
    native_deck = [c for c in entry["autospire"]["cards"] if c["zone"] == "deck"]
    active_bindings = {c["c"]: n["ref"] for c, n in zip(value.original_deck, native_deck, strict=True)}
    removed_input = deepcopy(PROVENANCE["actual_removed_card_input"])
    value.actual_inputs.append(removed_input)
    removed_ref = removed_input["tokens"][1]
    bindings = {cid: ref for cid, ref in active_bindings.items() if cid != 254}
    bindings[235] = removed_ref
    ordered_bindings = {**bindings, **active_bindings}
    labels = [{"sequence": 1913, "action": list(tokens)}]
    value.enter(entry, labels, bindings, ordered_bindings, client, source_deck=deck_row["cards"], source_deck_sequence=deck_row["s"])
    last = frames["action1947-after-before-exit1954"]
    # Last input before-frame is not separately captured. Retain the actual
    # command ownership without pretending this synthetic seam is a live run.
    value.lifecycle.last_input = {"sequence": 1947, "tokens": ("play_card", "unused"),
                        "command": {"cmd": "action", "action": "play_card", "args": {"card_index": 0}},
                        "before_json": frozen(entry), "after_json": frozen(last)}
    return value, chain, client, frames, labels


def abandoned_attempt(value, count=5):
    sequences = [row["s"] for row in value.rows
                 if value.original_room["s"] < row["s"] <= value.lifecycle.last_input["sequence"]][-count:]
    return {"entry_room_sequence": value.original_room["s"], "boundary_sequence": value.boundary_sequence,
            "sample_sequences": sequences, "committed_samples": 0}


def fixture_creature_bindings(value, state):
    opening = next(r for r in value.rows if r.get("t") == "combat_start" and r["s"] > value.original_room["s"])
    creatures = [*state["autospire"]["enemies"], *state["autospire"].get("pets", [])]
    source = [*opening["enemies"], *[r for r in value.rows if r.get("t") == "spawn"
              and opening["s"] < r["s"] < value.boundary_sequence]]
    return {r["cid"]: next(n["ref"] for n in creatures if n["kind"] == "MONSTER." + r["id"])
            for r in source}


def test_actual_external_map_owns_full_saved_resources_and_source_lineage():
    value, chain, client, frames, labels = entered()
    assert value.boundary_sequence == 1954 and value.resume_sequence == 1956 and value.target["s"] == 1957
    assert value.entry_input_sequence == 1913 and value.room["s"] == 1959
    assert value.armed["successful_reward_resumes"] == [352, 1679]
    assert value.lifecycle.capture["epoch"] == 3 and value.lifecycle.capture["capture_action_ordinal"] == 34
    assert len(value.original_deck) == len(value.header["starting_deck"]) == 18
    assert value.epoch_header() == value.header
    assert value.lifecycle.noncombat_json == frozen(labels)
    assert value.epoch_header()["starting_max_hp"] == 64
    assert value.epoch_header()["reloads"] == 3
    assert len(value.permanent_bindings["active_source_ids"]) == 18
    assert value.permanent_bindings["preserved_tombstones"][0]["source_cid"] == 235
    assert len(value.retired_source_ids) == 19 and 235 in value.retired_source_ids


@pytest.mark.parametrize("fault", ["retired_live", "changed_previous", "unknown_extra", "missing_actual_remove"])
def test_external_entry_preserves_tombstones_without_accepting_new_or_live_aliases(fault):
    value, chain, client, frames, labels = entered()
    state = frames["map-1913-after-room1915-entry"]
    native = [c for c in state["autospire"]["cards"] if c["zone"] == "deck"]
    active = {c["c"]: n["ref"] for c, n in zip(value.original_deck, native, strict=True)}
    old = {cid: ref for cid, ref in active.items() if cid != 254}
    old[235] = value.permanent_bindings["preserved_tombstones"][0]["native_ref"]
    ordered = {**old, **active}
    if fault == "retired_live":
        old[235] = ordered[235] = active[236]
    elif fault == "changed_previous":
        ordered[236] = "foreign"
    elif fault == "unknown_extra":
        old[999] = ordered[999] = "foreign-departed"
    else:
        value.actual_inputs = [i for i in value.actual_inputs if i["source_sequence"] != 1898]
    with pytest.raises(ValueError):
        value.validate_permanent_bindings(state, old, ordered)


@pytest.mark.parametrize("fault", ["generation", "ordinal", "receipt", "epoch", "foreign_current"])
def test_actual_map_capture_must_be_new_and_still_in_owned_reward_epoch(fault):
    value, chain, client, frames = armed()
    before = frames["map-1913-before-room1915"]
    after = frames["map-1913-after-room1915-entry"]
    ev = after["replay_evidence"]
    if fault == "generation":
        ev["checkpoint"]["save_generation"] = before["replay_evidence"]["checkpoint_save_generation"]
        ev["checkpoint_save_generation"] = ev["checkpoint"]["save_generation"]
    elif fault == "ordinal":
        ev["checkpoint"]["capture_action_ordinal"] = value.armed["prior_capture_action_ordinal"]
    elif fault == "receipt":
        ev["restored_checkpoint"]["id"] = "foreign"
    elif fault == "epoch":
        ev["checkpoint_epoch"] = 4
    client.current = after if fault != "foreign_current" else before
    with pytest.raises(ValueError):
        value.record_input(1913, ("select_map_node", "map:1:6:4"), before, after)
    assert value.lifecycle.capture is None


@pytest.mark.parametrize("fault", ["one_step", "failed_step", "foreign_client", "ready_changed", "build", "source"])
def test_raw_plan_cannot_arm_without_actual_successful_same_client_reward_prefix(fault):
    value, chain, client, frames = armed()
    if fault == "one_step":
        chain.steps.pop()
    elif fault == "failed_step":
        chain.steps[-1].loads[0]["status"] = "attempted"
    elif fault == "foreign_client":
        client = object()
    elif fault == "ready_changed":
        client.current["autospire"]["revision"] = "foreign"
    elif fault == "build":
        chain.build_sha256 = "0" * 64
    elif fault == "source":
        chain.raw += b"\n"
    with pytest.raises((ValueError, AttributeError)):
        ExternalCombatCheckpointExecution(chain, client)


@pytest.mark.parametrize("fault", ["inexact", "extra_boundary", "bad_map", "map_unselectable", "different_room", "final_deck", "remap_duplicate"])
def test_external_source_grammar_cannot_skip_or_reconstruct_state(fault):
    value, chain, client, frames = armed()
    rows = deepcopy(value.rows)
    by = {r["s"]: r for r in rows}
    if fault == "inexact":
        by[1957]["exact"] = False
    elif fault == "extra_boundary":
        by[1900]["t"] = "remap"
    elif fault == "bad_map":
        by[1913]["option_id"] = "0,0"
    elif fault == "map_unselectable":
        by[1912]["options"][1]["selectable"] = False
    elif fault == "different_room":
        by[1959]["coord"] = "0,0"
    elif fault == "final_deck":
        by[1954]["final_deck"][0]["up"] = 1
    else:
        by[1957]["cards"][1]["to"] = by[1957]["cards"][0]["to"]
    # Constructor binds raw digest before grammar, so this caller seam explicitly
    # rebinds both plan certificates to the mutated source for grammar negatives.
    from dataclasses import replace
    raw = b"\n".join(json.dumps(r).encode() for r in rows)
    chain.raw = raw
    digest = hashlib.sha256(raw).hexdigest()
    for step in chain.steps:
        step.plan = replace(step.plan, source_sha256=digest)
    with pytest.raises(ValueError):
        ExternalCombatCheckpointExecution(chain, client)


@pytest.mark.parametrize("fault", ["hp", "gold", "max_hp", "rng", "added_floor", "relic", "relic_attribute", "potion", "slot", "reload"])
def test_saved_source_fields_all_match_owned_native_pre_room_projection(fault):
    value, chain, client, frames = armed()
    if fault in {"hp", "gold"}:
        value.resume[fault] += 1
    elif fault == "max_hp":
        value.header["starting_max_hp"] += 1
    elif fault == "rng":
        value.header["rng_state"]["niche"] += 1
    elif fault == "added_floor":
        value.header["starting_deck"][0]["added_floor"] += 1
    elif fault == "relic":
        value.header["starting_relics"].reverse()
    elif fault == "relic_attribute":
        value.resume["relics"][0]["counter"] = 999
    elif fault == "potion":
        value.header["potions"][1]["id"] = "UNKNOWN"
        value.resume["potions"][1]["id"] = "UNKNOWN"
    elif fault == "slot":
        value.header["potions"][1]["slot"] = 0
        value.resume["potions"][1]["slot"] = 0
    else:
        value.resume["reloads"] = 4
    with pytest.raises(ValueError):
        value.validate_source_save(frames["map-1913-after-room1915-entry"]["replay_evidence"]["checkpoint"])


def test_exit_cleanup_is_only_archived_without_claiming_native_consumption():
    value, chain, client, frames, labels = entered()
    state = frames["action1947-after-before-exit1954"]
    previous = deepcopy(state)
    value.prove_source_teardown(state, windows_idle=True, abandoned_attempt=abandoned_attempt(value))
    assert state == previous and value.lifecycle.loads == []
    proof = value.audit()["source_teardown"]
    assert proof["status"] == "unverified_source_abandoned_attempt"
    assert [r["source"]["s"] for r in proof["records"]] == [1948, 1949, 1950, 1951, 1952, 1953]
    assert [r["source"]["tgt_cid"] for r in proof["records"][-3:]] == [36, 35, 35]
    assert all(r["native_event_consumed"] is False for r in proof["records"])


@pytest.mark.parametrize("fault", ["busy", "changed_frame", "later_input", "pending_native", "terminal"])
def test_source_teardown_rejects_unstable_terminal_or_additional_input(fault):
    value, chain, client, frames, labels = entered()
    state = frames["action1947-after-before-exit1954"]
    by = {r["s"]: r for r in value.rows}
    if fault == "changed_frame":
        state["player"]["gold"] += 1
    elif fault == "later_input":
        by[1950]["t"] = "play"
    elif fault == "pending_native":
        state["replay_evidence"]["pending_blocked_auto"] = ["task"]
    elif fault == "terminal":
        state["player"]["hp"] = 0
    if fault not in {"changed_frame", "busy"}:
        value.lifecycle.last_input["after_json"] = frozen(state)
    with pytest.raises(ValueError):
        value.prove_source_teardown(state, windows_idle=fault != "busy", abandoned_attempt=abandoned_attempt(value))
    assert value.teardown is None and value.lifecycle.loads == []


def test_failed_third_native_attempt_keeps_attempt_receipt_and_cannot_retry():
    value, chain, client, frames, labels = entered()
    state = frames["action1947-after-before-exit1954"]
    value.prove_source_teardown(state, windows_idle=True, abandoned_attempt=abandoned_attempt(value))
    calls = []

    def failed(*args, **kwargs):
        calls.append((args, kwargs))
        raise ValueError("native teardown failed")

    client.restore_replay_checkpoint = failed
    with pytest.raises(ValueError, match="native teardown failed"):
        value.restore(client, state, noncombat=labels, discarded_pending=5, windows_idle=True)
    with pytest.raises(ValueError, match="owned unused"):
        value.restore(client, state, noncombat=labels, discarded_pending=5, windows_idle=True)
    assert len(calls) == 1 and value.lifecycle.loads[0]["status"] == "attempted"


def synthetic_restored_opening(value, frames):
    """Explicit restore-control seam; no claim of actual native reload.

    Preserve every entry projection while substituting unique reference IDs,
    then add the expected receipt. Actual third opening will need its own pilot.
    """
    import uuid

    from autospire.replay.recovery.reward_checkpoint import _object_refs

    entry = frames["map-1913-after-room1915-entry"]
    refs = _object_refs(entry)
    mapping = {ref: uuid.uuid5(uuid.NAMESPACE_URL, "external-unit-restore:" + ref).hex for ref in refs}

    def fresh(v):
        if isinstance(v, dict):
            return {k: fresh(x) for k, x in v.items()}
        if isinstance(v, list):
            return [fresh(x) for x in v]
        if isinstance(v, str):
            return mapping.get(v, v)
        return v

    after = fresh(entry)
    after["autospire"]["map"] = deepcopy(entry["autospire"]["map"])
    after["autospire"]["revision"] = uuid.uuid5(uuid.NAMESPACE_URL, "external-unit-revision").hex
    cap = value.lifecycle.capture
    ev = after["replay_evidence"]
    ev.update(checkpoint=None, checkpoint_epoch=4, restored_checkpoint={
        "id": cap["id"], "save_sha256": cap["save_sha256"], "old_epoch": 3, "epoch": 4,
        "stage": "pre_room", "saved_projection": deepcopy(cap["saved_projection"]), "native_reload_count": 3})
    return with_synthetic_blocked_auto_evidence(after)


@pytest.mark.parametrize("fault", ["pending", "old_card_ref", "wrong_opening_rng", "wrong_receipt"])
def test_post_load_failures_remain_attempted_and_cannot_be_marked_or_retried(fault):
    value, chain, client, frames, labels = entered()
    state = frames["action1947-after-before-exit1954"]
    value.prove_source_teardown(state, windows_idle=True, abandoned_attempt=abandoned_attempt(value))
    after = synthetic_restored_opening(value, frames)
    if fault == "pending":
        after["replay_evidence"]["pending_blocked_auto"] = ["task"]
    elif fault == "old_card_ref":
        old = next(c for c in state["autospire"]["cards"] if c["zone"] == "deck")
        new = next(c for c in after["autospire"]["cards"] if c["zone"] == "deck")
        new["ref"] = old["ref"]
    elif fault == "wrong_opening_rng":
        after["replay_evidence"]["opening_rng"]["rng_state"]["niche"] += 1
    else:
        after["replay_evidence"]["restored_checkpoint"]["save_sha256"] = "0" * 64
    calls = []

    def restore(*args, **kwargs):
        calls.append((args, kwargs))
        client.current = after
        return with_synthetic_blocked_auto_evidence(after)

    client.restore_replay_checkpoint = restore
    with pytest.raises(ValueError):
        value.restore(client, state, noncombat=labels, discarded_pending=5, windows_idle=True)
    assert value.lifecycle.loads[0]["status"] == "attempted" and value.lifecycle.epoch is None
    with pytest.raises(ValueError, match="owned unused"):
        value.restore(client, state, noncombat=labels, discarded_pending=5, windows_idle=True)
    assert len(calls) == 1


def test_fresh_restored_epoch_keeps_light_actual_input_audit():
    value, chain, client, frames, labels = entered()
    state = frames["action1947-after-before-exit1954"]
    value.prove_source_teardown(state, windows_idle=True, abandoned_attempt=abandoned_attempt(value))
    after = synthetic_restored_opening(value, frames)
    client.restore_replay_checkpoint = lambda *a, **k: deepcopy(after)
    epoch = value.restore(client, state, noncombat=labels, discarded_pending=5, windows_idle=True)
    assert epoch.resume_source_sequence == 1956 and epoch.start_source_sequence == 1959
    value.record_input(2000, ("end_turn",), after, deepcopy(after))
    assert value.audit()["actual_inputs"][-1]["source_sequence"] == 2000
    assert value.audit()["actual_inputs"][-1]["command"] == {"cmd": "action", "action": "end_turn", "args": {}}


def test_actual_third_native_restore_preserves_map_coordinates_and_freshens_objects():
    value, chain, client, frames = armed()
    actual = with_synthetic_resource_evidence(
        {k: decision_response(v) for k, v in json.loads((F / "restored.json").read_text()).items()})
    assert actual["before"]["autospire"]["map"] == actual["after"]["autospire"]["map"]
    assert actual["after"]["replay_evidence"]["checkpoint_epoch"] == 4
    assert actual["after"]["replay_evidence"]["restored_checkpoint"]["native_reload_count"] == 3
    value.validate_restored_boundary(actual["before"], actual["after"])


@pytest.mark.parametrize("fault", ["map_ref", "map_structure", "old_card", "old_potion", "map_as_card", "future_field"])
def test_actual_restored_reference_gate_checks_map_separately_without_prefix_waivers(fault):
    value, chain, client, frames = armed()
    actual = with_synthetic_resource_evidence(
        {k: decision_response(v) for k, v in json.loads((F / "restored.json").read_text()).items()})
    old, new = actual["before"]["autospire"], actual["after"]["autospire"]
    if fault == "map_ref":
        new["map"][0]["ref"] = "foreign-map"
    elif fault == "map_structure":
        new["map"].pop()
    elif fault == "old_card":
        new["cards"][0]["ref"] = old["cards"][0]["ref"]
    elif fault == "old_potion":
        new["potions"][0]["ref"] = old["potions"][0]["ref"]
    elif fault == "map_as_card":
        new["cards"][0]["ref"] = old["map"][0]["ref"]
    else:
        old["future_native_object"] = new["future_native_object"] = {"ref": "map:1:999:999"}
    with pytest.raises(ValueError):
        value.validate_restored_boundary(actual["before"], actual["after"])


@pytest.mark.parametrize("args", [[],
    ["--reward-checkpoint-recovery", "--reward-checkpoint-reload-limit", "2", "--in-process-checkpoint-recovery"]])
def test_explicit_external_cli_cannot_change_legacy_in_process_mode(monkeypatch, tmp_path, args):
    import sys

    monkeypatch.setattr(sys, "argv", ["convert", "--dataset", str(tmp_path), "--engine", str(tmp_path),
                                      "--external-combat-checkpoint-recovery", *args])
    with pytest.raises(SystemExit) as error:
        execution_command.main()
    assert error.value.code == 2


@pytest.mark.parametrize("enabled,fault,reused", [(False, None, True), (False, "missing_flag", True),
    (False, "integer_flag", False), (True, None, True), (True, "missing_flag", False),
    (True, "integer_flag", False), (True, "missing_fingerprint", False)])
def test_external_cache_requires_boolean_mode_and_own_helper_fingerprint(monkeypatch, tmp_path, enabled, fault, reused):
    import sys

    import autospire.replay.execution.converter as converter
    raw = json.dumps({"t": "header", "replay_version": 7, "build_id_full": "v0.111.0+41cef1ea",
        "player_count": 1, "character": "IRONCLAD", "game_mode": "standard", "modifiers": [],
        "floor": 0, "ascension": 0, "seed": "fixture", "mods": []}).encode()
    source = tmp_path / "source.gz"
    source.write_bytes(gzip.compress(raw))
    (tmp_path / "manifest.json").write_text(json.dumps({"runs": [{"run_hash": "test", "path": str(source),
        "win": False, "sha256": hashlib.sha256(raw).hexdigest()}]}))
    monkeypatch.setattr(execution_artifacts, "engine_fingerprint", lambda _: {"engine": "fixture"})
    monkeypatch.setattr(converter, "convert", lambda *a, **k: ({"samples": 0, "success": False}, []))
    argv = ["convert", "--dataset", str(tmp_path), "--engine", "unused"]
    if enabled:
        argv.extend(["--reward-checkpoint-recovery", "--reward-checkpoint-reload-limit", "2",
                     "--external-combat-checkpoint-recovery"])
    monkeypatch.setattr(sys, "argv", argv + ["--run-hash", "test"])
    execution_command.main()
    output = tmp_path / "converted/test.result.json"
    result = json.loads(output.read_text())
    if fault == "missing_flag":
        result.pop("external_combat_checkpoint_recovery")
    elif fault == "integer_flag":
        result["external_combat_checkpoint_recovery"] = int(enabled)
    elif fault == "missing_fingerprint":
        result.pop("external_combat_checkpoint_execution_fingerprint")
    output.write_text(json.dumps(result))
    workers = []

    class Worker:
        returncode = 1

        def __init__(self, *a, **k):
            workers.append(a)

        def communicate(self, **k):
            return "", "fixture worker"

    monkeypatch.setattr(execution_workers.subprocess, "Popen", Worker)
    monkeypatch.setattr(sys, "argv", argv + ["--reuse"])
    execution_command.main()
    assert len(workers) == (0 if reused else 1)


@pytest.mark.parametrize("kind", ["hit", "attack", "block", "unknown_future_effect", "power_lost"])
def test_discarded_attempt_callbacks_need_no_effect_or_hp_consumption_proof(kind):
    value, chain, client, frames, labels = entered()
    state = frames["action1947-after-before-exit1954"]
    row = value.rows[value.indices[1951]]
    row.update(t=kind, tgt_cid=999999, n=-200, amount=1000)
    value.exit["hp"] = 1
    value.exit["final_relics"] = []
    value.prove_source_teardown(state, windows_idle=True, abandoned_attempt=abandoned_attempt(value))
    assert value.teardown["records"][3] == {"source": row, "native_event_consumed": False}


@pytest.mark.parametrize("kind", ["pick", "decision", "outcome", "potion_start", "potion_used", "room",
                                  "combat_start", "combat_end", "end", "header", "resume", "remap", "play", "end_turn",
                                  "console", "console_command", "control", "gap"])
def test_abandoned_suffix_cannot_skip_new_inputs_or_lifecycle(kind):
    value, chain, client, frames, labels = entered()
    state = frames["action1947-after-before-exit1954"]
    value.rows[value.indices[1951]].update(t=kind, side="player", auto=False)
    with pytest.raises(ValueError, match="input or lifecycle"):
        value.prove_source_teardown(state, windows_idle=True, abandoned_attempt=abandoned_attempt(value))


@pytest.mark.parametrize("fault", ["committed", "entry", "boundary", "foreign_sample", "bool_count", "location"])
def test_discard_receipt_and_callback_location_must_be_owned(fault):
    value, chain, client, frames, labels = entered()
    state = frames["action1947-after-before-exit1954"]
    receipt = abandoned_attempt(value)
    if fault == "committed":
        receipt["committed_samples"] = 1
    elif fault == "entry":
        receipt["entry_room_sequence"] -= 1
    elif fault == "boundary":
        receipt["boundary_sequence"] += 1
    elif fault == "foreign_sample":
        receipt["sample_sequences"][0] = value.original_room["s"] - 1
    elif fault == "bool_count":
        receipt["committed_samples"] = False
    else:
        value.rows[value.indices[1951]]["floor"] += 1
    with pytest.raises(ValueError):
        value.prove_source_teardown(state, windows_idle=True, abandoned_attempt=receipt)
    assert value.lifecycle.loads == []


def test_restore_rejects_sample_count_different_from_isolated_attempt():
    value, chain, client, frames, labels = entered()
    state = frames["action1947-after-before-exit1954"]
    value.prove_source_teardown(state, windows_idle=True, abandoned_attempt=abandoned_attempt(value))
    with pytest.raises(ValueError, match="discarded attempt"):
        value.restore(client, state, noncombat=labels, discarded_pending=4, windows_idle=True)
    assert value.lifecycle.loads == []


def test_zero_sample_attempt_can_restore_with_matching_isolation_receipt():
    value, chain, client, frames, labels = entered()
    state = frames["action1947-after-before-exit1954"]
    receipt = abandoned_attempt(value)
    receipt["sample_sequences"] = []
    value.prove_source_teardown(state, windows_idle=True, abandoned_attempt=receipt)
    client.restore_replay_checkpoint = lambda *args, **kwargs: synthetic_restored_opening(value, frames)
    value.restore(client, state, noncombat=labels, discarded_pending=0, windows_idle=True)
    assert value.lifecycle.loads[0]["discarded_pending_samples"] == 0



def test_discard_receipt_can_include_multiple_labels_at_one_source_sequence():
    value, chain, client, frames, labels = entered()
    state = frames["action1947-after-before-exit1954"]
    receipt = abandoned_attempt(value)
    receipt["sample_sequences"][0] = receipt["sample_sequences"][1]
    value.prove_source_teardown(state, windows_idle=True, abandoned_attempt=receipt)
    assert len(value.teardown["sample_isolation"]["sample_sequences"]) == 5
