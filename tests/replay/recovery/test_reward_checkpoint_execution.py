"""Actual saved/ready frames, with explicitly synthetic caller/input transitions."""

import gzip
import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from autospire.replay.recovery.reward_checkpoint_execution import (
    JOURNALS,
    RewardCheckpointExecution,
)
from autospire.replay.recovery.reward_restart_plan import plan_reward_restart
from tests.replay.recovery.reward_fixture_evidence import (
    with_synthetic_blocked_auto_evidence,
    with_synthetic_resource_evidence,
)

F = Path(__file__).parents[2] / "fixtures/replay/reward-checkpoint-execution"
PROVENANCE = json.loads((F / "provenance.json").read_text())
FRAME_BYTES = (F / "54316-native.json").read_bytes()
assert hashlib.sha256(FRAME_BYTES).hexdigest() == PROVENANCE["fixture_sha256"]
FRAMES = with_synthetic_blocked_auto_evidence(
    with_synthetic_resource_evidence(json.loads(FRAME_BYTES))
)
RAW = gzip.decompress((F / PROVENANCE["raw_fixture"]).read_bytes())
PLAN = plan_reward_restart(
    RAW,
    source_sha256=PROVENANCE["raw_source_sha256"],
    resume_sequence=674,
    allow_unknown_environment=True,
)
BUILD = PROVENANCE["native_build_sha256"]


class Client:
    def __init__(self, after=None, *, fail=False):
        self.current = deepcopy(FRAMES["source-672"])
        self.after = deepcopy(after or FRAMES["after-restore"])
        self.calls = []
        self.fail = fail

    def restore_replay_checkpoint(self, checkpoint_id, *, expected_epoch):
        self.calls.append((checkpoint_id, expected_epoch))
        if self.fail:
            raise ValueError("native restore failed after teardown")
        self.current = self.after
        return self.current


def session(*, pending=None, before_fault=None):
    value = RewardCheckpointExecution(PLAN, RAW, build_sha256=BUILD)
    client = Client()
    initial = deepcopy(FRAMES["source-667"])
    initial["replay_evidence"]["checkpoint"] = None
    value.observe_start(initial, client)
    # This is a synthetic legal combat-ending input, not a claim that the unit
    # test re-executes the original source's complete 128 native commands.
    before = deepcopy(initial)
    before.update(decision="combat_play", round=7)
    before["autospire"]["state"].update(decision="combat_play", round=7)
    before["autospire"]["legal_actions"] = [
        {"tokens": ["end_turn"], "command": {"cmd": "action", "action": "end_turn", "args": {}}}
    ]
    if before_fault:
        before_fault(before)
    value.record_input(663, ("end_turn",), before, deepcopy(FRAMES["source-667"]))
    for sequence in range(667):
        value.completed_source(sequence)
    value.enter(deepcopy(FRAMES["source-667"]), pending_samples=pending or [], completed_combats=4)
    return value, client


def branch(value):
    before = deepcopy(FRAMES["source-667"])
    gold = next(r for r in before["autospire"]["rewards"] if r["kind"] == "gold")
    middle = deepcopy(before)
    middle["player"]["gold"] = 77
    middle["replay_evidence"]["gold_changes"] = deepcopy(
        FRAMES["source-672"]["replay_evidence"]["gold_changes"]
    )
    middle["autospire"]["rewards"] = [
        r for r in middle["autospire"]["rewards"] if r["ref"] != gold["ref"]
    ]
    for reward in middle["autospire"]["rewards"]:
        reward["index"] -= 1
    for action in middle["autospire"]["legal_actions"]:
        if action["tokens"][0] in {"take_reward", "skip_reward"}:
            action["command"]["args"]["reward_index"] -= 1
    middle["autospire"]["legal_actions"] = [
        a for a in middle["autospire"]["legal_actions"] if gold["ref"] not in a["tokens"]
    ]
    value.completed_source(667)
    value.completed_source(668)
    value.record_input(669, ("take_reward", gold["ref"]), before, middle)
    value.completed_source(669)
    relic = next(r for r in middle["autospire"]["rewards"] if r["kind"] == "relic")
    value.record_input(670, ("take_reward", relic["ref"]), middle, deepcopy(FRAMES["source-672"]))
    value.completed_source(670)
    value.completed_source(671)
    return deepcopy(FRAMES["source-672"])


def cursors(state):
    return {
        key: len(state["replay_evidence"][key])
        for key in (
            "selections",
            "drawn_cards",
            "played_cards",
            "generated_cards",
            "spawned_enemies",
            "card_departures",
            "hand_flushes",
            "gold_changes",
        )
    }


def seal(value, state, **kwargs):
    return value.seal_branch(
        state,
        windows_idle=True,
        cursors=cursors(state),
        pending_samples=[],
        noncombat=[
            {"sequence": 500, "action": ["earlier"]},
            {"sequence": 669, "action": ["take_reward", "gold"]},
            {"sequence": 670, "action": ["take_reward", "relic"]},
        ],
        **kwargs,
    )


def test_complete_original_branch_then_one_same_client_restore_preserves_provisional_prefix():
    value, client = session()
    state = branch(value)
    preserved, archived = seal(value, state)
    assert [s["sequence"] for s in preserved] == [500]
    assert [s["sequence"] for s in archived] == [669, 670]
    epoch = value.restore(client, state)
    assert len(client.calls) == 1
    assert epoch.start_source_sequence == 677 and epoch.resume_source_sequence == 674
    assert json.loads(epoch.resources_json)["gold"] == 51
    assert json.loads(epoch.resources_json)["potions"] == [
        {"id": "POTION.WEAK_POTION", "slot_index": 0}
    ]
    assert value.entry["pending_samples"] == 0 and value.entry["completed_combats"] == 4
    assert value.entry["capture_input"]["source_sequence"] == 663
    assert value.entry["capture_input"]["capture_action_ordinal"] == 17 != len(value.actions)
    assert value.audit()["executed_reloads"][0]["status"] == "validated_ready"
    with pytest.raises(ValueError, match="sealed original branch"):
        value.restore(client, state)
    assert len(client.calls) == 1


@pytest.mark.parametrize(
    "fault",
    [
        lambda state: state["autospire"]["state"].pop("round"),
        lambda state: state["replay_evidence"].update(energy_player_ref="foreign"),
        lambda state: state["replay_evidence"].update(energy_combat_ref="foreign"),
    ],
)
def test_original_capture_must_first_appear_on_actual_same_domain_combat_end(fault):
    with pytest.raises(ValueError, match="combat-ending input"):
        session(before_fault=fault)


def test_capture_cannot_bind_an_old_round_or_an_unrelated_input_in_the_same_combat():
    with pytest.raises(ValueError, match="source input"):
        session(before_fault=lambda state: state["autospire"]["state"].update(round=6))
    with pytest.raises(ValueError, match="source location"):
        session(before_fault=lambda state: state["autospire"]["state"]["context"].update(floor=15))


def test_earlier_checkpoint_can_retire_before_target_combat_without_resetting_ordinal():
    execution = RewardCheckpointExecution(PLAN, RAW, build_sha256=BUILD)
    before = deepcopy(FRAMES["source-667"])
    before["autospire"]["state"].update(decision="combat_play", round=7)
    before["autospire"]["legal_actions"] = [
        {"tokens": ["end_turn"], "command": {"cmd": "action", "action": "end_turn", "args": {}}}
    ]
    captured = deepcopy(FRAMES["source-667"])
    # Isolate an earlier room's lifecycle, before the target source combat.
    execution.record_input(1, ("end_turn",), before, captured)
    assert execution._capture_input is None
    cleared = deepcopy(captured)
    cleared["replay_evidence"]["checkpoint"] = None
    execution.record_input(2, ("end_turn",), before, cleared)
    assert execution._capture is None
    assert execution._ordinal == captured["replay_evidence"]["checkpoint"]["capture_action_ordinal"]
    with pytest.raises(ValueError, match="ordinal is not monotonic"):
        execution.record_input(3, ("end_turn",), before, captured)


@pytest.mark.parametrize("replace_capture", [False, True])
def test_owned_target_capture_cannot_retire_or_change_before_restore(replace_capture):
    execution, _ = session()
    before = deepcopy(FRAMES["source-667"])
    gold = next(r for r in before["autospire"]["rewards"] if r["kind"] == "gold")
    after = deepcopy(before)
    if replace_capture:
        after["replay_evidence"]["checkpoint"]["capture_action_ordinal"] += 1
    else:
        after["replay_evidence"]["checkpoint"] = None
    with pytest.raises(ValueError, match="capture.*before.*restore"):
        execution.record_input(669, ("take_reward", gold["ref"]), before, after)


@pytest.mark.parametrize("fault", [None, "source_floor", "capture_floor", "local_floor", "act"])
def test_later_act_capture_binds_global_and_act_local_floors_separately(fault):
    # Synthetic record_input seam: a later-act input has global floor 31 and
    # local floor 14. This does not claim a full later-act native restore.
    rows = [json.loads(line) for line in RAW.splitlines()]
    for index in (663, PLAN.combat_end_index):
        rows[index].update(act=2, floor=31)
    if fault == "source_floor":
        rows[663]["floor"] = 32
    raw = b"".join((json.dumps(row) + "\n").encode() for row in rows)
    plan = replace(
        PLAN,
        source_sha256=hashlib.sha256(raw).hexdigest(),
        source_rows_json=tuple(
            json.dumps(row, sort_keys=True, separators=(",", ":")) for row in rows
        ),
    )
    execution = RewardCheckpointExecution(plan, raw, build_sha256=BUILD)
    before = deepcopy(FRAMES["source-667"])
    before["autospire"]["state"].update(decision="combat_play", round=7)
    before["autospire"]["state"]["context"].update(act=2, floor=14)
    before["autospire"]["legal_actions"] = [
        {"tokens": ["end_turn"], "command": {"cmd": "action", "action": "end_turn", "args": {}}}
    ]
    after = deepcopy(FRAMES["source-667"])
    capture = after["replay_evidence"]["checkpoint"]
    capture.update(act=2, floor=31, act_floor=14)
    if fault == "capture_floor":
        capture["floor"] = 14
    elif fault == "local_floor":
        before["autospire"]["state"]["context"]["floor"] = 31
    elif fault == "act":
        before["autospire"]["state"]["context"]["act"] = 1
    if fault is None:
        execution.record_input(663, ("end_turn",), before, after)
        assert execution.actions[0]["source_sequence"] == 663
    else:
        with pytest.raises(ValueError, match="source location"):
            execution.record_input(663, ("end_turn",), before, after)


def test_source_callback_completion_and_commit_cannot_be_assumed_from_saved_validator():
    with pytest.raises(ValueError, match="checked and committed"):
        session(pending=[{"sequence": 663}])
    value, _ = session()
    with pytest.raises(ValueError, match="prefix not consumed"):
        value.enter(FRAMES["source-667"], pending_samples=[], completed_combats=4)


def test_original_combat_is_committed_once_not_recounted_as_reward_resume():
    value, _ = session()
    value.saved = None
    with pytest.raises(ValueError, match="commit count changed"):
        value.enter(FRAMES["source-667"], pending_samples=[], completed_combats=5)


def test_source_gold_reward_cannot_bypass_existing_gold_fifo_consumption():
    value, _ = session()
    state = branch(value)
    positions = cursors(state)
    del positions["gold_changes"]
    with pytest.raises(ValueError, match="owned source FIFO"):
        value.seal_branch(
            state, windows_idle=True, cursors=positions, pending_samples=[], noncombat=[]
        )


def test_source_completion_is_raw_sequence_not_normalized_index_or_duplicate():
    value, _ = session()
    with pytest.raises(ValueError, match="skipped or reordered"):
        value.completed_source(668)
    value.completed_source(667)
    with pytest.raises(ValueError, match="skipped or reordered"):
        value.completed_source(667)
    with pytest.raises(ValueError, match="integer"):
        value.source_index(True)


@pytest.mark.parametrize(
    "key",
    [
        "creature_events",
        "selections",
        "player_hp_changes",
        "player_damage_received",
        "player_heals",
        "player_max_hp_changes",
        "energy_changes",
        "potion_uses",
        "turn_end_card_events",
        "blocked_auto_events",
    ],
)
def test_original_branch_cannot_launder_unchanged_unowned_history(key):
    value, _ = session()
    state = branch(value)
    state["replay_evidence"][key].append({"unknown": True})
    with pytest.raises(ValueError, match="unsupported journal"):
        seal(value, state)


def test_branch_requires_actual_input_for_every_completion_and_no_silent_reward_disappearance():
    value, _ = session()
    state = branch(value)
    value._branch._inputs.pop()
    with pytest.raises(ValueError, match="lacks an actual input"):
        seal(value, state)
    value, _ = session()
    state = branch(value)
    state["autospire"]["rewards"].clear()
    with pytest.raises(ValueError, match="without source input"):
        seal(value, state)


@pytest.mark.parametrize("fault", ["pending", "unread", "different_client", "modified_state"])
def test_restore_requires_complete_owned_local_branch_proof(fault):
    value, client = session()
    state = branch(value)
    if fault in {"pending", "unread"}:
        positions = cursors(state)
        if fault == "unread":
            positions["gold_changes"] -= 1
        with pytest.raises(ValueError):
            value.seal_branch(
                state,
                windows_idle=fault != "pending",
                cursors=positions,
                pending_samples=[],
                noncombat=[],
            )
    else:
        seal(value, state)
        if fault == "modified_state":
            state["player"]["gold"] = 999
        with pytest.raises(ValueError, match="sealed original branch"):
            value.restore(Client() if fault == "different_client" else client, state)
    assert not client.calls


@pytest.mark.parametrize("history", JOURNALS)
def test_fresh_epoch_cannot_clear_or_advance_unknown_nonempty_history(history):
    value, client = session()
    state = branch(value)
    seal(value, state)
    client.after["replay_evidence"][history].append({"unknown": True})
    with pytest.raises(ValueError):
        value.restore(client, state)
    assert len(client.calls) == 1 and value.epoch is None
    with pytest.raises(ValueError, match="sealed original branch"):
        value.restore(client, state)
    assert len(client.calls) == 1


def test_native_restore_failure_is_not_retried_or_original_offer_cancelled():
    value, client = session()
    state = branch(value)
    seal(value, state)
    client.fail = True
    with pytest.raises(ValueError, match="failed after teardown"):
        value.restore(client, state)
    with pytest.raises(ValueError, match="sealed original branch"):
        value.restore(client, state)
    assert len(client.calls) == 1


@pytest.mark.parametrize("fault", ["kind", "cid", "upgrade", "enchantment", "order"])
def test_original_source_deck_callback_cannot_be_hidden_by_the_last_saved_snapshot(fault):
    rows = [json.loads(line) for line in RAW.splitlines()]
    deck = deepcopy(PLAN.row(PLAN.entry_deck_index)["cards"])
    if fault == "kind":
        deck[0]["id"] = "DEFEND_SILENT"
    elif fault == "cid":
        deck[0]["c"] = 999999
    elif fault == "upgrade":
        deck[0]["up"] += 1
    elif fault == "enchantment":
        deck[0].update(enchantment="SWIFT", amount=999)
    else:
        deck.reverse()
    rows.insert(668, {"t": "deck", "s": 668, "act": 1, "floor": 14, "cards": deck})
    for sequence, row in enumerate(rows):
        row["s"] = sequence
    raw = b"".join((json.dumps(row) + "\n").encode() for row in rows)
    plan = plan_reward_restart(
        raw,
        source_sha256=hashlib.sha256(raw).hexdigest(),
        resume_sequence=675,
        allow_unknown_environment=True,
    )
    with pytest.raises(ValueError, match="deck callback"):
        RewardCheckpointExecution(plan, raw, build_sha256=BUILD)


def test_invalid_label_cannot_commit_a_branch_seal():
    value, client = session()
    state = branch(value)
    with pytest.raises(ValueError, match="unknown raw source sequence"):
        value.seal_branch(
            state,
            windows_idle=True,
            cursors=cursors(state),
            pending_samples=[],
            noncombat=[{"sequence": 999999}],
        )
    assert not value._branch.is_sealed and value.archived_labels == []
    seal(value, state)
    value.restore(client, state)
    assert len(client.calls) == 1


def test_sealed_branch_cannot_record_another_actual_input():
    value, client = session()
    state = branch(value)
    seal(value, state)
    gold = next(r for r in FRAMES["source-667"]["autospire"]["rewards"] if r["kind"] == "gold")
    with pytest.raises(ValueError, match="already sealed"):
        value.record_input(669, ("take_reward", gold["ref"]), FRAMES["source-667"], state)
    value.restore(client, state)
    assert len(client.calls) == 1


@pytest.mark.parametrize(
    "capability", ["player_heal_history_version", "player_max_hp_history_version"]
)
@pytest.mark.parametrize("version", [None, True, 0, 2])
def test_fresh_epoch_requires_exact_resource_history_capabilities(capability, version):
    value, client = session()
    state = branch(value)
    seal(value, state)
    client.after["replay_evidence"][capability] = version
    with pytest.raises(ValueError, match="native reward resource evidence"):
        value.restore(client, state)
    assert len(client.calls) == 1 and value.epoch is None
    with pytest.raises(ValueError, match="sealed original branch"):
        value.restore(client, state)
    assert len(client.calls) == 1


@pytest.mark.parametrize("journal", ["player_heals", "player_max_hp_changes"])
def test_native_resource_writes_cannot_hide_behind_unchanged_hp(journal):
    value, _ = session()
    state = branch(value)
    initial = FRAMES["source-667"]
    assert all(state["player"][k] == initial["player"][k] for k in ("hp", "max_hp"))
    state["replay_evidence"][journal].extend(
        [
            {"requested": 0, "actual": 0},
            {"requested": 1, "actual": 1},
            {"requested": -1, "actual": -1},
        ]
    )
    with pytest.raises(ValueError, match="unsupported journal " + journal):
        seal(value, state)
    assert not value._branch.is_sealed
