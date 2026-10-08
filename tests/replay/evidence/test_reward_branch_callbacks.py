"""Actual frames and rebased actual card-prompt projection; gold seam synthetic."""

import gzip
import hashlib
import json
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest

from autospire.game.wire import decision_response
from autospire.replay.recovery.reward_checkpoint_execution import RewardCheckpointExecution
from autospire.replay.recovery.reward_combat_retirement import prove_combat_retirement
from autospire.replay.recovery.reward_restart_plan import plan_reward_restart
from tests.replay.recovery.reward_fixture_evidence import with_synthetic_resource_evidence

F = Path(__file__).parents[2] / "fixtures/replay/reward-branch-callbacks"
PROVENANCE = json.loads((F / "provenance.json").read_text())
FRAME_BYTES = (F / "native.json").read_bytes()
assert hashlib.sha256(FRAME_BYTES).hexdigest() == PROVENANCE["fixture_sha256"]
FRAMES = with_synthetic_resource_evidence(json.loads(FRAME_BYTES))
FRAMES = {k: decision_response(v) if k != "combat-ending-input" else v for k, v in FRAMES.items()}
INTERMEDIATE_BYTES = (F / "actual-intermediate.json").read_bytes()
assert hashlib.sha256(INTERMEDIATE_BYTES).hexdigest() == PROVENANCE["actual_intermediate_sha256"]
INTERMEDIATE = with_synthetic_resource_evidence(json.loads(INTERMEDIATE_BYTES))
RAW = gzip.decompress((F / "source.jsonl.gz").read_bytes())
PLAN = plan_reward_restart(
    RAW,
    source_sha256=PROVENANCE["source_sha256"],
    resume_sequence=352,
    allow_unknown_environment=True,
    listed_build="v0.111.0",
)
BUILD = PROVENANCE["native_build_sha256"]


def ending_frames():
    """Reconstruct the before seam from the recorded ending input and native FIFO."""
    entry = deepcopy(FRAMES["reward-entry-341"])
    before = deepcopy(entry)
    actual = FRAMES["combat-ending-input"]
    before["autospire"]["state"].update(decision="combat_play", round=4)
    before["autospire"].update(
        pets=deepcopy(actual["before_pets"]), effects=deepcopy(actual["before_effects"])
    )
    before["autospire"]["cards"].append({"ref": actual["tokens"][1], "zone": "hand", "index": 3})
    final_hit = entry["replay_evidence"]["creature_events"][-1]
    assert final_hit["event"] == "hit" and final_hit["was_target_killed"] is True
    before["replay_evidence"]["creature_events"] = deepcopy(
        entry["replay_evidence"]["creature_events"][:-1]
    )
    before["autospire"]["enemies"] = [
        {"ref": actual["tokens"][2], "index": 0, "kind": final_hit["target_kind"]}
    ]
    before["autospire"]["legal_actions"] = [
        {"tokens": actual["tokens"], "command": actual["command"]}
    ]
    return before, entry, actual


def execution(*, before_fault=None, after_fault=None):
    value = RewardCheckpointExecution(PLAN, RAW, build_sha256=BUILD)
    before, entry, actual = ending_frames()
    if before_fault:
        before_fault(before)
    if after_fault:
        after_fault(entry)
    value.record_input(337, tuple(actual["tokens"]), before, entry)
    for s in range(341):
        value.completed_source(s)
    value.enter(entry, pending_samples=[], completed_combats=3)
    return value


def gold(value, *, fault=None):
    before = deepcopy(FRAMES["reward-entry-341"])
    after = deepcopy(before)
    selected = next(r for r in before["autospire"]["rewards"] if r["kind"] == "gold")
    after["player"]["gold"] = 55
    after["replay_evidence"]["gold_changes"] = deepcopy(
        FRAMES["potion-after-345"]["replay_evidence"]["gold_changes"]
    )
    after["replay_evidence"]["gold_reward_offers"] = deepcopy(
        FRAMES["potion-after-345"]["replay_evidence"]["gold_reward_offers"]
    )
    after["autospire"]["rewards"] = [
        r for r in after["autospire"]["rewards"] if r["ref"] != selected["ref"]
    ]
    after["autospire"]["legal_actions"] = [
        a for a in after["autospire"]["legal_actions"] if selected["ref"] not in a["tokens"]
    ]
    for reward in after["autospire"]["rewards"]:
        reward["index"] -= 1
    for action in after["autospire"]["legal_actions"]:
        if "reward_index" in action["command"]["args"]:
            action["command"]["args"]["reward_index"] -= 1
    if fault:
        fault(after)
    value.record_input(343, ("take_reward", selected["ref"]), before, after)
    return after


def potion(value, *, fault=None):
    before = gold(value)
    after = deepcopy(FRAMES["potion-after-345"])
    selected = next(r for r in before["autospire"]["rewards"] if r["kind"] == "potion")
    if fault:
        fault(after)
    value.record_input(345, ("take_reward", selected["ref"]), before, after)
    return after


def card_prompt(value):
    before = potion(value)
    final = deepcopy(FRAMES["card-after-346"])
    selected = next(r for r in before["autospire"]["rewards"] if r["kind"] == "card")
    # Actual v2 prompt projection is retained. Rebase its session-specific refs
    # to the original v1 session; preserve real metadata and omitted rewards.
    after = deepcopy(before)
    after["autospire"]["state"].update(decision="card_reward")
    chosen = final["autospire"]["cards"][-1]
    actual = INTERMEDIATE["card-prompt-after-346"]["autospire"]
    offers = deepcopy([c for c in actual["cards"] if c["zone"] == "offer"])
    assert actual["rewards"] is None
    refs = {offers[1]["ref"]: chosen["ref"]}
    offers[1]["ref"] = chosen["ref"]
    after["autospire"]["cards"] += offers
    after["autospire"].pop("rewards")
    after["autospire"]["prompt"] = deepcopy(actual["prompt"])
    for candidate in after["autospire"]["prompt"]["candidates"]:
        candidate["ref"] = refs.get(candidate["ref"], candidate["ref"])
    after["autospire"]["legal_actions"] = [
        {
            "tokens": ["select_card_reward", c["ref"]],
            "command": {"cmd": "action", "action": "select_card_reward", "args": {"card_index": i}},
        }
        for i, c in enumerate(offers)
    ]
    value.record_input(346, ("take_reward", selected["ref"]), before, after)
    return after, final, offers[1]["ref"]


def branch(value, *, card_fault=None):
    before, after, ref = card_prompt(value)
    if card_fault:
        card_fault(after)
    value.record_input(346, ("select_card_reward", ref), before, after)
    for s in range(341, 350):
        value.completed_source(s)
    return after


def seal(value, state, *, gold_cursor=True):
    ev = state["replay_evidence"]
    cursors = {
        k: len(ev[k])
        for k in (
            "selections",
            "generated_cards",
            "drawn_cards",
            "played_cards",
            "spawned_enemies",
            "card_departures",
            "hand_flushes",
            "gold_changes",
        )
    }
    if not gold_cursor:
        del cursors["gold_changes"]
    return value.seal_branch(
        state,
        windows_idle=True,
        cursors=cursors,
        pending_samples=[],
        noncombat=[{"sequence": 345}, {"sequence": 346}],
    )


def test_closed_potion_card_and_delayed_cleanup_branch_seals_without_fifo_reset():
    value = execution()
    state = branch(value)
    old_journals = deepcopy(state["replay_evidence"])
    preserved, archived = seal(value, state, gold_cursor=False)
    assert preserved == [] and [r["sequence"] for r in archived] == [345, 346]
    assert state["replay_evidence"] == old_journals
    audit = value.audit()
    assert [r["kind"] for r in audit["original_reward_inputs"]] == ["gold", "potion", "card"]
    assert audit["projection_cleanup_receipt"]["source_pet_cid"] == 8
    assert audit["projection_cleanup_receipt"]["ending_input_sequence"] == 337
    assert audit["projection_cleanup_receipt"]["observed_removal_hook"] is False
    assert len(audit["projection_cleanup_receipt"]["source_hit_sequences"]) == 9
    assert audit["executed_reloads"] == []
    assert audit["original_gold_write_receipts"][0]["native_write"]["cursor"] == 4
    assert audit["original_gold_write_receipts"][0]["native_write"]["delta"] == 11


@pytest.mark.parametrize(
    "fault",
    [
        lambda s: s["replay_evidence"]["gold_changes"][-1].update(delta=10),
        lambda s: s["replay_evidence"]["gold_changes"][-1].update(requested=12),
        lambda s: s["replay_evidence"]["gold_changes"][-1].update(actor_ref="foreign"),
        lambda s: s["replay_evidence"]["gold_changes"][-1].update(player_ref="foreign"),
        lambda s: s["replay_evidence"]["gold_changes"][-1].update(round=5),
        lambda s: s["replay_evidence"]["gold_changes"][-1].update(cursor=3),
        lambda s: s["replay_evidence"]["gold_changes"][0].update(after=999),
        lambda s: s["replay_evidence"]["gold_changes"].append(
            deepcopy(s["replay_evidence"]["gold_changes"][-1])
        ),
    ],
)
def test_branch_gold_receipt_owns_only_one_exact_write_and_preserves_old_prefix(fault):
    with pytest.raises(ValueError):
        gold(execution(), fault=fault)


def test_v7_gold_receipt_cannot_silently_skip_a_later_native_write_at_seal():
    value = execution()
    state = branch(value)
    state["replay_evidence"]["gold_changes"].append(
        deepcopy(state["replay_evidence"]["gold_changes"][-1])
    )
    with pytest.raises(ValueError, match="owned source FIFO"):
        seal(value, state, gold_cursor=False)


@pytest.mark.parametrize(
    "fault",
    [
        lambda s: s["autospire"]["potions"].clear(),
        lambda s: s["autospire"]["potions"][0].update(index=1),
        lambda s: s["autospire"]["potions"][0].update(kind="POTION.WEAK_POTION"),
        lambda s: s["autospire"]["potions"].append(deepcopy(s["autospire"]["potions"][0])),
        lambda s: s["replay_evidence"]["potion_uses"].append({"unknown": True}),
        lambda s: s["player"].update(hp=51),
        lambda s: s["player"].update(gold=56),
        lambda s: s["autospire"]["relics"][0].update(counter=99),
    ],
)
def test_potion_must_be_one_actual_owned_slot_append_without_other_effects(fault):
    with pytest.raises(ValueError):
        potion(execution(), fault=fault)


@pytest.mark.parametrize(
    "fault",
    [
        lambda s: s["autospire"]["cards"].pop(),
        lambda s: s["autospire"]["cards"][-1].update(ref="foreign"),
        lambda s: s["autospire"]["cards"][-1].update(upgrade=1),
        lambda s: s["autospire"]["cards"].reverse(),
        lambda s: s["autospire"]["cards"][0].update(enchantment={"kind": "unknown"}),
        lambda s: s["replay_evidence"]["selections"].append([]),
        lambda s: s["autospire"]["pets"].append({"ref": "foreign"}),
        lambda s: s["autospire"]["relics"][0].update(status="unknown"),
    ],
)
def test_card_append_and_reward_cleanup_require_the_exact_actual_selected_instance(fault):
    with pytest.raises(ValueError):
        branch(execution(), card_fault=fault)


@pytest.mark.parametrize(
    "fault",
    [
        lambda s: s["autospire"]["effects"][0].update(amount=2),
        lambda s: s["autospire"]["effects"][0].update(owner="foreign"),
        lambda s: s["autospire"]["pets"].append(deepcopy(s["autospire"]["pets"][0])),
        lambda s: s["replay_evidence"]["creature_events"][0].update(power_ref="foreign"),
        lambda s: s["replay_evidence"]["creature_events"][4].update(actor_ref="foreign"),
    ],
)
def test_delayed_power_cleanup_requires_single_pet_and_independent_hit_binding(fault):
    # Source/native match is taken from the actual after-ending journal.
    with pytest.raises(ValueError):
        execution(before_fault=fault)


def test_unconsumed_card_selection_or_added_seal_history_cannot_restore():
    value = execution()
    state, _, _ = card_prompt(value)
    for s in range(341, 350):
        value.completed_source(s)
    with pytest.raises(ValueError, match="selection still pending"):
        seal(value, state)
    value = execution()
    state = branch(value)
    state["replay_evidence"]["creature_events"].append({"unknown": True})
    with pytest.raises(ValueError, match="unsupported journal"):
        seal(value, state)


@pytest.mark.parametrize(
    "sequence,change",
    [
        (344, {"id": "WEAK_POTION"}),
        (346, {"c": 61}),
        (348, {"cards": []}),
        (345, {"decision_id": 999}),
        (347, {"decision_id": 999}),
        (347, {"decision_id": True}),
        (346, {"up": 1}),
        (346, {"up": False}),
        (349, {"post_combat": False}),
        (349, {"n": -2}),
        (349, {"amount": 1}),
        (349, {"tgt": "player"}),
        (349, {"tgt_cid": 999}),
    ],
)
def test_changed_callback_source_cannot_hide_behind_saved_deck(sequence, change):
    rows = [json.loads(x) for x in RAW.splitlines()]
    rows[sequence].update(change)
    raw = b"".join((json.dumps(r) + "\n").encode() for r in rows)
    plan = replace(
        PLAN,
        source_sha256=hashlib.sha256(raw).hexdigest(),
        source_rows_json=tuple(json.dumps(r, sort_keys=True, separators=(",", ":")) for r in rows),
    )
    if sequence == 349 and change in ({"tgt_cid": 999}, {"n": -2}, {"tgt": "player"}):
        # These are valid generic callback shapes. Actual amount and target
        # identity must be checked against native evidence, not fixed constants.
        value = RewardCheckpointExecution(plan, raw, build_sha256=BUILD)
        before, entry, actual = ending_frames()
        with pytest.raises(ValueError):
            prove_combat_retirement(
                value.plan, before, entry, {**actual, "source_sequence": actual["sequence"]}
            )
    else:
        with pytest.raises(ValueError):
            RewardCheckpointExecution(plan, raw, build_sha256=BUILD)
