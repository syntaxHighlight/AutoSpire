"""Actual epoch-two ending frames; chain startup/restore seams use fake clients."""

import gzip
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest

from autospire.game.wire import decision_response
from autospire.replay.recovery.reward_checkpoint_chain import (
    RewardCheckpointChain,
    validate_reload_limit,
)
from autospire.replay.recovery.reward_checkpoint_execution import RewardCheckpointExecution
from autospire.replay.recovery.reward_restart_plan import plan_reward_restart
from tests.replay.recovery.reward_fixture_evidence import (
    with_synthetic_blocked_auto_evidence,
    with_synthetic_resource_evidence,
)

F = Path(__file__).parents[2] / "fixtures/replay/reward-chain"
PROVENANCE = json.loads((F / "provenance.json").read_text())
FRAME_BYTES = (F / "native.json").read_bytes()
assert hashlib.sha256(FRAME_BYTES).hexdigest() == PROVENANCE["fixture_sha256"]
FRAMES = with_synthetic_blocked_auto_evidence(with_synthetic_resource_evidence(
    {k: decision_response(v) for k, v in json.loads(FRAME_BYTES).items()}
))
RAW = gzip.decompress((F.parent / "reward-branch-callbacks/source.jsonl.gz").read_bytes())
assert hashlib.sha256(RAW).hexdigest() == PROVENANCE["source_sha256"]
BUILD = PROVENANCE["native_build_sha256"]
PLANS = [
    plan_reward_restart(
        RAW, source_sha256=PROVENANCE["source_sha256"], resume_sequence=s, listed_build="v0.111.0"
    )
    for s in (352, 1679)
]


def capture(*, before_fault=None, after_fault=None):
    # Isolate the ending-input receipt from the independent ownership chain.
    # A private handoff is exercised separately below; constructor's default
    # earlier-resume guard remains active in production.
    from dataclasses import replace

    plan = replace(PLANS[1], earlier_resume_indices=())
    value = RewardCheckpointExecution(plan, RAW, build_sha256=BUILD)
    before, after = deepcopy(FRAMES["source-1664-before"]), deepcopy(FRAMES["source-1664-after"])
    value._native_epoch = 2
    value._ordinal = 28
    if before_fault:
        before_fault(before)
    if after_fault:
        after_fault(after)
    value.record_input(1664, tuple(PROVENANCE["actual_ending_input"]["tokens"]), before, after)
    return value


def test_actual_four_effect_cleanup_binds_each_source_and_native_power():
    value = capture()
    receipt = value.audit()["projection_cleanup_receipt"]
    assert receipt["source_sequence"] == 1676 and receipt["ending_input_sequence"] == 1664
    assert receipt["source_pet_cid"] == 29
    extra = receipt["completed_projection_cleanup"]
    assert [r["source_sequence"] for r in extra] == [1673, 1669, 1670, 1674]
    assert [r["native_power_cursor"] for r in extra[:3]] == [2, 1, 4]
    assert all(r["observed_removal_hook"] is False for r in extra)
    assert value._capture_input["capture_action_ordinal"] == 29


@pytest.mark.parametrize("origin", ["HOOK", "ATTACK_HIT_HOOK", "UNKNOWN", None])
def test_cleanup_death_origin_alias_still_requires_native_fatal_hit(origin):
    """Synthetic recorder stack-owner spelling on actual ending frames."""
    from dataclasses import replace

    original = replace(PLANS[1], earlier_resume_indices=())
    rows = [original.row(i) for i in range(len(original.source_rows_json))]
    next(r for r in rows if r["s"] == 1668)["killed_by"] = origin
    raw = b"\n".join(json.dumps(r).encode() for r in rows) + b"\n"
    plan = replace(
        original,
        source_rows_json=tuple(json.dumps(r, sort_keys=True, separators=(",", ":")) for r in rows),
        source_sha256=hashlib.sha256(raw).hexdigest(),
    )
    value = RewardCheckpointExecution(plan, raw, build_sha256=BUILD)
    before, after = deepcopy(FRAMES["source-1664-before"]), deepcopy(FRAMES["source-1664-after"])
    value._native_epoch, value._ordinal = 2, 28
    if origin in {"HOOK", "ATTACK_HIT_HOOK"}:
        value.record_input(1664, tuple(PROVENANCE["actual_ending_input"]["tokens"]), before, after)
        assert value.audit()["projection_cleanup_receipt"]
    else:
        with pytest.raises(ValueError, match="fatal death pairing"):
            value.record_input(
                1664, tuple(PROVENANCE["actual_ending_input"]["tokens"]), before, after
            )


@pytest.mark.parametrize(
    "fault",
    [
        lambda s: s["autospire"].update(effects=s["autospire"]["effects"][-1:]),
        lambda s: s["autospire"]["effects"].pop(1),
        lambda s: s["autospire"]["effects"].append(deepcopy(s["autospire"]["effects"][0])),
        lambda s: s["autospire"]["effects"][0].update(amount=5),
        lambda s: s["autospire"]["effects"][1].update(owner="foreign"),
        lambda s: s["autospire"]["effects"][1].update(ref="foreign"),
        lambda s: s["player"].update(block=11),
        lambda s: s["replay_evidence"].update(checkpoint_epoch=1),
    ],
)
def test_actual_cleanup_rejects_missing_extra_unbound_or_wrong_epoch(fault):
    with pytest.raises(ValueError):
        capture(before_fault=fault)


@pytest.mark.parametrize(
    "fault",
    [
        lambda s: s["autospire"]["effects"].append({"kind": "POWER.UNKNOWN"}),
        lambda s: s["replay_evidence"]["creature_events"][-1].update(was_target_killed=False),
        lambda s: s["replay_evidence"]["creature_events"][0].update(power_ref="foreign"),
        lambda s: s["replay_evidence"].update(checkpoint_epoch=3),
        lambda s: s["replay_evidence"]["checkpoint"].update(epoch=3),
        lambda s: s["replay_evidence"]["checkpoint"].update(capture_action_ordinal=28),
    ],
)
def test_actual_cleanup_rejects_changed_native_projection_and_history(fault):
    with pytest.raises(ValueError):
        capture(after_fault=fault)


@pytest.mark.parametrize("value", [True, False, None, 0, -1, 1.0, "2"])
def test_reload_budget_rejects_non_integer_or_out_of_bounds(value):
    with pytest.raises(ValueError, match="reload limit"):
        validate_reload_limit(value)


def first_ready_chain(limit=2):
    from autospire.replay.recovery.reward_checkpoint import validate_saved_reward_checkpoint
    from autospire.replay.recovery.reward_checkpoint_execution import frozen

    frame_bytes = (F / "first-ready.json").read_bytes()
    assert hashlib.sha256(frame_bytes).hexdigest() == PROVENANCE["first_ready_fixture_sha256"]
    first = with_synthetic_resource_evidence(
        {k: decision_response(v) for k, v in json.loads(frame_bytes).items()}
    )
    chain = RewardCheckpointChain(PLANS, RAW, build_sha256=BUILD, reload_limit=limit)
    previous = chain.pending
    # Explicit caller seam: original branch/seal is tested separately. This
    # unit test starts with the actual validated save and then performs the
    # real ready validator against the matching same-session captured frames.
    state = first["source-350-before-restore"]
    previous.saved = validate_saved_reward_checkpoint(
        PLANS[0],
        RAW,
        first["source-341"],
        expected_build_sha256=BUILD,
        expected_capture_action_ordinal=8,
    )
    previous.entry = {"completed_combats": 3}
    from autospire.replay.recovery.reward_branch import OriginalRewardBranch

    previous._branch = OriginalRewardBranch(
        previous._branch_source, previous.saved, retirement_proven=True
    )
    previous._branch._seal_json = frozen(state)
    previous._ordinal = 8

    class Client:
        current = state

        def restore_replay_checkpoint(self, checkpoint_id, *, expected_epoch):
            self.current = deepcopy(first["after-restore"])
            return self.current

    client = Client()
    previous.client = client
    previous.restore(client, state)
    return chain, previous, client


def test_same_session_handoff_starts_fresh_owner_at_ready_with_cumulative_offset():
    chain, previous, client = first_ready_chain()
    following = chain.advance(previous, client)
    assert following is not previous and following.saved is None and following.epoch is None
    assert following.client is client and following._native_epoch == 2
    assert following._last_source == 354 and following._ordinal == previous._ordinal == 8
    assert following.committed_combat_offset == 3
    assert following.actions == [] and following.loads == []
    for s in range(355, 1675):
        following.completed_source(s)
    rebase_prior_ready(following)
    before, after = FRAMES["source-1664-before"], FRAMES["source-1664-after"]
    following.record_input(1664, tuple(PROVENANCE["actual_ending_input"]["tokens"]), before, after)
    with pytest.raises(ValueError, match="commit count"):
        following.enter(after, pending_samples=[], completed_combats=8)
    following.enter(
        after, pending_samples=[], completed_combats=8 + following.committed_combat_offset
    )
    assert following.entry["completed_combats"] == 11
    following.completed_source(1675)
    following.completed_source(1676)
    following.seal_branch(
        FRAMES["source-1677-stop"], windows_idle=True, cursors={}, pending_samples=[], noncombat=[]
    )
    assert (
        chain.audit()["actual_inputs"]
        == previous.audit()["actual_inputs"] + following.audit()["actual_inputs"]
    )


def test_default_budget_retains_original_owner_and_does_not_create_second_step():
    chain, previous, client = first_ready_chain(limit=1)
    assert chain.advance(previous, client) is previous
    assert len(chain.steps) == 1


@pytest.mark.parametrize("fault", ["client", "ready", "cursor", "ordinal", "token", "build"])
def test_handoff_cannot_be_forged_or_skip_previous_owned_boundary(fault):
    chain, previous, client = first_ready_chain()
    if fault == "client":
        client = object()
    elif fault == "ready":
        client.current["autospire"]["revision"] = "foreign"
    elif fault == "cursor":
        previous._last_source -= 1
    elif fault == "ordinal":
        previous._ordinal += 1
    elif fault == "token":
        from dataclasses import replace

        previous._handoff = replace(previous._handoff, predecessor=object())
    elif fault == "build":
        chain.build_sha256 = "foreign"
    with pytest.raises((ValueError, AttributeError)):
        chain.advance(previous, client)
    assert len(chain.steps) == 1


def test_earlier_guard_and_next_chronological_resume_cannot_be_skipped():
    with pytest.raises(ValueError, match="earlier reward reload"):
        RewardCheckpointExecution(PLANS[1], RAW, build_sha256=BUILD)
    chain, previous, client = first_ready_chain()
    chain.plans = (PLANS[0],)
    assert chain.advance(previous, client) is previous
    assert "next chronological" in chain.audit()["blocked"]


def rebase_prior_ready(value):
    """Rebase the validated first-ready seam to the independently captured session.

    The first-ready and epoch-two fixture were captured in separate native
    sessions. Only identity/receipt fields are rebased here; this is a caller
    seam and does not claim the unit test executed two native loads.
    """
    from dataclasses import replace

    from autospire.replay.recovery.reward_checkpoint_execution import frozen

    actual = FRAMES["source-1664-after"]["replay_evidence"]
    ready = value._prior_ready
    receipt = actual["restored_checkpoint"]
    capture = ready.capture
    capture["id"] = receipt["id"]
    state = ready.state
    state["replay_evidence"].update(
        potion_use_owner_ref=actual["potion_use_owner_ref"],
        energy_player_ref=actual["energy_player_ref"],
        potion_use_run_ref=actual["potion_use_run_ref"],
        restored_checkpoint=receipt,
    )
    value._prior_ready = replace(ready, capture_json=frozen(capture), state_json=frozen(state))
    return value._prior_ready


def test_unsupported_next_owner_keeps_verified_incoming_epoch_without_load(monkeypatch):
    import autospire.replay.recovery.reward_checkpoint_chain as module

    chain, previous, client = first_ready_chain()

    def unsupported(*args, **kwargs):
        raise ValueError("unsupported original reward branch callback")

    monkeypatch.setattr(module.RewardCheckpointExecution, "__init__", unsupported)
    assert chain.advance(previous, client) is previous
    assert (
        len(chain.steps) == 1
        and chain.audit()["executed_reloads"][0]["status"] == "validated_ready"
    )
    assert "unsupported original reward" in chain.audit()["blocked"]


def second_sealed_chain():
    chain, previous, client = first_ready_chain()
    following = chain.advance(previous, client)
    rebase_prior_ready(following)
    for s in range(355, 1675):
        following.completed_source(s)
    following.record_input(
        1664,
        tuple(PROVENANCE["actual_ending_input"]["tokens"]),
        FRAMES["source-1664-before"],
        FRAMES["source-1664-after"],
    )
    following.enter(FRAMES["source-1664-after"], pending_samples=[], completed_combats=11)
    following.completed_source(1675)
    following.completed_source(1676)
    state = FRAMES["source-1677-stop"]
    following.seal_branch(state, windows_idle=True, cursors={}, pending_samples=[], noncombat=[])
    return chain, following, client, state


def test_failed_second_load_is_attempted_once_and_keeps_first_and_input_audits():
    chain, following, client, state = second_sealed_chain()
    calls = []

    def failed(*args, **kwargs):
        calls.append((args, kwargs))
        raise ValueError("native failed after teardown")

    client.restore_replay_checkpoint = failed
    with pytest.raises(ValueError, match="failed after teardown"):
        following.restore(client, state)
    with pytest.raises(ValueError, match="sealed original branch"):
        following.restore(client, state)
    assert len(calls) == 1
    assert [r["status"] for r in chain.audit()["executed_reloads"]] == [
        "validated_ready",
        "attempted",
    ]
    assert chain.audit()["actual_inputs"][-1]["source_sequence"] == 1664
    with pytest.raises(ValueError, match="successful prior owner"):
        chain.advance(following, client)


@pytest.mark.parametrize(
    "fault",
    [
        "missing",
        "foreign_type",
        "receipt",
        "epoch",
        "id",
        "ordinal",
        "generation",
        "player",
        "creature",
        "run",
        "source",
        "build",
    ],
)
def test_historical_saved_gate_requires_exact_prior_ready(fault):
    from dataclasses import replace

    from autospire.replay.recovery.reward_checkpoint import validate_saved_reward_checkpoint

    chain, previous, client = first_ready_chain()
    value = chain.advance(previous, client)
    prior = rebase_prior_ready(value)
    state = deepcopy(FRAMES["source-1664-after"])
    cap = prior.capture
    from autospire.replay.recovery.reward_checkpoint_execution import frozen
    if fault == "missing":
        prior = None
    elif fault == "foreign_type":
        prior = {}
    elif fault == "receipt":
        state["replay_evidence"]["restored_checkpoint"]["native_reload_count"] = 99
    elif fault == "epoch":
        prior_state = prior.state
        prior_state["replay_evidence"]["checkpoint_epoch"] = 1
        prior = replace(prior, state_json=frozen(prior_state))
    elif fault in {"player", "creature", "run"}:
        field = {"player": "potion_use_owner_ref", "creature": "energy_player_ref", "run": "potion_use_run_ref"}[fault]
        prior_state = prior.state
        prior_state["replay_evidence"][field] = "foreign"
        prior = replace(prior, state_json=frozen(prior_state))
    elif fault == "source":
        prior = replace(prior, raw=b"foreign")
    else:
        changes = {
            "id": {"id": state["replay_evidence"]["checkpoint"]["id"]},
            "ordinal": {"capture_action_ordinal": 29},
            "generation": {"save_generation": 999},
            "build": {"build_sha256": "0" * 64},
        }[fault]
        cap.update(changes)
        prior = replace(prior, capture_json=frozen(cap))
    with pytest.raises(ValueError):
        validate_saved_reward_checkpoint(
            PLANS[1],
            RAW,
            state,
            expected_build_sha256=BUILD,
            expected_capture_action_ordinal=29,
            prior_ready=prior,
        )


def test_failed_second_restore_preserves_225_samples_238_actions_and_counts_once():
    from autospire.replay.recovery.reward_checkpoint_chain import retain_committed_prefix

    # Model the recursive converter's three output segments. These are caller
    # projections, not synthetic game states or a claim of native execution.
    first_samples = [{"sequence": i} for i in range(43)]
    second_samples = [{"sequence": i + 355, "replay_resume_sequence": 352} for i in range(182)]
    first_actions = [{"sequence": i} for i in range(49)]
    second_actions = [{"sequence": i + 355} for i in range(189)]
    failed = {
        "success": False,
        "error": "second load failed",
        "last_sequence": 1677,
        "actions": [],
        "completed_combats": 0,
        "samples": 0,
    }
    tail = retain_committed_prefix(
        failed, [], actions=second_actions, samples=second_samples, completed_combats=8
    )
    merged = retain_committed_prefix(
        failed, tail, actions=first_actions, samples=first_samples, completed_combats=3
    )
    assert merged == first_samples + second_samples
    assert failed["actions"] == first_actions + second_actions
    assert failed["samples"] == 225 and len(failed["actions"]) == 238
    assert failed["completed_combats"] == 11 and failed["last_sequence"] == 1677
    assert failed["error"] == "second load failed"


def test_synthetic_cleanup_renames_every_creature_card_and_effect_without_special_cases():
    """Actual frame topology with synthetic names/amounts, not a native replay."""
    from dataclasses import replace

    replacements = {
        "OSTY": "OTHER_ALLY",
        "TUNNELER": "OTHER_ENEMY",
        "RATTLE": "OTHER_ATTACK",
        "CALCIFY_POWER": "OTHER_PLAYER_POWER",
        "WEAK_POWER": "OTHER_ENEMY_POWER_A",
        "VULNERABLE_POWER": "OTHER_ENEMY_POWER_B",
        "DIE_FOR_YOU_POWER": "OTHER_ALLY_POWER",
    }

    def rename(value):
        if isinstance(value, dict):
            return {k: rename(v) for k, v in value.items()}
        if isinstance(value, list):
            return [rename(v) for v in value]
        if isinstance(value, str):
            parts = value.split(".", 1)
            if len(parts) == 2 and parts[1] in replacements:
                return parts[0] + "." + replacements[parts[1]]
            return replacements.get(value, value)
        return value

    original = replace(PLANS[1], earlier_resume_indices=())
    rows = [rename(original.row(i)) for i in range(len(original.source_rows_json))]
    raw = b"\n".join(json.dumps(r).encode() for r in rows) + b"\n"
    plan = replace(
        original,
        source_rows_json=tuple(json.dumps(r, sort_keys=True, separators=(",", ":")) for r in rows),
        source_sha256=hashlib.sha256(raw).hexdigest(),
    )
    value = RewardCheckpointExecution(plan, raw, build_sha256=BUILD)
    before, after = rename(FRAMES["source-1664-before"]), rename(FRAMES["source-1664-after"])
    value._native_epoch, value._ordinal = 2, 28
    value.record_input(1664, tuple(PROVENANCE["actual_ending_input"]["tokens"]), before, after)
    receipt = value.audit()["projection_cleanup_receipt"]
    assert len(receipt["effect_retirements"]) == 4
    assert all(r["native_event_consumed"] is False for r in receipt["effect_retirements"])
    assert {r["live_power"]["kind"] for r in receipt["effect_retirements"]} == {
        "POWER.OTHER_PLAYER_POWER",
        "POWER.OTHER_ENEMY_POWER_A",
        "POWER.OTHER_ENEMY_POWER_B",
        "POWER.OTHER_ALLY_POWER",
    }
