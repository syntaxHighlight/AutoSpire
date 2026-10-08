"""Choose a validated replay execution and coordinate reconstructed restarts."""

import functools

import autospire.replay.evidence.deck_identity as deck_identity_adapter
import autospire.replay.recovery.reward_checkpoint_chain as reward_checkpoint_chain_adapter

from . import combat_recovery, recovery_selection, restart_planning, reward_recovery
from . import segment as segment_execution
from .segment_start import NewRun


def convert(
    logs,
    engine,
    *,
    unlock_profile="all",
    include_noncombat=False,
    checkpoint_raw=None,
    reward_checkpoint_raw=None,
    reward_checkpoint_allow_unknown_environment=False,
    reward_checkpoint_listed_build=None,
    in_process_checkpoint_recovery=False,
    reward_checkpoint_reload_limit=1,
    external_combat_checkpoint_recovery=False,
    recovery_session=False,
    checkpoint_reload_limit=8,
    recovery_baseline_sink=None,
):
    if unlock_profile not in {
        "all",
        "ironclad3_locked",
        "ironclad6_locked",
        "regent3_locked",
        "regent6_locked",
    }:
        raise ValueError("Unsupported unlock profile")
    segment = (
        segment_execution._convert_segment
        if unlock_profile == "all"
        else functools.partial(segment_execution._convert_segment, unlock_profile=unlock_profile)
    )
    if include_noncombat:
        segment = functools.partial(segment, include_noncombat=True)
    # Eligibility is a whole-source decision, before retaining any prefix.
    console = next((e for e in logs if e.get("t") == "console"), None)
    first = logs[0] if logs else {}
    initial_resume = next((e for e in logs[1:] if e.get("t") not in {"deck", "map"}), {})
    reason = None
    if any(row.get("t") in deck_identity_adapter.RESERVED_MARKERS for row in logs):
        reason = "excluded_internal_deck_identity_marker"
    elif console is not None:
        reason = "excluded_console_commands"
    elif first.get("floor", 0) > 0 or initial_resume.get("t") == "resume":
        reason = "excluded_missing_run_start"
    if reason:
        return {
            "success": False,
            "error": reason,
            "excluded": True,
            "samples": 0,
            "completed_combats": 0,
            "actions": [],
            "last_sequence": (console if console is not None else first).get("s", -1),
        }, []
    reward_checkpoint_chain_adapter.validate_reload_limit(reward_checkpoint_reload_limit)
    if reward_checkpoint_reload_limit != 1 and (
        reward_checkpoint_raw is None or in_process_checkpoint_recovery
    ):
        raise ValueError("Two reward loads require reward recovery without in-process recovery")
    if external_combat_checkpoint_recovery and (
        reward_checkpoint_raw is None or in_process_checkpoint_recovery
    ):
        raise ValueError(
            "External combat recovery requires raw-source recovery without in-process recovery"
        )
    if in_process_checkpoint_recovery and reward_checkpoint_raw is None:
        raise ValueError("In-process recovery requires reward checkpoint recovery")
    if reward_checkpoint_raw is not None:
        if checkpoint_raw is not None:
            raise ValueError("Combat and reward checkpoint recovery are mutually exclusive")
        if recovery_session:
            return recovery_selection.convert_recovery_session(
                logs,
                engine,
                ordinary_executor=convert,
                unlock_profile=unlock_profile,
                include_noncombat=include_noncombat,
                reward_checkpoint_raw=reward_checkpoint_raw,
                reward_checkpoint_allow_unknown_environment=reward_checkpoint_allow_unknown_environment,
                reward_checkpoint_listed_build=reward_checkpoint_listed_build,
                reward_checkpoint_reload_limit=reward_checkpoint_reload_limit,
                checkpoint_reload_limit=checkpoint_reload_limit,
                recovery_baseline_sink=recovery_baseline_sink,
            )
        return reward_recovery.convert_reward_checkpoint_replay(
            reward_checkpoint_raw,
            logs,
            engine,
            ordinary_executor=convert,
            unlock_profile=unlock_profile,
            include_noncombat=include_noncombat,
            allow_unknown_environment=reward_checkpoint_allow_unknown_environment,
            listed_build=reward_checkpoint_listed_build,
            in_process_checkpoint_recovery=in_process_checkpoint_recovery,
            reward_checkpoint_reload_limit=reward_checkpoint_reload_limit,
            external_combat_checkpoint_recovery=external_combat_checkpoint_recovery,
            recovery_session=recovery_session,
            checkpoint_reload_limit=checkpoint_reload_limit,
        )
    if checkpoint_raw is not None:
        return combat_recovery.convert_checkpoint_replay(
            checkpoint_raw,
            logs,
            engine,
            unlock_profile=unlock_profile,
            include_noncombat=include_noncombat,
        )
    planning_error = None
    try:
        branches, canonical, identity_plans, identity_plan = restart_planning._replay_restart_plan(
            logs
        )
    except restart_planning.RestartPlanError as error:
        branches, canonical = error.branches, error.canonical
        identity_plans, identity_plan = error.identity_plans, error.identity_plan
        planning_error = str(error)
    except (ValueError, KeyError, TypeError) as error:
        result, samples = segment(logs, engine)
        result["restart_error"] = str(error)
        return result, samples
    validated = []
    for (prefix, metadata), identity in zip(branches, identity_plans, strict=True):
        result, samples = segment(
            prefix, engine, **({"start": NewRun(identity)} if identity.schedule else {})
        )
        if (
            result.get("error") != metadata.get("expected_stop", "not terminal")
            or result.get("last_sequence") != metadata["exit_sequence"]
        ):
            result["restart_error"] = "abandoned attempt failed validation"
            return result, samples
        validated.append(
            {
                **metadata,
                "validated_prefix_actions": len(result["actions"]),
                "abandoned_actions": sum(
                    action["sequence"] >= metadata["discard_from_sequence"]
                    for action in result["actions"]
                ),
            }
        )
    result, samples = segment(
        canonical,
        engine,
        **({"start": NewRun(identity_plan)} if identity_plan.schedule else {}),
    )
    if planning_error:
        result["restart_error"] = planning_error
    if validated:
        result["restarts"] = validated
        for sample in samples:
            previous = [
                r["resume_sequence"] for r in validated if r["resume_sequence"] < sample["sequence"]
            ]
            if previous:
                sample["replay_resume_sequence"] = max(previous)
    return result, samples
