"""Reconstruct an admitted source from its recorded restart branches.

This executor owns ordinary reconstruction only. Recovery may use it as a
baseline or fallback, but it never selects or invokes a recovery strategy.
"""

import functools

from . import restart_planning
from . import segment as segment_execution
from .segment_start import NewRun


def reconstruct(logs, engine, *, unlock_profile="all", include_noncombat=False):
    segment = (
        segment_execution._convert_segment
        if unlock_profile == "all"
        else functools.partial(segment_execution._convert_segment, unlock_profile=unlock_profile)
    )
    if include_noncombat:
        segment = functools.partial(segment, include_noncombat=True)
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
            break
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
    else:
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
