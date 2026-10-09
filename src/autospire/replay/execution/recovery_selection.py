"""Select reconstruction or one chronological native recovery execution."""

import autospire.replay.recovery.recovery_session as recovery_session_adapter
from autospire.replay.recovery.acceptance import bind_recording_completion, execution_complete
from autospire.replay.recovery.input_search import SearchBudget, run_search

from . import reconstruction, recovery_source, reward_recovery


def convert_recovery_session(
    logs,
    engine,
    *,
    unlock_profile,
    include_noncombat,
    recovery_raw,
    allow_unknown_environment,
    listed_build,
    reload_limit,
    recovery_baseline_sink,
    search_budget=None,
):
    if search_budget is None:
        search_budget = SearchBudget()
    first = logs[0] if logs else {}
    try:
        recovery_source.validate_recovery_source(
            recovery_raw,
            logs,
            allow_unknown_environment=allow_unknown_environment,
            listed_build=listed_build,
        )
    except (ValueError, KeyError, TypeError) as exc:
        return {
            "success": False,
            "error": str(exc),
            "samples": 0,
            "completed_combats": 0,
            "actions": [],
            "last_sequence": -1,
        }, []
    ordinary = run_search(
        lambda: reconstruction.reconstruct(
            logs, engine, unlock_profile=unlock_profile, include_noncombat=include_noncombat
        ),
        search_budget,
        "reconstruction",
        ascension=first["ascension"],
    )
    ordinary = bind_recording_completion(ordinary, logs)
    baseline = recovery_session_adapter.select_execution(ordinary, None, ascension=first["ascension"])
    native = None
    if not execution_complete(ordinary[0]) and any(
        row.get("t") == "resume" or row.get("t") == "remap" and row.get("in_process") is True
        for row in logs
    ):
        if recovery_baseline_sink is not None:
            recovery_baseline_sink(baseline)
        native = run_search(
            lambda: reward_recovery.convert_reward_checkpoint_replay(
                recovery_raw,
                logs,
                engine,
                unlock_profile=unlock_profile,
                include_noncombat=include_noncombat,
                allow_unknown_environment=allow_unknown_environment,
                listed_build=listed_build,
                reload_limit=reload_limit,
            ),
            search_budget,
            "native_checkpoint",
            ascension=first["ascension"],
        )
        native = bind_recording_completion(native, logs)
    return recovery_session_adapter.select_execution(ordinary, native, ascension=first["ascension"])
