"""Select a complete validated reconstruction or native recovery execution."""

import autospire.replay.recovery.recovery_session as recovery_session_adapter

from . import combat_recovery, recovery_source, reward_recovery


def convert_recovery_session(
    logs,
    engine,
    *,
    ordinary_executor,
    unlock_profile,
    include_noncombat,
    reward_checkpoint_raw,
    reward_checkpoint_allow_unknown_environment,
    reward_checkpoint_listed_build,
    reward_checkpoint_reload_limit,
    checkpoint_reload_limit,
    recovery_baseline_sink,
):
    first = logs[0] if logs else {}
    try:
        recovery_source.validate_recovery_source(
            reward_checkpoint_raw,
            logs,
            allow_unknown_environment=reward_checkpoint_allow_unknown_environment,
            listed_build=reward_checkpoint_listed_build,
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
    # Reconstruction already validates room restarts, including
    # noncombat and in-process ones. Native restoration supplements
    # that executor; enabling it must not replace its proven prefix.
    ordinary = ordinary_executor(
        logs, engine, unlock_profile=unlock_profile, include_noncombat=include_noncombat
    )
    ordinary = recovery_session_adapter.bind_recording_completion(ordinary, logs)
    if recovery_baseline_sink is not None:
        recovery_baseline_sink(
            recovery_session_adapter.select_execution(ordinary, None, ascension=first["ascension"])
        )
    # The earlier native in-process adapter is a separate verified
    # executor too. Its raw remap grammar must not disappear when
    # enabling chronological external recovery.
    if (
        not ordinary[0].get("success")
        and checkpoint_reload_limit >= 2
        and any(row.get("t") == "resume" for row in logs)
        and any(row.get("t") == "remap" and row.get("in_process") is True for row in logs)
    ):
        legacy = reward_recovery.convert_reward_checkpoint_replay(
            reward_checkpoint_raw,
            logs,
            engine,
            ordinary_executor=ordinary_executor,
            unlock_profile=unlock_profile,
            include_noncombat=include_noncombat,
            allow_unknown_environment=reward_checkpoint_allow_unknown_environment,
            listed_build=reward_checkpoint_listed_build,
            in_process_checkpoint_recovery=True,
        )
        legacy = recovery_session_adapter.bind_recording_completion(legacy, logs)
        ordinary = recovery_session_adapter.select_execution(
            ordinary,
            legacy,
            ascension=first["ascension"],
            candidate_strategy="legacy_in_process",
        )
        if recovery_baseline_sink is not None:
            recovery_baseline_sink(ordinary)
    # Interrupted enemy turns have an existing executor that proves
    # the recorded callback prefix and its unrecorded native suffix
    # before restoring an owned entry save. Let its plan grammar
    # decide eligibility instead of forcing an idle full-turn ledger
    # onto a recording that ended during the operation.
    external_resumes = sum(row.get("t") == "resume" for row in logs)
    if not ordinary[0].get("success") and 0 < external_resumes <= checkpoint_reload_limit:
        combat = combat_recovery.convert_checkpoint_replay(
            reward_checkpoint_raw,
            logs,
            engine,
            unlock_profile=unlock_profile,
            include_noncombat=include_noncombat,
        )
        combat = recovery_session_adapter.bind_recording_completion(combat, logs)
        ordinary = recovery_session_adapter.select_execution(
            ordinary,
            combat,
            ascension=first["ascension"],
            candidate_strategy="legacy_combat_checkpoint",
        )
        if recovery_baseline_sink is not None:
            recovery_baseline_sink(ordinary)
    native = None
    if not ordinary[0].get("success") and any(
        row.get("t") == "resume" or row.get("t") == "remap" and row.get("in_process") is True
        for row in logs
    ):
        native = reward_recovery.convert_reward_checkpoint_replay(
            reward_checkpoint_raw,
            logs,
            engine,
            ordinary_executor=ordinary_executor,
            unlock_profile=unlock_profile,
            include_noncombat=include_noncombat,
            allow_unknown_environment=reward_checkpoint_allow_unknown_environment,
            listed_build=reward_checkpoint_listed_build,
            reward_checkpoint_reload_limit=reward_checkpoint_reload_limit,
            external_combat_checkpoint_recovery=True,
            recovery_session=True,
            checkpoint_reload_limit=checkpoint_reload_limit,
        )
        native = recovery_session_adapter.bind_recording_completion(native, logs)
    return recovery_session_adapter.select_execution(ordinary, native, ascension=first["ascension"])
