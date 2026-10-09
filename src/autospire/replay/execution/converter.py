"""Choose a validated replay execution and coordinate reconstructed restarts."""

import autospire.replay.evidence.deck_identity as deck_identity_adapter
import autospire.replay.recovery.recovery_session as recovery_session_adapter
from autospire.replay.recovery.input_search import SearchBudget, run_search

from . import reconstruction, recovery_selection


def convert(
    logs,
    engine,
    *,
    unlock_profile="all",
    include_noncombat=False,
    recovery_raw=None,
    allow_unknown_environment=False,
    listed_build=None,
    reload_limit=8,
    recovery_baseline_sink=None,
    search_limit=32,
):
    search_budget = SearchBudget(search_limit)
    if unlock_profile not in {
        "all",
        "ironclad3_locked",
        "ironclad6_locked",
        "regent3_locked",
        "regent6_locked",
    }:
        raise ValueError("Unsupported unlock profile")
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
    recovery_session_adapter.reload_budget(reload_limit)
    if recovery_raw is not None:
        return recovery_selection.convert_recovery_session(
            logs,
            engine,
            unlock_profile=unlock_profile,
            include_noncombat=include_noncombat,
            recovery_raw=recovery_raw,
            allow_unknown_environment=allow_unknown_environment,
            listed_build=listed_build,
            reload_limit=reload_limit,
            recovery_baseline_sink=recovery_baseline_sink,
            search_budget=search_budget,
        )
    return run_search(
        lambda: reconstruction.reconstruct(
            logs, engine, unlock_profile=unlock_profile, include_noncombat=include_noncombat
        ),
        search_budget,
        "reconstruction",
        ascension=first.get("ascension", 0),
    )
