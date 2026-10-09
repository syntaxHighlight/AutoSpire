"""Summarize already accepted conversion rows without deciding admission."""

import collections


def stop_category(row):
    if row.get("success"):
        return "complete"
    if row.get("recording_complete"):
        return "complete_recording_exit"
    error = row.get("error", "")
    if error.startswith("excluded_"):
        return "excluded"
    if error in {
        "unsupported_version",
        "declared_gameplay_mod",
        "multiplayer",
        "unsupported_run_modifiers",
        "unsupported_recorder_version",
        "unsupported_character",
        "unsupported_game_mode",
        "unknown_run_modifiers",
        "invalid_mod_metadata",
        "unknown_environment",
    }:
        return "unsupported_environment"
    if "crystal sphere" in error:
        return "unsupported_crystal_sphere"
    if error in {"not terminal", "missing terminal"} and row.get("restart_error"):
        return "restart_validation_failure"
    if error in {"not terminal", "missing terminal", "incomplete_capture",
                 "incomplete combat recording exit"}:
        return "nonterminal_recording"
    if error == "unsupported reload/gap":
        return "unsupported_reload"
    if error.startswith(("worker_", "engine")):
        return "execution_error"
    return "state_or_adapter_mismatch"


def summarize(rows, records, decisions, noncombat_total, noncombat_partial):
    return {
        "counts": {
            "input_runs": len(rows),
            "usable_runs": sum(r["samples"] > 0 for r in rows),
            "completed_combats": sum(r["completed_combats"] for r in rows),
            "samples": sum(r["samples"] for r in rows),
            "noncombat_samples": noncombat_total,
            "noncombat_samples_from_partial_runs": noncombat_partial,
            "full_runs": sum(bool(r.get("success")) for r in rows),
            "complete_recording_runs": sum(
                bool(r.get("success") or r.get("recording_complete")) for r in rows
            ),
            "complete_exit_runs": sum(
                bool(r.get("recording_complete") and not r.get("success")) for r in rows
            ),
            "full_victory_runs": sum(bool(r.get("success") and r.get("victory")) for r in rows),
            "full_death_runs": sum(
                bool(r.get("success") and r.get("victory") is False) for r in rows
            ),
            "configured_full_runs": sum(
                bool(r.get("success") and r["replay_profile"]["origin"] == "inferred") for r in rows
            ),
        },
        "categories": dict(collections.Counter(r["category"] for r in records)),
        "samples_by_decision": dict(decisions),
        "stop_reasons": dict(collections.Counter(r.get("error", "complete") for r in rows)),
        "runs": records,
    }
