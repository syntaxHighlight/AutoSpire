"""Validate recovery modes, execution evidence and shared reload budgets."""

import re


def validate_recovery(row):
    key = row["run_hash"]
    checkpoint_enabled = row.get("recovery_session", False)
    checkpoint_limit = row.get("checkpoint_reload_limit")
    generic = checkpoint_limit is not None
    if type(checkpoint_enabled) is not bool or (checkpoint_enabled and not generic):
        raise ValueError(f"Invalid checkpoint recovery mode: {key}")
    if generic and (type(checkpoint_limit) is not int or checkpoint_limit < 1):
        raise ValueError(f"Invalid checkpoint reload limit: {key}")
    combat_fingerprint = row.get("checkpoint_execution_fingerprint")
    if combat_fingerprint is not None and (
        type(combat_fingerprint) is not dict
        or set(combat_fingerprint) != {"execution", "checkpoint", "plan", "opening_rng", "client"}
        or any(
            type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None
            for value in combat_fingerprint.values()
        )
    ):
        raise ValueError(f"Invalid combat checkpoint fingerprints: {key}")
    combat_audit = row.get("checkpoint_execution") or {}
    combat_loads = combat_audit.get("executed_reloads", [])
    strategy = row.get("recovery_strategy") or {}
    selected_combat = (
        checkpoint_enabled
        and strategy.get("selected") == "legacy_combat_checkpoint"
        and strategy.get("samples_spliced") is False
        and any(
            attempt.get("strategy") == "legacy_combat_checkpoint"
            and attempt.get("samples") == row.get("samples")
            and attempt.get("completed_combats") == row.get("completed_combats")
            for attempt in strategy.get("attempts", [])
        )
    )
    if (
        type(combat_loads) is not list
        or (
            combat_loads
            and (
                not combat_fingerprint
                or not (row.get("checkpoint_recovery") is True or selected_combat)
            )
        )
        or (generic and len(combat_loads) > checkpoint_limit)
    ):
        raise ValueError(f"Invalid combat checkpoint reload count: {key}")
    reward_enabled = row.get("reward_checkpoint_recovery", False)
    reward_fingerprint = row.get("reward_checkpoint_execution_fingerprint")
    if type(reward_enabled) is not bool:
        raise ValueError(f"Invalid reward checkpoint mode: {key}")
    reward_limit = row.get("reward_checkpoint_reload_limit", 1)
    extensible_chain = (
        type(reward_fingerprint) is dict
        and {"chain", "session", "cleanup"} <= reward_fingerprint.keys()
    )
    if (
        type(reward_limit) is not int
        or reward_limit < 1
        or (not generic and not extensible_chain and reward_limit not in (1, 2))
    ):
        raise ValueError(f"Invalid reward checkpoint reload limit: {key}")
    if reward_fingerprint is not None:
        if (
            type(reward_fingerprint) is not dict
            or set(reward_fingerprint)
            not in (
                {"execution", "validator", "plan", "client"},
                {"execution", "validator", "plan", "client", "remap_candidates"},
                {"execution", "validator", "plan", "client", "remap_candidates", "chain"},
                {
                    "execution",
                    "validator",
                    "plan",
                    "client",
                    "remap_candidates",
                    "chain",
                    "session",
                    "cleanup",
                },
                {
                    "execution",
                    "validator",
                    "plan",
                    "client",
                    "remap_candidates",
                    "chain",
                    "session",
                    "cleanup",
                    "saved_properties",
                },
            )
            or any(
                type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None
                for value in reward_fingerprint.values()
            )
        ):
            raise ValueError(f"Invalid reward checkpoint fingerprints: {key}")
    elif reward_enabled:
        raise ValueError(f"Missing reward checkpoint fingerprints: {key}")
    reward_audit = row.get("reward_checkpoint_execution") or {}
    steps = reward_audit.get("steps", [])
    if type(steps) is not list or any(type(step) is not dict for step in steps):
        raise ValueError(f"Invalid reward checkpoint steps: {key}")
    reloads = reward_audit.get("executed_reloads", [])
    if (
        type(reloads) is not list
        or len(reloads) > (checkpoint_limit if generic else reward_limit)
        or (reloads and not reward_enabled)
    ):
        raise ValueError(f"Invalid reward checkpoint reload count: {key}")
    if (reward_limit > 1 or len(steps) > 1) and (
        (not generic and not extensible_chain and reward_limit != 2)
        or not reward_enabled
        or not reward_fingerprint
        or "chain" not in reward_fingerprint
    ):
        raise ValueError(f"Missing reward checkpoint chain mode or fingerprint: {key}")
    saved_audits = [(step.get("saved") or {}) for step in [reward_audit, *steps]]
    if any(
        (saved.get("source_lineage") or {}).get("mode") == "saved_epoch_rebind"
        for saved in saved_audits
    ) and (
        not reward_enabled or not reward_fingerprint or "remap_candidates" not in reward_fingerprint
    ):
        raise ValueError(f"Missing reward checkpoint remap candidate fingerprint: {key}")
    in_process_enabled = row.get("in_process_checkpoint_recovery", False)
    in_process_fingerprint = row.get("in_process_checkpoint_execution_fingerprint")
    if type(in_process_enabled) is not bool or (
        in_process_enabled and not reward_enabled and not generic
    ):
        raise ValueError(f"Invalid in-process checkpoint mode: {key}")
    if in_process_fingerprint is not None:
        if (
            type(in_process_fingerprint) is not dict
            or set(in_process_fingerprint)
            not in (
                {"execution", "client"},
                {"execution", "client", "session", "cleanup"},
                {"execution", "client", "session", "cleanup", "saved_properties"},
            )
            or any(
                type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None
                for value in in_process_fingerprint.values()
            )
        ):
            raise ValueError(f"Invalid in-process checkpoint fingerprints: {key}")
    elif in_process_enabled:
        raise ValueError(f"Missing in-process checkpoint fingerprints: {key}")
    external_enabled = row.get("external_combat_checkpoint_recovery", False)
    external_fingerprint = row.get("external_combat_checkpoint_execution_fingerprint")
    if type(external_enabled) is not bool or (
        external_enabled
        and not generic
        and (not reward_enabled or reward_limit != 2 or in_process_enabled)
    ):
        raise ValueError(f"Invalid external combat checkpoint mode: {key}")
    if external_fingerprint is not None:
        if (
            type(external_fingerprint) is not dict
            or set(external_fingerprint)
            not in (
                {"execution", "client"},
                {"execution", "client", "session", "cleanup"},
                {"execution", "client", "session", "cleanup", "saved_properties"},
            )
            or any(
                type(value) is not str or re.fullmatch(r"[0-9a-f]{64}", value) is None
                for value in external_fingerprint.values()
            )
        ):
            raise ValueError(f"Invalid external combat checkpoint fingerprints: {key}")
    elif external_enabled:
        raise ValueError(f"Missing external combat checkpoint fingerprints: {key}")
    external_audit = row.get("external_combat_checkpoint_execution") or {}
    external_loads = external_audit.get("executed_reloads", [])
    if (
        type(external_loads) is not list
        or len(external_loads) > (checkpoint_limit if generic else 1)
        or external_loads
        and not external_enabled
    ):
        raise ValueError(f"Invalid external combat checkpoint reload count: {key}")
    if generic:
        for enabled, fingerprint in (
            (reward_enabled, reward_fingerprint),
            (in_process_enabled, in_process_fingerprint),
            (external_enabled, external_fingerprint),
        ):
            if enabled and not {"session", "cleanup"} <= set(fingerprint or {}):
                raise ValueError(f"Missing checkpoint session or cleanup fingerprint: {key}")
        in_process_loads = (row.get("in_process_checkpoint_execution") or {}).get(
            "executed_reloads", []
        )
        strategy = row.get("recovery_strategy") or {}
        selected_in_process = (
            checkpoint_enabled
            and strategy.get("selected") == "legacy_in_process"
            and strategy.get("samples_spliced") is False
            and any(
                attempt.get("strategy") == "legacy_in_process"
                and attempt.get("samples") == row.get("samples")
                and attempt.get("completed_combats") == row.get("completed_combats")
                for attempt in strategy.get("attempts", [])
            )
        )
        if (
            type(in_process_loads) is not list
            or (in_process_loads and not (in_process_enabled or selected_in_process))
            or len(reloads) + len(external_loads) + len(in_process_loads) + len(combat_loads)
            > checkpoint_limit
        ):
            raise ValueError(f"Exceeded shared checkpoint reload limit: {key}")
