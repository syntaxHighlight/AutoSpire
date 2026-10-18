"""Identify recording teardown HP cleanup after the last gameplay input."""


def recording_exit_hp_cleanup(events, index, state, *, recorder_version):
    """Identify AbandonInternal's forced kill after the last gameplay input.

    RunManager.GuaranteeKillAllPlayers kills the live player during teardown;
    the recorder's final snapshot retains the pre-teardown HP. This is not a
    gameplay death. Only a closed, noncombat suffix with that exact HP delta
    qualifies; callers must still validate all effects and the final snapshot.
    """
    if (state.get("decision") not in {"map_select", "reward_screen"}
            or "round" in state or recorder_version not in {6, 7}):
        return False
    tail = events[index:]
    expected_types = ["hp", "end"] if recorder_version == 6 else ["hp", "death", "end"]
    if [e.get("t") for e in tail] != expected_types:
        return False
    hp, end = tail[0], tail[-1]
    current = state["player"]["hp"]
    if (type(current) is not int or current <= 0 or hp.get("dst") != "player"
            or "dst_cid" in hp or hp.get("hp") != 0 or hp.get("d") != -current
            or end.get("terminal_reason") != "left_run"
            or end.get("capture_status") != "complete" or end.get("is_game_over") is not False
            or end.get("hp") != current or end.get("max_hp") != state["player"]["max_hp"]):
        return False
    if recorder_version == 7:
        death = tail[1]
        if (death.get("tgt") != "player" or death.get("killed_by") != "RUN_MANAGER"
                or death.get("removal_prevented") is not False
                or any(death.get(k) != hp.get(k) for k in ("act", "floor"))):
            return False
    return True
