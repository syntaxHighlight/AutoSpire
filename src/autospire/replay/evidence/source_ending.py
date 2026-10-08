"""Recorded ending dialogue and terminal-source grammar."""


def architect_ending_dialogues(logs):
    """Recognize only a linear cosmetic ending followed by native run cleanup.

    The pinned Architect selects dialogue length from account wins, absent from
    journals. This does not reconstruct that account state or accept gameplay
    effects/branches between dialogue and victory. Native WinRun and final state
    checks remain mandatory; RUN_MANAGER death alone is never proof of victory.
    """
    start = next(
        (
            i
            for i, e in enumerate(logs)
            if e.get("t") == "outcome" and e.get("option_id") == "THE_ARCHITECT.dialogue.0"
        ),
        None,
    )
    if start is None:
        return set()
    tail = logs[start:]
    if len(tail) < 5 or [e.get("t") for e in tail[-2:]] != ["death", "end"]:
        return set()
    death, end = tail[-2:]
    if (
        death.get("tgt") != "player"
        or death.get("killed_by") != "RUN_MANAGER"
        or death.get("removal_prevented") is not False
        or end.get("capture_status") != "complete"
        or end.get("hp", 0) <= 0
    ):
        return set()
    offers = {e.get("decision_id"): e for e in logs[:start] if e.get("t") == "decision"}
    dialogues = set()
    expect_outcome = True
    proceeded = False
    for e in tail[:-2]:
        if proceeded:
            return set()
        if not expect_outcome:
            if e.get("t") != "decision":
                return set()
            offers[e.get("decision_id")] = e
        else:
            key = e.get("option_id")
            offer = offers.get(e.get("decision_id"), {})
            options = offer.get("options", [])
            if (
                e.get("t") != "outcome"
                or e.get("outcome") != "chosen"
                or e.get("decision_type") != "event"
                or e.get("option_index") != 0
                or offer.get("event_id") != "THE_ARCHITECT"
                or offer.get("decision_type") != "event"
                or len(options) != 1
                or options[0].get("option_id") != key
                or options[0].get("option_index") != 0
                or options[0].get("selectable") is not True
            ):
                return set()
            if key == "PROCEED":
                proceeded = True
            elif key == f"THE_ARCHITECT.dialogue.{len(dialogues)}" and len(dialogues) < 3:
                dialogues.add(e["s"])
            else:
                return set()
        expect_outcome = not expect_outcome
    return dialogues if proceeded else set()


def architect_direct_proceed(logs):
    """Bind a recorded final PROCEED to its sole Architect offer and cleanup."""
    if len(logs) < 4:
        return set()
    offer, outcome, death, end = logs[-4:]
    options = offer.get("options", [])
    if (
        offer.get("t") != "decision"
        or offer.get("event_id") != "THE_ARCHITECT"
        or offer.get("decision_type") != "event"
        or len(options) != 1
        or options[0].get("option_id") != "PROCEED"
        or options[0].get("option_index") != 0
        or options[0].get("selectable") is not True
        or outcome.get("t") != "outcome"
        or outcome.get("decision_type") != "event"
        or outcome.get("outcome") != "chosen"
        or outcome.get("option_id") != "PROCEED"
        or outcome.get("option_index") != 0
        or outcome.get("decision_id") is None
        or outcome["decision_id"] != offer.get("decision_id")
        or any(
            type(outcome.get(k)) is not int
            or outcome[k] != offer.get(k)
            or outcome[k] != death.get(k)
            for k in ("act", "floor")
        )
        or death.get("t") != "death"
        or death.get("tgt") != "player"
        or death.get("killed_by") != "RUN_MANAGER"
        or death.get("removal_prevented") is not False
        or end.get("t") != "end"
        or end.get("capture_status") != "complete"
        or type(end.get("hp")) is not int
        or end["hp"] <= 0
    ):
        return set()
    return {outcome["s"]}
