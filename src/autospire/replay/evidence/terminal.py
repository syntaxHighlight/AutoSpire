"""Identify recorded deaths inside pinned native turn-end hand effects."""

HAND_DAMAGE = frozenset({"TOXIC", "INFECTION", "BECKON", "WITHER"})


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


def terminal_hand_damage(events, index, hand, *, hp, block):
    """Recognize a complete fatal suffix against the unsubmitted native hand.

    These four pinned card classes damage their owner in OnTurnEndInHand.
    This only identifies the omitted command; callers must execute end_turn,
    validate the preceding state/history, compare each actual native HP write
    using ``validate_terminal_hp_changes``, and retain all final-state checks.
    Nominal card damage is not proof of actual damage: native modifiers and HP
    clamping are checked against DamageResult after executing the command.
    """
    first = events[index]
    if first.get("t") not in {"hit", "block"} or hp <= 0:
        return None
    location = (first.get("act"), first.get("floor"))
    if any(type(value) is not int for value in location):
        return None
    candidates = [card for card in hand if card.get("kind", "").removeprefix("CARD.") in HAND_DAMAGE]
    hits = []
    died = False
    broken = False
    remaining_hp, remaining_block = hp, block
    for event in events[index:]:
        kind = event.get("t")
        if kind == "end":
            if (not died or not hits or broken or event.get("terminal_reason") != "death"
                    or event.get("is_game_over") is not True or event.get("hp") != 0
                    or event.get("capture_status") != "complete"):
                return None
            return {"hit_sequences": [item["s"] for item in hits],
                    "cards": [item["card"] for item in hits],
                    "damage": [item["dmg"] for item in hits], "hp_before": hp,
                    "hits": [{key: item.get(key, False if key == "full_block" else 0)
                              for key in ("card", "dmg", "blocked", "overkill", "killed",
                                          "full_block", "replay_block_broken", "dmg_type")}
                             | {"native_card_ref": item["native_card_ref"],
                                "native_card_upgrade": item["native_card_upgrade"]}
                             for item in hits],
                    "act": location[0], "floor": location[1],
                    "end_sequence": event["s"]}
        if (event.get("act"), event.get("floor")) != location:
            return None
        if kind == "block":
            if (died or broken or remaining_block <= 0 or event.get("src") != "player"
                    or event.get("reason") != "broken" or event.get("left") != 0):
                return None
            broken = True
        elif kind == "hit":
            if died or len(hits) >= len(candidates):
                return None
            card = candidates[len(hits)]
            card_kind = card["kind"].removeprefix("CARD.")
            types = {"unpowered", "move"} | ({"unblockable"} if card_kind == "BECKON" else set())
            if (event.get("src") != "player" or event.get("dst") != "player"
                    or event.get("card") != card_kind or set(event.get("dmg_type", [])) != types):
                return None
            damage, absorbed, overkill = event.get("dmg"), event.get("blocked"), event.get("overkill", 0)
            if (any(type(value) is not int or value < 0 for value in (damage, absorbed, overkill))
                    or damage > remaining_hp or absorbed > remaining_block
                    or (card_kind == "BECKON" and absorbed != 0)
                    or (overkill > 0 and damage < remaining_hp)):
                return None
            if (event.get("killed") is not (damage == remaining_hp)
                    or broken != (remaining_block > 0 and absorbed == remaining_block)):
                return None
            remaining_hp -= damage
            remaining_block -= absorbed
            hits.append({**event, "replay_block_broken": broken,
                         "native_card_ref": card.get("ref"),
                         "native_card_upgrade": card.get("upgrade", 0)})
            broken = False
        elif kind == "death":
            if not hits or remaining_hp != 0 or event.get("removal_prevented") is not False:
                return None
            if event.get("killed_by") != hits[-1]["card"]:
                return None
            if event.get("tgt") == "player" and not died:
                died = True
            elif not (died and event.get("tgt") == "OSTY"):
                return None
        elif kind == "power_lost":
            if not died or event.get("dead") is not True:
                return None
        else:
            return None
    return None


def validate_terminal_hp_changes(before, after, proof, *, player_kind):
    """Final HP zero cannot substitute for matching every recorded damage hit."""
    if any(evidence.get("player_hp_history_version") != 1 for evidence in (before, after)):
        raise ValueError("missing native terminal HP history")
    old, new = before.get("player_hp_changes"), after.get("player_hp_changes")
    if not isinstance(old, list) or not isinstance(new, list) or new[:len(old)] != old:
        raise ValueError("native terminal HP history changed")
    added = new[len(old):]
    # A fully blocked hit does not write HP; its DamageResult is checked by
    # validate_terminal_damage. Every nonzero source loss has its own write.
    damage = [value for value in proof["damage"] if value > 0]
    if len(added) != len(damage):
        raise ValueError("native terminal HP write count mismatch")
    hp = proof["hp_before"]
    player_ref = None
    for cursor, (entry, loss) in enumerate(zip(added, damage), start=len(old)):
        if (entry.get("cursor") != cursor or entry.get("before") != hp
                or entry.get("after") != hp-loss or entry.get("delta") != -loss
                or entry.get("player_kind") != player_kind or not entry.get("player_ref")
                or any(entry.get(key) != proof[key] for key in ("act", "floor"))):
            raise ValueError("native terminal HP hit mismatch")
        if player_ref is not None and entry["player_ref"] != player_ref:
            raise ValueError("native terminal HP player mismatch")
        player_ref = entry["player_ref"]
        hp -= loss
    if hp != 0:
        raise ValueError("native terminal HP not fatal")


def validate_terminal_damage(before, after, proof, *, player_kind):
    """Compare DamageResult as HP: clamping hides excess damage."""
    if any(e.get("player_damage_history_version") != 1 for e in (before, after)):
        raise ValueError("missing native terminal damage history")
    old, new = before.get("player_damage_received"), after.get("player_damage_received")
    if not isinstance(old, list) or not isinstance(new, list) or new[:len(old)] != old:
        raise ValueError("native terminal damage history changed")
    added = new[len(old):]
    if len(added) != len(proof["hits"]):
        raise ValueError("native terminal damage count mismatch")
    player_ref = None
    hp_cursor = len(before.get("player_hp_changes", []))
    for cursor, (entry, hit) in enumerate(zip(added, proof["hits"]), start=len(old)):
        hp_cursor += int(hit["dmg"] > 0)
        if (entry.get("cursor") != cursor or entry.get("player_kind") != player_kind
                or not entry.get("player_ref") or not entry.get("card_ref")
                or entry.get("card_ref") != hit["native_card_ref"]
                or entry.get("card_upgrade") != hit["native_card_upgrade"]
                or entry.get("hp_cursor") != hp_cursor
                or entry.get("card_kind") != "CARD." + hit["card"]
                or entry.get("card_owner_ref") != entry["player_ref"]
                or any(entry.get(key) != proof[key] for key in ("act", "floor"))
                or any(entry.get(native) != hit[source] for native, source in (
                    ("unblocked_damage", "dmg"), ("blocked_damage", "blocked"),
                    ("overkill_damage", "overkill"), ("was_target_killed", "killed"),
                    ("was_fully_blocked", "full_block"), ("was_block_broken", "replay_block_broken"),
                ))
                or not isinstance(entry.get("props"), str)
                or {flag.strip().lower() for flag in entry["props"].split(",")}
                != set(hit["dmg_type"])):
            raise ValueError("native terminal damage result mismatch")
        if player_ref is not None and entry["player_ref"] != player_ref:
            raise ValueError("native terminal damage player mismatch")
        player_ref = entry["player_ref"]
