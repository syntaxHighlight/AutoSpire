"""Creature IDs follow exact hook references, never spawn or name order."""
from copy import deepcopy

import pytest

from autospire.replay.evidence.creatures import CreatureTimeline, match_creature_event


def row(kind, cursor=0, **extra):
    return {"event": kind, "cursor": cursor, "combat_ref": "combat", "player_ref": "player",
            "act": 1, "floor": 8, "actor_ref": None, "actor_is_player": None,
            "target_ref": "fat", "target_kind": "MONSTER.FAT_GREMLIN", "target_is_player": False,
            "target_is_enemy": True, **extra}


def power(cursor=0):
    return row("power", cursor, power_kind="POWER.HEIST_POWER", n=40)


def source_power(**extra):
    return {"t": "power", "s": 616, "act": 1, "floor": 8, "src": "effect",
            "tgt": "FAT_GREMLIN", "tgt_cid": 13, "id": "HEIST_POWER", "n": 40, **extra}


def spawn(ref, kind, cursor):
    return row("spawn", cursor, target_ref=ref, target_kind="MONSTER." + kind,
               hp=15, max_hp=15, stage="after_creature_added_call")


def observe(ledger, rows):
    ledger.observe({"creature_history_version": 1, "creature_combat_ref": "combat", "creature_events": rows})


def test_repeated_history_observation_copies_each_row_only_once(monkeypatch):
    import autospire.replay.evidence.creatures as creatures

    copied = []

    def copy_rows(value):
        copied.extend(value)
        return deepcopy(value)

    monkeypatch.setattr(creatures, "deepcopy", copy_rows)
    ledger = CreatureTimeline("combat", "player", 1, 8)
    rows = []
    for cursor in range(10):
        rows.append({**power(cursor), "details": {"values": [cursor]}})
        observe(ledger, rows)
        observe(ledger, rows)
    assert len(copied) == len(rows)
    rows[-1]["details"]["values"].append(999)
    assert ledger.rows[-1]["details"]["values"] == [9]
    with pytest.raises(ValueError, match="history changed"):
        observe(ledger, rows)


def test_deferred_effects_keep_source_values_and_require_complete_reconciliation():
    ledger = CreatureTimeline("combat", "player", 1, 8)
    observe(ledger, [])
    source = source_power()
    ledger.record(source)
    source["n"] = 999
    ledger.require_idle(allow_source_pending=True)
    assert ledger.bindings == {} and ledger.proofs == []
    with pytest.raises(ValueError, match="absent from native history"):
        ledger.require_idle()
    observe(ledger, [power()])
    ledger.require_idle()
    assert ledger.bindings == {13: "fat"}
    assert ledger.deferred_sequences == [616]
    assert not ledger.pending_sources


@pytest.mark.parametrize("fault", ["amount", "duplicate", "order"])
def test_deferred_effects_never_skip_contradictions_or_duplicates(fault):
    ledger = CreatureTimeline("combat", "player", 1, 8)
    observe(ledger, [])
    ledger.record(source_power())
    if fault == "duplicate":
        ledger.record(source_power(s=617))
    native = power()
    if fault == "amount":
        native["n"] += 1
    elif fault == "order":
        native["event"] = "move"
    observe(ledger, [native])
    with pytest.raises(ValueError):
        ledger.require_idle()


def test_native_ahead_effects_remain_pending_until_source_arrives():
    ledger = CreatureTimeline("combat", "player", 1, 8)
    observe(ledger, [power()])
    ledger.require_idle(allow_native_pending=True)
    assert ledger.cursor == 0 and ledger.proofs == []
    with pytest.raises(ValueError, match="unmatched native creature event"):
        ledger.require_idle()
    ledger.record(source_power())
    ledger.require_idle()
    assert len(ledger.proofs) == 1


@pytest.mark.parametrize("fault", [None, "unknown", "different_input", "same_target", "damage", "amount"])
def test_only_independent_powers_from_one_input_can_change_recording_order(fault):
    ledger = CreatureTimeline("combat", "player", 1, 8)
    ledger.bindings = {13: "fat", 14: "other"}
    first = power()
    second = {**power(1), "target_ref": "other"}
    source = source_power(tgt_cid=14)
    if fault == "unknown":
        ledger.bindings.pop(14)
    elif fault == "same_target":
        second["target_ref"] = "fat"
    elif fault == "damage":
        first["event"] = "hit"
    elif fault == "amount":
        source["n"] += 1
    if fault == "different_input":
        observe(ledger, [first])
    observe(ledger, [first, second])
    if fault:
        with pytest.raises(ValueError):
            ledger.record(source)
    else:
        ledger.record(source)
        assert ledger.cursor == 0
        with pytest.raises(ValueError, match="unmatched native"):
            ledger.require_idle()
        ledger.record(source_power(s=617))
        ledger.require_idle()
        assert [p["native_cursor"] for p in ledger.proofs] == [1, 0]
        assert ledger.reordered_sequences == [616]


def test_power_before_spawn_binds_actual_fat_not_first_added_sneaky():
    ledger = CreatureTimeline("combat", "player", 1, 8)
    observe(ledger, [power(), spawn("sneaky", "SNEAKY_GREMLIN", 1), spawn("fat", "FAT_GREMLIN", 2)])
    ledger.consume(source_power())
    ledger.require_idle()
    assert ledger.bindings == {13: "fat"}
    assert list(ledger.spawns) == ["sneaky", "fat"]
    assert "sneaky" not in ledger.bindings.values()
    assert ledger.spawns["fat"]["stage"] == "after_creature_added_call"


@pytest.mark.parametrize("change", [{"n": 41}, {"id": "OTHER"}, {"tgt": "SNEAKY_GREMLIN"},
                                  {"src": "player"}, {"floor": 9}, {"tgt_cid": True},
                                  {"t": "move"}])
def test_power_contradiction_never_changes_bindings(change):
    bindings = {12: "merc"}
    with pytest.raises(ValueError):
        match_creature_event(source_power(**change), power(), bindings)
    assert bindings == {12: "merc"}


@pytest.mark.parametrize("bindings", [{13: "other"}, {14: "fat"}, {1: "same", 2: "same"}])
def test_identity_mapping_is_injective_and_cannot_rebind(bindings):
    with pytest.raises(ValueError):
        match_creature_event(source_power(), power(), bindings)


def test_player_flag_cannot_borrow_another_creature_identity():
    native = power()
    native.update(actor_ref="foreign", actor_kind="CHARACTER.IRONCLAD", actor_is_player=True)
    with pytest.raises(ValueError, match="player creature identity"):
        match_creature_event(source_power(src="player"), native, {})


def hit(target, cursor):
    return row("hit", cursor, actor_ref="player", actor_kind="CHARACTER.NECROBINDER", actor_is_player=True,
               target_ref=target, target_kind="MONSTER.WRIGGLER", receiver_ref=target,
               unblocked_damage=3, blocked_damage=0, was_target_killed=False, card_kind=None)


def source_hit(cid, **extra):
    return {"t": "hit", "s": cid + 450, "act": 1, "floor": 8, "src": "player", "dst": "WRIGGLER",
            "dst_cid": cid, "dmg": 3, "blocked": 0, "killed": False, **extra}


def test_same_kind_aoe_targets_bind_in_exact_native_callback_order():
    ledger = CreatureTimeline("combat", "player", 1, 8)
    observe(ledger, [hit("second", 0), hit("first", 1)])
    ledger.consume(source_hit(13))
    ledger.consume(source_hit(14))
    ledger.require_idle()
    assert ledger.bindings == {13: "second", 14: "first"}
    assert not ledger.spawns  # An identity event is not fabricated creation/HP evidence.


@pytest.mark.parametrize("change", [{"dmg": 4}, {"blocked": 1}, {"killed": True}, {"killed": 0},
                                  {"card": "STRIKE"}, {"src_cid": 1}, {"dst": "OTHER"}])
def test_hit_requires_all_recorded_values(change):
    with pytest.raises(ValueError):
        match_creature_event(source_hit(13, **change), hit("first", 0), {})


def test_move_binds_registered_owner_and_exact_intents():
    native = row("move", actor_ref="sneaky", actor_kind="MONSTER.SNEAKY_GREMLIN", actor_is_player=False,
                 state_id="POKE", intents=["attack"])
    source = {"t": "move", "s": 618, "act": 1, "floor": 8, "src": "SNEAKY_GREMLIN",
              "src_cid": 14, "id": "POKE", "intents": ["attack"]}
    assert match_creature_event(source, native, {}) == {14: "sneaky"}
    with pytest.raises(ValueError):
        match_creature_event({**source, "intents": ["stun"]}, native, {})


def test_player_power_target_uses_character_name_without_creature_id():
    native = power()
    native.update(target_ref="player", target_kind="CHARACTER.REGENT", target_is_player=True)
    assert match_creature_event(source_power(tgt="REGENT", tgt_cid=None), native, {}) == {}
    with pytest.raises(ValueError):
        match_creature_event(source_power(tgt="player", tgt_cid=None), native, {})


def test_native_history_is_frozen_and_append_only():
    ledger = CreatureTimeline("combat", "player", 1, 8)
    rows = [power()]
    observe(ledger, rows)
    rows[0]["n"] = 41
    assert ledger.rows[0]["n"] == 40
    with pytest.raises(ValueError, match="history changed"):
        observe(ledger, rows)
    with pytest.raises(ValueError, match="history changed"):
        observe(ledger, [])


@pytest.mark.parametrize("change", [{"cursor": 1}, {"cursor": False}, {"combat_ref": "other"},
                                  {"player_ref": "other"}, {"act": 2}, {"floor": 9}])
def test_history_domain_cannot_cross_combat_or_location(change):
    ledger = CreatureTimeline("combat", "player", 1, 8)
    with pytest.raises(ValueError):
        observe(ledger, [{**power(), **change}])


def test_unconsumed_history_is_not_searched_or_dropped():
    ledger = CreatureTimeline("combat", "player", 1, 8)
    observe(ledger, [power(), hit("first", 1)])
    with pytest.raises(ValueError, match="order mismatch"):
        ledger.consume(source_hit(13))
    assert ledger.cursor == 0 and ledger.bindings == {}
    ledger.consume(source_power())
    with pytest.raises(ValueError, match="unmatched"):
        ledger.require_idle()


def test_same_ref_cannot_receive_a_second_spawn_baseline():
    ledger = CreatureTimeline("combat", "player", 1, 8)
    observe(ledger, [spawn("fat", "FAT_GREMLIN", 0), spawn("fat", "FAT_GREMLIN", 1)])
    with pytest.raises(ValueError, match="spawn baseline"):
        ledger.require_idle()


def test_source_event_remains_unchanged():
    source, native = source_power(), power()
    before = deepcopy((source, native))
    match_creature_event(source, native, {})
    assert (source, native) == before


def test_unnamed_spawn_can_be_checked_without_inventing_a_source_id():
    ledger = CreatureTimeline("combat", "player", 1, 8)
    observe(ledger, [spawn("fat", "FAT_GREMLIN", 0)])
    ledger.check_enemies([{"ref": "fat", "kind": "MONSTER.FAT_GREMLIN"}], [{"hp": 15}])
    assert ledger.bindings == {}
    assert ledger.hp == {"fat": 15}
    with pytest.raises(ValueError, match="HP change"):
        ledger.check_enemies([{"ref": "fat", "kind": "MONSTER.FAT_GREMLIN"}], [{"hp": 14}])


def test_spawn_hp_changes_only_by_verified_source_damage():
    ledger = CreatureTimeline("combat", "player", 1, 8)
    observe(ledger, [spawn("first", "WRIGGLER", 0), hit("first", 1)])
    ledger.consume(source_hit(13))
    ledger.check_enemies([{"ref": "first", "kind": "MONSTER.WRIGGLER"}], [{"hp": 12}])
    assert ledger.bindings == {13: "first"}


def test_damage_before_unobserved_spawn_cannot_be_hidden_by_a_later_baseline():
    ledger = CreatureTimeline("combat", "player", 1, 8)
    observe(ledger, [hit("first", 0), spawn("first", "WRIGGLER", 1)])
    ledger.consume(source_hit(13))
    with pytest.raises(ValueError, match="prior damage"):
        ledger.require_idle()


def test_initial_enemy_requires_exact_source_snapshot_and_keeps_its_identity():
    ledger = CreatureTimeline("combat", "player", 1, 8)
    actual = [{"ref": "first", "kind": "MONSTER.WRIGGLER", "hp": 15, "max_hp": 15}]
    recorded = [{"cid": 13, "id": "WRIGGLER", "hp": 15, "max_hp": 15}]
    ledger.bind_opening(recorded, actual, opening_cursor=0)
    observe(ledger, [hit("first", 0)])
    ledger.consume(source_hit(13))
    ledger.check_enemies([{"ref": "first", "kind": "MONSTER.WRIGGLER"}], [{"hp": 12}])
    with pytest.raises(ValueError, match="reused"):
        ledger.bind_opening(recorded, actual, opening_cursor=0)


def test_initial_hp_mismatch_never_becomes_a_native_only_baseline():
    ledger = CreatureTimeline("combat", "player", 1, 8)
    with pytest.raises(ValueError, match="opening mismatch"):
        ledger.bind_opening([{"cid": 1, "id": "WRIGGLER", "hp": 15, "max_hp": 15}],
                            [{"ref": "x", "kind": "MONSTER.WRIGGLER", "hp": 16, "max_hp": 16}], opening_cursor=0)
    assert ledger.hp == {} and ledger.bindings == {}


@pytest.mark.parametrize("cursor", [-1, True, None, 1])
def test_opening_requires_the_exact_native_boundary(cursor):
    ledger = CreatureTimeline("combat", "player", 1, 8)
    with pytest.raises(ValueError, match="boundary mismatch"):
        ledger.bind_opening([], [], opening_cursor=cursor)
    assert not ledger.opening_bound


def test_initial_power_must_be_consumed_before_binding_opening():
    ledger = CreatureTimeline("combat", "player", 1, 8)
    observe(ledger, [power()])
    recorded = [{"cid": 13, "id": "FAT_GREMLIN", "hp": 18, "max_hp": 18}]
    native = [{"ref": "fat", "kind": "MONSTER.FAT_GREMLIN", "hp": 18, "max_hp": 18}]
    with pytest.raises(ValueError, match="boundary mismatch"):
        ledger.bind_opening(recorded, native, opening_cursor=1)
    ledger.consume(source_power())
    ledger.bind_opening(recorded, native, opening_cursor=1)
    assert ledger.bindings == {13: "fat"} and ledger.hp == {"fat": 18}


def test_empty_opening_cannot_be_rebound_later():
    ledger = CreatureTimeline("combat", "player", 1, 8)
    ledger.bind_opening([], [], opening_cursor=0)
    with pytest.raises(ValueError, match="reused"):
        ledger.bind_opening([], [], opening_cursor=0)


def explicit_spawn(**changes):
    return {"t": "spawn", "s": 617, "act": 1, "floor": 8, "side": "enemy", "cid": 13,
            "id": "FAT_GREMLIN", "hp": 15, "max_hp": 15, **changes}


def old_spawn(**changes):
    return {"ref": "fat", "kind": "MONSTER.FAT_GREMLIN", "slot": None,
            "hp": 15, "max_hp": 15, **changes}


def test_explicit_spawn_preserves_prior_power_identity_and_does_not_reanchor_hp():
    ledger = CreatureTimeline("combat", "player", 1, 8)
    observe(ledger, [power(), spawn("fat", "FAT_GREMLIN", 1)])
    ledger.consume(source_power())
    ledger.consume_spawn(explicit_spawn(), old_spawn())
    assert ledger.bindings == {13: "fat"} and ledger.hp == {"fat": 15}
    with pytest.raises(ValueError, match="repeated"):
        ledger.consume_spawn(explicit_spawn(), old_spawn())


@pytest.mark.parametrize("source,native", [
    ({"cid": 14}, {}), ({"hp": 14}, {}), ({"slot": "other"}, {}),
    ({}, {"hp": 14}), ({}, {"ref": "other"}), ({"floor": 9}, {}),
])
def test_explicit_spawn_rejects_identity_and_stage_contradictions(source, native):
    ledger = CreatureTimeline("combat", "player", 1, 8)
    observe(ledger, [power(), spawn("fat", "FAT_GREMLIN", 1)])
    ledger.consume(source_power())
    with pytest.raises(ValueError):
        ledger.consume_spawn(explicit_spawn(**source), old_spawn(**native))
    assert ledger.bindings == {13: "fat"} and not ledger.recorded_spawns


def test_public_spawn_drain_never_skips_a_source_callback():
    ledger = CreatureTimeline("combat", "player", 1, 8)
    observe(ledger, [power(), spawn("fat", "FAT_GREMLIN", 1)])
    ledger.drain_spawns()
    assert ledger.cursor == 0 and not ledger.spawns
    ledger.consume(source_power())
    ledger.drain_spawns()
    assert ledger.cursor == 2 and ledger.hp == {"fat": 15}


def test_explicit_hp_cannot_overwrite_or_seed_enemy_hp():
    ledger = CreatureTimeline("combat", "player", 1, 8)
    event = {"t": "hp", "act": 1, "floor": 8, "dst": "FAT_GREMLIN", "dst_cid": 13, "hp": 15}
    with pytest.raises(ValueError, match="HP assignment"):
        ledger.validate_source_hp(event)
    observe(ledger, [spawn("fat", "FAT_GREMLIN", 0)])
    ledger.consume_spawn(explicit_spawn(), old_spawn())
    ledger.validate_source_hp(event)
    for change in ({"hp": 14}, {"hp": 16}, {"t": "max_hp"}, {"dst": "OTHER"},
                   {"d": -999}, {"src": "heal"}):
        with pytest.raises(ValueError, match="HP assignment"):
            ledger.validate_source_hp({**event, **change})
    assert ledger.hp == {"fat": 15}


def test_explicit_spawn_cannot_follow_a_later_source_callback():
    ledger = CreatureTimeline("combat", "player", 1, 8)
    observe(ledger, [spawn("fat", "FAT_GREMLIN", 0), power(1)])
    ledger.consume(source_power())
    with pytest.raises(ValueError, match="callback order"):
        ledger.consume_spawn(explicit_spawn(), old_spawn())
    assert not ledger.recorded_spawns


def test_consecutive_explicit_spawns_must_keep_native_order():
    ledger = CreatureTimeline("combat", "player", 1, 8)
    observe(ledger, [spawn("first", "FAT_GREMLIN", 0), spawn("fat", "FAT_GREMLIN", 1)])
    ledger.consume_spawn(explicit_spawn(), old_spawn())
    with pytest.raises(ValueError, match="callback order"):
        ledger.consume_spawn(explicit_spawn(cid=14), old_spawn(ref="first"))


@pytest.mark.parametrize("damage,accepted", [(12, False), (20, False), (15, True)])
def test_terminal_damage_must_close_the_hp_ledger_even_after_enemy_disappears(damage, accepted):
    ledger = CreatureTimeline("combat", "player", 1, 8)
    native = {**hit("first", 1), "unblocked_damage": damage, "was_target_killed": True}
    observe(ledger, [spawn("first", "WRIGGLER", 0), native])
    source = source_hit(13, dmg=damage, killed=True)
    if accepted:
        ledger.consume(source)
        ledger.check_enemies([], [])
        assert ledger.hp["first"] == 0
    else:
        with pytest.raises(ValueError, match="enemy HP|unaccounted HP"):
            ledger.consume(source)
        assert ledger.hp["first"] == 15


def test_missing_creation_cannot_be_hidden_by_terminal_enemy_removal():
    ledger = CreatureTimeline("combat", "player", 1, 8)
    ledger.bind_opening([], [], opening_cursor=0)
    observe(ledger, [{**hit("unknown", 0), "was_target_killed": True}])
    ledger.consume(source_hit(13, killed=True))
    with pytest.raises(ValueError, match="creation baseline"):
        ledger.check_enemies([], [])
