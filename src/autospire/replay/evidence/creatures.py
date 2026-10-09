"""Bind recorder creature IDs to exact, ordered native hook identities.

Initial enemies require the recorded opening snapshot. Omitted legacy spawns
use a stage-specific native baseline, explicitly not a source HP observation.
Matched source damage and proved native healing change that baseline;
unrelated HP writes reject.
"""
from collections import deque
from copy import deepcopy


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _kind(value):
    _require(isinstance(value, str) and "." in value, "invalid native creature kind")
    return value.split(".", 1)[1]


def match_creature_event(source, native, bindings):
    """Validate one recorder callback and return a new injective CID mapping."""
    event = source.get("t")
    _require(event in {"hit", "power", "move"} and native.get("event") == event,
             "creature event order mismatch")
    _require(all(type(source.get(k)) is int and source[k] == native.get(k)
                 for k in ("act", "floor")), "creature event location mismatch")
    result = dict(bindings)
    _require(len(set(result.values())) == len(result), "aliased creature identity")

    def actor(prefix, name_key, cid_key, *, power_target=False):
        ref = native.get(prefix + "_ref")
        player = native.get(prefix + "_is_player")
        if ref is None:
            _require(prefix == "actor" and event != "move", "missing native creature actor")
            name = "effect"
        else:
            _require(isinstance(ref, str) and bool(ref) and type(player) is bool,
                     "invalid native creature identity")
            _require(not player or ref == native.get("player_ref"),
                     "native player creature identity mismatch")
            name = _kind(native.get(prefix + "_kind")) if power_target or not player else "player"
        _require(source.get(name_key) == name, "creature event actor mismatch")
        cid = source.get(cid_key)
        if ref is None or player:
            _require(cid is None, "unexpected source player creature ID")
        elif cid is not None:
            _require(type(cid) is int and cid > 0, "invalid source creature ID")
            _require(cid not in result or result[cid] == ref, "creature ID changed native instance")
            _require(all(other == cid or value != ref for other, value in result.items()),
                     "native creature instance assigned multiple IDs")
            result[cid] = ref

    actor("actor", "src", "src_cid")
    if event == "hit":
        actor("target", "dst", "dst_cid")
        _require(native.get("receiver_ref") == native.get("target_ref"), "native damage receiver mismatch")
        _require(all(type(source.get(k)) is int and source[k] == native.get(n)
                     for k, n in (("dmg", "unblocked_damage"), ("blocked", "blocked_damage")))
                 and type(source.get("killed")) is bool
                 and source["killed"] is native.get("was_target_killed"),
                 "creature damage mismatch")
        card = native.get("card_kind")
        _require(source.get("card") == (_kind(card) if card is not None else None),
                 "creature damage card mismatch")
    elif event == "power":
        actor("target", "tgt", "tgt_cid", power_target=True)
        _require(source.get("id") == _kind(native.get("power_kind"))
                 and type(source.get("n")) is int and source["n"] == native.get("n"),
                 "creature power mismatch")
    else:
        _require(source.get("id") == native.get("state_id")
                 and isinstance(source.get("intents"), list)
                 and source["intents"] == native.get("intents"), "creature move mismatch")
    return result


class CreatureTimeline:
    """Consume hook rows in order, preserving unnamed native spawn identities."""

    def __init__(self, combat_ref, player_ref, act, floor):
        _require(all(isinstance(v, str) and v for v in (combat_ref, player_ref))
                 and type(act) is int and type(floor) is int, "invalid creature timeline domain")
        self.combat_ref = combat_ref
        self.player_ref = player_ref
        self.act = act
        self.floor = floor
        self.rows = []
        self.cursor = 0
        self.bindings = {}
        self.spawns = {}
        self.proofs = []
        self.hp = {}
        self.max_hp = {}
        self.kinds = {}
        self.unanchored_damage = set()
        self.opening_bound = False
        self.recorded_spawns = set()
        self.last_source_event_cursor = -1
        self.history_version = None
        self.pending_death_transitions = []
        self.consumed_death_transitions = set()
        self.consumed_transition_fatal_hits = set()
        self.pending_sources = deque()
        self.deferred_sequences = []
        self.native_batches = []
        self.matched_out_of_order = set()
        self.reordered_sequences = []
        self.deferred_native_cursors = set()

    def bind_opening(self, recorded, native, *, opening_cursor):
        _require(not self.opening_bound, "creature opening identity reused")
        _require(type(opening_cursor) is int and 0 <= opening_cursor <= len(self.rows)
                 and self.cursor == opening_cursor, "creature opening boundary mismatch")
        _require(len(recorded) == len(native), "creature opening count mismatch")
        bindings, hp, kinds = dict(self.bindings), dict(self.hp), dict(self.kinds)
        max_hp = dict(self.max_hp)
        for source, actual in zip(recorded, native):
            cid, ref = source.get("cid"), actual.get("ref")
            _require(type(cid) is int and cid > 0 and isinstance(ref, str) and bool(ref)
                     and source.get("id") == _kind(actual.get("kind"))
                     and all(type(source.get(k)) is int and source[k] == actual.get(k)
                             for k in ("hp", "max_hp")), "creature opening mismatch")
            _require((cid not in bindings or bindings[cid] == ref)
                     and all(other == cid or value != ref for other, value in bindings.items())
                     and ref not in hp, "creature opening identity reused")
            bindings[cid], hp[ref], kinds[ref] = ref, source["hp"], actual["kind"]
            max_hp[ref] = source["max_hp"]
        self.bindings, self.hp, self.kinds = bindings, hp, kinds
        self.max_hp = max_hp
        self.unanchored_damage.difference_update(hp)
        self.opening_bound = True

    def observe(self, evidence):
        version = evidence.get("creature_history_version")
        _require(type(version) is int and version in {1, 2, 3}
                 and self.history_version in {None, version}
                 and evidence.get("creature_combat_ref") == self.combat_ref,
                 "creature timeline domain changed")
        if version == 3:
            pending = evidence.get("pending_creature_death_transitions")
            _require(type(evidence.get("creature_death_transition_version")) is int
                     and evidence["creature_death_transition_version"] == 1
                     and isinstance(pending, list)
                     and all(isinstance(ref, str) and bool(ref) for ref in pending)
                     and len(set(pending)) == len(pending), "invalid native death transition capability")
        rows = evidence.get("creature_events")
        _require(isinstance(rows, list) and rows[:len(self.rows)] == self.rows
                 and len(rows) >= len(self.rows), "native creature history changed")
        added = rows[len(self.rows):]
        for i, row in enumerate(added, len(self.rows)):
            _require(isinstance(row, dict) and type(row.get("cursor")) is int and row["cursor"] == i
                     and row.get("combat_ref") == self.combat_ref
                     and row.get("player_ref") == self.player_ref
                     and row.get("act") == self.act and row.get("floor") == self.floor,
                     "native creature event domain mismatch")
        self.native_batches.extend([len(self.rows)] * len(added))
        self.rows.extend(deepcopy(added))
        self.history_version = version
        if version == 3:
            self.pending_death_transitions = list(pending)

    def _drain_spawns(self):
        self._advance_matched()
        while self.cursor < len(self.rows) and self.rows[self.cursor].get("event") in {
                "spawn", "heal", "death_transition_max_hp"}:
            row = self.rows[self.cursor]
            ref = row.get("target_ref")
            if row["event"] == "death_transition_max_hp":
                self._consume_death_transition()
                continue
            if row["event"] == "heal":
                _require(self.history_version in {2, 3} and ref in self.hp
                         and ref not in self.unanchored_damage
                         and row.get("target_is_enemy") is True
                         and row.get("target_is_player") is False
                         and row.get("target_kind") == self.kinds[ref]
                         and row.get("stage") == "after_current_hp_write"
                         and row.get("operation") == "heal_internal"
                         and all(type(row.get(k)) is int for k in ("before", "after", "delta", "max_hp"))
                         and 0 <= row["before"] == self.hp[ref]
                         and row["before"] < row["after"] <= row["max_hp"]
                         and row["delta"] == row["after"] - row["before"]
                         and row.get("before_is_alive") is (row["before"] > 0)
                         and row.get("after_is_alive") is True,
                         "unsupported native enemy healing")
                self.hp[ref] = row["after"]
                self.cursor += 1
                continue
            _require(isinstance(ref, str) and bool(ref) and ref not in self.spawns
                     and row.get("target_is_enemy") is True
                     and row.get("stage") == "after_creature_added_call"
                     and type(row.get("hp")) is int and type(row.get("max_hp")) is int
                     and 0 <= row["hp"] <= row["max_hp"], "invalid native spawn baseline")
            _kind(row.get("target_kind"))
            _require(ref not in self.hp and ref not in self.unanchored_damage,
                     "unsupported spawn HP baseline after prior damage")
            self.spawns[ref] = deepcopy(row)
            self.hp[ref] = row["hp"]
            self.max_hp[ref] = row["max_hp"]
            self.kinds[ref] = row["target_kind"]
            self.cursor += 1

    def _consume_death_transition(self):
        """Accept only a complete Steam transition after a consumed fatal hit."""
        rows = self.rows[self.cursor:self.cursor + 3]
        _require(self.history_version == 3 and len(rows) == 3,
                 "incomplete native death transition")
        first, hp, complete = rows
        ref, transition = first.get("target_ref"), first.get("transition_ref")
        fatal = first.get("fatal_hit_cursor")
        _require(isinstance(transition, str) and bool(transition)
                 and transition not in self.consumed_death_transitions
                 and transition not in self.pending_death_transitions
                 and ref in self.hp and self.hp[ref] == 0 and ref not in self.unanchored_damage
                 and self.kinds[ref] == "MONSTER.WATERFALL_GIANT"
                 and type(fatal) is int and 0 <= fatal < self.cursor
                 and fatal not in self.consumed_transition_fatal_hits
                 and any(proof["native_cursor"] == fatal for proof in self.proofs),
                 "death transition lacks consumed fatal hit")
        hit = self.rows[fatal]
        _require(hit.get("event") == "hit" and hit.get("target_ref") == ref
                 and hit.get("receiver_ref") == ref and hit.get("was_target_killed") is True,
                 "death transition fatal target mismatch")
        common = ("transition_ref", "operation", "cause_power_ref", "cause_power_kind", "cause_owner_ref",
                  "monster_ref", "monster_kind", "death_creature_ref", "was_removal_prevented", "requested",
                  "fatal_hit_cursor", "combat_ref", "player_ref", "player_kind", "pcs_ref", "act", "floor", "round",
                  "act_floor", "room_type", "room_kind", "side", "target_side", "target_slot",
                  "target_ref", "target_kind", "target_is_enemy", "target_is_player", "target_is_pet")
        stages = (("death_transition_max_hp", "after_max_hp_write"),
                  ("death_transition_hp", "after_current_hp_write"),
                  ("death_transition_complete", "after_set_move_immediate_call"))
        _require(all(all(key in row and row[key] == first[key] for key in common)
                     and row.get("event") == event and row.get("stage") == stage
                     and type(row.get("cursor")) is int and row["cursor"] == self.cursor + i
                     and all(type(row.get(key)) is int for key in ("act", "floor", "round", "act_floor", "fatal_hit_cursor"))
                     and row.get("was_removal_prevented") is False
                     and row.get("target_is_enemy") is True and row.get("target_is_player") is False
                     and row.get("target_is_pet") is False
                     and row.get("target_is_alive") is (i > 0)
                     for i, (row, (event, stage)) in enumerate(zip(rows, stages))),
                 "native death transition stages changed")
        _require(all(first[key] == hit.get(key) for key in (
                    "combat_ref", "player_ref", "player_kind", "pcs_ref", "act", "floor", "act_floor",
                    "round", "room_type", "room_kind", "side", "target_side", "target_slot",
                    "target_kind", "target_is_enemy", "target_is_player", "target_is_pet")),
                 "native death transition fatal domain changed")
        _require(first["operation"] == "steam_eruption_about_to_blow"
                 and all(isinstance(first[k], str) and bool(first[k])
                         for k in ("cause_power_ref", "monster_ref", "pcs_ref"))
                 and first["cause_power_kind"] == "POWER.STEAM_ERUPTION_POWER"
                 and first["monster_kind"] == first["target_kind"] == self.kinds[ref]
                 and first["cause_owner_ref"] == first["death_creature_ref"] == ref
                 and first["was_removal_prevented"] is False
                 and first["target_is_enemy"] is True and first["target_is_player"] is False
                 and first["requested"] == "999999999"
                 and all(type(first[key]) is int for key in ("act", "floor"))
                 and first["pcs_ref"] == hit.get("pcs_ref")
                 and type(first["round"]) is int and first["round"] == hit.get("round"),
                 "unproved native Steam transition")
        maximum = 999999999
        integers = ((first, {"current_hp": 0, "after_max_hp": maximum}),
                    (hp, {"before": 0, "after": maximum, "delta": maximum, "max_hp": maximum}),
                    (complete, {"current_hp": maximum, "max_hp": maximum}))
        _require(all(type(row.get(key)) is int and row[key] == value
                     for row, fields in integers for key, value in fields.items())
                 and type(first.get("before_max_hp")) is int
                 and 0 < first["before_max_hp"] == self.max_hp.get(ref) < maximum
                 and hp.get("before_is_alive") is False and hp.get("after_is_alive") is True,
                 "native death transition HP mismatch")
        _require(all(complete.get(key) is True for key in (
                    "is_about_to_blow", "force_transition", "expected_move_matches",
                    "max_setter_attempted", "hp_setter_attempted", "max_write_observed", "hp_write_observed"))
                 and complete.get("hp_display") == "InfiniteWithoutNumbers"
                 and isinstance(complete.get("requested_move_ref"), str) and bool(complete["requested_move_ref"])
                 and complete["requested_move_ref"] == complete.get("actual_next_move_ref")
                 == complete.get("actual_current_state_ref")
                 and all(complete.get(key) == "ABOUT_TO_BLOW_MOVE" for key in (
                    "requested_state_id", "actual_next_state_id", "actual_current_state_id")),
                 "native death transition move incomplete")
        self.hp[ref] = maximum
        self.max_hp[ref] = maximum
        self.consumed_death_transitions.add(transition)
        self.consumed_transition_fatal_hits.add(fatal)
        self.cursor += 3

    def _advance_matched(self):
        while self.cursor in self.matched_out_of_order:
            self.matched_out_of_order.remove(self.cursor)
            self.cursor += 1

    def _independent_power_cursor(self, source):
        """Only permute one input's adjacent applications to already bound targets."""
        first = self.rows[self.cursor]
        target = self.bindings.get(source.get("tgt_cid"))
        if source.get("t") != "power" or target is None or first.get("event") != "power":
            return self.cursor
        group = []
        targets = set()
        key = (first.get("actor_ref"), first.get("power_kind"))
        for index in range(self.cursor, len(self.rows)):
            row = self.rows[index]
            if (self.native_batches[index] != self.native_batches[self.cursor]
                    or row.get("event") != "power"
                    or (row.get("actor_ref"), row.get("power_kind")) != key):
                break
            ref = row.get("target_ref")
            if (ref not in self.bindings.values() or ref == row.get("actor_ref")
                    or ref in targets):
                return self.cursor
            targets.add(ref)
            if index not in self.matched_out_of_order:
                group.append(index)
        return next((index for index in group if self.rows[index].get("target_ref") == target),
                    self.cursor)

    def consume(self, source, *, independent=False):
        self._drain_spawns()
        _require(self.cursor < len(self.rows), "source creature event absent from native history")
        cursor = self._independent_power_cursor(source) if independent else self.cursor
        row = self.rows[cursor]
        bindings = match_creature_event(source, row, self.bindings)
        if row["event"] == "hit" and row.get("target_is_enemy") is True:
            ref = row["target_ref"]
            if ref in self.hp:
                _require(row.get("target_kind") == self.kinds[ref], "native creature kind changed")
                _require(0 <= source["dmg"] <= self.hp[ref], "damage exceeds accounted enemy HP")
                remaining = self.hp[ref] - source["dmg"]
                _require(not source["killed"] or remaining == 0, "killed enemy has unaccounted HP")
                self.hp[ref] = remaining
            else:
                self.unanchored_damage.add(ref)
        self.proofs.append({"source_sequence": source.get("s"), "native_cursor": cursor,
                            "bindings": {cid: ref for cid, ref in bindings.items() if cid not in self.bindings}})
        self.bindings = bindings
        self.last_source_event_cursor = cursor
        if cursor != self.cursor:
            self.reordered_sequences.append(source.get("s"))
        self.matched_out_of_order.add(cursor)
        self._advance_matched()

    def record(self, source):
        """Buffer recorder-ahead effects without guessing their native result."""
        _require(source.get("t") in {"hit", "power", "move"}
                 and type(source.get("act")) is int and source["act"] == self.act
                 and type(source.get("floor")) is int and source["floor"] == self.floor,
                 "source creature event domain mismatch")
        self.pending_sources.append(deepcopy(source))
        matched = self.reconcile()
        if self.pending_sources:
            self.deferred_sequences.append(source.get("s"))
        return matched

    def reconcile(self):
        """Match every available effect in order; real contradictions fail now."""
        matched = []
        while self.pending_sources:
            self._drain_spawns()
            if self.cursor == len(self.rows):
                break
            self.consume(self.pending_sources[0], independent=True)
            matched.append(self.pending_sources.popleft())
        return matched

    def drain_spawns(self):
        """Import consecutive native creation/healing rows, never skip callbacks."""
        self._drain_spawns()

    def consume_spawn(self, source, native):
        """Bind an explicit source spawn to the already proved creation row."""
        self._drain_spawns()
        ref, cid = native.get("ref"), source.get("cid")
        row = self.spawns.get(ref)
        _require(source.get("t") == "spawn" and source.get("side") == "enemy"
                 and type(source.get("act")) is int and source["act"] == self.act
                 and type(source.get("floor")) is int and source["floor"] == self.floor
                 and type(cid) is int and cid > 0 and row is not None,
                 "source spawn lacks native creation evidence")
        _require(ref not in self.recorded_spawns, "source spawn repeated")
        _require(row["cursor"] > self.last_source_event_cursor, "source spawn callback order mismatch")
        _require(native.get("kind") == row["target_kind"]
                 and source.get("id") == _kind(row["target_kind"])
                 and native.get("slot") == row.get("target_slot") == source.get("slot")
                 and all(type(source.get(key)) is int and source[key] == native.get(key) == row[key]
                         for key in ("hp", "max_hp")), "source spawn mismatch")
        _require((cid not in self.bindings or self.bindings[cid] == ref)
                 and all(other == cid or value != ref for other, value in self.bindings.items()),
                 "source spawn identity mismatch")
        self.bindings[cid] = ref
        self.recorded_spawns.add(ref)
        self.last_source_event_cursor = row["cursor"]
        self.proofs.append({"source_sequence": source.get("s"), "native_cursor": row["cursor"],
                            "explicit_spawn": True, "bindings": {cid: ref}})

    def validate_source_hp(self, source):
        """An explicit HP assertion cannot initialize or overwrite a baseline."""
        ref = self.bindings.get(source.get("dst_cid"))
        _require(source.get("t") == "hp" and type(source.get("dst_cid")) is int
                 and "d" not in source and "src" not in source
                 and type(source.get("act")) is int and source["act"] == self.act
                 and type(source.get("floor")) is int and source["floor"] == self.floor and ref in self.hp
                 and source.get("dst") == _kind(self.kinds[ref])
                 and type(source.get("hp")) is int and source["hp"] == self.hp[ref],
                 "unsupported or contradictory source enemy HP assignment")

    def require_idle(self, *, allow_source_pending=False, allow_native_pending=False):
        self.reconcile()
        self._drain_spawns()
        _require(allow_source_pending or not self.pending_sources,
                 "source creature event absent from native history")
        _require(not self.pending_death_transitions, "pending native death transition")
        if allow_native_pending:
            self.deferred_native_cursors.update(
                index for index in range(self.cursor, len(self.rows))
                if index not in self.matched_out_of_order
            )
        _require(allow_native_pending or self.cursor == len(self.rows), "unmatched native creature event")

    def check_enemies(self, entities, stats, *, allow_source_pending=False):
        self.require_idle(allow_source_pending=allow_source_pending)
        _require(not self.unanchored_damage, "enemy damage lacks native creation baseline")
        _require(len(entities) == len(stats), "native enemy surface mismatch")
        for entity, current in zip(entities, stats):
            ref = entity.get("ref")
            _require(ref in self.hp and entity.get("kind") == self.kinds[ref],
                     "enemy lacks native creation baseline")
            _require(current.get("hp") == self.hp[ref], "unaccounted native enemy HP change")
