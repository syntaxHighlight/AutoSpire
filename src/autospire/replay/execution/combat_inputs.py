"""Schedule combat commands before their callbacks, without reordering source rows."""

from copy import deepcopy
from decimal import Decimal

import autospire.replay.evidence.energy as energy_adapter
import autospire.replay.evidence.preplay as preplay_adapter
import autospire.replay.evidence.turn_end_cards as turn_end_card_adapter
from autospire.replay.evidence.creatures import match_creature_event
from autospire.replay.evidence.source_turns import (
    auto_play_turn_end,
    legacy_passive_turn_end_plan,
    lightning_turn_end_boundary,
    regen_turn_end_boundary,
    source_combat_round,
)

from .boundaries import native_effects_drained


class CombatInputs:
    def __init__(self, logs, input_order):
        self.logs, self.order = logs, input_order
        self.active = []
        self.consumed = set()

    @property
    def selection_parent(self):
        children = {entry.parent for entry in self.order.pending() if entry.parent is not None}
        entries = [entry for entry, _ in self.active if entry.key not in children]
        if len(entries) > 1:
            raise ValueError('ambiguous combat selection parent')
        return entries[0] if entries else None

    @property
    def pending_turn(self):
        entries = self.order.pending('end_turn', source_only=True)
        if len(entries) > 1:
            raise ValueError('overlapping combat end turn input')
        return entries[0] if entries else None

    def _completion_index(self, run, after_index, sequence):
        matches = [i for i in range(after_index, len(self.logs))
                   if self.logs[i].get('s') == sequence
                   and self.order._scope(i) == self.order._scope(after_index)]
        run.check(len(matches) == 1, 'ambiguous combat input completion')
        return matches[0]

    def _submit_turn(self, run, completion_index, origin=None):
        run.check(self.pending_turn is None, 'overlapping native turn end')
        completion = self.logs[completion_index]
        run.check(completion.get('t') == 'end_turn' and completion.get('side') == 'player',
                  'end turn source marker mismatch')
        if origin in {'v7_flush_before_recorded_end_turn',
                      'blocked_auto_before_recorded_end_turn'}:
            run.check(source_combat_round(completion, run.recorder_version) == run.state.get('round'),
                      'end turn source round mismatch')
        entry = self.order.prepare(completion_index, submit_before_index=run.index)
        run.inputs.act(run, ('end_turn',), source_input=entry, action_origin=origin)
        self.active.append((entry, 'turn'))
        return entry

    def _submit_play(self, run, source_index, *, proof=None):
        entry = self.order.prepare(source_index, submit_before_index=run.index)
        before = run.state
        ledger = deepcopy(run.creature_ledger) if proof is not None else None
        run.inputs.submit_manual_play(run, self.logs[source_index], source_index, source_input=entry)
        if proof is not None:
            run.preplay.bind(run, proof, before, ledger)
        self.active.append((entry, 'play'))
        return entry

    def _derive_turn(self, run, parent, completion_index):
        entry = self.order.prepare(completion_index, parent=parent, submit_before_index=run.index)
        self.order.satisfy_from_parent(entry, at_index=run.index)
        self.active.append((entry, 'turn'))

    def submit_due(self, run):
        self.finish_drained(run, before_source=True)
        # Effects of an existing input always take precedence over an upcoming
        # command. Each source marker can only bind one scheduled operation.
        if run.t == 'play' and not run.e.get('auto') and run.e.get('play_index', 0) == 0:
            if self.order.lookup(run.index, 'manual_play') is None:
                self._submit_play(run, run.index)
            return
        if run.t == 'end_turn' and run.e.get('side') == 'player':
            if self.pending_turn is None:
                self._submit_turn(run, run.index)
            else:
                run.check(self.pending_turn.completion_index == run.index,
                          'end turn boundary mismatch')
            return
        if self.pending_turn is not None:
            return
        if self._submit_terminal_orbs(run):
            return
        entries = run.state.get('replay_evidence', {}).get('played_cards')
        if (run.t == 'play' and run.e.get('auto') and entries is not None
                and run.played_cursor == len(entries) and run.state['decision'] == 'combat_play'):
            boundary = auto_play_turn_end(self.logs, run.index)
            if boundary is not None:
                self._submit_turn(run, self._completion_index(run, run.index, boundary))
                run.checks['early_turn_end'] += 1
            return
        if (run.t == 'flush' and run.turn_end_cards.available and run.recorder_version == 7
                and len(run.state['replay_evidence'].get('hand_flushes', [])) == run.flush_cursor):
            run.check_flush_hand()
            boundary = auto_play_turn_end(self.logs, run.index)
            run.check(boundary is not None and run.turn_end_cards.pending_input is None
                      and run.state.get('decision') == 'combat_play',
                      'unbound v7 flush before end turn')
            self._submit_turn(run, self._completion_index(run, run.index, boundary),
                              'v7_flush_before_recorded_end_turn')
            return
        if (run.t == 'play_blocked' and run.blocked_auto.available
                and run.e.get('reason') not in {'unplayable', 'no_target'}):
            run.blocked_auto.observe(run)
            timeline = run.blocked_auto.timeline
            if timeline is None or timeline.cursor == len(timeline.rows):
                boundary = auto_play_turn_end(self.logs, run.index)
                run.check(boundary is not None and run.state.get('decision') == 'combat_play'
                          and run.effect_potion.pending is None and run.passive_turn.pending is None,
                          'blocked auto missing actual input or explicit end turn')
                self._submit_turn(run, self._completion_index(run, run.index, boundary),
                                  'blocked_auto_before_recorded_end_turn')
            return
        if self._submit_passive(run):
            return
        if (run.creature_enabled and run.t == 'hit' and run.recorded_side == 'player'
                and run.state['decision'] == 'combat_play'
                and run.creature_ledger.cursor == len(run.creature_ledger.rows)
                and run.passive_turn.command_ready(run)):
            boundary = lightning_turn_end_boundary(self.logs, run.index, run.state.get('round'))
            if boundary is not None:
                self._submit_turn(run, self._completion_index(run, run.index, boundary))
                run.checks['native_creature_passive_turn_end'] += 1
                return
        if (run.creature_enabled and run.t in {'hit', 'power', 'move'}
                and run.preplay.pending is None and run.potions.inputs_idle(run)
                and run.creature_ledger is not None and run.creature_ledger.opening_bound
                and run.creature_ledger.cursor == len(run.creature_ledger.rows)
                and run.passive_turn.command_ready(run, allow_unresolved_energy=True)):
            proof = preplay_adapter.plan_legacy_preplay(
                self.logs, run.index, recorder_version=run.recorder_version, state=run.state,
                room=run.current_room, cards=run.cm, enemies=run.em,
            )
            if proof is not None:
                if 'energy_history_version' in run.state.get('replay_evidence', {}):
                    energy_adapter.require_energy_idle(run.state)
                self._submit_play(run, proof.completion_index, proof=proof)

    def _submit_terminal_orbs(self, run):
        # A recorder can stop before writing end_turn when its passive effects
        # end combat. This is an inferred input, never an explicit source click.
        if (run.recorder_version != 7 or run.t != 'orb_passive'
                or run.state.get('decision') != 'combat_play'
                or self.order.pending() or run.current_room is None
                or not native_effects_drained(run)):
            return False
        tail = []
        for index in range(run.index, len(self.logs)):
            row = self.logs[index]
            if self.order._scope(index) != self.order._scope(run.index):
                return False
            if row['t'] == 'combat_end':
                if (row.get('result') != 'victory'
                        or row.get('rounds') != run.state.get('round')):
                    return False
                completion_index = index
                break
            if row['t'] not in {'orb_passive', 'hit', 'death', 'power_lost', 'block'}:
                return False
            tail.append(row)
        else:
            return False
        hits = [row for row in tail if row['t'] == 'hit']
        if not hits or not any(row.get('killed') is True for row in hits):
            return False
        if any(row.get('src') != 'player' or row.get('card') is not None for row in hits):
            return False
        orbs = sorted(run.state['autospire'].get('orbs', []), key=lambda orb: orb['position'])
        passives = [row for row in tail if row['t'] == 'orb_passive']
        if (len(passives) > len(orbs) or any(
            source.get('id') != native['kind'].split('.', 1)[1]
            or source.get('val') != native.get('passive')
            for source, native in zip(passives, orbs)
        )):
            return False
        before = deepcopy(run.state.get('replay_evidence', {}))
        before_hp = (run.state['player']['hp'], run.state['player']['max_hp'])
        rows = before.get('creature_events')
        if (not isinstance(rows, list) or before.get('creature_history_version') != 3
                or any(not isinstance(before.get(key), str) or not before[key]
                       for key in ('creature_combat_ref', 'energy_player_ref'))):
            return False
        # Existing submissions must have consumed their receipts. In particular,
        # passive effects already produced by a card cannot be triggered again.
        for native in rows:
            if (native.get('round') != run.state['round']
                    or native.get('side') != 'player'):
                continue
            try:
                match_creature_event(hits[0], native, run.em)
            except ValueError:
                continue
            return False
        source = self.order.prepare(
            run.index, operation='end_turn', completion_index=completion_index,
            parameters={'origin': 'inferred_terminal_orb_passives',
                        'round': run.state['round']},
        )
        run.inputs.act(run, ('end_turn',), source_input=source,
                       action_origin='inferred_terminal_orb_passives')
        self.active.append((source, 'turn'))
        after = run.state.get('replay_evidence', {})
        native_rows = after.get('creature_events', [])
        run.check(native_rows[:len(rows)] == rows and all(
            after.get(key) == before.get(key)
            for key in ('creature_combat_ref', 'energy_player_ref')
        ), 'inferred terminal turn native domain changed')
        produced = native_rows[len(rows):]
        run.check(len(produced) == len(hits), 'inferred terminal turn has unmatched native effects')
        bindings = dict(run.em)
        for recorded, native in zip(hits, produced):
            run.check(native.get('round') == source.parameters['round']
                      and native.get('side') == 'player', 'inferred terminal turn effect phase mismatch')
            bindings = match_creature_event(recorded, native, bindings)
        run.check(run.state['decision'] == 'reward_screen', 'combat result mismatch')
        run.check((run.state['player']['hp'], run.state['player']['max_hp']) == before_hp,
                  'inferred terminal turn has unmatched player HP effects')
        run.checks['inferred_terminal_orb_turn_end'] += 1
        return True

    def after_source(self, run):
        for entry, kind in tuple(self.active):
            if entry.completion_index != run.index or entry.key in self.consumed:
                continue
            self.order.consume_source(entry, at_index=run.index)
            self.consumed.add(entry.key)
        self.finish_drained(run)

    def finish_drained(self, run, *, before_source=False):
        # Input markers can precede flush/next-turn callbacks. Evidence owners
        # retain that proof; this scheduler owns only submission/completion.
        for entry, kind in tuple(reversed(self.active)):
            if entry.key not in self.consumed:
                continue
            if not native_effects_drained(run):
                continue
            if any(child.parent == entry.key for child in self.order.pending()):
                continue
            self.order.finish_effects(entry, at_index=run.index, before_source=before_source)
            self.active.remove((entry, kind))

    def require_idle(self, run):
        self.finish_drained(run)
        run.check(not self.active, 'unfinished combat source input')

    def satisfy_card_turn(self, run, parent, event, event_index, before_round,
                          before_turn_evidence, before_turn_cards):
        # Cards such as Void Form end the turn inside their native
        # play operation. The recorder's end_turn is its effect.
        boundary = auto_play_turn_end(run.logs, event_index)
        run.check(boundary is not None, "native turn advance without recorded end turn")
        run.check(self.pending_turn is None, "overlapping native turn end")
        completion_index = self._completion_index(run, event_index, boundary)
        if run.turn_end_cards.available:
            evidence = run.state["replay_evidence"]
            run.check(
                run.state["round"] == before_round + 1
                and run.turn_end_cards.pending_input is None
                and evidence.get("turn_end_card_events")
                == before_turn_evidence.get("turn_end_card_events")
                and all(
                    evidence.get(k) == before_turn_evidence.get(k)
                    and isinstance(evidence.get(k), str)
                    and bool(evidence[k])
                    for k in ("turn_end_card_combat_ref", "turn_end_card_player_ref")
                ),
                "unproved card-induced turn-end operations",
            )
            run.check(
                all(
                    ev.get("turn_end_card_combat_ref") == ev.get("creature_combat_ref")
                    and ev.get("turn_end_card_player_ref") == ev.get("energy_player_ref")
                    for ev in (before_turn_evidence, evidence)
                ),
                "card-induced turn-end owner mismatch",
            )
            completion = self.logs[completion_index]
            run.check(
                run.current_room is not None
                and source_combat_round(completion, run.recorder_version) == before_round
                and all(
                    type(row.get(k)) is int and row[k] == run.current_room.get(k)
                    for row in (event, completion)
                    for k in ("act", "floor")
                ),
                "card-induced end turn source mismatch",
            )
            if run.turn_end_cards.timeline is None:
                # This may be the combat's first end-turn input. Its empty
                # transfer journal still owns a real flush position, which
                # the following ordinary end turn must not consume again.
                run.turn_end_cards.timeline = turn_end_card_adapter.TurnEndCardTimeline(
                    combat_ref=evidence["turn_end_card_combat_ref"],
                    player_ref=evidence["energy_player_ref"],
                    player_kind="CHARACTER." + run.h["character"],
                    pcs_ref=evidence.get("energy_pcs_ref"),
                    act=run.current_room.get("act"),
                    floor=run.current_room.get("floor"),
                    act_floor=run.state["context"].get("floor"),
                )
                run.turn_end_cards.timeline.observe(evidence)
            # The actual card command advanced the round. It may reuse the
            # existing flush proof only if it added no implicit transfers.
            run.turn_end_cards.pending_input = {
                "source_sequence": boundary,
                "submitted_sequence": run.seq,
                "completion_index": completion_index,
                "completion_event": deepcopy(completion),
                "room_sequence": run.current_room["s"],
                "round": before_round,
                "combat_ref": evidence["turn_end_card_combat_ref"],
                "hand": list(run.expected_hand),
                "cards": before_turn_cards,
                "source_index": event_index,
                "closed": False,
            }
        self._derive_turn(run, parent, completion_index)
        run.checks["native_card_turn_end"] += 1

    def _submit_passive(self, run):
        if (
            run.creature_enabled
            and run.t == "hp"
            and run.recorded_side == "player"
            and run.state["decision"] == "combat_play"
            and self.pending_turn is None
            and type(run.recorded_round) is int
            and run.recorded_round == run.state.get("round")
            and run.passive_hp.pending is None
            and run.preplay.pending is None
            and run.potions.power is None
            and run.potions.energy is None
            and run.potions.selection is None
            and not run.potions.explicit_starts
            and run.current_room is not None
            and run.current_room.get("kind") == "combat"
            and run.creature_ledger is not None
            and run.creature_ledger.opening_bound
            and run.creature_ledger.cursor == len(run.creature_ledger.rows)
            and type(run.state.get("replay_evidence", {}).get("player_hp_history_version")) is int
            and run.state["replay_evidence"]["player_hp_history_version"] == 1
            and (
                end_index := regen_turn_end_boundary(
                    run.logs, run.index, run.state.get("round"), run.h["character"]
                )
            )
            is not None
            and run.passive_turn.command_ready(run)
        ):
            effects = [
                effect
                for effect in run.state["autospire"].get("effects", [])
                if effect.get("kind") == "POWER.REGEN_POWER" and effect.get("owner") == "player"
            ]
            run.check(
                len(effects) == 1
                and type(effects[0].get("amount")) is int
                and effects[0]["amount"] == run.e["d"]
                and isinstance(effects[0].get("ref"), str)
                and type(run.resources.expected_hp) is int
                and run.e["hp"] == run.resources.expected_hp + run.e["d"]
                and all(run.e.get(k) == run.current_room.get(k) for k in ("act", "floor")),
                "passive Regen source proposal mismatch",
            )
            if "energy_history_version" in run.state["replay_evidence"]:
                energy_adapter.require_energy_idle(run.state)
            before_passive = run.state
            before_ledger = deepcopy(run.creature_ledger)
            trace = deepcopy(run.logs[run.index : end_index + 1])
            # The explicit input is recorded after BeforeSideTurnEndEarly.
            # This proves this input's effect values, not a journal Heal caller.
            self._submit_turn(run, end_index, "native_regen_passive_turn_end")
            proof = run.passive_hp.capture(run, before_passive, run.state)
            run.check(
                proof["cursor"] < len(proof["history"]), "passive Regen has no actual HP write"
            )
            preview = deepcopy(before_ledger)
            preview.observe(run.state["replay_evidence"])
            preview.consume(trace[2])
            power = preview.rows[preview.last_source_event_cursor]
            run.check(
                power.get("power_ref") == effects[0]["ref"]
                and power.get("round") == run.recorded_round
                and Decimal(power.get("amount_after", "-1"))
                == Decimal(str(effects[0]["amount"])) - 1,
                "native passive Regen decrement mismatch",
            )
            run.passive_hp.bind_end_turn(
                source_index=run.index,
                completion_index=end_index,
                trace=trace,
                clamp_request=(proof["cursor"], run.e["d"]),
            )
            run.checks["native_regen_passive_turn_end"] += 1
            return True
        if (
            run.recorder_version == 6
            and run.creature_enabled
            and run.t in {"hp", "hit"}
            and run.state["decision"] == "combat_play"
            and run.recorded_side == "player"
            and type(run.recorded_round) is int
            and run.recorded_round == run.state.get("round")
            and self.pending_turn is None
            and run.passive_turn.pending is None
            and run.passive_hp.pending is None
            and run.preplay.pending is None
            and run.potions.inputs_idle(run)
            and run.creature_ledger is not None
            and run.creature_ledger.opening_bound
            and all(
                type(run.state["replay_evidence"].get(k)) is int
                and run.state["replay_evidence"][k] == 1
                for k in (
                    "player_hp_history_version",
                    "player_damage_history_version",
                    "energy_history_version",
                )
            )
            and run.creature_ledger.cursor == len(run.creature_ledger.rows)
            and run.passive_turn.command_ready(run)
        ):
            plan = legacy_passive_turn_end_plan(
                run.logs,
                run.index,
                round_number=run.recorded_round,
                hand=run.cards("hand"),
                orbs=run.state["autospire"].get("orbs", []),
                room=run.current_room,
            )
            if (
                plan is not None
                and lightning_turn_end_boundary(run.logs, run.index, run.recorded_round) is None
            ):
                # Preserve the existing explicit orb-input path, which
                # also handles a suspended choice or victory before the
                # next player round. This new window covers only traces
                # that the earlier path cannot bind.
                before = run.state
                before_ledger = deepcopy(run.creature_ledger)
                run.passive_turn.require_ready(run, before)
                self._submit_turn(run, plan["completion_index"], "v6_passive_effects_before_end_turn")
                run.passive_turn.bind(run, plan, before, before_ledger)
                run.passive_turn.source_to_finalize = (deepcopy(run.e), run.index)
                return True
        return False
