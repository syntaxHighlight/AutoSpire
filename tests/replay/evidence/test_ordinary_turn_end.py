"""A recorded ordinary end-turn authorizes exact native callbacks of any size."""

import copy
import json
from pathlib import Path

import pytest

import autospire.replay.evidence.source_turns as source_turns
import autospire.replay.execution.segment as execution_segment
from tests.replay.evidence.test_creature_integration import row, run

ROOT = Path(__file__).parents[3]


def replay(monkeypatch, *, damage=1, blocked=0, hp=10, killed=False, orb=None, fault=None, commit=False):
    before = json.loads((ROOT / "tests/fixtures/replay/generated-card-states.json").read_text())["frames"]["before"]
    before.update(energy=3, round=1, hand=[])
    before["context"].update(act=1, floor=1)
    before["autospire"].update(cards=[], orbs=[] if orb is None else [
        {"ref": "orb", "kind": "ORB." + orb, "passive": 3, "evoke": 8, "position": 0}],
        enemies=[{"ref": "enemy", "kind": "MONSTER.NIBBIT", "index": 0},
                 {"ref": "survivor", "kind": "MONSTER.NIBBIT", "index": 1}],
        legal_actions=[a for a in before["autospire"]["legal_actions"] if a["tokens"] == ["end_turn"]])
    before["enemies"] = [{**before["enemies"][0], "index": i, "hp": n, "max_hp": n}
                         for i, n in enumerate([hp, 12])]
    opening = [{"ref": e["ref"], "kind": e["kind"], "hp": s["hp"], "max_hp": s["max_hp"]}
               for e, s in zip(before["autospire"]["enemies"], before["enemies"])]
    before["replay_evidence"] = {"card_payment_version": 1, "card_departure_version": 1,
        "hand_flush_version": 1, "card_departures": [], "hand_flushes": [], "drawn_cards": [],
        "played_cards": [], "generated_cards": [], "selections": [], "spawned_enemies": [],
        "opening_enemies": opening, "creature_history_version": 1, "creature_combat_ref": "combat",
        "creature_opening_cursor": 0, "creature_events": [], "energy_player_ref": "player",
        "energy_combat_ref": "combat"}
    after = copy.deepcopy(before)
    after["round"] = 2
    after["enemies"][0]["hp"] -= damage
    if killed:
        after["enemies"].pop(0)
        after["autospire"]["enemies"].pop(0)
    hit = row("hit", 0, actor="player", target="enemy", receiver_ref="enemy",
              unblocked_damage=damage, blocked_damage=blocked, was_target_killed=killed, card_kind=None)
    after["replay_evidence"]["creature_events"] = [hit]
    after["replay_evidence"]["hand_flushes"] = [{"round": 1, "departure_cursor": 0, "play_cursor": 0,
        "draw_cursor": 0, "flushed": [], "retained": []}]
    source = [{"t": "header", "character": "IRONCLAD", "replay_version": 6, "ascension": 0, "seed": "turnend"},
              {"t": "room", "kind": "combat", "id": "TEST"},
              {"t": "hp", "dst": "player", "hp": before["player"]["hp"]},
              {"t": "combat_start", "enemies": [{"cid": i + 1, "id": "NIBBIT", "hp": e["hp"], "max_hp": e["max_hp"]}
                                                  for i, e in enumerate(opening)]},
              {"t": "turn", "side": "player", "n": 1, "energy": 3},
              {"t": "hit", "src": "player", "dst": "NIBBIT", "dst_cid": 1, "dmg": damage,
               "blocked": blocked, "killed": killed},
              {"t": "end_turn", "side": "player", "n": 1},
              {"t": "turn", "side": "player", "n": 2, "energy": 3}, {"t": "replay_pause"}]
    for i, e in enumerate(source):
        e.update(s=i, act=1, floor=1)
    if fault == "amount":
        hit["unblocked_damage"] += 1
    elif fault == "blocked":
        hit["blocked_damage"] += 1
    elif fault == "actor":
        hit.update(actor_ref="enemy", actor_kind="MONSTER.NIBBIT", actor_is_player=False)
    elif fault == "target":
        hit["target_ref"] = hit["receiver_ref"] = "survivor"
    elif fault == "killed":
        hit["was_target_killed"] = not killed
    elif fault == "missing_hit":
        after["replay_evidence"]["creature_events"] = []
    elif fault == "old_history":
        before["replay_evidence"]["played_cards"] = [{"ref": "unconsumed"}]
    elif fault == "room":
        source[6]["floor"] = 2
    elif fault == "round":
        source[6]["n"] = 2
    elif fault == "card":
        source[5]["card"] = "STRIKE"
    elif fault == "input":
        source.insert(6, {"t": "potion_used", "id": "ENERGY_POTION", "s": 100, "act": 1, "floor": 1})
    elif fault == "terminal_without_input":
        source[6] = {"t": "combat_end", "result": "victory", "s": 6, "act": 1, "floor": 1}
    if commit:
        source[-1:] = [{"t": "combat_end", "result": "victory", "s": 8, "act": 1, "floor": 1},
                       {"t": "decision", "decision_id": 1, "s": 9, "act": 1, "floor": 1}]
        after.update(decision="reward_screen")
        after.pop("round")
        after["autospire"]["enemies"] = after["enemies"] = []
    commands = []

    class Client:
        def __init__(self, *a, **kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            pass

        def request(self, command):
            return copy.deepcopy(before)

        def submit(self, prefix, *, revision):
            commands.append(prefix)
            return copy.deepcopy(after)

    monkeypatch.setattr(execution_segment, "EngineClient", Client)
    return execution_segment._convert_segment(source, ROOT), commands


@pytest.mark.parametrize("damage,blocked,hp,killed,orb", [(1, 0, 10, False, "LIGHTNING_ORB"),
    (2, 0, 2, True, "LIGHTNING_ORB"), (0, 3, 10, False, "LIGHTNING_ORB"),
    (3, 0, 10, False, "GLASS_ORB"), (0, 0, 10, False, "LIGHTNING_ORB"), (2, 0, 10, False, None)])
def test_actual_damage_need_not_equal_nominal_orb_passive(monkeypatch, damage, blocked, hp, killed, orb):
    (result, _), commands = replay(monkeypatch, damage=damage, blocked=blocked, hp=hp, killed=killed, orb=orb)
    assert result["error"] == "validated reload boundary", result
    assert commands == [("end_turn",)]
    assert result["actions"][0]["sequence"] == 6
    assert result["actions"][0]["early_submission_sequence"] == 5
    assert result["creature_evidence"][0]["cursor"] == 1


def test_old_orb_amount_restriction_is_now_a_proved_positive(monkeypatch):
    (result, _), commands = run(monkeypatch, passive=True, fault="passive_amount")
    assert result["error"] == "validated reload boundary", result
    assert [c[0] for c in commands] == ["select_map_node", "end_turn", "end_turn"]


@pytest.mark.parametrize("fault", ["amount", "blocked", "actor", "target", "killed", "missing_hit", "old_history",
                                  "room", "round", "card", "input", "terminal_without_input"])
def test_known_future_input_never_bypasses_source_native_callback_or_boundary(monkeypatch, fault):
    (result, samples), commands = replay(monkeypatch, fault=fault)
    assert result["error"] not in {"validated reload boundary", "missing terminal"}, result
    assert samples == []
    # A recorded input may now execute before a buffered effect contradicts
    # its native result; no samples from that combat may be accepted.
    if fault in {"old_history", "room", "round", "input", "terminal_without_input"}:
        assert commands == []


def test_committed_sample_keeps_recorded_end_turn_sequence_and_pre_hit_observation(monkeypatch):
    (result, samples), commands = replay(monkeypatch, commit=True)
    assert commands == [("end_turn",)] and len(samples) == 1, result
    assert samples[0]["sequence"] == 6 and samples[0]["early_submission_sequence"] == 5
    assert samples[0]["observation"]["enemies"][0]["hp"] == 10
    assert samples[0]["action"] == ["end_turn"]


@pytest.mark.parametrize("damage", [-1, 1.0, True, None])
def test_invalid_source_damage_does_not_authorize_an_input(damage):
    logs = [{"t": "hit", "src": "player", "dmg": damage, "act": 1, "floor": 1},
            {"t": "end_turn", "side": "player", "n": 1, "s": 2, "act": 1, "floor": 1}]
    assert source_turns.lightning_turn_end_boundary(logs, 0, 1) is None


def regen_replay(monkeypatch, *, amount=5, hp=45, attack=2, fault=None, extra_heal=0, boundary='pause',
                 consecutive=False):
    before = json.loads((ROOT / 'tests/fixtures/replay/generated-card-states.json').read_text())['frames']['before']
    before.update(energy=3, round=1, hand=[])
    before['player'].update(hp=hp, max_hp=75)
    before['context'].update(act=1, floor=1, room_type='Monster')
    before['autospire'].update(cards=[], effects=[{'ref': 'regen', 'kind': 'POWER.REGEN_POWER',
        'owner': 'player', 'amount': amount, 'stack_type': 'Counter', 'power_type': 'Buff', 'stats': {}}],
        enemies=[{'ref': 'enemy', 'kind': 'MONSTER.NIBBIT', 'index': 0}],
        legal_actions=[a for a in before['autospire']['legal_actions'] if a['tokens'] == ['end_turn']])
    before['enemies'] = before['enemies'][:1]
    opening = [{'ref': 'enemy', 'kind': 'MONSTER.NIBBIT', 'hp': before['enemies'][0]['hp'],
                'max_hp': before['enemies'][0]['max_hp']}]
    before['replay_evidence'] = {'card_payment_version': 1, 'card_departure_version': 1,
        'hand_flush_version': 1, 'card_departures': [], 'hand_flushes': [], 'drawn_cards': [],
        'played_cards': [], 'generated_cards': [], 'selections': [], 'spawned_enemies': [],
        'opening_enemies': opening, 'creature_history_version': 1, 'creature_combat_ref': 'combat',
        'creature_opening_cursor': 0, 'creature_events': [], 'energy_player_ref': 'player',
        'energy_combat_ref': 'combat', 'player_hp_history_version': 1, 'player_hp_changes': []}
    after = copy.deepcopy(before)
    healed = min(hp + amount, 75)
    after['round'] = 2
    after['player']['hp'] = healed - attack + extra_heal
    after['autospire']['effects'][0]['amount'] -= 1
    power = row('power', 0, actor=None, target='player', power_kind='POWER.REGEN_POWER',
                power_ref='regen', n=-1, delta='-1', amount_after=str(amount - 1), round=1)
    native = after['replay_evidence']
    native['creature_events'] = [power]
    native['hand_flushes'] = [{'round': 1, 'departure_cursor': 0, 'play_cursor': 0,
                             'draw_cursor': 0, 'flushed': [], 'retained': []}]

    def write(cursor, old, new):
        return {'cursor': cursor, 'before': old, 'after': new, 'delta': new - old,
                'player_ref': 'player', 'player_kind': 'CHARACTER.IRONCLAD', 'act': 1, 'floor': 1,
                'room_type': 'Monster', 'room_kind': 'ENCOUNTER.TEST', 'round': 1}

    native['player_hp_changes'] = [] if healed == hp else [write(0, hp, healed)]
    source = [{'t': 'header', 'character': 'IRONCLAD', 'replay_version': 6, 'ascension': 0, 'seed': 'regen'},
        {'t': 'room', 'kind': 'combat', 'id': 'TEST'}, {'t': 'hp', 'hp': hp},
        {'t': 'combat_start', 'enemies': [{'cid': 1, 'id': 'NIBBIT', 'hp': opening[0]['hp'],
                                          'max_hp': opening[0]['max_hp']}]},
        {'t': 'turn', 'side': 'player', 'n': 1, 'energy': 3},
        {'t': 'hp', 'src': 'heal', 'd': amount, 'hp': hp + amount},
        {'t': 'hp', 'd': amount, 'hp': healed},
        {'t': 'power', 'src': 'effect', 'id': 'REGEN_POWER', 'n': -1, 'tgt': 'IRONCLAD'},
        {'t': 'end_turn', 'side': 'player', 'n': 1}, {'t': 'turn', 'side': 'enemy', 'n': 1}]
    if attack:
        native['player_hp_changes'].append(write(len(native['player_hp_changes']), healed, healed - attack))
        native['creature_events'].append(row('hit', 1, actor='enemy', target='player', receiver_ref='player',
            unblocked_damage=attack, blocked_damage=0, was_target_killed=False, card_kind=None))
        source += [{'t': 'hp', 'd': -attack, 'hp': healed - attack},
                   {'t': 'hit', 'src': 'NIBBIT', 'src_cid': 1, 'dst': 'player', 'dmg': attack,
                    'blocked': 0, 'killed': False}]
    if extra_heal:
        old = healed - attack
        native['player_hp_changes'].append(write(len(native['player_hp_changes']), old, old + extra_heal))
        source += [{'t': 'hp', 'src': 'heal', 'd': extra_heal, 'hp': old + extra_heal},
                   {'t': 'hp', 'd': extra_heal, 'hp': old + extra_heal}]
    source += [{'t': 'end_turn', 'side': 'enemy', 'n': 1},
               {'t': 'turn', 'side': 'player', 'n': 2, 'energy': 3}, {'t': 'replay_pause'}]
    responses = [after]
    if consecutive:
        source[-1:] = [{'t': 'hp', 'src': 'heal', 'd': 1, 'hp': healed + 1},
            {'t': 'hp', 'd': 1, 'hp': healed + 1},
            {'t': 'power', 'src': 'effect', 'id': 'REGEN_POWER', 'n': -1, 'tgt': 'IRONCLAD'},
            {'t': 'end_turn', 'side': 'player', 'n': 2}, {'t': 'turn', 'side': 'enemy', 'n': 2},
            {'t': 'end_turn', 'side': 'enemy', 'n': 2},
            {'t': 'turn', 'side': 'player', 'n': 3, 'energy': 3}, {'t': 'replay_pause'}]
        second = copy.deepcopy(after)
        second.update(round=3)
        second['player']['hp'] = healed + 1
        second['autospire']['effects'] = []
        second['replay_evidence']['creature_events'].append({**power, 'cursor': 1, 'round': 2, 'amount_after': '0'})
        second['replay_evidence']['player_hp_changes'].append({**write(1, healed, healed + 1), 'round': 2})
        second['replay_evidence']['hand_flushes'].append({**native['hand_flushes'][0], 'round': 2})
        responses.append(second)
    if boundary == 'end':
        source[-1] = {'t': 'end', 'capture_status': 'left_run'}
    elif boundary == 'next_input':
        source[-1] = {'t': 'end_turn', 'side': 'player', 'n': 2}
    if fault == 'callback_hp':
        source[6]['hp'] += 1
    elif fault == 'callback_delta':
        source[6]['d'] += 1
    elif fault == 'proposal':
        source[5]['hp'] += 1
    elif fault == 'input':
        source.insert(8, {'t': 'potion_used', 'id': 'ENERGY_POTION'})
    elif fault == 'room':
        source[8]['floor'] = 2
    elif fault == 'round':
        source[8]['n'] = 2
    elif fault == 'source_round':
        source[4]['n'] = 2
    elif fault == 'power_source':
        source[7]['src'] = 'player'
    elif fault == 'old_history':
        before['replay_evidence']['played_cards'] = [{'ref': 'unconsumed'}]
    elif fault == 'old_selection':
        before['replay_evidence']['selections'] = [{'ref': 'unconsumed'}]
    elif fault == 'old_flush':
        before['replay_evidence']['hand_flushes'] = [{'round': 0}]
    elif fault == 'pending_energy_set':
        before['replay_evidence'].update(energy_history_version=1, pending_energy_sets=[42])
    elif fault == 'foreign_regen':
        before['autospire']['effects'][0]['owner'] = 'enemy'
    elif fault == 'duplicate_regen':
        before['autospire']['effects'].append(copy.deepcopy(before['autospire']['effects'][0]))
    elif fault == 'power_kind':
        power['power_kind'] = 'POWER.STRENGTH_POWER'
    elif fault == 'power_ref':
        power['power_ref'] = 'other'
    elif fault == 'power_amount':
        power['amount_after'] = str(amount)
    elif fault == 'power_round':
        power['round'] = 2
    elif fault == 'hp_ref':
        native['player_hp_changes'][0]['player_ref'] = 'foreign'
    elif fault == 'hp_round':
        native['player_hp_changes'][0]['round'] = 2
    elif fault == 'hp_floor':
        native['player_hp_changes'][0]['floor'] = 2
    elif fault == 'hp_kind':
        native['player_hp_changes'][0]['player_kind'] = 'CHARACTER.SILENT'
    elif fault == 'hp_actual':
        native['player_hp_changes'][0]['after'] += 1
    elif fault == 'max_changed':
        after['player']['max_hp'] += 1
    elif fault == 'no_hp_capability':
        before['replay_evidence'].pop('player_hp_history_version')
    elif fault == 'no_hp_write':
        native['player_hp_changes'] = []
    elif fault == 'hidden_net_zero':
        native['player_hp_changes'] += [write(len(native['player_hp_changes']), after['player']['hp'],
                                             after['player']['hp'] - 2),
                                         write(len(native['player_hp_changes']) + 1, after['player']['hp'] - 2,
                                               after['player']['hp'])]
    elif fault == 'missing_damage_hp':
        source = [e for e in source if not (e['t'] == 'hp' and e.get('d', 0) < 0)]
    elif fault == 'duplicate_callback':
        source.insert(7, copy.deepcopy(source[6]))
    elif fault == 'seq_alias':
        source[7]['s'] = 6
    elif fault == 'missing_callback':
        source.pop(6)
    elif fault == 'extra_heal_overproposal':
        extra = next(i for i, event in enumerate(source) if i > 5 and event.get('src') == 'heal')
        source[extra]['d'] = 999
        source[extra]['hp'] = healed - attack + 999
        source[extra + 1]['d'] = 999
    elif fault == 'consecutive_wrong_round':
        next(event for event in source if event.get('t') == 'turn'
             and event.get('side') == 'player' and event.get('n') == 2)['n'] = 3
    elif fault == 'consecutive_unmatched_history':
        native['selections'] = [{'ref': 'unconsumed'}]
    elif fault == 'consecutive_hidden_hp':
        native['player_hp_changes'] += [write(1, healed, healed - 1), write(2, healed - 1, healed)]
    elif fault == 'consecutive_missing_endturn':
        source = [event for event in source if not (event.get('t') == 'end_turn'
                   and event.get('side') == 'player' and event.get('n') == 1)]
    for i, event in enumerate(source):
        event.setdefault('s', i)
        event.setdefault('act', 1)
        event.setdefault('floor', 1)
    commands = []

    class Client:
        def __init__(self, *a, **kw):
            pass
        def __enter__(self):
            return self
        def __exit__(self, *a):
            pass
        def request(self, command):
            return copy.deepcopy(before)
        def submit(self, prefix, *, revision):
            commands.append(prefix)
            return copy.deepcopy(responses[len(commands) - 1])

    monkeypatch.setattr(execution_segment, 'EngineClient', Client)
    return execution_segment._convert_segment(source, ROOT), commands


@pytest.mark.parametrize('amount,hp,attack', [(1, 45, 0), (5, 45, 2), (7, 73, 0)])
def test_regen_pair_precedes_one_true_end_turn_and_preserves_source_sequence(monkeypatch, amount, hp, attack):
    (result, _), commands = regen_replay(monkeypatch, amount=amount, hp=hp, attack=attack)
    assert result['error'] == 'validated reload boundary', result
    assert commands == [('end_turn',)]
    assert result['actions'][0]['sequence'] == 8
    assert result['actions'][0]['early_submission_sequence'] == 5
    assert result['checks']['native_turn_end_player_hp_write'] == 1 + bool(attack)
    assert result['checks']['native_turn_end_heal_callback'] == 1
    assert result['creature_evidence'][0]['cursor'] == 1 + bool(attack)


def test_all_actual_heals_and_damage_after_end_turn_require_source_pairs(monkeypatch):
    (result, _), commands = regen_replay(monkeypatch, extra_heal=3)
    assert result['error'] == 'validated reload boundary', result
    assert commands == [('end_turn',)]
    assert result['checks']['native_turn_end_player_hp_write'] == 3
    assert result['checks']['native_turn_end_heal_callback'] == 2


@pytest.mark.parametrize('fault', ['callback_hp', 'callback_delta', 'proposal', 'input', 'room', 'round',
    'source_round', 'power_source', 'old_history', 'power_kind', 'power_ref', 'power_amount', 'power_round',
    'hp_ref', 'hp_round', 'hp_floor', 'hp_kind', 'hp_actual', 'max_changed', 'no_hp_capability',
    'no_hp_write', 'missing_damage_hp', 'duplicate_callback', 'seq_alias', 'missing_callback',
    'old_selection', 'old_flush', 'pending_energy_set', 'foreign_regen', 'duplicate_regen'])
def test_regen_requires_exact_old_state_source_pair_and_actual_hp_power_evidence(monkeypatch, fault):
    (result, samples), commands = regen_replay(monkeypatch, fault=fault)
    assert result['error'] not in {'validated reload boundary', 'missing terminal', 'not terminal'}, result
    assert samples == []
    if fault in {'proposal', 'callback_delta', 'input', 'room', 'round', 'source_round', 'power_source',
                 'old_history', 'no_hp_capability', 'duplicate_callback', 'seq_alias', 'missing_callback',
                 'old_selection', 'old_flush', 'pending_energy_set', 'foreign_regen', 'duplicate_regen'}:
        assert commands == []
    else:
        assert commands == [('end_turn',)]


@pytest.mark.parametrize('boundary', ['pause', 'end', 'next_input'])
def test_hidden_negative_positive_hp_cycle_cannot_cross_a_boundary(monkeypatch, boundary):
    (result, samples), commands = regen_replay(monkeypatch, attack=0, fault='hidden_net_zero', boundary=boundary)
    assert result['error'] == 'unmatched native passive player HP', result
    assert commands == [('end_turn',)] and samples == []


def test_full_hp_noop_regen_remains_unsupported_without_a_write(monkeypatch):
    (result, samples), commands = regen_replay(monkeypatch, hp=75, attack=0)
    assert result['error'] == 'passive Regen has no actual HP write', result
    assert commands == [('end_turn',)] and samples == []


@pytest.mark.parametrize('fault', [None, 'extra_heal_overproposal'])
def test_only_first_independently_bound_regen_request_can_explain_clamp(monkeypatch, fault):
    (result, samples), commands = regen_replay(monkeypatch, amount=2, hp=70, attack=0,
                                              extra_heal=3, fault=fault)
    assert commands == [('end_turn',)]
    if fault is None:
        assert result['error'] == 'validated reload boundary', result
        assert result['checks']['native_turn_end_player_hp_write'] == 2
    else:
        assert result['error'] == 'turn-end healing proposal mismatch', result
        assert samples == []


def test_a_drained_verified_new_player_turn_allows_next_regen_without_other_input(monkeypatch):
    (result, _), commands = regen_replay(monkeypatch, amount=2, hp=45, attack=0, consecutive=True)
    assert result['error'] == 'validated reload boundary', result
    assert commands == [('end_turn',), ('end_turn',)]
    assert [action['sequence'] for action in result['actions']] == [8, 15]
    assert [action['early_submission_sequence'] for action in result['actions']] == [5, 12]
    assert result['checks']['native_turn_end_player_hp_write'] == 2
    assert result['checks']['native_regen_passive_turn_end'] == 2


@pytest.mark.parametrize('fault', ['consecutive_wrong_round', 'consecutive_unmatched_history',
                                  'consecutive_hidden_hp', 'consecutive_missing_endturn'])
def test_next_regen_never_retires_unverified_prior_turn_or_histories(monkeypatch, fault):
    (result, samples), commands = regen_replay(monkeypatch, amount=2, hp=45, attack=0,
                                              consecutive=True, fault=fault)
    assert result['error'] not in {'validated reload boundary', 'missing terminal'}, result
    assert samples == []
    assert commands == ([] if fault == 'consecutive_missing_endturn' else [('end_turn',)])
