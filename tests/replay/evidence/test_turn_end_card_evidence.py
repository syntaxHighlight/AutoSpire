"""Actual turn-end pile writes and original typed completion are independent proof."""
import json
import os
import re
import subprocess
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient
from autospire.game.observation import ObservationAdapter

ROOT = Path(__file__).parents[3]


@pytest.fixture(scope='module')
def engine():
    if not os.environ.get('AUTOSPIRE_ENGINE'):
        pytest.skip('requires isolated turn-end-card-evidence engine')
    return Path(os.environ['AUTOSPIRE_ENGINE']).resolve()


def begin(client, *, enabled=True, deck=('INFECTION', 'INFECTION', 'BASH'), potions=(), hp=80):
    client.request({'cmd': 'start_run', 'character': 'Ironclad', 'seed': 'turn-end-card-evidence',
                    'replay_evidence': enabled})
    client.request({'cmd': 'set_player', 'hp': hp, 'max_hp': 80, 'deck': list(deck),
                    'potions': list(potions)})
    return client.request({'cmd': 'enter_room', 'type': 'combat', 'encounter': 'GREMLIN_MERC_NORMAL'})


def submit(client, state, *tokens):
    return client.submit(tokens, revision=ActionSpace.from_response(state).revision)


def assert_completed(state, refs, *, count=2):
    evidence = state['replay_evidence']
    rows = evidence['turn_end_card_events']
    assert evidence['turn_end_card_history_version'] == 4
    assert evidence['pending_turn_end_cards'] == []
    assert [r['cursor'] for r in rows] == list(range(len(rows)))
    groups = defaultdict(list)
    for row in rows:
        groups[row['operation_id']].append(row)
        assert row['combat_ref'] == evidence['turn_end_card_combat_ref']
        assert row['player_ref'] == row['card_owner_ref'] == evidence['turn_end_card_player_ref']
    assert len(groups) == count
    assert {r['card_ref'] for r in rows} == refs
    for entries in groups.values():
        assert [r['stage'] for r in entries] == ['authorized', 'to_play_receipt', 'to_play_completed',
                                                 'to_result_receipt', 'to_result_completed', 'operation_completed']
        assert entries[1]['destination'] == 'Play' and entries[3]['destination'] == 'Discard'
        assert entries[2]['result_old_pile'] == 'Hand' and entries[4]['result_old_pile'] == 'Play'
        assert entries[2]['receipt_cursor'] == entries[1]['cursor']
        assert entries[4]['receipt_cursor'] == entries[3]['cursor']
        assert entries[2]['result_success'] is entries[4]['result_success'] is True
        assert [r['caused_by_ethereal'] for r in entries] == [None, None, None, False, False, False]
        completion = entries[-1]
        assert completion['first_cursor'] == entries[0]['cursor']
        assert completion['disposition'] == 'transferred' and completion['target_pile'] == 'Discard'
        assert completion['play_cancelled'] is False
    return rows


@pytest.mark.integration
def test_two_actual_infections_complete_before_actual_flush_without_paid_play(engine):
    with EngineClient(engine, allow_debug=True) as client:
        before = begin(client)
        cards = before['autospire']['cards']
        infections = {c['ref'] for c in cards if c['zone'] == 'hand' and c['kind'] == 'CARD.INFECTION'}
        bash = next(c['ref'] for c in cards if c['zone'] == 'hand' and c['kind'] == 'CARD.BASH')
        after = submit(client, before, 'end_turn')
        rows = assert_completed(after, infections)
        ev = after['replay_evidence']
        assert len(rows) == ev['hand_flushes'][0]['turn_end_card_cursor'] == 12
        assert {c['ref'] for c in ev['hand_flushes'][0]['flushed']} == {bash}
        assert ev['card_departures'] == ev['played_cards'] == []
        hits = [r for r in ev['player_damage_received'] if r['card_kind'] == 'CARD.INFECTION']
        assert {r['card_ref'] for r in hits} == infections and len(hits) == 2
        assert all(r['unblocked_damage'] == 3 for r in hits)
        assert all(r['round'] == 1 for r in rows)
        # Later upgrade/model changes cannot rewrite a frozen prior record.
        after2 = submit(client, after, 'end_turn')
        assert after2['replay_evidence']['turn_end_card_events'][:len(rows)] == rows


@pytest.mark.integration
def test_actual_beckon_non_ethereal_transfer(engine):
    with EngineClient(engine, allow_debug=True) as client:
        before = begin(client, deck=('BECKON', 'BASH'))
        beckon = {c['ref'] for c in before['autospire']['cards'] if c['zone'] == 'hand' and c['kind'] == 'CARD.BECKON'}
        after = submit(client, before, 'end_turn')
        assert_completed(after, beckon, count=1)


@pytest.mark.integration
def test_potion_version_two_freezes_twelfth_cursor_at_actual_completion(engine):
    with EngineClient(engine, allow_debug=True) as client:
        before = begin(client, potions=('ENERGY_POTION',))
        after = submit(client, before, 'end_turn')
        potion = after['autospire']['potions'][0]['ref']
        after = submit(client, after, 'use_potion', potion)
        ev = after['replay_evidence']
        marker = ev['potion_uses'][-1]
        assert ev['potion_use_history_version'] in (2, 3)
        if ev['potion_use_history_version'] == 3:
            assert marker['blocked_auto_combat_ref'] == marker['creature_combat_ref'] == ev['blocked_auto_combat_ref']
            assert marker['blocked_auto_cursor'] == len(ev['blocked_auto_events'])
            assert marker['blocked_auto_pending'] == []
        assert marker['turn_end_card_cursor'] == len(ev['turn_end_card_events']) == 12
        assert marker['turn_end_card_combat_ref'] == ev['turn_end_card_combat_ref']
        old_marker = dict(marker)
        after = submit(client, after, 'end_turn')
        assert after['replay_evidence']['potion_uses'][-1] == old_marker
        assert len(after['replay_evidence']['turn_end_card_events']) > marker['turn_end_card_cursor']


@pytest.mark.integration
def test_capability_off_and_policy_observation_never_include_private_stream(engine):
    states = []
    for enabled in (False, True):
        with EngineClient(engine, allow_debug=True) as client:
            before = begin(client, enabled=enabled)
            after = submit(client, before, 'end_turn')
            encoded = ObservationAdapter(game_build='24724944', ascension=0).encode(after)
            assert 'turn_end_card' not in json.dumps(asdict(encoded), default=str)
            assert ('replay_evidence' in after) is enabled
            states.append(after)
    # Exact raw model observations contain ephemeral object refs. Policy encodings
    # compare gameplay state without these private identities.
    def public(state):
        def clean(v):
            if isinstance(v, dict):
                return {k: clean(value) for k, value in v.items() if k not in {'ref', 'revision', 'legal_actions'}}
            if isinstance(v, list):
                return [clean(value) for value in v]
            if isinstance(v, str) and re.fullmatch(r'[0-9a-f]{32}', v):
                return '<instance>'
            return v
        return clean({k: v for k, v in state.items() if k != 'replay_evidence'})
    assert public(states[0]) == public(states[1])


@pytest.fixture(scope='module')
def harness(engine, tmp_path_factory):
    root = tmp_path_factory.mktemp('turn-end-receipts')
    binaries = {}

    def build(target_engine):
        if target_engine in binaries:
            return binaries[target_engine]
        target_root = root / str(len(binaries))
        target_root.mkdir()
        native = target_engine / 'src/Sts2Headless/bin/Debug/net9.0'
        refs = {'Sts2Headless': native / 'Sts2Headless.dll', 'GodotSharp': native / 'GodotSharp.dll',
                'sts2': target_engine / 'lib/sts2.dll', '0Harmony': target_engine / 'lib/0Harmony.dll'}
        project = target_root / 'turn-end-receipts.csproj'
        project.write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
            '<TargetFramework>net9.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings>'
            '</PropertyGroup><ItemGroup>' + ''.join(
                f'<Reference Include="{name}"><HintPath>{path.resolve()}</HintPath></Reference>'
                for name, path in refs.items()) + '</ItemGroup></Project>')
        # Compile the same scenario against each engine's actual public ABI.
        (target_root / 'Program.cs').write_text(HARNESS)
        built = subprocess.run(['dotnet', 'build', str(project), '--nologo', '-v:q'], cwd=target_engine,
                               capture_output=True, text=True, timeout=60)
        assert built.returncode == 0, built.stdout + built.stderr
        binary = target_root / 'bin/Debug/net9.0/turn-end-receipts.dll'
        binaries[target_engine] = binary
        return binary

    def run(mode, *, baseline=None):
        target_engine = baseline or engine
        binary = build(target_engine)
        result = subprocess.run([os.environ.get('AUTOSPIRE_DOTNET', 'dotnet'),
            str(binary), str(target_engine), mode], cwd=target_engine,
            capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
        return json.loads(next(line for line in result.stdout.splitlines() if line.startswith('{')))
    return run


@pytest.mark.integration
@pytest.mark.parametrize('mode', ['bare_other', 'nested_other', 'redirect', 'remove_bare', 'throw_after_write',
                                  'no_receipt', 'wrong_card', 'wrong_old', 'wrong_target', 'false_result',
                                  'wrong_round', 'late_pending', 'duplicate_authorization', 'not_in_hand'])
def test_bad_or_incomplete_native_transfers_remain_explicit_blockers(harness, mode):
    output = harness(mode)
    ev = output['evidence']
    assert ev['pending_turn_end_cards'], output
    assert any(row['stage'] == 'fault' for row in ev['turn_end_card_events']), output
    assert not any(row['stage'] == 'to_result_completed' and row['operation_id'] == 1
                   for row in ev['turn_end_card_events']), output
    assert output['checkpoint_rejected'] is True
    assert output['checkpoint_error'] == 'Replay checkpoint has pending turn-end card transfer'


@pytest.mark.integration
def test_suspended_native_task_is_unwrapped_pending_and_later_completes(harness):
    output = harness('pending')
    assert output['same_native_task'] is True and output['pending_before'] is True
    assert output['checkpoint_rejected'] is True
    assert output['checkpoint_error'] == 'Replay checkpoint has pending turn-end card transfer'
    assert output['evidence']['pending_turn_end_cards'] == []
    assert [r['stage'] for r in output['evidence']['turn_end_card_events']] == [
        'authorized', 'to_play_receipt', 'to_play_completed', 'to_result_receipt', 'to_result_completed', 'operation_completed']


@pytest.mark.integration
def test_foreign_direct_stage_cannot_borrow_current_card_authorization(harness):
    output = harness('foreign')
    assert output['evidence']['turn_end_card_events'] == []
    assert output['evidence']['pending_turn_end_cards'] == []


@pytest.mark.integration
def test_normal_native_serialized_rng_odds_bags_are_unchanged_when_evidence_off(harness):
    off, on = harness('off'), harness('on')
    # Native time bookkeeping is wall clock dependent, never gameplay RNG.
    for field in ('save_time', 'start_time', 'run_time'):
        off['native_save'].pop(field, None)
        on['native_save'].pop(field, None)
    assert off['native_save'] == on['native_save']
    assert isinstance(on['native_save']['rng']['rngs']['up_front'], dict)
    assert on['native_save']['rng']['rngs']['up_front']  # actual serialized state, not empty fields


@pytest.mark.integration
def test_new_receipt_hooks_preserve_frozen_native_rng_odds_bags_and_effects(harness):
    baseline = ROOT / '.local/diagnostics/replay-iteration-4/checkpoint-engine'
    if not baseline.exists():
        pytest.skip('requires frozen pre-slice native checkpoint engine')
    old = harness('on', baseline=baseline)
    new = harness('on')
    for value in (old, new):
        for field in ('save_time', 'start_time', 'run_time'):
            value['native_save'].pop(field, None)
    assert old['native_save'] == new['native_save']


@pytest.mark.integration
def test_actual_decay_exhaust_receipt_and_nullable_completion_precede_flush(harness):
    # Controlled native fixture adds Ethereal to DECAY, matching the real source's
    # HEXED affliction; the actual full native end_turn performs all transfers.
    output = harness('ethereal_full_turn')
    before, after = output['initial_state'], output['final_state']
    cards = before['autospire']['cards']
    decay = next(c['ref'] for c in cards if c['zone'] == 'hand' and c['kind'] == 'CARD.DECAY')
    bash = next(c['ref'] for c in cards if c['zone'] == 'hand' and c['kind'] == 'CARD.BASH')
    ev = after['replay_evidence']
    assert ev['turn_end_card_history_version'] == 4 and ev['pending_turn_end_cards'] == []
    rows = [r for r in ev['turn_end_card_events'] if r['card_ref'] == decay]
    assert [r['stage'] for r in rows] == ['authorized', 'to_play_receipt', 'to_play_completed',
                                         'to_result_receipt', 'to_result_completed', 'operation_completed']
    assert [r['caused_by_ethereal'] for r in rows] == [None, None, None, True, True, True]
    receipt, completed = rows[3:5]
    assert receipt['destination'] == 'Exhaust' and receipt['position'] == 'Bottom'
    assert receipt['skip_visuals'] is True
    assert completed['receipt_cursor'] == receipt['cursor']
    assert completed['result_success'] is True
    assert completed['result_old_pile'] == 'Play' and completed['result_target_pile'] == 'Exhaust'
    assert rows[-1]['target_pile'] == 'Exhaust' and rows[-1]['caused_by_ethereal'] is True
    assert rows[-1]['disposition'] == 'transferred' and rows[-1]['first_cursor'] == rows[0]['cursor']
    assert len(ev['turn_end_card_events']) == ev['hand_flushes'][0]['turn_end_card_cursor'] == 6
    assert {c['ref'] for c in ev['hand_flushes'][0]['flushed']} == {bash}
    departure = [r for r in ev['card_departures'] if r['ref'] == decay]
    assert len(departure) == 1 and departure[0]['event'] == 'exhaust'
    assert ev['played_cards'] == []
    damage = [r for r in ev['player_damage_received'] if r['card_ref'] == decay]
    assert len(damage) == 1 and damage[0]['unblocked_damage'] == 2


@pytest.mark.integration
@pytest.mark.parametrize('mode', ['ethereal_null', 'ethereal_no_receipt', 'ethereal_wrong_card',
                                  'ethereal_wrong_old', 'ethereal_wrong_target', 'ethereal_false_result',
                                  'ethereal_wrong_cause', 'ethereal_wrong_skip', 'ethereal_nested_other',
                                  'ethereal_nested_same', 'ethereal_throw_after_write',
                                  'ethereal_fault_after_exhaust', 'ethereal_wrong_round', 'ethereal_late_pending'])
def test_ethereal_unproven_or_foreign_completion_never_borrows_authorization(harness, mode):
    output = harness(mode)
    ev = output['evidence']
    assert ev['pending_turn_end_cards'] and any(r['stage'] == 'fault' for r in ev['turn_end_card_events'])
    assert not any(r['stage'] == 'to_result_completed' for r in ev['turn_end_card_events'])
    assert output['checkpoint_rejected'] is True


@pytest.mark.integration
def test_ethereal_original_exhaust_task_pending_until_actual_hook_completion(harness):
    output = harness('ethereal_pending')
    assert output['pending_before'] and output['checkpoint_rejected']
    before = output['evidence_before']
    assert before['pending_turn_end_cards']
    assert not any(r['stage'] == 'operation_completed' for r in before['turn_end_card_events'])
    assert [r['stage'] for r in before['turn_end_card_events']] == [
        'authorized', 'to_play_receipt', 'to_play_completed', 'to_result_receipt']
    ev = output['evidence']
    assert ev['pending_turn_end_cards'] == []
    assert ev['turn_end_card_events'][-1]['stage'] == 'operation_completed'
    assert ev['turn_end_card_events'][-1]['caused_by_ethereal'] is True
    assert output['same_native_exhaust_task'] is True


@pytest.mark.integration
def test_ethereal_evidence_preserves_native_rng_odds_bags_and_private_off(harness):
    off, on = harness('ethereal_full_turn_off'), harness('ethereal_full_turn')
    assert off['evidence'] is None
    for value in (off, on):
        for field in ('save_time', 'start_time', 'run_time'):
            value['native_save'].pop(field, None)
    assert off['native_save'] == on['native_save']
    assert 'turn_end_card' not in json.dumps(asdict(
        ObservationAdapter(game_build='24724944', ascension=0).encode(on['final_state'])), default=str)
    baseline = ROOT / '.local/diagnostics/replay-iteration-4/turn-end-card-evidence-engine'
    if baseline.exists():
        old = harness('ethereal_full_turn', baseline=baseline)
        for field in ('save_time', 'start_time', 'run_time'):
            old['native_save'].pop(field, None)
        assert old['native_save'] == on['native_save']


@pytest.mark.integration
def test_actual_fatal_toxic_and_later_card_have_branch_proven_cancellation(engine):
    with EngineClient(engine, allow_debug=True) as client:
        before = begin(client, hp=6, deck=('TOXIC', 'TOXIC', 'TOXIC', 'BASH'))
        after = submit(client, before, 'end_turn')
        assert after['decision'] == 'game_over' and after['player']['hp'] == 0
        ev = after['replay_evidence']
        assert ev['turn_end_card_history_version'] == 4
        assert len(ev['pending_turn_end_cards']) == 2
        assert {x['status'] for x in ev['pending_turn_end_cards']} == {'ending_cancelled'}
        rows = ev['turn_end_card_events']
        assert not any(row['stage'] == 'fault' for row in rows)
        groups = defaultdict(list)
        for row in rows:
            groups[row['ordinal']].append(row)
        assert [x['stage'] for x in groups[0]] == [
            'authorized', 'to_play_receipt', 'to_play_completed', 'to_result_receipt', 'to_result_completed', 'operation_completed']
        assert [x['stage'] for x in groups[1]] == [
            'authorized', 'to_play_receipt', 'to_play_completed',
            'to_result_ending_cancel_receipt', 'to_result_cancelled', 'operation_completed']
        assert [x['stage'] for x in groups[2]] == [
            'authorized', 'to_play_ending_cancel_receipt', 'to_play_cancelled',
            'to_result_ending_cancel_receipt', 'to_result_cancelled', 'operation_completed']
        for group in (groups[1], groups[2]):
            assert group[-1]['disposition'] == 'ending_cancelled' and group[-1]['target_pile'] is None
            assert group[-1]['first_cursor'] == group[0]['cursor']
            assert group[-1]['play_cancelled'] is (group is groups[2])
            for receipt, completion in zip(group, group[1:]):
                if not receipt['stage'].endswith('ending_cancel_receipt'):
                    continue
                assert receipt['cancellation_reason'] == 'game_ending'
                assert receipt['native_is_ending'] is True
                assert receipt['position'] == 'Bottom'
                assert receipt['skip_visuals'] is receipt['stage'].startswith('to_result')
                assert completion['receipt_cursor'] == receipt['cursor']
                assert completion['result_success'] is False
                assert completion['result_old_pile'] is None and completion['result_target_pile'] == 'None'
                assert completion['cancellation_reason'] is completion['native_is_ending'] is None
        damage = [x for x in ev['player_damage_received'] if x['card_kind'] == 'CARD.TOXIC']
        assert [(x['unblocked_damage'], x['overkill_damage'], x['was_target_killed']) for x in damage] == [
            (5, 0, False), (1, 4, True)]
        assert [x['card_ref'] for x in damage] == [groups[i][0]['card_ref'] for i in (0, 1)]


@pytest.mark.integration
@pytest.mark.parametrize('mode', ['terminal_no_guard', 'terminal_wrong_card', 'terminal_wrong_target',
                                  'terminal_wrong_skip', 'terminal_wrong_task', 'terminal_native_fault',
                                  'terminal_nested_same', 'terminal_nested_other', 'terminal_physical_conflict',
                                  'terminal_result_card', 'terminal_result_old', 'terminal_result_target',
                                  'terminal_result_success', 'terminal_result_modifiers',
                                  'terminal_guard_round', 'terminal_result_round'])
def test_terminal_false_or_foreign_results_cannot_claim_ending_cancellation(harness, mode):
    output = harness(mode)
    ev = output['evidence']
    assert ev['pending_turn_end_cards'] and all(x['status'] == 'failed' for x in ev['pending_turn_end_cards'])
    assert any(row['stage'] == 'fault' for row in ev['turn_end_card_events'])
    assert not any(row['stage'] in ('to_play_cancelled', 'to_result_cancelled') for row in ev['turn_end_card_events'])
    assert output['checkpoint_rejected'] is True


@pytest.mark.integration
def test_terminal_cancelled_disposition_still_rejects_checkpoint_and_preserves_old_native(harness):
    on, off = harness('terminal_full_turn'), harness('terminal_full_turn_off')
    assert on['evidence']['pending_turn_end_cards'] == [{'operation_id': 1, 'status': 'ending_cancelled'}]
    assert on['checkpoint_rejected'] is True
    assert on['checkpoint_error'] == 'Replay checkpoint has pending turn-end card transfer'
    assert off['evidence'] is None
    baseline = ROOT / '.local/diagnostics/replay-iteration-4/turn-end-ethereal-engine'
    old = harness('terminal_full_turn', baseline=baseline)
    for value in (on, off, old):
        for field in ('save_time', 'start_time', 'run_time'):
            value['native_save'].pop(field, None)
    assert on['native_save'] == off['native_save'] == old['native_save']
    def public(value):
        if isinstance(value, dict):
            return {k: public(v) for k, v in value.items() if k not in ('replay_evidence', 'ref', 'revision', 'legal_actions')}
        if isinstance(value, list):
            return [public(v) for v in value]
        if isinstance(value, str) and re.fullmatch(r'[0-9a-f]{32}', value):
            return '<instance>'
        return value
    assert public(on['final_state']) == public(off['final_state']) == public(old['final_state'])


@pytest.mark.integration
@pytest.mark.parametrize('mode', ['outer_null', 'outer_wrong_card', 'outer_wrong_old',
                                  'outer_wrong_target', 'outer_false', 'outer_modifiers', 'outer_fault'])
def test_actual_outer_task_result_and_fault_cannot_be_replaced_by_inner_success(harness, mode):
    output = harness(mode)
    evidence = output['evidence']
    assert any(r['stage'] == 'to_result_completed' for r in evidence['turn_end_card_events'])
    assert not any(r['stage'] == 'operation_completed' for r in evidence['turn_end_card_events'])
    assert evidence['pending_turn_end_cards'] == [{'operation_id': 1, 'status': 'failed'}]
    assert output['checkpoint_rejected'] is True
    assert output['faulted'] is (mode == 'outer_fault')


HARNESS = r'''
using System.Reflection;
using System.Runtime.Loader;
using System.Text.Json;
using HarmonyLib;
using Sts2Headless;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
class Probe {
    static string mode;
    static bool used;
    static TaskCompletionSource held = new();
    static Task originalPlay;
    static Task originalExhaust;
    static bool sameExhaustAwaiter;
    static bool sameNativeWait;
    static bool TerminalAdd(CardModel __0, ref CardPile __1, ref bool __4, ref Task<CardPileAddResult> __result) {
        if (!CombatManager.Instance.IsEnding) return true;
        if (mode == "terminal_native_fault") { __result = Task.FromException<CardPileAddResult>(new InvalidOperationException("native add")); return false; }
        if (mode == "terminal_no_guard") { __result = Task.FromResult(new CardPileAddResult {cardAdded=__0, success=false}); return false; }
        if (mode == "terminal_wrong_target") __1 = __0.Owner.PlayerCombatState.PlayPile;
        if (mode == "terminal_wrong_skip") __4 = false;
        return true;
    }
    static void TerminalCard(ref CardModel __0) {
        if (mode == "terminal_wrong_card" && CombatManager.Instance.IsEnding) __0 = other;
    }
    static void TerminalAwaiter(ref System.Runtime.CompilerServices.TaskAwaiter<CardPileAddResult> __0, CardModel __1, bool __2) {
        if (mode == "terminal_wrong_task" && !__2 && CombatManager.Instance.IsEnding)
            __0 = Task.FromResult(new CardPileAddResult {cardAdded=__1, success=false}).GetAwaiter();
    }
    static void TerminalResult(ref Task<CardPileAddResult> __result) {
        if (!CombatManager.Instance.IsEnding || !__result.IsCompletedSuccessfully) return;
        var result = __result.Result;
        if (mode == "terminal_result_card") result.cardAdded = other;
        if (mode == "terminal_result_old") result.oldPile = other.Owner.PlayerCombatState.PlayPile;
        if (mode == "terminal_result_target") result.targetPile = PileType.Discard;
        if (mode == "terminal_result_success") result.success = true;
        if (mode == "terminal_result_modifiers") result.modifyingModels = new List<AbstractModel>{ModelDb.Power<MegaCrit.Sts2.Core.Models.Powers.StrengthPower>()};
        if (mode == "terminal_result_round") typeof(CombatState).GetProperty("RoundNumber")!.GetSetMethod(true)!.Invoke(combat,new object[]{999});
        if (mode.StartsWith("terminal_result_")) __result = Task.FromResult(result);
    }
    static void EndingCallback(bool __result) {
        if (!__result || used || mode is not ("terminal_nested_same" or "terminal_nested_other" or "terminal_physical_conflict" or "terminal_guard_round")) return;
        used = true;
        if (mode == "terminal_guard_round") { typeof(CombatState).GetProperty("RoundNumber")!.GetSetMethod(true)!.Invoke(combat,new object[]{999}); return; }
        if (mode == "terminal_physical_conflict") {
            card.RemoveFromCurrentPile(); card.Owner.PlayerCombatState.DiscardPile.AddInternal(card); return;
        }
        CardPileCmd.Add(mode == "terminal_nested_same" ? card : other, card.Owner.PlayerCombatState.DiscardPile,
            skipVisuals:true).GetAwaiter().GetResult();
    }
    static void BadOuter(ref Task<CardPileAddResult?> __result) {
        if (!mode.StartsWith("outer_") || !__result.IsCompletedSuccessfully) return;
        if (mode == "outer_fault") {
            __result = Task.FromException<CardPileAddResult?>(new InvalidOperationException("after inner completion")); return;
        }
        if (mode == "outer_null") { __result = Task.FromResult<CardPileAddResult?>(null); return; }
        var value = __result.Result.Value;
        if (mode == "outer_wrong_card") value.cardAdded = other;
        if (mode == "outer_wrong_old") value.oldPile = card.Owner.PlayerCombatState.Hand;
        if (mode == "outer_wrong_target") value.targetPile = PileType.Draw;
        if (mode == "outer_false") value.success = false;
        if (mode == "outer_modifiers") value.modifyingModels = new List<AbstractModel>{ModelDb.Power<MegaCrit.Sts2.Core.Models.Powers.StrengthPower>()};
        __result = Task.FromResult<CardPileAddResult?>(value);
    }
    static void OriginalPlay(Task __result) => originalPlay = __result;
    static void NativeWait(Task __2) => sameNativeWait = ReferenceEquals(__2, originalPlay);
    static void OriginalExhaust(Task __result) => originalExhaust = __result;
    static void ExactExhaustAwaiter(object __instance, MethodBase __originalMethod) {
        var field = __originalMethod.DeclaringType.GetFields(BindingFlags.Instance|BindingFlags.Public|BindingFlags.NonPublic)
            .Single(f => f.FieldType == typeof(System.Runtime.CompilerServices.TaskAwaiter<CardPileAddResult?>));
        var value = field.GetValue(__instance);
        var task = typeof(System.Runtime.CompilerServices.TaskAwaiter<CardPileAddResult?>)
            .GetField("m_task", BindingFlags.Instance|BindingFlags.NonPublic).GetValue(value);
        if (task != null) sameExhaustAwaiter = ReferenceEquals(task, originalExhaust);
    }
    static CardModel card, other;
    static ICombatState combat;
    static readonly BindingFlags priv = BindingFlags.Instance | BindingFlags.NonPublic;
    static void Main(string[] args) {
        AssemblyLoadContext.Default.Resolving += (ctx, name) => {
            var path = Path.Combine(args[0], "lib", name.Name + ".dll");
            return File.Exists(path) ? ctx.LoadFromAssemblyPath(path) : null;
        };
        mode = args[1]; Run();
    }
    static bool Hold(ref Task __result) {
        if (used) return true;
        used = true; __result = held.Task; return false;
    }
    static bool NoReceipt(CardModel __0, PileType __1, ref Task<CardPileAddResult> __result) {
        if (mode == "ethereal_no_receipt" && __1 != PileType.Exhaust) return true;
        __result = Task.FromResult(new CardPileAddResult {
            cardAdded = __0, oldPile = __0.Pile,
            targetPile = mode == "ethereal_no_receipt" ? PileType.Exhaust : PileType.Play, success = true }); return false;
    }
    static bool NullExhaust(ref Task<CardPileAddResult?> __result) {
        __result = Task.FromResult<CardPileAddResult?>(null); return false;
    }
    static void WrongExhaustArgs(ref bool __2, ref bool __3) {
        if (mode == "ethereal_wrong_cause") __2 = false;
        if (mode == "ethereal_wrong_skip") __3 = false;
    }
    static bool ExhaustFault(ref Task __result) {
        __result = Task.FromException(new InvalidOperationException("after exhaust")); return false;
    }
    static void BadExhaustResult(ref Task<CardPileAddResult?> __result) {
        if (!__result.IsCompletedSuccessfully || !__result.Result.HasValue) return;
        var result = __result.Result.Value;
        if (mode == "ethereal_wrong_card") result.cardAdded = other;
        if (mode == "ethereal_wrong_old") result.oldPile = other.Owner.PlayerCombatState.DiscardPile;
        if (mode == "ethereal_wrong_target") result.targetPile = PileType.Discard;
        if (mode == "ethereal_false_result") result.success = false;
        __result = Task.FromResult<CardPileAddResult?>(result);
    }
    static void BadResult(ref Task<CardPileAddResult> __result) {
        if (!__result.IsCompletedSuccessfully) return;
        var result = __result.Result;
        if (mode == "wrong_card") result.cardAdded = other;
        if (mode == "wrong_old") result.oldPile = other.Owner.PlayerCombatState.DiscardPile;
        if (mode == "wrong_target") result.targetPile = PileType.Exhaust;
        if (mode == "false_result") result.success = false;
        __result = Task.FromResult(result);
    }
    static void Run() {
        var sim = new RunSimulator();
        sim.StartRun("Ironclad", seed:"turn-end-receipts", replayEvidence:mode != "off" && !mode.EndsWith("_off"));
        bool ethereal = mode.StartsWith("ethereal_");
        bool terminal = mode.StartsWith("terminal_");
        string turnCard = terminal ? "TOXIC" : ethereal ? "DECAY" : "INFECTION";
        sim.SetPlayer(JsonSerializer.Deserialize<Dictionary<string,JsonElement>>(
            "{\"hp\":" + (terminal ? "1" : "80") + ",\"max_hp\":80,\"deck\":[\"" + turnCard + "\",\"BASH\"]}")!);
        sim.EnterRoom("combat", "GREMLIN_MERC_NORMAL", null);
        var run = (RunState)typeof(RunSimulator).GetField("_runState", priv)!.GetValue(sim)!;
        var player = run.Players[0]; combat = player.Creature.CombatState!;
        card = player.PlayerCombatState.Hand.Cards.Single(c => c.Id.Entry == turnCard);
        other = player.PlayerCombatState.Hand.Cards.Single(c => c.Id.Entry == "BASH");
        var pcs = player.PlayerCombatState;
        var h = new Harmony("turn-end-receipts-test");
        if (terminal && !mode.StartsWith("terminal_full_turn")) {
            h.Patch(AccessTools.Method(typeof(CardPileCmd), "Add", new[] {typeof(CardModel),typeof(CardPile),typeof(CardPilePosition),typeof(AbstractModel),typeof(bool)}),
                prefix:new HarmonyMethod(typeof(Probe), nameof(TerminalAdd)));
            h.Patch(AccessTools.Method(typeof(CardPileCmd), "Add", new[] {typeof(CardModel),typeof(CardPile),typeof(CardPilePosition),typeof(AbstractModel),typeof(bool)}),
                prefix:new HarmonyMethod(typeof(Probe), nameof(TerminalCard)));
            h.Patch(AccessTools.Method(typeof(CardPileCmd), "Add", new[] {typeof(CardModel),typeof(CardPile),typeof(CardPilePosition),typeof(AbstractModel),typeof(bool)}),
                postfix:new HarmonyMethod(typeof(Probe), nameof(TerminalResult)));
            h.Patch(AccessTools.Method(typeof(RunSimulator), "CompleteTurnEndStage"),
                prefix:new HarmonyMethod(typeof(Probe), nameof(TerminalAwaiter)));
            h.Patch(AccessTools.PropertyGetter(typeof(CombatManager), nameof(CombatManager.IsEnding)),
                postfix:new HarmonyMethod(typeof(Probe), nameof(EndingCallback)));
        }
        h.Patch(AccessTools.Method(typeof(CombatManager), "AddTurnEndCardToPlayPileWithDelay"),
            postfix:new HarmonyMethod(typeof(Probe), nameof(OriginalPlay)));
        h.Patch(AccessTools.Method(typeof(CombatManager), "ResolveTurnEndCardEffects"),
            prefix:new HarmonyMethod(typeof(Probe), nameof(NativeWait)));
        h.Patch(AccessTools.Method(typeof(CardCmd), "Exhaust"),
            postfix:new HarmonyMethod(typeof(Probe), nameof(OriginalExhaust)));
        var resolve = AccessTools.Method(typeof(CombatManager), "ResolveTurnEndCardEffects");
        if (mode.StartsWith("outer_")) h.Patch(resolve, postfix:new HarmonyMethod(typeof(Probe), nameof(BadOuter)));
        var machine = resolve.GetCustomAttribute<System.Runtime.CompilerServices.AsyncStateMachineAttribute>().StateMachineType;
        h.Patch(AccessTools.Method(machine,"MoveNext"), prefix:new HarmonyMethod(typeof(Probe), nameof(ExactExhaustAwaiter)));
        if (mode is "pending" or "late_pending")
            h.Patch(AccessTools.Method(typeof(Hook), nameof(Hook.AfterCardChangedPiles)), prefix:new HarmonyMethod(typeof(Probe), nameof(Hold)));
        if (mode is "no_receipt" or "ethereal_no_receipt")
            h.Patch(AccessTools.Method(typeof(CardPileCmd), "Add", new[] {typeof(CardModel),typeof(PileType),typeof(CardPilePosition),typeof(AbstractModel),typeof(bool)}),
                prefix:new HarmonyMethod(typeof(Probe), nameof(NoReceipt)));
        if (mode is "wrong_card" or "wrong_old" or "wrong_target" or "false_result")
            h.Patch(AccessTools.Method(typeof(CardPileCmd), "Add", new[] {typeof(CardModel),typeof(PileType),typeof(CardPilePosition),typeof(AbstractModel),typeof(bool)}),
                postfix:new HarmonyMethod(typeof(Probe), nameof(BadResult)));
        if (mode is "ethereal_pending" or "ethereal_late_pending")
            h.Patch(AccessTools.Method(typeof(Hook), nameof(Hook.AfterCardExhausted)), prefix:new HarmonyMethod(typeof(Probe), nameof(Hold)));
        if (mode == "ethereal_fault_after_exhaust")
            h.Patch(AccessTools.Method(typeof(Hook), nameof(Hook.AfterCardExhausted)), prefix:new HarmonyMethod(typeof(Probe), nameof(ExhaustFault)));
        if (mode == "ethereal_null")
            h.Patch(AccessTools.Method(typeof(CardCmd), "Exhaust"), prefix:new HarmonyMethod(typeof(Probe), nameof(NullExhaust)));
        if (mode is "ethereal_wrong_cause" or "ethereal_wrong_skip")
            h.Patch(AccessTools.Method(typeof(CardCmd), "Exhaust"), prefix:new HarmonyMethod(typeof(Probe), nameof(WrongExhaustArgs)));
        if (mode is "ethereal_wrong_card" or "ethereal_wrong_old" or "ethereal_wrong_target" or "ethereal_false_result")
            h.Patch(AccessTools.Method(typeof(CardCmd), "Exhaust"), postfix:new HarmonyMethod(typeof(Probe), nameof(BadExhaustResult)));
        pcs.ExhaustPile.CardAdded += c => {
            if (used || mode is not ("ethereal_nested_other" or "ethereal_nested_same" or "ethereal_throw_after_write" or "ethereal_wrong_round")) return;
            used = true;
            if (mode == "ethereal_throw_after_write") throw new InvalidOperationException("after exhaust insertion");
            if (mode == "ethereal_wrong_round") {
                typeof(CombatState).GetProperty("RoundNumber")!.GetSetMethod(true)!.Invoke(combat,new object[]{999}); return;
            }
            CardCmd.Exhaust(new ThrowingPlayerChoiceContext(), mode == "ethereal_nested_same" ? card : other,
                causedByEthereal:true, skipVisuals:true).GetAwaiter().GetResult();
        };
        if (mode == "ethereal" || ethereal) {
            var add = typeof(CardModel).GetMethods(BindingFlags.Instance|BindingFlags.Public|BindingFlags.NonPublic)
                .First(m => m.Name == "AddKeyword" && m.GetParameters().Length == 1);
            add.Invoke(card, new[] {Enum.Parse(add.GetParameters()[0].ParameterType,"Ethereal")});
        }
        if (mode == "remove_bare") pcs.Hand.CardRemoved += c => {
            if (used) return; used = true; other.RemoveFromCurrentPile(); pcs.DiscardPile.AddInternal(other);
        };
        pcs.PlayPile.CardAdded += c => {
            if (used || mode is not ("bare_other" or "nested_other" or "redirect" or "throw_after_write" or "wrong_round")) return;
            used = true;
            if (mode == "throw_after_write") throw new InvalidOperationException("after actual list insertion");
            if (mode == "wrong_round") {
                typeof(CombatState).GetProperty("RoundNumber")!.GetSetMethod(true)!.Invoke(combat,new object[]{999}); return;
            }
            if (mode == "bare_other") { other.RemoveFromCurrentPile(); pcs.DiscardPile.AddInternal(other); }
            else CardPileCmd.Add(mode == "redirect" ? card : other, pcs.DiscardPile, skipVisuals:true).GetAwaiter().GetResult();
        };
        if (mode == "not_in_hand") CardPileCmd.Add(card, pcs.DiscardPile, skipVisuals:true).GetAwaiter().GetResult();
        var cards = mode == "duplicate_authorization" ? new List<CardModel>{card,card} : new List<CardModel>{card};
        var method = AccessTools.Method(typeof(CombatManager), mode == "foreign" ? "AddTurnEndCardToPlayPileWithDelay" : "DoTurnEndCards");
        var parameters = mode == "foreign" ? new object[]{card,0f} : new object[]{
            typeof(CombatManager).GetField("_turnState",priv)!.GetValue(CombatManager.Instance)!, cards, new ThrowingPlayerChoiceContext()};
        var initialState = sim.SetPlayer(new Dictionary<string,JsonElement>()); sim.AddAutoSpireObservation(initialState);
        Task task;
        if (mode.StartsWith("ethereal_full_turn") || mode.StartsWith("terminal_full_turn")) {
            typeof(RunSimulator).GetMethod("DoEndTurn",priv).Invoke(sim,new object[]{player});
            task = Task.CompletedTask;
        } else task = (Task)method.Invoke(CombatManager.Instance, parameters)!;
        var beforeState = sim.SetPlayer(new Dictionary<string,JsonElement>()); sim.AddAutoSpireObservation(beforeState);
        bool pendingBefore = !task.IsCompleted, checkpointRejected = false, sameTask = true;
        string checkpointError = null;
        if (pendingBefore || mode is not ("on" or "off" or "foreign")) {
            try { typeof(RunSimulator).GetMethod("AssertReplayCheckpointIdle",priv)!.Invoke(sim,null); }
            catch (Exception e) { checkpointRejected = true; checkpointError = (e.InnerException ?? e).Message; }
        }
        if (mode is "late_pending" or "ethereal_late_pending") { card.RemoveFromCurrentPile(); pcs.DiscardPile.AddInternal(card); }
        if (mode is "pending" or "late_pending" or "ethereal_pending" or "ethereal_late_pending") {
            held.SetResult();
            var sync = typeof(RunSimulator).GetField("_syncCtx", BindingFlags.Static|BindingFlags.NonPublic)!.GetValue(sim)!;
            for (int i=0; i<20 && !task.IsCompleted; i++) sync.GetType().GetMethod("Pump")!.Invoke(sync,null);
            sameTask = sameNativeWait; // Original child Task reaches the native wait parameter unchanged.
        }
        bool faulted = false;
        try { task.GetAwaiter().GetResult(); } catch { faulted = true; }
        var state = sim.SetPlayer(new Dictionary<string,JsonElement>()); sim.AddAutoSpireObservation(state);
        var output = new Dictionary<string,object?> {
            ["evidence"] = state.GetValueOrDefault("replay_evidence"), ["native_save"] = JsonDocument.Parse(SaveManager.ToJson(RunManager.Instance.ToSave(null))).RootElement.Clone(),
            ["pending_before"] = pendingBefore, ["same_native_task"] = sameTask,
            ["initial_state"] = initialState, ["final_state"] = state, ["evidence_before"] = beforeState.GetValueOrDefault("replay_evidence"), ["same_native_exhaust_task"] = sameExhaustAwaiter,
            ["checkpoint_rejected"] = checkpointRejected, ["checkpoint_error"] = checkpointError, ["faulted"] = faulted };
        Console.WriteLine(JsonSerializer.Serialize(output));
    }
}
'''
