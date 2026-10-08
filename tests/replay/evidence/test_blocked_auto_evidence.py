"""Blocked AutoPlay requires actual preventer, physical writes and original awaits."""
import json
import os
import re
import subprocess
from dataclasses import asdict
from pathlib import Path

import pytest

from autospire.game.observation import ObservationAdapter

ROOT = Path(__file__).parents[3]


@pytest.fixture(scope='module')
def engine():
    if not os.environ.get('AUTOSPIRE_ENGINE'):
        pytest.skip('requires isolated blocked-auto engine')
    return Path(os.environ['AUTOSPIRE_ENGINE']).resolve()


@pytest.fixture(scope='module')
def harness(engine, tmp_path_factory):
    root = tmp_path_factory.mktemp('blocked-auto')
    binaries = {}

    def build(target_engine):
        if target_engine in binaries:
            return binaries[target_engine]
        # Each engine is compiled against its own public API. Copying an older
        # DLL over a new-API harness incorrectly assumes binary compatibility.
        target_root = root / str(len(binaries))
        target_root.mkdir()
        native = target_engine / 'src/Sts2Headless/bin/Debug/net9.0'
        refs = {'Sts2Headless': native / 'Sts2Headless.dll', 'GodotSharp': native / 'GodotSharp.dll',
                'sts2': target_engine / 'lib/sts2.dll', '0Harmony': target_engine / 'lib/0Harmony.dll'}
        project = target_root / 'blocked-auto.csproj'
        project.write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
            '<TargetFramework>net9.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings>'
            '</PropertyGroup><ItemGroup>' + ''.join(
                f'<Reference Include="{name}"><HintPath>{path}</HintPath></Reference>'
                for name, path in refs.items()) + '</ItemGroup></Project>')
        # The entire scenario, input commands and seed stay identical.
        (target_root / 'Program.cs').write_text(HARNESS)
        built = subprocess.run(['dotnet', 'build', str(project), '--nologo', '-v:q'], cwd=target_engine,
                               capture_output=True, text=True, timeout=60)
        assert built.returncode == 0, built.stdout + built.stderr
        binary = target_root / 'bin/Debug/net9.0/blocked-auto.dll'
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


def assert_transfer(output, *, preventer_kind='POWER.RINGING_POWER'):
    evidence = output['after']['replay_evidence']
    assert evidence['blocked_auto_history_version'] == 2
    assert evidence['pending_blocked_auto'] == []
    rows = evidence['blocked_auto_events']
    assert [x['stage'] for x in rows] == ['blocked', 'to_play_receipt', 'to_play_completed',
                                        'to_result_receipt', 'to_result_completed', 'outer_completed']
    assert [x['cursor'] for x in rows] == list(range(6))
    assert all(x['card_ref'] == output['card_ref'] for x in rows)
    assert all(x['preventer_kind'] == preventer_kind and x['preventer_ref'] == output['preventer_ref'] for x in rows)
    assert all(x['should_play'] is False and x['initial_pile'] == 'Hand' and x['auto_type'] == 'default' for x in rows)
    assert all(x['player_ref'] == x['card_owner_ref'] == evidence['blocked_auto_player_ref'] for x in rows)
    assert all(x['combat_ref'] == evidence['blocked_auto_combat_ref'] for x in rows)
    for receipt, completed, old, target in ((rows[1], rows[2], 'Hand', 'Play'), (rows[3], rows[4], 'Play', 'Discard')):
        assert receipt['destination'] == target and receipt['position'] == 'Bottom'
        assert receipt['skip_visuals'] is False
        assert completed['receipt_cursor'] == receipt['cursor']
        assert completed['result_success'] is True
        assert completed['result_old_pile'] == old and completed['result_target_pile'] == target
    assert rows[-1]['completed'] is True and rows[-1]['first_cursor'] == 0
    assert rows[-1]['target_pile'] == 'Discard'
    assert evidence['turn_end_card_history_version'] == 4
    return rows


def public_projection(state):
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if k not in {'ref', 'revision', 'legal_actions'}}
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, str) and re.fullmatch(r'[0-9a-f]{32}', value):
            return '<instance>'
        return value
    return clean({k: v for k, v in state.items() if k != 'replay_evidence'})


@pytest.mark.integration
def test_real_ringing_blocked_stampede_transfers_before_actual_flush(harness):
    output = harness('full_turn')
    rows = assert_transfer(output)
    ev = output['after']['replay_evidence']
    assert ev['hand_flushes'][0]['blocked_auto_cursor'] == len(rows)
    assert ev['hand_flushes'][0]['blocked_auto_pending'] == []
    assert all(x['round'] == output['before']['round'] for x in rows)
    assert output['card_ref'] not in {x['ref'] for x in ev['hand_flushes'][0]['flushed']}
    assert ev['card_departures'] == [] and len(ev['played_cards']) == 1
    assert ev['played_cards'][0]['kind'] == 'CARD.STAMPEDE'


@pytest.mark.integration
def test_direct_blocked_auto_has_physical_instances_without_fake_play_or_departure(harness):
    output = harness('direct')
    assert_transfer(output)
    assert output['after']['replay_evidence']['card_departures'] == []
    assert len(output['after']['replay_evidence']['played_cards']) == 1
    assert output['same_original_auto_task'] is True


@pytest.mark.integration
@pytest.mark.parametrize('mode', ['no_receipt', 'wrong_card', 'wrong_old', 'wrong_target',
                                  'false_result', 'native_fault', 'nested_other', 'nested_same',
                                  'bare_other', 'throw_after_write', 'wrong_round', 'late_pending',
                                  'unsupported_exhaust', 'null_preventer', 'wrong_task', 'helper_fault', 'nested_outer', 'nested_model', 'sly_wrong_type', 'sly_wrong_old', 'changed_position', 'changed_skip', 'changed_clone', 'changed_owners'])
def test_invalid_native_transfer_remains_failed_and_checkpoint_rejects(harness, mode):
    output = harness(mode)
    ev = output['after']['replay_evidence']
    assert ev['pending_blocked_auto']
    assert all(x['status'] == 'failed' for x in ev['pending_blocked_auto'])
    assert any(x['stage'] == 'fault' for x in ev['blocked_auto_events'])
    assert not any(x['stage'] == 'outer_completed' for x in ev['blocked_auto_events'])
    assert output['checkpoint_rejected'] is True
    assert 'blocked automatic' in output['checkpoint_error']
    if mode.startswith('changed_'):
        assert any(x['error'] == 'actual_add_request_changed' for x in ev['blocked_auto_events'])
        assert not any(x['stage'].endswith('_receipt') for x in ev['blocked_auto_events'])


@pytest.mark.integration
def test_suspended_original_task_keeps_pending_until_native_await_completes(harness):
    output = harness('pending')
    assert output['pending_before'] is True
    assert output['checkpoint_rejected'] is True
    assert output['mid']['replay_evidence']['pending_blocked_auto']
    assert_transfer(output)
    assert output['same_original_auto_task'] is True


@pytest.mark.integration
@pytest.mark.parametrize('mode', ['foreign', 'allowed', 'unplayable'])
def test_other_result_pile_branches_do_not_inherit_blocked_authority(harness, mode):
    output = harness(mode)
    ev = output['after']['replay_evidence']
    assert ev['blocked_auto_events'] == [] and ev['pending_blocked_auto'] == []
    assert output['faulted'] is False


@pytest.mark.integration
@pytest.mark.parametrize('mode', ['marker', 'marker_null'])
def test_marker_v3_preserves_verified_history_domain_even_without_actual_combat(harness, mode):
    output = harness(mode)
    rows = assert_transfer(output)
    ev = output['after']['replay_evidence']
    marker = ev['potion_uses'][-1]
    assert ev['potion_use_history_version'] == 3
    assert marker['blocked_auto_cursor'] == len(rows)
    assert marker['blocked_auto_pending'] == []
    assert marker['blocked_auto_combat_ref'] == marker['creature_combat_ref'] == ev['blocked_auto_combat_ref']
    assert (marker['combat_ref'] is None) == (mode == 'marker_null')


@pytest.mark.integration
def test_capability_off_has_identical_public_model_rng_and_saved_state(harness, engine):
    on, off = harness('full_turn'), harness('off')
    assert 'replay_evidence' not in off['after']
    adapter = ObservationAdapter(game_build='24724944', ascension=0)
    assert public_projection(on['after']) == public_projection(off['after'])
    assert 'blocked_auto' not in json.dumps(asdict(adapter.encode(on['after'])), default=str)
    for value in (on, off):
        for field in ('save_time', 'start_time', 'run_time'):
            value['native_save'].pop(field, None)
    assert on['native_save'] == off['native_save']
    baseline = ROOT / '.local/diagnostics/replay-iteration-4/terminal-cancellation-engine'
    old = harness('full_turn', baseline=baseline)
    assert public_projection(on['after']) == public_projection(old['after'])
    for field in ('save_time', 'start_time', 'run_time'):
        old['native_save'].pop(field, None)
    assert on['native_save'] == old['native_save']


@pytest.mark.integration
def test_completed_rows_alone_do_not_clear_original_helper_pending(harness):
    output = harness('helper_pending')
    mid = output['mid']['replay_evidence']
    assert len(mid['blocked_auto_events']) == 5
    assert mid['pending_blocked_auto'] == [{'operation_id': 1, 'status': 'awaiting_helper'}]
    assert output['pending_before'] is True and output['checkpoint_rejected'] is True
    assert_transfer(output)


@pytest.mark.integration
def test_empty_history_marker_still_binds_verified_owner_combat(harness):
    output = harness('marker_empty')
    ev = output['after']['replay_evidence']
    marker = ev['potion_uses'][-1]
    assert ev['blocked_auto_events'] == [] and marker['blocked_auto_cursor'] == 0
    assert marker['blocked_auto_combat_ref'] == marker['creature_combat_ref'] == ev['blocked_auto_combat_ref']
    assert marker['blocked_auto_combat_ref'] is not None


@pytest.mark.integration
def test_new_run_has_distinct_domain_and_does_not_inherit_old_journal(harness):
    output = harness('epoch')
    old, ev = output['old']['replay_evidence'], output['after']['replay_evidence']
    assert len(old['blocked_auto_events']) == 6 and old['pending_blocked_auto'] == []
    assert ev['blocked_auto_events'] == [] and ev['pending_blocked_auto'] == []
    assert old['blocked_auto_combat_ref'] != ev['blocked_auto_combat_ref']
    assert old['blocked_auto_player_ref'] != ev['blocked_auto_player_ref']


@pytest.mark.integration
def test_actual_sly_discard_reuses_exact_discard_instance_without_second_departure(harness):
    output = harness('sly')
    ev = output['after']['replay_evidence']
    rows = ev['blocked_auto_events']
    assert [x['stage'] for x in rows] == ['blocked', 'to_play_receipt', 'to_play_completed', 'to_result_receipt', 'to_result_completed', 'outer_completed']
    assert all(x['initial_pile'] == 'Discard' and x['auto_type'] == 'slydiscard' and
               x['card_kind'] == 'CARD.RICOCHET' and x['upgrade'] == 1 and x['card_ref'] == output['card_ref'] for x in rows)
    assert rows[2]['result_old_pile'] == 'Discard' and rows[2]['result_target_pile'] == 'Play'
    assert rows[4]['result_old_pile'] == 'Play' and rows[4]['result_target_pile'] == 'Discard'
    assert ev['pending_blocked_auto'] == []
    assert len(ev['card_departures']) == 1 and ev['card_departures'][0]['ref'] == output['card_ref']
    assert not any(x['ref'] == output['card_ref'] for x in ev['played_cards'])


@pytest.mark.integration
@pytest.mark.parametrize('mode', ['marker_helper_pending', 'flush_helper_pending'])
def test_marker_freezes_pending_at_capture_even_after_original_helper_completes(harness, mode):
    output = harness(mode)
    assert_transfer(output)
    ev = output['after']['replay_evidence']
    frozen = ev['potion_uses'][-1] if mode.startswith('marker') else ev['hand_flushes'][-1]
    assert frozen['blocked_auto_cursor'] == 5
    assert frozen['blocked_auto_pending'] == [{'operation_id': 1, 'status': 'awaiting_helper'}]
    assert ev['pending_blocked_auto'] == []


@pytest.mark.integration
def test_actual_normality_card_preventer_is_frozen_as_card_model(harness):
    output = harness('normality')
    rows = assert_transfer(output, preventer_kind='CARD.NORMALITY')
    assert all(x['preventer_ref'] == output['preventer_ref'] for x in rows)


@pytest.mark.integration
def test_no_verified_history_marker_has_explicit_null_domain_zero_cursor(harness):
    output = harness('marker_no_domain')
    ev = output['after']['replay_evidence']
    marker = ev['potion_uses'][-1]
    assert ev['blocked_auto_combat_ref'] is None and ev['blocked_auto_events'] == []
    assert marker['blocked_auto_combat_ref'] is None and marker['blocked_auto_cursor'] == 0
    assert marker['blocked_auto_pending'] == [] and marker['creature_combat_ref'] is None


@pytest.mark.integration
def test_completed_receipt_is_frozen_before_later_card_mutation_and_transfer(harness):
    output = harness('completed_mutation')
    rows = assert_transfer(output)
    assert rows[-1] == output['old']['replay_evidence']['blocked_auto_events'][-1]
    card = next(card for card in output['after']['autospire']['cards'] if card['ref'] == output['card_ref'])
    assert card['upgrade'] == 1 and card['zone'] == 'exhaust'
    assert rows[-1]['upgrade'] == 0 and rows[-1]['target_pile'] == 'Discard'


HARNESS = r'''
using System.Reflection;
using System.Runtime.Loader;
using System.Runtime.CompilerServices;
using System.Text.Json;
using HarmonyLib;
using Sts2Headless;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
class Probe {
    static string mode;
    static bool used;
    static RunSimulator sim;
    static CardModel card, other;
    static ICombatState combat;
    static Task originalAuto;
    static TaskCompletionSource held = new();
    static readonly BindingFlags priv = BindingFlags.Instance|BindingFlags.NonPublic;
    static void Main(string[] args) {
        AssemblyLoadContext.Default.Resolving += (ctx,name) => {
            var path=Path.Combine(args[0],"lib",name.Name+".dll");
            return File.Exists(path)?ctx.LoadFromAssemblyPath(path):null;
        };
        mode=args[1]; Run();
    }
    static object Ref(object value) => typeof(RunSimulator).GetMethod("ObservationRef",priv).Invoke(sim,new[]{value});
    static Dictionary<string,object?> State() {
        var state=sim.SetPlayer(new Dictionary<string,JsonElement>());sim.AddAutoSpireObservation(state);return state;
    }
    static void Pump(Task task) {
        var sync=typeof(RunSimulator).GetField("_syncCtx",BindingFlags.Static|BindingFlags.NonPublic).GetValue(sim);
        for(int i=0;i<50&&!task.IsCompleted;i++) sync.GetType().GetMethod("Pump").Invoke(sync,null);
        if(!task.IsCompleted)throw new Exception("fixture task did not complete");
        task.GetAwaiter().GetResult();
    }
    static void ChangedGeneric(ref AbstractModel __3, ref bool __5) {
        if(mode=="changed_clone")__3=other;
        if(mode=="changed_owners")__5=true;
    }
    static void ChangedRequest(ref CardPilePosition __2, ref bool __4) {
        if(mode=="changed_position")__2=CardPilePosition.Top;
        if(mode=="changed_skip")__4=true;
    }
    static void OriginalAuto(Task __result) => originalAuto=__result;
    static void ChangedShouldPlay(ref bool __result, ref AbstractModel __2) {
        if(mode=="allowed"){__result=true;__2=null;}
        if(mode=="null_preventer"){__result=false;__2=null;}
    }
    static void WrongAwaiter(ref TaskAwaiter<CardPileAddResult> __0) {
        if(!__0.IsCompleted)return;__0=Task.FromResult(__0.GetResult()).GetAwaiter();
    }
    static void HoldHelper(ref Task __result) => __result=held.Task;
    static void FaultHelper(ref Task __result) => __result=Task.FromException(new InvalidOperationException("helper after physical result"));
    static bool Hold(ref Task __result) {
        if(used) return true; used=true; __result=held.Task; return false;
    }
    static bool NoReceipt(CardModel __0, PileType __1, ref Task<CardPileAddResult> __result) {
        __result=mode=="native_fault" ? Task.FromException<CardPileAddResult>(new InvalidOperationException("native add"))
            : Task.FromResult(new CardPileAddResult {cardAdded=__0,oldPile=__0.Pile,targetPile=__1,success=true});
        return false;
    }
    static void BadResult(ref Task<CardPileAddResult> __result) {
        if(!__result.IsCompletedSuccessfully)return;var r=__result.Result;
        if(mode=="wrong_card")r.cardAdded=other;
        if(mode=="sly_wrong_old")r.oldPile=card.Owner.PlayerCombatState.Hand;
        if(mode=="wrong_old")r.oldPile=other.Owner.PlayerCombatState.ExhaustPile;
        if(mode=="wrong_target")r.targetPile=PileType.Exhaust;
        if(mode=="false_result")r.success=false;
        __result=Task.FromResult(r);
    }
    static void Run() {
        bool sly=mode.StartsWith("sly");
        sim=new RunSimulator();sim.StartRun(sly?"Silent":"Ironclad",seed:"blocked-auto-evidence",replayEvidence:mode!="off");
        sim.SetPlayer(JsonSerializer.Deserialize<Dictionary<string,JsonElement>>(
            (sly?"{\"hp\":80,\"max_hp\":80,\"deck\":[\"DEFEND_SILENT\",\"RICOCHET\",\"SURVIVOR\"],\"potions\":[\"ENERGY_POTION\"]}":"{\"hp\":80,\"max_hp\":80,\"deck\":[\"STAMPEDE\",\"STRIKE_IRONCLAD\",\"DEFEND_IRONCLAD\"],\"potions\":[\"ENERGY_POTION\"]}")));
        sim.EnterRoom("combat","GREMLIN_MERC_NORMAL",null);
        var run=(RunState)typeof(RunSimulator).GetField("_runState",priv).GetValue(sim);
        var player=run.Players[0];var pcs=player.PlayerCombatState;combat=player.Creature.CombatState;
        var context=new ThrowingPlayerChoiceContext();
        Pump(PowerCmd.Apply<RingingPower>(context,player.Creature,1m,player.Creature,null));
        var stampede=pcs.Hand.Cards.Single(c=>c.Id.Entry==(sly?"DEFEND_SILENT":"STAMPEDE"));
        typeof(RunSimulator).GetMethod("DoPlayCard",priv).Invoke(sim,new object[]{player,
            new Dictionary<string,object?>{{"card_index",pcs.Hand.Cards.ToList().IndexOf(stampede)}}});
        card=pcs.Hand.Cards.Single(c=>c.Id.Entry==(sly?"RICOCHET":"STRIKE_IRONCLAD"));other=pcs.Hand.Cards.Single(c=>c.Id.Entry==(sly?"SURVIVOR":"DEFEND_IRONCLAD"));
        if(sly){card.UpgradeInternal();card.FinalizeUpgradeInternal();}
        AbstractModel preventer=player.Creature.Powers.Single(p=>p is RingingPower);
        if(mode=="normality"){
            Pump(PowerCmd.Remove((PowerModel)preventer));
            var curse=combat.CreateCard<MegaCrit.Sts2.Core.Models.Cards.Normality>(player);pcs.Hand.AddInternal(curse);
            for(int i=0;i<2;i++){var anger=combat.CreateCard<MegaCrit.Sts2.Core.Models.Cards.Anger>(player);pcs.Hand.AddInternal(anger);Pump(CardCmd.AutoPlay(context,anger,combat.Enemies.First()));}
            preventer=curse;
        }
        var before=State();var cardRef=Ref(card);var preventerRef=Ref(preventer);
        var h=new Harmony("blocked-auto-test");
        h.Patch(AccessTools.Method(typeof(CardCmd),nameof(CardCmd.AutoPlay)),postfix:new HarmonyMethod(typeof(Probe),nameof(OriginalAuto)));
        var singleAdd=AccessTools.Method(typeof(CardPileCmd),"Add",new[]{typeof(CardModel),typeof(PileType),typeof(CardPilePosition),typeof(AbstractModel),typeof(bool)});
        if(mode is "changed_clone" or "changed_owners")h.Patch(AccessTools.Method(typeof(CardPileCmd),"Add",new[]{typeof(IEnumerable<CardModel>),typeof(CardPile),typeof(CardPilePosition),typeof(AbstractModel),typeof(bool),typeof(bool)}),prefix:new HarmonyMethod(typeof(Probe),nameof(ChangedGeneric)));
        if(mode is "changed_position" or "changed_skip")h.Patch(singleAdd,prefix:new HarmonyMethod(typeof(Probe),nameof(ChangedRequest)));
        if(mode is "pending" or "late_pending")h.Patch(AccessTools.Method(typeof(Hook),nameof(Hook.AfterCardChangedPiles)),prefix:new HarmonyMethod(typeof(Probe),nameof(Hold)));
        if(mode is "no_receipt" or "native_fault")h.Patch(singleAdd,prefix:new HarmonyMethod(typeof(Probe),nameof(NoReceipt)));
        if(mode is "wrong_card" or "wrong_old" or "wrong_target" or "false_result" or "sly_wrong_old")h.Patch(singleAdd,postfix:new HarmonyMethod(typeof(Probe),nameof(BadResult)));
        pcs.PlayPile.CardAdded += c=>{
            if(used || mode is not ("nested_other" or "nested_same" or "bare_other" or "throw_after_write" or "wrong_round" or "nested_outer" or "nested_model"))return;used=true;
            if(mode=="throw_after_write")throw new InvalidOperationException("write callback");
            if(mode=="wrong_round"){typeof(CombatState).GetProperty("RoundNumber").GetSetMethod(true).Invoke(combat,new object[]{999});return;}
            if(mode=="nested_outer"){Pump((Task)AccessTools.Method(typeof(CardCmd),"MoveToResultPileWithoutPlaying").Invoke(null,new object[]{context,other}));return;}
            if(mode=="nested_model"){Pump(card.MoveToResultPileWithoutPlaying(context));return;}
            if(mode=="bare_other"){other.RemoveFromCurrentPile();pcs.DiscardPile.AddInternal(other);}
            else CardPileCmd.Add(mode=="nested_same"?card:other,PileType.Discard).GetAwaiter().GetResult();
        };
        if(mode is "allowed" or "null_preventer")h.Patch(AccessTools.Method(typeof(Hook),nameof(Hook.ShouldPlay)),postfix:new HarmonyMethod(typeof(Probe),nameof(ChangedShouldPlay)));
        if(mode=="wrong_task")h.Patch(AccessTools.Method(typeof(RunSimulator),"CompleteBlockedAdd"),prefix:new HarmonyMethod(typeof(Probe),nameof(WrongAwaiter)));
        if(mode is "helper_pending" or "marker_helper_pending" or "flush_helper_pending")h.Patch(AccessTools.Method(typeof(CardModel),nameof(CardModel.MoveToResultPileWithoutPlaying)),postfix:new HarmonyMethod(typeof(Probe),nameof(HoldHelper)));
        if(mode=="helper_fault")h.Patch(AccessTools.Method(typeof(CardModel),nameof(CardModel.MoveToResultPileWithoutPlaying)),postfix:new HarmonyMethod(typeof(Probe),nameof(FaultHelper)));
        if(mode=="unsupported_exhaust")card.ExhaustOnNextPlay=true;
        if(mode=="allowed")card=other;
        if(mode=="unplayable")card=combat.CreateCard<MegaCrit.Sts2.Core.Models.Cards.Decay>(player);
        if(mode=="unplayable")pcs.Hand.AddInternal(card);
        Task task;
        if(mode=="full_turn"||mode=="off") {
            typeof(RunSimulator).GetMethod("DoEndTurn",priv).Invoke(sim,new object[]{player});task=Task.CompletedTask;
        } else if(mode=="sly_wrong_type"){Pump(CardPileCmd.Add(card,PileType.Discard));task=CardCmd.AutoPlay(context,card,null);}
        else if(sly)task=CardCmd.Discard(context,card);
        else if(mode=="marker_empty") task=Task.CompletedTask;
        else if(mode=="foreign") task=(Task)AccessTools.Method(typeof(CardCmd),"MoveToResultPileWithoutPlaying").Invoke(null,new object[]{context,card});
        else task=CardCmd.AutoPlay(context,card,null);
        bool same=mode=="full_turn"||ReferenceEquals(task,originalAuto);
        var mid=State();bool pendingBefore=!task.IsCompleted,checkpointRejected=false;string checkpointError=null;
        try{typeof(RunSimulator).GetMethod("AssertReplayCheckpointIdle",priv).Invoke(sim,null);}
        catch(Exception e){checkpointRejected=true;checkpointError=(e.InnerException??e).Message;}
        if(mode=="marker_helper_pending")Pump(Hook.AfterPotionUsed(run,combat,player.Potions.First(),player.Creature));
        if(mode=="flush_helper_pending")Pump(Hook.AfterFlush(combat,player,context,Array.Empty<CardModel>(),pcs.Hand.Cards.ToArray()));
        if(mode=="late_pending"){card.RemoveFromCurrentPile();pcs.DiscardPile.AddInternal(card);}
        if(mode is "pending" or "late_pending" or "helper_pending" or "marker_helper_pending" or "flush_helper_pending")held.SetResult();
        bool faulted=false;try{Pump(task);}catch{faulted=true;}
        if(mode is "marker" or "marker_null" or "marker_empty")Pump(Hook.AfterPotionUsed(run,mode=="marker_null"?null:combat,player.Potions.First(),player.Creature));
        var old=State();
        if(mode=="completed_mutation"){card.UpgradeInternal();card.FinalizeUpgradeInternal();Pump(CardPileCmd.Add(card,PileType.Exhaust));}
        if(mode=="marker_no_domain"){sim.StartRun("Ironclad",seed:"no-domain",replayEvidence:true);sim.SetPlayer(JsonSerializer.Deserialize<Dictionary<string,JsonElement>>("{\"potions\":[\"ENERGY_POTION\"]}"));var fresh=(RunState)typeof(RunSimulator).GetField("_runState",priv).GetValue(sim);Pump(Hook.AfterPotionUsed(fresh,null,fresh.Players[0].Potions.First(),null));}
        if(mode=="epoch"){sim.StartRun("Ironclad",seed:"blocked-auto-second",replayEvidence:true);sim.EnterRoom("combat","GREMLIN_MERC_NORMAL",null);}
        var after=State();
        Console.WriteLine(JsonSerializer.Serialize(new Dictionary<string,object?>{
            ["before"]=before,["after"]=after,["old"]=old,["card_ref"]=cardRef,["preventer_ref"]=preventerRef,
            ["same_original_auto_task"]=same,["mid"]=mid,["pending_before"]=pendingBefore,
            ["checkpoint_rejected"]=checkpointRejected,["checkpoint_error"]=checkpointError,["faulted"]=faulted,
            ["native_save"]=JsonDocument.Parse(SaveManager.ToJson(RunManager.Instance.ToSave(null))).RootElement.Clone()}));
    }
}
'''
