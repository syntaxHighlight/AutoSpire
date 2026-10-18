"""Owned hand selectors keep the native choice pause before constructing options."""

import json
import os
import subprocess
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def choice_probe(tmp_path_factory):
    if not os.environ.get("AUTOSPIRE_ENGINE"):
        pytest.skip("requires isolated owned-choice-context engine")
    engine = Path(os.environ["AUTOSPIRE_ENGINE"]).resolve()
    folder = tmp_path_factory.mktemp("choice-context")
    native = engine / "src/Sts2Headless/bin/Debug/net9.0"
    refs = {"Sts2Headless": native / "Sts2Headless.dll", "GodotSharp": native / "GodotSharp.dll",
            "sts2": engine / "lib/sts2.dll"}
    project = folder / "choice-context.csproj"
    project.write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
        '<TargetFramework>net9.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings>'
        '<Nullable>enable</Nullable></PropertyGroup><ItemGroup>' + ''.join(
            f'<Reference Include="{name}"><HintPath>{path}</HintPath></Reference>'
            for name, path in refs.items()) + '</ItemGroup></Project>')
    (folder / "Program.cs").write_text(HARNESS)
    result = subprocess.run(["dotnet", "build", str(project), "--nologo", "-v:q"],
                            cwd=engine, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr

    def probe(mode):
        result = subprocess.run([os.environ.get("AUTOSPIRE_DOTNET", "dotnet"),
                                 str(folder / "bin/Debug/net9.0/choice-context.dll"), str(engine), mode],
                                cwd=engine, capture_output=True, text=True, timeout=40)
        assert result.returncode == 0, result.stdout + result.stderr
        return json.loads(next(line for line in reversed(result.stdout.splitlines()) if line.startswith("{")))

    return probe


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["gate", "empty", "auto", "manual", "cancel", "serial",
                                  "overlap", "foreign", "extra_owner", "release",
                                  "fault_begin", "fault_filter", "fault_end", "cancel_begin", "cancel_end",
                                  "nested_begin", "direct_begin", "wrong_player", "delayed_discard", "entropy",
                                  "await_stack_ordinary", "await_stack_discard",
                                  "await_foreign_ordinary", "await_foreign_discard"])
def test_native_owned_choice_lifecycle(choice_probe, mode):
    result = choice_probe(mode)
    assert result["ok"] is True, result


HARNESS = r"""
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.Json;
using Sts2Headless;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Multiplayer;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.TestSupport;
class Context : PlayerChoiceContext {
    public override ulong? OwnerId => null;
    public int Begun, Ended;
    public Task Begin = Task.CompletedTask, End = Task.CompletedTask;
    public Action? OnBegin;
    public override Task SignalPlayerChoiceBegun(Player player, PlayerChoiceOptions options) {
        Begun++; OnBegin?.Invoke(); return Begin;
    }
    public override Task SignalPlayerChoiceEnded() { Ended++; return End; }
}
class Probe {
    const BindingFlags Hidden = BindingFlags.Instance | BindingFlags.NonPublic;
    static void Main(string[] args) {
        AssemblyLoadContext.Default.Resolving += (ctx,name) => {
            var path=Path.Combine(args[0],"lib",name.Name+".dll");
            return File.Exists(path)?ctx.LoadFromAssemblyPath(path):null;
        }; Run(args[1]);
    }
    static void Check(bool condition, string message) { if(!condition) throw new Exception(message); }
    [MethodImpl(MethodImplOptions.NoInlining)]
    static void Run(string mode) {
        var sim=new RunSimulator(); sim.StartRun("Ironclad",seed:"choice-context",replayEvidence:true);
        using var setup=JsonDocument.Parse("{\"hp\":1000,\"max_hp\":1000,\"relics\":[],\"deck\":[\"DEFEND_IRONCLAD\",\"DEFEND_IRONCLAD\",\"DEFEND_IRONCLAD\",\"DEFEND_IRONCLAD\",\"DEFEND_IRONCLAD\",\"DEFEND_IRONCLAD\"]}");
        sim.SetPlayer(setup.RootElement.EnumerateObject().ToDictionary(p=>p.Name,p=>p.Value));
        sim.EnterRoom("combat",mode=="entropy"?"PHANTASMAL_GARDENERS_ELITE":"GREMLIN_MERC_NORMAL",null);
        var run=(RunState)typeof(RunSimulator).GetField("_runState",Hidden)!.GetValue(sim)!;
        var player=run.Players[0]; var selector=typeof(RunSimulator).GetField("_cardSelector",Hidden)!.GetValue(sim)!;
        Task<IEnumerable<CardModel>>? Pending() => (Task<IEnumerable<CardModel>>?)selector.GetType().GetProperty("PendingTask",Hidden)!.GetValue(selector);
        var resolve=selector.GetType().GetMethod("ResolvePending")!;
        var snapshot=typeof(RunSimulator).GetMethod("SnapshotReplayPendingSelection",BindingFlags.Static|BindingFlags.NonPublic)!;
        bool Cause() => snapshot.Invoke(null,new[]{selector})!=null;
        void OwnCause(string operation, AbstractModel? expectedSource=null) {
            var cause=snapshot.Invoke(null,new[]{selector});
            Check(cause!=null,"owned selection cause missing");
            object? Field(string name) => cause!.GetType().GetProperty(name)!.GetValue(cause);
            Check((string)Field("Operation")! == operation,"wrong selection operation");
            Check(ReferenceEquals(Field("PendingTask"),Pending()),"cause belongs to another task");
            if(expectedSource!=null) Check(ReferenceEquals(Field("Source"),expectedSource),"wrong selection source");
        }
        uint ChoiceCount() {
            var ids=(List<uint>)typeof(PlayerChoiceSynchronizer).GetField("_choiceIds",Hidden)!
                .GetValue(RunManager.Instance.PlayerChoiceSynchronizer)!;
            return ids.Count==0?0:ids[0];
        }
        var choiceCount=ChoiceCount();
        void Resolve(IEnumerable<CardModel> cards) => resolve.Invoke(selector,new object[]{cards});
        var context=new Context(); var source=player.PlayerCombatState!.Hand.Cards[0];
        var prefs=new CardSelectorPrefs(CardSelectorPrefs.DiscardSelectionPrompt,1) { RequireManualConfirmation=true };
        var first=player.PlayerCombatState.Hand.Cards[0];
        Task<IEnumerable<CardModel>> Select(Context c, Func<CardModel,bool>? filter=null) => CardSelectCmd.FromHand(c,player,prefs,filter,source);
        if(mode=="entropy") {
            var throwing=new ThrowingPlayerChoiceContext();
            PowerCmd.Apply<EntropyPower>(throwing,player.Creature,1,player.Creature,null).GetAwaiter().GetResult();
            PowerCmd.Apply<CountdownPower>(throwing,player.Creature,6,player.Creature,null).GetAwaiter().GetResult();
            var state=sim.ExecuteAction("end_turn",null); sim.AddAutoSpireObservation(state);
            var before=JsonSerializer.SerializeToElement(state);
            Check(before.GetProperty("decision").GetString()=="card_select","Entropy has not paused");
            var evidence=before.GetProperty("replay_evidence");
            var events=evidence.GetProperty("creature_events").EnumerateArray().ToArray();
            Check(events.Count(e=>e.GetProperty("event").GetString()=="power" && e.GetProperty("power_kind").GetString()=="POWER.DOOM_POWER" && e.GetProperty("n").GetInt32()==6)==1,"Countdown missing before pick");
            Check(evidence.GetProperty("selections").GetArrayLength()==0,"selection injected");
            OwnCause("from_hand");
            Check(evidence.GetProperty("pending_selection_cause").GetProperty("source_kind").GetString()=="POWER.ENTROPY_POWER","wrong Entropy source");
            state=sim.ExecuteAction("select_cards",new(){["indices"]="0"}); sim.AddAutoSpireObservation(state);
            var after=JsonSerializer.SerializeToElement(state);
            Check(after.GetProperty("decision").GetString()=="combat_play","choice did not resume");
            Check(after.GetProperty("replay_evidence").GetProperty("selections").GetArrayLength()==1,"selection count");
            Check(after.GetProperty("replay_evidence").GetProperty("generated_cards").GetArrayLength()==1,"transform missing");
            Console.WriteLine(JsonSerializer.Serialize(new {ok=true, before,after})); return;
        }
        if(mode.StartsWith("await_")) {
            var begin=new TaskCompletionSource(); context.Begin=begin.Task;
            var wrapper=typeof(RunSimulator).GetMethod("ReplayFromHandForDiscard",BindingFlags.Static|BindingFlags.NonPublic)!;
            var task=mode.EndsWith("discard")
                ? (Task<IEnumerable<CardModel>>)wrapper.Invoke(null,new object?[]{context,player,prefs,null,source})!
                : Select(context);
            Check(Pending()==null,"pending before paused Begin");
            var other=mode.Contains("foreign")?Activator.CreateInstance(selector.GetType())!:selector;
            using(var scope=CardSelectCmd.PushSelector((ICardSelector)other)) {
                begin.SetResult();
                Check(task.IsFaulted && Pending()==null && !Cause(),"guard left an orphan owned prompt");
                Check(other.GetType().GetProperty("PendingTask",Hidden)!.GetValue(other)==null,"guard mutated foreign prompt");
                Check(ReferenceEquals(CardSelectCmd.Selector,other),"guard disposed foreign scope");
            }
            Check(context.Begun==1 && context.Ended==0,"guard forced native resume");
        } else if(mode=="wrong_player") {
            var create=typeof(RunSimulator).GetMethod("CreatePlayer",Hidden)!;
            var fresh=create.Invoke(sim,new object[]{"Ironclad",MegaCrit.Sts2.Core.Unlocks.UnlockState.all})!;
            var gate=typeof(RunSimulator).GetMethod("OwnedChoiceFirstGate",BindingFlags.Static|BindingFlags.NonPublic)!;
            Check(ReferenceEquals(gate.Invoke(null,new[]{context,fresh}),selector),"foreign player borrowed owned gate");
            var task=Select(context); Check(context.Begun==1,"owned player gate missing");
            Resolve(new[]{first}); task.GetAwaiter().GetResult();
        } else if(mode=="delayed_discard") {
            var begin=new TaskCompletionSource(); context.Begin=begin.Task;
            var wrapper=typeof(RunSimulator).GetMethod("ReplayFromHandForDiscard",BindingFlags.Static|BindingFlags.NonPublic)!;
            var task=(Task<IEnumerable<CardModel>>)wrapper.Invoke(null,new object?[]{context,player,prefs,null,source})!;
            Check(Pending()==null && !Cause(),"cause before actual prompt");
            begin.SetResult(); Check(Pending()!=null && Cause(),"discard origin lost across Begin await");
            Resolve(new[]{first}); task.GetAwaiter().GetResult(); Check(!Cause(),"discard cause not released");
        } else if(mode=="foreign" || mode=="extra_owner") {
            var other=mode=="foreign"?Activator.CreateInstance(selector.GetType())!:selector;
            using var scope=CardSelectCmd.PushSelector((ICardSelector)other);
            var task=Select(context);
            if(mode=="foreign") {
                Check(context.Begun==0,"foreign context changed");
                other.GetType().GetMethod("ResolvePending")!.Invoke(other,new object[]{new[]{first}});
                task.GetAwaiter().GetResult(); Check(context.Ended==0,"foreign ended");
            } else Check(task.IsFaulted && Pending()==null,"shared owned stack was accepted");
        } else if(mode=="release") {
            sim.ReleaseOwnedLifetime();
            using var scope=CardSelectCmd.UseSelector((ICardSelector)selector);
            var task=Select(context); Check(context.Begun==0,"retired selector still owned");
            Resolve(new[]{first}); task.GetAwaiter().GetResult(); Check(context.Ended==0,"retired Ended");
        } else if(mode=="fault_begin" || mode=="fault_filter" || mode=="fault_end" || mode=="cancel_begin" || mode=="cancel_end") {
            if(mode=="fault_begin") context.Begin=Task.FromException(new Exception("begin"));
            if(mode=="fault_end") context.End=Task.FromException(new Exception("end"));
            if(mode=="cancel_begin") context.Begin=Task.FromCanceled(new CancellationToken(true));
            if(mode=="cancel_end") context.End=Task.FromCanceled(new CancellationToken(true));
            var task=Select(context,mode=="fault_filter"?c=>throw new Exception("filter"):null);
            if(mode=="fault_end" || mode=="cancel_end") Resolve(new[]{first});
            Check((task.IsFaulted || task.IsCanceled) && Pending()==null && !Cause(),"fault retained pending metadata");
            Check(context.Begun==1 && context.Ended==(mode=="fault_end" || mode=="cancel_end"?1:0),"fault lifecycle");
        } else if(mode=="nested_begin" || mode=="direct_begin") {
            Task<IEnumerable<CardModel>>? nested=null;
            context.OnBegin=()=>{
                if(mode=="nested_begin") nested=Select(new Context());
                else nested=((ICardSelector)selector).GetSelectedCards(player.PlayerCombatState.Hand.Cards,1,1);
            };
            var wrapper=typeof(RunSimulator).GetMethod("ReplayFromHandForDiscard",BindingFlags.Static|BindingFlags.NonPublic)!;
            var outer=(Task<IEnumerable<CardModel>>)wrapper.Invoke(null,new object?[]{context,player,prefs,null,source})!;
            Check(outer.IsFaulted && nested!=null && ReferenceEquals(nested,Pending())== (mode=="direct_begin"),"nested ownership");
            if(mode=="nested_begin") OwnCause("from_hand",source);
            else Check(!Cause(),"direct selector borrowed discard cause");
            Resolve(new[]{first}); nested!.GetAwaiter().GetResult(); Check(!Cause(),"old cleanup polluted choice");
        } else if(mode=="serial") {
            async Task Twice() { await Select(context); await Select(context); }
            var task=Twice(); var pending=Pending(); Check(pending!=null,"first missing");
            Resolve(new[]{first}); Check(Pending()!=null && !ReferenceEquals(Pending(),pending),"second prompt missing");
            Resolve(new[]{first}); task.GetAwaiter().GetResult();
            Check(context.Begun==2 && context.Ended==2 && Pending()==null,"serial lifecycle");
        } else if(mode=="overlap") {
            var task=Select(context); var pending=Pending(); var second=Select(new Context());
            Check(second.IsFaulted && ReferenceEquals(pending,Pending()),"busy selector replaced");
            Resolve(new[]{first}); task.GetAwaiter().GetResult();
        } else {
            var begin=new TaskCompletionSource(); var end=new TaskCompletionSource(); int filters=0;
            if(mode=="gate") { context.Begin=begin.Task; context.End=end.Task; }
            if(mode=="auto") prefs=new CardSelectorPrefs(CardSelectorPrefs.DiscardSelectionPrompt,1);
            if(mode=="cancel") prefs=new CardSelectorPrefs(CardSelectorPrefs.DiscardSelectionPrompt,0,1) {Cancelable=true,RequireManualConfirmation=true};
            var task=Select(context,c=>{filters++;return mode!="empty" && (mode!="auto" && mode!="manual" || ReferenceEquals(c,first));});
            if(mode=="gate") {
                Check(Pending()==null && filters==0 && context.Begun==1,"options created before Begin");
                begin.SetResult(); Check(Pending()!=null && filters>0,"options absent after Begin");
            }
            if(mode=="empty" || mode=="auto") Check(task.IsCompletedSuccessfully && Pending()==null,"automatic native branch missing");
            else {
                Check(Pending()!=null,"manual prompt missing");
                OwnCause("from_hand",source);
                Resolve(mode=="cancel"?Array.Empty<CardModel>():new[]{first});
                if(mode=="gate") { Check(!task.IsCompleted && context.Ended==1,"End did not pause");end.SetResult(); }
            }
            var result=task.GetAwaiter().GetResult().ToArray();
            Check(result.Length== (mode=="empty"||mode=="cancel"?0:1),"selection contents changed");
            Check(context.Begun==1 && context.Ended==1 && !Cause(),"native lifecycle count");
        }
        var expectedChoices=mode is "foreign" or "extra_owner" or "release"?0u:
            mode is "serial" or "overlap" or "nested_begin"?2u:1u;
        Check(ChoiceCount()-choiceCount==expectedChoices,"native reserve count changed");
        Console.WriteLine(JsonSerializer.Serialize(new {ok=true,mode,begun=context.Begun,ended=context.Ended,
            native_choices=ChoiceCount()-choiceCount}));
    }
}
"""
