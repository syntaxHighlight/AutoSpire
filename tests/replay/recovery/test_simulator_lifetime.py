"""Actual native scopes are released only after the simulator becomes idle."""

import json
import os
import subprocess
from pathlib import Path

import pytest

HARNESS = r"""
using System.Collections;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.Json;
using HarmonyLib;
using Sts2Headless;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Saves.Managers;
class Probe {
 const BindingFlags Hidden=BindingFlags.NonPublic|BindingFlags.Instance;
 const BindingFlags StaticHidden=BindingFlags.NonPublic|BindingFlags.Static;
 static MethodInfo Release=typeof(RunSimulator).GetMethod("ReleaseOwnedLifetime")!;
 static void Check(bool ok,string why) { if(!ok)throw new Exception(why); }
 static bool Failed(Dictionary<string,object?> result)=>result.GetValueOrDefault("type")?.ToString()=="error"||result.ContainsKey("error");
 static void Good(Dictionary<string,object?> result) { Check(!Failed(result),JsonSerializer.Serialize(result)); }
 static void Free(RunSimulator sim) { Check(Release!=null,"ReleaseOwnedLifetime missing");Release!.Invoke(sim,null); }
 static void Refused(RunSimulator sim) {
  try { Free(sim);throw new Exception("release unexpectedly accepted"); }
  catch(TargetInvocationException ex) when(ex.InnerException is InvalidOperationException) { }
 }
 static object? Field(object value,string name)=>value.GetType().GetField(name,Hidden)!.GetValue(value);
 static void Set(object value,string name,object? data)=>value.GetType().GetField(name,Hidden)!.SetValue(value,data);
 static int Count()=>((ICollection)typeof(CardSelectCmd).GetField("_selectorStack",StaticHidden)!.GetValue(null)!).Count;
 static Delegate[] Callbacks(string name)=>((Delegate?)(typeof(CombatManager).GetField(name,Hidden)??typeof(CombatManager).GetField(name[2..],Hidden))!.GetValue(CombatManager.Instance))?.GetInvocationList()??Array.Empty<Delegate>();
 static int Owned(RunSimulator sim,string name)=>Callbacks(name).Count(d=>ReferenceEquals(d.Target,sim));
 static bool BlockDisk(ref Task __result) { __result=Task.CompletedTask;return false; }
 static void Main(string[] args) {
  AssemblyLoadContext.Default.Resolving+=(ctx,name)=>{var path=Path.Combine(args[0],"lib",name.Name+".dll");return File.Exists(path)?ctx.LoadFromAssemblyPath(path):null;};Run(args[1]);
 }
 [MethodImpl(MethodImplOptions.NoInlining)] static void Run(string scenario) {
  Check(Release!=null,"ReleaseOwnedLifetime missing");
  var sim=new RunSimulator();
  Good(sim.StartRun("Ironclad",seed:"simulator-lifetime",replayEvidence:true));
  Check(Count()==1&&Owned(sim,"m_TurnStarted")==1&&Owned(sim,"m_CombatEnded")==1,"initial owned scopes");
  var selector=CardSelectCmd.Selector;
  if(scenario=="repeat") {
   for(int i=0;i<4;i++) {
    var turnCount=Callbacks("m_TurnStarted").Length;var endCount=Callbacks("m_CombatEnded").Length;
    Free(sim);Check(Count()==0&&Owned(sim,"m_TurnStarted")==0&&Owned(sim,"m_CombatEnded")==0,"release leaked own resources");
    Check(Callbacks("m_TurnStarted").Length==turnCount-1&&Callbacks("m_CombatEnded").Length==endCount-1,"foreign event callback removed");
    Free(sim);Check(Count()==0,"second release changed stack");
    RunManager.Instance.CleanUp(graceful:false);
    Good(sim.StartRun("Ironclad",seed:"simulator-lifetime",replayEvidence:true));
    Check(Count()==1&&Owned(sim,"m_TurnStarted")==1&&Owned(sim,"m_CombatEnded")==1,"reinitialization accumulated callbacks");
   }
   Free(sim);
  } else if(scenario=="foreign") {
   var other=new RunSimulator();var foreign=(MegaCrit.Sts2.Core.TestSupport.ICardSelector)Field(other,"_cardSelector")!;
   Free(other);Check(Count()==1&&ReferenceEquals(CardSelectCmd.Selector,selector),"empty owner released another simulator's scope");
   Check(Failed(other.StartRun("Ironclad",seed:"foreign-rejected")),"foreign initialization accepted active selector");
   Check(Field(other,"_runState")==null&&Owned(sim,"m_TurnStarted")==1,"foreign initialization changed existing owner");
   using(var shadow=CardSelectCmd.PushSelector(foreign)) {
    Refused(sim);Check(Count()==2&&ReferenceEquals(CardSelectCmd.Selector,foreign),"removed foreign selector");
    var oldRun=Field(sim,"_runState");Check(Failed(sim.StartRun("Ironclad",seed:"rejected")),"start accepted foreign scope");
    Check(ReferenceEquals(oldRun,Field(sim,"_runState"))&&Owned(sim,"m_TurnStarted")==1,"failed initialization mutated old lifetime");
   }
   // A foreign selector below our restored top must also remain untouched.
   var suspended=CardSelectCmd.SuspendSelectorForTest();
   var foreignScope=CardSelectCmd.UseSelector(foreign);suspended.Dispose();
   Refused(sim);Check(Count()==2&&ReferenceEquals(CardSelectCmd.Selector,selector),"top-only guard cleared foreign bottom");
   using(var removeOwn=CardSelectCmd.SuspendSelectorForTest()) { foreignScope.Dispose(); }
   Check(Count()==1,"foreign cleanup did not restore owner");
   Func<RewardsSet,Task> foreignReward=_=>Task.CompletedTask;RewardsSet.testSelector=foreignReward;
   var bundle=typeof(RunSimulator).GetNestedType("LocPatches",BindingFlags.NonPublic)!.GetField("_bundleSimRef",BindingFlags.Static|BindingFlags.NonPublic|BindingFlags.Public)!;
   bundle.SetValue(null,other);
   Action<CombatState> externalTurn=_=>{};Action<CombatRoom> externalEnd=_=>{};
   CombatManager.Instance.TurnStarted+=externalTurn;CombatManager.Instance.CombatEnded+=externalEnd;
   Free(sim);Check(ReferenceEquals(RewardsSet.testSelector,foreignReward)&&ReferenceEquals(bundle.GetValue(null),other),"foreign singleton callback changed");
   Check(Callbacks("m_TurnStarted").Contains(externalTurn)&&Callbacks("m_CombatEnded").Contains(externalEnd),"foreign event subscription changed");
  } else if(scenario=="pending") {
   // The native SMITH operation actually waits for the owned selector.
   Good(sim.EnterRoom("rest",null,null));
   var rest=(RestSiteRoom)((RunState)Field(sim,"_runState")!).CurrentRoom!;
   var smith=rest.Options.ToList().FindIndex(option=>option.OptionId.Equals("SMITH",StringComparison.OrdinalIgnoreCase));
   Check(smith>=0,"native SMITH option missing");
   Good(sim.ExecuteAction("choose_option",new(){["option_index"]=smith}));
   var operation=Field(sim,"_pendingOperation");Check(operation is Task task&&!task.IsCompleted,"not an actual pending operation");
   Refused(sim);Check(ReferenceEquals(operation,Field(sim,"_pendingOperation"))&&ReferenceEquals(selector,CardSelectCmd.Selector)&&Owned(sim,"m_TurnStarted")==1,"release cancelled pending state");
   Check(Failed(sim.StartRun("Ironclad",seed:"rejected")),"pending StartRun accepted");
   Check(Failed(sim.LoadSave("{}")),"pending LoadSave accepted");
   Check(ReferenceEquals(operation,Field(sim,"_pendingOperation")),"initialization cleared pending task");
   Good(sim.ExecuteAction("select_cards",new(){["indices"]="0"}));Free(sim);
  } else if(scenario=="guards") {
   var suspended=Field(sim,"_suspendedOperations")!;
   suspended.GetType().GetMethod("Push")!.Invoke(suspended,new object[]{(Task.CompletedTask,(Action)(()=>{}))});
   Refused(sim);Check(Count()==1,"parent task rejection disposed selector");suspended.GetType().GetMethod("Pop")!.Invoke(suspended,null);
   Set(sim,"_completeOperation",(Action)(()=>{}));Refused(sim);Set(sim,"_completeOperation",null);
   Set(sim,"_pendingBundleTcs",new TaskCompletionSource<IEnumerable<CardModel>>());Refused(sim);Set(sim,"_pendingBundleTcs",null);
   Set(sim,"_pendingRewards",new List<Reward>());Refused(sim);Set(sim,"_pendingRewards",null);
   var sync=typeof(RunSimulator).GetField("_syncCtx",StaticHidden)!.GetValue(null)!;
   var synchronizationContext=(SynchronizationContext)sync;
   void RefuseWhileCallbackIsBlocked(Action<SendOrPostCallback,object?> dispatch,string description) {
    using var entered=new ManualResetEventSlim();using var resume=new ManualResetEventSlim();
    var worker=Task.Run(()=>dispatch(_=>{entered.Set();resume.Wait();},null));
    Check(entered.Wait(TimeSpan.FromSeconds(5)),description+" callback did not start");
   var continued=0;
   try {
    synchronizationContext.Post(_=>Interlocked.Increment(ref continued),null);
    Refused(sim);Check(Volatile.Read(ref continued)==0,description+" queued work ran during rejected release");
   }
    finally { resume.Set(); }
    Check(worker.Wait(TimeSpan.FromSeconds(5)),description+" callback did not finish");
   Check(Volatile.Read(ref continued)==1,description+" queued continuation was lost");
   }
   RefuseWhileCallbackIsBlocked(synchronizationContext.Post,"posted continuation");
   RefuseWhileCallbackIsBlocked(synchronizationContext.Send,"sent continuation");
   // A genuine native energy history with an unfinished setter cannot be released.
   Good(sim.EnterRoom("combat","SHRINKER_BEETLE_WEAK",null));
   var player=((RunState)Field(sim,"_runState")!).Players[0];
   var energy=typeof(RunSimulator).GetField("ReplayEnergy",StaticHidden)!.GetValue(null)!;
   var lookup=new object?[]{player,null};
   Check((bool)energy.GetType().GetMethod("TryGetValue")!.Invoke(energy,lookup)!,"native energy history absent");
   var pending=(HashSet<string>)lookup[1]!.GetType().GetField("PendingSets",BindingFlags.Public|BindingFlags.Instance)!.GetValue(lookup[1])!;
   pending.Add("lifetime-unfinished-set");Refused(sim);Check(pending.Count==1,"release erased pending energy evidence");pending.Clear();
   var actions=RunManager.Instance.ActionQueueSet;
   var oldEmpty=Field(actions,"_queuesEmptyCompletionSource");
   var notEmpty=new TaskCompletionSource();Set(actions,"_queuesEmptyCompletionSource",notEmpty);
   Refused(sim);Check(!notEmpty.Task.IsCompleted&&!actions.IsEmpty,"release cleared pending native queue");Set(actions,"_queuesEmptyCompletionSource",oldEmpty);
   var executor=RunManager.Instance.ActionExecutor;
   var oldExecution=Field(executor,"_queueTaskCompletionSource");
   var executing=new TaskCompletionSource<bool>();Set(executor,"_queueTaskCompletionSource",executing);
   Refused(sim);Check(!executing.Task.IsCompleted&&executor.IsRunning,"release cancelled native executor");Set(executor,"_queueTaskCompletionSource",oldExecution);
   Free(sim);
  } else if(scenario=="load") {
   var harmony=new Harmony("autospire.tests.lifetime-memory-only");
   harmony.Patch(typeof(SaveManager).GetMethod("SaveRun")!,prefix:new HarmonyMethod(typeof(Probe).GetMethod("BlockDisk",StaticHidden)));
   harmony.Patch(typeof(RunSaveManager).GetMethod("SaveRun",new[]{typeof(SerializableRun),typeof(bool)})!,prefix:new HarmonyMethod(typeof(Probe).GetMethod("BlockDisk",StaticHidden)));
   var json=SaveManager.ToJson(RunManager.Instance.ToSave(null));
   Free(sim);RunManager.Instance.CleanUp(graceful:false);
   for(int i=0;i<3;i++) {
    Good(sim.LoadSave(json));Check(Count()==1&&Owned(sim,"m_TurnStarted")==1&&Owned(sim,"m_CombatEnded")==1,"LoadSave did not own resources");
    Free(sim);Check(Count()==0&&Owned(sim,"m_TurnStarted")==0&&Owned(sim,"m_CombatEnded")==0,"LoadSave leaked lifetime");
    RunManager.Instance.CleanUp(graceful:false);
   }
  } else if(scenario=="smoke") {
   Good(sim.EnterRoom("combat","SHRINKER_BEETLE_WEAK",null));
   Good(sim.ExecuteAction("end_turn",null));Free(sim);
  } else throw new Exception("unknown scenario");
  Console.WriteLine(JsonSerializer.Serialize(new{scenario,ok=true,selectors=Count()}));
 }
}
"""


@pytest.fixture(scope="module")
def lifetime_harness(tmp_path_factory):
    configured = os.environ.get("AUTOSPIRE_ENGINE")
    if not configured:
        pytest.skip("requires isolated pinned native engine")
    engine = Path(configured).resolve()
    directory = tmp_path_factory.mktemp("simulator-lifetime")
    refs = {
        "Sts2Headless": engine / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll",
        "GodotSharp": engine / "src/Sts2Headless/bin/Debug/net9.0/GodotSharp.dll",
        "sts2": engine / "lib/sts2.dll",
        "0Harmony": engine / "lib/0Harmony.dll",
    }
    project = directory / "lifetime.csproj"
    project.write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
                       '<TargetFramework>net9.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings>'
                       '<Nullable>enable</Nullable></PropertyGroup><ItemGroup>'
                       + "".join(f'<Reference Include="{name}"><HintPath>{path}</HintPath></Reference>'
                                 for name, path in refs.items()) + '</ItemGroup></Project>')
    (directory / "Program.cs").write_text(HARNESS)
    result = subprocess.run(["dotnet", "build", str(project), "--nologo", "-v:q"],
                            cwd=engine, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return engine, directory / "bin/Debug/net9.0/lifetime.dll"


@pytest.mark.integration
@pytest.mark.parametrize("scenario", ["repeat", "foreign", "pending", "guards", "load", "smoke"])
def test_native_owned_lifetime(lifetime_harness, scenario):
    engine, harness = lifetime_harness
    result = subprocess.run([os.environ.get("AUTOSPIRE_DOTNET", "dotnet"), str(harness),
                             str(engine), scenario], cwd=engine,
                            capture_output=True, text=True, timeout=45)
    assert result.returncode == 0, result.stdout + result.stderr
    row = json.loads(next(line for line in reversed(result.stdout.splitlines()) if line.startswith("{")))
    assert row == {"scenario": scenario, "ok": True, "selectors": 0}
