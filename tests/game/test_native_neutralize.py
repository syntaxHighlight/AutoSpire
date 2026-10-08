"""Neutralize executes the native attack pipeline and surfaces native failures."""

import json
import os
import subprocess
from pathlib import Path

import pytest

HARNESS = r"""
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.Json;
using HarmonyLib;
using Sts2Headless;
using MegaCrit.Sts2.Core.Commands.Builders;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Combat.History.Entries;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Models.Powers;
class Probe {
 const BindingFlags Hidden=BindingFlags.NonPublic|BindingFlags.Instance;
 static readonly List<string> calls=new();
 static string scenario="";
 static void Before() { calls.Add("before"); }
 static void Hits(ref decimal __result) { calls.Add("hits"); if(scenario=="multi")__result=2m; }
 static void After() { calls.Add("after"); }
 static void Good(Dictionary<string,object?> result) {
  if(result.GetValueOrDefault("type")?.ToString()=="error")throw new Exception(JsonSerializer.Serialize(result));
 }
 static void Main(string[] args) {
  AssemblyLoadContext.Default.Resolving+=(ctx,name)=>{
   var path=Path.Combine(args[0],"lib",name.Name+".dll");
   return File.Exists(path)?ctx.LoadFromAssemblyPath(path):null;
  };
  Run(args[1]);
 }
 [MethodImpl(MethodImplOptions.NoInlining)] static void Run(string name) {
  scenario=name;
  var sim=new RunSimulator();Good(sim.StartRun("Silent",seed:"neutralize-native",replayEvidence:true));
  Good(sim.SetPlayer(JsonSerializer.Deserialize<Dictionary<string,JsonElement>>(
   "{\"deck\":[\"NEUTRALIZE\",\"NEUTRALIZE\",\"NEUTRALIZE\",\"NEUTRALIZE\",\"NEUTRALIZE\"]}")!));
  Good(sim.EnterRoom("combat",scenario=="death"?"PHANTASMAL_GARDENERS_ELITE":"SLUDGE_SPINNER_WEAK",null));
  var run=(RunState)typeof(RunSimulator).GetField("_runState",Hidden)!.GetValue(sim)!;
  var player=run.Players[0];var target=player.Creature.CombatState!.Enemies.First();
  var card=player.PlayerCombatState!.Hand.Cards.First();
  if(scenario=="upgrade")card.UpgradeInternal();
  if(scenario=="death")target.SetCurrentHpInternal(2);
  var onPlay=card.GetType().GetMethod("OnPlay",Hidden)!;
  var replaced=Harmony.GetPatchInfo(onPlay)?.Prefixes.Any()==true;
  if(scenario=="null_target") {
   try {
    var play=(CardPlay)RuntimeHelpers.GetUninitializedObject(typeof(CardPlay));
    ((Task)onPlay.Invoke(card,new object?[]{null,play})!).GetAwaiter().GetResult();
    throw new Exception("native null target unexpectedly accepted");
   } catch(ArgumentNullException ex) {
    Console.WriteLine(JsonSerializer.Serialize(new {replaced,error_type=ex.GetType().Name,param=ex.ParamName}));
    return;
   }
  }
  var harmony=new Harmony("autospire.tests.neutralize-native");
  harmony.Patch(AccessTools.Method(typeof(Hook),nameof(Hook.BeforeAttack)),prefix:new HarmonyMethod(typeof(Probe),nameof(Before)));
  harmony.Patch(AccessTools.Method(typeof(Hook),nameof(Hook.ModifyAttackHitCount)),postfix:new HarmonyMethod(typeof(Probe),nameof(Hits)));
  harmony.Patch(AccessTools.Method(typeof(Hook),nameof(Hook.AfterAttack)),prefix:new HarmonyMethod(typeof(Probe),nameof(After)));
  Action<int,int> fail=(_,_)=>throw new InvalidOperationException("native damage listener failure");
  if(scenario=="exception")target.CurrentHpChanged+=fail;
  var hpBefore=target.CurrentHp;
  var cursor=CombatManager.Instance.History.Entries.Count();
  var result=(Dictionary<string,object?>)typeof(RunSimulator).GetMethod("DoPlayCard",Hidden)!.Invoke(sim,
   new object?[]{player,new Dictionary<string,object?>{{"card_index",0},{"target_index",0}}})!;
  target.CurrentHpChanged-=fail;
  var attacks=CombatManager.Instance.History.Entries.Skip(cursor).OfType<CreatureAttackedEntry>().ToList();
  Console.WriteLine(JsonSerializer.Serialize(new {
   scenario,replaced,calls,result,hp_before=hpBefore,hp_after=target.CurrentHp,dead=target.IsDead,
   weak=target.Powers.Where(p=>p is WeakPower).Select(p=>p.Amount).SingleOrDefault(),
   attacks=attacks.Count,hits=attacks.Select(a=>a.DamageResults.Count).ToList()
  }));
 }
}
"""


@pytest.fixture(scope="module")
def native_neutralize_harness(tmp_path_factory):
    configured = os.environ.get("AUTOSPIRE_ENGINE")
    if not configured:
        pytest.skip("requires pinned native .NET 9 engine")
    engine = Path(configured).resolve()
    directory = tmp_path_factory.mktemp("native-neutralize")
    refs = {
        "Sts2Headless": engine / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll",
        "GodotSharp": engine / "src/Sts2Headless/bin/Debug/net9.0/GodotSharp.dll",
        "sts2": engine / "lib/sts2.dll",
        "0Harmony": engine / "lib/0Harmony.dll",
    }
    project = directory / "neutralize.csproj"
    project.write_text(
        '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
        '<TargetFramework>net9.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings>'
        '<Nullable>enable</Nullable></PropertyGroup><ItemGroup>'
        + "".join(
            f'<Reference Include="{name}"><HintPath>{path}</HintPath></Reference>'
            for name, path in refs.items()
        )
        + '</ItemGroup></Project>'
    )
    (directory / "Program.cs").write_text(HARNESS)
    build = subprocess.run(
        ["dotnet", "build", str(project), "--nologo", "-v:q"],
        cwd=engine, capture_output=True, text=True, timeout=60,
    )
    assert build.returncode == 0, build.stdout + build.stderr
    return engine, directory / "bin/Debug/net9.0/neutralize.dll"


@pytest.mark.integration
@pytest.mark.parametrize("scenario", ["normal", "upgrade", "multi", "death", "exception", "null_target"])
def test_neutralize_preserves_native_attack_semantics(native_neutralize_harness, scenario):
    engine, harness = native_neutralize_harness
    result = subprocess.run(
        [os.environ.get("AUTOSPIRE_DOTNET", "dotnet"), str(harness), str(engine), scenario],
        cwd=engine, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads(result.stdout.strip().splitlines()[-1])
    assert not data["replaced"], "Neutralize.OnPlay must execute the native implementation"
    if scenario == "null_target":
        assert data["error_type"] == "ArgumentNullException", data
        assert data["param"] == "cardPlay.Target", data
        return
    if scenario == "exception":
        assert data["result"]["type"] == "error", data
        assert "native damage listener failure" in data["result"]["message"], data
        assert data["calls"] == ["before", "hits"], data
        assert data["weak"] == 0 and data["attacks"] == 0, data
        return
    assert data["result"].get("type") != "error", data
    assert data["calls"] == ["before", "hits", "after"], data
    assert data["attacks"] == 1, data
    assert data["hits"] == [2 if scenario == "multi" else 1], data
    expected_damage = {"normal": 3, "upgrade": 4, "multi": 6, "death": 2}[scenario]
    assert data["hp_before"] - data["hp_after"] == expected_damage, data
    assert data["dead"] == (scenario == "death"), data
    assert data["weak"] == (0 if scenario == "death" else 2 if scenario == "upgrade" else 1), data
