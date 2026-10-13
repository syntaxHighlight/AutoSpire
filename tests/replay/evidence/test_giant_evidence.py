"""Waterfall Giant's death transition requires actual owned calls and field writes."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from autospire.game.observation import ObservationAdapter


@pytest.fixture(scope="module")
def engine():
    if not os.environ.get("AUTOSPIRE_ENGINE"):
        pytest.skip("requires isolated Giant transition engine")
    return Path(os.environ["AUTOSPIRE_ENGINE"]).resolve()


HARNESS = r"""
using System.Collections;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.Json;
using HarmonyLib;
using Sts2Headless;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Models.Monsters;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.MonsterMoves.MonsterMoveStateMachine;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.ValueProps;
class Probe {
 const BindingFlags Hidden=BindingFlags.NonPublic|BindingFlags.Instance;
 const BindingFlags StaticHidden=BindingFlags.NonPublic|BindingFlags.Static;
 static string mode=""; static bool fired; static Creature? other;
 static readonly TaskCompletionSource pause=new(TaskCreationOptions.RunContinuationsAsynchronously);
 static readonly MethodInfo SnapshotTimeline=typeof(RunSimulator).GetMethod("SnapshotReplayCreatureTimeline",StaticHidden)!;
 static readonly MethodInfo SnapshotPending=typeof(RunSimulator).GetMethod("SnapshotPendingGiantTransitions",StaticHidden)!;
 static readonly MethodInfo ProjectCreatureEvent=typeof(RunSimulator).GetMethod("ObservationReplayCreatureEvent",Hidden)!;
 static readonly MethodInfo ObservationRef=typeof(RunSimulator).GetMethod("ObservationRef",Hidden)!;
 static void Good(Dictionary<string,object?> s) {if(s.GetValueOrDefault("type")?.ToString()=="error")throw new Exception(JsonSerializer.Serialize(s));}
 static Dictionary<string,int> Counters(RunState run) {
  var result=new Dictionary<string,int>();
  foreach(var pair in new[]{("run",(object)run.Rng),("player",(object)run.Players[0].PlayerRng)})
   foreach(var prop in pair.Item2.GetType().GetProperties(BindingFlags.Public|BindingFlags.Instance)) {
    var rng=prop.GetValue(pair.Item2);if(rng==null)continue;
    var field=rng.GetType().GetField("_counter",Hidden);
    if(field!=null)result[pair.Item1+"."+prop.Name]=Convert.ToInt32(field.GetValue(rng));
   }
  return result;
 }
 static Dictionary<string,object?> Observe(RunSimulator sim) {var s=sim.SetPlayer(new());Good(s);sim.AddAutoSpireObservation(s);return s;}
 static Dictionary<string,object?> DiagnosticReplayEvidence(RunSimulator sim, MegaCrit.Sts2.Core.Entities.Players.Player player) {
  var snapshot=SnapshotTimeline.Invoke(null,new object[]{player})!;
  var events=(IEnumerable)snapshot.GetType().GetProperty("Events")!.GetValue(snapshot)!;
  var rows=new List<Dictionary<string,object?>>();var cursor=0;
  foreach(var entry in events)rows.Add((Dictionary<string,object?>)ProjectCreatureEvent.Invoke(sim,new object[]{entry!,cursor++})!);
  var pending=(IEnumerable)SnapshotPending.Invoke(null,new object[]{player})!;
  var pendingRefs=new List<string>();
  foreach(var transition in pending)pendingRefs.Add((string)ObservationRef.Invoke(sim,new[]{transition})!);
  return new Dictionary<string,object?> {
   ["creature_history_version"]=3,["creature_death_transition_version"]=1,
   ["creature_events"]=rows,["pending_creature_death_transitions"]=pendingRefs,
  };
 }
 static void ChangedHp(Creature target,int before,int after) {
  if(fired||after!=999999999)return;fired=true;
  if(mode=="listener_negative")target.SetCurrentHpInternal(0);
  if(mode=="listener_current")target.SetCurrentHpInternal(999999998);
  if(mode=="listener_other")other!.SetCurrentHpInternal(other.CurrentHp+1);
  if(mode=="listener_throw")throw new InvalidOperationException("intentional HP listener failure");
  if(mode=="nested_trigger")((WaterfallGiant)target.Monster).TriggerAboutToBlowState().GetAwaiter().GetResult();
 }
 static void ChangedMax(Creature target,int before,int after) {
  if(fired||after!=999999999||!(mode=="listener_max"||mode=="preempt_hp"))return;fired=true;
  if(mode=="listener_max")target.SetMaxHpInternal(999999998);
  if(mode=="preempt_hp")target.SetCurrentHpInternal(999999999);
 }
 static void ChangedMove(MonsterModel __instance) {
  if(mode!="changed_move"||fired)return;fired=true;
  var state=__instance.MoveStateMachine.States["EXPLODE_MOVE"];
  typeof(MonsterModel).GetProperty("NextMove",BindingFlags.Instance|BindingFlags.Public)!.SetValue(__instance,state);
  __instance.MoveStateMachine.ForceCurrentState(state);
 }
 static bool PauseHp(Creature __2,ref Task __result) {
  if(mode!="pending"||__2.Monster is not WaterfallGiant)return true;
  __result=pause.Task;return false;
 }
 static void Main(string[] args) {
  AssemblyLoadContext.Default.Resolving+=(ctx,n)=>{var p=Path.Combine(args[0],"lib",n.Name+".dll");return File.Exists(p)?ctx.LoadFromAssemblyPath(p):null;};Run(args[1]);
 }
 [MethodImpl(MethodImplOptions.NoInlining)] static void Run(string selected) {
  mode=selected;var sim=new RunSimulator();Good(sim.StartRun("Ironclad",seed:"giant-transition",replayEvidence:true));
  Good(sim.SetPlayer(JsonSerializer.Deserialize<Dictionary<string,JsonElement>>("{\"deck\":[\"STRIKE_IRONCLAD\"],\"hp\":1000,\"max_hp\":1000}")!));
  Good(sim.EnterRoom("combat","WATERFALL_GIANT_BOSS",null));
  var run=(RunState)typeof(RunSimulator).GetField("_runState",Hidden)!.GetValue(sim)!;
  var player=run.Players[0];var combat=player.Creature.CombatState!;
  var target=combat.Enemies.Single(c=>c.Monster is WaterfallGiant);var giant=(WaterfallGiant)target.Monster;
  for(int i=0;i<3&&!target.Powers.Any(p=>p is SteamEruptionPower);i++)Good(sim.ExecuteAction("end_turn",new()));
  var power=(SteamEruptionPower)target.Powers.Single(p=>p is SteamEruptionPower);
  if(mode=="positive"||mode.StartsWith("listener_")||mode=="nested_trigger"||mode=="changed_move"||mode=="max_noop"||mode=="preempt_hp")target.LoseHpInternal(target.CurrentHp-5,ValueProp.Unpowered);
  else if(mode=="pending"||mode=="direct_trigger"||mode=="prevented")target.LoseHpInternal(target.CurrentHp,ValueProp.Unpowered);
  if(mode=="listener_other") {other=player.Creature;other.LoseHpInternal(1m,ValueProp.Unpowered);}
  if(mode=="max_noop")target.SetMaxHpInternal(999999999);
  if(mode.StartsWith("listener_")||mode=="nested_trigger"||mode=="preempt_hp") {
   target.CurrentHpChanged+=(before,after)=>ChangedHp(target,before,after);
   target.MaxHpChanged+=(before,after)=>ChangedMax(target,before,after);
  }
  var h=new Harmony("giant-proof-test-"+mode);
  if(mode=="changed_move")h.Patch(AccessTools.Method(typeof(MonsterModel),nameof(MonsterModel.SetMoveImmediate)),postfix:new(typeof(Probe),nameof(ChangedMove)));
  if(mode=="pending")h.Patch(AccessTools.Method(typeof(Hook),nameof(Hook.AfterCurrentHpChanged)),prefix:new(typeof(Probe),nameof(PauseHp)));
  var before=Observe(sim);var rngBefore=Counters(run);object? result=null;object? middle=null;
  if(mode=="positive"||mode.StartsWith("listener_")||mode=="nested_trigger"||mode=="changed_move"||mode=="max_noop"||mode=="preempt_hp")
   result=sim.ExecuteAction("play_card",new(){["card_index"]=0,["target_index"]=combat.Enemies.ToList().IndexOf(target)});
  else if(mode=="direct_trigger")giant.TriggerAboutToBlowState().GetAwaiter().GetResult();
  else if(mode=="direct_compound")CreatureCmd.SetMaxAndCurrentHp(target,999999999m).GetAwaiter().GetResult();
  else if(mode=="bare_setter") {target.SetMaxHpInternal(999999999m);target.SetCurrentHpInternal(999999999m);}
  else if(mode=="prevented")power.AfterDeath(new BlockingPlayerChoiceContext(),target,true,0f).GetAwaiter().GetResult();
  else if(mode=="foreign")power.AfterDeath(new BlockingPlayerChoiceContext(),player.Creature,false,0f).GetAwaiter().GetResult();
  else if(mode=="pending") {
   var task=power.AfterDeath(new BlockingPlayerChoiceContext(),target,false,0f);middle=Observe(sim);
   pause.SetResult();task.GetAwaiter().GetResult();
  }
  if(mode=="listener_throw") {
   var rejectedObservation=sim.SetPlayer(new());
   var diagnosticEvidence=DiagnosticReplayEvidence(sim,player);
   Console.WriteLine(JsonSerializer.Serialize(new{mode,before,result,rejected_observation=rejectedObservation,
    after=new Dictionary<string,object?> { ["replay_evidence"]=diagnosticEvidence }}));return;
  }
  Console.WriteLine(JsonSerializer.Serialize(new{mode,before,middle,result,after=Observe(sim),rng_before=rngBefore,rng_after=Counters(run)}));
 }
}
"""


@pytest.fixture(scope="module")
def harness(engine, tmp_path_factory):
    path = tmp_path_factory.mktemp("giant-transition")
    refs = {"Sts2Headless": engine / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll",
            "GodotSharp": engine / "src/Sts2Headless/bin/Debug/net9.0/GodotSharp.dll",
            "sts2": engine / "lib/sts2.dll", "0Harmony": engine / "lib/0Harmony.dll"}
    (path / "probe.csproj").write_text(
        '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
        '<TargetFramework>net9.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings><Nullable>enable</Nullable>'
        '</PropertyGroup><ItemGroup>' + ''.join(f'<Reference Include="{k}"><HintPath>{v}</HintPath></Reference>'
                                               for k, v in refs.items()) + '</ItemGroup></Project>')
    (path / "Program.cs").write_text(HARNESS)
    result = subprocess.run(["dotnet", "build", str(path / "probe.csproj"), "--nologo", "-v:q"],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return path / "bin/Debug/net9.0/probe.dll"


def run_probe(engine, harness, mode):
    result = subprocess.run([os.environ.get("AUTOSPIRE_DOTNET", "dotnet"), str(harness), str(engine), mode],
                            cwd=engine, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    return json.loads(next(line for line in reversed(result.stdout.splitlines()) if line.startswith("{")))


def evidence(state):
    proof = state["replay_evidence"]
    assert proof["creature_history_version"] == 3
    assert proof["creature_death_transition_version"] == 1
    assert [r["cursor"] for r in proof["creature_events"]] == list(range(len(proof["creature_events"])))
    return proof


@pytest.mark.integration
def test_actual_fatal_card_damage_is_followed_by_three_same_object_transition_stages(engine, harness):
    data = run_probe(engine, harness, "positive")
    before = evidence(data["before"])
    proof = evidence(data["after"])
    rows = proof["creature_events"][len(before["creature_events"]):]
    assert [r["event"] for r in rows] == ["hit", "death_transition_max_hp", "death_transition_hp",
                                        "death_transition_complete"]
    hit, maximum, hp, complete = rows
    assert hit["was_target_killed"] is True and hit["unblocked_damage"] == 5
    for row in rows[1:]:
        assert row["target_ref"] == row["death_creature_ref"] == row["cause_owner_ref"] == hit["target_ref"]
        assert row["target_kind"] == row["monster_kind"] == "MONSTER.WATERFALL_GIANT"
        assert row["cause_power_kind"] == "POWER.STEAM_ERUPTION_POWER"
        assert row["fatal_hit_cursor"] == hit["cursor"] and row["was_removal_prevented"] is False
        assert row["requested"] == "999999999" and row["operation"] == "steam_eruption_about_to_blow"
        assert row["transition_ref"] == maximum["transition_ref"]
        assert row["combat_ref"] == before["creature_combat_ref"]
    assert maximum["before_max_hp"] < maximum["after_max_hp"] == 999999999 and maximum["current_hp"] == 0
    assert (hp["before"], hp["after"], hp["delta"], hp["max_hp"]) == (0, 999999999, 999999999, 999999999)
    assert hp["before_is_alive"] is False and hp["after_is_alive"] is True
    assert complete["current_hp"] == complete["max_hp"] == 999999999
    assert complete["hp_display"] == "InfiniteWithoutNumbers" and complete["is_about_to_blow"] is True
    assert complete["force_transition"] is True and complete["expected_move_matches"] is True
    assert complete["requested_move_ref"] == complete["actual_next_move_ref"] == complete["actual_current_state_ref"]
    assert complete["requested_state_id"] == complete["actual_next_state_id"] == complete["actual_current_state_id"] == "ABOUT_TO_BLOW_MOVE"
    assert all(complete[k] is True for k in ("max_setter_attempted", "hp_setter_attempted", "max_write_observed", "hp_write_observed"))
    assert proof["pending_creature_death_transitions"] == []
    adapter = ObservationAdapter(game_build="24724944", ascension=0)
    assert adapter.encode(data["after"]) == adapter.encode({k: v for k, v in data["after"].items() if k != "replay_evidence"})


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["direct_trigger", "direct_compound", "bare_setter", "prevented", "foreign"])
def test_sentinel_or_power_presence_never_grants_owned_transition(engine, harness, mode):
    data = run_probe(engine, harness, mode)
    proof = evidence(data["after"])
    new = proof["creature_events"][len(evidence(data["before"])["creature_events"]):]
    assert not any(r["event"].startswith("death_transition_") for r in new)
    assert proof["pending_creature_death_transitions"] == []
    if mode in {"direct_trigger", "direct_compound", "bare_setter"}:
        assert any(r["event"] == "hp_assignment" for r in new)


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["listener_current", "listener_negative", "listener_max", "listener_throw", "listener_other",
                                 "nested_trigger", "changed_move", "pending", "max_noop", "preempt_hp"])
def test_listener_fault_nested_invocation_and_pending_boundaries_remain_explicit(engine, harness, mode):
    data = run_probe(engine, harness, mode)
    proof = evidence(data["after"])
    rows = proof["creature_events"][len(evidence(data["before"])["creature_events"]):]
    if mode in {"listener_current", "listener_negative", "listener_max"}:
        assert any(r["event"] == "hp_assignment" for r in rows)
    elif mode == "listener_other":
        assert len(proof["player_hp_changes"]) == len(data["before"]["replay_evidence"]["player_hp_changes"]) + 1
        writes = [r for r in rows if r["event"] == "death_transition_hp"]
        assert len(writes) == 1 and writes[0]["target_kind"] == "MONSTER.WATERFALL_GIANT"
    elif mode == "listener_throw":
        for response in (data["result"], data["rejected_observation"]):
            assert response["type"] == "error"
            assert "intentional HP listener failure" in response["message"]
        assert any(r["event"] == "death_transition_incomplete" and r["reason"] == "faulted" for r in rows)
        assert not any(r["event"] == "death_transition_complete" for r in rows)
    elif mode == "nested_trigger":
        # The direct nested call has its own unowned frame, not the Steam ticket.
        assert len({r["transition_ref"] for r in rows if "transition_ref" in r}) == 1
        assert sum(r["event"] == "death_transition_hp" for r in rows) == 1
    elif mode in {"max_noop", "preempt_hp"}:
        complete = next(r for r in rows if r["event"] == "death_transition_complete")
        key = "max" if mode == "max_noop" else "hp"
        assert complete[key + "_setter_attempted"] is True and complete[key + "_write_observed"] is False
        assert any(r["event"] == "death_transition_incomplete" and r["reason"] == "missing_actual_hp_write" for r in rows)
    elif mode == "changed_move":
        complete = next(r for r in rows if r["event"] == "death_transition_complete")
        assert complete["requested_state_id"] == "ABOUT_TO_BLOW_MOVE"
        assert complete["actual_next_state_id"] == complete["actual_current_state_id"] == "EXPLODE_MOVE"
    else:
        middle = evidence(data["middle"])
        assert len(middle["pending_creature_death_transitions"]) == 1
        assert not any(r["event"] == "death_transition_complete" for r in middle["creature_events"])
        # The actual death was direct zeroing, not a matching native hit. A
        # consumer must reject the null fatal evidence rather than fill its HP.
        complete = next(r for r in rows if r["event"] == "death_transition_complete")
        assert complete["fatal_hit_cursor"] is None
    assert proof["pending_creature_death_transitions"] == []
