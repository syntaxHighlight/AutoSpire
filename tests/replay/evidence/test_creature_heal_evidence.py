"""Enemy healing is proven by real ordered field writes, separate from source hits."""

import json
import os
import subprocess
from decimal import Decimal
from pathlib import Path

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient
from autospire.game.observation import ObservationAdapter


@pytest.fixture(scope="module")
def engine():
    configured = os.environ.get("AUTOSPIRE_ENGINE")
    if not configured:
        pytest.skip("requires isolated creature-heal native engine")
    return Path(configured).resolve()


def events(state):
    proof = state["replay_evidence"]
    assert proof["creature_history_version"] in {2, 3}
    rows = proof["creature_events"]
    assert [r["cursor"] for r in rows] == list(range(len(rows)))
    assert all(r["combat_ref"] == proof["creature_combat_ref"] for r in rows)
    return rows


def submit(client, state, *tokens):
    return client.submit(tokens, revision=ActionSpace.from_response(state).revision)


def check_heal(row):
    assert row["event"] == "heal" and row["operation"] == "heal_internal"
    assert row["stage"] == "after_current_hp_write"
    assert row["target_is_enemy"] is True and row["target_is_player"] is False
    assert row["target_is_pet"] is False and row["target_is_alive"] is True
    assert row["actor_ref"] is None and row["card_ref"] is None
    assert 0 <= row["before"] < row["after"] <= row["max_hp"]
    assert row["delta"] == row["after"] - row["before"]
    assert Decimal(row["requested"]) > 0
    assert row["before_is_alive"] == (row["before"] > 0)
    assert row["after_is_alive"] is True


@pytest.mark.integration
def test_real_eye_death_revives_same_native_reference_next_turn(engine):
    with EngineClient(engine, allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "heal-eye",
                        "replay_evidence": True})
        client.request({"cmd": "set_player", "hp": 1000, "max_hp": 1000,
                        "deck": ["BLUDGEON"]})
        state = client.request({"cmd": "enter_room", "type": "combat", "encounter": "FOGMOG_NORMAL"})
        state = submit(client, state, "end_turn")
        eye = next(e for e in state["autospire"]["enemies"] if e["kind"] == "MONSTER.EYE_WITH_TEETH")
        card = next(c for c in state["autospire"]["cards"] if c["zone"] == "hand")
        state = submit(client, state, "play_card", card["ref"], eye["ref"])
        hit = next(e for e in reversed(events(state)) if e["event"] == "hit" and e["target_ref"] == eye["ref"])
        assert hit["was_target_killed"] is True and hit["unblocked_damage"] == 6
        cursor = len(events(state))
        state = submit(client, state, "end_turn")
        healed = [r for r in events(state)[cursor:] if r["event"] == "heal"]
        assert len(healed) == 1
        row = healed[0]
        check_heal(row)
        assert row["target_ref"] == eye["ref"] and row["target_kind"] == "MONSTER.EYE_WITH_TEETH"
        assert (row["before"], row["after"], row["max_hp"], row["requested"]) == (0, 6, 6, "6")
        assert row["before_is_alive"] is False and row["side"] == "enemy"
        assert any(e["ref"] == eye["ref"] for e in state["autospire"]["enemies"])
        assert not any(r["event"] == "spawn" and r["target_ref"] == eye["ref"] for r in events(state)[cursor:])
        adapter = ObservationAdapter(game_build="24724944", ascension=0)
        assert adapter.encode(state) == adapter.encode({k: v for k, v in state.items() if k != "replay_evidence"})


@pytest.mark.integration
def test_real_siphon_heal_is_between_move_and_power_and_keeps_history_prefix(engine):
    with EngineClient(engine, allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "heal-siphon",
                        "replay_evidence": True})
        client.request({"cmd": "set_player", "hp": 1000, "max_hp": 1000,
                        "deck": ["BLUDGEON"]})
        state = client.request({"cmd": "enter_room", "type": "combat",
                                "encounter": "WATERFALL_GIANT_BOSS"})
        previous = events(state)
        opening = state["replay_evidence"]["creature_opening_cursor"]
        for _ in range(4):
            card = next(c for c in state["autospire"]["cards"] if c["zone"] == "hand")
            giant = next(e for e in state["autospire"]["enemies"] if e["kind"] == "MONSTER.WATERFALL_GIANT")
            state = submit(client, state, "play_card", card["ref"], giant["ref"])
            state = submit(client, state, "end_turn")
            if any(r["event"] == "heal" for r in events(state)):
                break
        rows = events(state)
        assert rows[:len(previous)] == previous
        assert state["replay_evidence"]["creature_opening_cursor"] == opening
        healed = [r for r in rows if r["event"] == "heal"]
        assert len(healed) == 1
        row = healed[0]
        check_heal(row)
        assert row["target_ref"] == giant["ref"] and row["requested"] == "10" and row["delta"] == 10
        before = rows[row["cursor"] - 1]
        after = rows[row["cursor"] + 1]
        assert before["event"] == "move" and before["state_id"] == "SIPHON_MOVE"
        assert before["actor_ref"] == row["target_ref"]
        assert after["event"] == "power" and after["power_kind"] == "POWER.STEAM_ERUPTION_POWER"
        assert after["n"] == 3 and after["target_ref"] == row["target_ref"]


HARNESS = r"""
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.Json;
using HarmonyLib;
using Sts2Headless;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.ValueProps;
class Probe {
 const BindingFlags Hidden=BindingFlags.NonPublic|BindingFlags.Instance;
 static void AfterNoopHeal(Creature __instance,decimal __0) {
  if(__0==0m)__instance.SetCurrentHpInternal(__instance.CurrentHp+1);
 }
 static void AfterNoopNegative(Creature __instance,decimal __0) {
  if(__0==0m)__instance.SetCurrentHpInternal(0);
 }
 static void Good(Dictionary<string,object?> result) { if(result.GetValueOrDefault("type")?.ToString()=="error")throw new Exception(JsonSerializer.Serialize(result)); }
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
 static Dictionary<string,object?> Observe(RunSimulator sim) {
  var state=(Dictionary<string,object?>)typeof(RunSimulator).GetMethod("DetectDecisionPoint",Hidden)!.Invoke(sim,null)!;
  sim.AddAutoSpireObservation(state);return state;
 }
 static void Main(string[] args) {
  AssemblyLoadContext.Default.Resolving+=(ctx,name)=>{var p=Path.Combine(args[0],"lib",name.Name+".dll");return File.Exists(p)?ctx.LoadFromAssemblyPath(p):null;};Run(args[1]);
 }
 [MethodImpl(MethodImplOptions.NoInlining)] static void Run(string scenario) {
  var sim=new RunSimulator();Good(sim.StartRun("Ironclad",seed:"heal-field-write",replayEvidence:true));
  Good(sim.EnterRoom("combat",scenario=="fractional"?"WATERFALL_GIANT_BOSS":"PHANTASMAL_GARDENERS_ELITE",null));
  var run=(RunState)typeof(RunSimulator).GetField("_runState",Hidden)!.GetValue(sim)!;
  var enemies=run.Players[0].Creature.CombatState!.Enemies.ToList();var a=enemies[0];var b=enemies.Last();
  // Arrange missing HP through actual native loss arithmetic; there is no fake evidence.
  a.LoseHpInternal(10m,ValueProp.Unpowered);if(b!=a)b.LoseHpInternal(10m,ValueProp.Unpowered);
  var state=Observe(sim);var evidence=(Dictionary<string,object?>)state["replay_evidence"]!;
  var cursor=((System.Collections.ICollection)evidence["creature_events"]!).Count;
  var rngBefore=Counters(run);var hpBefore=a.CurrentHp;var maxHp=a.MaxHp;
  if(scenario=="fractional") {
   CreatureCmd.Heal(a,1.75m,playAnim:false).GetAwaiter().GetResult();
   CreatureCmd.Heal(a,1000m,playAnim:false).GetAwaiter().GetResult();
   CreatureCmd.Heal(a,1m,playAnim:false).GetAwaiter().GetResult(); // full HP: no actual write
  } else if(scenario=="nested") {
   var nested=false;Action<int,int> listener=(_,_)=>{
    if(nested)return;nested=true;a.SetCurrentHpInternal(a.CurrentHp+2);
    CreatureCmd.Heal(b,3m,playAnim:false).GetAwaiter().GetResult();
   };
   a.CurrentHpChanged+=listener;CreatureCmd.Heal(a,1m,playAnim:false).GetAwaiter().GetResult();a.CurrentHpChanged-=listener;
  } else if(scenario=="same_target") {
   var nested=false;Action<int,int> listener=(_,_)=>{
    if(nested)return;nested=true;CreatureCmd.Heal(a,2m,playAnim:false).GetAwaiter().GetResult();
   };
   a.CurrentHpChanged+=listener;CreatureCmd.Heal(a,1m,playAnim:false).GetAwaiter().GetResult();a.CurrentHpChanged-=listener;
  } else if(scenario=="exception") {
   Action<int,int> listener=(_,_)=>throw new InvalidOperationException("real listener failure");
   a.CurrentHpChanged+=listener;try { CreatureCmd.Heal(a,1m,playAnim:false).GetAwaiter().GetResult(); }catch(InvalidOperationException){}finally{a.CurrentHpChanged-=listener;}
   a.SetCurrentHpInternal(a.CurrentHp+1);CreatureCmd.Heal(b,2m,playAnim:false).GetAwaiter().GetResult();
  } else if(scenario=="noop") {
   new Harmony("autospire.tests.heal-noop-postfix").Patch(typeof(Creature).GetMethod("HealInternal")!,
    postfix:new HarmonyMethod(typeof(Probe).GetMethod("AfterNoopHeal",BindingFlags.NonPublic|BindingFlags.Static)));
   a.HealInternal(0m);
  } else if(scenario=="negative") {
   a.LoseHpInternal(1m,ValueProp.Unpowered);a.HealInternal(-1m);
   a.SetCurrentHpInternal(a.CurrentHp+1); // explicit unsupported positive assignment
  } else if(scenario=="negative_listener") {
   var nested=false;Action<int,int> listener=(_,_)=>{
    if(nested)return;nested=true;a.SetCurrentHpInternal(0);
    CreatureCmd.Heal(b,2m,playAnim:false).GetAwaiter().GetResult();
   };
   a.CurrentHpChanged+=listener;CreatureCmd.Heal(a,1m,playAnim:false).GetAwaiter().GetResult();a.CurrentHpChanged-=listener;
  } else if(scenario=="negative_noop") {
   new Harmony("autospire.tests.heal-noop-negative").Patch(typeof(Creature).GetMethod("HealInternal")!,
    postfix:new HarmonyMethod(typeof(Probe).GetMethod("AfterNoopNegative",BindingFlags.NonPublic|BindingFlags.Static)));
   a.HealInternal(0m);a.SetCurrentHpInternal(1); // assignment outside the scope remains positive
  } else throw new Exception("unknown scenario");
  var final=Observe(sim);
  Console.WriteLine(JsonSerializer.Serialize(new{scenario,cursor,hp_before=hpBefore,max_hp=maxHp,rng_before=rngBefore,rng_after=Counters(run),state=final}));
 }
}
"""


@pytest.fixture(scope="module")
def heal_harness(engine, tmp_path_factory):
    directory = tmp_path_factory.mktemp("creature-heal")
    refs = {
        "Sts2Headless": engine / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll",
        "GodotSharp": engine / "src/Sts2Headless/bin/Debug/net9.0/GodotSharp.dll",
        "sts2": engine / "lib/sts2.dll",
        "0Harmony": engine / "lib/0Harmony.dll",
    }
    project = directory / "heal.csproj"
    project.write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
                       '<TargetFramework>net9.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings>'
                       '<Nullable>enable</Nullable></PropertyGroup><ItemGroup>'
                       + "".join(f'<Reference Include="{name}"><HintPath>{path}</HintPath></Reference>'
                                 for name, path in refs.items()) + '</ItemGroup></Project>')
    (directory / "Program.cs").write_text(HARNESS)
    build = subprocess.run(["dotnet", "build", str(project), "--nologo", "-v:q"],
                           cwd=engine, capture_output=True, text=True, timeout=60)
    assert build.returncode == 0, build.stdout + build.stderr
    return directory / "bin/Debug/net9.0/heal.dll"


@pytest.mark.integration
@pytest.mark.parametrize("scenario", ["fractional", "nested", "same_target", "exception", "negative", "noop",
                                    "negative_listener", "negative_noop"])
def test_exact_heal_write_scope_order_clamp_and_restoration(engine, heal_harness, scenario):
    result = subprocess.run([os.environ.get("AUTOSPIRE_DOTNET", "dotnet"), str(heal_harness),
                             str(engine), scenario], cwd=engine,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    output = json.loads(next(line for line in reversed(result.stdout.splitlines()) if line.startswith("{")))
    state = output["state"]
    rows = events(state)[output["cursor"]:]
    assert output["rng_before"] and output["rng_before"] == output["rng_after"]
    for row in rows:
        if row["event"] == "heal":
            check_heal(row)
        else:
            assert row["event"] == "hp_assignment" and row["operation"] == "assignment"
            assert row["requested"] is None
    if scenario == "fractional":
        assert [r["event"] for r in rows] == ["heal", "heal"]
        assert rows[0]["requested"] == "1.75" and rows[0]["delta"] == 1
        assert rows[0]["before"] == output["hp_before"]
        assert rows[1]["before"] == rows[0]["after"]
        assert rows[1]["requested"] == "1000" and rows[1]["after"] == output["max_hp"]
    elif scenario == "nested":
        assert [r["event"] for r in rows] == ["heal", "hp_assignment", "heal"]
        assert [r["delta"] for r in rows] == [1, 2, 3]
        assert rows[0]["target_ref"] == rows[1]["target_ref"] != rows[2]["target_ref"]
        assert rows[0]["after"] == rows[1]["before"]
    elif scenario == "same_target":
        assert [r["event"] for r in rows] == ["heal", "heal"]
        assert [r["delta"] for r in rows] == [1, 2]
        assert rows[0]["target_ref"] == rows[1]["target_ref"]
        assert rows[0]["after"] == rows[1]["before"]
    elif scenario == "exception":
        assert [r["event"] for r in rows] == ["heal", "hp_assignment", "heal"]
        assert rows[0]["target_ref"] == rows[1]["target_ref"] != rows[2]["target_ref"]
    elif scenario == "negative":
        assert [r["event"] for r in rows] == ["hp_assignment", "hp_assignment"]
        assert [r["delta"] for r in rows] == [-1, 1]
        assert rows[0]["after"] == rows[1]["before"]
    elif scenario == "negative_listener":
        assert [r["event"] for r in rows] == ["heal", "hp_assignment", "heal"]
        assert rows[0]["target_ref"] == rows[1]["target_ref"] != rows[2]["target_ref"]
        assert rows[0]["after"] == rows[1]["before"]
        assert rows[1]["after"] == 0 and rows[1]["delta"] < 0
        assert rows[1]["after_is_alive"] is False
    elif scenario == "negative_noop":
        assert [r["event"] for r in rows] == ["hp_assignment", "hp_assignment"]
        assert rows[0]["before"] == output["hp_before"] and rows[0]["after"] == 0
        assert rows[0]["delta"] == -output["hp_before"] and rows[1]["delta"] == 1
    else:
        assert len(rows) == 1 and rows[0]["event"] == "hp_assignment" and rows[0]["delta"] == 1
    adapter = ObservationAdapter(game_build="24724944", ascension=0)
    assert adapter.encode(state) == adapter.encode({k: v for k, v in state.items() if k != "replay_evidence"})
