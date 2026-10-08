"""Native play hooks freeze cross-flow ordering without changing card execution."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient
from autospire.game.observation import ObservationAdapter


@pytest.fixture(scope="module")
def engine():
    if not os.environ.get("AUTOSPIRE_ENGINE"):
        pytest.skip("requires isolated preplay native engine")
    return Path(os.environ["AUTOSPIRE_ENGINE"]).resolve()


def evidence(state):
    proof = state["replay_evidence"]
    assert proof["card_play_creature_order_version"] == 1
    assert proof["card_payment_version"] == 1
    for play in proof["played_cards"]:
        assert play["combat_ref"] == proof["creature_combat_ref"]
        assert type(play["creature_cursor"]) is int
        assert 0 <= play["creature_cursor"] <= len(proof["creature_events"])
        assert type(play["upgrade"]) is int and play["upgrade"] >= 0
    cursors = [row["creature_cursor"] for row in proof["played_cards"]]
    assert cursors == sorted(cursors)
    return proof


def submit(client, state, *prefix):
    return client.submit(prefix, revision=ActionSpace.from_response(state).revision)


@pytest.mark.integration
@pytest.mark.parametrize("character,buff,card,power,cost", [
    ("Ironclad", "ONE_TWO_PUNCH", "ANGER", "ONE_TWO_PUNCH_POWER", 0),
    ("Ironclad", "ONE_TWO_PUNCH", "STRIKE_IRONCLAD", "ONE_TWO_PUNCH_POWER", 1),
    ("Defect", "SIGNAL_BOOST", "CONSUMING_SHADOW", "SIGNAL_BOOST_POWER", 2),
])
def test_native_repeat_power_is_before_play_hook_and_payment_is_spent_once(
    engine, character, buff, card, power, cost,
):
    with EngineClient(engine, allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": character, "seed": "preplay-order",
                        "replay_evidence": True})
        client.request({"cmd": "set_player", "deck": [buff, card]})
        before = client.request({"cmd": "enter_room", "type": "combat",
                                 "encounter": "WATERFALL_GIANT_BOSS"})
        buff_card = next(c for c in before["autospire"]["cards"]
                         if c["zone"] == "hand" and c["kind"] == "CARD." + buff)
        before = submit(client, before, "play_card", buff_card["ref"])
        old = evidence(before)
        selected = next(c for c in before["autospire"]["cards"]
                        if c["zone"] == "hand" and c["kind"] == "CARD." + card)
        target = before["autospire"]["enemies"][0]["ref"]
        prefix = ("play_card", selected["ref"], target) if character == "Ironclad" else (
            "play_card", selected["ref"],
        )
        after = submit(client, before, *prefix)
        proof = evidence(after)
        assert proof["played_cards"][:len(old["played_cards"])] == old["played_cards"]
        assert proof["creature_events"][:len(old["creature_events"])] == old["creature_events"]
        plays = proof["played_cards"][len(old["played_cards"]):]
        assert len(plays) == 2
        assert [p["play_index"] for p in plays] == [0, 1]
        assert all(p["play_count"] == 2 and p["auto"] is False for p in plays)
        assert all(p["ref"] == selected["ref"] and p["upgrade"] == selected["upgrade"] for p in plays)
        assert [p["cost_paid"] for p in plays] == [cost, cost]
        assert all(p["stars_paid"] == 0 for p in plays)
        assert after["energy"] == before["energy"] - cost
        consumed = next(r for r in proof["creature_events"][len(old["creature_events"]):]
                        if r["event"] == "power" and r["power_kind"] == "POWER." + power and r["n"] == -1)
        assert consumed["cursor"] < plays[0]["creature_cursor"]
        assert plays[0]["creature_cursor"] == consumed["cursor"] + 1
        hits = [r for r in proof["creature_events"][plays[0]["creature_cursor"]:]
                if r["event"] == "hit"]
        if character == "Ironclad":
            assert len(hits) == 2
            assert plays[0]["creature_cursor"] == hits[0]["cursor"]
            assert plays[1]["creature_cursor"] == hits[1]["cursor"]
            assert all(r["target_ref"] == target for r in hits)
        adapter = ObservationAdapter(game_build="24724944", ascension=0)
        assert adapter.encode(after) == adapter.encode({k: v for k, v in after.items() if k != "replay_evidence"})


@pytest.mark.integration
@pytest.mark.parametrize("prefix", [("play_card", "unknown-card"),
                                    ("play_card", "real-card", "unknown-target")])
def test_unknown_input_is_rejected_without_producing_play_evidence(engine, prefix):
    with EngineClient(engine, allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "preplay-invalid",
                        "replay_evidence": True})
        client.request({"cmd": "set_player", "deck": ["STRIKE_IRONCLAD"]})
        state = client.request({"cmd": "enter_room", "type": "combat",
                                "encounter": "WATERFALL_GIANT_BOSS"})
        card = next(c for c in state["autospire"]["cards"] if c["zone"] == "hand")
        prefix = tuple(card["ref"] if p == "real-card" else p for p in prefix)
        with pytest.raises(ValueError):
            submit(client, state, *prefix)
        assert evidence(client.current)["played_cards"] == []


@pytest.mark.integration
def test_crossflow_evidence_is_private_and_opt_in(engine):
    with EngineClient(engine, allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "preplay-off"})
        state = client.request({"cmd": "enter_room", "type": "combat",
                                "encounter": "WATERFALL_GIANT_BOSS"})
        assert "replay_evidence" not in state
        assert "card_play_creature_order_version" not in state["autospire"]


HARNESS = r"""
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
using MegaCrit.Sts2.Core.Runs;
class Probe {
 const BindingFlags Hidden=BindingFlags.NonPublic|BindingFlags.Instance;
 static string mode=""; static bool nested;
 static CardModel manual=null!, other=null!;static Creature target=null!;
 static PlayerChoiceContext context=null!;
 static void SaveContext(PlayerChoiceContext __0,bool __2) { if(!__2)context=__0; }
 static void AfterCount(CardModel __1,ref Task __result) {
  if(__1!=manual||nested)return;nested=true;__result=Then(__result);
 }
 static async Task Then(Task original) {
  await original;
  if(mode=="nested_auto")await CardCmd.AutoPlay(context,other,null);
  else await CardSelectCmd.FromHandForUpgrade(context,manual.Owner,manual);
 }
 static void Good(Dictionary<string,object?> state) {
  if(state.GetValueOrDefault("type")?.ToString()=="error")throw new Exception(JsonSerializer.Serialize(state));
 }
 static object Observe(RunSimulator sim,Dictionary<string,object?> state) {
  Good(state);sim.AddAutoSpireObservation(state);return state;
 }
 static void Main(string[] args) {
  AssemblyLoadContext.Default.Resolving+=(ctx,name)=>{var p=Path.Combine(args[0],"lib",name.Name+".dll");return File.Exists(p)?ctx.LoadFromAssemblyPath(p):null;};Run(args[1]);
 }
 [MethodImpl(MethodImplOptions.NoInlining)] static void Run(string scenario) {
  mode=scenario;var sim=new RunSimulator();Good(sim.StartRun("Ironclad",seed:"preplay-seam",replayEvidence:true));
  Good(sim.SetPlayer(JsonSerializer.Deserialize<Dictionary<string,JsonElement>>("{\"deck\":[\"STRIKE_IRONCLAD\",\"DEFEND_IRONCLAD\",\"ANGER\"]}")!));
  var initial=sim.EnterRoom("combat","WATERFALL_GIANT_BOSS",null);Good(initial);
  var run=(RunState)typeof(RunSimulator).GetField("_runState",Hidden)!.GetValue(sim)!;
  var player=run.Players[0];manual=player.PlayerCombatState!.Hand.Cards.Single(c=>c.Id.Entry=="STRIKE_IRONCLAD");
  other=player.PlayerCombatState.Hand.Cards.Single(c=>c.Id.Entry=="DEFEND_IRONCLAD");target=player.Creature.CombatState!.Enemies[0];
  if(mode!="upgrade_freeze") {
   var harmony=new Harmony("autospire.tests.preplay-hooks");
   harmony.Patch(typeof(CardModel).GetMethod("OnPlayWrapper")!,prefix:new HarmonyMethod(typeof(Probe).GetMethod("SaveContext",BindingFlags.Static|BindingFlags.NonPublic)));
   harmony.Patch(typeof(Hook).GetMethod("AfterModifyingCardPlayCount")!,postfix:new HarmonyMethod(typeof(Probe).GetMethod("AfterCount",BindingFlags.Static|BindingFlags.NonPublic)));
  }
  var after=sim.ExecuteAction("play_card",new(){["card_index"]=player.PlayerCombatState.Hand.Cards.ToList().IndexOf(manual),["target_index"]=0});
  object? during=null;
  if(mode=="prehook_selection") {
   during=JsonSerializer.Serialize(Observe(sim,after));
   after=sim.ExecuteAction("select_cards",new(){["indices"]="0"});
  } else if(mode=="upgrade_freeze") { manual.UpgradeInternal();manual.FinalizeUpgradeInternal(); }
  Console.WriteLine(JsonSerializer.Serialize(new{scenario,during,card_current_upgrade=manual.CurrentUpgradeLevel,state=Observe(sim,after)}));
 }
}
"""


@pytest.fixture(scope="module")
def harness(engine, tmp_path_factory):
    directory = tmp_path_factory.mktemp("preplay-evidence")
    refs = {"Sts2Headless": engine / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll",
            "GodotSharp": engine / "src/Sts2Headless/bin/Debug/net9.0/GodotSharp.dll",
            "sts2": engine / "lib/sts2.dll", "0Harmony": engine / "lib/0Harmony.dll"}
    project = directory / "probe.csproj"
    project.write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
                       '<TargetFramework>net9.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings>'
                       '<Nullable>enable</Nullable></PropertyGroup><ItemGroup>'
                       + "".join(f'<Reference Include="{k}"><HintPath>{v}</HintPath></Reference>'
                                 for k, v in refs.items()) + '</ItemGroup></Project>')
    (directory / "Program.cs").write_text(HARNESS)
    result = subprocess.run(["dotnet", "build", str(project), "--nologo", "-v:q"],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return directory / "bin/Debug/net9.0/probe.dll"


@pytest.mark.integration
@pytest.mark.parametrize("scenario", ["upgrade_freeze", "nested_auto", "prehook_selection"])
def test_native_hook_identity_and_order_make_unsupported_boundaries_explicit(engine, harness, scenario):
    run = subprocess.run([os.environ.get("AUTOSPIRE_DOTNET", "dotnet"), str(harness), str(engine), scenario],
                         cwd=engine, capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stdout + run.stderr
    data = json.loads(next(line for line in reversed(run.stdout.splitlines()) if line.startswith("{")))
    proof = evidence(data["state"])
    plays = proof["played_cards"]
    if scenario == "upgrade_freeze":
        assert data["card_current_upgrade"] == 1
        assert len(plays) == 1 and plays[0]["upgrade"] == 0
    elif scenario == "nested_auto":
        # A cursor alone cannot assign root input ancestry. A strict consumer must
        # refuse this next auto row rather than search ahead for the manual row.
        assert len(plays) == 2 and [p["auto"] for p in plays] == [True, False]
        assert [p["kind"] for p in plays] == ["CARD.DEFEND_IRONCLAD", "CARD.STRIKE_IRONCLAD"]
        assert [p["cost_paid"] for p in plays] == [0, 1]
        assert plays[0]["creature_cursor"] == plays[1]["creature_cursor"]
    else:
        during = json.loads(data["during"])
        assert during["decision"] == "card_select"
        assert evidence(during)["played_cards"] == []
        assert len(plays) == 1 and plays[0]["auto"] is False
        # No hook row exists until the real selection is finished; this interface
        # does not claim proof of a still-suspended pre-hook manual operation.
        assert len(proof["selections"]) == 1
