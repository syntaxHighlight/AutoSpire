"""Potion completion is the actual AfterPotionUsed prefix, before its reactions."""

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
        pytest.skip("requires isolated potion-use evidence engine")
    return Path(os.environ["AUTOSPIRE_ENGINE"]).resolve()


CURSORS = {
    "creature_cursor": "creature_events", "play_cursor": "played_cards", "draw_cursor": "drawn_cards",
    "generated_cursor": "generated_cards", "departure_cursor": "card_departures",
    "flush_cursor": "hand_flushes", "selection_cursor": "selections", "hp_cursor": "player_hp_changes",
    "player_damage_cursor": "player_damage_received", "gold_cursor": "gold_changes",
    "energy_cursor": "energy_changes",
    "turn_end_card_cursor": "turn_end_card_events",
    "blocked_auto_cursor": "blocked_auto_events",
}


def evidence(state):
    proof = state["replay_evidence"]
    assert type(proof["potion_use_history_version"]) is int
    assert proof["potion_use_history_version"] == 3
    assert proof["turn_end_card_history_version"] == 4
    assert proof["blocked_auto_history_version"] == 2
    assert [m["cursor"] for m in proof["potion_uses"]] == list(range(len(proof["potion_uses"])))
    for marker in proof["potion_uses"]:
        assert marker["stage"] == "after_potion_used_prefix"
        assert marker["owner_ref"] == proof["potion_use_owner_ref"]
        assert marker["player_ref"] == proof["potion_use_player_ref"]
        assert marker["owner_run_ref"] == marker["run_ref"] == proof["potion_use_run_ref"]
        assert marker["turn_end_card_combat_ref"] == marker["blocked_auto_combat_ref"] == marker["creature_combat_ref"]
        assert type(marker["blocked_auto_cursor"]) is int and marker["blocked_auto_cursor"] >= 0
        assert marker["blocked_auto_pending"] == []
        if marker["creature_combat_ref"] is None:
            assert marker["turn_end_card_cursor"] is None
            assert marker["blocked_auto_cursor"] == 0
        else:
            assert type(marker["turn_end_card_cursor"]) is int and marker["turn_end_card_cursor"] >= 0
    return proof


def submit(client, state, *prefix):
    return client.submit(prefix, revision=ActionSpace.from_response(state).revision)


def begin(client, potions, *, relics=()):
    client.request({"cmd": "start_run", "character": "Ironclad", "seed": "potion-marker",
                    "replay_evidence": True})
    client.request({"cmd": "set_player", "potions": list(potions), "relics": list(relics),
                    "deck": ["STRIKE_IRONCLAD", "DEFEND_IRONCLAD", "ANGER"]})
    return client.request({"cmd": "enter_room", "type": "combat", "encounter": "WATERFALL_GIANT_BOSS"})


@pytest.mark.integration
@pytest.mark.parametrize("kind,targeted", [("FIRE_POTION", True), ("WEAK_POTION", True),
                                         ("EXPLOSIVE_AMPOULE", False)])
def test_actual_use_freezes_exact_identity_location_and_all_cursor_scopes(engine, kind, targeted):
    with EngineClient(engine, allow_debug=True) as client:
        before = begin(client, [kind])
        old = evidence(before)
        potion = before["autospire"]["potions"][0]
        target = before["autospire"]["enemies"][0]
        prefix = ("use_potion", potion["ref"], target["ref"]) if targeted else ("use_potion", potion["ref"])
        after = submit(client, before, *prefix)
        proof = evidence(after)
        assert proof["potion_uses"][:len(old["potion_uses"])] == old["potion_uses"]
        assert len(proof["potion_uses"]) == len(old["potion_uses"]) + 1
        marker = proof["potion_uses"][-1]
        assert marker["potion_ref"] == potion["ref"] and marker["potion_kind"] == "POTION." + kind
        assert marker["target_ref"] == (target["ref"] if targeted else None)
        assert marker["target_kind"] == (target["kind"] if targeted else None)
        assert marker["combat_ref"] == marker["history_combat_ref"] == marker["creature_combat_ref"] == old["creature_combat_ref"]
        assert marker["round"] == marker["history_round"] == before["round"]
        assert marker["act"] == before["context"]["act"]
        assert marker["floor"] == before["context"]["floor"]
        for key, family in CURSORS.items():
            assert type(marker[key]) is int and marker[key] == len(proof[family])
        assert marker["creature_cursor"] > len(old["creature_events"])
        assert after["autospire"]["potions"] == []
        adapter = ObservationAdapter(game_build="24724944", ascension=0)
        assert adapter.encode(after) == adapter.encode({k: v for k, v in after.items() if k != "replay_evidence"})


@pytest.mark.integration
def test_real_belt_buckle_reaction_is_after_marker_not_in_prefix(engine):
    with EngineClient(engine, allow_debug=True) as client:
        before = begin(client, ["WEAK_POTION"], relics=["BELT_BUCKLE"])
        potion = before["autospire"]["potions"][0]
        target = before["autospire"]["enemies"][0]
        after = submit(client, before, "use_potion", potion["ref"], target["ref"])
        proof = evidence(after)
        marker = proof["potion_uses"][-1]
        before_row = proof["creature_events"][marker["creature_cursor"] - 1]
        after_row = proof["creature_events"][marker["creature_cursor"]]
        assert before_row["power_kind"] == "POWER.WEAK_POWER" and before_row["target_ref"] == target["ref"]
        assert after_row["event"] == "power" and after_row["power_kind"] == "POWER.DEXTERITY_POWER"
        assert after_row["n"] == 2 and after_row["target_ref"] == marker["player_ref"]
        assert marker["creature_cursor"] < len(proof["creature_events"])


@pytest.mark.integration
def test_same_kind_instances_and_new_combat_do_not_reset_run_markers(engine):
    with EngineClient(engine, allow_debug=True) as client:
        state = begin(client, ["FIRE_POTION", "FIRE_POTION"])
        potions = list(state["autospire"]["potions"])
        target = state["autospire"]["enemies"][0]["ref"]
        for potion in potions:
            state = submit(client, state, "use_potion", potion["ref"], target)
        proof = evidence(state)
        assert [m["potion_ref"] for m in proof["potion_uses"]] == [p["ref"] for p in potions]
        assert len({m["potion_ref"] for m in proof["potion_uses"]}) == 2
        preserved = proof["potion_uses"]
        state = client.request({"cmd": "enter_room", "type": "combat", "encounter": "GREMLIN_MERC_NORMAL"})
        assert evidence(state)["potion_uses"] == preserved
        assert state["replay_evidence"]["creature_combat_ref"] != preserved[0]["history_combat_ref"]


@pytest.mark.integration
def test_selection_must_finish_before_marker_and_selection_cursor_is_run_scoped(engine):
    with EngineClient(engine, allow_debug=True) as client:
        state = begin(client, ["ATTACK_POTION"])
        potion = state["autospire"]["potions"][0]
        pending = submit(client, state, "use_potion", potion["ref"])
        assert pending["decision"] == "card_select" and evidence(pending)["potion_uses"] == []
        candidates = ActionSpace.from_response(pending).selection.candidates
        state = submit(client, pending, "select_cards", next(iter(candidates)), "finish")
        proof = evidence(state)
        marker = proof["potion_uses"][-1]
        assert marker["selection_cursor"] == len(proof["selections"]) == 1
        assert marker["generated_cursor"] == len(proof["generated_cards"]) == 1
        state = client.request({"cmd": "enter_room", "type": "combat", "encounter": "GREMLIN_MERC_NORMAL"})
        state = client.request({"cmd": "set_player", "potions": ["WEAK_POTION"]})
        potion = state["autospire"]["potions"][0]
        target = state["autospire"]["enemies"][0]
        state = submit(client, state, "use_potion", potion["ref"], target["ref"])
        proof = evidence(state)
        newer = proof["potion_uses"][-1]
        assert proof["potion_uses"][0] == marker
        assert newer["history_combat_ref"] != marker["history_combat_ref"]
        assert newer["generated_cursor"] == 0 and newer["selection_cursor"] == 1


@pytest.mark.integration
def test_noncombat_use_preserves_nullable_supplied_combat_and_opt_out(engine):
    with EngineClient(engine, allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "potion-noncombat",
                        "replay_evidence": True})
        state = client.request({"cmd": "set_player", "potions": ["FRUIT_JUICE"]})
        potion = state["autospire"]["potions"][0]
        after = submit(client, state, "use_potion", potion["ref"])
        marker = evidence(after)["potion_uses"][-1]
        assert marker["combat_ref"] is None and marker["round"] is None
        assert marker["history_combat_ref"] is None and marker["creature_cursor"] is None
        assert all(marker[key] is None for key in ("play_cursor", "draw_cursor", "generated_cursor",
                                                   "departure_cursor", "flush_cursor", "turn_end_card_cursor"))
        assert all(type(marker[key]) is int for key in ("selection_cursor", "hp_cursor",
                                                       "player_damage_cursor", "gold_cursor", "energy_cursor", "blocked_auto_cursor"))
    with EngineClient(engine, allow_debug=True) as client:
        state = client.request({"cmd": "start_run", "character": "Ironclad", "seed": "potion-opt-out"})
        assert "replay_evidence" not in state
        assert "potion_use_history_version" not in state["autospire"]


HARNESS = r"""
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.Json;
using Sts2Headless;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.ValueProps;
class Probe {
 const BindingFlags Hidden=BindingFlags.Instance|BindingFlags.NonPublic;
 static void Good(Dictionary<string,object?> state) {if(state.GetValueOrDefault("type")?.ToString()=="error")throw new Exception(JsonSerializer.Serialize(state));}
 static object Observe(RunSimulator sim,Dictionary<string,object?> state) {Good(state);sim.AddAutoSpireObservation(state);return state;}
 static void Main(string[] args) {
  AssemblyLoadContext.Default.Resolving+=(ctx,n)=>{var p=Path.Combine(args[0],"lib",n.Name+".dll");return File.Exists(p)?ctx.LoadFromAssemblyPath(p):null;};Run(args[1]);
 }
 [MethodImpl(MethodImplOptions.NoInlining)] static void Run(string mode) {
  var sim=new RunSimulator();Good(sim.StartRun("Ironclad",seed:"potion-marker-harness",replayEvidence:true));
  Good(sim.SetPlayer(JsonSerializer.Deserialize<Dictionary<string,JsonElement>>("{\"potions\":[\"FIRE_POTION\"]}")!));
  var initial=sim.EnterRoom("combat",mode=="terminal"?"SHRINKER_BEETLE_WEAK":"GREMLIN_MERC_NORMAL",null);Good(initial);
  var run=(RunState)typeof(RunSimulator).GetField("_runState",Hidden)!.GetValue(sim)!;
  var player=run.Players[0];var combat=player.Creature.CombatState!;var target=combat.Enemies[0];var potion=player.Potions.Single();
  if(mode=="terminal"||mode=="reactive_death")target.LoseHpInternal(target.CurrentHp-5,ValueProp.Unpowered);
  if(mode=="floor") {
   for(var i=0;i<3;i++)run.AppendToMapPointHistory(default,default,null);
   run.CurrentActIndex=1;run.AppendToMapPointHistory(default,default,null);run.ActFloor=1;
  }
  var before=JsonSerializer.Serialize(Observe(sim,sim.SetPlayer(new())));
  var after=sim.ExecuteAction("use_potion",new(){["potion_index"]=0,["target_index"]=0});Good(after);
  if(mode=="duplicate") {Hook.AfterPotionUsed(run,combat,potion,target).GetAwaiter().GetResult();}
  var final=mode=="duplicate"?sim.SetPlayer(new()):after;
  var previous=JsonSerializer.Serialize(Observe(sim,final));
  if(mode=="epoch") {
   sim.ReleaseOwnedLifetime();RunManager.Instance.CleanUp(graceful:false);
   final=sim.StartRun("Ironclad",seed:"new-player-epoch",replayEvidence:true);Good(final);
  }
  Console.WriteLine(JsonSerializer.Serialize(new{mode,before,previous,total_floor=run.TotalFloor,act_floor=run.ActFloor,current_act=run.CurrentActIndex,state=Observe(sim,final)}));
 }
}
"""


@pytest.fixture(scope="module")
def harness(engine, tmp_path_factory):
    directory = tmp_path_factory.mktemp("potion-use-evidence")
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
@pytest.mark.parametrize("mode", ["terminal", "reactive_death", "duplicate", "floor", "epoch"])
def test_actual_terminal_duplicate_hook_and_cumulative_native_floor(engine, harness, mode):
    result = subprocess.run([os.environ.get("AUTOSPIRE_DOTNET", "dotnet"), str(harness), str(engine), mode],
                            cwd=engine, capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    data = json.loads(next(line for line in reversed(result.stdout.splitlines()) if line.startswith("{")))
    before = json.loads(data["before"])
    proof = evidence(data["state"])
    markers = proof["potion_uses"]
    if mode == "terminal":
        assert data["state"]["decision"] == "reward_screen" and len(markers) == 1
        marker = markers[0]
        assert marker["combat_ref"] == marker["history_combat_ref"] == before["replay_evidence"]["creature_combat_ref"]
        assert marker["creature_combat_ref"] == marker["history_combat_ref"]
        hit = proof["creature_events"][marker["creature_cursor"] - 1]
        assert hit["event"] == "hit" and hit["was_target_killed"] is True
        assert hit["target_ref"] == marker["target_ref"] and hit["unblocked_damage"] == 5
    elif mode == "reactive_death":
        assert data["state"]["decision"] == "combat_play" and len(markers) == 1
        marker = markers[0]
        delta = proof["creature_events"][len(before["replay_evidence"]["creature_events"]):marker["creature_cursor"]]
        assert [r["event"] for r in delta] == ["hit", "spawn", "spawn"]
        assert delta[0]["target_ref"] == marker["target_ref"]
        assert delta[0]["was_target_killed"] is True
        assert marker["target_ref"] not in {e["ref"] for e in data["state"]["autospire"]["enemies"]}
    elif mode == "duplicate":
        assert len(markers) == 2 and markers[0]["potion_ref"] == markers[1]["potion_ref"]
        assert markers[0]["cursor"] == 0 and markers[1]["cursor"] == 1
        # The observer records both actual hook calls; it never silently dedups
        # a malformed extra completion that the consumer must reject.
    elif mode == "floor":
        assert len(markers) == 1
        marker = markers[0]
        assert marker["floor"] == data["total_floor"] > data["act_floor"]
        assert marker["act_floor"] == data["act_floor"] == 1
        assert marker["act"] == data["current_act"] + 1 == 2
    else:
        previous = evidence(json.loads(data["previous"]))
        assert previous["potion_uses"] and proof["potion_uses"] == []
        assert proof["potion_use_owner_ref"] != previous["potion_use_owner_ref"]
        assert proof["potion_use_player_ref"] != previous["potion_use_player_ref"]
        assert proof["potion_use_run_ref"] != previous["potion_use_run_ref"]
