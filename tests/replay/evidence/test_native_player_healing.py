"""Native Heal requests retain their own setter results, including no-op calls."""

import json
import os
import subprocess
from decimal import Decimal
from pathlib import Path

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient
from autospire.replay.evidence.player_healing import prove_player_heal
from tests.replay.evidence.test_creature_heal_evidence import HARNESS

PLAYER_RUN = r"""
 [MethodImpl(MethodImplOptions.NoInlining)] static void Run(string scenario) {
  var sim=new RunSimulator();Good(sim.StartRun("Ironclad",seed:"player-heal-receipt",replayEvidence:true));
  Good(sim.EnterRoom("combat","SLUDGE_SPINNER_WEAK",null));
  var run=(RunState)typeof(RunSimulator).GetField("_runState",Hidden)!.GetValue(sim)!;
  var player=run.Players[0].Creature;
  player.LoseHpInternal(10m,ValueProp.Unpowered);
  if(scenario=="capped_max")player.SetMaxHpInternal(999999998m);
  var before=Observe(sim);var counters=Counters(run);
  if(scenario=="fractional") {
   CreatureCmd.Heal(player,1.75m,playAnim:false).GetAwaiter().GetResult();
   CreatureCmd.Heal(player,1000m,playAnim:false).GetAwaiter().GetResult();
   CreatureCmd.Heal(player,1m,playAnim:false).GetAwaiter().GetResult();
  } else if(scenario=="nested") {
   var nested=false;Action<int,int> listener=(_,_)=>{
    if(nested)return;nested=true;player.SetCurrentHpInternal(player.CurrentHp+2);
    CreatureCmd.Heal(player,3m,playAnim:false).GetAwaiter().GetResult();
   };
   player.CurrentHpChanged+=listener;CreatureCmd.Heal(player,1m,playAnim:false).GetAwaiter().GetResult();
   player.CurrentHpChanged-=listener;
  } else if(scenario=="exception") {
   Action<int,int> listener=(_,_)=>throw new InvalidOperationException("real listener failure");
   player.CurrentHpChanged+=listener;
   try { CreatureCmd.Heal(player,1m,playAnim:false).GetAwaiter().GetResult(); }catch(InvalidOperationException){}
   finally { player.CurrentHpChanged-=listener; }
   player.SetCurrentHpInternal(player.CurrentHp+1);
   CreatureCmd.Heal(player,2m,playAnim:false).GetAwaiter().GetResult();
  } else if(scenario=="noop_postfix") {
   new Harmony("autospire.tests.player-heal-noop-postfix").Patch(typeof(Creature).GetMethod("HealInternal")!,
    postfix:new HarmonyMethod(typeof(Probe).GetMethod("AfterNoopHeal",BindingFlags.NonPublic|BindingFlags.Static)));
   player.HealInternal(0m);
  } else if(scenario=="async") {
   System.Threading.Tasks.Task.Run(async()=>await CreatureCmd.Heal(player,2.5m,playAnim:false)).GetAwaiter().GetResult();
  } else if(scenario=="max_hp"||scenario=="capped_max") {
   CreatureCmd.GainMaxHp(player,7.5m).GetAwaiter().GetResult();
  } else throw new Exception("unknown scenario");
  Console.WriteLine(JsonSerializer.Serialize(new{scenario,before,state=Observe(sim),rng_before=counters,rng_after=Counters(run)}));
 }
}
"""


@pytest.fixture(scope="module")
def native_engine():
    configured = os.environ.get("AUTOSPIRE_ENGINE")
    if not configured:
        pytest.skip("requires pinned native .NET 9 engine")
    return Path(configured).resolve()


@pytest.fixture(scope="module")
def player_heal_harness(native_engine, tmp_path_factory):
    directory = tmp_path_factory.mktemp("player-heal-receipts")
    refs = {
        "Sts2Headless": native_engine / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll",
        "GodotSharp": native_engine / "src/Sts2Headless/bin/Debug/net9.0/GodotSharp.dll",
        "sts2": native_engine / "lib/sts2.dll",
        "0Harmony": native_engine / "lib/0Harmony.dll",
    }
    project = directory / "playerheal.csproj"
    project.write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
                       '<TargetFramework>net9.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings>'
                       '<Nullable>enable</Nullable></PropertyGroup><ItemGroup>'
                       + "".join(f'<Reference Include="{name}"><HintPath>{path}</HintPath></Reference>'
                                 for name, path in refs.items()) + '</ItemGroup></Project>')
    # Reuse only the existing assembly resolver, RNG snapshot and observing
    # helpers. The player scenarios execute real commands; no evidence is forged.
    (directory / "Program.cs").write_text(HARNESS[:HARNESS.index(" [MethodImpl")] + PLAYER_RUN)
    build = subprocess.run(["dotnet", "build", str(project), "--nologo", "-v:q"],
                           cwd=native_engine, capture_output=True, text=True, timeout=60)
    assert build.returncode == 0, build.stdout + build.stderr
    return directory / "bin/Debug/net9.0/playerheal.dll"


@pytest.mark.integration
@pytest.mark.parametrize("scenario", ["fractional", "nested", "exception", "noop_postfix", "async", "max_hp", "capped_max"])
def test_native_heal_receipts_scope_and_noop(native_engine, player_heal_harness, scenario):
    result = subprocess.run([os.environ.get("AUTOSPIRE_DOTNET", "dotnet"), str(player_heal_harness),
                             str(native_engine), scenario], cwd=native_engine,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr
    output = json.loads(next(line for line in reversed(result.stdout.splitlines()) if line.startswith("{")))
    before, state = output["before"], output["state"]
    old, new = before["replay_evidence"], state["replay_evidence"]
    assert output["rng_before"] and output["rng_before"] == output["rng_after"]
    assert new["player_heal_history_version"] == new["player_max_hp_history_version"] == 1
    prior, hp_prior = len(old["player_heals"]), len(old["player_hp_changes"])
    receipts, writes = new["player_heals"][prior:], new["player_hp_changes"][hp_prior:]
    assert new["player_heals"][:prior] == old["player_heals"]
    assert [r["cursor"] for r in receipts] == list(range(prior, prior + len(receipts)))
    assert all(r["player_ref"] == new["energy_player_ref"] and r["entered_setter"] is True for r in receipts)
    if scenario == "fractional":
        assert [Decimal(r["requested"]) for r in receipts] == [Decimal("1.75"), 1000, 1]
        assert [r["after"] - r["before"] for r in receipts] == [1, 9, 0]
        assert [r["write_cursor"] for r in receipts] == [hp_prior, hp_prior + 1, None]
        assert len(writes) == 2 and all(r["status"] == "completed" for r in receipts)
    elif scenario == "nested":
        assert [r["requested"] for r in receipts] == ["1", "3"]
        assert [r["delta"] for r in writes] == [1, 2, 3]
        assert [r["write_cursor"] for r in receipts] == [hp_prior, hp_prior + 2]
        assert receipts[0]["after"] == receipts[0]["before"] + 1
        assert receipts[1]["before"] == receipts[0]["after"] + 2
    elif scenario == "exception":
        assert [r["status"] for r in receipts] == ["faulted", "completed"]
        assert [r["write_cursor"] for r in receipts] == [hp_prior, hp_prior + 2]
        assert [r["delta"] for r in writes] == [1, 1, 2]
    elif scenario == "noop_postfix":
        assert len(receipts) == 1 and receipts[0]["requested"] == "0"
        assert receipts[0]["write_cursor"] is None and receipts[0]["after"] == receipts[0]["before"]
        assert len(writes) == 1 and writes[0]["delta"] == 1
    elif scenario == "async":
        assert len(receipts) == len(writes) == 1
        assert receipts[0]["requested"] == "2.5" and receipts[0]["write_cursor"] == hp_prior
        assert writes[0]["delta"] == 2
    else:
        maximum = new["player_max_hp_changes"][len(old["player_max_hp_changes"]):]
        assert len(maximum) == len(receipts) == len(writes) == 1
        expected = 1 if scenario == "capped_max" else 7
        assert maximum[0]["delta"] == writes[0]["delta"] == expected
        assert Decimal(receipts[0]["requested"]) == expected
        assert receipts[0]["max_hp"] == maximum[0]["after"]
        assert receipts[0]["max_hp_cursor"] == len(old["player_max_hp_changes"]) + 1


@pytest.mark.integration
@pytest.mark.parametrize("hp", [30, 55, 70])
def test_rest_modified_heal_uses_actual_native_request(native_engine, hp):
    with EngineClient(native_engine, allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "rest-heal-request",
                        "replay_evidence": True})
        client.request({"cmd": "set_player", "hp": hp, "max_hp": 70, "relics": ["REGAL_PILLOW"]})
        before = client.request({"cmd": "enter_room", "type": "rest_site"})
        choices = [c for c in before["autospire"]["choices"] if c["kind"] == "HEAL" and c["enabled"]]
        assert len(choices) == 1
        after = client.submit(("choose_option", choices[0]["ref"]), revision=ActionSpace.from_response(before).revision)
        source = dict(src="heal", d=36, hp=hp+36, act=1,
                      floor=after["replay_evidence"]["player_heals"][-1]["floor"])
        proof = prove_player_heal(before, after, source, player_kind="CHARACTER.IRONCLAD", maximum=70, exact=True)
        assert Decimal(choices[0]["stats"]["heal"]) == 21
        assert Decimal(proof["requested"]) == 36
        assert proof["after"] == min(hp + 36, 70)
        assert proof["write_cursor"] is None if hp == 70 else type(proof["write_cursor"]) is int
