"""Opening RNG counters freeze at the recorder's actual synchronous prefix."""

import json
import os
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient
from autospire.game.observation import ObservationAdapter
from tests.replay.recovery.test_checkpoint import Native, entrance, public, restore

ROOT = Path(__file__).parents[3]
STREAMS = {
    "up_front",
    "shuffle",
    "unknown_map_point",
    "combat_card_generation",
    "combat_potion_generation",
    "combat_card_selection",
    "combat_energy_costs",
    "combat_targets",
    "monster_ai",
    "niche",
    "combat_orbs",
    "treasure_room_relics",
    "player_rewards",
    "player_shops",
    "player_transformations",
}


@pytest.fixture(scope="module")
def engine():
    if not os.environ.get("AUTOSPIRE_ENGINE"):
        pytest.skip("requires isolated opening RNG engine")
    return Path(os.environ["AUTOSPIRE_ENGINE"]).resolve()


@pytest.fixture
def native(engine, tmp_path):
    instance = Native(engine, tmp_path / "opening-rng.log")
    try:
        yield instance
    finally:
        instance.close()


def snapshot(state):
    ev = state["replay_evidence"]
    assert ev["opening_rng_history_version"] == 1
    row = ev["opening_rng"]
    assert row is not None
    assert row["stage"] == "before_combat_start_prefix" and row["error"] is None
    assert row["capture_count"] == 1 and set(row["rng_state"]) == STREAMS
    assert all(type(v) is int and v >= 0 for v in row["rng_state"].values())
    assert row["combat_ref"] == ev["creature_combat_ref"] == ev["energy_combat_ref"]
    assert row["player_ref"] == ev["energy_player_ref"]
    assert row["pcs_ref"] == ev["energy_pcs_ref"]
    assert row["run_ref"] == ev["potion_use_run_ref"]
    return row


@pytest.mark.integration
@pytest.mark.parametrize("character,profile", [("Ironclad", None), ("Regent", "regent3_locked")])
def test_actual_first_entrance_and_restore_same_prefix_new_identity_epoch(
    native, character, profile
):
    initial = entrance(native, character=character, profile=profile)
    opening = deepcopy(snapshot(initial))
    cp = initial["replay_evidence"]["checkpoint"]
    # Pre-room save is a genuinely earlier stage: initial deck setup/shuffle and
    # encounter initialization happen before the exact BeforeCombatStart prefix.
    assert (
        cp["saved_projection"]["rng"]["rngs"]["shuffle"]["counter"]
        < opening["rng_state"]["shuffle"]
    )
    assert cp["floor"] + 1 == opening["floor"] == cp["entry_floor"]
    restored = restore(native, cp)
    after = snapshot(restored)
    assert after["rng_state"] == opening["rng_state"]
    assert all(
        after[key] != opening[key] for key in ("combat_ref", "player_ref", "pcs_ref", "run_ref")
    )
    assert after["act"] == opening["act"] and after["floor"] == opening["floor"]
    assert after["round"] == opening["round"] == 1
    current = native.call({"cmd": "action", "action": "end_turn", "args": {}})
    assert current["replay_evidence"]["opening_rng"] == after


@pytest.mark.integration
def test_before_real_combat_snapshot_is_explicitly_absent(native):
    before = native.call(
        {
            "cmd": "start_run",
            "character": "Ironclad",
            "seed": "opening-rng-empty",
            "replay_evidence": True,
        }
    )
    assert before["replay_evidence"]["opening_rng_history_version"] == 1
    assert before["replay_evidence"]["opening_rng"] is None


@pytest.mark.integration
def test_default_off_and_model_isolation_leave_public_trajectory_unchanged(engine):
    observations = []
    for enabled in (False, True):
        with EngineClient(engine, allow_debug=True) as client:
            client.request(
                {
                    "cmd": "start_run",
                    "character": "Ironclad",
                    "seed": "opening-rng-privacy",
                    "replay_evidence": enabled,
                }
            )
            client.request({"cmd": "set_player", "deck": ["STRIKE_IRONCLAD", "DEFEND_IRONCLAD"]})
            before = client.request(
                {"cmd": "enter_room", "type": "combat", "encounter": "GREMLIN_MERC_NORMAL"}
            )
            after = client.submit(
                ("end_turn",), revision=ActionSpace.from_response(before).revision
            )
            assert ("replay_evidence" in after) is enabled
            adapter = ObservationAdapter(game_build="24724944", ascension=0)
            assert adapter.encode(after) == adapter.encode(
                {k: v for k, v in after.items() if k != "replay_evidence"}
            )
            observations.append((public(before), public(after)))
    assert observations[0] == observations[1]


@pytest.fixture(scope="module")
def harness(engine, tmp_path_factory):
    root = tmp_path_factory.mktemp("opening-rng-prefix")
    apps: dict[Path, Path] = {}

    def build_probe(reference_engine: Path) -> Path:
        reference_engine = reference_engine.resolve()
        if reference_engine in apps:
            return apps[reference_engine]
        build_root = root / ("current" if reference_engine == engine else "baseline")
        build_root.mkdir()
        native = reference_engine / "src/Sts2Headless/bin/Debug/net9.0"
        refs = {
            "Sts2Headless": native / "Sts2Headless.dll",
            "GodotSharp": native / "GodotSharp.dll",
            "sts2": reference_engine / "lib/sts2.dll",
            "0Harmony": reference_engine / "lib/0Harmony.dll",
        }
        project = build_root / "opening-rng-prefix.csproj"
        project.write_text(
            '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
            '<TargetFramework>net9.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings>'
            '</PropertyGroup><ItemGroup>'
            + "".join(
                f'<Reference Include="{name}"><HintPath>{path.resolve()}</HintPath></Reference>'
                for name, path in refs.items()
            )
            + "</ItemGroup></Project>"
        )
        (build_root / "Program.cs").write_text(HARNESS)
        result = subprocess.run(
            ["dotnet", "build", str(project), "--nologo", "-v:q"],
            cwd=reference_engine,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        app = build_root / "bin/Debug/net9.0/opening-rng-prefix.dll"
        apps[reference_engine] = app
        return app

    def run(mode, *, baseline=None):
        reference_engine = Path(baseline or engine).resolve()
        app = build_probe(reference_engine)
        result = subprocess.run(
            [
                os.environ.get("AUTOSPIRE_DOTNET", "dotnet"),
                str(app),
                str(reference_engine),
                mode,
            ],
            cwd=reference_engine,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return json.loads(next(line for line in result.stdout.splitlines() if line.startswith("{")))

    return run


@pytest.mark.integration
@pytest.mark.parametrize("relic", ["plain", "snecko"])
def test_snapshot_matches_independent_same_hook_prefix_not_current_decision(harness, relic):
    output = harness(relic)
    row = snapshot({"replay_evidence": output["evidence"]})
    assert row["rng_state"] == output["prefix_rng"]
    assert output["prefix_hand_count"] == 0  # listeners and turn-one draw not yet run
    assert output["decision_hand_count"] > 0
    assert row["rng_state"] == output["frozen_after_turn"]["rng_state"]
    if relic == "snecko":
        assert (
            row["rng_state"]["combat_energy_costs"] < output["decision_rng"]["combat_energy_costs"]
        )
        assert row["rng_state"] != output["decision_rng"]


@pytest.mark.integration
def test_duplicate_prefix_cannot_overwrite_first_frozen_counters(harness):
    output = harness("duplicate")
    assert output["duplicate"]["rng_state"] == output["evidence"]["opening_rng"]["rng_state"]
    assert output["duplicate"]["capture_count"] == 2
    assert output["duplicate"]["rng_state"] != output["decision_rng"]


@pytest.mark.integration
def test_to_serializable_snapshot_does_not_change_complete_rng_odds_bags_or_inputs(harness):
    off, on = harness("off"), harness("plain")
    for value in (off, on):
        for field in ("save_time", "start_time", "run_time"):
            value["native_save"].pop(field, None)
    assert off["native_save"] == on["native_save"]


@pytest.mark.integration
def test_added_snapshot_is_read_only_against_frozen_pre_slice_trajectory(harness):
    baseline = ROOT / ".local/diagnostics/replay-iteration-4/turn-end-card-evidence-engine"
    if not baseline.exists():
        pytest.skip("requires frozen pre-opening native engine")
    old, new = harness("plain", baseline=baseline), harness("plain")
    assert old["prefix_rng"] == new["prefix_rng"] and old["decision_rng"] == new["decision_rng"]
    for value in (old, new):
        for field in ("save_time", "start_time", "run_time"):
            value["native_save"].pop(field, None)
    assert old["native_save"] == new["native_save"]


HARNESS = r"""
using System.Collections;
using System.Reflection;
using System.Runtime.Loader;
using System.Text.Json;
using HarmonyLib;
using Sts2Headless;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
class Probe {
    static Dictionary<string,int> prefix;
    static int hand;
    static readonly BindingFlags priv=BindingFlags.Instance|BindingFlags.NonPublic;
    static Dictionary<string,int> Counters(ICombatState combat) {
        var map=new Dictionary<string,int>();
        void Collect(object obj,string pre) {
            var dict=(IDictionary)obj.GetType().GetProperty("Rngs")!.GetValue(obj)!;
            foreach(DictionaryEntry e in dict) {
                var name=e.Key.ToString()!;
                var snake=string.Concat(name.Select((c,i)=>(i>0&&char.IsUpper(c)?"_":"")+char.ToLowerInvariant(c)));
                map[pre+snake]=Convert.ToInt32(e.Value!.GetType().GetField("counter")!.GetValue(e.Value));
            }
        }
        Collect(combat.RunState.Rng.ToSerializable(),"");
        Collect(combat.Players[0].PlayerRng.ToSerializable(),"player_"); return map;
    }
    static void SamePrefix(ICombatState __1) {
        prefix=Counters(__1); hand=__1.Players[0].PlayerCombatState.Hand.Cards.Count;
    }
    static void Main(string[] args) {
        AssemblyLoadContext.Default.Resolving+=(ctx,name)=> {
            var path=Path.Combine(args[0],"lib",name.Name+".dll");return File.Exists(path)?ctx.LoadFromAssemblyPath(path):null;
        };
        Run(args[1]);
    }
    static void Run(string mode) {
        var sim=new RunSimulator(); sim.StartRun("Ironclad",seed:"opening-rng-prefix",replayEvidence:mode!="off");
        if (mode is "snecko" or "duplicate") sim.SetPlayer(JsonSerializer.Deserialize<Dictionary<string,JsonElement>>("{\"relics\":[\"SNECKO_EYE\"]}")!);
        var h=new Harmony("opening-rng-independent-prefix");
        h.Patch(AccessTools.Method(typeof(Hook),nameof(Hook.BeforeCombatStart)),prefix:new HarmonyMethod(typeof(Probe),nameof(SamePrefix)){priority=Priority.Last});
        sim.EnterRoom("combat","GREMLIN_MERC_NORMAL",null);
        var run=(RunState)typeof(RunSimulator).GetField("_runState",priv)!.GetValue(sim)!;
        var combat=run.Players[0].Creature.CombatState!;
        Dictionary<string,object?> State() { var s=sim.SetPlayer(new Dictionary<string,JsonElement>());sim.AddAutoSpireObservation(s);return s; }
        var before=State(); var decision=Counters(combat);
        object duplicate=null;
        if (mode=="duplicate") {
            typeof(RunSimulator).GetMethod("CaptureReplayOpeningRng",BindingFlags.Static|BindingFlags.NonPublic)!.Invoke(null,new object[]{combat});
            duplicate=((Dictionary<string,object?>)State()["replay_evidence"]!).GetValueOrDefault("opening_rng");
        }
        // Actual native end-turn action, without any source-authored resource state.
        typeof(RunSimulator).GetMethod("ExecuteCoreAction",priv)!.Invoke(sim,new object[]{"end_turn",new Dictionary<string,object?>()});
        var after=State();
        Console.WriteLine(JsonSerializer.Serialize(new Dictionary<string,object?> {
            ["evidence"]=before.GetValueOrDefault("replay_evidence"),["prefix_rng"]=prefix,["prefix_hand_count"]=hand,
            ["decision_rng"]=decision,["decision_hand_count"]=run.Players[0].PlayerCombatState.Hand.Cards.Count,
            ["frozen_after_turn"]=mode=="off"?null:((Dictionary<string,object?>)after["replay_evidence"]!).GetValueOrDefault("opening_rng"),
            ["duplicate"]=duplicate,["native_save"]=JsonDocument.Parse(SaveManager.ToJson(RunManager.Instance.ToSave(null))).RootElement.Clone() }));
    }
}
"""
