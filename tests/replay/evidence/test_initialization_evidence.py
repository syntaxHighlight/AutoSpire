"""Opt-in synthetic initialization pools are diagnostics, never replay admission."""
import json
import os
import shutil
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest

from autospire.game.observation import ObservationAdapter
from tests.replay.recovery.test_checkpoint import Native, public

ROOT = Path(__file__).parents[3]
STAGES = ["run_constructed", "after_set_up_test", "after_generate_rooms", "after_start_run_entry"]
STREAMS = {"up_front", "shuffle", "unknown_map_point", "combat_card_generation", "combat_potion_generation",
    "combat_card_selection", "combat_energy_costs", "combat_targets", "monster_ai", "niche", "combat_orbs",
    "treasure_room_relics", "player_rewards", "player_shops", "player_transformations"}


@pytest.fixture(scope="module")
def engine():
    if not os.environ.get("AUTOSPIRE_ENGINE"):
        pytest.skip("requires isolated initialization evidence engine")
    return Path(os.environ["AUTOSPIRE_ENGINE"]).resolve()


@pytest.fixture
def native(engine, tmp_path):
    value = Native(engine, tmp_path / "initialization.log")
    try:
        yield value
    finally:
        # Natural Program quit/exit; no timeout restart or task cancellation.
        if value.process.poll() is None:
            value.call({"cmd": "quit"})
        assert value.process.wait(timeout=10) == 0
        value.log.close()


def start(**overrides):
    return {"cmd": "start_run", "character": "Ironclad", "seed": "initialization-read-only",
            "first_act": "OVERGROWTH", "replay_evidence": True,
            "replay_initialization_diagnostics": True, "diagnostic_locked_epoch_mask": 0, **overrides}


def snapshots(state):
    evidence = state["replay_evidence"]
    assert evidence["initialization_history_version"] == 1
    rows = evidence["initialization_snapshots"]
    assert [row["stage"] for row in rows] == STAGES
    assert [row["capture_index"] for row in rows] == list(range(4))
    assert all(row["error"] is None and row["capture_count"] == 1 for row in rows)
    for row in rows:
        assert row["run_ref"] == evidence["potion_use_run_ref"]
        assert row["diagnostic_only"] is True
        assert row["owner_ref"] == evidence["potion_use_owner_ref"]
        assert row["player_ref"] == evidence["energy_player_ref"]
        assert set(row["rng_state"]) == STREAMS
        assert all(type(value) is int and value >= 0 for value in row["rng_state"].values())
        assert row["run_unlock_state"] == row["player_unlock_state"]
        assert row["run_unlock_state"]["number_of_runs"] == 999999999
        assert all(bag.keys() == {"is_populated", "deques", "mp_fallback_deque", "original_relics", "refresh_allowed"}
                   for bag in [row["shared_relic_bag"], row["player_relic_bag"]])
    assert rows[0]["rng_state"]["up_front"] == 0
    assert not rows[0]["shared_relic_bag"]["is_populated"]
    assert rows[1]["shared_relic_bag"]["is_populated"] and rows[1]["player_relic_bag"]["is_populated"]
    assert rows[1]["rng_state"]["up_front"] > 0
    assert all(not act["normal_encounters"] for act in rows[1]["acts"])
    assert all(act["normal_encounters"] and act["boss"] is not None for act in rows[2]["acts"])
    assert rows[2]["rng_state"]["up_front"] > rows[1]["rng_state"]["up_front"]
    assert rows[3]["room_kind"] == "EVENT.NEOW"
    return rows


@pytest.mark.integration
def test_actual_stage_bags_queues_domains_and_later_observation_cannot_rewrite(native):
    initial = native.call(start())
    saved = deepcopy(snapshots(initial))
    after = native.call({"cmd": "action", "action": "choose_option", "args": {"option_index": 1}})
    node = next(action["command"] for action in after["autospire"]["legal_actions"]
                if action["tokens"][0] == "select_map_node")
    combat = native.call(node)
    assert combat["replay_evidence"]["initialization_snapshots"] == saved
    assert combat["replay_evidence"]["opening_rng"]["rng_state"] != saved[3]["rng_state"]
    adapter = ObservationAdapter(game_build="24724944", ascension=0)
    assert adapter.encode(combat) == adapter.encode({k: v for k, v in combat.items() if k != "replay_evidence"})


@pytest.mark.integration
@pytest.mark.parametrize("changes", [
    {"replay_initialization_diagnostics": 1}, {"replay_initialization_diagnostics": "true"},
    {"diagnostic_locked_epoch_mask": True}, {"diagnostic_locked_epoch_mask": "32"},
    {"diagnostic_locked_epoch_mask": None}, {"diagnostic_locked_epoch_mask": -1},
    {"diagnostic_locked_epoch_mask": 128}, {"diagnostic_locked_epoch_mask": 1.0},
    {"diagnostic_locked_epoch_mask": 1.5}, {"replay_evidence": False},
    {"unlock_profile": "ironclad3_locked"}, {"diagnostic_extra": 1},
    {"Diagnostic_locked_epoch_mask": 32},
    {"replay_initialization_extra": True}, {"replay_initialization_diagnostics": False},
])
def test_bad_input_rejected_before_first_run_can_mutate(native, changes):
    native.call(start(**changes), error=True)
    assert snapshots(native.call(start()))[0]["rng_state"]["up_front"] == 0


@pytest.mark.integration
def test_missing_mask_is_not_an_implicit_candidate(native):
    command = start()
    command.pop("diagnostic_locked_epoch_mask")
    native.call(command, error=True)
    snapshots(native.call(start()))


@pytest.mark.integration
def test_diagnostic_cannot_replace_live_run_or_apply_to_running_action(native):
    initial = native.call(start())
    native.call(start(diagnostic_locked_epoch_mask=32), error=True)
    native.call({"cmd": "action", "action": "choose_option", "args": {"option_index": 1},
                 "diagnostic_locked_epoch_mask": 32, "replay_initialization_diagnostics": True}, error=True)
    after = native.call({"cmd": "action", "action": "choose_option", "args": {"option_index": 1}})
    assert after["replay_evidence"]["initialization_snapshots"] == snapshots(initial)


@pytest.mark.integration
@pytest.mark.parametrize("evidence", [False, True])
def test_default_off_has_no_initialization_fields(native, evidence):
    state = native.call({"cmd": "start_run", "character": "Ironclad", "seed": "initialization-default-off",
                         "replay_evidence": evidence})
    assert ("replay_evidence" in state) is evidence
    if evidence:
        assert "initialization_history_version" not in state["replay_evidence"]
        assert "initialization_snapshots" not in state["replay_evidence"]


@pytest.fixture(scope="module")
def harness(engine, tmp_path_factory):
    root = tmp_path_factory.mktemp("initialization-read-only")
    native = engine / "src/Sts2Headless/bin/Debug/net9.0"
    refs = {"Sts2Headless": native / "Sts2Headless.dll", "GodotSharp": native / "GodotSharp.dll",
            "sts2": engine / "lib/sts2.dll", "0Harmony": engine / "lib/0Harmony.dll"}
    project = root / "initialization-read-only.csproj"
    project.write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
        '<TargetFramework>net9.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings></PropertyGroup><ItemGroup>'
        + ''.join(f'<Reference Include="{name}"><HintPath>{path.resolve()}</HintPath></Reference>'
                  for name, path in refs.items()) + '</ItemGroup></Project>')
    (root / "Program.cs").write_text(HARNESS)
    result = subprocess.run(["dotnet", "build", str(project), "--nologo", "-v:q"],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr

    def run(mode, *, baseline=None):
        copies = {}
        if baseline:
            for name in ("Sts2Headless.dll", "GodotSharp.dll"):
                target = root / "bin/Debug/net9.0" / name
                copies[target] = target.read_bytes()
                shutil.copyfile(baseline / "src/Sts2Headless/bin/Debug/net9.0" / name, target)
        try:
            result = subprocess.run([os.environ.get("AUTOSPIRE_DOTNET", "dotnet"),
                str(root / "bin/Debug/net9.0/initialization-read-only.dll"), str(baseline or engine), mode],
                cwd=engine, capture_output=True, text=True, timeout=45)
        finally:
            for path, data in copies.items():
                path.write_bytes(data)
        assert result.returncode == 0, result.stdout + result.stderr
        return json.loads(next(line for line in result.stdout.splitlines() if line.startswith("{")))
    return run


def stable_save(value):
    value = deepcopy(value)
    for key in ("save_time", "start_time", "run_time"):
        value.pop(key, None)
    return value


@pytest.mark.integration
def test_mask0_read_only_whole_bundle_matches_default_off_and_frozen_9c(harness):
    baseline = ROOT / ".local/diagnostics/replay-iteration-4/blocked-auto-evidence-request-closure-engine"
    assert baseline.exists()
    old, off, on = harness("off", baseline=baseline), harness("off"), harness("on")
    for candidate in (off, on):
        assert [public(state) for state in candidate["responses"]] == [public(state) for state in old["responses"]]
        assert stable_save(candidate["native_save"]) == stable_save(old["native_save"])
        assert candidate["all_unlocks_before"] == candidate["all_unlocks_after"] == old["all_unlocks_before"]
    snapshots(on["responses"][0])
    assert "initialization_snapshots" not in off["responses"][0]["replay_evidence"]


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["on", "mask32", "mask64", "mask96"])
def test_actual_bit_configuration_all_singleton_unchanged_and_capture_never_draws(harness, mode):
    output = harness(mode)
    rows = snapshots(output["responses"][0])
    mask = 0 if mode == "on" else int(mode[4:])
    epochs = set(rows[0]["run_unlock_state"]["revealed_epochs"])
    assert ("IRONCLAD3_EPOCH" not in epochs) is bool(mask & 32)
    assert ("IRONCLAD6_EPOCH" not in epochs) is bool(mask & 64)
    assert output["all_unlocks_before"] == output["all_unlocks_after"]
    assert output["forbidden_calls_during_capture"] == 0
    assert output["before_after_direct_read_same"] is True


@pytest.mark.integration
def test_duplicate_stage_rejected_without_overwriting_first_frozen_capture(harness):
    output = harness("duplicate")
    assert output["duplicate_rejected"] is True
    assert output["frozen_after_duplicate"] == snapshots(output["responses"][0])


@pytest.mark.integration
@pytest.mark.parametrize("changes", [
    {"diagnostic_locked_card_epoch_mask": True}, {"diagnostic_locked_card_epoch_mask": "1"},
    {"diagnostic_locked_card_epoch_mask": None}, {"diagnostic_locked_card_epoch_mask": 1.0},
    {"diagnostic_locked_card_epoch_mask": 8}, {"diagnostic_locked_card_epoch_mask": -1},
    {"diagnostic_locked_card_epoch_mask": 0, "character": "Silent"},
    {"diagnostic_locked_card_epoch_mask": 1, "replay_initialization_diagnostics": False},
    {"diagnostic_locked_card_epoch_mask": 0, "replay_evidence": False},
    {"diagnostic_locked_card_epoch_mask_extra": 1},
])
def test_card_mask_bad_inputs_rejected_before_initialization(native, changes):
    native.call(start(character="Defect", **{k: v for k, v in changes.items() if k != "character"})
                | ({"character": changes["character"]} if "character" in changes else {}), error=True)
    rows = snapshots(native.call(start(character="Defect")))
    assert rows[0]["requested_locked_card_epoch_mask"] is None
    assert rows[0]["synthetic_locked_card_epoch_mask"] == 0


@pytest.mark.integration
@pytest.mark.parametrize("mask", [0, 1, 2, 4, 7])
def test_defect_card_bits_capture_actual_unlocks_and_legacy_mask_unchanged(native, mask):
    state = native.call(start(character="Defect", diagnostic_locked_epoch_mask=32,
                              diagnostic_locked_card_epoch_mask=mask))
    for row in snapshots(state):
        epochs = set(row["player_unlock_state"]["revealed_epochs"])
        assert row["requested_locked_card_epoch_mask"] == row["synthetic_locked_card_epoch_mask"] == mask
        assert row["synthetic_locked_epoch_mask"] == 32
        assert "DEFECT3_EPOCH" not in epochs and "DEFECT6_EPOCH" in epochs
        for bit, epoch in enumerate(["DEFECT2_EPOCH", "DEFECT5_EPOCH", "DEFECT7_EPOCH"]):
            assert (epoch not in epochs) is bool(mask & (1 << bit))
        assert "DEFECT4_EPOCH" in epochs


@pytest.mark.integration
def test_real_reward_populate_wholebundle_off_on_and_old_ce8_have_identical_public_save_rng(harness):
    baseline = ROOT / ".local/diagnostics/replay-iteration-4/initialization-evidence-engine"
    old, off, on = harness("reward_off", baseline=baseline), harness("reward_off"), harness("reward_on")
    for candidate in (off, on):
        assert [public(s) for s in candidate["responses"]] == [public(s) for s in old["responses"]]
        assert stable_save(candidate["native_save"]) == stable_save(old["native_save"])
        assert candidate["all_unlocks_before"] == candidate["all_unlocks_after"] == old["all_unlocks_before"]
    evidence = on["responses"][-1]["replay_evidence"]
    assert all(row["requested_locked_card_epoch_mask"] == 0 for row in evidence["initialization_snapshots"])
    assert evidence["initialization_reward_history_version"] == 1
    rows = evidence["initialization_card_rewards"]
    assert len(rows) == 2 and rows[0]["completed"] is True and rows[1]["repeated_populate"] is True
    assert rows[1]["completed"] is False and rows[1]["error"].startswith("Repeated CardReward Populate")
    assert rows[1]["before"]["options"] == rows[1]["after"]["options"] == rows[0]["after"]["options"]
    assert rows[0] == on["responses"][-3]["replay_evidence"]["initialization_card_rewards"][0]
    first = rows[0]
    assert first["before"]["options"] == []
    assert first["after"]["player_rng"] != first["before"]["player_rng"]
    assert first["after"]["rng_state"]["player_rewards"] > first["before"]["rng_state"]["player_rewards"]
    for i, option in enumerate(first["after"]["options"]):
        assert option["option_index"] == i and option["card_ref"]
        assert option["card_owner_ref"] == first["after"]["owner_ref"]
        assert option["card_player_ref"] == first["after"]["player_ref"]
        assert option["enchantment"]["kind"] == "ENCHANTMENT.GLAM"
        assert option["enchantment"]["amount"] == "1"
    assert evidence["pending_initialization_card_rewards"] == []
    assert evidence["initialization_resource_snapshot"]["error"] is None
    assert on["forbidden_calls_during_capture"] == 0 and on["before_after_direct_read_same"] is True
    assert "initialization_reward_history_version" not in off["responses"][-1]["replay_evidence"]


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["reward_fault", "reward_nested"])
def test_reward_fault_or_same_instance_nested_does_not_claim_original_completion(harness, mode):
    output = harness(mode)
    rows = output["responses"][-1]["replay_evidence"]["initialization_card_rewards"]
    assert rows and all(row["completed"] is False and row["error"] for row in rows)
    if mode == "reward_fault":
        assert output["reward_fault"] is True and rows[0]["original_exception"]
    else:
        assert len(rows) == 2 and all(row["nested_same_reward"] is True for row in rows)
    assert output["responses"][-1]["replay_evidence"]["pending_initialization_card_rewards"] == []


@pytest.mark.integration
def test_foreign_reward_owner_read_is_explicit_error_not_an_owned_snapshot(harness):
    output = harness("reward_foreign")
    assert "Foreign initialization resource diagnostic domain" in output["foreign_reward_read"]["error"]
    assert output["responses"][-1]["replay_evidence"]["initialization_card_rewards"] == []


HARNESS = r'''
using System.Collections;
using System.Reflection;
using System.Runtime.Loader;
using System.Text.Json;
using HarmonyLib;
using Sts2Headless;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Players;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Rooms;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Unlocks;
class Probe {
    static readonly BindingFlags priv=BindingFlags.Instance|BindingFlags.NonPublic;
    static int reading; static int forbidden; static bool reenter;
    static void BeginRead() {reading++;}
    static void EndRead() {reading--;}
    static void ForbidRead() {if(reading>0) {forbidden++;throw new Exception("Mutating API during readonly capture");}}
    static void FailPopulate() {throw new InvalidOperationException("native diagnostic reward test fault");}
    static void NestedPopulate(CardReward __instance) {if(!reenter) {reenter=true;__instance.Populate();}}
    static string Save() => SaveManager.ToJson(RunManager.Instance.ToSave(null));
    static string Unlocks() {
        var serial=UnlockState.all.ToSerializable();
        return JsonSerializer.Serialize(new {epochs=serial.UnlockedEpochs,
            encounters_seen=serial.EncountersSeen.Select(id=>id.ToString()),number_of_runs=serial.NumberOfRuns});
    }
    static string StableSave() {
        var value=System.Text.Json.Nodes.JsonNode.Parse(Save())!.AsObject();
        foreach(var key in new[]{"save_time","start_time","run_time"})value.Remove(key);
        return value.ToJsonString();
    }
    static void Main(string[] args) {
        AssemblyLoadContext.Default.Resolving+=(ctx,name)=> {
            var path=Path.Combine(args[0],"lib",name.Name+".dll");return File.Exists(path)?ctx.LoadFromAssemblyPath(path):null;
        }; Run(args[1]);
    }
    static void Run(string mode) {
        var sim=new RunSimulator();
        typeof(RunSimulator).GetMethod("EnsureModelDbInitialized",BindingFlags.Static|BindingFlags.NonPublic)!.Invoke(null,null);
        var allBefore=Unlocks();
        var capture=typeof(RunSimulator).GetMethod("CaptureInitializationDiagnostic",priv);
        if(capture!=null) {
            var h=new Harmony("initialization-independent-readonly-guard");
            h.Patch(capture,prefix:new HarmonyMethod(typeof(Probe),nameof(BeginRead)),finalizer:new HarmonyMethod(typeof(Probe),nameof(EndRead)));
            foreach(var name in new[]{"InitializationRewardSnapshot","InitializationResourceSnapshot"}) {
                var method=typeof(RunSimulator).GetMethod(name,priv);
                if(method!=null)h.Patch(method,prefix:new HarmonyMethod(typeof(Probe),nameof(BeginRead)),finalizer:new HarmonyMethod(typeof(Probe),nameof(EndRead)));
            }
            h.Patch(AccessTools.Method(typeof(ActModel),nameof(ActModel.PullAncient)),prefix:new HarmonyMethod(typeof(Probe),nameof(ForbidRead)));
            foreach(var m in typeof(RelicGrabBag).GetMethods().Where(m=>m.Name.StartsWith("Pull")||m.Name=="Populate"))
                h.Patch(m,prefix:new HarmonyMethod(typeof(Probe),nameof(ForbidRead)));
            var rng=typeof(RunState).Assembly.GetType("MegaCrit.Sts2.Core.Random.Rng")!;
            foreach(var m in rng.GetMethods().Where(m=>m.DeclaringType==rng&&m.Name.StartsWith("Next")&&!m.ContainsGenericParameters))
                h.Patch(m,prefix:new HarmonyMethod(typeof(Probe),nameof(ForbidRead)));
        }
        var start=typeof(RunSimulator).GetMethod("StartRun")!;
        var values=start.GetParameters().Select(p=>p.HasDefaultValue?p.DefaultValue:null).ToArray();
        var rewardMode=mode.StartsWith("reward_");
        values[0]=rewardMode?"Defect":"Ironclad";values[1]=0;values[2]=rewardMode?"L2MDAV0132SZ":"initialization-read-only";values[4]="OVERGROWTH";values[5]=true;
        if(mode!="off"&&mode!="reward_off") {values[7]=true;values[8]=mode.StartsWith("mask")?int.Parse(mode.Substring(4)):0;}
        if(mode=="reward_on")values[9]=0; // explicit new card-mask zero, not merely its absent default
        Dictionary<string,object?> Observe(Dictionary<string,object?> s) {sim.AddAutoSpireObservation(s);return s;}
        var first=Observe((Dictionary<string,object?>)start.Invoke(sim,values)!);
        if(first.GetValueOrDefault("type")?.ToString()=="error")throw new Exception(JsonSerializer.Serialize(first));
        var responses=new List<Dictionary<string,object?>>{first};
        // The same public dispatcher as Program, including native noncombat
        // continuations. ExecuteCoreAction alone cannot execute Neow choices.
        var action=typeof(RunSimulator).GetMethod("ExecuteAction")!;
        var next=Observe((Dictionary<string,object?>)action.Invoke(sim,new object[]{"choose_option",new Dictionary<string,object?>{{"option_index",rewardMode?2:1}}})!);
        responses.Add(next);
        var node=(Dictionary<string,object?>)((IEnumerable)((Dictionary<string,object?>)next["autospire"]!)["legal_actions"]!)
            .Cast<Dictionary<string,object?>>().First(a=>((string[])a["tokens"]!)[0]=="select_map_node")["command"]!;
        var args=(Dictionary<string,object?>)node["args"]!;
        var combat=Observe((Dictionary<string,object?>)action.Invoke(sim,new object[]{"select_map_node",args})!);
        responses.Add(combat);
        bool rewardFault=false;object foreignRewardRead=null;
        if(rewardMode) {
            var run=(RunState)typeof(RunSimulator).GetField("_runState",priv)!.GetValue(sim)!;
            var player=run.Players.Single();
            var reward=new CardReward(CardCreationOptions.ForRoom(player,RoomType.Monster).WithFlags(CardCreationFlags.IsFromCombat),3,player);
            if(mode=="reward_foreign") {
                var foreign=(Player)typeof(RunSimulator).GetMethod("CreatePlayer",priv)!.Invoke(sim,new object[]{"Defect",UnlockState.all})!;
                var foreignRun=RunState.CreateForTest(players:new[]{foreign},acts:ActModel.GetDefaultList().ToList(),seed:"foreign-reward");
                var foreignReward=new CardReward(CardCreationOptions.ForRoom(foreign,RoomType.Monster),3,foreign);
                foreignRewardRead=typeof(RunSimulator).GetMethod("InitializationRewardSnapshot",priv)!.Invoke(sim,new object[]{foreignReward,"foreign_owner_test"});
            } else {
                if(mode is "reward_fault" or "reward_nested") {
                    var patch=new Harmony("initialization-reward-test-"+mode);
                    patch.Patch(AccessTools.Method(typeof(CardReward),nameof(CardReward.Populate)),prefix:new HarmonyMethod(typeof(Probe),mode=="reward_fault"?nameof(FailPopulate):nameof(NestedPopulate)){priority=Priority.Last});
                }
                try{reward.Populate();}catch(InvalidOperationException){rewardFault=true;}
            }
            Dictionary<string,object?> Read() => Observe((Dictionary<string,object?>)typeof(RunSimulator).GetMethod("DetectDecisionPoint",priv)!.Invoke(sim,null)!);
            responses.Add(Read());responses.Add(Read());
            if(mode is "reward_off" or "reward_on") {reward.Populate();responses.Add(Read());}
        }
        // Independent direct reread after the real trajectory must be pure.
        var before=StableSave(); bool pure=true; object frozen=null;bool duplicateRejected=false;
        if(capture!=null&&mode!="off"&&mode!="reward_off") {
            var run=typeof(RunSimulator).GetField("_runState",priv)!.GetValue(sim)!;
            var bag=run.GetType().GetProperty("SharedRelicGrabBag")!.GetValue(run)!;
            typeof(RunSimulator).GetMethod("InitializationBagSnapshot",BindingFlags.Static|BindingFlags.NonPublic)!.Invoke(null,new[]{bag});
            foreach(var act in (IEnumerable)run.GetType().GetProperty("Acts")!.GetValue(run)!)
                typeof(RunSimulator).GetMethod("InitializationActSnapshot",BindingFlags.Static|BindingFlags.NonPublic)!.Invoke(null,new[]{act});
            pure=before==StableSave();
            if(mode=="duplicate") {
                try {capture.Invoke(sim,new object[]{"after_start_run_entry"});}
                catch(TargetInvocationException e) {duplicateRejected=e.InnerException is InvalidOperationException;}
                var s=Observe((Dictionary<string,object?>)typeof(RunSimulator).GetMethod("DetectDecisionPoint",priv)!.Invoke(sim,null)!);
                frozen=((Dictionary<string,object?>)s["replay_evidence"]!)["initialization_snapshots"];
            }
        }
        Console.WriteLine(JsonSerializer.Serialize(new Dictionary<string,object?>{
            ["responses"]=responses,["native_save"]=JsonDocument.Parse(Save()).RootElement.Clone(),
            ["all_unlocks_before"]=JsonDocument.Parse(allBefore).RootElement.Clone(),
            ["all_unlocks_after"]=JsonDocument.Parse(Unlocks()).RootElement.Clone(),
            ["forbidden_calls_during_capture"]=forbidden,["before_after_direct_read_same"]=pure,
            ["reward_fault"]=rewardFault,["foreign_reward_read"]=foreignRewardRead,
            ["duplicate_rejected"]=duplicateRejected,["frozen_after_duplicate"]=frozen}));
        sim.CleanUp();
    }
}
'''
