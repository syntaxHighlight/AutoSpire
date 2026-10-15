"""Actual command-loop receipts and native continuations for automatic policy v1."""

import os
import subprocess
from collections.abc import Iterator
from pathlib import Path
from xml.sax.saxutils import escape

import pytest

from tests.game.test_native_run_reuse import NativeProcess, native_process, normalized

HARNESS = r"""
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.Json;
using HarmonyLib;
using MegaCrit.Sts2.Core.CardSelection;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Events;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Runs;
using Sts2Headless;
class Probe {
 const BindingFlags Hidden=BindingFlags.Instance|BindingFlags.NonPublic;
 static int Calls;
 static string? TreasureFailure;
 static bool BeforeTreasurePick(ref Task __result) {
  if(TreasureFailure==null)return true;
  if(TreasureFailure=="sync")throw new InvalidOperationException("treasure-original-cause");
  __result=TreasureFailure=="async"?Task.FromException(new InvalidOperationException("treasure-original-cause")):Task.CompletedTask;
  return false;
 }
 static object? Publication;
 static Task? Pending;
 static Dictionary<string,object?> Decision(RunSimulator sim)=>
  (Dictionary<string,object?>)typeof(RunSimulator).GetMethod("DetectDecisionPoint",Hidden)!.Invoke(sim,null)!;
 static void Options(EventModel ev,IEnumerable<EventOption> options)=>
  typeof(EventModel).GetMethod("SetEventState",Hidden)!.Invoke(ev,new object?[]{ev.Description,options});
 static void Finish(EventModel ev)=>typeof(EventModel).GetMethod("SetEventFinished",Hidden)!.Invoke(ev,new object?[]{ev.Description});
 static bool Intercept(RunSimulator sim,JsonElement cmd,ref Dictionary<string,object?>? __result) {
  if(cmd.GetProperty("cmd").GetString() is not ("action" or "replay_action"))return true;
  var action=cmd.GetProperty("action").GetString();
  if(action=="fixture_treasure_failure") {
   TreasureFailure=cmd.GetProperty("args").GetProperty("mode").GetString();
   __result=sim.EnterRoom("treasure",null,null);
   var sync=RunManager.Instance.TreasureRoomRelicSynchronizer;
   var callbacks=(Delegate?)sync.GetType().GetField("RelicsAwarded",Hidden)?.GetValue(sync)
    ?? (Delegate?)sync.GetType().GetField("m_RelicsAwarded",Hidden)?.GetValue(sync);
   __result["fixture_subscribers"]=callbacks?.GetInvocationList().Length??0;
   return false;
  }
  if(action=="fixture_counts") {
   __result=new(){["type"]="ok",["calls"]=Calls,["pending_unchanged"]=Pending!=null&&!Pending.IsCompleted&&ReferenceEquals(Pending,typeof(RunSimulator).GetField("_pendingOperation",Hidden)!.GetValue(sim)),["publishing"]=Publication!=null};return false;
  }
  if(action=="fixture_terminal") {RunManager.Instance.WinRun().GetAwaiter().GetResult();__result=Decision(sim);return false;}
  if(action!="fixture_setup")return true;
  Calls=0;
  var mode=cmd.GetProperty("args").GetProperty("mode").GetString();
  var length=cmd.GetProperty("args").TryGetProperty("length",out var count)?count.GetInt32():1;
  var ev=RunManager.Instance.EventSynchronizer.GetLocalEvent()!;
  async Task Chosen() {
   Calls++;
   if(mode=="error")throw new InvalidOperationException("automatic-original-cause");
   if(mode=="loop")return;
   if(mode=="terminal_selection")await RunManager.Instance.WinRun();
   if(mode=="terminal_selection")await CardSelectCmd.Selector!.GetSelectedCards(ev.Owner!.Deck.Cards,1,1);
   if(mode=="selection")await CardSelectCmd.FromDeckGeneric(ev.Owner!,new CardSelectorPrefs(CardSelectorPrefs.UpgradeSelectionPrompt,1){RequireManualConfirmation=true});
   await PlayerCmd.GainGold(1,ev.Owner!);
   if(mode=="chain"&&Calls<length)Publish();else Finish(ev);
  }
  void Publish() {
   var options=new List<EventOption>{new(ev,mode=="empty"?null:Chosen,mode=="nonproceed"?"NOT_PROCEED":"PROCEED",disableOnChosen:false,isProceed:true)};
   if(mode=="multiple")options.Add(new EventOption(ev,Chosen,"PROCEED",disableOnChosen:false,isProceed:true));
   if(mode=="disabled_shadow")options.Add(new EventOption(ev,null,"PROCEED"));
   Options(ev,options);
  }
  Publish();
  if(mode=="opening_map")sim.SetPlayer(new(){["relics"]=JsonSerializer.SerializeToElement(new[]{"GAMBLING_CHIP"})});
  if(mode is "unique_map" or "opening_map" or "multiple_map" or "empty_rewards")Finish(ev);
  if(mode is "unique_map" or "opening_map") {
   var current=RunManager.Instance.DebugOnlyGetState()!.CurrentMapPoint!;
   var keep=current.Children.OrderBy(p=>p.coord.col).First();
   foreach(var child in current.Children.Where(p=>!ReferenceEquals(p,keep)).ToArray())current.RemoveChildPoint(child);
  }
  if(mode=="empty_rewards")typeof(RunSimulator).GetField("_pendingRewards",Hidden)!.SetValue(sim,new List<Reward>());
  __result=Decision(sim);
  if(mode=="parent") {
   Pending=new TaskCompletionSource().Task;
   typeof(RunSimulator).GetField("_pendingOperation",Hidden)!.SetValue(sim,Pending);
  }
  if(mode=="publication") {
   var selector=typeof(RunSimulator).GetField("_cardSelector",Hidden)!.GetValue(sim)!;
   Publication=selector.GetType().GetMethod("DeferPublication",Hidden)!.Invoke(selector,null);
  }
  return false;
 }
 static void Main(string[] args) {
  AssemblyLoadContext.Default.Resolving+=(ctx,name)=>{
   var path=Path.Combine(args[0],"lib",name.Name+".dll");return File.Exists(path)?ctx.LoadFromAssemblyPath(path):null;
  };
  Run();
 }
 [MethodImpl(MethodImplOptions.NoInlining)]static void Run() {
  new Harmony("autospire.tests.treasure-fault").Patch(
   AccessTools.Method(typeof(MegaCrit.Sts2.Core.GameActions.PickRelicAction),"ExecuteAction"),
   prefix:new HarmonyMethod(typeof(Probe),nameof(BeforeTreasurePick)));
  var program=typeof(RunSimulator).Assembly.GetType("Sts2Headless.Program")!;
  new Harmony("autospire.tests.automatic-native-choices").Patch(program.GetMethod("HandleCommand",BindingFlags.NonPublic|BindingFlags.Static)!,prefix:new HarmonyMethod(typeof(Probe).GetMethod("Intercept",BindingFlags.NonPublic|BindingFlags.Static)!));
  program.GetMethod("Main",BindingFlags.Static|BindingFlags.NonPublic)!.Invoke(null,new object[]{Array.Empty<string>()});
 }
}
"""


@pytest.fixture(scope="module")
def automatic_native_harness(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    configured = os.environ.get("AUTOSPIRE_ENGINE")
    if not configured:
        pytest.skip("requires an isolated engine with automatic advance support")
    engine = Path(configured).resolve()
    directory = tmp_path_factory.mktemp("native-automatic")
    references = {
        "Sts2Headless": engine / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll",
        "GodotSharp": engine / "src/Sts2Headless/bin/Debug/net9.0/GodotSharp.dll",
        "sts2": engine / "lib/sts2.dll", "0Harmony": engine / "lib/0Harmony.dll",
    }
    project = directory / "automatic.csproj"
    project.write_text(
        '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
        '<TargetFramework>net9.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings>'
        '<Nullable>enable</Nullable></PropertyGroup><ItemGroup>'
        + "".join(
            f'<Reference Include="{name}"><HintPath>{escape(str(path))}</HintPath></Reference>'
            for name, path in references.items()
        )
        + "</ItemGroup></Project>"
    )
    (directory / "Program.cs").write_text(HARNESS)
    build = subprocess.run(
        ["dotnet", "build", str(project), "--nologo", "-v:q"], cwd=engine,
        capture_output=True, text=True, timeout=60,
    )
    assert build.returncode == 0, build.stdout + build.stderr
    return engine, directory / "bin/Debug/net9.0/automatic.dll"


@pytest.fixture
def automatic_process(automatic_native_harness: tuple[Path, Path]) -> Iterator[NativeProcess]:
    with native_process(automatic_native_harness) as process:
        yield process


def setup(process: NativeProcess, mode: str = "single", *, private: bool = False,
          length: int = 1) -> dict[str, object]:
    start: dict[str, object] = {
        "cmd": "start_run", "character": "Ironclad", "seed": "automatic-fixture",
    }
    if private:
        start.update(replay_evidence=True, replay_checkpoints=True)
    assert process.request(start)["type"] != "error"
    frame = process.request({
        "cmd": "action", "action": "fixture_setup", "args": {"mode": mode, "length": length},
    })
    expected = "map_select" if mode in {"unique_map", "opening_map", "multiple_map"} else (
        "reward_screen" if mode == "empty_rewards" else "event_choice"
    )
    assert frame["decision"] == expected, frame
    return frame


def revision(frame: dict[str, object]) -> str:
    extension = frame["autospire"]
    assert isinstance(extension, dict) and isinstance(extension["revision"], str)
    return extension["revision"]


def advance(frame: dict[str, object], max_steps: int = 32) -> dict[str, object]:
    return {"cmd": "advance", "version": 1, "revision": revision(frame), "max_steps": max_steps}


def receipt(frame: dict[str, object]) -> dict[str, object]:
    automatic = frame["automatic"]
    assert isinstance(automatic, dict) and automatic["version"] == 1
    return automatic


def steps(frame: dict[str, object]) -> list[dict[str, object]]:
    result = receipt(frame)["steps"]
    assert isinstance(result, list) and all(isinstance(step, dict) for step in result)
    return result


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["single", "disabled_shadow"])
def test_native_unique_proceed_receipt_matches_explicit_action(
    automatic_native_harness: tuple[Path, Path], mode: str,
) -> None:
    with native_process(automatic_native_harness) as process:
        before = setup(process, mode)
        final = process.request(advance(before, 1))
        assert receipt(final)["stop"] == "external"
        automatic_steps = steps(final)
        assert len(automatic_steps) == 1
        step = automatic_steps[0]
        assert step["before"] == before and step["executed"] is True and step["completed"] is True
        step_before, step_after = step["before"], step["after"]
        assert isinstance(step_before, dict) and isinstance(step_after, dict)
        assert "automatic" not in step_before and "automatic" not in step_after
        after = dict(final)
        after.pop("automatic")
        assert step["after"] == after
        with native_process(automatic_native_harness) as explicit:
            ordinary_before = setup(explicit, mode)
            assert isinstance(step["command"], dict)
            ordinary_after = explicit.request(step["command"])
        assert normalized([before, after]) == normalized([ordinary_before, ordinary_after])
        assert process.request({"cmd": "action", "action": "fixture_counts"})["calls"] == 1
        assert "replay_evidence" not in before and "replay_evidence" not in after


@pytest.mark.integration
@pytest.mark.parametrize("mode, stop", [
    ("multiple", "external"), ("nonproceed", "external"), ("empty", "empty"),
    ("parent", "pending"), ("publication", "pending"),
])
def test_native_nonautomatic_boundaries_do_not_execute_or_republish(
    automatic_process: NativeProcess, mode: str, stop: str,
) -> None:
    before = setup(automatic_process, mode)
    final = automatic_process.request(advance(before))
    assert receipt(final)["stop"] == stop and steps(final) == []
    actual = dict(final)
    actual.pop("automatic")
    assert actual == before
    counts = automatic_process.request({"cmd": "action", "action": "fixture_counts"})
    assert counts["calls"] == 0
    if mode == "parent":
        assert counts["pending_unchanged"] is True
    if mode == "publication":
        assert counts["publishing"] is True


@pytest.mark.integration
def test_native_potion_alternative_blocks_single_proceed(automatic_process: NativeProcess) -> None:
    frame = setup(automatic_process)
    frame = automatic_process.request({"cmd": "set_player", "potions": ["ENERGY_POTION"]})
    final = automatic_process.request(advance(frame))
    assert receipt(final)["stop"] == "external" and steps(final) == []
    assert automatic_process.request({"cmd": "action", "action": "fixture_counts"})["calls"] == 0


@pytest.mark.integration
def test_native_loop_stops_after_one_completed_effect(automatic_process: NativeProcess) -> None:
    before = setup(automatic_process, "loop")
    final = automatic_process.request(advance(before))
    assert receipt(final)["stop"] == "no_progress"
    assert len(steps(final)) == 1 and steps(final)[0]["completed"] is True
    assert revision(final) != revision(before)
    assert automatic_process.request({"cmd": "action", "action": "fixture_counts"})["calls"] == 1


@pytest.mark.integration
def test_native_chain_budget_keeps_every_real_boundary(automatic_process: NativeProcess) -> None:
    before = setup(automatic_process, "chain", length=3)
    first = automatic_process.request(advance(before, 2))
    assert receipt(first)["stop"] == "budget" and len(steps(first)) == 2
    assert steps(first)[0]["after"] == steps(first)[1]["before"]
    assert all(step["executed"] is True and step["completed"] is True for step in steps(first))
    final = automatic_process.request(advance(first, 1))
    assert receipt(final)["stop"] == "external" and len(steps(final)) == 1
    expected_before = dict(first)
    expected_before.pop("automatic")
    assert steps(final)[0]["before"] == expected_before
    assert automatic_process.request({"cmd": "action", "action": "fixture_counts"})["calls"] == 3


@pytest.mark.integration
def test_native_nested_selection_keeps_parent_and_private_metadata(
    automatic_process: NativeProcess,
) -> None:
    before = setup(automatic_process, "selection", private=True)
    pending = automatic_process.request(advance(before))
    assert pending["decision"] == "card_select" and receipt(pending)["stop"] == "pending"
    assert len(steps(pending)) == 1 and steps(pending)[0]["completed"] is False
    assert steps(pending)[0]["before"] == before
    pending_after = steps(pending)[0]["after"]
    assert isinstance(pending_after, dict) and "replay_evidence" in pending_after
    extension = pending["autospire"]
    assert isinstance(extension, dict) and "automatic" not in extension and "replay_evidence" not in extension
    no_step = automatic_process.request(advance(pending))
    assert receipt(no_step)["stop"] == "pending" and steps(no_step) == []
    assert revision(no_step) == revision(pending)
    resumed = automatic_process.request({"cmd": "action", "action": "select_cards", "args": {"indices": "0"}})
    assert resumed["decision"] == "map_select"
    final = automatic_process.request(advance(resumed, 1))
    assert receipt(final)["stop"] == "external" and steps(final) == []
    counts = automatic_process.request({"cmd": "action", "action": "fixture_counts"})
    assert counts["calls"] == 1


@pytest.mark.integration
def test_native_terminal_is_not_advanced(automatic_process: NativeProcess) -> None:
    setup(automatic_process)
    terminal = automatic_process.request({"cmd": "action", "action": "fixture_terminal"})
    final = automatic_process.request(advance(terminal))
    assert receipt(final)["stop"] == "terminal" and steps(final) == []
    assert revision(final) == revision(terminal)


@pytest.mark.integration
def test_native_terminal_with_unfinished_child_does_not_claim_completion(
    automatic_process: NativeProcess,
) -> None:
    before = setup(automatic_process, "terminal_selection")
    terminal = automatic_process.request(advance(before, 1))
    assert terminal["decision"] == "game_over" and receipt(terminal)["stop"] == "pending"
    assert len(steps(terminal)) == 1 and steps(terminal)[0]["completed"] is False


@pytest.mark.integration
@pytest.mark.parametrize("private", [False, True])
def test_native_unique_map_uses_normal_map_capture_and_observes_each_generation(
    automatic_native_harness: tuple[Path, Path], private: bool,
) -> None:
    with native_process(automatic_native_harness) as process:
        before = setup(process, "unique_map", private=private)
        final = process.request(advance(before, 1))
        assert len(steps(final)) == 1 and steps(final)[0]["completed"] is True
        command = steps(final)[0]["command"]
        assert isinstance(command, dict) and command["action"] == "select_map_node"
        after = dict(final)
        after.pop("automatic")
        assert steps(final)[0]["before"] == before and steps(final)[0]["after"] == after
        if private:
            before_evidence = before["replay_evidence"]
            after_evidence = after["replay_evidence"]
            assert isinstance(before_evidence, dict) and isinstance(after_evidence, dict)
            assert after_evidence["checkpoint_save_generation"] > before_evidence["checkpoint_save_generation"]
            assert after_evidence["checkpoint_memory_write_count"] > before_evidence["checkpoint_memory_write_count"]
            checkpoint = after_evidence["checkpoint"]
            assert isinstance(checkpoint, dict) and checkpoint["capture_action_ordinal"] == 1
        else:
            with native_process(automatic_native_harness) as explicit:
                ordinary_before = setup(explicit, "unique_map")
                ordinary_after = explicit.request(command)
            assert normalized([before, after]) == normalized([ordinary_before, ordinary_after])


@pytest.mark.integration
def test_native_multiple_map_nodes_are_external(automatic_process: NativeProcess) -> None:
    before = setup(automatic_process, "multiple_map")
    final = automatic_process.request(advance(before))
    assert receipt(final)["stop"] == "external" and steps(final) == []


@pytest.mark.integration
def test_native_map_opening_selection_keeps_the_real_relic_continuation(
    automatic_process: NativeProcess,
) -> None:
    before = setup(automatic_process, "opening_map", private=True)
    pending = automatic_process.request(advance(before, 1))
    assert pending["decision"] == "card_select" and receipt(pending)["stop"] == "pending"
    assert len(steps(pending)) == 1 and steps(pending)[0]["completed"] is False
    command = steps(pending)[0]["command"]
    assert isinstance(command, dict) and command["action"] == "select_map_node"
    evidence = pending["replay_evidence"]
    assert isinstance(evidence, dict)
    cause = evidence["pending_selection_cause"]
    assert isinstance(cause, dict) and cause["source_kind"] == "RELIC.GAMBLING_CHIP"
    assert cause["operation"] == "from_hand_for_discard"
    prior = evidence["selections"]
    assert isinstance(prior, list)
    after = automatic_process.request({"cmd": "action", "action": "select_cards", "args": {"indices": ""}})
    assert after["decision"] == "combat_play"
    completed_evidence = after["replay_evidence"]
    assert isinstance(completed_evidence, dict) and completed_evidence["pending_selection_cause"] is None
    selections = completed_evidence["selections"]
    assert isinstance(selections, list) and len(selections) == len(prior) + 1 and selections[-1] == []
    final = automatic_process.request(advance(after))
    assert receipt(final)["stop"] == "external" and steps(final) == []


@pytest.mark.integration
@pytest.mark.parametrize("potion", [False, True])
def test_native_empty_reward_leave_respects_all_potion_actions(
    automatic_process: NativeProcess, potion: bool,
) -> None:
    before = setup(automatic_process, "empty_rewards")
    if potion:
        before = automatic_process.request({"cmd": "set_player", "potions": ["ENERGY_POTION"]})
    final = automatic_process.request(advance(before, 1))
    if potion:
        assert receipt(final)["stop"] == "external" and steps(final) == []
    else:
        assert len(steps(final)) == 1 and steps(final)[0]["completed"] is True
        command = steps(final)[0]["command"]
        assert isinstance(command, dict) and command == {"cmd": "action", "action": "leave_rewards", "args": {}}
        assert final["decision"] == "map_select"


@pytest.mark.integration
def test_native_map_query_preserves_the_actual_published_revision(
    automatic_process: NativeProcess,
) -> None:
    before = setup(automatic_process)
    automatic_process.request({"cmd": "get_map"})
    final = automatic_process.request(advance(before, 1))
    assert steps(final)[0]["before"] == before


@pytest.mark.integration
@pytest.mark.parametrize("change", [
    {"version": 0}, {"version": True}, {"version": 1.0}, {"version": "1"},
    {"max_steps": 0}, {"max_steps": 33}, {"max_steps": True}, {"max_steps": 1.0},
    {"revision": "old"}, {"revision": None}, {"unknown": 1},
])
def test_native_invalid_advance_is_rejected_before_mutation(
    automatic_process: NativeProcess, change: dict[str, object],
) -> None:
    before = setup(automatic_process)
    rejected = automatic_process.request(dict(advance(before), **change))
    assert rejected["type"] == "error"
    counts = automatic_process.request({"cmd": "action", "action": "fixture_counts"})
    assert counts["calls"] == 0


@pytest.mark.integration
def test_native_automatic_failure_retains_original_cause(automatic_process: NativeProcess) -> None:
    before = setup(automatic_process, "error")
    failure = automatic_process.request(advance(before))
    assert failure["type"] == "error" and "automatic-original-cause" in str(failure["message"])
    assert "automatic-original-cause" in str(failure["stack_trace"])


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["sync", "async", "missing_receipt"])
def test_treasure_pick_failure_is_immediate_fault_and_releases_subscription(automatic_process, mode):
    import time
    setup(automatic_process, private=True)
    began = time.monotonic()
    failure = automatic_process.request({"cmd": "replay_action", "action": "fixture_treasure_failure", "args": {"mode": mode}})
    assert time.monotonic() - began < 5
    assert failure["type"] == "error"
    assert failure["error_kind"] == "fault"
    assert failure.get("replay_rejection") is not True
    expected = "without an award receipt" if mode == "missing_receipt" else "treasure-original-cause"
    assert expected in failure["message"]
    assert expected in failure["stack_trace"]
    assert failure["fixture_subscribers"] == 0
