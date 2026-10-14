"""Exercise the real command loop and native lifetime without full run datasets."""

import json
import os
import queue
import subprocess
import threading
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from uuid import UUID
from xml.sax.saxutils import escape

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient
from autospire.game.wire import ProtocolError

HARNESS = r"""
using System.Collections;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.Json;
using HarmonyLib;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Runs;
using Sts2Headless;
class Probe {
 const BindingFlags Hidden = BindingFlags.NonPublic | BindingFlags.Instance;
 static object? Field(object value,string name) => value.GetType().GetField(name,Hidden)!.GetValue(value);
 static Dictionary<string,object?> Decision(RunSimulator sim) =>
  (Dictionary<string,object?>)typeof(RunSimulator).GetMethod("DetectDecisionPoint",Hidden)!.Invoke(sim,null)!;
 static Task? Pending;
 static RunState? EndingRun;
 static bool Intercept(RunSimulator sim, JsonElement cmd, ref Dictionary<string,object?>? __result) {
  var operation=cmd.GetProperty("cmd").GetString();
  if(operation=="fixture_lifetime") {
   Pending??=Field(sim,"_pendingOperation") as Task;
   EndingRun??=RunManager.Instance.DebugOnlyGetState();
   var selectors=(ICollection)typeof(CardSelectCmd).GetField("_selectorStack",BindingFlags.Static|BindingFlags.NonPublic)!.GetValue(null)!;
   int Owned(string name) {
    var field=typeof(CombatManager).GetField(name,Hidden)??typeof(CombatManager).GetField(name[2..],Hidden);
    var callbacks=((Delegate?)field!.GetValue(CombatManager.Instance))?.GetInvocationList()??Array.Empty<Delegate>();
    return callbacks.Count(d=>d.Target is RunSimulator);
   }
   __result=new(){["type"]="ok",["selectors"]=selectors.Count,
    ["turn_callbacks"]=Owned("m_TurnStarted"),["end_callbacks"]=Owned("m_CombatEnded"),
    ["same_run"]=ReferenceEquals(EndingRun,RunManager.Instance.DebugOnlyGetState()),
    ["pending_unchanged"]=Pending!=null&&ReferenceEquals(Pending,Field(sim,"_pendingOperation"))&&!Pending.IsCompleted};
   return false;
  }
  if(operation!="action"||!cmd.GetProperty("action").GetString()!.StartsWith("fixture_native_win"))return true;
  var action=cmd.GetProperty("action").GetString();
  if(action is "fixture_native_win_bound_cancel" or "fixture_native_win_token_before_reset") {
   var combat=CombatManager.Instance;
   var turnState=Field(combat,"_turnState")!;
   var fake=new TaskCompletionSource();
   typeof(CombatManager).GetField("_turnLoopTask",Hidden)!.SetValue(combat,fake.Task);
   // Deliberately bind the substituted task to the exact live run/state/token.
   // Association alone must not turn an earlier unknown cancellation into Reset proof.
   typeof(RunSimulator).GetMethod("AfterNativeTurnLoopCreated",BindingFlags.Static|BindingFlags.NonPublic)!.Invoke(null,new object[]{combat});
   if(action=="fixture_native_win_bound_cancel") fake.SetCanceled(new CancellationToken(true));
   else turnState.GetType().GetMethod("Cancel")!.Invoke(turnState,null);
   combat.Reset(graceful:true);
   if(!fake.Task.IsCompleted) fake.SetCanceled(new CancellationToken(true));
  }
  if(action=="fixture_native_win_reset") CombatManager.Instance.Reset(graceful:true);
  RunManager.Instance.WinRun().GetAwaiter().GetResult();
  EndingRun=RunManager.Instance.DebugOnlyGetState();
  if(action=="fixture_native_win_pending") {
   Pending=new TaskCompletionSource().Task;
   typeof(RunSimulator).GetField("_pendingOperation",Hidden)!.SetValue(sim,Pending);
  }
  if(action=="fixture_native_win_fault")
   typeof(CombatManager).GetField("_turnLoopTask",Hidden)!.SetValue(CombatManager.Instance,
    Task.FromException(new InvalidOperationException("native-turn-loop-cause")));
  if(action=="fixture_native_win_cancel")
   typeof(CombatManager).GetField("_turnLoopTask",Hidden)!.SetValue(CombatManager.Instance,
    Task.FromCanceled(new CancellationToken(true)));
  __result=Decision(sim);return false;
 }
 static void Main(string[] args) {
  AssemblyLoadContext.Default.Resolving+=(ctx,name)=>{
   var path=Path.Combine(args[0],"lib",name.Name+".dll");
   return File.Exists(path)?ctx.LoadFromAssemblyPath(path):null;
  };
  Run();
 }
 [MethodImpl(MethodImplOptions.NoInlining)] static void Run() {
  var program=typeof(RunSimulator).Assembly.GetType("Sts2Headless.Program")!;
  new Harmony("autospire.tests.run-reuse-native-ending").Patch(
   program.GetMethod("HandleCommand",BindingFlags.Static|BindingFlags.NonPublic)!,
   prefix:new HarmonyMethod(typeof(Probe).GetMethod("Intercept",BindingFlags.Static|BindingFlags.NonPublic)!));
  program.GetMethod("Main",BindingFlags.Static|BindingFlags.NonPublic)!.Invoke(null,new object[]{Array.Empty<string>()});
 }
}
"""


@pytest.fixture(scope="module")
def reuse_native_harness(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    configured = os.environ.get("AUTOSPIRE_ENGINE")
    if not configured:
        pytest.skip("requires a locally built engine with run reuse support")
    engine = Path(configured).resolve()
    directory = tmp_path_factory.mktemp("native-run-reuse")
    refs = {
        "Sts2Headless": engine / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll",
        "GodotSharp": engine / "src/Sts2Headless/bin/Debug/net9.0/GodotSharp.dll",
        "sts2": engine / "lib/sts2.dll",
        "0Harmony": engine / "lib/0Harmony.dll",
    }
    project = directory / "reuse.csproj"
    project.write_text(
        '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
        '<TargetFramework>net9.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings>'
        '<Nullable>enable</Nullable></PropertyGroup><ItemGroup>'
        + "".join(
            f'<Reference Include="{name}"><HintPath>{escape(str(path))}</HintPath></Reference>'
            for name, path in refs.items()
        )
        + "</ItemGroup></Project>"
    )
    (directory / "Program.cs").write_text(HARNESS)
    build = subprocess.run(
        ["dotnet", "build", str(project), "--nologo", "-v:q"],
        cwd=engine, capture_output=True, text=True, timeout=60,
    )
    assert build.returncode == 0, build.stdout + build.stderr
    return engine, directory / "bin/Debug/net9.0/reuse.dll"


class NativeProcess:
    def __init__(self, engine: Path, harness: Path) -> None:
        self.process = subprocess.Popen(
            [os.environ.get("AUTOSPIRE_DOTNET", "dotnet"), str(harness), str(engine)],
            cwd=engine, env=dict(os.environ, STS2_LIB=str(engine / "lib")),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1,
        )
        self.messages: queue.Queue[str | None] = queue.Queue()
        self.stderr: deque[str] = deque(maxlen=40)
        self.reader = threading.Thread(target=self._drain_stdout, daemon=True)
        self.error_reader = threading.Thread(target=self._drain_stderr, daemon=True)
        self.reader.start()
        self.error_reader.start()
        try:
            assert self.receive().get("run_reuse_version") == 1
        except BaseException:
            self.close()
            raise

    def _drain_stdout(self) -> None:
        assert self.process.stdout is not None
        for line in self.process.stdout:
            if line.startswith("{"):
                self.messages.put(line)
        self.messages.put(None)

    def _drain_stderr(self) -> None:
        assert self.process.stderr is not None
        for line in self.process.stderr:
            self.stderr.append(line.rstrip())

    def receive(self) -> dict[str, object]:
        line = self.messages.get(timeout=30)
        assert line is not None, "\n".join(self.stderr)
        result: dict[str, object] = json.loads(line)
        return result

    def request(self, command: dict[str, object]) -> dict[str, object]:
        assert self.process.stdin is not None
        self.process.stdin.write(json.dumps(command) + "\n")
        self.process.stdin.flush()
        return self.receive()

    def close(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=3)
        self.reader.join(timeout=3)
        self.error_reader.join(timeout=3)
        for pipe in (self.process.stdout, self.process.stderr):
            if pipe is not None:
                pipe.close()


@contextmanager
def native_process(harness: tuple[Path, Path]) -> Iterator[NativeProcess]:
    process = NativeProcess(*harness)
    try:
        yield process
    finally:
        process.close()


def startup(character: str = "Ironclad", *, reuse: bool = False) -> dict[str, object]:
    result: dict[str, object] = {
        "cmd": "start_run", "character": character, "seed": "native-reuse-" + character,
        "ascension": 0,
    }
    if reuse:
        result["reuse_completed_run"] = True
    return result


def end_by_native_damage(process: NativeProcess) -> list[dict[str, object]]:
    responses = [process.request({"cmd": "set_player", "hp": 1})]
    responses.append(process.request({
        "cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK",
    }))
    for _ in range(8):
        if responses[-1].get("decision") == "game_over":
            break
        responses.append(process.request({"cmd": "action", "action": "end_turn"}))
    assert responses[-1].get("decision") == "game_over", responses[-1]
    assert responses[-1].get("victory") is False
    return responses


def reference_values(value: object) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if isinstance(key, str) and (key == "ref" or key.endswith("_ref") or key == "owner"):
                if isinstance(item, str) and len(item) == 32:
                    found.add(item)
            found.update(reference_values(item))
    elif isinstance(value, list):
        for item in value:
            found.update(reference_values(item))
    return found


def runtime_uuid(value: object) -> bool:
    if not isinstance(value, str) or len(value) != 32:
        return False
    try:
        return UUID(value).hex == value
    except ValueError:
        return False


def revision_values(value: object) -> set[str]:
    revisions: set[str] = set()
    if isinstance(value, dict):
        for key, item in value.items():
            if key == "revision" and isinstance(item, str) and runtime_uuid(item):
                revisions.add(item)
            revisions.update(revision_values(item))
    elif isinstance(value, list):
        for item in value:
            revisions.update(revision_values(item))
    return revisions


def visible_reference_order(value: object, references: dict[str, str]) -> None:
    if isinstance(value, dict):
        if value.get("zone") == "draw":
            return
        for key, item in value.items():
            if isinstance(key, str) and (key == "ref" or key.endswith("_ref") or key == "owner"):
                if isinstance(item, str) and len(item) == 32:
                    references.setdefault(item, f"o:{len(references)}")
            visible_reference_order(item, references)
    elif isinstance(value, list):
        for item in value:
            visible_reference_order(item, references)


def normalized(
    value: object, references: dict[str, str] | None = None, identities: set[str] | None = None,
) -> object:
    """Preserve identity associations while removing process-local object numbers."""
    if references is None:
        references = {}
        # Anchor identities to their first visible appearance over the complete
        # trace, so a duplicate hidden draw card keeps its identity when drawn.
        visible_reference_order(value, references)
    if identities is None:
        identities = reference_values(value)
    if isinstance(value, dict):
        return {
            key: references.setdefault(item, f"revision:{len(references)}")
            if key == "revision" and isinstance(item, str)
            else normalized(item, references, identities)
            for key, item in value.items()
        }
    if isinstance(value, list):
        # Native projection deliberately sorts hidden draw cards by random object
        # IDs. Their order is not gameplay evidence; retain every card and its ref
        # association, but compare that multiset by visible card properties.
        draw_cards = [item for item in value if isinstance(item, dict) and item.get("zone") == "draw"]
        draw_cards.sort(key=lambda item: (
            json.dumps({key: val for key, val in item.items() if key != "ref"}, sort_keys=True),
            references.get(str(item.get("ref")), ""),
        ))
        draw = iter(draw_cards)
        ordered = [
            next(draw) if isinstance(item, dict) and item.get("zone") == "draw" else item
            for item in value
        ]
        return [normalized(item, references, identities) for item in ordered]
    if isinstance(value, str) and value in identities:
        return references.setdefault(value, f"o:{len(references)}")
    return value


@pytest.mark.integration
def test_native_death_reuses_same_pid_across_all_characters(
    reuse_native_harness: tuple[Path, Path],
) -> None:
    with native_process(reuse_native_harness) as reused:
        pid = reused.process.pid
        previous_refs: set[str] = set()
        previous_revisions: set[str] = set()
        for index, character in enumerate(("Ironclad", "Silent", "Defect", "Regent", "Necrobinder")):
            observed = [reused.request(startup(character, reuse=index != 0))]
            observed.extend(end_by_native_damage(reused))
            run_refs = {value for value in reference_values(observed) if runtime_uuid(value)}
            run_revisions = revision_values(observed)
            assert run_refs and len(run_revisions) == len(observed)
            assert run_refs.isdisjoint(previous_refs)
            assert run_revisions.isdisjoint(previous_revisions)
            previous_refs.update(run_refs)
            previous_revisions.update(run_revisions)
            with native_process(reuse_native_harness) as fresh:
                expected = [fresh.request(startup(character))]
                expected.extend(end_by_native_damage(fresh))
            assert normalized(observed) == normalized(expected)
            assert reused.process.pid == pid and reused.process.poll() is None
            counts = reused.request({"cmd": "fixture_lifetime"})
            assert (counts["selectors"], counts["turn_callbacks"], counts["end_callbacks"]) == (1, 1, 1)


@pytest.mark.integration
def test_old_revision_cannot_submit_a_current_legal_action_after_real_reuse(
    reuse_native_harness: tuple[Path, Path],
) -> None:
    engine, _ = reuse_native_harness
    with EngineClient(engine, allow_debug=True, allow_run_reuse=True) as client:
        pid = client._process.pid
        client.request(startup())
        client.request({"cmd": "set_player", "hp": 1})
        state = client.request({
            "cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK",
        })
        old_space = ActionSpace.from_response(state)
        old_prefix = ("end_turn",)
        assert old_prefix in old_space.commands
        for _ in range(8):
            if state["decision"] == "game_over":
                break
            state = client.submit(old_prefix, revision=ActionSpace.from_response(state).revision)
        assert state["decision"] == "game_over" and state["victory"] is False

        client.request(startup("Silent", reuse=True))
        new_state = client.request({
            "cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK",
        })
        new_space = ActionSpace.from_response(new_state)
        assert old_prefix in new_space.commands and old_space.revision != new_space.revision
        assert client._process.pid == pid
        assert client._process.stdin is not None
        # Count actual protocol writes: a locally rejected stale action contributes
        # zero native actions, even when the old action is still legal in the new run.
        with patch.object(client._process.stdin, "write", wraps=client._process.stdin.write) as sent:
            with pytest.raises(ProtocolError, match="stale action revision"):
                client.submit(old_prefix, revision=old_space.revision)
            sent.assert_not_called()
        assert client.current is new_state

        refreshed = client.request({"cmd": "set_player"})
        assert refreshed["decision"] == "combat_play"
        # A fresh diagnostic snapshot changes only its revision. Keep all native
        # fields and raw object identities in this comparison, including round/index.
        expected: dict[str, object] = json.loads(json.dumps(new_state))
        expected_extension = expected["autospire"]
        refreshed_extension = refreshed["autospire"]
        assert isinstance(expected_extension, dict) and isinstance(refreshed_extension, dict)
        expected_extension["revision"] = refreshed_extension["revision"]
        assert refreshed == expected
        assert old_prefix in ActionSpace.from_response(refreshed).commands


@pytest.mark.integration
def test_native_win_can_reuse_without_turn_loop(
    reuse_native_harness: tuple[Path, Path],
) -> None:
    with native_process(reuse_native_harness) as reused:
        reused.request(startup())
        terminal = reused.request({"cmd": "action", "action": "fixture_native_win"})
        assert terminal.get("decision") == "game_over" and terminal.get("victory") is True
        state = reused.request(startup("Silent", reuse=True))
        with native_process(reuse_native_harness) as fresh:
            assert normalized(state) == normalized(fresh.request(startup("Silent")))


@pytest.mark.integration
def test_native_reset_cancellation_can_reuse_its_own_completed_loop(
    reuse_native_harness: tuple[Path, Path],
) -> None:
    with native_process(reuse_native_harness) as process:
        process.request(startup())
        entered = process.request({
            "cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK",
        })
        assert entered["decision"] == "combat_play"
        ended = process.request({"cmd": "action", "action": "fixture_native_win_reset"})
        assert ended.get("decision") == "game_over" and ended.get("victory") is True
        assert process.request(startup("Silent", reuse=True))["decision"] == "event_choice"


@pytest.mark.integration
@pytest.mark.parametrize("action", [
    "fixture_native_win_bound_cancel", "fixture_native_win_token_before_reset",
])
def test_native_reset_cannot_explain_earlier_bound_loop_cancellation(
    reuse_native_harness: tuple[Path, Path], action: str,
) -> None:
    with native_process(reuse_native_harness) as process:
        process.request(startup())
        assert process.request({
            "cmd": "enter_room", "type": "combat", "encounter": "SHRINKER_BEETLE_WEAK",
        })["decision"] == "combat_play"
        ended = process.request({"cmd": "action", "action": action})
        assert ended.get("decision") == "game_over" and ended.get("victory") is True
        rejected = process.request(startup("Silent", reuse=True))
        assert rejected["type"] == "error" and "TaskCanceledException" in str(rejected["message"])
        counts = process.request({"cmd": "fixture_lifetime"})
        assert counts["same_run"] is True
        assert (counts["selectors"], counts["turn_callbacks"], counts["end_callbacks"]) == (1, 1, 1)


@pytest.mark.integration
def test_synthetic_hp_terminal_cannot_reuse(reuse_native_harness: tuple[Path, Path]) -> None:
    with native_process(reuse_native_harness) as process:
        process.request(startup())
        assert process.request({"cmd": "set_player", "hp": 0})["decision"] == "game_over"
        rejected = process.request(startup("Silent", reuse=True))
        assert rejected["type"] == "error" and "completed native run" in str(rejected["message"])
        assert process.request({"cmd": "fixture_lifetime"})["selectors"] == 1


@pytest.mark.integration
def test_real_smith_selection_is_not_cancelled_by_rejected_reuse(
    reuse_native_harness: tuple[Path, Path],
) -> None:
    with native_process(reuse_native_harness) as process:
        process.request(startup())
        rest = process.request({"cmd": "enter_room", "type": "rest"})
        options = rest["options"]
        assert isinstance(options, list)
        smith = next(
            option["index"] for option in options
            if isinstance(option, dict) and option.get("option_id") == "SMITH"
        )
        choice = process.request({
            "cmd": "action", "action": "choose_option", "args": {"option_index": smith},
        })
        assert choice["decision"] == "card_select"
        assert process.request({"cmd": "fixture_lifetime"})["pending_unchanged"] is True
        assert process.request(startup("Silent", reuse=True))["type"] == "error"
        counts = process.request({"cmd": "fixture_lifetime"})
        assert counts["same_run"] is True and counts["pending_unchanged"] is True
        assert (counts["selectors"], counts["turn_callbacks"], counts["end_callbacks"]) == (1, 1, 1)
        resumed = process.request({"cmd": "action", "action": "select_cards", "args": {"indices": "0"}})
        assert resumed["type"] != "error" and resumed["decision"] != "card_select"


@pytest.mark.integration
def test_protocol_error_after_real_death_permanently_excludes_reuse(
    reuse_native_harness: tuple[Path, Path],
) -> None:
    with native_process(reuse_native_harness) as process:
        process.request(startup())
        end_by_native_damage(process)
        assert process.request({"cmd": "fixture_unknown_command"})["type"] == "error"
        rejected = process.request(startup("Silent", reuse=True))
        assert rejected["type"] == "error" and "healthy published terminal" in str(rejected["message"])
        counts = process.request({"cmd": "fixture_lifetime"})
        assert (counts["selectors"], counts["turn_callbacks"], counts["end_callbacks"]) == (1, 1, 1)


@pytest.mark.integration
@pytest.mark.parametrize("action", [
    "fixture_native_win_pending", "fixture_native_win_fault", "fixture_native_win_cancel",
])
def test_pending_and_native_failure_keep_old_state_and_poison_reuse(
    reuse_native_harness: tuple[Path, Path], action: str,
) -> None:
    with native_process(reuse_native_harness) as process:
        process.request(startup())
        assert process.request({"cmd": "action", "action": action})["decision"] == "game_over"
        rejected = process.request(startup("Silent", reuse=True))
        assert rejected["type"] == "error"
        expected = (
            "operation is pending" if action.endswith("pending")
            else "A task was canceled" if action.endswith("cancel")
            else "native-turn-loop-cause"
        )
        assert expected in str(rejected["message"])
        counts = process.request({"cmd": "fixture_lifetime"})
        assert counts["same_run"] is True and counts["selectors"] == 1
        if action.endswith("pending"):
            assert counts["pending_unchanged"] is True
        again = process.request(startup("Silent", reuse=True))
        assert again["type"] == "error" and "healthy published terminal" in str(again["message"])


@pytest.mark.integration
@pytest.mark.parametrize("flag", [None, 0, "true", [], {}])
def test_native_rejects_untyped_reuse_flag(
    reuse_native_harness: tuple[Path, Path], flag: object,
) -> None:
    with native_process(reuse_native_harness) as process:
        response = process.request(dict(startup(), reuse_completed_run=flag))
        assert response["type"] == "error" and "typed start_run flag" in str(response["message"])


@pytest.mark.integration
@pytest.mark.parametrize("flag", [True, False])
def test_native_rejects_reuse_flag_on_other_operations(
    reuse_native_harness: tuple[Path, Path], flag: bool,
) -> None:
    with native_process(reuse_native_harness) as process:
        response = process.request({"cmd": "get_map", "reuse_completed_run": flag})
        assert response["type"] == "error" and "typed start_run flag" in str(response["message"])


@pytest.mark.integration
@pytest.mark.parametrize("field", [
    "replay_evidence", "replay_checkpoints", "replay_reconstruction", "replay_reward_checkpoints",
    "replay_initialization_diagnostics", "diagnostic_locked_epoch_mask", "future_startup_mode",
])
def test_native_rejects_private_startup_before_cleanup(
    reuse_native_harness: tuple[Path, Path], field: str,
) -> None:
    with native_process(reuse_native_harness) as process:
        process.request(startup())
        end_by_native_damage(process)
        response = process.request(dict(startup("Silent", reuse=True), **{field: False}))
        assert response["type"] == "error" and "startup argument" in str(response["message"])
        counts = process.request({"cmd": "fixture_lifetime"})
        assert (counts["selectors"], counts["turn_callbacks"], counts["end_callbacks"]) == (1, 1, 1)


@pytest.mark.integration
@pytest.mark.parametrize("private", [
    {"replay_evidence": True},
    {"replay_evidence": True, "replay_checkpoints": True},
    {"replay_evidence": True, "replay_initialization_diagnostics": True,
     "diagnostic_locked_epoch_mask": 0},
])
def test_private_terminal_run_cannot_reuse(
    reuse_native_harness: tuple[Path, Path], private: dict[str, object],
) -> None:
    with native_process(reuse_native_harness) as process:
        initial = process.request(dict(startup(), **private))
        assert initial["type"] != "error", initial
        terminal = process.request({"cmd": "action", "action": "fixture_native_win"})
        assert terminal.get("decision") == "game_over", terminal
        rejected = process.request(startup("Silent", reuse=True))
        assert rejected["type"] == "error"
        assert "replay" in str(rejected["message"]).lower()
