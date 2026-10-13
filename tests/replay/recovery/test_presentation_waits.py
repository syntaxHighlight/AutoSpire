"""Skip only the native Amalgamator smith pause, preserving its continuation."""

import json
import os
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient
from autospire.game.observation import ObservationAdapter

HARNESS = r"""
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.Json;
using HarmonyLib;
using Sts2Headless;
using MegaCrit.Sts2.Core.Models.Events;
using MegaCrit.Sts2.Core.TestSupport;

class Probe {
 const BindingFlags Hidden = BindingFlags.NonPublic | BindingFlags.Static;
 static void Check(bool ok, string why) { if (!ok) throw new Exception(why); }
 static MethodInfo MoveNext(Type type, string name) => AccessTools.Method(
  AccessTools.Method(type, name).GetCustomAttribute<AsyncStateMachineAttribute>()!.StateMachineType,
  "MoveNext");
 static void Main(string[] args) {
  AssemblyLoadContext.Default.Resolving += (ctx, name) => {
   var path = Path.Combine(args[0], "lib", name.Name + ".dll");
   return File.Exists(path) ? ctx.LoadFromAssemblyPath(path) : null;
  };
  Run();
 }
 [MethodImpl(MethodImplOptions.NoInlining)] static void Run() {
  var sim = new RunSimulator();
  var initial = sim.StartRun("Ironclad", seed: "presentation-structure");
  Check(initial.GetValueOrDefault("type")?.ToString() != "error" && !initial.ContainsKey("error"),
   JsonSerializer.Serialize(initial));
  var delay = AccessTools.Method(typeof(Task), nameof(Task.Delay), new[] { typeof(int) });
  var helper = typeof(RunSimulator).GetMethod("EventPresentationDelay", Hidden)!;
  var transpiler = typeof(RunSimulator).GetMethod("GuardEventPresentation", Hidden)!;
  Check(helper != null && transpiler != null, "presentation adapter unavailable");
  List<CodeInstruction> Transform(List<CodeInstruction> code, MethodBase method) =>
   ((IEnumerable<CodeInstruction>)transpiler!.Invoke(null, new object[] { code, method })!).ToList();
  void Reject(List<CodeInstruction> code, MethodBase method) {
   try { Transform(code, method); throw new Exception("native signature drift accepted"); }
   catch (TargetInvocationException ex) when (ex.InnerException is InvalidOperationException) { }
  }
  foreach (var name in new[] { "CombineStrikes", "CombineDefends" }) {
   var method = MoveNext(typeof(Amalgamator), name);
   var original = PatchProcessor.GetOriginalInstructions(method);
   var current = PatchProcessor.GetCurrentInstructions(method);
   Check(original.Count(i => i.Calls(delay)) == 1, name + " original delay count");
   Check(current.Count(i => i.Calls(delay)) == 0 && current.Count(i => i.Calls(helper)) == 1,
    name + " installed replacement count");
   var delayIndex = original.FindIndex(i => i.Calls(delay));
   Check(original[delayIndex - 1].opcode == OpCodes.Ldc_I4 &&
    Equals(original[delayIndex - 1].operand, 300), name + " original delay duration");
   var transformed = Transform(original.Select(i => new CodeInstruction(i)).ToList(), method);
   Check(transformed.Count == original.Count, name + " instruction count changed");
   for (var index = 0; index < original.Count; index++) {
    var before = original[index]; var after = transformed[index];
    if (before.Calls(delay)) Check(after.Calls(helper), name + " delay not replaced");
    else if (before.operand is MethodInfo called && called.Name == "ScreenShakeTrauma")
     Check(after.operand is MethodInfo adapted && adapted.Name == "EventScreenShake",
      name + " shake not adapted");
    else Check(before.opcode == after.opcode && Equals(before.operand, after.operand),
     name + " gameplay instruction changed");
   }
   var wrongDuration = original.Select(i => new CodeInstruction(i)).ToList();
   wrongDuration[delayIndex - 1].operand = 301; Reject(wrongDuration, method);
   var missing = original.Select(i => new CodeInstruction(i)).ToList();
   missing.RemoveAt(delayIndex); Reject(missing, method);
   var duplicate = original.Select(i => new CodeInstruction(i)).ToList();
   duplicate.Add(new CodeInstruction(OpCodes.Ldc_I4, 300));
   duplicate.Add(new CodeInstruction(OpCodes.Call, delay)); Reject(duplicate, method);
  }
  var punch = MoveNext(typeof(PunchOff), "Nab");
  Check(PatchProcessor.GetCurrentInstructions(punch).All(i => !i.Calls(helper)),
   "PunchOff gained delay replacement");
  var foreignWait = Task.Delay(100);
  Check(!foreignWait.IsCompleted, "global Task.Delay was suppressed in TestMode");
  Check(ReferenceEquals(helper!.Invoke(null, new object[] { 300 }), Task.CompletedTask),
   "TestMode smith pause did not complete immediately");
  TestMode.IsOn = false;
  try {
   var normal = (Task)helper.Invoke(null, new object[] { 100 })!;
   Check(!normal.IsCompleted, "normal-mode smith pause was suppressed");
   normal.GetAwaiter().GetResult(); foreignWait.GetAwaiter().GetResult();
   try { helper.Invoke(null, new object[] { -2 }); throw new Exception("invalid delay accepted"); }
   catch (TargetInvocationException ex) when (ex.InnerException is ArgumentOutOfRangeException) { }
  } finally { TestMode.IsOn = true; }
  Console.WriteLine(JsonSerializer.Serialize(new { ok = true, replacements = 2 }));
 }
}
"""


@pytest.fixture(scope="module")
def engine() -> Path:
    configured = os.environ.get("AUTOSPIRE_ENGINE")
    if not configured:
        pytest.skip("requires pinned local engine")
    return Path(configured).resolve()


@pytest.fixture(scope="module")
def presentation_harness(engine: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory = tmp_path_factory.mktemp("presentation-waits")
    output = engine / "src/Sts2Headless/bin/Debug/net9.0"
    refs = {
        "Sts2Headless": output / "Sts2Headless.dll",
        "GodotSharp": output / "GodotSharp.dll",
        "sts2": engine / "lib/sts2.dll",
        "0Harmony": engine / "lib/0Harmony.dll",
    }
    project = directory / "presentation.csproj"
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
    result = subprocess.run(
        ["dotnet", "build", str(project), "--nologo", "-v:q"],
        cwd=engine,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return directory / "bin/Debug/net9.0/presentation.dll"


@pytest.mark.integration
def test_native_presentation_wait_scope_and_signature_guards(
    engine: Path, presentation_harness: Path
) -> None:
    result = subprocess.run(
        [os.environ.get("AUTOSPIRE_DOTNET", "dotnet"), str(presentation_harness), str(engine)],
        cwd=engine,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    row = json.loads(
        next(line for line in reversed(result.stdout.splitlines()) if line.startswith("{"))
    )
    assert row == {"ok": True, "replacements": 2}


@pytest.mark.integration
@pytest.mark.parametrize(
    "option,base_kind,ultimate_kind",
    [
        ("COMBINE_STRIKES", "CARD.STRIKE_IRONCLAD", "CARD.ULTIMATE_STRIKE"),
        ("COMBINE_DEFENDS", "CARD.DEFEND_IRONCLAD", "CARD.ULTIMATE_DEFEND"),
    ],
)
def test_amalgamator_native_selection_and_completion(
    engine: Path, option: str, base_kind: str, ultimate_kind: str
) -> None:
    with EngineClient(engine, allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run", "character": "Ironclad", "seed": "presentation-waits",
                "replay_evidence": True,
            }
        )
        state = client.request({"cmd": "enter_room", "type": "event", "event": "AMALGAMATOR"})
        before = [card for card in state["autospire"]["cards"] if card["zone"] == "deck"]
        choice = next(c for c in state["autospire"]["choices"] if c["kind"].endswith("." + option))
        state = client.submit(
            ("choose_option", choice["ref"]), revision=ActionSpace.from_response(state).revision
        )
        assert state["decision"] == "card_select"
        assert [card for card in state["autospire"]["cards"] if card["zone"] == "deck"] == before
        space = ActionSpace.from_response(state)
        assert space.selection is not None
        assert space.selection.minimum == space.selection.maximum == 2
        assert not space.selection.cancelable
        selectable = {
            card["ref"] for card in before if card["kind"] == base_kind
        }
        assert set(space.selection.candidates) == selectable
        selected = tuple(list(space.selection.candidates)[:2])
        state = client.submit(("select_cards", *selected, "finish"), revision=space.revision)
        deck = [card for card in state["autospire"]["cards"] if card["zone"] == "deck"]
        assert state["decision"] == "map_select"
        assert len(deck) == len(before) - 1
        assert all(card["ref"] not in selected for card in deck)
        assert [card for card in deck if card["ref"] in selectable] == [
            card for card in before if card["ref"] in selectable - set(selected)
        ]
        assert sum(card["kind"] == ultimate_kind for card in deck) == 1
        assert [card["ref"] for card in state["replay_evidence"]["selections"][-1]] == list(selected)
        ObservationAdapter(game_build="24724944", ascension=0).encode(state)
