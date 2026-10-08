"""Private native energy history preserves writes, assignments and async barriers."""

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
        pytest.skip("requires pinned local engine")
    return Path(os.environ["AUTOSPIRE_ENGINE"])


def energy_history(state):
    evidence = state["replay_evidence"]
    assert evidence["energy_history_version"] == 1
    entries = evidence["energy_changes"]
    assert [entry["cursor"] for entry in entries] == list(range(len(entries)))
    assert all(entry["after"] - entry["before"] == entry["delta"] for entry in entries)
    return entries


@pytest.mark.integration
@pytest.mark.parametrize("character,card,gain", [("Defect", "TURBO", 2), ("Silent", "ADRENALINE", 1)])
def test_native_zero_cost_cards_expose_exact_additive_energy_outside_model(engine, character, card, gain):
    with EngineClient(engine, allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": character, "seed": "energy-card",
                        "replay_evidence": True})
        client.request({"cmd": "set_player", "deck": [card]})
        before = client.request({"cmd": "enter_room", "type": "combat",
                                 "encounter": "GREMLIN_MERC_NORMAL"})
        cursor = len(energy_history(before))
        native_card = next(c for c in before["autospire"]["cards"] if c["zone"] == "hand")
        after = client.submit(("play_card", native_card["ref"]),
                              revision=ActionSpace.from_response(before).revision)
        entries = energy_history(after)[cursor:]
        assert [(e["operation"], e["before"], e["after"], e["requested"]) for e in entries] == [
            ("gain_energy", before["energy"], before["energy"] + gain, str(gain)),
        ]
        evidence = after["replay_evidence"]
        assert evidence["played_cards"][-1]["cost_paid"] == 0
        assert evidence["pending_energy_sets"] == []
        assert entries[0]["player_ref"] == evidence["energy_player_ref"]
        assert entries[0]["pcs_ref"] == evidence["energy_pcs_ref"]
        assert entries[0]["combat_ref"] == evidence["energy_combat_ref"]
        assert entries[0]["round"] == 1
        adapter = ObservationAdapter(game_build="24724944", ascension=0)
        stripped = {key: value for key, value in after.items() if key != "replay_evidence"}
        assert adapter.encode(after) == adapter.encode(stripped)


@pytest.mark.integration
def test_energy_evidence_is_opt_in(engine):
    with EngineClient(engine, allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "energy-off"})
        state = client.request({"cmd": "enter_room", "type": "combat",
                                "encounter": "GREMLIN_MERC_NORMAL"})
        assert "replay_evidence" not in state
        assert "energy_changes" not in state["autospire"]
        assert "energy_history_version" not in state["autospire"]


HARNESS = r"""
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.Json;
using HarmonyLib;
using Sts2Headless;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.Runs;
class EnergyProbe {
    static TaskCompletionSource? gate;
    static bool SuspendEnergyGain(ref Task __result) {
        __result=gate!.Task; return false;
    }
    static void Main(string[] args) {
        AssemblyLoadContext.Default.Resolving += (ctx,name) => {
            var path=Path.Combine(args[0],"lib",name.Name+".dll");
            return File.Exists(path) ? ctx.LoadFromAssemblyPath(path) : null;
        };
        Probe(args[1]);
    }
    [MethodImpl(MethodImplOptions.NoInlining)]
    static void Probe(string mode) {
        var sim=new RunSimulator();
        sim.StartRun("Ironclad",seed:"energy-native",replayEvidence:true);
        sim.EnterRoom("combat","GREMLIN_MERC_NORMAL",null);
        var run=(RunState)typeof(RunSimulator).GetField("_runState",BindingFlags.Instance|BindingFlags.NonPublic)!.GetValue(sim)!;
        var player=run.Players[0]; var pcs=player.PlayerCombatState!;
        object Snapshot() {
            var state=sim.SetPlayer(new Dictionary<string,JsonElement>());
            sim.AddAutoSpireObservation(state); return state["replay_evidence"]!;
        }
        var baseline=Snapshot(); object? during=null; object? interlude=null;
        bool? faulted=null; bool? canceled=null;
        if (mode=="native") {
            pcs.GainEnergy(2m); pcs.LoseEnergy(2m);
            pcs.LoseEnergy(0.5m);
            pcs.GainEnergy(5m);
            pcs.LoseEnergy(3.0000000000000000000000000001m);
        } else if (mode=="nested") {
            var nested=false;
            pcs.EnergyChanged += (before,after) => {
                if (nested) return; nested=true;
                pcs.Energy=6;
                pcs.Energy=6; // same-value absolute assignment must not vanish
                pcs.GainEnergy(3m);
            };
            pcs.GainEnergy(2m);
        } else if (mode=="barriers") {
            PlayerCmd.SetEnergy(pcs.Energy,player).GetAwaiter().GetResult();
            pcs.ResetEnergy(); pcs.Energy=pcs.Energy;
        } else if (mode=="set") {
            PlayerCmd.SetEnergy(5m,player).GetAwaiter().GetResult();
        } else if (mode=="clamp") {
            pcs.LoseEnergy(3m);
            pcs.LoseEnergy(10m);
            pcs.GainEnergy(1000000001m);
            pcs.GainEnergy(1m);
        } else if (mode=="exception") {
            try { pcs.GainEnergy(-1m); } catch (ArgumentException) { }
            pcs.Energy=4;
        } else if (mode=="boundary") {
            pcs.GainEnergy(2m);
            interlude=Snapshot();
            sim.EnterRoom("combat","GREMLIN_MERC_NORMAL",null);
        } else {
            gate=new TaskCompletionSource();
            new Harmony("energy-test-await").Patch(
                typeof(Hook).GetMethod("AfterModifyingEnergyGain")!,
                prefix:new HarmonyMethod(typeof(EnergyProbe).GetMethod("SuspendEnergyGain",BindingFlags.Static|BindingFlags.NonPublic)));
            var task=PlayerCmd.SetEnergy(6m,player);
            var second=mode=="overlap" ? PlayerCmd.SetEnergy(9m,player) : Task.CompletedTask;
            during=Snapshot();
            if (mode=="pending") { pcs.GainEnergy(1m); interlude=Snapshot(); }
            if (mode=="fault") gate.SetException(new InvalidOperationException("test failure"));
            else if (mode=="cancel") gate.SetCanceled();
            else gate.SetResult();
            try { task.GetAwaiter().GetResult(); second.GetAwaiter().GetResult(); } catch (Exception) { }
            faulted=task.IsFaulted; canceled=task.IsCanceled;
        }
        Console.WriteLine(JsonSerializer.Serialize(new { baseline,during,interlude,
            evidence=Snapshot(),faulted,canceled }));
    }
}
"""


@pytest.fixture(scope="module")
def energy_probe(engine, tmp_path_factory):
    folder = tmp_path_factory.mktemp("energy-native")
    refs = {
        "Sts2Headless": engine / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll",
        "GodotSharp": engine / "src/Sts2Headless/bin/Debug/net9.0/GodotSharp.dll",
        "sts2": engine / "lib/sts2.dll", "0Harmony": engine / "lib/0Harmony.dll",
    }
    project = folder / "energy-probe.csproj"
    project.write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
                       '<TargetFramework>net9.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings>'
                       '<Nullable>enable</Nullable></PropertyGroup><ItemGroup>'
                       + "".join(f'<Reference Include="{name}"><HintPath>{path}</HintPath></Reference>'
                                 for name, path in refs.items()) + '</ItemGroup></Project>')
    (folder / "Program.cs").write_text(HARNESS)
    build = subprocess.run(["dotnet", "build", str(project), "--nologo", "-v:q"],
                           cwd=engine, env=dict(os.environ, NUGET_PACKAGES=str(
                               Path(__file__).parents[3] / ".local/cache/nuget")),
                           capture_output=True, text=True, timeout=60)
    assert build.returncode == 0, build.stdout + build.stderr

    def probe(mode):
        result = subprocess.run([os.environ.get("AUTOSPIRE_DOTNET", "dotnet"),
                                 str(folder / "bin/Debug/net9.0/energy-probe.dll"), str(engine), mode],
                                cwd=engine, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
        return json.loads(next(line for line in result.stdout.splitlines() if line.startswith("{")))

    return probe


def appended(probe):
    before, after = probe["baseline"], probe["evidence"]
    assert after["energy_changes"][:len(before["energy_changes"])] == before["energy_changes"]
    entries = energy_history({"replay_evidence": after})[len(before["energy_changes"]):]
    assert all(e["player_ref"] == before["energy_player_ref"] for e in entries)
    return entries


@pytest.mark.integration
def test_native_energy_keeps_refunds_fractional_loss_and_decimal_precision(energy_probe):
    result = energy_probe("native")
    entries = appended(result)
    assert [(e["operation"], e["before"], e["after"]) for e in entries] == [
        ("gain_energy", 3, 5), ("lose_energy", 5, 3), ("lose_energy", 3, 2),
        ("gain_energy", 2, 7), ("lose_energy", 7, 3),
    ]
    assert entries[2]["requested"] == "0.5"
    assert entries[-1]["requested"] == "3.0000000000000000000000000001"
    assert result["evidence"]["pending_energy_sets"] == []


@pytest.mark.integration
def test_energy_changed_bare_setters_cannot_inherit_ancestor_gain(energy_probe):
    entries = appended(energy_probe("nested"))
    assert [(e["operation"], e["before"], e["after"], e["requested"]) for e in entries] == [
        ("gain_energy", 3, 5, "2"), ("assignment", 5, 6, "6"),
        ("assignment", 6, 6, "6"), ("gain_energy", 6, 9, "3"),
    ]


@pytest.mark.integration
def test_same_value_set_reset_and_assignment_do_not_disappear(energy_probe):
    result = energy_probe("barriers")
    entries = appended(result)
    assert [(e["operation"], e["before"], e["after"]) for e in entries] == [
        ("set_energy", 3, 3), ("reset_energy", 3, 3),
        ("assignment", 3, 3), ("assignment", 3, 3),
    ]
    assert entries[1]["requested"] is None
    assert result["evidence"]["pending_energy_sets"] == []


@pytest.mark.integration
def test_absolute_set_has_barrier_even_when_native_uses_inner_gain(energy_probe):
    entries = appended(energy_probe("set"))
    assert [(e["operation"], e["before"], e["after"], e["requested"]) for e in entries] == [
        ("set_energy", 3, 3, "5"), ("gain_energy", 3, 5, "2"),
    ]


@pytest.mark.integration
@pytest.mark.parametrize("mode,pending_count", [("pending", 1), ("overlap", 2),
                                               ("fault", 1), ("cancel", 1)])
def test_pending_absolute_sets_survive_await_and_clear_on_every_task_completion(
    energy_probe, mode, pending_count,
):
    result = energy_probe(mode)
    assert len(result["during"]["pending_energy_sets"]) == pending_count
    assert len(set(result["during"]["pending_energy_sets"])) == pending_count
    assert result["evidence"]["pending_energy_sets"] == []
    entries = appended(result)
    assert entries[0]["operation"] == "set_energy"
    if mode == "pending":
        assert result["interlude"]["pending_energy_sets"] == result["during"]["pending_energy_sets"]
        assert [(e["operation"], e["before"], e["after"]) for e in entries] == [
            ("set_energy", 3, 3), ("gain_energy", 3, 4), ("gain_energy", 4, 7),
        ]
    if mode in {"fault", "cancel"}:
        assert len(entries) == 1
        assert result["faulted" if mode == "fault" else "canceled"] is True


@pytest.mark.integration
def test_clamp_attempts_and_exact_endpoint_hits_remain_visible(energy_probe):
    entries = appended(energy_probe("clamp"))
    assert [(e["before"], e["after"], e["requested"]) for e in entries] == [
        (3, 0, "3"), (0, 0, "10"), (0, 999999999, "1000000001"),
        (999999999, 999999999, "1"),
    ]


@pytest.mark.integration
def test_throwing_energy_command_restores_scope_before_bare_assignment(energy_probe):
    entries = appended(energy_probe("exception"))
    assert [(e["operation"], e["before"], e["after"]) for e in entries] == [("assignment", 3, 4)]


@pytest.mark.integration
def test_energy_cursor_does_not_reset_when_pcs_and_combat_are_replaced(energy_probe):
    result = energy_probe("boundary")
    entries = appended(result)
    assert entries[0]["operation"] == "gain_energy"
    assert result["interlude"]["energy_pcs_ref"] != result["evidence"]["energy_pcs_ref"]
    assert result["interlude"]["energy_combat_ref"] != result["evidence"]["energy_combat_ref"]
    assert len(result["evidence"]["energy_changes"]) > len(result["interlude"]["energy_changes"])
