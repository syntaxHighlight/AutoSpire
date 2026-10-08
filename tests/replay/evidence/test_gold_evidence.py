"""Gold provenance uses actual native writes, with independent run history."""

import json
import os
import subprocess
from pathlib import Path

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient
from autospire.game.observation import ObservationAdapter


@pytest.fixture
def engine():
    if not os.environ.get("AUTOSPIRE_ENGINE"):
        pytest.skip("requires pinned local engine")
    return Path(os.environ["AUTOSPIRE_ENGINE"])


def submit(client, state, action, **args):
    space = ActionSpace.from_response(state)
    tokens = space.tokens(
        {"cmd": "action", "action": action, "args": args}, revision=space.revision
    )
    return client.submit(tokens, revision=space.revision)


def history(state):
    assert state["replay_evidence"]["gold_history_version"] == 1
    entries = state["replay_evidence"]["gold_changes"]
    assert [entry["cursor"] for entry in entries] == list(range(len(entries)))
    assert all(entry["after"] - entry["before"] == entry["delta"] for entry in entries)
    return entries


@pytest.mark.integration
def test_native_event_gold_loss_has_exact_write_and_stays_outside_model(engine):
    with EngineClient(engine, allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "gold-event",
                "replay_evidence": True,
            }
        )
        state = client.request({"cmd": "enter_room", "type": "event", "event": "TEA_MASTER"})
        before = state["player"]["gold"]
        cursor = len(history(state))
        choice = next(c for c in state["autospire"]["choices"] if c["kind"].endswith(".BONE_TEA"))
        state = submit(client, state, "choose_option", option_index=choice["index"])
        entries = history(state)[cursor:]
        assert len(entries) == 1
        entry = entries[0]
        assert (entry["before"], entry["after"], entry["delta"]) == (before, before - 50, -50)
        assert entry["operation"] == "lose_gold"
        assert entry["requested"] == 50
        assert entry["loss_type"] == "Spent"
        assert entry["room_kind"] == "EVENT.TEA_MASTER"
        assert entry["cause_kind"] is None and entry["actor_kind"] is None
        assert entry["player_kind"] == "CHARACTER.IRONCLAD"
        without_evidence = {key: value for key, value in state.items() if key != "replay_evidence"}
        adapter = ObservationAdapter(game_build="24724944", ascension=0)
        assert adapter.encode(state) == adapter.encode(without_evidence)


@pytest.mark.integration
@pytest.mark.parametrize("gold", [7, 99])
def test_native_thievery_binds_actual_power_actor_and_clamps_low_balance(engine, gold):
    with EngineClient(engine, allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "gold-thievery",
                "replay_evidence": True,
            }
        )
        client.request({"cmd": "set_player", "hp": 1000, "max_hp": 1000, "gold": gold})
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "GREMLIN_MERC_NORMAL"}
        )
        cursor = len(history(state))
        enemy = next(
            e for e in state["autospire"]["enemies"] if e["kind"] == "MONSTER.GREMLIN_MERC"
        )
        for _ in range(3):
            state = submit(client, state, "end_turn")
            if len(history(state)) > cursor:
                break
        entry = history(state)[cursor]
        stolen = min(20, gold)
        assert (entry["before"], entry["after"], entry["delta"]) == (gold, gold - stolen, -stolen)
        assert entry["operation"] == "lose_gold" and entry["loss_type"] == "Stolen"
        assert entry["requested"] == stolen
        assert entry["cause_kind"] == "POWER.THIEVERY_POWER" and entry["cause_ref"]
        assert entry["actor_kind"] == "MONSTER.GREMLIN_MERC"
        assert entry["actor_ref"] == enemy["ref"]
        assert entry["round"] is not None
        previous = list(history(state))
        state = client.request({"cmd": "enter_room", "type": "event", "event": "TEA_MASTER"})
        assert history(state) == previous


@pytest.mark.integration
def test_gold_history_keeps_multiple_debits_and_credit_across_combats(engine):
    with EngineClient(engine, allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "gold-multiple",
                "replay_evidence": True,
            }
        )
        client.request({"cmd": "set_player", "hp": 1000, "max_hp": 1000, "gold": 99})
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "GREMLIN_MERC_NORMAL"}
        )
        cursor = len(history(state))
        for _ in range(4):
            state = submit(client, state, "end_turn")
            if len(history(state)) - cursor >= 2:
                break
        debits = history(state)[cursor:]
        assert len(debits) == 2 and all(entry["loss_type"] == "Stolen" for entry in debits)
        assert [(entry["before"], entry["after"]) for entry in debits] == [(99, 79), (79, 59)]
        state = client.request({"cmd": "set_player", "gold": 99})
        entries = history(state)[cursor:]
        assert [entry["delta"] for entry in entries] == [-20, -20, 40]
        assert entries[-1]["operation"] == "assignment"
        assert entries[-1]["cause_kind"] is None
        before = list(history(state))
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "GREMLIN_MERC_NORMAL"}
        )
        assert history(state) == before


@pytest.mark.integration
def test_replay_gold_evidence_absent_when_disabled(engine):
    with EngineClient(engine, allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "gold-disabled"})
        state = client.request({"cmd": "set_player", "gold": 50})
        assert "replay_evidence" not in state
        assert "gold_changes" not in state["autospire"]


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["native", "bare", "theft"])
def test_gold_writes_are_frozen_before_nested_callbacks_and_keep_refunds(engine, tmp_path, mode):
    # Exercise the actual public native GoldChanged event. One outer command
    # performs three writes; a command-level before/after pair would miss two.
    project = tmp_path / "gold-writes.csproj"
    native_bin = engine / "src/Sts2Headless/bin/Debug/net9.0"
    references = {
        "Sts2Headless": native_bin / "Sts2Headless.dll",
        "sts2": engine / "lib/sts2.dll",
        "GodotSharp": native_bin / "GodotSharp.dll",
    }
    project.write_text(
        '<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
        "<TargetFramework>net9.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings>"
        "</PropertyGroup><ItemGroup>"
        + "".join(
            f'<Reference Include="{name}"><HintPath>{path}</HintPath></Reference>'
            for name, path in references.items()
        )
        + "</ItemGroup></Project>"
    )
    (tmp_path / "Program.cs").write_text(
        r"""
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.Json;
using Sts2Headless;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Entities.Gold;
using MegaCrit.Sts2.Core.Models.Powers;
using MegaCrit.Sts2.Core.Runs;

class GoldProbe {
    static void Main(string[] args) {
        AssemblyLoadContext.Default.Resolving += (ctx, name) => {
            var path = Path.Combine(args[0], "lib", name.Name + ".dll");
            return File.Exists(path) ? ctx.LoadFromAssemblyPath(path) : null;
        };
        Probe(args[1]);
    }
    [MethodImpl(MethodImplOptions.NoInlining)]
    static void Probe(string mode) {
        var sim = new RunSimulator();
        sim.StartRun("Ironclad", seed: "gold-nested", replayEvidence: true);
        var run = (RunState)typeof(RunSimulator).GetField("_runState", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(sim)!;
        var player = run.Players[0];
        ThieveryPower? thievery = null;
        if (mode == "theft") {
            sim.EnterRoom("combat", "GREMLIN_MERC_NORMAL", null);
            thievery = player.Creature.CombatState.Enemies.Single(e => e.ModelId.Entry == "GREMLIN_MERC")
                .GetPowerInstances<ThieveryPower>().Single();
        }
        var nested = false;
        Action callback = () => {
            if (nested) return;
            nested = true;
            if (mode == "bare") player.Gold -= 10;
            else PlayerCmd.LoseGold(10, player, mode == "theft" ? GoldLossType.Stolen : GoldLossType.Spent).GetAwaiter().GetResult();
            PlayerCmd.GainGold(10, player, wasStolenBack: true).GetAwaiter().GetResult();
        };
        player.GoldChanged += callback;
        if (thievery != null) thievery.Steal().GetAwaiter().GetResult();
        else PlayerCmd.LoseGold(5, player, GoldLossType.Lost).GetAwaiter().GetResult();
        player.GoldChanged -= callback;
        // Positive requested loss can exceed balance; actual delta is clamped.
        PlayerCmd.LoseGold(1000, player, GoldLossType.Lost).GetAwaiter().GetResult();
        var state = sim.SetPlayer(new Dictionary<string, JsonElement>());
        sim.AddAutoSpireObservation(state);
        Console.WriteLine(JsonSerializer.Serialize(state["replay_evidence"]));
    }
}
"""
    )
    build = subprocess.run(
        ["dotnet", "build", str(project), "--nologo", "-v:q"],
        cwd=engine,
        env=dict(os.environ, NUGET_PACKAGES=str(Path(__file__).parents[3] / ".local/cache/nuget")),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert build.returncode == 0, build.stdout + build.stderr
    result = subprocess.run(
        [
            os.environ.get("AUTOSPIRE_DOTNET", "dotnet"),
            str(tmp_path / "bin/Debug/net9.0/gold-writes.dll"),
            str(engine),
            mode,
        ],
        cwd=engine,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    evidence = json.loads(next(line for line in result.stdout.splitlines() if line.startswith("{")))
    entries = evidence["gold_changes"]
    if mode == "theft":
        assert [entry["delta"] for entry in entries] == [-20, -10, 10, -79]
        assert entries[0]["cause_kind"] == "POWER.THIEVERY_POWER"
        assert entries[0]["actor_kind"] == "MONSTER.GREMLIN_MERC"
        assert entries[1]["operation"] == "lose_gold" and entries[1]["loss_type"] == "Stolen"
        assert entries[1]["cause_ref"] is None and entries[1]["actor_ref"] is None
    else:
        assert [entry["delta"] for entry in entries] == [-5, -10, 10, -94]
        assert [(entry["before"], entry["after"]) for entry in entries] == [
            (99, 94),
            (94, 84),
            (84, 94),
            (94, 0),
        ]
        assert entries[1]["operation"] == ("assignment" if mode == "bare" else "lose_gold")
        assert entries[1]["loss_type"] == (None if mode == "bare" else "Spent")
        if mode == "bare":
            assert entries[1]["requested"] is None
            assert entries[1]["cause_ref"] is None and entries[1]["actor_ref"] is None
    assert entries[2]["was_stolen_back"] is True
    assert entries[-1]["requested"] == 1000
