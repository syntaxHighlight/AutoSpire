"""Native player HP evidence freezes every write before reentrant callbacks."""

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


def history(state):
    assert state["replay_evidence"]["player_hp_history_version"] == 1
    entries = state["replay_evidence"]["player_hp_changes"]
    assert [entry["cursor"] for entry in entries] == list(range(len(entries)))
    assert all(entry["delta"] == entry["after"] - entry["before"] for entry in entries)
    return entries


def end_turn(client, state):
    return client.submit(("end_turn",), revision=ActionSpace.from_response(state).revision)


@pytest.mark.integration
@pytest.mark.parametrize("tungsten", [False, True])
@pytest.mark.parametrize("hp", [1, 6])
def test_toxic_terminal_hp_writes_include_actual_tungsten_reduction(engine, tungsten, hp):
    with EngineClient(engine, allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "hp-toxic",
                "replay_evidence": True,
            }
        )
        client.request(
            {
                "cmd": "set_player",
                "hp": hp,
                "deck": ["TOXIC", "TOXIC"],
                "relics": ["TUNGSTEN_ROD"] if tungsten else [],
            }
        )
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "GREMLIN_MERC_NORMAL"}
        )
        assert len([card for card in state["autospire"]["cards"] if card["zone"] == "hand"]) == 2
        cursor = len(history(state))
        damage_cursor = len(state["replay_evidence"]["player_damage_received"])
        toxic_refs = {card["ref"] for card in state["autospire"]["cards"] if card["zone"] == "hand"}
        state = end_turn(client, state)
        assert state["decision"] == "game_over" and state["victory"] is False
        entries = history(state)[cursor:]
        expected = [(6, 2, -4), (2, 0, -2)] if tungsten else [(6, 1, -5), (1, 0, -1)]
        if hp == 1:
            expected = [(1, 0, -1)]
        assert [(entry["before"], entry["after"], entry["delta"]) for entry in entries] == expected
        assert len({entry["player_ref"] for entry in entries}) == 1
        assert all(entry["player_kind"] == "CHARACTER.IRONCLAD" for entry in entries)
        assert all(entry["round"] == 1 for entry in entries)
        evidence = state["replay_evidence"]
        assert evidence["player_damage_history_version"] == 1
        damage = evidence["player_damage_received"][damage_cursor:]
        expected_overkill = (
            ([3] if tungsten else [4]) if hp == 1 else ([0, 2] if tungsten else [0, 4])
        )
        assert [hit["unblocked_damage"] for hit in damage] == [-entry[2] for entry in expected]
        assert [hit["overkill_damage"] for hit in damage] == expected_overkill
        assert [hit["blocked_damage"] for hit in damage] == [0] * len(expected)
        assert [hit["was_target_killed"] for hit in damage] == [False] * (len(expected) - 1) + [
            True
        ]
        assert [hit["hp_cursor"] for hit in damage] == list(
            range(cursor + 1, cursor + len(expected) + 1)
        )
        assert all(
            hit["card_kind"] == "CARD.TOXIC" and hit["card_ref"] in toxic_refs for hit in damage
        )
        assert all(
            hit["card_owner_ref"] == hit["receiver_ref"] == hit["player_ref"] for hit in damage
        )
        assert all(
            set(p.strip().lower() for p in hit["props"].split(",")) == {"unpowered", "move"}
            for hit in damage
        )
        adapter = ObservationAdapter(game_build="24724944", ascension=0)
        without = {key: value for key, value in state.items() if key != "replay_evidence"}
        assert adapter.encode(state) == adapter.encode(without)


@pytest.mark.integration
def test_player_hp_history_survives_new_combat(engine):
    with EngineClient(engine, allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "hp-history",
                "replay_evidence": True,
            }
        )
        client.request({"cmd": "set_player", "hp": 1000, "max_hp": 1000})
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "GREMLIN_MERC_NORMAL"}
        )
        state = end_turn(client, state)
        previous = list(history(state))
        damage = list(state["replay_evidence"]["player_damage_received"])
        assert previous
        assert damage
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "GREMLIN_MERC_NORMAL"}
        )
        assert history(state) == previous
        assert state["replay_evidence"]["player_damage_received"] == damage


@pytest.mark.integration
def test_player_hp_evidence_absent_when_disabled(engine):
    with EngineClient(engine, allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "hp-disabled"})
        client.request({"cmd": "set_player", "hp": 1000, "max_hp": 1000})
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "GREMLIN_MERC_NORMAL"}
        )
        state = end_turn(client, state)
        assert "replay_evidence" not in state
        assert "player_hp_changes" not in state["autospire"]
        assert "player_damage_received" not in state["autospire"]


@pytest.mark.integration
def test_fully_blocked_toxic_keeps_damage_result_without_hp_write(engine):
    with EngineClient(engine, allow_debug=True) as client:
        client.request(
            {
                "cmd": "start_run",
                "character": "Ironclad",
                "seed": "hp-full-block",
                "replay_evidence": True,
            }
        )
        client.request(
            {
                "cmd": "set_player",
                "hp": 1000,
                "max_hp": 1000,
                "deck": ["DEFEND_IRONCLAD", "TOXIC"],
                "relics": [],
            }
        )
        state = client.request(
            {"cmd": "enter_room", "type": "combat", "encounter": "GREMLIN_MERC_NORMAL"}
        )
        defend = next(
            card
            for card in state["autospire"]["cards"]
            if card["zone"] == "hand" and card["kind"] == "CARD.DEFEND_IRONCLAD"
        )
        state = client.submit(
            ("play_card", defend["ref"]), revision=ActionSpace.from_response(state).revision
        )
        hp_cursor = len(history(state))
        damage_cursor = len(state["replay_evidence"]["player_damage_received"])
        state = end_turn(client, state)
        entry = state["replay_evidence"]["player_damage_received"][damage_cursor]
        assert entry["card_kind"] == "CARD.TOXIC"
        assert (entry["unblocked_damage"], entry["blocked_damage"], entry["overkill_damage"]) == (
            0,
            5,
            0,
        )
        assert entry["was_fully_blocked"] is True and entry["was_block_broken"] is True
        assert entry["was_target_killed"] is False
        assert entry["hp_cursor"] == hp_cursor


@pytest.mark.integration
def test_hp_writes_freeze_before_nested_bare_setter_and_exclude_enemies(engine, tmp_path):
    project = tmp_path / "hp-writes.csproj"
    native_bin = engine / "src/Sts2Headless/bin/Debug/net9.0"
    refs = {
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
            for name, path in refs.items()
        )
        + "</ItemGroup></Project>"
    )
    (tmp_path / "Program.cs").write_text(r"""
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.Json;
using Sts2Headless;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Runs;
class HpProbe {
    static void Main(string[] args) {
        AssemblyLoadContext.Default.Resolving += (ctx, name) => {
            var path = Path.Combine(args[0], "lib", name.Name + ".dll");
            return File.Exists(path) ? ctx.LoadFromAssemblyPath(path) : null;
        };
        Probe();
    }
    [MethodImpl(MethodImplOptions.NoInlining)]
    static void Probe() {
        var sim = new RunSimulator();
        sim.StartRun("Ironclad", seed: "hp-nested", replayEvidence: true);
        sim.EnterRoom("combat", "GREMLIN_MERC_NORMAL", null);
        var run = (RunState)typeof(RunSimulator).GetField("_runState", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(sim)!;
        var creature = run.Players[0].Creature;
        var initial = sim.SetPlayer(new Dictionary<string, JsonElement>());
        sim.AddAutoSpireObservation(initial);
        var cursor = JsonDocument.Parse(JsonSerializer.Serialize(initial["replay_evidence"]))
            .RootElement.GetProperty("player_hp_changes").GetArrayLength();
        var setter = typeof(Creature).GetProperty("CurrentHp")!.GetSetMethod(true)!;
        var enemy = creature.CombatState.Enemies.First();
        setter.Invoke(enemy, new object[] { enemy.CurrentHp - 1 });
        var nested = false;
        creature.CurrentHpChanged += (before, after) => {
            if (nested) return;
            nested = true;
            setter.Invoke(creature, new object[] { creature.CurrentHp - 3 });
        };
        setter.Invoke(creature, new object[] { creature.CurrentHp - 10 });
        var state = sim.SetPlayer(new Dictionary<string, JsonElement>());
        sim.AddAutoSpireObservation(state);
        Console.WriteLine(JsonSerializer.Serialize(new { baseline_cursor = cursor, evidence = state["replay_evidence"] }));
    }
}
""")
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
            str(tmp_path / "bin/Debug/net9.0/hp-writes.dll"),
            str(engine),
        ],
        cwd=engine,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    output = json.loads(next(line for line in result.stdout.splitlines() if line.startswith("{")))
    entries = output["evidence"]["player_hp_changes"][output["baseline_cursor"] :]
    assert [(entry["before"], entry["after"], entry["delta"]) for entry in entries] == [
        (80, 70, -10),
        (70, 67, -3),
    ]
    assert [entry["cursor"] for entry in entries] == [
        output["baseline_cursor"],
        output["baseline_cursor"] + 1,
    ]
