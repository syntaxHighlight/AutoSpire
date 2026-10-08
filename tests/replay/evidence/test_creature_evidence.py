"""Native recorder-boundary creature events retain exact object identity and order."""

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
        pytest.skip("requires pinned creature-evidence native engine")
    return Path(os.environ["AUTOSPIRE_ENGINE"])


def timeline(state):
    evidence = state["replay_evidence"]
    assert evidence["creature_history_version"] in {1, 2, 3}
    entries = evidence["creature_events"]
    assert [e["cursor"] for e in entries] == list(range(len(entries)))
    assert all(e["combat_ref"] == evidence["creature_combat_ref"] for e in entries)
    return entries


def start(client, *, deck=(), hp=1000, relics=(), evidence=True):
    client.request({"cmd": "start_run", "character": "Ironclad", "seed": "creature-events",
                    "replay_evidence": evidence})
    client.request({"cmd": "set_player", "hp": hp, "max_hp": max(hp, 80),
                    "deck": list(deck), "relics": list(relics)})


def submit(client, state, *tokens):
    return client.submit(tokens, revision=ActionSpace.from_response(state).revision)


@pytest.mark.integration
def test_entry_powers_survive_opening_marker_and_same_kind_targets_stay_distinct(engine):
    with EngineClient(engine, allow_debug=True) as client:
        start(client, deck=["STRIKE_IRONCLAD"])
        before = client.request({"cmd": "enter_room", "type": "combat",
                                 "encounter": "PHANTASMAL_GARDENERS_ELITE"})
        opening = timeline(before)
        assert len(opening) == before["replay_evidence"]["creature_opening_cursor"] == 4
        assert all(e["event"] == "power" and e["power_kind"] == "POWER.SKITTISH_POWER"
                   and e["n"] == 6 and e["delta"] == e["amount_after"] == "6" for e in opening)
        targets = {e["target_ref"] for e in opening}
        assert len(targets) == 4
        assert targets == {e["ref"] for e in before["autospire"]["enemies"]}
        assert all(e["actor_ref"] == e["target_ref"] and e["target_is_enemy"] is True
                   and e["target_is_player"] is False and e["target_is_alive"] is True
                   for e in opening)
        card = next(c for c in before["autospire"]["cards"] if c["zone"] == "hand")
        target = before["autospire"]["enemies"][2]
        after = submit(client, before, "play_card", card["ref"], target["ref"])
        assert timeline(after)[:len(opening)] == opening
        hit = next(e for e in timeline(after)[len(opening):] if e["event"] == "hit")
        assert hit["target_ref"] == hit["receiver_ref"] == target["ref"]
        assert hit["target_kind"] == "MONSTER.PHANTASMAL_GARDENER"
        assert hit["unblocked_damage"] == 6 and hit["blocked_damage"] == 0
        assert hit["card_ref"] == card["ref"] and hit["card_kind"] == card["kind"]
        assert hit["actor_ref"] == hit["player_ref"] == hit["card_owner_ref"]
        assert hit["actor_is_player"] is True and hit["actor_is_enemy"] is False
        after = submit(client, after, "end_turn")
        events = timeline(after)
        assert after["replay_evidence"]["creature_opening_cursor"] == len(opening)
        moves = [e for e in events if e["event"] == "move"]
        assert len(moves) == 4 and {e["actor_ref"] for e in moves} == targets
        assert all(e["state_id"] and e["move_ref"] and e["intents"] for e in moves)
        assert all(e["side"] == "enemy" and e["actor_is_enemy"] is True for e in moves)
        assert all(hit["cursor"] > next(m["cursor"] for m in moves
                                       if m["actor_ref"] == hit["actor_ref"])
                   for hit in events if hit["event"] == "hit" and hit["actor_is_enemy"])


@pytest.mark.integration
@pytest.mark.parametrize("hp", [1, 6])
@pytest.mark.parametrize("rod", [False, True])
def test_terminal_hits_freeze_actual_result_and_remain_visible_after_combat(engine, hp, rod):
    with EngineClient(engine, allow_debug=True) as client:
        start(client, deck=["TOXIC", "TOXIC"], hp=hp,
              relics=["TUNGSTEN_ROD"] if rod else [])
        before = client.request({"cmd": "enter_room", "type": "combat",
                                 "encounter": "GREMLIN_MERC_NORMAL"})
        cursor = len(timeline(before))
        after = submit(client, before, "end_turn")
        assert after["decision"] == "game_over"
        assert after["replay_evidence"]["creature_combat_ref"] == before["replay_evidence"]["creature_combat_ref"]
        hits = [e for e in timeline(after)[cursor:] if e["event"] == "hit"]
        expected = ([1] if hp == 1 else [4, 2]) if rod else ([1] if hp == 1 else [5, 1])
        overkill = ([3] if hp == 1 else [0, 2]) if rod else ([4] if hp == 1 else [0, 4])
        assert [e["unblocked_damage"] for e in hits] == expected
        assert [e["overkill_damage"] for e in hits] == overkill
        assert [e["was_target_killed"] for e in hits] == [False] * (len(hits) - 1) + [True]
        assert hits[-1]["target_is_alive"] is False
        assert all(e["target_ref"] == e["receiver_ref"] == e["actor_ref"] == e["player_ref"]
                   and e["target_is_player"] is True and e["card_kind"] == "CARD.TOXIC"
                   for e in hits)
        adapter = ObservationAdapter(game_build="24724944", ascension=0)
        assert adapter.encode(after) == adapter.encode({k: v for k, v in after.items() if k != "replay_evidence"})


@pytest.mark.integration
def test_power_before_add_binds_fat_independently_of_spawn_order(engine):
    with EngineClient(engine, allow_debug=True) as client:
        start(client, deck=["BLUDGEON", "BLUDGEON"])
        state = client.request({"cmd": "enter_room", "type": "combat",
                                "encounter": "GREMLIN_MERC_NORMAL"})
        for _ in range(3):
            card = next(c for c in state["autospire"]["cards"] if c["zone"] == "hand")
            target = next(e for e in state["autospire"]["enemies"] if e["kind"] == "MONSTER.GREMLIN_MERC")
            state = submit(client, state, "play_card", card["ref"], target["ref"])
            if any(e["event"] == "spawn" for e in timeline(state)):
                break
            state = submit(client, state, "end_turn")
        events = timeline(state)
        power = next(e for e in events if e["event"] == "power" and e["power_kind"] == "POWER.HEIST_POWER")
        spawned = [e for e in events if e["event"] == "spawn"]
        assert [e["target_kind"] for e in spawned] == ["MONSTER.SNEAKY_GREMLIN", "MONSTER.FAT_GREMLIN"]
        assert power["cursor"] < spawned[0]["cursor"] < spawned[1]["cursor"]
        assert power["target_ref"] == spawned[1]["target_ref"] != spawned[0]["target_ref"]
        assert all(e["stage"] == "after_creature_added_call" and 0 < e["hp"] <= e["max_hp"]
                   for e in spawned)


@pytest.mark.integration
def test_fully_blocked_hit_still_appears_at_recorder_boundary(engine):
    with EngineClient(engine, allow_debug=True) as client:
        start(client, deck=["DEFEND_IRONCLAD", "TOXIC"])
        state = client.request({"cmd": "enter_room", "type": "combat",
                                "encounter": "GREMLIN_MERC_NORMAL"})
        defend = next(c for c in state["autospire"]["cards"]
                      if c["zone"] == "hand" and c["kind"] == "CARD.DEFEND_IRONCLAD")
        state = submit(client, state, "play_card", defend["ref"])
        cursor = len(timeline(state))
        state = submit(client, state, "end_turn")
        hit = next(e for e in timeline(state)[cursor:] if e["event"] == "hit")
        assert hit["card_kind"] == "CARD.TOXIC"
        assert (hit["unblocked_damage"], hit["blocked_damage"], hit["overkill_damage"]) == (0, 5, 0)
        assert hit["was_fully_blocked"] is True and hit["was_block_broken"] is True
        assert hit["was_target_killed"] is False


@pytest.mark.integration
def test_new_combat_and_fresh_run_have_independent_creature_timelines(engine):
    with EngineClient(engine, allow_debug=True) as client:
        start(client)
        old = client.request({"cmd": "enter_room", "type": "combat",
                              "encounter": "PHANTASMAL_GARDENERS_ELITE"})
        assert timeline(old)
        new = client.request({"cmd": "enter_room", "type": "combat", "encounter": "GREMLIN_MERC_NORMAL"})
        assert new["replay_evidence"]["creature_combat_ref"] != old["replay_evidence"]["creature_combat_ref"]
        assert not ({e["target_ref"] for e in timeline(old)} & {e["target_ref"] for e in timeline(new)})
    with EngineClient(engine, allow_debug=True) as client:
        fresh = client.request({"cmd": "start_run", "character": "Ironclad", "seed": "fresh-creature",
                                "replay_evidence": True})
        assert timeline(fresh) == []
        assert fresh["replay_evidence"]["creature_combat_ref"] is None
        assert fresh["replay_evidence"]["creature_opening_cursor"] is None


@pytest.mark.integration
def test_creature_evidence_is_private_and_opt_in(engine):
    with EngineClient(engine, allow_debug=True) as client:
        start(client, evidence=False)
        state = client.request({"cmd": "enter_room", "type": "combat",
                                "encounter": "PHANTASMAL_GARDENERS_ELITE"})
        assert "replay_evidence" not in state
        assert not ({"creature_events", "creature_history_version"} & state["autospire"].keys())


@pytest.mark.integration
def test_prefix_freezes_before_nested_hook_and_later_model_mutation(engine, tmp_path):
    native = engine / "src/Sts2Headless/bin/Debug/net9.0"
    refs = {"Sts2Headless": native / "Sts2Headless.dll", "GodotSharp": native / "GodotSharp.dll",
            "sts2": engine / "lib/sts2.dll", "0Harmony": engine / "lib/0Harmony.dll"}
    project = tmp_path / "creature-prefix.csproj"
    project.write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
        '<TargetFramework>net9.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings>'
        '</PropertyGroup><ItemGroup>' + ''.join(
            f'<Reference Include="{name}"><HintPath>{path.resolve()}</HintPath></Reference>'
            for name, path in refs.items()) + '</ItemGroup></Project>')
    (tmp_path / "Program.cs").write_text(HARNESS)
    build = subprocess.run(["dotnet", "build", str(project), "--nologo", "-v:q"],
                           cwd=engine, capture_output=True, text=True, timeout=60)
    assert build.returncode == 0, build.stdout + build.stderr
    run = subprocess.run([os.environ.get("AUTOSPIRE_DOTNET", "dotnet"),
                          str(tmp_path / "bin/Debug/net9.0/creature-prefix.dll"), str(engine.resolve())],
                         cwd=engine, capture_output=True, text=True, timeout=30)
    assert run.returncode == 0, run.stdout + run.stderr
    output = json.loads(next(line for line in run.stdout.splitlines() if line.startswith("{")))
    entries = timeline({"replay_evidence": output["evidence"]})[output["cursor"]:]
    assert [e["event"] for e in entries] == ["hit", "hit", "power"]
    assert [e["blocked_damage"] for e in entries[:2]] == [2, 1]
    assert entries[0]["target_is_alive"] is True
    assert entries[0]["target_slot"] == output["slot"] != "changed-slot"
    assert entries[0]["target_ref"] != entries[1]["target_ref"]
    assert entries[2]["delta"] == "-0.9999999999999999999999999999"
    assert entries[2]["n"] == 0 and entries[2]["amount_after"] == "1"
    assert output["fresh_player_events"] == 0


HARNESS = r"""
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.Json;
using HarmonyLib;
using Sts2Headless;
using MegaCrit.Sts2.Core.Combat;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.GameActions.Multiplayer;
using MegaCrit.Sts2.Core.Hooks;
using MegaCrit.Sts2.Core.MonsterMoves.MonsterMoveStateMachine;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Unlocks;
using MegaCrit.Sts2.Core.ValueProps;
class Probe {
    static bool nested;
    static void Main(string[] args) {
        AssemblyLoadContext.Default.Resolving += (ctx, name) => {
            var path = Path.Combine(args[0], "lib", name.Name + ".dll");
            return File.Exists(path) ? ctx.LoadFromAssemblyPath(path) : null;
        };
        Run();
    }
    static void Nested(ICombatState __1, DamageResult __3) {
        if (nested) return;
        nested = true;
        var player = __1.Players[0].Creature;
        var result = new DamageResult(player, ValueProp.Unpowered) { UnblockedDamage = 1, BlockedDamage = 1 };
        Hook.AfterDamageGiven(new ThrowingPlayerChoiceContext(), __1, null, result,
            ValueProp.Unpowered, player, null).GetAwaiter().GetResult();
        __3.BlockedDamage = 999;
    }
    [MethodImpl(MethodImplOptions.NoInlining)]
    static void Run() {
        var sim = new RunSimulator();
        sim.StartRun("Ironclad", seed: "creature-prefix", replayEvidence: true);
        sim.EnterRoom("combat", "GREMLIN_MERC_NORMAL", null);
        var run = (RunState)typeof(RunSimulator).GetField("_runState", BindingFlags.Instance | BindingFlags.NonPublic)!.GetValue(sim)!;
        var combat = run.Players[0].Creature.CombatState!;
        var enemy = combat.Enemies.First();
        var slot = enemy.SlotName;
        Dictionary<string, object?> State() {
            var state = sim.SetPlayer(new Dictionary<string, JsonElement>());
            sim.AddAutoSpireObservation(state); return state;
        }
        var cursor = JsonDocument.Parse(JsonSerializer.Serialize(State()["replay_evidence"]))
            .RootElement.GetProperty("creature_events").GetArrayLength();
        var harmony = new Harmony("creature-test-nested");
        harmony.Patch(AccessTools.Method(typeof(Hook), nameof(Hook.AfterDamageGiven)),
            prefix: new HarmonyMethod(typeof(Probe), nameof(Nested)) { priority = Priority.Last });
        var result = new DamageResult(enemy, ValueProp.Unpowered) { UnblockedDamage = 6, BlockedDamage = 2 };
        Hook.AfterDamageGiven(new ThrowingPlayerChoiceContext(), combat, run.Players[0].Creature,
            result, ValueProp.Unpowered, enemy, null).GetAwaiter().GetResult();
        harmony.UnpatchAll(harmony.Id);
        typeof(Creature).GetProperty("SlotName")!.GetSetMethod(true)!.Invoke(enemy, new object[] { "changed-slot" });
        typeof(Creature).GetProperty("CurrentHp")!.GetSetMethod(true)!.Invoke(enemy, new object[] { 0 });
        var power = enemy.Powers.First();
        Hook.AfterPowerAmountChanged(combat, new ThrowingPlayerChoiceContext(), power,
            -0.9999999999999999999999999999m, null, null).GetAwaiter().GetResult();
        // A MoveState without the actual RollMove owner binding emits no guess.
        var unknown = new MoveState("UNKNOWN", targets => Task.CompletedTask);
        unknown.PerformMove(new[] { run.Players[0].Creature }).GetAwaiter().GetResult();
        var create = typeof(RunSimulator).GetMethod("CreatePlayer", BindingFlags.Instance | BindingFlags.NonPublic)!;
        var freshPlayer = create.Invoke(sim, new object[] { "Ironclad", UnlockState.all });
        var snapshot = typeof(RunSimulator).GetMethod("SnapshotReplayCreatureTimeline", BindingFlags.Static | BindingFlags.NonPublic)!
            .Invoke(null, new[] { freshPlayer })!;
        var freshEvents = (Array)snapshot.GetType().GetProperty("Events")!.GetValue(snapshot)!;
        Console.WriteLine(JsonSerializer.Serialize(new { cursor, slot, fresh_player_events = freshEvents.Length,
            evidence = State()["replay_evidence"] }));
    }
}
"""
