"""Opening GamblingChip choices need exact native cause and ordinary draw/pick checks."""

import json
import os
import subprocess
from pathlib import Path

import pytest

import autospire.replay.profiles as execution_profiles
from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient
from autospire.game.observation import ObservationAdapter

ROOT = Path(__file__).parents[3]


@pytest.mark.parametrize("profile", ["regent3_locked", "regent6_locked"])
def test_regent_profile_metadata_still_requires_source_hash(profile):
    assert execution_profiles.replay_profile({"sha256": "raw", "replay_profile": {
        "unlock_profile": profile, "origin": "inferred", "source_sha256": "raw"}})["unlock_profile"] == profile
    with pytest.raises(ValueError, match="bound to the source hash"):
        execution_profiles.replay_profile({"sha256": "raw", "replay_profile": {
            "unlock_profile": profile, "origin": "inferred", "source_sha256": "changed"}})


@pytest.fixture(scope="module")
def engine():
    if not os.environ.get("AUTOSPIRE_ENGINE"):
        pytest.skip("requires pinned engine with pending selection cause")
    return Path(os.environ["AUTOSPIRE_ENGINE"])


@pytest.mark.integration
def test_native_gambling_choice_is_exactly_bound_and_model_private(engine):
    with EngineClient(engine, allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Silent", "seed": "opening-selection",
                        "replay_evidence": True})
        client.request({"cmd": "set_player", "relics": ["GAMBLING_CHIP"],
                        "deck": ["SURVIVOR", "STRIKE_SILENT", "DEFEND_SILENT"]})
        before = client.request({"cmd": "enter_room", "type": "combat", "encounter": "GREMLIN_MERC_NORMAL"})
        evidence = before["replay_evidence"]
        cause = evidence["pending_selection_cause"]
        assert before["decision"] == "card_select"
        assert evidence["pending_selection_cause_version"] == 1
        assert cause["source_kind"] == "RELIC.GAMBLING_CHIP"
        assert cause["operation"] == "from_hand_for_discard"
        assert cause["player_ref"] == cause["source_owner_ref"] == evidence["energy_player_ref"]
        assert cause["combat_ref"] == evidence["energy_combat_ref"]
        assert cause["pcs_ref"] == evidence["energy_pcs_ref"]
        assert cause["round"] == cause["player_turn"] == 1
        assert set(cause["candidate_refs"]) == {c["ref"] for c in before["autospire"]["cards"] if c["zone"] == "hand"}
        adapter = ObservationAdapter(game_build="24724944", ascension=0)
        assert adapter.encode(before) == adapter.encode({k: v for k, v in before.items() if k != "replay_evidence"})
        after = client.submit(("select_cards", "finish"), revision=ActionSpace.from_response(before).revision)
        assert after["replay_evidence"]["pending_selection_cause"] is None
        assert after["replay_evidence"]["selections"][-1] == []
        survivor = next(c for c in after["autospire"]["cards"] if c["zone"] == "hand" and c["kind"] == "CARD.SURVIVOR")
        other = client.submit(("play_card", survivor["ref"]), revision=ActionSpace.from_response(after).revision)
        assert other["decision"] == "card_select"
        other_cause = other["replay_evidence"]["pending_selection_cause"]
        assert other_cause is None or other_cause["source_kind"] == "CARD.SURVIVOR"


@pytest.mark.integration
def test_pending_selection_cause_is_opt_in(engine):
    with EngineClient(engine, allow_debug=True) as client:
        client.request({"cmd": "start_run", "character": "Ironclad", "seed": "opening-off"})
        client.request({"cmd": "set_player", "relics": ["GAMBLING_CHIP"]})
        state = client.request({"cmd": "enter_room", "type": "combat", "encounter": "GREMLIN_MERC_NORMAL"})
        assert state["decision"] == "card_select"
        assert "replay_evidence" not in state
        assert "pending_selection_cause" not in state["autospire"]


LIFETIME_HARNESS = r"""
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.Json;
using Sts2Headless;
using MegaCrit.Sts2.Core.Entities.Cards;
using MegaCrit.Sts2.Core.Entities.Creatures;
using MegaCrit.Sts2.Core.Models;
using MegaCrit.Sts2.Core.Runs;
class SelectionLifetime {
    const BindingFlags Hidden=BindingFlags.Instance|BindingFlags.NonPublic;
    static void Main(string[] args) {
        AssemblyLoadContext.Default.Resolving+=(ctx,name)=>{
            var path=Path.Combine(args[0],"lib",name.Name+".dll");
            return File.Exists(path)?ctx.LoadFromAssemblyPath(path):null;
        }; Probe(args[1]);
    }
    [MethodImpl(MethodImplOptions.NoInlining)]
    static void Probe(string mode) {
        var sim=new RunSimulator(); sim.StartRun("Ironclad",seed:"selection-lifetime",replayEvidence:true);
        using var json=JsonDocument.Parse("{\"relics\":[\"GAMBLING_CHIP\"]}");
        sim.SetPlayer(json.RootElement.EnumerateObject().ToDictionary(p=>p.Name,p=>p.Value));
        if (mode.StartsWith("imbued_")) {
            var initial=(RunState)typeof(RunSimulator).GetField("_runState",Hidden)!.GetValue(sim)!;
            var source=mode=="imbued_abundance" ? "ABUNDANCE" : "DECISIONS_DECISIONS";
            using var deck=JsonDocument.Parse("{\"relics\":[],\"deck\":[\""+source+"\",\"DEFEND_IRONCLAD\",\"DEFEND_IRONCLAD\",\"DEFEND_IRONCLAD\",\"DEFEND_IRONCLAD\",\"DEFEND_IRONCLAD\",\"DEFEND_IRONCLAD\"]}");
            sim.SetPlayer(deck.RootElement.EnumerateObject().ToDictionary(p=>p.Name,p=>p.Value));
            MegaCrit.Sts2.Core.Commands.CardCmd.Enchant<MegaCrit.Sts2.Core.Models.Enchantments.Imbued>(initial.Players[0].Deck.Cards[0],1m);
            var opening=sim.EnterRoom("combat","GREMLIN_MERC_NORMAL",null);
            sim.AddAutoSpireObservation(opening);
            Console.WriteLine(JsonSerializer.Serialize(opening));
            return;
        }
        sim.EnterRoom("combat","GREMLIN_MERC_NORMAL",null);
        var selector=typeof(RunSimulator).GetField("_cardSelector",Hidden)!.GetValue(sim)!;
        var run=(RunState)typeof(RunSimulator).GetField("_runState",Hidden)!.GetValue(sim)!;
        var player=run.Players[0];
        var snapshot=typeof(RunSimulator).GetMethod("SnapshotReplayPendingSelection",BindingFlags.Static|BindingFlags.NonPublic)!;
        bool hadCause=snapshot.Invoke(null,new[]{selector})!=null;
        bool replacementRejected=false;
        if(mode=="unknown") {
            var originalPending=selector.GetType().GetProperty("PendingTask",Hidden)!.GetValue(selector);
            try {
                selector.GetType().GetMethod("GetSelectedCards")!.Invoke(selector,
                    new object[]{player.PlayerCombatState!.Hand.Cards,0,999999999});
            } catch(TargetInvocationException ex) when(ex.InnerException is InvalidOperationException) {
                replacementRejected=ReferenceEquals(originalPending,
                    selector.GetType().GetProperty("PendingTask",Hidden)!.GetValue(selector));
            }
        } else if(mode=="cancel") {
            selector.GetType().GetMethod("CancelPending")!.Invoke(selector,null);
        } else if(mode=="other_combat") {
            typeof(Creature).GetProperty("CombatState")!.SetValue(player.Creature,null);
        } else throw new ArgumentException(mode);
        bool remaining=snapshot.Invoke(null,new[]{selector})!=null;
        Console.WriteLine(JsonSerializer.Serialize(new {had_cause=hadCause,cause_remaining=remaining,replacement_rejected=replacementRejected}));
    }
}
"""


@pytest.fixture(scope="module")
def lifetime_probe(engine, tmp_path_factory):
    folder = tmp_path_factory.mktemp("opening-native")
    refs = {"Sts2Headless": engine / "src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll",
            "GodotSharp": engine / "src/Sts2Headless/bin/Debug/net9.0/GodotSharp.dll",
            "sts2": engine / "lib/sts2.dll"}
    project = folder / "opening-lifetime.csproj"
    project.write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup><OutputType>Exe</OutputType>'
                       '<TargetFramework>net9.0</TargetFramework><ImplicitUsings>enable</ImplicitUsings>'
                       '<Nullable>enable</Nullable></PropertyGroup><ItemGroup>'
                       + "".join(f'<Reference Include="{name}"><HintPath>{path}</HintPath></Reference>'
                                 for name, path in refs.items()) + '</ItemGroup></Project>')
    (folder / "Program.cs").write_text(LIFETIME_HARNESS)
    build = subprocess.run(["dotnet", "build", str(project), "--nologo", "-v:q"],
                           cwd=engine, capture_output=True, text=True, timeout=60)
    assert build.returncode == 0, build.stdout + build.stderr

    def probe(mode):
        result = subprocess.run([os.environ.get("AUTOSPIRE_DOTNET", "dotnet"),
                                 str(folder / "bin/Debug/net9.0/opening-lifetime.dll"), str(engine), mode],
                                cwd=engine, capture_output=True, text=True, timeout=30)
        assert result.returncode == 0, result.stdout + result.stderr
        return json.loads(next(line for line in reversed(result.stdout.splitlines()) if line.startswith("{")))

    return probe


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["unknown", "cancel", "other_combat"])
def test_native_pending_cause_never_survives_replacement_completion_or_other_combat(lifetime_probe, mode):
    result = lifetime_probe(mode)
    assert result["had_cause"] is True
    # Busy reentry must preserve the first pending task and its exact cause.
    if mode == "unknown":
        assert result["replacement_rejected"] is True
        assert result["cause_remaining"] is True
    else:
        assert result["cause_remaining"] is False
