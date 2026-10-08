"""Opening GamblingChip choices need exact native cause and ordinary draw/pick checks."""

import copy
import json
import os
import subprocess
from pathlib import Path

import pytest

import autospire.replay.execution.converter as converter
import autospire.replay.execution.profiles as execution_profiles
import autospire.replay.execution.segment as execution_segment
from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient
from autospire.game.observation import ObservationAdapter

ROOT = Path(__file__).parents[3]


def opening_run(monkeypatch, fault=None, *, resumed=False):
    map_state = json.loads((ROOT / "tests/fixtures/protocol/map.json").read_text())["before"]
    fixture = json.loads((ROOT / "tests/fixtures/protocol/card-selection.json").read_text())
    before, after = fixture["before"], fixture["after"]
    hand = [c for c in before["autospire"]["cards"] if c["zone"] == "hand"]
    by_ref = {c["ref"]: i + 1 for i, c in enumerate(hand)}
    picked = [c for c in hand if c["ref"] in fixture["action"][1:-1]]
    drawn = [{"ref": c["ref"], "kind": c["kind"], "turn_start": True} for c in hand]
    extra = [c for c in after["autospire"]["cards"] if c["zone"] == "hand" and c["ref"] not in by_ref]
    cause = {"operation": "from_hand_for_discard", "source_ref": "gambling-relic",
             "source_kind": "RELIC.GAMBLING_CHIP", "source_owner_ref": "player",
             "player_ref": "player", "player_kind": "CHARACTER.IRONCLAD",
             "combat_ref": "new-combat", "pcs_ref": "new-pcs", "round": 1, "player_turn": 1,
             "act": 1, "floor": 1, "act_floor": 1, "min_select": 0, "max_select": 999999999,
             "cancelable": False, "filter_null": True, "candidate_refs": list(by_ref)}
    before["autospire"]["prompt"].update(source="select_map_node", cancelable=False)
    before["autospire"]["relics"].append({**before["autospire"]["relics"][0],
                                        "ref": "gambling-relic", "kind": "RELIC.GAMBLING_CHIP"})
    opening = [{**enemy, "hp": stats["hp"], "max_hp": stats["max_hp"]}
               for enemy, stats in zip(before["autospire"]["enemies"], before["enemies"])]
    evidence = {"pending_selection_cause_version": 1, "pending_selection_cause": cause,
                "energy_player_ref": "player", "energy_combat_ref": "new-combat", "energy_pcs_ref": "new-pcs",
                "opening_enemies": opening, "played_cards": [], "hand_flushes": [], "selections": [],
                "drawn_cards": drawn, "generated_cards": [], "spawned_enemies": []}
    before["replay_evidence"] = evidence
    after["replay_evidence"] = copy.deepcopy(evidence)
    after["replay_evidence"].update(pending_selection_cause=None,
        drawn_cards=drawn + [{"ref": c["ref"], "kind": c["kind"], "turn_start": False} for c in extra],
        selections=[[{"ref": c["ref"], "kind": c["kind"], "upgrade": c["upgrade"], "zone": "hand"}
                     for c in picked]])
    events = [{"t": "header", "s": 0, "replay_version": 7, "floor": 0,
               "character": "IRONCLAD", "ascension": 0, "seed": "opening"},
              {"t": "room", "s": 1, "act": 1, "floor": 1, "depth": 1, "coord": "1,1", "kind": "combat"},
              {"t": "combat_start", "s": 2, "act": 1, "floor": 1,
               "enemies": [{"cid": i + 1, "id": c["kind"].split(".")[1], "hp": c["hp"], "max_hp": c["max_hp"]}
                           for i, c in enumerate(opening)]}]
    events += [{"t": "draw", "c": by_ref[c["ref"]], "id": c["kind"].split(".")[1], "turn_start": True} for c in hand]
    events += [{"t": "pick", "selector": "human", "n_picked": len(picked),
                "cards": [{"c": by_ref[c["ref"]], "id": c["kind"].split(".")[1], "up": c["upgrade"]} for c in picked]}]
    events += [{"t": "discard", "c": by_ref[c["ref"]], "id": c["kind"].split(".")[1]} for c in picked]
    events += [{"t": "draw", "c": len(hand) + i + 1, "id": c["kind"].split(".")[1], "turn_start": False}
               for i, c in enumerate(extra)]
    for i, event in enumerate(events):
        event.setdefault("s", i)
        event.setdefault("act", 1)
        event.setdefault("floor", 1)
    if fault == "missing_cause":
        evidence.pop("pending_selection_cause")
    elif fault == "missing_version":
        evidence.pop("pending_selection_cause_version")
    elif fault == "other_source":
        cause["source_kind"] = "POTION.GAMBLERS_BREW"
    elif fault == "unknown_operation":
        cause["operation"] = "unknown"
    elif fault == "filter":
        cause["filter_null"] = False
    elif fault in {"source_ref", "source_owner_ref", "player_ref", "combat_ref", "pcs_ref", "player_kind"}:
        cause[fault] = "foreign"
    elif fault in {"round", "player_turn", "act", "floor", "act_floor"}:
        cause[fault] = 2
    elif fault == "played":
        evidence["played_cards"] = [{}]
    elif fault == "unconsumed_selection":
        evidence["selections"] = [[]]
    elif fault == "candidate_missing":
        cause["candidate_refs"] = list(by_ref)[:-1]
    elif fault == "candidate_duplicate":
        cause["candidate_refs"] += cause["candidate_refs"][:1]
    elif fault == "bounds":
        cause["max_select"] = 5
    elif fault == "prompt_source":
        before["autospire"]["prompt"]["source"] = "play_card"
    elif fault == "duplicate_start":
        events.insert(3, {**events[2], "s": 3})
    elif fault == "wrong_draw":
        events[3]["id"] = "BASH"
    elif fault == "missing_native_pick":
        after["replay_evidence"]["selections"] = []
    elif fault == "wrong_native_pick":
        after["replay_evidence"]["selections"][0][0]["kind"] = "CARD.BASH"
    if resumed:
        events.insert(1, {"t": "replay_resume", "act": 1, "floor": 1, "room_kind": "combat", "resume_mode": "restart_room",
            "hp": before["player"]["hp"], "gold": before["player"]["gold"],
            "header": {"replay_version": 7, "potions": [],
                       "starting_relics": [r["kind"].split(".")[1] for r in before["autospire"]["relics"]]}})
        if fault == "resume_other_room":
            events[1]["room_kind"] = "event"
        elif fault == "resume_unknown_mode":
            events[1]["resume_mode"] = "unknown"
        elif fault == "resume_wrong_saved_floor":
            events[1]["floor"] = 2
        elif fault == "resume_relics":
            events[1]["header"]["starting_relics"] = []
        for i, event in enumerate(events):
            event["s"] = i
    submitted = []

    class FakeEngine:
        def __init__(self, *args, **kwargs):
            self.current = map_state

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def request(self, command):
            assert command["cmd"] in {"start_run", "get_map"}
            return self.current

        def submit(self, prefix, *, revision):
            submitted.append(prefix)
            self.current = before if prefix[0] == "select_map_node" else after
            return self.current

    monkeypatch.setattr(execution_segment, "EngineClient", FakeEngine)
    convert = execution_segment._convert_segment if resumed else converter.convert
    return convert(events, Path("fake")), submitted


def test_opening_selection_keeps_native_draw_and_pick_validation(monkeypatch):
    (result, samples), actions = opening_run(monkeypatch)
    assert result["error"] == "missing terminal", result
    assert samples == []
    assert result["checks"]["native_opening_gambling_selection"] == 1
    assert result["checks"]["native_drawn_instance"] == 7
    assert result["checks"]["native_selection"] == 1
    assert [action[0] for action in actions] == ["select_map_node", "select_cards"]


@pytest.mark.parametrize("fault,reason", [
    ("missing_cause", "missing native opening selection cause"),
    ("missing_version", "missing native opening selection cause"),
    ("other_source", "unsupported native opening selection cause"),
    ("unknown_operation", "unsupported native opening selection cause"),
    ("filter", "unsupported native opening selection cause"),
    ("source_ref", "native opening selection source mismatch"),
    *[(key, "native opening selection identity mismatch") for key in
      ("source_owner_ref", "player_ref", "combat_ref", "pcs_ref", "player_kind")],
    *[(key, "native opening selection is not at combat start") for key in
      ("round", "player_turn", "played", "unconsumed_selection")],
    *[(key, "native opening selection location mismatch") for key in ("act", "floor", "act_floor")],
    ("candidate_missing", "native opening selection offer mismatch"),
    ("candidate_duplicate", "native opening selection offer mismatch"),
    ("bounds", "native opening selection offer mismatch"),
    ("prompt_source", "native opening selection offer mismatch"),
    ("duplicate_start", "native opening selection combat domain reused"),
    ("wrong_draw", "native draw order mismatch"),
    ("missing_native_pick", "recorded selection absent from native history"),
    ("wrong_native_pick", "native selection metadata mismatch"),
])
def test_opening_selection_refuses_unproved_or_changed_source(monkeypatch, fault, reason):
    (result, samples), _ = opening_run(monkeypatch, fault)
    assert result["error"] == reason, result
    assert samples == []


def test_resumed_opening_selection_proves_same_cause_before_first_pick(monkeypatch):
    (result, samples), actions = opening_run(monkeypatch, resumed=True)
    assert result["error"] == "missing terminal", result
    assert result["checks"]["native_resumed_opening_gambling_selection"] == 1
    assert result["checks"]["native_opening_gambling_selection"] == 1
    assert result["checks"]["native_selection"] == 1
    assert result["checks"]["restarted_room_checkpoint"] == 1
    assert [a[0] for a in actions] == ["select_map_node", "select_cards"]
    assert samples == []


@pytest.mark.parametrize("fault", ["missing_cause", "missing_version", "other_source", "unknown_operation",
    "filter", "source_ref", "source_owner_ref", "player_ref", "combat_ref", "pcs_ref", "player_kind",
    "round", "player_turn", "act", "floor", "act_floor", "played", "unconsumed_selection",
    "candidate_missing", "candidate_duplicate", "bounds", "prompt_source", "resume_other_room", "resume_unknown_mode",
    "resume_wrong_saved_floor", "resume_relics"])
def test_resumed_opening_selection_rejects_before_any_selection_input(monkeypatch, fault):
    (result, samples), actions = opening_run(monkeypatch, fault, resumed=True)
    assert result["error"] != "missing terminal", result
    assert [a[0] for a in actions] == ["select_map_node"]
    assert samples == []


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
        } else if(mode=="fault" || mode=="canceled_task") {
            var tcs=(TaskCompletionSource<IEnumerable<CardModel>>)selector.GetType().GetField("_pendingTcs",Hidden)!.GetValue(selector)!;
            if(mode=="fault") tcs.TrySetException(new InvalidOperationException("diagnostic fault"));
            else tcs.TrySetCanceled();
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
@pytest.mark.parametrize("mode", ["unknown", "cancel", "fault", "canceled_task", "other_combat"])
def test_native_pending_cause_never_survives_replacement_completion_or_other_combat(lifetime_probe, mode):
    result = lifetime_probe(mode)
    assert result["had_cause"] is True
    # Busy reentry must preserve the first pending task and its exact cause.
    if mode == "unknown":
        assert result["replacement_rejected"] is True
        assert result["cause_remaining"] is True
    else:
        assert result["cause_remaining"] is False
