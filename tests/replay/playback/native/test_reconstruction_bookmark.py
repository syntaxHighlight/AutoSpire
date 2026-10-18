"""Ordinary source-history reconstruction owns immutable native pre-room bookmarks."""
import os
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest

from tests.replay.playback.native.test_checkpoint import HARNESS, Native, original_commands, public
from tests.replay.playback.native.test_checkpoint import native as checkpoint_native

native = checkpoint_native


@pytest.fixture(scope="module")
def opening_prompt_harness(tmp_path_factory):
    if not os.environ.get("AUTOSPIRE_ENGINE"):
        pytest.skip("requires isolated checkpoint engine")
    engine = Path(os.environ["AUTOSPIRE_ENGINE"]).resolve()
    directory = tmp_path_factory.mktemp("reconstruction-opening-prompt")
    native_dir = engine / "src/Sts2Headless/bin/Debug/net9.0"
    refs = {"Sts2Headless": native_dir / "Sts2Headless.dll", "GodotSharp": native_dir / "GodotSharp.dll",
            "sts2": engine / "lib/sts2.dll", "0Harmony": engine / "lib/0Harmony.dll"}
    (directory / "probe.csproj").write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup>'
        '<OutputType>Exe</OutputType><TargetFramework>net9.0</TargetFramework>'
        '<ImplicitUsings>enable</ImplicitUsings><Nullable>enable</Nullable></PropertyGroup>'
        '<ItemGroup>' + ''.join(f'<Reference Include="{name}"><HintPath>{path}</HintPath></Reference>'
                                for name, path in refs.items()) + '</ItemGroup></Project>')
    program = HARNESS.replace("new ReplayCheckpointSession(sim);", 'new ReplayCheckpointSession(sim, Environment.GetEnvironmentVariable("OPENING_REWARD_CHECKPOINTS")=="1", true);')
    program = program.replace('else if(op=="restore_replay_checkpoint")',
        'else if(op=="restore_reconstruction_checkpoint") {sim=session!.RestoreReconstruction('
        'cmd.GetProperty("checkpoint_id").GetString()!,cmd.GetProperty("expected_epoch").GetInt32());result=session.Decision();}'
        '\n    else if(op=="restore_replay_checkpoint")')
    program = program.replace(r'JsonDocument.Parse("{\"relics\":[\"GAMBLING_CHIP\"]}")',
        'JsonDocument.Parse(JsonSerializer.Serialize(new {relics=new[]{cmd.GetProperty("relic").GetString()}}))')
    assert program != HARNESS and 'new[]{cmd.GetProperty("relic").GetString()}' in program
    program = program.replace('var sim=new RunSimulator();',
                              'OpeningCallbackGate.Install();var sim=new RunSimulator();')
    program = program.replace('if(op=="projection")',
        'if(op=="callback_gate") {OpeningCallbackGate.Arm(cmd.TryGetProperty("mode",out var gateMode)'
        '?gateMode.GetString():null);result=new{armed=true};}'
        'else if(op=="callback_gate_result") result=new{waited=OpeningCallbackGate.Waited};'
        'else if(op=="projection")')
    (directory / "OpeningCallbackGate.cs").write_text(
        Path(__file__).with_name("opening_callback_gate.cs").read_text())
    program = program.replace('else if(op=="diag_pending")', r'''else if(op=="diag_opening_win") {
     using var relics=JsonDocument.Parse("{\"relics\":[\"FUR_COAT\",\"MERCURY_HOURGLASS\"]}");
     sim.SetPlayer(relics.RootElement.EnumerateObject().ToDictionary(p=>p.Name,p=>p.Value));
     var run=RunManager.Instance.DebugOnlyGetState();
     var fur=run.Players[0].Relics.Single(r=>r.Id.Entry=="FUR_COAT");
     fur.GetType().GetProperty("FurCoatActIndex")!.SetValue(fur,run.CurrentActIndex);
     fur.GetType().GetProperty("FurCoatCoordCols",Hidden)!.SetValue(fur,new[]{0});
     fur.GetType().GetProperty("FurCoatCoordRows",Hidden)!.SetValue(fur,new[]{1});
     fur.GetType().GetProperty("FurCoatCoordsSet",Hidden)!.SetValue(fur,true);
     result=new{ok=true};
    }
    else if(op=="diag_pending")''')
    (directory / "Program.cs").write_text(program)
    result = subprocess.run(["dotnet", "build", str(directory / "probe.csproj"), "--nologo", "-v:q"],
                            cwd=engine, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return engine, directory / "bin/Debug/net9.0/probe.dll"


@pytest.mark.integration
@pytest.mark.parametrize("relic", ["TOOLBOX", "GAMBLING_CHIP", "CHOICES_PARADOX"])
def test_opening_prompt_bookmark_keeps_real_selection_alive_and_restores_fresh(opening_prompt_harness, tmp_path, relic):
    engine, dll = opening_prompt_harness
    instance = Native(engine, tmp_path / "prompt.log", harness=dll)
    try:
        state = instance.call({"cmd": "start_run", "character": "Ironclad", "seed": "restart-save-roundtrip-1",
                               "replay_evidence": True, "replay_checkpoints": True})
        state = instance.call({"cmd": "action", "action": "choose_option", "args": {"option_index": 1}})
        instance.call({"cmd": "diag_gambling", "relic": relic})
        state = instance.call(next(a["command"] for a in state["autospire"]["legal_actions"]
                                   if a["tokens"][0] == "select_map_node"))
        assert state["decision"] == "card_select" and state["replay_evidence"]["checkpoint"] is None
        cap = deepcopy(state["replay_evidence"]["reconstruction_checkpoint"])
        assert cap["stage"] == "pre_room"
        pending = instance.call({"cmd": "diag_pending"})
        assert pending == {"pending": True, "cause": True, "poisoned": False}
        instance.call({"cmd": "restore_reconstruction_checkpoint", "checkpoint_id": cap["id"],
                       "expected_epoch": 1}, error=True)
        chosen = instance.call({"cmd": "action", "action": "select_cards", "args": {"indices": "0"}})
        assert chosen["decision"] == "combat_play"
        restored = instance.call({"cmd": "restore_reconstruction_checkpoint", "checkpoint_id": cap["id"],
                                  "expected_epoch": 1})
        assert restored["decision"] == "card_select"
        assert public(restored) == public(state)
        before = state["replay_evidence"]["pending_selection_cause"]
        after = restored["replay_evidence"]["pending_selection_cause"]
        assert after["source_kind"] == before["source_kind"] == "RELIC." + relic
        assert after["candidate_refs"] != before["candidate_refs"]
        assert restored["replay_evidence"]["checkpoint"] is None
        assert restored["replay_evidence"]["restored_reconstruction_checkpoint"]["native_reload_count"] == 1
        assert instance.call({"cmd": "diag_pending"}) == {"pending": True, "cause": True, "poisoned": False}
        chosen = instance.call({"cmd": "action", "action": "select_cards", "args": {"indices": "0"}})
        assert chosen["decision"] == "combat_play"
    finally:
        instance.close()


@pytest.mark.integration
@pytest.mark.parametrize("boundary", ["enter", "restore"])
@pytest.mark.parametrize("mode", [None, "late_callback"])
def test_opening_choice_waits_for_callback_exit(opening_prompt_harness, tmp_path, boundary, mode):
    """A published choice remains executable when its dispatcher has not returned yet."""
    engine, dll = opening_prompt_harness
    instance = Native(engine, tmp_path / "callback.log", harness=dll)
    try:
        instance.call({"cmd": "start_run", "character": "Ironclad",
                       "seed": "restart-save-roundtrip-1", "replay_evidence": True,
                       "replay_checkpoints": True})
        state = instance.call({"cmd": "action", "action": "choose_option",
                               "args": {"option_index": 1}})
        instance.call({"cmd": "diag_gambling", "relic": "GAMBLING_CHIP"})
        if boundary == "enter":
            instance.call({"cmd": "callback_gate", "mode": mode})
        state = instance.call(next(a["command"] for a in state["autospire"]["legal_actions"]
                                   if a["tokens"][0] == "select_map_node"))
        if boundary == "restore":
            cap = state["replay_evidence"]["reconstruction_checkpoint"]
            instance.call({"cmd": "action", "action": "select_cards", "args": {"indices": "0"}})
            instance.call({"cmd": "callback_gate", "mode": mode})
            state = instance.call({"cmd": "restore_reconstruction_checkpoint",
                                   "checkpoint_id": cap["id"], "expected_epoch": 1})
        assert state["decision"] == "card_select"
        assert instance.call({"cmd": "callback_gate_result"}) == {"waited": True}
        assert instance.call({"cmd": "diag_pending"}) == {
            "pending": True, "cause": True, "poisoned": False}
        assert instance.call({"cmd": "action", "action": "select_cards",
                              "args": {"indices": "0"}})["decision"] == "combat_play"
    finally:
        instance.close()


@pytest.mark.integration
@pytest.mark.parametrize("mode, message", [
    ("ownership", "stable owned opening selection"),
    ("timeout", "callback did not settle within 10 seconds"),
])
def test_opening_handoff_still_rejects_invalid_or_stuck_callbacks(
        opening_prompt_harness, tmp_path, mode, message):
    engine, dll = opening_prompt_harness
    instance = Native(engine, tmp_path / "invalid-callback.log", harness=dll)
    try:
        instance.call({"cmd": "start_run", "character": "Ironclad",
                       "seed": "restart-save-roundtrip-1", "replay_evidence": True,
                       "replay_checkpoints": True})
        state = instance.call({"cmd": "action", "action": "choose_option",
                               "args": {"option_index": 1}})
        instance.call({"cmd": "diag_gambling", "relic": "GAMBLING_CHIP"})
        instance.call({"cmd": "callback_gate", "mode": mode})
        result = instance.call(next(a["command"] for a in state["autospire"]["legal_actions"]
                                    if a["tokens"][0] == "select_map_node"), error=True)
        assert message in result["message"]
        assert "autospire" not in result
    finally:
        instance.close()


def entrance(native):
    state = native.call({"cmd": "start_run", "character": "Ironclad",
                         "seed": "restart-save-roundtrip-1", "replay_evidence": True,
                         "replay_checkpoints": True, "replay_reconstruction": True})
    state = native.call({"cmd": "action", "action": "choose_option", "args": {"option_index": 1}})
    node = next(a for a in state["autospire"]["legal_actions"] if a["tokens"][0] == "select_map_node")
    return native.call(node["command"])


@pytest.mark.integration
def test_immutable_bookmark_can_restore_repeatedly_with_native_reload_accounting(native):
    before = entrance(native)
    bookmark = deepcopy(before["replay_evidence"]["reconstruction_checkpoint"])
    assert bookmark == before["replay_evidence"]["checkpoint"]
    assert before["replay_evidence"]["restored_reconstruction_checkpoint"] is None
    assert bookmark["saved_projection"]["num_reloads"] == 0
    for epoch in (1, 2, 3):
        attack = next(a["command"] for a in before["autospire"]["legal_actions"]
                      if a["tokens"][0] == "play_card" and len(a["tokens"]) == 3)
        native.call(attack)
        after = native.call({"cmd": "restore_reconstruction_checkpoint",
                             "checkpoint_id": bookmark["id"], "expected_epoch": epoch})
        receipt = after["replay_evidence"]["restored_reconstruction_checkpoint"]
        assert receipt["saved_projection"] == bookmark["saved_projection"]
        assert receipt["save_sha256"] == bookmark["save_sha256"]
        assert receipt["build_sha256"] == bookmark["build_sha256"]
        assert receipt["saved_native_reload_count"] == 0
        assert receipt["native_reload_count"] == receipt["restore_count"] == epoch
        assert receipt["old_epoch"] == epoch and receipt["epoch"] == epoch + 1
        assert after["replay_evidence"]["checkpoint_epoch"] == epoch + 1
        assert after["replay_evidence"]["restored_checkpoint"] is None
        assert after["autospire"]["revision"] != before["autospire"]["revision"]
        assert {c["ref"] for c in before["autospire"]["cards"]}.isdisjoint(
            c["ref"] for c in after["autospire"]["cards"])
        assert public(after) == public(before)
        before = after


@pytest.mark.integration
@pytest.mark.parametrize("fault", ["foreign", "epoch", "count", "path", "old_restore", "source"])
def test_bad_bookmark_control_is_rejected_without_changing_live_session(native, fault):
    before = entrance(native)
    bookmark = before["replay_evidence"]["reconstruction_checkpoint"]
    command = {"cmd": "restore_reconstruction_checkpoint", "checkpoint_id": bookmark["id"],
               "expected_epoch": 1}
    if fault == "foreign":
        command["checkpoint_id"] = "unknown"
    elif fault == "epoch":
        command["expected_epoch"] = 2
    elif fault == "count":
        command["native_reload_count"] = 99
    elif fault == "path":
        command["path"] = "/private/tmp/unowned-save.json"
    elif fault == "old_restore":
        command["cmd"] = "restore_replay_checkpoint"
    else:
        command = {"cmd": "start_run", "character": "Ironclad", "seed": "foreign"}
    native.call(command, error=True)
    after = native.call({"cmd": "restore_reconstruction_checkpoint", "checkpoint_id": bookmark["id"],
                         "expected_epoch": 1})
    assert after["replay_evidence"]["restored_reconstruction_checkpoint"]["native_reload_count"] == 1


@pytest.mark.integration
def test_earlier_bookmark_survives_later_room_capture_and_epoch(native):
    first = entrance(native)
    bookmark = deepcopy(first["replay_evidence"]["reconstruction_checkpoint"])
    state = native.call({"cmd": "restore_reconstruction_checkpoint", "checkpoint_id": bookmark["id"],
                         "expected_epoch": 1})
    for command in original_commands():
        state = native.call(command)
    state = native.call(next(a["command"] for a in state["autospire"]["legal_actions"]
                             if a["tokens"][0] == "leave_rewards"))
    second = native.call(next(a["command"] for a in state["autospire"]["legal_actions"]
                              if a["tokens"][0] == "select_map_node"))
    later = deepcopy(second["replay_evidence"]["reconstruction_checkpoint"])
    assert later["id"] != bookmark["id"] and later["epoch"] == 2
    assert later["saved_projection"]["num_reloads"] == 1
    returned = native.call({"cmd": "restore_reconstruction_checkpoint", "checkpoint_id": bookmark["id"],
                            "expected_epoch": 2})
    assert public(returned) == public(first)
    receipt = returned["replay_evidence"]["restored_reconstruction_checkpoint"]
    assert receipt["native_reload_count"] == 2 and receipt["saved_native_reload_count"] == 0
    returned = native.call({"cmd": "restore_reconstruction_checkpoint", "checkpoint_id": later["id"],
                            "expected_epoch": 3})
    assert public(returned) == public(second)
    receipt = returned["replay_evidence"]["restored_reconstruction_checkpoint"]
    assert receipt["native_reload_count"] == 3 and receipt["saved_native_reload_count"] == 1
    assert receipt["saved_projection"] == later["saved_projection"]


@pytest.mark.integration
@pytest.mark.parametrize("flags", [
    {"replay_reconstruction": "true"},
    {"replay_reconstruction": True},
    {"replay_reconstruction": True, "replay_checkpoints": True},
])
def test_reconstruction_requires_explicit_private_startup(native, flags):
    native.call({"cmd": "start_run", "character": "Ironclad", "seed": "test", **flags}, error=True)


@pytest.mark.integration
def test_reconstruction_accepts_reward_checkpoints_in_the_same_session(native):
    state = native.call({"cmd": "start_run", "character": "Ironclad", "seed": "test",
                         "replay_reconstruction": True, "replay_checkpoints": True,
                         "replay_evidence": True, "replay_reward_checkpoints": True})
    assert state['replay_evidence']['checkpoint_version'] == 2
    assert state['replay_evidence']['reconstruction_checkpoint']['stage'] == 'pre_room'


@pytest.mark.integration
def test_reconstruction_command_is_disabled_in_ordinary_checkpoint_mode(native):
    native.call({"cmd": "start_run", "character": "Ironclad", "seed": "test",
                 "replay_checkpoints": True, "replay_evidence": True})
    native.call({"cmd": "restore_reconstruction_checkpoint", "checkpoint_id": "foreign",
                 "expected_epoch": 1}, error=True)


@pytest.mark.integration
@pytest.mark.parametrize('reward_checkpoints', [False, True])
def test_combat_won_during_map_entry_does_not_publish_stale_room_save(
        opening_prompt_harness, tmp_path, reward_checkpoints):
    engine, dll = opening_prompt_harness
    instance = Native(engine, tmp_path / 'opening-win.log', harness=dll,
                      extra_env={'OPENING_REWARD_CHECKPOINTS': '1' if reward_checkpoints else '0'})
    try:
        instance.call(dict(cmd='start_run', character='Ironclad', seed='restart-save-roundtrip-1',
                           replay_evidence=True, replay_checkpoints=True,
                           replay_reward_checkpoints=reward_checkpoints))
        instance.call(dict(cmd='action', action='choose_option', args=dict(option_index=1)))
        instance.call(dict(cmd='diag_opening_win'))
        state = instance.call(dict(cmd='action', action='select_map_node', args=dict(col=0, row=1)))
        assert state['decision'] == 'reward_screen'
        assert state['replay_evidence']['opening_enemies']
        assert state['replay_evidence']['opening_draw_order']
        assert state['autospire']['enemies'] is None
        for key in ('checkpoint', 'reconstruction_checkpoint'):
            checkpoint = state['replay_evidence'][key]
            if reward_checkpoints:
                assert checkpoint['stage'] == 'pre_finished_combat'
                assert checkpoint['save_generation'] == state['replay_evidence']['checkpoint_save_generation']
            else:
                assert checkpoint is None
        assert not instance.call(dict(cmd='diag_pending'))['poisoned']
        state = instance.call(dict(cmd='action', action='leave_rewards', args={}))
        assert state['decision'] == 'map_select'
    finally:
        instance.close()
