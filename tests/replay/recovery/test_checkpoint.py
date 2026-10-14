"""Opaque native pre-room buffers restore without source-authored game state."""
import json
import os
import re
import subprocess
from copy import deepcopy
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[3]


class Native:
    def __init__(self, engine, log, *, harness=None, extra_env=None):
        self.log = log.open('w')
        command = [os.environ.get('AUTOSPIRE_DOTNET', 'dotnet'),
            str(engine / 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll')] if harness is None else [
                os.environ.get('AUTOSPIRE_DOTNET', 'dotnet'), str(harness), str(engine)]
        self.process = subprocess.Popen(command,
            cwd=engine, env=os.environ | {'STS2_LIB': str(engine / 'lib')} | (extra_env or {}),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True)
        assert self.read()['type'] == 'ready'

    def read(self):
        while line := self.process.stdout.readline():
            if line.startswith('{'):
                return json.loads(line)
        raise AssertionError('native process exited')

    def call(self, command, *, error=False):
        self.process.stdin.write(json.dumps(command) + '\n')
        self.process.stdin.flush()
        result = self.read()
        assert (result.get('type') == 'error') is error, result
        return result

    def close(self):
        self.process.terminate()
        self.process.wait(timeout=10)
        self.log.close()


@pytest.fixture
def native(tmp_path):
    if not os.environ.get('AUTOSPIRE_ENGINE'):
        pytest.skip('requires isolated checkpoint engine')
    instance = Native(Path(os.environ['AUTOSPIRE_ENGINE']).resolve(), tmp_path / 'native.log')
    try:
        yield instance
    finally:
        instance.close()


def entrance(native, *, enabled=True, character='Ironclad', profile=None):
    state = native.call({'cmd': 'start_run', 'character': character, 'seed': 'restart-save-roundtrip-1',
                         **({'unlock_profile': profile} if profile else {}),
                         'replay_evidence': True, **({'replay_checkpoints': True} if enabled else {})})
    state = native.call({'cmd': 'action', 'action': 'choose_option', 'args': {'option_index': 1}})
    node = next(a for a in state['autospire']['legal_actions'] if a['tokens'][0] == 'select_map_node')
    return native.call(node['command'])


def restore(native, checkpoint, *, epoch=None, **kwargs):
    return native.call({'cmd': 'restore_replay_checkpoint', 'checkpoint_id': checkpoint['id'],
                        'expected_epoch': checkpoint['epoch'] if epoch is None else epoch, **kwargs})


def public(state):
    def clean(value):
        if isinstance(value, dict):
            return {k: clean(v) for k, v in value.items() if k not in ('ref', 'revision', 'legal_actions')}
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, str) and re.fullmatch(r'[0-9a-f]{32}', value):
            return '<instance>'
        return value
    auto = clean(state['autospire'])
    draw = iter(sorted([c for c in auto['cards'] if c['zone'] == 'draw'], key=lambda c: json.dumps(c, sort_keys=True)))
    auto['cards'] = [next(draw) if c['zone'] == 'draw' else c for c in auto['cards']]
    auto['legal_commands'] = [a['command'] for a in state['autospire']['legal_actions']]
    return {k: v for k, v in state.items() if k not in ('autospire', 'replay_evidence', 'replay_operation')} | {'auto': auto}


@pytest.mark.integration
def test_actual_save_checkpoint_restores_native_entrance(native):
    before = entrance(native)
    checkpoint = deepcopy(before['replay_evidence']['checkpoint'])
    assert checkpoint['stage'] == 'pre_room' and checkpoint['entry_room_depth'] == 1
    assert checkpoint['entry_act'] == checkpoint['act'] == 1
    assert checkpoint['entry_floor'] == checkpoint['floor'] + 1
    assert checkpoint['entry_act_floor'] == checkpoint['act_floor']
    assert checkpoint['saved_projection']['rng']['seed'] == 'restart-save-roundtrip-1'
    attack = next(a['command'] for a in before['autospire']['legal_actions']
                  if a['tokens'][0] == 'play_card' and len(a['tokens']) == 3)
    native.call(attack)
    after = restore(native, checkpoint)
    assert public(before) == public(after)
    assert after['autospire']['revision'] != before['autospire']['revision']
    assert after['replay_evidence']['restored_checkpoint']['epoch'] == 2
    assert after['replay_evidence']['restored_checkpoint']['native_reload_count'] == 1
    assert after['replay_evidence']['played_cards'] == []
    assert after['replay_evidence']['checkpoint'] is None
    assert after['replay_evidence']['checkpoint_memory_write_count'] >= before['replay_evidence']['checkpoint_memory_write_count']
    assert after['replay_evidence']['opening_enemies'] != []


@pytest.mark.integration
@pytest.mark.parametrize('fault', ['foreign', 'epoch', 'path', 'json', 'state_override'])
def test_bad_control_arguments_do_not_change_live_entrance(native, fault):
    state = entrance(native)
    checkpoint = state['replay_evidence']['checkpoint']
    command = {'cmd': 'restore_replay_checkpoint', 'checkpoint_id': checkpoint['id'], 'expected_epoch': 1}
    if fault == 'foreign':
        command['checkpoint_id'] = 'not-in-session'
    elif fault == 'epoch':
        command['expected_epoch'] = 2
    else:
        command[fault] = {} if fault != 'path' else '/never/opened'
    native.call(command, error=True)
    assert public(restore(native, checkpoint)) == public(state)


@pytest.mark.integration
def test_reused_token_is_rejected_before_mutation(native):
    state = entrance(native)
    checkpoint = state['replay_evidence']['checkpoint']
    restored = restore(native, checkpoint)
    native.call({'cmd': 'restore_replay_checkpoint', 'checkpoint_id': checkpoint['id'], 'expected_epoch': 2}, error=True)
    attack = next(a['command'] for a in restored['autospire']['legal_actions']
                  if a['tokens'][0] == 'play_card' and len(a['tokens']) == 3)
    assert native.call(attack)['decision'] == 'combat_play'


@pytest.mark.integration
def test_capability_off_keeps_existing_private_observation(native):
    state = entrance(native, enabled=False)
    assert 'checkpoint_version' not in state['replay_evidence']
    native.call({'cmd': 'restore_replay_checkpoint', 'checkpoint_id': 'unknown', 'expected_epoch': 1}, error=True)
    attack = next(a['command'] for a in state['autospire']['legal_actions']
                  if a['tokens'][0] == 'play_card' and len(a['tokens']) == 3)
    assert native.call(attack)['decision'] == 'combat_play'


@pytest.mark.integration
@pytest.mark.parametrize('command', [{'cmd': 'load_save', 'json': '{}'},
    {'cmd': 'set_player', 'hp': 999}, {'cmd': 'write_continue_save', 'path': '/never/opened'},
    {'cmd': 'quit', 'path': '/never/opened'}])
def test_checkpoint_mode_has_no_debug_or_external_save_escape(native, command):
    state = entrance(native)
    native.call(command, error=True)
    assert public(restore(native, state['replay_evidence']['checkpoint'])) == public(state)


def original_commands():
    path = ROOT / '.local/diagnostics/replay-iteration-4/restart-save-roundtrip-result.json'
    if not path.exists():
        pytest.skip('requires bounded 17-action roundtrip fixture')
    return json.loads(path.read_text())['commands']


@pytest.mark.integration
def test_real_seventeen_action_trajectory_after_restore_matches_fresh_process(native, tmp_path):
    before = entrance(native)
    second = Native(Path(os.environ['AUTOSPIRE_ENGINE']).resolve(), tmp_path / 'baseline.log')
    try:
        baseline = entrance(second)
        native.call(next(a['command'] for a in before['autospire']['legal_actions']
                         if a['tokens'][0] == 'play_card' and len(a['tokens']) == 3))
        restored = restore(native, before['replay_evidence']['checkpoint'])
        assert public(restored) == public(baseline)
        commands = original_commands()
        assert len(commands) == 17
        for command in commands:
            a, b = native.call(command), second.call(command)
            assert public(a) == public(b)
    finally:
        second.close()


@pytest.mark.integration
def test_second_checkpoint_restores_with_same_memory_profile(native):
    state = entrance(native)
    state = restore(native, state['replay_evidence']['checkpoint'])
    for command in original_commands():
        state = native.call(command)
    state = native.call(next(a['command'] for a in state['autospire']['legal_actions'] if a['tokens'][0] == 'leave_rewards'))
    state = native.call(next(a['command'] for a in state['autospire']['legal_actions'] if a['tokens'][0] == 'select_map_node'))
    checkpoint = state['replay_evidence']['checkpoint']
    assert checkpoint['epoch'] == 2 and checkpoint['saved_projection']['players'][0]['gold'] > 99
    writes = state['replay_evidence']['checkpoint_memory_write_count']
    after = restore(native, checkpoint)
    assert public(after) == public(state)
    assert after['replay_evidence']['checkpoint_epoch'] == 3
    assert after['replay_evidence']['restored_checkpoint']['native_reload_count'] == 2
    assert after['replay_evidence']['checkpoint_memory_write_count'] >= writes
    assert after['player']['gold'] == state['player']['gold']


@pytest.mark.integration
def test_completed_combat_cannot_restore_its_old_checkpoint(native):
    state = entrance(native)
    checkpoint = state['replay_evidence']['checkpoint']
    for command in original_commands():
        state = native.call(command)
    assert state['decision'] == 'reward_screen'
    native.call({'cmd': 'restore_replay_checkpoint', 'checkpoint_id': checkpoint['id'], 'expected_epoch': 1}, error=True)


@pytest.mark.integration
@pytest.mark.parametrize('coordinate', [{'col': 256, 'row': 1}, {'col': 0, 'row': 255}, {'col': -1, 'row': 1}])
def test_illegal_map_argument_does_not_capture_or_consume_checkpoint(native, coordinate):
    state = entrance(native)
    native.call({'cmd': 'action', 'action': 'select_map_node', 'args': coordinate}, error=True)
    assert public(restore(native, state['replay_evidence']['checkpoint'])) == public(state)


@pytest.mark.integration
@pytest.mark.parametrize('kind', ['string', 'bool', 'wrapped'])
def test_map_capture_rejects_noninteger_and_wrapped_coordinates_before_entry(native, kind):
    native.call({'cmd': 'start_run', 'character': 'Ironclad', 'seed': 'restart-save-roundtrip-1',
                 'replay_evidence': True, 'replay_checkpoints': True})
    state = native.call({'cmd': 'action', 'action': 'choose_option', 'args': {'option_index': 1}})
    command = next(a['command'] for a in state['autospire']['legal_actions'] if a['tokens'][0] == 'select_map_node')
    bad = deepcopy(command)
    bad['args']['row'] = {'string': str(command['args']['row']), 'bool': bool(command['args']['row']),
                          'wrapped': command['args']['row'] + 256}[kind]
    native.call(bad, error=True)
    entered = native.call(command)
    assert entered['decision'] == 'combat_play' and entered['replay_evidence']['checkpoint']['capture_action_ordinal'] == 1


@pytest.fixture(scope='module')
def checkpoint_harness(tmp_path_factory):
    if not os.environ.get('AUTOSPIRE_ENGINE'):
        pytest.skip('requires isolated checkpoint engine')
    engine = Path(os.environ['AUTOSPIRE_ENGINE']).resolve()
    directory = tmp_path_factory.mktemp('checkpoint-harness')
    native_dir = engine / 'src/Sts2Headless/bin/Debug/net9.0'
    refs = {'Sts2Headless': native_dir / 'Sts2Headless.dll', 'GodotSharp': native_dir / 'GodotSharp.dll',
            'sts2': engine / 'lib/sts2.dll', '0Harmony': engine / 'lib/0Harmony.dll'}
    (directory / 'probe.csproj').write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup>'
        '<OutputType>Exe</OutputType><TargetFramework>net9.0</TargetFramework>'
        '<ImplicitUsings>enable</ImplicitUsings><Nullable>enable</Nullable></PropertyGroup>'
        '<ItemGroup>' + ''.join(f'<Reference Include="{name}"><HintPath>{path}</HintPath></Reference>'
                                for name, path in refs.items()) + '</ItemGroup></Project>')
    (directory / 'Program.cs').write_text(HARNESS)
    result = subprocess.run(['dotnet', 'build', str(directory / 'probe.csproj'), '--nologo', '-v:q'],
                             cwd=engine, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return engine, directory / 'bin/Debug/net9.0/probe.dll'


@pytest.fixture
def diagnostic(checkpoint_harness, tmp_path):
    engine, dll = checkpoint_harness
    obj = Native(engine, tmp_path / 'diagnostic.log', harness=dll)
    try:
        yield obj
    finally:
        obj.close()


@pytest.mark.integration
@pytest.mark.parametrize('mode', ['pending', 'save_pending', 'save_fault', 'energy_pending',
                                'foreign_reward', 'foreign_bundle', 'extra_selector', 'buffer'])
def test_lifetime_or_buffer_contradiction_rejects_before_teardown(diagnostic, mode):
    state = entrance(diagnostic)
    result = diagnostic.call({'cmd': 'diag_restore', 'mode': mode,
                              'id': state['replay_evidence']['checkpoint']['id']})
    assert result['rejected'] and result['same_simulator'] and result['same_run']
    assert result['poisoned'] is False
    if mode == 'pending':
        assert result['pending_preserved'] is True


@pytest.mark.integration
def test_memory_manager_and_profile_survive_two_real_restores(diagnostic):
    state = entrance(diagnostic)
    first = diagnostic.call({'cmd': 'storage'})
    assert first['store_type'] == 'MockGodotFileIo' and first['should_save'] is False
    state = restore(diagnostic, state['replay_evidence']['checkpoint'])
    after = diagnostic.call({'cmd': 'storage'})
    assert all(after[k] for k in ('same_manager', 'same_store', 'same_progress', 'same_profile', 'same_prefs'))
    assert after['should_save'] and after['disk_calls'] == 0 and after['replay_enabled'] is False
    for command in original_commands():
        state = diagnostic.call(command)
    state = diagnostic.call(next(a['command'] for a in state['autospire']['legal_actions'] if a['tokens'][0] == 'leave_rewards'))
    state = diagnostic.call(next(a['command'] for a in state['autospire']['legal_actions'] if a['tokens'][0] == 'select_map_node'))
    before_second = diagnostic.call({'cmd': 'storage'})
    restore(diagnostic, state['replay_evidence']['checkpoint'])
    final = diagnostic.call({'cmd': 'storage'})
    assert all(final[k] for k in ('same_manager', 'same_store', 'same_progress', 'same_profile', 'same_prefs'))
    assert final['profile_id'] == first['profile_id'] == 0
    assert final['should_save'] and final['disk_calls'] == 0 and final['replay_enabled'] is False
    assert final['disk_guards'] > 0 and all(final['owned_submanager_stores'].values())
    assert final['disabled_replay_calls'] >= 1
    assert final['write_count'] >= before_second['write_count'] > first['write_count']
    assert any(p.endswith('/current_run.save') for p in final['write_paths'])
    assert any(p.endswith('/progress.save') for p in final['write_paths'])


@pytest.mark.integration
def test_restricted_native_unlock_profile_is_not_rebuilt_during_restore(diagnostic):
    state = entrance(diagnostic, character='Regent', profile='regent3_locked')
    before = diagnostic.call({'cmd': 'projection'})
    assert diagnostic.call({'cmd': 'storage'})['regent3'] is False
    state = restore(diagnostic, state['replay_evidence']['checkpoint'])
    after = diagnostic.call({'cmd': 'projection'})
    assert before['players'][0]['unlock_state'] == after['players'][0]['unlock_state']
    storage = diagnostic.call({'cmd': 'storage'})
    assert storage['regent3'] is False and storage['regent6'] is True
    assert storage['same_progress'] and storage['same_store'] and storage['disk_calls'] == 0


@pytest.mark.integration
def test_capability_requires_private_evidence_before_initialization(native):
    native.call({'cmd': 'start_run', 'character': 'Ironclad', 'seed': 'checkpoint-bad',
                 'replay_checkpoints': True}, error=True)
    assert native.process.wait(timeout=10) == 0


@pytest.mark.integration
@pytest.mark.parametrize('mode', ['room_failure', 'nested_save'])
def test_real_program_poison_exits_after_failed_entrance(checkpoint_harness, tmp_path, mode):
    engine, dll = checkpoint_harness
    obj = Native(engine, tmp_path / 'failed.log', harness=dll,
                 extra_env={'CHECKPOINT_TEST_WIRE_MODE': mode})
    try:
        state = obj.call({'cmd': 'start_run', 'character': 'Ironclad', 'seed': 'restart-save-roundtrip-1',
                          'replay_evidence': True, 'replay_checkpoints': True})
        state = obj.call({'cmd': 'action', 'action': 'choose_option', 'args': {'option_index': 1}})
        node = next(a for a in state['autospire']['legal_actions'] if a['tokens'][0] == 'select_map_node')
        result = obj.call(node['command'], error=True)
        assert 'checkpoint' not in result and 'autospire' not in result
        assert obj.process.wait(timeout=10) == 0
    finally:
        obj.close()


@pytest.mark.integration
def test_inherited_inactive_capture_scope_cannot_publish_a_save(diagnostic):
    state = entrance(diagnostic)
    result = diagnostic.call({'cmd': 'diag_late_save'})
    assert result['had_scope'] and result['inactive'] and result['generation_increased']
    diagnostic.call({'cmd': 'restore_replay_checkpoint', 'checkpoint_id': state['replay_evidence']['checkpoint']['id'],
                     'expected_epoch': 1}, error=True)


@pytest.mark.integration
def test_opening_card_selection_is_not_canceled_to_publish_checkpoint(diagnostic):
    state = diagnostic.call({'cmd': 'start_run', 'character': 'Ironclad', 'seed': 'restart-save-roundtrip-1',
                             'replay_evidence': True, 'replay_checkpoints': True})
    state = diagnostic.call({'cmd': 'action', 'action': 'choose_option', 'args': {'option_index': 1}})
    diagnostic.call({'cmd': 'diag_gambling'})
    state = diagnostic.call(next(a['command'] for a in state['autospire']['legal_actions'] if a['tokens'][0] == 'select_map_node'))
    assert state['decision'] == 'card_select' and state['replay_evidence']['checkpoint'] is None
    assert state['replay_evidence']['pending_selection_cause']['source_kind'] == 'RELIC.GAMBLING_CHIP'
    diagnostic.call({'cmd': 'restore_replay_checkpoint', 'checkpoint_id': 'not-published', 'expected_epoch': 1}, error=True)
    pending = diagnostic.call({'cmd': 'diag_pending'})
    assert pending['pending'] and pending['cause'] and pending['poisoned'] is False
    after = diagnostic.call({'cmd': 'action', 'action': 'select_cards', 'args': {'indices': ''}})
    assert after['decision'] == 'combat_play' and after['replay_evidence']['checkpoint'] is None
    assert after['replay_evidence']['selections'][-1] == []


@pytest.mark.integration
def test_real_unscoped_save_invalidates_checkpoint_without_new_capture(diagnostic):
    state = entrance(diagnostic)
    diagnostic.call({'cmd': 'diag_save'})
    diagnostic.call({'cmd': 'restore_replay_checkpoint', 'checkpoint_id': state['replay_evidence']['checkpoint']['id'],
                     'expected_epoch': 1}, error=True)


@pytest.mark.integration
def test_setup_failure_poisoned_after_teardown(diagnostic):
    state = entrance(diagnostic)
    result = diagnostic.call({'cmd': 'diag_restore', 'mode': 'setup_failure',
                              'id': state['replay_evidence']['checkpoint']['id']})
    assert result['rejected'] and result['poisoned']
    assert result['same_simulator'] is False and result['same_run'] is False


@pytest.mark.integration
def test_native_rng_odds_bags_match_restored_real_trajectory(diagnostic, tmp_path, checkpoint_harness):
    state = entrance(diagnostic)
    original = diagnostic.call({'cmd': 'projection'})
    state = restore(diagnostic, state['replay_evidence']['checkpoint'])
    restored = diagnostic.call({'cmd': 'projection'})
    keys = ['rng', 'odds', 'shared_relic_grab_bag']
    player_keys = ['rng', 'odds', 'relic_grab_bag', 'deck', 'relics', 'potions', 'extra_fields', 'unlock_state']
    assert all(original[k] == restored[k] for k in keys)
    assert all(original['players'][0].get(k) == restored['players'][0].get(k) for k in player_keys)
    engine, dll = checkpoint_harness
    second = Native(engine, tmp_path / 'fresh.log', harness=dll)
    try:
        before = entrance(second)
        saved = before['replay_evidence']['checkpoint']['saved_projection']
        # Snapshot buffers include exact native player odds/bags/unlocks, not only visible resources.
        assert all(saved['players'][0].get(k) == state['replay_evidence']['restored_checkpoint']['saved_projection']['players'][0].get(k)
                   for k in player_keys)
        for command in original_commands():
            a = diagnostic.call(command)
            b = second.call(command)
            assert public(a) == public(b)
            projection = diagnostic.call({'cmd': 'projection'})
            fresh = second.call({'cmd': 'projection'})
            assert all(projection[k] == fresh[k] for k in keys)
            assert all(projection['players'][0].get(k) == fresh['players'][0].get(k) for k in player_keys)
    finally:
        second.close()


@pytest.mark.integration
def test_enabled_capture_is_read_only_relative_to_capability_off(diagnostic, tmp_path, checkpoint_harness):
    engine, dll = checkpoint_harness
    other = Native(engine, tmp_path / 'off.log', harness=dll, extra_env={'CHECKPOINT_TEST_OFF': '1'})
    try:
        on, off = entrance(diagnostic), entrance(other, enabled=False)
        assert 'checkpoint_version' not in off['replay_evidence']
        assert public(on) == public(off)
        for command in original_commands():
            a, b = diagnostic.call(command), other.call(command)
            assert public(a) == public(b)
            sa, sb = diagnostic.call({'cmd': 'projection'}), other.call({'cmd': 'projection'})
            assert all(sa[k] == sb[k] for k in ('rng', 'odds', 'shared_relic_grab_bag'))
            assert sa['players'] == sb['players']
    finally:
        other.close()


HARNESS = r'''
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.Loader;
using System.Text.Json;
using HarmonyLib;
using Sts2Headless;
using MegaCrit.Sts2.Core.Commands;
using MegaCrit.Sts2.Core.Runs;
using MegaCrit.Sts2.Core.Saves;
using MegaCrit.Sts2.Core.Saves.Test;
using MegaCrit.Sts2.Core.Rewards;
using MegaCrit.Sts2.Core.Timeline.Epochs;
using MegaCrit.Sts2.Core.Rooms;
class Probe {
 static readonly BindingFlags Hidden=BindingFlags.NonPublic|BindingFlags.Instance;
 static int DiskCalls;
 static int DisabledReplayCalls;
 static int DiskGuards;
 static readonly List<string> UnavailableDiskGuards=new();
 static ExecutionContext? SavedScope;
 static bool SaveReentered;
 static void DenyDisk(){DiskCalls++;throw new InvalidOperationException("checkpoint test denied external persistence");}
 static void DenyFileOpen(Godot.FileAccess.ModeFlags __1){if(__1!=Godot.FileAccess.ModeFlags.Read)DenyDisk();}
 static void DenyDirectoryCreation(string __0){if(!Directory.Exists(__0))DenyDisk();}
 static void DenyReplayWrite(object __instance){
  if((bool)__instance.GetType().GetProperty("IsEnabled")!.GetValue(__instance)!)DenyDisk();
  else DisabledReplayCalls++;
 }
 static void Main(string[] args) {
  var engine=args[0];
  AssemblyLoadContext.Default.Resolving+=(ctx,name)=>{
   var path=Path.Combine(engine,"lib",name.Name+".dll");
   if(!File.Exists(path)) path=Path.Combine(engine,"src/Sts2Headless/bin/Debug/net9.0",name.Name+".dll");
   return File.Exists(path)?ctx.LoadFromAssemblyPath(path):null;
  };Run();
 }
 static void FailSetup(){throw new InvalidOperationException("intentional saved-setup failure");}
 static void FailRoom(AbstractRoom __0){if(__0 is CombatRoom)throw new InvalidOperationException("intentional room failure");}
 static void BeforeToSave(){
  var local=typeof(ReplayCheckpointSession).GetField("Capture",BindingFlags.NonPublic|BindingFlags.Static)!.GetValue(null)!;
  var frame=local.GetType().GetProperty("Value")!.GetValue(local);
  if(frame==null||!(bool)frame.GetType().GetField("Active",Hidden)!.GetValue(frame)!)return;
  SavedScope=ExecutionContext.Capture();
  if(Environment.GetEnvironmentVariable("CHECKPOINT_TEST_WIRE_MODE")=="nested_save"&&!SaveReentered){
   SaveReentered=true;SaveManager.Instance.SaveRun(null,false).GetAwaiter().GetResult();
  }
 }
 [MethodImpl(MethodImplOptions.NoInlining)] static void Run() {
  var guards=new Harmony("checkpoint.test.no-disk");
  var fileIo=typeof(SaveManager).Assembly.GetType("MegaCrit.Sts2.Core.Saves.GodotFileIo",throwOnError:true)!;
  foreach(var method in fileIo.GetMethods(BindingFlags.Public|BindingFlags.NonPublic|BindingFlags.Instance|BindingFlags.Static|BindingFlags.DeclaredOnly)
   .Where(m=>!m.IsAbstract&&!m.ContainsGenericParameters&&m.GetMethodBody()!=null&&
    new[]{"Write","Delete","Rename","SetLastModified"}.Any(n=>m.Name.StartsWith(n))))
   try{guards.Patch(method,prefix:new HarmonyMethod(typeof(Probe).GetMethod("DenyDisk",BindingFlags.NonPublic|BindingFlags.Static)));DiskGuards++;}
   catch(MissingMethodException ex){UnavailableDiskGuards.Add(method+": "+ex.Message);}
   catch(TypeLoadException ex){UnavailableDiskGuards.Add(method+": "+ex.Message);}
  guards.Patch(fileIo.GetMethod("CreateDirectory")!,prefix:new HarmonyMethod(typeof(Probe).GetMethod("DenyDirectoryCreation",BindingFlags.NonPublic|BindingFlags.Static)));DiskGuards++;
  foreach(var type in new[]{typeof(Godot.FileAccess),typeof(Godot.DirAccess)})
   foreach(var method in type.GetMethods(BindingFlags.Public|BindingFlags.NonPublic|BindingFlags.Instance|BindingFlags.Static|BindingFlags.DeclaredOnly)
    .Where(m=>!m.IsAbstract&&!m.ContainsGenericParameters&&m.GetMethodBody()!=null&&
     new[]{"Store","Make","Remove","Rename"}.Any(n=>m.Name.StartsWith(n))))
    {guards.Patch(method,prefix:new HarmonyMethod(typeof(Probe).GetMethod("DenyDisk",BindingFlags.NonPublic|BindingFlags.Static)));DiskGuards++;}
  guards.Patch(typeof(Godot.FileAccess).GetMethod("Open")!,prefix:new HarmonyMethod(typeof(Probe).GetMethod("DenyFileOpen",BindingFlags.NonPublic|BindingFlags.Static)));DiskGuards++;
  var writer=typeof(RunManager).GetProperty("CombatReplayWriter")!.PropertyType;
  guards.Patch(writer.GetMethod("WriteReplay")!,prefix:new HarmonyMethod(typeof(Probe).GetMethod("DenyReplayWrite",BindingFlags.NonPublic|BindingFlags.Static)));
  guards.Patch(typeof(RunManager).GetMethod("ToSave")!,prefix:new HarmonyMethod(typeof(Probe).GetMethod("BeforeToSave",BindingFlags.NonPublic|BindingFlags.Static)));
  var wire=Environment.GetEnvironmentVariable("CHECKPOINT_TEST_WIRE_MODE");
  if(wire!=null){
   if(wire=="room_failure") guards.Patch(typeof(RunManager).GetMethod("EnterRoomInternal",BindingFlags.NonPublic|BindingFlags.Instance)!,
    prefix:new HarmonyMethod(typeof(Probe).GetMethod("FailRoom",BindingFlags.NonPublic|BindingFlags.Static)));
   typeof(RunSimulator).Assembly.GetType("Sts2Headless.Program")!.GetMethod("Main",BindingFlags.NonPublic|BindingFlags.Static)!.Invoke(null,new object[]{Array.Empty<string>()});return;
  }
  var sim=new RunSimulator();ReplayCheckpointSession? session=Environment.GetEnvironmentVariable("CHECKPOINT_TEST_OFF")=="1"?null:new ReplayCheckpointSession(sim);
  SaveManager? initialManager=null;object? initialStore=null,initialProgress=null,initialProfile=null,initialPrefs=null;
  var dispatch=typeof(RunSimulator).Assembly.GetType("Sts2Headless.Program")!.GetMethod("HandleCommand",BindingFlags.NonPublic|BindingFlags.Static)!;
  Console.WriteLine("{\"type\":\"ready\"}");
  string? line;
  while((line=Console.ReadLine())!=null) {
   try {
    using var doc=JsonDocument.Parse(line);var cmd=doc.RootElement;var op=cmd.GetProperty("cmd").GetString();object? result;
    if(op=="projection") result=JsonSerializer.Deserialize<JsonElement>(SaveManager.ToJson(RunManager.Instance.ToSave(null)));
    else if(op=="storage") {
     var manager=SaveManager.Instance;var store=(MockGodotFileIo)typeof(SaveManager).GetField("_saveStore",Hidden)!.GetValue(manager)!;
     var profile=typeof(SaveManager).GetField("_profileSaveManager",Hidden)!.GetValue(manager)!;
     var stores=new[]{"_settingsSaveManager","_progressSaveManager","_runSaveManager","_runHistorySaveManager","_prefsSaveManager","_profileSaveManager"}
      .ToDictionary(n=>n,n=>{var sub=typeof(SaveManager).GetField(n,Hidden)!.GetValue(manager)!;return ReferenceEquals(sub.GetType().GetField("_saveStore",Hidden)!.GetValue(sub),store);});
     initialManager??=manager;initialStore??=store;initialProgress??=manager.Progress;initialProfile??=profile;initialPrefs??=manager.PrefsSave;
     var player=RunManager.Instance.DebugOnlyGetState().Players[0];
     result=new {same_manager=ReferenceEquals(manager,initialManager),same_store=ReferenceEquals(store,initialStore),same_progress=ReferenceEquals(manager.Progress,initialProgress),
      same_profile=ReferenceEquals(profile,initialProfile),same_prefs=ReferenceEquals(manager.PrefsSave,initialPrefs),profile_id=manager.CurrentProfileId,store_type=store.GetType().Name,
      should_save=RunManager.Instance.ShouldSave,disk_calls=DiskCalls,disk_guards=DiskGuards,unavailable_disk_guards=UnavailableDiskGuards,
      replay_enabled=RunManager.Instance.CombatReplayWriter.IsEnabled,
      disabled_replay_calls=DisabledReplayCalls,
      owned_submanager_stores=stores,
      write_count=store.Calls.Count(c=>c.Item1=="WriteFile"),write_paths=store.Calls.Where(c=>c.Item1=="WriteFile").Select(c=>c.Item2[0]).ToArray(),
      regent3=player.UnlockState.IsEpochRevealed<Regent3Epoch>(),regent6=player.UnlockState.IsEpochRevealed<Regent6Epoch>()};
    }
    else if(op=="diag_save") {SaveManager.Instance.SaveRun(null).GetAwaiter().GetResult();result=new{ok=true};}
    else if(op=="diag_gambling") {using var relics=JsonDocument.Parse("{\"relics\":[\"GAMBLING_CHIP\"]}");
     sim.SetPlayer(relics.RootElement.EnumerateObject().ToDictionary(p=>p.Name,p=>p.Value));result=new{ok=true};}
    else if(op=="diag_pending") {
     var selector=typeof(RunSimulator).GetField("_cardSelector",Hidden)!.GetValue(sim)!;
     result=new{pending=selector.GetType().GetProperty("PendingTask",Hidden)!.GetValue(selector)!=null,
      cause=typeof(RunSimulator).GetMethod("SnapshotReplayPendingSelection",BindingFlags.NonPublic|BindingFlags.Static)!.Invoke(null,new[]{selector})!=null,
      poisoned=session!.IsPoisoned};
    }
    else if(op=="diag_late_save") {
     var field=typeof(ReplayCheckpointSession).GetField("_generation",Hidden)!;var before=(long)field.GetValue(session)!;bool inactive=false;
     if(SavedScope!=null)ExecutionContext.Run(SavedScope.CreateCopy(),_=>{
      var local=typeof(ReplayCheckpointSession).GetField("Capture",BindingFlags.NonPublic|BindingFlags.Static)!.GetValue(null)!;
      var frame=local.GetType().GetProperty("Value")!.GetValue(local)!;inactive=!(bool)frame.GetType().GetField("Active",Hidden)!.GetValue(frame)!;
      SaveManager.Instance.SaveRun(null,false).GetAwaiter().GetResult();
     },null);
     result=new{had_scope=SavedScope!=null,inactive,generation_increased=(long)field.GetValue(session)!>before};
    }
    else if(op=="diag_restore") {
     var oldSim=sim;var oldRun=RunManager.Instance.DebugOnlyGetState();var mode=cmd.GetProperty("mode").GetString();Task? pending=null;
     if(mode=="pending") {pending=new TaskCompletionSource().Task;typeof(RunSimulator).GetField("_pendingOperation",Hidden)!.SetValue(sim,pending);}
     if(mode=="save_pending"||mode=="save_fault") typeof(SaveManager).GetProperty("CurrentRunSaveTask")!.SetValue(SaveManager.Instance,
      mode=="save_pending"?new TaskCompletionSource().Task:Task.FromException(new Exception("intentional save fault")));
     if(mode=="energy_pending") {
      var t=typeof(RunSimulator);var start=t.GetMethod("BeginReplayEnergySet",BindingFlags.NonPublic|BindingFlags.Static)!;
      var args=new object?[]{3m,oldRun.Players[0],null};start.Invoke(null,args);
     }
     if(mode=="foreign_reward") RewardsSet.testSelector=(r)=>Task.CompletedTask;
     if(mode=="foreign_bundle") typeof(RunSimulator).Assembly.GetType("Sts2Headless.RunSimulator+LocPatches")!.GetField("_bundleSimRef",BindingFlags.Static|BindingFlags.Public|BindingFlags.NonPublic)!.SetValue(null,new RunSimulator());
     if(mode=="extra_selector") typeof(CardSelectCmd).GetMethod("PushSelector")!.Invoke(null,typeof(CardSelectCmd).GetMethod("PushSelector")!.GetParameters().Select((p,i)=>i==0?typeof(RunSimulator).GetField("_cardSelector",Hidden)!.GetValue(sim):p.DefaultValue).ToArray());
     if(mode=="buffer") {var cp=typeof(ReplayCheckpointSession).GetField("_checkpoint",Hidden)!.GetValue(session)!;cp.GetType().GetProperty("Json")!.SetValue(cp,"{}");}
     if(mode=="setup_failure") new Harmony("checkpoint.test.failure").Patch(typeof(RunManager).GetMethod("SetUpSavedSingleplayer")!,prefix:new HarmonyMethod(typeof(Probe).GetMethod("FailSetup",BindingFlags.NonPublic|BindingFlags.Static)));
     bool rejected=false;try{session!.Restore(cmd.GetProperty("id").GetString()!,session.Epoch);}catch{rejected=true;}
     result=new{rejected,poisoned=session!.IsPoisoned,same_simulator=ReferenceEquals(oldSim,session.Simulator),same_run=ReferenceEquals(oldRun,RunManager.Instance.DebugOnlyGetState()),pending_preserved=pending!=null&&ReferenceEquals(pending,typeof(RunSimulator).GetField("_pendingOperation",Hidden)!.GetValue(oldSim))};
    }
    else if(op=="restore_replay_checkpoint") {sim=session!.Restore(cmd.GetProperty("checkpoint_id").GetString()!,cmd.GetProperty("expected_epoch").GetInt32());result=session.Decision();}
    else result=dispatch.Invoke(null,new object[]{sim,cmd});
    if(result is Dictionary<string,object?> d) {sim.AddAutoSpireObservation(d);session?.Decorate(d);}
    Console.WriteLine(JsonSerializer.Serialize(result));
   }catch(Exception ex){Console.WriteLine(JsonSerializer.Serialize(new{type="error",message=ex.ToString()}));}
  }
 }
}
'''
