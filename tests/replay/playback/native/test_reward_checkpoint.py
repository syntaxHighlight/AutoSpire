"""Own pre-finished saves restore through native reward generation, never source state."""
import json
import os
from copy import deepcopy
from pathlib import Path

import pytest

from tests.replay.playback.native.test_checkpoint import Native, original_commands, public


class RewardNative(Native):
    def close(self):
        if self.log.closed:
            return
        if self.process.stdin and not self.process.stdin.closed:
            self.process.stdin.close()
        # EOF discards the process without resolving/cancelling any test-only pending work.
        self.process.wait(timeout=10)
        Path(self.log.name).with_suffix('.exit.json').write_text(json.dumps({
            'native_pid': self.process.pid, 'actual_exit': self.process.returncode}))
        self.log.close()


@pytest.fixture
def reward_native(tmp_path):
    path = os.environ.get('AUTOSPIRE_ENGINE')
    if not path:
        pytest.skip('requires isolated reward checkpoint engine')
    native = RewardNative(Path(path).resolve(), tmp_path / 'native.log')
    try:
        yield native
    finally:
        if native.process.poll() is None:
            native.call({'cmd': 'quit'})
        native.close()


def start(native, *, reward=True, checkpoints=True, profile=None):
    state = native.call({'cmd': 'start_run', 'character': 'Ironclad',
        'seed': 'restart-save-roundtrip-1', 'replay_evidence': True,
        **({'unlock_profile': profile} if profile else {}),
        **({'replay_checkpoints': True} if checkpoints else {}),
        **({'replay_reward_checkpoints': True} if reward else {})})
    state = native.call({'cmd': 'action', 'action': 'choose_option', 'args': {'option_index': 1}})
    node = next(a['command'] for a in state['autospire']['legal_actions'] if a['tokens'][0] == 'select_map_node')
    return native.call(node)


def finish(native, **kwargs):
    state = start(native, **kwargs)
    for command in original_commands()[:14]:
        state = native.call(command)
        if state['decision'] == 'reward_screen':
            break
    if kwargs.get('profile'):
        for _ in range(120):
            if state['decision'] != 'combat_play':
                break
            inputs = state['autospire']['legal_actions']
            command = next((a['command'] for a in inputs if a['tokens'][0] == 'play_card'),
                           next(a['command'] for a in inputs if a['tokens'][0] == 'end_turn'))
            state = native.call(command)
    assert state['decision'] == 'reward_screen', state
    return state


def restore(native, descriptor, *, error=False):
    return native.call({'cmd': 'restore_replay_checkpoint', 'checkpoint_id': descriptor['id'],
        'expected_epoch': descriptor['epoch']}, error=error)


def reward_projection(state):
    return [{k: v for k, v in row.items() if k != 'ref'} for row in state['autospire']['rewards']]


def legal(state, token):
    return next(a['command'] for a in state['autospire']['legal_actions'] if a['tokens'][0] == token)


@pytest.mark.integration
def test_finished_save_restores_ordinary_reward_generation(reward_native, tmp_path):
    before = finish(reward_native)
    descriptor = deepcopy(before['replay_evidence']['checkpoint'])
    (tmp_path / 'before.json').write_text(json.dumps(before))
    assert descriptor['stage'] == 'pre_finished_combat'
    assert descriptor['original_save_completed'] is descriptor['original_ending_completed'] is True
    assert descriptor['saved_projection']['pre_finished_room']['is_pre_finished'] is True
    assert descriptor['saved_projection']['players'][0]['gold'] == before['player']['gold']
    assert before['replay_evidence']['reward_checkpoint_ready'] is None
    after = restore(reward_native, descriptor)
    (tmp_path / 'after.json').write_text(json.dumps(after))
    assert after['decision'] == 'reward_screen'
    assert after['replay_evidence']['checkpoint_epoch'] == 2
    assert after['replay_evidence']['checkpoint'] is None
    receipt = after['replay_evidence']['restored_checkpoint']
    assert receipt['stage'] == 'pre_finished_combat'
    assert receipt['saved_projection'] == descriptor['saved_projection']
    ready = after['replay_evidence']['reward_checkpoint_ready']
    assert ready['stage'] == 'owned_reward_input_wait' and ready['ready'] is True
    assert ready['offer_input_wait_completed'] is False
    assert ready['original_offer_completed'] is False and ready['original_offer_ref']
    assert before['player'] == after['player']
    assert reward_projection(before) == reward_projection(after)
    assert before['replay_evidence']['played_cards']
    assert after['replay_evidence']['played_cards'] == []
    # The consumed opaque checkpoint is not reusable; an active Offer is not cancelled.
    restore(reward_native, descriptor, error=True)
    assert reward_native.call(legal(after, 'leave_rewards'))['decision'] == 'map_select'


@pytest.mark.integration
@pytest.mark.parametrize('value', [True, 1, 'true', None])
def test_invalid_reward_optin_is_rejected_before_run_initialization(reward_native, value):
    reward_native.call({'cmd': 'start_run', 'replay_reward_checkpoints': value}, error=True)
    # Failed validation did not construct a store/session or initialize ModelDb.
    assert start(reward_native)['decision'] == 'combat_play'


@pytest.mark.integration
def test_reward_flag_cannot_be_changed_on_running_state(reward_native):
    state = start(reward_native)
    reward_native.call({'cmd': 'get_map', 'replay_reward_checkpoints': True}, error=True)
    after = restore(reward_native, state['replay_evidence']['checkpoint'])
    assert public(after) == public(state)


@pytest.mark.integration
def test_capability_off_retains_pre_room_completed_combat_rejection(reward_native):
    state = start(reward_native, reward=False)
    old = state['replay_evidence']['checkpoint']
    assert state['replay_evidence']['checkpoint_version'] == 1
    for command in original_commands():
        state = reward_native.call(command)
    assert state['decision'] == 'reward_screen'
    assert state['replay_evidence']['checkpoint'] is None
    restore(reward_native, old, error=True)
    assert reward_native.call(legal(state, 'leave_rewards'))['decision'] == 'map_select'


@pytest.mark.integration
def test_claimed_gold_rolls_back_to_own_save_before_reward_regeneration(reward_native):
    state = finish(reward_native)
    checkpoint = deepcopy(state['replay_evidence']['checkpoint'])
    gold = next(r for r in state['autospire']['rewards'] if r['kind'] == 'gold')
    command = next(a['command'] for a in state['autospire']['legal_actions']
                   if a['tokens'] == ['take_reward', gold['ref']])
    taken = reward_native.call(command)
    assert taken['player']['gold'] == state['player']['gold'] + gold['amount']
    assert taken['replay_evidence']['checkpoint']['id'] == checkpoint['id']
    restored = restore(reward_native, checkpoint)
    assert restored['player'] == state['player']
    assert reward_projection(restored) == reward_projection(state)
    assert next(r for r in restored['autospire']['rewards'] if r['kind'] == 'gold')['amount'] == gold['amount']


@pytest.mark.integration
def test_live_card_reward_selection_is_rejected_without_teardown(reward_native):
    state = finish(reward_native)
    checkpoint = state['replay_evidence']['checkpoint']
    card = next(r for r in state['autospire']['rewards'] if r['kind'] == 'card')
    command = next(a['command'] for a in state['autospire']['legal_actions']
                   if a['tokens'] == ['take_reward', card['ref']])
    selection = reward_native.call(command)
    assert selection['decision'] == 'card_reward'
    restore(reward_native, checkpoint, error=True)
    # The original native selection remains usable, and only actual card selection completes it.
    selected = reward_native.call(legal(selection, 'select_card_reward'))
    assert selected['decision'] == 'reward_screen'


@pytest.fixture(scope='module')
def reward_harness(tmp_path_factory):
    import subprocess

    from tests.replay.playback.native.test_checkpoint import HARNESS

    if not os.environ.get('AUTOSPIRE_ENGINE'):
        pytest.skip('requires isolated reward checkpoint engine')
    engine = Path(os.environ['AUTOSPIRE_ENGINE']).resolve()
    directory = tmp_path_factory.mktemp('reward-checkpoint-harness')
    binary = engine / 'src/Sts2Headless/bin/Debug/net9.0'
    refs = {'Sts2Headless': binary / 'Sts2Headless.dll', 'GodotSharp': binary / 'GodotSharp.dll',
            'sts2': engine / 'lib/sts2.dll', '0Harmony': engine / 'lib/0Harmony.dll'}
    (directory / 'probe.csproj').write_text('<Project Sdk="Microsoft.NET.Sdk"><PropertyGroup>'
        '<OutputType>Exe</OutputType><TargetFramework>net9.0</TargetFramework>'
        '<ImplicitUsings>enable</ImplicitUsings><Nullable>enable</Nullable></PropertyGroup><ItemGroup>'
        + ''.join(f'<Reference Include="{name}"><HintPath>{path}</HintPath></Reference>'
                  for name, path in refs.items()) + '</ItemGroup></Project>')
    source = HARNESS.replace('new ReplayCheckpointSession(sim);',
        'new ReplayCheckpointSession(sim,Environment.GetEnvironmentVariable("REWARD_CHECKPOINT_OFF")!="1");')
    # Test-only mutations distinguish view identity from equal content. The production API has none.
    source = source.replace('if(mode=="pending")', '''if(mode=="view_alias") {
      var field=typeof(RunSimulator).GetField("_pendingRewards",Hidden)!;
      field.SetValue(sim,new List<Reward>((List<Reward>)field.GetValue(sim)!));
     }
     if(mode=="pending")''')
    source = source.replace('else if(op=="diag_save")', '''else if(op=="diag_fail_store") {
      var method=typeof(MegaCrit.Sts2.Core.Saves.Managers.RunSaveManager).GetMethod("SaveRun",new[]{typeof(AbstractRoom)})!;
      new Harmony("reward.checkpoint.store.failure").Patch(method,prefix:new HarmonyMethod(typeof(Probe).GetMethod("FailStore",BindingFlags.NonPublic|BindingFlags.Static)!));
      result=new {ok=true};
    }
    else if(op=="diag_save")''')
    source = source.replace('static void FailSetup()', '''static bool FailStore(AbstractRoom? __0,ref Task __result) {
     if(__0 is not CombatRoom room||!room.IsPreFinished)return true;
     __result=Task.FromException(new InvalidOperationException("intentional underlying run save fault"));return false;
    }
 static void FailSetup()''')
    source = source.replace('if(wire!=null){', 'if(wire!=null){'+
        'if(wire=="finished_store_failure") guards.Patch(typeof(MegaCrit.Sts2.Core.Saves.Managers.RunSaveManager).GetMethod("SaveRun",new[]{typeof(AbstractRoom)})!,prefix:new HarmonyMethod(typeof(Probe).GetMethod("FailStore",BindingFlags.NonPublic|BindingFlags.Static)!));')
    (directory / 'Program.cs').write_text(source)
    result = subprocess.run(['dotnet', 'build', str(directory / 'probe.csproj'), '--nologo', '-v:q'],
                            cwd=engine, capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    return engine, directory / 'bin/Debug/net9.0/probe.dll'


@pytest.fixture
def diagnostic(reward_harness, tmp_path):
    engine, harness = reward_harness
    obj = RewardNative(engine, tmp_path / 'harness.log', harness=harness)
    try:
        yield obj
    finally:
        obj.close()


@pytest.mark.integration
@pytest.mark.parametrize('mode', ['pending', 'save_pending', 'save_fault', 'energy_pending',
                                 'foreign_reward', 'foreign_bundle', 'extra_selector', 'buffer', 'view_alias'])
def test_reward_restore_preflight_rejects_before_teardown(diagnostic, mode):
    state = finish(diagnostic)
    result = diagnostic.call({'cmd': 'diag_restore', 'mode': mode,
                              'id': state['replay_evidence']['checkpoint']['id']})
    assert result['rejected'] and not result['poisoned']
    assert result['same_simulator'] and result['same_run']
    if mode == 'pending':
        assert result['pending_preserved']


@pytest.mark.integration
def test_reward_restore_keeps_owned_memory_profile_and_uses_no_external_writes(diagnostic):
    state = finish(diagnostic, profile='ironclad3_locked')
    original = diagnostic.call({'cmd': 'storage'})
    before_projection = diagnostic.call({'cmd': 'projection'})
    restored = restore(diagnostic, state['replay_evidence']['checkpoint'])
    storage = diagnostic.call({'cmd': 'storage'})
    projection = diagnostic.call({'cmd': 'projection'})
    assert projection['players'][0]['unlock_state'] == before_projection['players'][0]['unlock_state']
    assert 'IRONCLAD3_EPOCH' not in projection['players'][0]['unlock_state']['unlocked_epochs']
    assert all(storage[k] for k in ('same_manager', 'same_store', 'same_progress', 'same_profile', 'same_prefs'))
    assert storage['profile_id'] == original['profile_id'] and storage['should_save'] is True
    assert all(storage['owned_submanager_stores'].values()) and storage['store_type'] == 'MockGodotFileIo'
    assert storage['disk_calls'] == 0 and storage['disk_guards'] > 0 and not storage['replay_enabled']
    assert restored['player'] == state['player']
    # Source projections are never used to produce these actual native RNG/bag states.
    for key in ('rng', 'odds', 'shared_relic_grab_bag'):
        assert projection[key] == before_projection[key]
    for key in ('rng', 'odds', 'relic_grab_bag', 'deck', 'relics', 'potions', 'extra_fields'):
        assert projection['players'][0].get(key) == before_projection['players'][0].get(key)
    map_state = diagnostic.call(legal(restored, 'leave_rewards'))
    next_room = diagnostic.call(legal(map_state, 'select_map_node'))
    assert next_room['decision'] == 'combat_play'
    final_storage = diagnostic.call({'cmd': 'storage'})
    assert final_storage['disk_calls'] == 0 and final_storage['write_count'] >= storage['write_count']


@pytest.mark.integration
def test_reward_underlying_save_fault_cannot_be_hidden_by_completed_outer_task(diagnostic):
    state = start(diagnostic)
    diagnostic.call({'cmd': 'diag_fail_store'})
    for index, command in enumerate(original_commands()):
        state = diagnostic.call(command, error=index == 13)
        if state['type'] == 'error':
            assert 'save/ending task failed' in state['message']
            break
    else:
        pytest.fail('native save failure published a checkpoint')


@pytest.mark.integration
def test_unscoped_later_save_invalidates_finished_candidate(diagnostic):
    state = finish(diagnostic)
    checkpoint = state['replay_evidence']['checkpoint']
    diagnostic.call({'cmd': 'diag_save'})
    restore(diagnostic, checkpoint, error=True)


@pytest.mark.integration
def test_reward_loading_failure_poisons_replacement_after_teardown(diagnostic):
    state = finish(diagnostic)
    result = diagnostic.call({'cmd': 'diag_restore', 'mode': 'setup_failure',
                              'id': state['replay_evidence']['checkpoint']['id']})
    assert result['rejected'] and result['poisoned']
    assert not result['same_simulator'] and not result['same_run']


@pytest.mark.integration
def test_reward_capture_optin_is_read_only_whole_trajectory(diagnostic, reward_harness, tmp_path):
    engine, harness = reward_harness
    # Sequential native processes: this author owns at most one game worker.
    observed = [start(diagnostic)]
    projections = [diagnostic.call({'cmd': 'projection'})]
    for command in original_commands():
        observed.append(diagnostic.call(command))
        projections.append(diagnostic.call({'cmd': 'projection'}))
    diagnostic.close()
    control = RewardNative(engine, tmp_path / 'off.log', harness=harness,
                     extra_env={'REWARD_CHECKPOINT_OFF': '1'})
    try:
        controls = [start(control, reward=False)]
        saves = [control.call({'cmd': 'projection'})]
        for command in original_commands():
            controls.append(control.call(command))
            saves.append(control.call({'cmd': 'projection'}))
        assert [public(s) for s in controls] == [public(s) for s in observed]
        def differences(a, b, path=()):
            if type(a) is not type(b):
                return [{'path': path, 'before': a, 'after': b}]
            if isinstance(a, dict):
                assert set(a) == set(b)
                return [d for key in a for d in differences(a[key], b[key], path + (key,))]
            if isinstance(a, list):
                assert len(a) == len(b)
                return [d for i, (x, y) in enumerate(zip(a, b)) for d in differences(x, y, path + (i,))]
            return [] if a == b else [{'path': path, 'before': a, 'after': b}]
        diff = differences(saves, projections)
        (tmp_path / 'full-save-differences.json').write_text(json.dumps(diff, indent=2))
        assert all(len(d['path']) == 2 and d['path'][1] in {'start_time', 'save_time', 'run_time'}
                   and type(d['before']) is type(d['after']) is int for d in diff), diff
    finally:
        control.close()


@pytest.mark.integration
def test_reward_unknown_startup_field_is_rejected_before_store_construction(reward_native):
    reward_native.call({'cmd': 'start_run', 'replay_evidence': True, 'replay_checkpoints': True,
                        'replay_reward_checkpoints': True, 'state_override': {}}, error=True)
    assert start(reward_native)['decision'] == 'combat_play'


@pytest.mark.integration
def test_real_program_underlying_finished_save_fault_poison_exits(reward_harness, tmp_path):
    engine, harness = reward_harness
    native = RewardNative(engine, tmp_path / 'wire-fault.log', harness=harness,
                          extra_env={'CHECKPOINT_TEST_WIRE_MODE': 'finished_store_failure'})
    try:
        start(native)
        for index, command in enumerate(original_commands()[:14]):
            state = native.call(command, error=index == 13)
        assert state['type'] == 'error' and 'save/ending task failed' in state['message']
        assert 'autospire' not in state and 'replay_evidence' not in state
        assert native.process.wait(timeout=10) == 0
    finally:
        native.close()


@pytest.mark.integration
def test_restored_native_card_reward_keeps_real_selection_and_frozen_ready_snapshot(reward_native):
    before = finish(reward_native)
    restored = restore(reward_native, before['replay_evidence']['checkpoint'])
    ready_save = deepcopy(restored['replay_evidence']['restored_checkpoint']['reward_ready_projection'])
    card = next(r for r in restored['autospire']['rewards'] if r['kind'] == 'card')
    command = next(a['command'] for a in restored['autospire']['legal_actions']
                   if a['tokens'] == ['take_reward', card['ref']])
    selection = reward_native.call(command)
    assert selection['decision'] == 'card_reward'
    selected = reward_native.call(legal(selection, 'select_card_reward'))
    assert selected['player']['deck_size'] == before['player']['deck_size'] + 1
    assert selected['replay_evidence']['restored_checkpoint']['reward_ready_projection'] == ready_save
    assert selected['replay_evidence']['restored_checkpoint']['saved_projection']['players'][0]['deck'] == \
        before['replay_evidence']['checkpoint']['saved_projection']['players'][0]['deck']
