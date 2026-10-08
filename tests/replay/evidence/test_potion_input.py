"""Shared potion evidence keeps kind-specific adapters on the same input rules."""

from collections import Counter
from copy import deepcopy

import pytest

import autospire.replay.execution.artifacts as execution_artifacts
from autospire.replay.evidence.potion_input import resolve_potion_input
from autospire.replay.evidence.potion_selection import (
    validate_legacy_potion_prompt,
    validate_legacy_potion_selection,
)
from autospire.replay.evidence.power_potion import validate_legacy_power_potion
from tests.replay.evidence.test_power_potion import plan as power_plan
from tests.replay.evidence.test_power_potion import power_fixture
from tests.replay.evidence.test_v6_potion_selection import fixture
from tests.replay.evidence.test_v6_potion_selection import plan as selection_plan


@pytest.mark.parametrize('kind', ['REGEN_POTION', 'RADIANT_TINCTURE', 'LIQUID_BRONZE'])
def test_other_buff_potions_share_inventory_compaction_without_losing_other_instances(kind):
    before, after, room, logs = power_fixture(kind)
    other = {'ref': 'other', 'kind': 'POTION.ENERGY_POTION', 'index': 1,
             'target_type': 'AnyPlayer'}
    before['autospire']['potions'].append(other)
    after['autospire']['potions'] = [{**other, 'index': 0}]
    original = deepcopy((before, after))
    validate_legacy_power_potion(power_plan(before, room, logs), before, after)
    assert (before, after) == original


@pytest.mark.parametrize('adapter', ['power', 'selection'])
@pytest.mark.parametrize('fault', ['ref_alias', 'slot_alias', 'bool_slot'])
def test_each_adapter_rejects_inventory_aliases_before_actual_input(adapter, fault):
    if adapter == 'power':
        before, _, room, logs = power_fixture()
        planner = power_plan
    else:
        before, _, _, room, logs = fixture()
        planner = selection_plan
    other = {'ref': 'other', 'kind': 'POTION.ENERGY_POTION', 'index': 1,
             'target_type': 'AnyPlayer'}
    if fault == 'ref_alias':
        other['ref'] = before['autospire']['potions'][0]['ref']
    elif fault == 'slot_alias':
        other['index'] = before['autospire']['potions'][0]['index']
    else:
        before['autospire']['potions'][0]['index'] = False
    before['autospire']['potions'].append(other)
    with pytest.raises(ValueError, match='inventory identity'):
        planner(before, room, logs)


@pytest.mark.parametrize('stage', ['prompt', 'completion'])
@pytest.mark.parametrize('key', ['energy_player_ref', 'creature_combat_ref', 'energy_history_version'])
def test_selection_cannot_change_native_epoch_or_capability_without_list_history_change(stage, key):
    before, prompt, after, room, logs = fixture()
    for state in (before, prompt, after):
        state['replay_evidence'][key] = 1 if key.endswith('version') else 'old-epoch'
    proof = selection_plan(before, room, logs)
    target = prompt if stage == 'prompt' else after
    target['replay_evidence'][key] = True if key.endswith('version') else 'new-epoch'
    with pytest.raises(ValueError, match='unrelated native history'):
        if stage == 'prompt':
            validate_legacy_potion_prompt(proof, before, prompt)
        else:
            validate_legacy_potion_selection(proof, before, after, selected_ref='generated')


def test_targeted_input_binds_the_same_enemy_instance_and_index_as_legal_command():
    before, _, _, _, _ = fixture('FIRE_POTION')
    enemy = before['autospire']['enemies'][0]
    before['autospire']['legal_actions'] = [{'tokens': ['use_potion', 'potion', enemy['ref']],
        'command': {'cmd': 'action', 'action': 'use_potion',
                    'args': {'potion_index': 0, 'target_index': enemy['index']}}}]
    proof = resolve_potion_input(before, kind='POTION.FIRE_POTION',
        expected_potions=Counter(FIRE_POTION=1), label='test potion', target_ref=enemy['ref'])
    assert proof.command == ('use_potion', 'potion', enemy['ref'])
    before['autospire']['legal_actions'][0]['command']['args']['target_index'] += 1
    with pytest.raises(ValueError, match='command mismatch'):
        resolve_potion_input(before, kind='POTION.FIRE_POTION',
            expected_potions=Counter(FIRE_POTION=1), label='test potion', target_ref=enemy['ref'])


@pytest.mark.parametrize('adapter_name', [
    'potion_selection_adapter', 'potion_use_adapter', 'power_potion_adapter', 'effect_potion_adapter',
])
def test_cache_fingerprint_tracks_shared_input_and_adapter_code(tmp_path, monkeypatch, adapter_name):

    adapter = getattr(execution_artifacts, adapter_name)
    adapter_path = tmp_path / 'adapter.py'
    helper_path = tmp_path / 'helper.py'
    adapter_path.write_text('old adapter')
    helper_path.write_text('old helper')
    monkeypatch.setattr(adapter, '__file__', str(adapter_path))
    monkeypatch.setattr(execution_artifacts.potion_input_adapter, '__file__', str(helper_path))
    old = execution_artifacts.potion_adapter_fingerprint(adapter)
    helper_path.write_text('new helper')
    new = execution_artifacts.potion_adapter_fingerprint(adapter)
    assert old != new
    adapter_path.write_text('new adapter')
    assert execution_artifacts.potion_adapter_fingerprint(adapter) not in {old, new}


@pytest.mark.parametrize('adapter_name', [
    'potion_selection_adapter', 'potion_use_adapter', 'power_potion_adapter', 'effect_potion_adapter',
])
def test_reuse_reconverts_when_only_shared_potion_input_code_changes(tmp_path, monkeypatch, adapter_name):
    from tests.replay.evidence.test_creature_integration import (
        test_creature_helper_fingerprint_invalidates_reuse,
    )

    test_creature_helper_fingerprint_invalidates_reuse(
        tmp_path, monkeypatch, 'shared_helper_changed', adapter_name)
