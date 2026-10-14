"""Completed ancient events own a native save distinct from their entrance."""

import os
from pathlib import Path

import pytest

from autospire.game.engine import EngineClient


@pytest.mark.integration
def test_completed_ancient_save_reloads_without_repeating_its_reward():
    engine = os.environ.get('AUTOSPIRE_ENGINE')
    if not engine:
        pytest.skip('requires local engine')
    with EngineClient(Path(engine), allow_replay_checkpoints=True,
                      allow_replay_reconstruction=True) as client:
        state = client.request(dict(cmd='start_run', character='Regent', seed='DLSNDS498ANG',
                                    ascension=6, first_act='OVERGROWTH', unlock_profile='all',
                                    replay_evidence=True, replay_checkpoints=True,
                                    replay_reconstruction=True))
        entrance = state['replay_evidence']['reconstruction_checkpoint']
        state = client.request(dict(cmd='action', action='choose_option', args=dict(option_index=0)))
        completed = state['replay_evidence']['reconstruction_checkpoint']
        assert completed['stage'] == 'pre_finished_event'
        assert completed['id'] != entrance['id']
        relics = [r['kind'] for r in state['autospire']['relics']]
        assert relics.count('RELIC.FISHING_ROD') == 1
        for _ in range(2):
            state = client.reload_reconstruction_checkpoint(
                completed['id'], expected_epoch=state['replay_evidence']['checkpoint_epoch'])
            assert state['decision'] == 'map_select'
            assert [r['kind'] for r in state['autospire']['relics']] == relics
            assert state['replay_evidence']['restored_reconstruction_checkpoint']['stage'] == 'pre_finished_event'
        command = next(a['command'] for a in state['autospire']['legal_actions']
                       if a['command']['action'] == 'select_map_node')
        state = client.request(command)
        assert state['context']['floor'] == 2
