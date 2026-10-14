"""Rewardless event fights must not consume the next combat's reward RNG."""

import os
from pathlib import Path

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(not os.environ.get('AUTOSPIRE_ENGINE'), reason='local engine not configured')]


@pytest.mark.parametrize('defeat_dummy', [False, True])
def test_dummy_end_does_not_generate_rewards_or_advance_reward_hooks(defeat_dummy):
    with EngineClient(Path(os.environ['AUTOSPIRE_ENGINE']), allow_debug=True) as client:
        client.request(dict(cmd='start_run', character='Ironclad', seed='rewardless-combat',
                            replay_evidence=True))
        client.request(dict(cmd='autospire_debug_obtain_relic', relic='LASTING_CANDY'))
        client.request(dict(cmd='set_player', hp=1000, max_hp=1000))
        client.request(dict(cmd='enter_room', type='event', event='BATTLEWORN_DUMMY'))
        state = client.request(dict(cmd='action', action='choose_option', args=dict(option_index=1)))
        reward_rng = state['replay_evidence']['opening_rng']['rng_state']['player_rewards']
        for _ in range(20):
            if state['decision'] != 'combat_play':
                break
            if defeat_dummy:
                state = client.request(dict(cmd='set_player', potions=['FIRE_POTION'] * 3))
                space = ActionSpace.from_response(state)
                state = client.submit(next(c for c in space.commands if c[0] == 'use_potion'),
                                      revision=space.revision)
            else:
                state = client.request(dict(cmd='action', action='end_turn', args={}))
        assert state['decision'] == 'map_select'
        assert not state['autospire'].get('rewards')
        candy = next(r for r in state['autospire']['relics'] if r['kind'] == 'RELIC.LASTING_CANDY')
        assert candy['counter'] == 0
        state = client.request(dict(cmd='enter_room', type='combat', encounter='SHRINKER_BEETLE_WEAK'))
        assert state['replay_evidence']['opening_rng']['rng_state']['player_rewards'] == reward_rng
