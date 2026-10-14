"""Headless relic pickups use native reward generation, not TestMode fixtures."""

import os
from pathlib import Path

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(not os.environ.get('AUTOSPIRE_ENGINE'), reason='local engine not configured')]


def test_calling_bell_uses_seeded_relics_and_native_pickup_effects():
    offers = []
    for seed in ['native-bell-a', 'native-bell-b']:
        with EngineClient(Path(os.environ['AUTOSPIRE_ENGINE']), allow_debug=True) as client:
            client.request(dict(cmd='start_run', character='Necrobinder', seed=seed))
            state = client.request(dict(cmd='autospire_debug_obtain_relic', relic='CALLING_BELL'))
            assert state['decision'] == 'reward_screen'
            rewards = state['autospire']['rewards']
            assert len(rewards) == 3 and all(r['kind'] == 'relic' for r in rewards)
            models = [r['model_id'] for r in rewards]
            assert models != ['RELIC.ANCHOR', 'RELIC.GREMLIN_HORN', 'RELIC.MUMMIFIED_HAND']
            offers.append(models)
            assert any(c['kind'] == 'CARD.CURSE_OF_THE_BELL' and c['zone'] == 'deck'
                       for c in state['autospire']['cards'])
            for _ in range(3):
                space = ActionSpace.from_response(state)
                choice = next(c for c in space.commands if c[0] == 'take_reward')
                state = client.submit(choice, revision=space.revision)
            assert set(models) <= {r['kind'] for r in state['autospire']['relics']}
    assert offers[0] != offers[1]
