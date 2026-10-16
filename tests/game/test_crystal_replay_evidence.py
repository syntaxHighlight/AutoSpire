"""Native private geometry and cloned potion RNG never enter player observations."""

import os
from pathlib import Path

import pytest

from autospire.game.actions import ActionSpace
from autospire.game.engine import EngineClient
from autospire.replay_next.budget import Budget
from autospire.replay_next.crystal import Board, CrystalSearch

pytestmark = [pytest.mark.integration,
              pytest.mark.skipif(not os.environ.get('AUTOSPIRE_ENGINE'), reason='native engine required')]


@pytest.mark.parametrize('private', [False, True])
def test_replay_geometry_is_private_and_preview_does_not_advance_live_rng(private):
    with EngineClient(Path(os.environ['AUTOSPIRE_ENGINE']), allow_debug=True) as client:
        client.request(dict(cmd='start_run', character='Defect', seed='D291KMAQGXB3',
                            ascension=1, replay_evidence=private))
        client.request(dict(cmd='set_player', gold=1000))
        state = client.request(dict(cmd='enter_room', type='event', event='CRYSTAL_SPHERE'))
        option = next(c for c in state['autospire']['choices']
                      if c['kind'].endswith('.UNCOVER_FUTURE'))
        state = client.submit(('choose_option', option['ref']),
                              revision=ActionSpace.from_response(state).revision)
        assert 'crystal_sphere' not in state['autospire']
        assert 'crystal_sphere' not in state['autospire']['state']
        for c in state['autospire']['choices']:
            if c['stats']['hidden'] == '1':
                assert not any(k.startswith('visible_') for k in c['stats'])
        if not private:
            assert 'replay_evidence' not in state
            return
        board = Board.read(state)
        data = state['replay_evidence']['crystal_sphere']
        preview = next(p for p in data['potion_previews'] if len(p['order']) == 1
                       and data['items'][p['order'][0]]['rarity'] == 'Rare')
        assert preview['models'] == ['POTION.GIGANTIFICATION_POTION']
        search = CrystalSearch(board, {'Potion:Rare': 1}, potion_previews=data['potion_previews'],
                               required_potions=tuple(preview['models']))
        path = search.candidate(0, Budget(seconds=30))
        for option in path:
            choice = next(c for c in state['autospire']['choices'] if c['index'] == option)
            assert choice['enabled']
            state = client.submit(('choose_option', choice['ref']),
                                  revision=ActionSpace.from_response(state).revision)
        assert state.get('minigame') != 'crystal_sphere'
        assert any(r['model_id'] == preview['models'][0] for r in state['autospire']['rewards'])
