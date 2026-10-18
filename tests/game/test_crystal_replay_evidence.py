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


@pytest.mark.parametrize('relic', [None, 'MOLTEN_EGG', 'TOXIC_EGG', 'FROZEN_EGG'])
def test_native_reward_preview_matches_execution_without_mutating_live_rng(relic):
    from autospire.replay_next.crystal import completed_items
    from autospire.replay_next.crystal_bitmap import search_bitmap

    def run(preview):
        with EngineClient(Path(os.environ['AUTOSPIRE_ENGINE']), allow_debug=True) as client:
            client.request(dict(cmd='start_run', character='Silent', seed='D291KMAQGXB3',
                                ascension=1, replay_evidence=True))
            client.request(dict(cmd='set_player', gold=1000))
            if relic:
                client.request(dict(cmd='autospire_debug_obtain_relic', relic=relic))
            frame = client.request(dict(cmd='enter_room', type='event', event='CRYSTAL_SPHERE'))
            choice = next(c for c in frame['autospire']['choices'] if c['kind'].endswith('.PAYMENT_PLAN'))
            frame = client.submit(('choose_option', choice['ref']),
                                  revision=ActionSpace.from_response(frame).revision)
            board = Board.read(frame)
            candidates = search_bitmap(board, {'CardReward': 1, 'Gold': 1}, Budget(), max_candidates=8)
            path = next(c.path for c in candidates.candidates
                        if all(board.items[i].kind != 'Curse' for i in c.completed))
            expected = None
            if preview:
                for _ in range(3):
                    response = client.request(dict(cmd='replay_crystal_rewards',
                        orders=[list(completed_items(board, path))]))
                    assert response['supported'] and response['rows'][0]['supported']
                    assert client.current is frame
                    cards = response['rows'][0]['cards']
                    assert expected is None or cards == expected
                    expected = cards
            for index in path:
                choice = next(c for c in frame['autospire']['choices'] if c['index'] == index)
                frame = client.submit(('choose_option', choice['ref']),
                                      revision=ActionSpace.from_response(frame).revision)
            actual = [offer['cards'] for offer in frame['replay_evidence']['reward_offers']]
            if preview:
                assert actual == expected
            return actual, frame['player']
    assert run(False) == run(True)


def test_wrong_crystal_reward_order_is_rejected_before_replaying_source(monkeypatch):
    import json

    from autospire.replay_next.compiler import compile_replay
    from autospire.replay_next.crystal import HybridCrystalSearch

    manifest = Path('.local/data/replay-regression-victories-v2/manifest.json')
    if not manifest.exists():
        pytest.skip('requires local frozen regression source')
    source = next(s for s in json.loads(manifest.read_text())['runs']
                  if s['run_hash'] == '4e53b3cc8d60a0b7')
    original = HybridCrystalSearch.candidate

    def wrong_then_good(self, rank, budget):
        if self.needs == {'CardReward:Rare': 1, 'CardReward:Uncommon': 1,
                          'Gold:10': 2, 'Potion:Rare': 1}:
            if rank == 0:
                return (107, 69, 151)  # Same five items; gold/card order gives the wrong offer.
            return original(self, rank - 1, budget)
        return original(self, rank, budget)

    monkeypatch.setattr(HybridCrystalSearch, 'candidate', wrong_then_good)
    result = compile_replay(source, Path(os.environ['AUTOSPIRE_ENGINE']), initialization='infer',
                            search_limit=64, reload_limit=40, cache_adjacent=True,
                            replay_evidence_profile='core_v1', verify=True)
    assert result['status'] == 'verified_complete'
    assert result['native_result'] == 'victory' and result['completed_combats'] == 20
    assert result['reload_attempts'] == 20 and result['search_backtracks'] == 0
    crystal = result['program']['metadata']['crystal_spheres'][0]
    assert crystal['preview_supported'] and crystal['preview_rejected'] == 1
    assert len(result['search_trace']) == 1
