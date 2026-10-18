"""Canonical content-pool probes are isolated and do not change initialization draws."""
import os
from pathlib import Path

import pytest

from autospire.game.engine import EngineClient


@pytest.mark.integration
def test_native_content_support_matches_unlocks_without_advancing_initialization():
    engine = os.environ.get('AUTOSPIRE_ENGINE')
    if not engine:
        pytest.skip('requires pinned native engine')
    client = EngineClient(Path(engine), timeout=30, allow_debug=True)
    command = dict(cmd='replay_initialization_probe', character='Defect', seed='content-support',
                   ascension=0, first_act='OVERGROWTH', candidates=[[]], relic_targets=['GREMLIN_HORN'])
    try:
        first = client.request(command)
        support = first['content_support']
        card = {tuple(row['locked_epochs']): set(row['ids']) for row in support['card']}
        potion = {tuple(row['locked_epochs']): set(row['ids']) for row in support['potion']}
        assert len(card) == len(potion) == 8
        assert 'CONSUMING_SHADOW' in card[()] - card[('DEFECT2_EPOCH',)]
        assert 'POTION_OF_CAPACITY' in potion[()] - potion[('DEFECT4_EPOCH',)]
        assert first['rows'][0]['relic_positions']['GREMLIN_HORN'] >= 0
        client.request(dict(command, candidates=[['DEFECT2_EPOCH', 'DEFECT4_EPOCH']]))
        assert client.request(command) == first
    finally:
        client.close()


@pytest.mark.integration
def test_large_capsule_probe_matches_real_opening_and_retains_ambiguity():
    engine = os.environ.get('AUTOSPIRE_ENGINE')
    if not engine:
        pytest.skip('requires pinned native engine')
    matching = ['DEFECT3_EPOCH', 'DEFECT6_EPOCH', 'EVENT1_EPOCH', 'EVENT2_EPOCH',
                'EVENT3_EPOCH', 'RELIC3_EPOCH', 'RELIC4_EPOCH', 'RELIC5_EPOCH']
    command = dict(cmd='replay_initialization_probe', character='Defect', seed='JWU648F0J3G1',
                   ascension=0, first_act='UNDERDOCKS', relic_targets=[],
                   candidates=[['DEFECT3_EPOCH', 'RELIC1_EPOCH'], matching,
                               sorted(matching + ['DARV_EPOCH'])], opening_choice='LARGE_CAPSULE')
    with EngineClient(Path(engine), timeout=30, allow_debug=True) as client:
        response = client.request(command)
        grants = [row['opening_relics'] for row in response['rows']]
        assert grants == [['LARGE_CAPSULE', 'THE_COURIER', 'BELLOWS'],
                          ['LARGE_CAPSULE', 'PRAYER_WHEEL', 'ART_OF_WAR'],
                          ['LARGE_CAPSULE', 'PRAYER_WHEEL', 'ART_OF_WAR']]
        assert client.request(command) == response, 'probe must release each native lifetime'


@pytest.mark.integration
@pytest.mark.parametrize('opening', ['INITIAL_OPTIONS', 'LARGE_CAPSULE'])
def test_projected_opening_matches_full_probe_without_regenerating_base_evidence(opening: str) -> None:
    engine = os.environ.get('AUTOSPIRE_ENGINE')
    if not engine:
        pytest.skip('requires pinned native engine')
    command = dict(cmd='replay_initialization_probe', character='Defect', seed='JWU648F0J3G1',
                   ascension=0, first_act='UNDERDOCKS', relic_targets=[],
                   candidates=[[], ['DEFECT3_EPOCH']], opening_choice=opening)
    with EngineClient(Path(engine), timeout=30, allow_debug=True) as client:
        full = client.request(command)
        projected = client.request(dict(command, projection='opening_v1'))
        field = 'opening_options' if opening == 'INITIAL_OPTIONS' else 'opening_relics'
        assert projected == dict(type='replay_initialization_candidates', version=2,
            projection='opening_v1', rows=[{'locked_epochs': row['locked_epochs'], field: row[field]}
                                          for row in full['rows']])
        base_command = {key: value for key, value in command.items() if key != 'opening_choice'}
        base = client.request(dict(base_command, projection='base_v1'))
        legacy = client.request(base_command)
        assert base['version'] == 2 and base['projection'] == 'base_v1'
        assert base['rows'] == legacy['rows']
        assert base['content_support'] == legacy['content_support']
        assert client.request(command) == full, 'projected probes must leave native lifetimes clean'
