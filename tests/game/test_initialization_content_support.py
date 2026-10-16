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
