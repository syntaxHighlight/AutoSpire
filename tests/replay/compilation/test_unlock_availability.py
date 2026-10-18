import gzip
import json
import os
from pathlib import Path

import pytest

from replay.compilation.initialization import infer_initialization
from tests.fixtures.replay_inputs import external_source


@pytest.mark.integration
@pytest.mark.parametrize('run_hash', ['02cbdd34b0f634b8', '043e098461a82074',
                                      '4012026e4734487f', '5d5bfa59757accb2'])
def test_neow_options_screen_character_availability(run_hash):
    engine = os.environ.get('AUTOSPIRE_ENGINE')
    if not engine:
        pytest.skip("requires the patched native engine")
    path = Path(external_source(run_hash)["path"])
    logs = [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
    header = logs[0]
    start = dict(character=header['character'].title(), seed=header['seed'],
                 ascension=header['ascension'], first_act=next(e['name'] for e in logs if e['t'] == 'act'))
    locked, evidence = infer_initialization(logs, start, Path(engine), timeout=30)
    assert locked is not None and 'DEFECT1_EPOCH' in locked
    assert evidence['neow_matches']
    assert evidence['neow_probe_count'] <= 5
    assert all('DEFECT1_EPOCH' in c for c in evidence['candidates'])
    assert not any(start['character'].upper() + '1_EPOCH' in c for c in evidence['candidates'])


def test_availability_enumerates_chain_suffixes_not_arbitrary_subsets():
    from replay.compilation.initialization import _availability

    candidates = _availability('Silent')
    assert len(candidates) == 4 and candidates[0] == []
    assert candidates[1] == [f'DEFECT{i}_EPOCH' for i in range(1, 8)]
    assert all('SILENT1_EPOCH' not in c for c in candidates)
    assert _availability('Defect') == [[]]


@pytest.mark.parametrize('barrier', ['resume', 'gap', 'header', 'outcome', 'remap'])
def test_neow_screen_does_not_use_a_later_offer(barrier):
    from replay.compilation.initialization import _neow_options

    offer = dict(t='decision', event_id='NEOW', act=1, floor=1, options=[
        dict(option_id=f'OPTION.{i}', option_index=i, selectable=True) for i in range(3)])
    assert _neow_options([dict(t='header'), offer])['options'] == ['OPTION.0', 'OPTION.1', 'OPTION.2']
    assert _neow_options([dict(t='header'), dict(t=barrier), offer]) is None
