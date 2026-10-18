"""Probe caching preserves native candidates and never caches source conclusions."""

from copy import deepcopy

import pytest


def test_probe_cache_reuses_overlapping_candidates_without_native_call(tmp_path):
    from autospire.replay_next.probe_cache import ProbeCache

    request = dict(cmd='replay_initialization_probe', character='Defect', seed='fixture',
                   ascension=1, first_act='OVERGROWTH', candidates=[[], ['DEFECT3_EPOCH']],
                   relic_targets=[])
    response = dict(type='replay_initialization_candidates', version=1, content_support={}, rows=[
        dict(locked_epochs=ids, before_rooms=10, after_rooms=20, relics=['ANCHOR'],
             relic_positions={}, acts=[dict(ancient='EVENT.NEOW', normal_encounters=['TOADPOLES'],
                                            elite_encounters=['GREMLIN'])])
        for ids in request['candidates']])
    cache = ProbeCache(tmp_path, {'engine': 'native-v1', 'environment': 'runtime-v1'})
    assert cache.request(request, lambda command: deepcopy(response)) == response

    def offline(command):
        raise AssertionError('cached candidates must not start a native probe')

    overlap = dict(request, candidates=[['DEFECT3_EPOCH']])
    expected = dict(response, rows=[response['rows'][1]])
    assert ProbeCache(tmp_path, cache.identity).request(overlap, offline) == expected


@pytest.mark.parametrize('change', ['seed', 'character', 'ascension', 'first_act',
                                     'relic_targets', 'candidates', 'engine', 'environment', 'corrupt'])
def test_probe_cache_recomputes_changed_dependencies_or_corruption(tmp_path, change):
    from autospire.replay_next.probe_cache import ProbeCache

    request = dict(cmd='replay_initialization_probe', character='Defect', seed='fixture',
                   ascension=1, first_act='OVERGROWTH', candidates=[[]], relic_targets=[])
    calls = []

    def native(command):
        calls.append(deepcopy(command))
        return dict(type='replay_initialization_candidates', version=1, content_support={}, rows=[
            dict(locked_epochs=ids, before_rooms=10, after_rooms=20, relics=[], relic_positions={},
                 acts=[dict(ancient='EVENT.NEOW', normal_encounters=[], elite_encounters=[])])
            for ids in command['candidates']])

    identity = dict(engine='v1', environment='runtime-v1')
    ProbeCache(tmp_path, identity).request(request, native)
    if change == 'corrupt':
        next(tmp_path.glob('*.json')).write_text('{')
    elif change in identity:
        identity[change] += '-changed'
    else:
        request[change] = dict(seed='other', character='Silent', ascension=2, first_act='UNDERDOCKS',
                               relic_targets=['ANCHOR'], candidates=[['DEFECT3_EPOCH']])[change]
    ProbeCache(tmp_path, identity).request(request, native)
    assert len(calls) == 2


@pytest.mark.integration
def test_cached_inference_does_not_launch_a_probe_process(tmp_path, monkeypatch):
    import gzip
    import json
    import os
    from pathlib import Path

    from autospire.replay_next.artifacts import identities
    from autospire.replay_next.initialization import infer_initialization
    from autospire.replay_next.probe_cache import ProbeCache

    configured = os.environ.get('AUTOSPIRE_ENGINE')
    root = Path(__file__).parents[2]
    identity = json.loads((root/'.scratch/replay-performance/evidence/baseline/identity.json').read_text())
    source = next(row for batch in identity['sources'].values() for row in batch['runs']
                  if row['run_hash'] == '54850ea03e29d405')
    if not configured or not Path(source['path']).exists():
        pytest.skip('requires native engine and frozen source')
    logs = [json.loads(line) for line in gzip.decompress(Path(source['path']).read_bytes()).splitlines()]
    start = dict(character=logs[0]['character'].title(), seed=logs[0]['seed'],
                 ascension=logs[0]['ascension'], first_act=next(e['name'] for e in logs if e['t']=='act'))
    engine = Path(configured)
    cache = ProbeCache(tmp_path, identities(engine))
    expected = infer_initialization(logs, start, engine, timeout=30, probe_cache=cache)

    def no_process(*args, **kwargs):
        raise AssertionError('warm inference must not launch an engine')

    monkeypatch.setattr('subprocess.Popen', no_process)
    assert infer_initialization(logs, start, engine, timeout=30, probe_cache=cache) == expected


def test_probe_cache_atomic_concurrent_writes_and_abandoned_temporary(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from autospire.replay_next.probe_cache import ProbeCache

    request = dict(cmd='replay_initialization_probe', character='Defect', seed='same',
                   ascension=1, first_act='OVERGROWTH', candidates=[[]], relic_targets=[])
    response = dict(type='replay_initialization_candidates', version=1, content_support={}, rows=[
        dict(locked_epochs=[], before_rooms=1, after_rooms=2, relics=[], relic_positions={},
             acts=[dict(ancient='EVENT.NEOW', normal_encounters=[], elite_encounters=[])])])
    (tmp_path/'.publish-abandoned.tmp').write_text('{')
    def write(_):
        return ProbeCache(tmp_path, {'engine': 'same'}).request(request, lambda _: deepcopy(response))
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(write, range(8))) == [response]*8
    def offline(_):
        raise AssertionError('valid completed entry must survive concurrent writers')
    assert ProbeCache(tmp_path, {'engine': 'same'}).request(request, offline) == response


def test_opening_probe_cache_cannot_reuse_pool_only_results(tmp_path):
    from autospire.game.wire import ProtocolError
    from autospire.replay_next.probe_cache import ProbeCache

    command = dict(cmd='replay_initialization_probe', character='Defect', seed='opening',
                   ascension=0, first_act='UNDERDOCKS', candidates=[[]], relic_targets=[])
    plain = dict(type='replay_initialization_candidates', version=1, rows=[dict(
        locked_epochs=[], before_rooms=1, after_rooms=2, relics=[], acts=[])])
    cache = ProbeCache(tmp_path, dict(engine='native'))
    cache.request(command, lambda _: plain)
    opening = dict(command, opening_choice='LARGE_CAPSULE')
    with pytest.raises(ProtocolError, match='invalid native probe'):
        cache.request(opening, lambda _: plain)
    actual = dict(plain, rows=[dict(plain['rows'][0], opening_relics=['LARGE_CAPSULE', 'A', 'B'])])
    assert cache.request(opening, lambda _: actual) == actual
    assert cache.request(opening, lambda _: pytest.fail('cache miss')) == actual
    assert cache.request(command, lambda _: pytest.fail('cache miss')) == plain
