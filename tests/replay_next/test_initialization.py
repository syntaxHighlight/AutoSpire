"""Source initialization is selected before IR construction and frozen for playback."""
import gzip
import hashlib
import json
import os
from pathlib import Path

import pytest

from autospire.replay_next.compiler import compile_replay
from autospire.replay_next.verification import verify_program

ROOT = Path(__file__).parents[2]


@pytest.mark.integration
def test_source_evidence_selects_concrete_start_and_independent_replay(tmp_path):
    engine = os.environ.get('AUTOSPIRE_ENGINE')
    path = ROOT / '.local/data/replays-v7/raw/114f6253c1d592cf.jsonl.gz'
    if not engine or not path.exists():
        pytest.skip('requires pinned v7 source and real engine')
    data = gzip.decompress(path.read_bytes())
    source = dict(run_hash='114f6253c1d592cf', path=str(path),
                  sha256=hashlib.sha256(data).hexdigest(), build_id='v0.111.0')
    result = compile_replay(source, Path(engine), initialization='infer', time_budget=180)
    start = result['program']['start']
    assert 'DEFECT6_EPOCH' in start['replay_locked_epochs']
    assert 'DEFECT3_EPOCH' not in start['replay_locked_epochs']
    assert result['completed_combats'] > 0
    assert result['program']['metadata']['initialization']['origin'] == 'inferred'
    assert verify_program(result['program'], Path(engine))['digest'] == result['digest']


@pytest.mark.integration
def test_inference_is_bounded_preserves_ambiguity_and_uses_actual_ascension():
    from autospire.replay_next.initialization import infer_initialization

    engine = os.environ.get('AUTOSPIRE_ENGINE')
    path = ROOT / '.local/data/replays-v7/raw/dfc9a457c51fcfeb.jsonl.gz'
    if not engine or not path.exists():
        pytest.skip('requires pinned v7 source and real engine')
    logs = [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
    header = logs[0]
    start = dict(character=header['character'].title(), seed=header['seed'], ascension=header['ascension'],
                 first_act=next(e['name'] for e in logs if e['t'] == 'act'))
    locked, evidence = infer_initialization(logs, start, Path(engine), timeout=30)
    assert locked is not None and 'IRONCLAD6_EPOCH' in locked
    assert 'IRONCLAD3_EPOCH' not in locked
    assert evidence['equivalence_classes'] in {34, 64}
    assert evidence['probe_count'] <= 64 + 768
    assert evidence['matched_prefix'] > evidence['default_prefix']
    assert locked in evidence['candidates']
    assert evidence['ascension'] == header['ascension']
    # No metadata means no inferred first-run/history assumptions.
    unsupported = [dict(logs[0], game_mode='custom'), *logs[1:]]
    assert infer_initialization(unsupported, start, Path(engine), timeout=30)[0] is None


@pytest.mark.integration
@pytest.mark.parametrize('locked', [['DEFECT3_EPOCH'], ['IRONCLAD3_EPOCH'] * 2, ['NEOW_EPOCH'], 'all'])
def test_explicit_start_rejects_invalid_context_before_mutation(locked, tmp_path):
    from tests.replay.recovery.test_checkpoint import Native

    engine = os.environ.get('AUTOSPIRE_ENGINE')
    if not engine:
        pytest.skip('requires real engine')
    native = Native(Path(engine), tmp_path / 'native.log')
    start = dict(cmd='start_run', character='Ironclad', seed='locked-context', replay_evidence=True)
    try:
        native.call(dict(start, replay_locked_epochs=locked), error=True)
        assert native.call(start)['type'] != 'error'
    finally:
        native.close()


@pytest.mark.integration
@pytest.mark.parametrize("reload_record", [{"t": "header", "reloads": 1}, {"t": "remap", "in_process": True}])
def test_reload_ends_initialization_queue_evidence(reload_record):
    from autospire.replay_next.initialization import infer_initialization

    engine = os.environ.get('AUTOSPIRE_ENGINE')
    path = ROOT / '.local/data/replays-v7/raw/114f6253c1d592cf.jsonl.gz'
    if not engine or not path.exists():
        pytest.skip('requires pinned v7 source and real engine')
    logs = [json.loads(line) for line in gzip.decompress(path.read_bytes()).splitlines()]
    first = next(i for i, e in enumerate(logs) if e['t'] == 'room' and e.get('room_type') == 'monster')
    interrupted = logs[:first + 1] + [reload_record, dict(logs[first], floor=999, id='UNRELATED')]
    start = dict(character='Defect', seed=logs[0]['seed'], ascension=0, first_act='OVERGROWTH')
    _, evidence = infer_initialization(interrupted, start, Path(engine), timeout=30)
    assert evidence['observed_combats'] == 1
