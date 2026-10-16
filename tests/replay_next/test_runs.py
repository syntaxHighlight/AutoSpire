import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from autospire.replay.config import load_config
from autospire.replay_next.artifacts import prepare_snapshot
from autospire.replay_next.batch import run_batch
from autospire.replay_next.runs import list_runs, resolve_run


def test_repeated_batches_keep_results_and_share_frozen_runtime(tmp_path):
    engine = tmp_path / 'engine'
    for name in ['lib/sts2.dll', 'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.dll',
                 'src/Sts2Headless/bin/Debug/net9.0/GodotSharp.dll']:
        path = engine / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('fixture runtime')
    dotnet = tmp_path / 'dotnet'
    dotnet.write_text('#!/bin/sh\nexit 1\n')
    dotnet.chmod(0o755)
    (tmp_path / 'sources.json').write_text('{"runs": []}')
    config_path = tmp_path / 'run.yaml'
    config_path.write_text(json.dumps(dict(engine='engine', dotnet='dotnet', output='results',
        output_mode='runs', snapshot_store='shared', sources=[dict(name='empty', manifest='sources.json')])))
    config = load_config(config_path, {}, root=tmp_path)
    first = run_batch(config, tmp_path)
    metadata = Path(first['output']) / 'run.json'
    status = Path(first['output']) / 'status.json'
    original = (metadata.read_bytes(), status.read_bytes())
    second = run_batch(config, tmp_path)
    assert first['output'] != second['output']
    assert (metadata.read_bytes(), status.read_bytes()) == original
    assert json.loads(metadata.read_text())['snapshot'] == json.loads(
        (Path(second['output']) / 'run.json').read_text())['snapshot']
    assert len(list((tmp_path / 'shared/snapshots').glob('*/snapshot.json'))) == 1
    assert config['output'] == str(tmp_path / 'results')
    assert resolve_run(tmp_path / 'results') == Path(second['output'])
    assert resolve_run(tmp_path / 'results', first['run_id']) == Path(first['output'])
    assert len(list_runs(tmp_path / 'results')) == 2
    # A previous single-output run does not hide new runs when the config opts in.
    (tmp_path / 'results/run.json').write_text('{}')
    assert resolve_run(tmp_path / 'results', prefer_latest=True) == Path(second['output'])


def test_shared_snapshot_concurrent_publish_change_and_corruption(tmp_path):
    engine = tmp_path / 'engine'
    engine.mkdir()
    binary = engine / 'fixture.dll'
    binary.write_text('version one')
    store = tmp_path / 'shared'
    with ThreadPoolExecutor(max_workers=4) as pool:
        snapshots = list(pool.map(lambda _: prepare_snapshot(store, engine), range(8)))
    assert len(set(snapshots)) == 1
    original = snapshots[0]
    binary.write_text('version two')
    changed = prepare_snapshot(store, engine)
    assert changed != original
    assert (original / 'engine/fixture.dll').read_text() == 'version one'
    (changed / 'engine/fixture.dll').write_text('corrupted')
    with pytest.raises(ValueError, match='frozen runtime files changed'):
        prepare_snapshot(store, engine)


@pytest.mark.parametrize('run_id', ['..', '../outside', '/absolute', 'missing'])
def test_run_selection_rejects_missing_and_escaping_ids(tmp_path, run_id):
    with pytest.raises(ValueError):
        resolve_run(tmp_path, run_id)


def test_resume_preserves_finished_rows_and_original_metadata(tmp_path, monkeypatch):
    from autospire.replay_next import batch

    output = tmp_path / 'run'
    output.mkdir()
    config = dict(output=str(output), engine=str(tmp_path/'engine'), dotnet='dotnet',
        workers=1, worker_timeout=30, search_limit=1, reload_limit=1, backtrack_limit=1,
        recovery='off', initialization='off', initialization_history='off')
    inputs = dict(source_count=1, manifests={'fixed': {'runs': [{'run_hash': 'finished'}]}})
    versions = dict(engine='fixed')
    metadata = dict(format=batch.RUN_FORMAT, config=config, inputs=inputs, identities=versions)
    (output/'run.json').write_text(json.dumps(metadata))
    row = dict(run_hash='finished', compile_status='failed', verification_status='not_run',
               replay_status='not_run', error='source_insufficient')
    (output/'status.json').write_text(json.dumps(dict(rows=[row], elapsed_seconds=20)))
    original = (output/'run.json').read_bytes()
    monkeypatch.setattr(batch, 'check_batch', lambda *args: inputs)
    monkeypatch.setattr(batch, 'identities', lambda *args, **kwargs: versions)
    monkeypatch.setattr(batch, 'prepare_snapshot', lambda *args: tmp_path/'snapshot')
    report = batch.run_batch(config, tmp_path, resume=True)
    assert report['rows'] == [row]
    assert report['elapsed_seconds'] >= 20
    assert (output/'run.json').read_bytes() == original
    assert not (output/'runs').exists()


def test_pending_recovery_preserves_budget_and_rejects_foreign_source(tmp_path, monkeypatch):
    from autospire.replay_next import batch

    versions = dict(engine='engine', executor='executor', policy='policy',
                    environment='environment', protocol='protocol')
    source = dict(run_hash='source', sha256='hash')
    package = dict(compile_key='a'*64, program=dict(metadata=dict(source=dict(id='source', sha256='hash'))),
                   verification=dict(identity=batch.verification_identity(versions)))
    monkeypatch.setattr(batch, 'read_package', lambda path: package)
    row = dict(run_hash='source', compile_status='candidate', verification_status='not_run',
               job_id='b'*32, elapsed_seconds=20, verification_remaining=8)
    tasks = batch.restore_pending(tmp_path, [row], [source], versions, {}, 30)
    assert len(tasks) == 1 and tasks[0]['remaining'] == 8
    assert tasks[0]['candidate'] == str(tmp_path/'.candidates'/('b'*32+'.json'))
    package['program']['metadata']['source']['sha256'] = 'foreign'
    with pytest.raises(ValueError, match='does not belong'):
        batch.restore_pending(tmp_path, [row], [source], versions, {}, 30)
