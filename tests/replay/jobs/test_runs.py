import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from replay.artifacts import content_hash, read_bytes, read_json, write_json
from replay.config import load_config
from replay.jobs.batch import run_batch
from replay.jobs.runs import list_runs, resolve_run
from replay.runtime import prepare_snapshot


def test_repeated_batches_keep_results_and_share_frozen_runtime(
    tmp_path: Path, runtime_engine: Path,
) -> None:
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
    original = (content_hash(metadata), content_hash(status))
    second = run_batch(config, tmp_path)
    assert first['output'] != second['output']
    assert (content_hash(metadata), content_hash(status)) == original
    assert read_json(metadata)['snapshot'] == read_json(
        Path(second['output']) / 'run.json')['snapshot']
    assert len(list((tmp_path / 'shared/snapshots').glob('*/snapshot.json'))) == 1
    assert config['output'] == str(tmp_path / 'results')
    assert resolve_run(tmp_path / 'results') == Path(second['output'])
    assert resolve_run(tmp_path / 'results', first['run_id']) == Path(first['output'])
    assert len(list_runs(tmp_path / 'results')) == 2
    # A previous single-output run does not hide new runs when the config opts in.
    write_json(tmp_path / 'results/run.json', {})
    assert resolve_run(tmp_path / 'results', prefer_latest=True) == Path(second['output'])


def test_shared_snapshot_concurrent_publish_change_and_corruption(
    tmp_path: Path, runtime_engine: Path,
) -> None:
    engine = runtime_engine
    binary = engine / 'lib/sts2.dll'
    binary.write_text('version one')
    store = tmp_path / 'shared'
    with ThreadPoolExecutor(max_workers=4) as pool:
        snapshots = list(pool.map(lambda _: prepare_snapshot(store, engine), range(8)))
    assert len(set(snapshots)) == 1
    original = snapshots[0]
    binary.write_text('version two')
    changed = prepare_snapshot(store, engine)
    assert changed != original
    assert (original / 'engine/lib/sts2.dll').read_text() == 'version one'
    (changed / 'engine/lib/sts2.dll').write_text('corrupted')
    with pytest.raises(ValueError, match='frozen runtime files changed'):
        prepare_snapshot(store, engine)


@pytest.mark.parametrize('run_id', ['..', '../outside', '/absolute', 'missing'])
def test_run_selection_rejects_missing_and_escaping_ids(tmp_path, run_id):
    with pytest.raises(ValueError):
        resolve_run(tmp_path, run_id)


def test_resume_preserves_finished_rows_and_original_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runtime_engine: Path,
) -> None:
    from replay.jobs import batch

    output = tmp_path / 'run'
    output.mkdir()
    config = dict(output=str(output), engine=str(runtime_engine), dotnet='dotnet',
        workers=1, worker_timeout=30, search_limit=1, reload_limit=1, backtrack_limit=1,
        recovery='off', initialization='off', initialization_history='off')
    inputs = dict(source_count=1, manifests={'fixed': {'runs': [{'run_hash': 'finished'}]}})
    versions = dict(engine='fixed')
    snapshot = prepare_snapshot(tmp_path / 'shared', runtime_engine)
    metadata = dict(format=batch.RUN_FORMAT, config=config, inputs=inputs, identities=versions,
                    snapshot=str(snapshot))
    write_json(output / 'run.json', metadata)
    row = dict(run_hash='finished', compile_status='failed', verification_status='not_run',
               replay_status='not_run', error='source_insufficient')
    write_json(output / 'status.json', dict(rows=[row], elapsed_seconds=20))
    original = read_bytes(output / 'run.json')
    monkeypatch.setattr(batch, 'check_batch', lambda *args: inputs)
    monkeypatch.setattr(batch, 'identities', lambda *args, **kwargs: versions)
    monkeypatch.setattr(batch, 'prepare_snapshot', lambda *args: pytest.fail(
        'resume must reuse the original frozen snapshot'))
    report = batch.run_batch(config, tmp_path, resume=True)
    assert report['rows'] == [row]
    assert report['elapsed_seconds'] >= 20
    assert read_bytes(output / 'run.json') == original
    assert not (output/'runs').exists()


def test_pending_recovery_preserves_budget_and_rejects_foreign_source(tmp_path, monkeypatch):
    from replay.jobs import batch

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
