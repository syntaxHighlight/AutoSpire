"""Pinned SQL cohorts, transactional preparation and frozen-worker boundaries."""

import gzip
import hashlib
import json
import shutil
import socket
import sqlite3
import sys
import threading
import weakref
from dataclasses import dataclass, replace
from multiprocessing.pool import ThreadPool
from pathlib import Path
from typing import Any

import pytest

from encoding.scene_input import SceneInput
from policy.trace_input import ArrayTraceStep
from replay.artifacts import read_json, write_json
from replay.package import read_package
from replay.playback.verification import digest
from replay.runtime import verification_identity, verification_key
from replay.source.storage import read_manifest as source_manifest
from replay.source.storage import read_source
from tests.training.data.test_replay_sql import Inputs, make_inputs
from training.data import cache, sql_cache
from training.data.replay import (
    prepare_trace_inputs,
    validate_trace_admission,
    validated_trace_steps,
)
from training.preprocessing import batch, store
from training.preprocessing.config import PreprocessConfig
from training.preprocessing.loading import load_dataset, read_manifest
from training.preprocessing.runtime import export_runtime
from training.preprocessing.worker import file_hash, run_worker, validate_snapshot


@dataclass
class Cohort:
    inputs: Inputs
    config: PreprocessConfig
    snapshot: Path
    calls: list[str]

    def status(self) -> dict[str, Any]:
        return dict(read_json(self.inputs.directory / 'status.json'))

    def set_status(self, status: dict[str, Any]) -> None:
        write_json(self.inputs.directory / 'status.json', status)


    def payload(self, job_path: Path) -> dict[str, Any]:
        job = json.loads(job_path.read_bytes())
        package = read_json(Path(job['package']))
        key = package['program']['metadata']['source']['id']
        self.calls.append(key)
        records = json.loads((self.inputs.directory / f'{key}.records.json').read_bytes())
        return dict(status='passed', result=dict(
            records=records, operation_completed=True, replay_status='completed',
            verification_status='not_run'), verification=dict(mode='frozen',
                source_key=package['verification']['key'],
                runtime_identity=verification_identity(job['identities']), passes=1,
                replay_status='completed', verification_status='not_run'))

    def replay(self, job_path: Path, *, timeout: float, stopping: threading.Event,
               stream: socket.socket) -> None:
        send_payload(stream, self.payload(job_path))


def send_payload(stream: socket.socket, payload: dict[str, Any]) -> None:
    for record in payload['result'].pop('records'):
        stream.sendall((json.dumps(dict(type='record', record=record)) + '\n').encode())
    stream.sendall((json.dumps(dict(type='result', payload=payload)) + '\n').encode())

def make_cohort(root: Path) -> Cohort:
    inputs = make_inputs(root / 'batch')
    files = {'engine/fixture.bin': 'engine', 'snapshot/src/replay/__init__.py': ''}
    hashes = {name: hashlib.sha256(content.encode()).hexdigest() for name, content in files.items()}
    snapshot = root / 'snapshots' / digest(hashes)
    for name, content in files.items():
        path = snapshot / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    (snapshot / 'snapshot.json').write_text(json.dumps(hashes))
    for row in inputs.rows:
        package = read_json(inputs.directory / row['package'])
        package['program']['metadata']['end'] = dict(kind='recording_exit')
        package['ir_sha256'] = digest(package['program'])
        package['verification'].update(key=verification_key(package['program'], {}), digest='fixture-digest')
        write_json(inputs.directory / row['package'], package)
    dotnet = Path(sys.executable).resolve()
    run = dict(format='autospire-ir-batch-v1', source_count=2, snapshot=str(snapshot), identities={},
               config=dict(dotnet=str(dotnet)), inputs=dict(manifests=dict(sql=source_manifest(inputs.database)),
               input_fingerprints={str(dotnet): file_hash(dotnet)}))
    write_json(inputs.directory / 'run.json', run)
    write_json(inputs.directory / 'status.json', dict(rows=[dict(run_hash=row['run_hash'],
        compile_status='complete', package=row['package']) for row in inputs.rows]))
    return Cohort(inputs, PreprocessConfig((inputs.directory,), root / 'prepared'), snapshot, [])


def sql_blobs(output: Path) -> dict[str, bytes]:
    with store.connect(output) as connection:
        rows = connection.execute('SELECT identity,content FROM trajectory_blobs').fetchall()
    result: dict[str, bytes] = {}
    for identity, content in rows:
        assert isinstance(identity, str) and isinstance(content, bytes)
        result[identity] = content
    return result


@pytest.fixture
def cohort(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Cohort:
    value = make_cohort(tmp_path)

    monkeypatch.setattr(batch, 'run_worker', value.replay)
    # Explicit in-process converter seam for tests that patch conversion internals.
    # test_parallel exercises the production spawn pool independently.
    monkeypatch.setattr(batch, '_cpu_pool', lambda workers: ThreadPool(workers))
    return value


def test_full_preparation_repeat_resume_and_source_free_loading(cohort: Cohort) -> None:
    events: list[dict[str, Any]] = []
    assert batch.check(cohort.config)['summary']['eligible'] == 2
    assert not cohort.config.output.exists()
    first = batch.run(cohort.config, on_progress=events.append)
    assert first['complete'] and first['summary']['succeeded'] == 2
    assert len(cohort.calls) == 2
    assert all({'phase', 'completed', 'total', 'succeeded', 'failed'} <= event.keys() for event in events)
    dataset = prepare_trace_inputs(cohort.config.output)
    assert dataset.train == (0, 1) and dataset.validation == ()
    assert [len(trajectory) for trajectory in dataset.trajectories] == [1, 1]
    assert all(isinstance(step, ArrayTraceStep) for steps in dataset.trajectories for step in steps)
    assert dataset.trace_lengths is not None
    blobs = sql_blobs(cohort.config.output)
    assert len(blobs) == 2
    assert not list(cohort.config.output.glob('*.jsonl.gz'))
    assert not list(cohort.config.output.glob('*.stage.*'))
    foreign = cohort.config.output / 'user.jsonl.gz'
    foreign.write_bytes(b'preserve user data')
    second = batch.run(cohort.config)
    assert second['summary']['reused'] == 2 and len(cohort.calls) == 2
    assert foreign.read_bytes() == b'preserve user data'
    third = batch.run(cohort.config, resume=True)
    assert third['summary']['reused'] == 2 and len(cohort.calls) == 2
    assert load_dataset(cohort.config.output).fingerprint == dataset.fingerprint
    assert sql_blobs(cohort.config.output) == blobs
    shutil.rmtree(cohort.inputs.directory)
    shutil.rmtree(cohort.snapshot)
    loaded = load_dataset(cohort.config.output)
    assert loaded.fingerprint == dataset.fingerprint
    assert len(list(loaded.trajectories)) == 2
    assert len(read_manifest(cohort.config.output)['runs']) == 2
    assert not list(cohort.config.output.glob('.preprocess-work-*'))


@pytest.mark.parametrize('resume', [False, True])
def test_operational_options_do_not_change_prepared_identity(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch, resume: bool,
) -> None:
    batch.run(cohort.config)
    expected = load_dataset(cohort.config.output)
    # Numba availability is tested at its own boundary; cached data needs no JIT.
    monkeypatch.setattr('encoding.array_kernels.validate_data_jit', lambda mode: mode)
    config = replace(cohort.config, workers=3, timeout=999, reuse=False, data_jit='numba')
    planned = batch.check(config)
    assert planned['fingerprint'] == read_manifest(cohort.config.output)['fingerprint']
    # `run --no-reuse` deliberately re-exports; resume keeps committed results.
    if not resume:
        config = replace(config, reuse=True)
    report = batch.run(config, resume=resume)
    assert report['summary']['reused'] == 2
    assert cohort.calls == ['a', 'b']
    assert load_dataset(config.output).fingerprint == expected.fingerprint
    with store.connect(config.output) as connection:
        assert store.metadata(connection)['config'] == config.to_dict()


def test_source_output_and_catalog_can_move_without_rebuilding(cohort: Cohort) -> None:
    catalog = cohort.config.output.parent / 'catalog.json'
    catalog.write_text(json.dumps(dict(schema='autospire-catalog-v1', game_build='24724944', categories={})))
    cohort.config = replace(cohort.config, catalog=catalog)
    batch.run(cohort.config)
    expected = load_dataset(cohort.config.output)
    blobs = sql_blobs(cohort.config.output)
    moved = cohort.inputs.directory.parent / 'moved'
    moved.mkdir()
    output = moved / 'prepared'
    source = moved / 'batch'
    shutil.move(cohort.config.output, output)
    shutil.move(cohort.inputs.directory, source)
    catalog.rename(moved / catalog.name)
    cohort.inputs.directory = source
    cohort.inputs.database = source / 'acquisition.sqlite3'
    run = read_json(source / 'run.json')
    for manifest in run['inputs']['manifests'].values():
        for row in manifest['runs']:
            row['path'] = str(cohort.inputs.database)
    write_json(source / 'run.json', run)
    config = replace(cohort.config, batches=(source,), output=output, catalog=moved / catalog.name)
    report = batch.run(config, resume=True)
    assert report['summary']['reused'] == 2
    assert cohort.calls == ['a', 'b']
    assert sql_blobs(output) == blobs
    assert load_dataset(output).fingerprint == expected.fingerprint


def test_snapshot_source_bytes_do_not_change_declared_input_identity(
    cohort: Cohort,
) -> None:
    batch.run(cohort.config)
    expected = load_dataset(cohort.config.output)
    files = json.loads((cohort.snapshot / 'snapshot.json').read_bytes())
    source = 'snapshot/src/replay/__init__.py'
    changed = b'# reporting-only change\n'
    files[source] = hashlib.sha256(changed).hexdigest()
    snapshot = cohort.snapshot.parent / digest(files)
    shutil.copytree(cohort.snapshot, snapshot)
    (snapshot / source).write_bytes(changed)
    (snapshot / 'snapshot.json').write_text(json.dumps(files))
    run = read_json(cohort.inputs.directory / 'run.json')
    run['snapshot'] = str(snapshot)
    write_json(cohort.inputs.directory / 'run.json', run)
    report = batch.run(cohort.config, resume=True)
    assert report['summary']['reused'] == 2
    assert cohort.calls == ['a', 'b']
    assert load_dataset(cohort.config.output).fingerprint == expected.fingerprint


def test_legacy_resume_preserves_existing_dataset_identity(cohort: Cohort) -> None:
    batch.run(cohort.config)
    with store.connect(cohort.config.output, readonly=False) as connection:
        versions = store.metadata(connection)['versions']
        versions['validation'] = 'a' * 64
        versions['source_validation'] = 'b' * 64
        versions['preprocessing']['reference_layout'] = 'c' * 64
        versions['preprocessing']['implementation'] = 'd' * 64
        store.set_metadata(connection, dict(versions=versions, identity='e' * 64))
    expected = load_dataset(cohort.config.output)
    config = replace(cohort.config, workers=3, timeout=999)
    assert batch.run(config, resume=True)['summary']['reused'] == 2
    assert load_dataset(config.output).fingerprint == expected.fingerprint
    assert cohort.calls == ['a', 'b']


@pytest.mark.parametrize('field', ['validation', 'source_validation', 'reference_layout'])
@pytest.mark.parametrize('legacy', [False, True])
def test_declared_version_bump_rejects_current_and_legacy_data(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch, field: str, legacy: bool,
) -> None:
    batch.run(cohort.config)
    if legacy:
        with store.connect(cohort.config.output, readonly=False) as connection:
            versions = store.metadata(connection)['versions']
            versions['validation'] = 'a' * 64
            versions['source_validation'] = 'b' * 64
            versions['preprocessing']['reference_layout'] = 'c' * 64
            versions['preprocessing']['implementation'] = 'd' * 64
            store.set_metadata(connection, dict(versions=versions))
    assert len(load_dataset(cohort.config.output).trajectories) == 2
    if field == 'reference_layout':
        monkeypatch.setattr(cache, 'REFERENCE_LAYOUT_VERSION', 'scene-reference-order-v2')
    else:
        name = 'VALIDATION_VERSION' if field == 'validation' else 'SOURCE_VALIDATION_VERSION'
        monkeypatch.setattr(store, name, 'changed-v2')
    with pytest.raises(ValueError, match='versions changed'):
        load_dataset(cohort.config.output)
    with pytest.raises(ValueError, match='versions changed'):
        batch.run(cohort.config, resume=True)


def test_incomplete_batch_requires_explicit_published_selection(cohort: Cohort) -> None:
    status = cohort.status()
    status['rows'] = status['rows'][:1]
    cohort.set_status(status)
    with pytest.raises(ValueError, match='incomplete'):
        batch.check(cohort.config)
    config = replace(cohort.config, run_hashes=('a',))
    assert batch.run(config)['summary']['succeeded'] == 1
    # Unrelated progress cannot invalidate an explicit selected input.
    status['rows'].append(dict(run_hash='b', compile_status='failed'))
    cohort.set_status(status)
    assert batch.run(config, resume=True)['summary']['reused'] == 1
    dataset = load_dataset(config.output)
    assert dataset.train == (0,) and dataset.validation == ()
    assert len(dataset.trajectories[0]) == 1
    with pytest.raises(ValueError, match='not published'):
        batch.check(replace(cohort.config, run_hashes=('b',)))


def test_duplicate_run_hash_is_never_resolved_automatically(cohort: Cohort, tmp_path: Path) -> None:
    other = tmp_path / 'other'
    shutil.copytree(cohort.inputs.directory, other)
    with pytest.raises(ValueError, match='duplicate run_hash'):
        batch.check(replace(cohort.config, batches=(cohort.inputs.directory, other)))


def test_unpublished_and_disabled_prefixes_are_counted(cohort: Cohort) -> None:
    status = cohort.status()
    status['rows'][0].pop('package')
    status['rows'][0]['compile_status'] = 'failed'
    status['rows'][1]['compile_status'] = 'partial'
    cohort.set_status(status)
    report = batch.run(replace(cohort.config, include_prefixes=False))
    assert report['summary']['unpublished'] == report['summary']['excluded'] == 1
    assert not cohort.calls
    with pytest.raises(ValueError, match='no successful trajectories'):
        load_dataset(cohort.config.output)


def test_status_filters_before_source_reads_and_admission(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch,
) -> None:
    status = cohort.status()
    status['rows'][0].pop('package')
    status['rows'][1]['compile_status'] = 'partial'
    cohort.set_status(status)
    run = read_json(cohort.inputs.directory / 'run.json')
    for source in run['inputs']['manifests']['sql']['runs']:
        source.pop('player_token', None)
    write_json(cohort.inputs.directory / 'run.json', run)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail('filtered source must not be read or admitted')

    monkeypatch.setattr(batch, 'read_source', forbidden)
    monkeypatch.setattr(batch, 'validate_trace_admission', forbidden)
    report = batch.run(replace(cohort.config, include_prefixes=False))
    assert report['summary']['unpublished'] == report['summary']['excluded'] == 1
    assert report['summary']['failed'] == report['summary']['eligible'] == 0
    assert report['rows'][1]['reason']


@pytest.mark.parametrize('player', ['missing', None, ''])
def test_missing_player_is_prepared_and_loaded_for_training(cohort: Cohort, player: str | None) -> None:
    run = read_json(cohort.inputs.directory / 'run.json')
    source = run['inputs']['manifests']['sql']['runs'][0]
    package_path = cohort.inputs.directory / cohort.inputs.rows[0]['package']
    package = read_json(package_path)
    package_source = package['program']['metadata']['source']
    if player == 'missing':
        source.pop('player_token')
        package_source.pop('player')
    else:
        source['player_token'] = package_source['player'] = player
    package['ir_sha256'] = digest(package['program'])
    package['verification']['key'] = verification_key(package['program'], {})
    write_json(package_path, package)
    write_json(cohort.inputs.directory / 'run.json', run)
    report = batch.run(cohort.config)
    assert report['summary']['succeeded'] == 2
    assert report['summary']['failed'] == report['summary']['excluded'] == 0
    assert sorted(cohort.calls) == ['a', 'b']
    row = read_manifest(cohort.config.output)['runs'][0]
    assert row['player_group'] is None
    assert row['seed_hash'] == hashlib.sha256(b'a').hexdigest()
    dataset = prepare_trace_inputs(cohort.config.output)
    assert dataset.train == (0, 1) and dataset.validation == ()
    assert len(dataset.trajectories[dataset.train[0]]) == 1


@pytest.mark.parametrize('player', [0, False, [], {}])
def test_invalid_player_metadata_fails_before_worker(cohort: Cohort, player: object) -> None:
    run = read_json(cohort.inputs.directory / 'run.json')
    run['inputs']['manifests']['sql']['runs'][0]['player_token'] = player
    write_json(cohort.inputs.directory / 'run.json', run)
    report = batch.run(cohort.config)
    assert report['summary']['failed'] == report['summary']['succeeded'] == 1
    assert 'invalid source player' in report['rows'][0]['error']
    assert cohort.calls == ['b']


@pytest.mark.parametrize('field,value,state', [
    ('seed', None, 'excluded'), ('seed', '', 'excluded'),
    ('seed', 9, 'failed'), ('ascension', None, 'failed'),
    ('character', None, 'failed'),
])
def test_missing_grouping_and_broken_metadata_are_distinct(
    cohort: Cohort, field: str, value: object, state: str,
) -> None:
    run = read_json(cohort.inputs.directory / 'run.json')
    source = run['inputs']['manifests']['sql']['runs'][0]
    records = [json.loads(line) for line in read_source(source).splitlines()]
    if value is None:
        records[0].pop(field)
    else:
        records[0][field] = value
    raw = b'\n'.join(json.dumps(record).encode() for record in records)
    path = cohort.config.output.parent / 'modified-source.gz'
    path.write_bytes(gzip.compress(raw))
    source.update(storage='gzip', path=str(path), sha256=hashlib.sha256(raw).hexdigest())
    write_json(cohort.inputs.directory / 'run.json', run)
    report = batch.run(cohort.config)
    assert report['rows'][0]['status'] == state
    assert report['summary'][state] == report['summary']['succeeded'] == 1
    if state == 'excluded':
        assert 'seed' in report['rows'][0]['reason']
        assert report['summary']['failed'] == 0
    else:
        assert report['rows'][0]['error']
    assert cohort.calls == ['b']


def test_no_decision_actions_are_excluded_and_resume_keeps_terminal_state(
    cohort: Cohort,
) -> None:
    records_path = cohort.inputs.directory / 'a.records.json'
    records = json.loads(records_path.read_bytes())
    records[0]['metadata']['origin'] = 'automatic'
    records_path.write_text(json.dumps(records))
    package_path = cohort.inputs.directory / cohort.inputs.rows[0]['package']
    package = read_json(package_path)
    package['program']['instructions'][0]['metadata']['origin'] = 'automatic'
    package['ir_sha256'] = digest(package['program'])
    package['verification']['key'] = verification_key(package['program'], {})
    write_json(package_path, package)
    report = batch.run(cohort.config)
    assert report['summary']['excluded'] == report['summary']['succeeded'] == 1
    assert report['summary']['failed'] == 0
    assert 'no decision actions' in report['rows'][0]['reason']
    assert batch.run(cohort.config, resume=True)['summary']['excluded'] == 1
    assert len(cohort.calls) == 2


def test_progress_uses_only_summary_until_final_report(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = store.report
    calls = 0

    def counted(meta: dict[str, Any], items: list[dict[str, Any]]) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return report(meta, items)

    monkeypatch.setattr(store, 'report', counted)
    events: list[dict[str, Any]] = []
    result = batch.run(cohort.config, on_progress=events.append)
    assert len(events) > 3
    assert calls == 1
    assert events[-1]['steps'] == result['summary']['steps']


def test_first_plan_reads_each_source_once_and_prepare_reuses_admission(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from training.data import replay

    original_read = read_source
    original_package = read_package
    reads: list[str] = []
    packages: list[Path] = []

    def read(source: dict[str, Any]) -> bytes:
        reads.append(source['run_hash'])
        return original_read(source)

    def package(path: Path) -> dict[str, Any]:
        packages.append(path)
        return original_package(path)

    monkeypatch.setattr(batch, 'read_source', read)
    monkeypatch.setattr(replay, 'read_source', read)
    monkeypatch.setattr(batch, 'read_package', package)
    assert batch.check(cohort.config)['summary']['eligible'] == 2
    assert reads == ['a', 'b']
    assert len(packages) == 2
    reads.clear()
    packages.clear()
    assert batch.run(cohort.config)['summary']['succeeded'] == 2
    assert reads == ['a', 'b']
    assert len(packages) == 2


def test_successful_admission_cache_check_is_readonly_and_skips_full_validation(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch.run(cohort.config)
    before = (cohort.config.output / store.DATABASE_NAME).read_bytes()
    original_read = read_source
    reads: list[str] = []

    def read(source: dict[str, Any]) -> bytes:
        reads.append(source['run_hash'])
        return original_read(source)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail('content-bound successful admission should be reused')

    monkeypatch.setattr(batch, 'read_source', read)
    monkeypatch.setattr(batch, 'read_package', forbidden)
    monkeypatch.setattr(batch, 'validate_trace_admission', forbidden)
    assert batch.check(cohort.config)['summary']['eligible'] == 2
    assert reads == ['a', 'b']
    assert (cohort.config.output / store.DATABASE_NAME).read_bytes() == before
    assert len(cohort.calls) == 2
    assert batch.run(cohort.config, resume=True)['summary']['reused'] == 2
    assert reads == ['a', 'b', 'a', 'b']
    assert len(cohort.calls) == 2


def test_load_and_resume_do_not_read_authoritative_trajectory_bodies(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail('metadata operations must not read or verify trajectory bodies')

    # First preparation derives vocabulary-bound inputs from authoritative arrays.
    assert batch.run(cohort.config)['summary']['succeeded'] == 2
    with monkeypatch.context() as metadata_only:
        metadata_only.setattr(sql_cache, '_load_sql_entry', forbidden)
        dataset = load_dataset(cohort.config.output)
        assert dataset.train == (0, 1) and dataset.validation == ()
        assert batch.check(cohort.config)['summary']['eligible'] == 2
        assert batch.run(cohort.config)['summary']['reused'] == 2
        assert batch.run(cohort.config, resume=True)['summary']['reused'] == 2
        assert len(cohort.calls) == 2
    assert [len(trajectory) for trajectory in dataset.trajectories] == [1, 1]


@pytest.mark.parametrize('change', ['package', 'runtime', 'versions', 'blob', 'unfinalized'])
def test_admission_cache_revalidates_only_when_input_metadata_changes(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch, change: str,
) -> None:
    batch.run(cohort.config)
    if change == 'package':
        path = cohort.inputs.directory / cohort.inputs.rows[0]['package']
        write_json(path, dict(read_json(path), note='new package bytes'))
    elif change == 'runtime':
        def changed_runtime(config: PreprocessConfig, original: dict[str, Any]) -> dict[str, Any]:
            runtime = export_runtime(config, original)
            return dict(runtime, identities=dict(runtime['identities'], engine='changed-engine'))

        monkeypatch.setattr(batch, 'export_runtime', changed_runtime)
    elif change == 'versions':
        versions = store.versions()
        monkeypatch.setattr(store, 'versions', lambda: dict(versions, changed_version=True))
    elif change == 'blob':
        with store.connect(cohort.config.output, readonly=False) as connection:
            item = next(item for item in store.records(connection) if item['run_hash'] == 'a')
            connection.execute('UPDATE trajectory_blobs SET content=? WHERE identity=?',
                               (b'corrupt', item['entry']['identity']))
    else:
        with store.connect(cohort.config.output, readonly=False) as connection:
            store.set_metadata(connection, dict(complete=False, finalized=False))
    admit = validate_trace_admission
    packages: list[str] = []
    admissions: list[str] = []

    def package(path: Path) -> dict[str, Any]:
        value = read_package(path)
        packages.append(value['program']['metadata']['source']['id'])
        return value

    def admission(directory: Path, row: dict[str, Any], records: list[dict[str, Any]] | None, *,
                  package: dict[str, Any] | None = None, package_sha256: str | None = None,
                  raw_source: bytes | None = None) -> bytes:
        assert raw_source is not None
        admissions.append(row['run_hash'])
        return admit(directory, row, records, package=package, package_sha256=package_sha256,
                     raw_source=raw_source)

    monkeypatch.setattr(batch, 'read_package', package)
    monkeypatch.setattr(batch, 'validate_trace_admission', admission)
    assert batch.check(cohort.config)['summary']['eligible'] == 2
    expected = [] if change == 'blob' else ['a'] if change == 'package' else ['a', 'b']
    assert packages == admissions == expected
    assert len(cohort.calls) == 2
    if change == 'versions':
        with pytest.raises(ValueError, match='changed|unchanged|versions'):
            batch.run(cohort.config, resume=True)


@pytest.mark.parametrize('change', ['journal', 'eligibility', 'grouping', 'package_source'])
def test_cached_admission_still_rejects_current_invalid_inputs(
    cohort: Cohort, change: str,
) -> None:
    batch.run(cohort.config)
    if change in ('journal', 'eligibility'):
        with sqlite3.connect(cohort.inputs.database) as connection:
            if change == 'journal':
                connection.execute("UPDATE journals SET compressed=? WHERE run_hash='a'",
                                   (gzip.compress(b'changed source bytes'),))
            else:
                state = json.loads(connection.execute(
                    "SELECT value FROM source_state WHERE run_hash='a'").fetchone()[0])
                state['screening']['status'] = 'rejected'
                connection.execute("UPDATE source_state SET value=? WHERE run_hash='a'",
                                   (json.dumps(state),))
    elif change == 'grouping':
        run = read_json(cohort.inputs.directory / 'run.json')
        run['inputs']['manifests']['sql']['runs'][0]['player_token'] = 'foreign'
        write_json(cohort.inputs.directory / 'run.json', run)
    else:
        path = cohort.inputs.directory / cohort.inputs.rows[0]['package']
        package = read_json(path)
        package['program']['metadata']['source']['player'] = 'foreign'
        package['ir_sha256'] = digest(package['program'])
        package['verification']['key'] = verification_key(package['program'], {})
        write_json(path, package)
    before = (cohort.config.output / store.DATABASE_NAME).read_bytes()
    report = batch.check(cohort.config)
    assert report['rows'][0]['status'] == 'failed'
    assert report['rows'][0]['error']
    assert report['rows'][1]['status'] == 'pending'
    assert report['summary']['failed'] == 1
    assert (cohort.config.output / store.DATABASE_NAME).read_bytes() == before
    assert len(cohort.calls) == 2


def test_check_rejects_corrupted_admission_index_before_using_it(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch,
) -> None:
    batch.run(cohort.config)
    with store.connect(cohort.config.output, readonly=False) as connection:
        connection.execute("UPDATE trajectories SET row='{}' WHERE run_hash='a'")

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail('corrupted index must not provide any reusable admission')

    monkeypatch.setattr(batch, 'read_package', forbidden)
    with pytest.raises(ValueError, match='SQL index content changed'):
        batch.check(cohort.config)


def test_admission_rejects_foreign_source_before_worker(cohort: Cohort) -> None:
    path = cohort.inputs.directory / cohort.inputs.rows[0]['package']
    package = read_json(path)
    package['program']['metadata']['source']['player'] = 'foreign'
    package['ir_sha256'] = digest(package['program'])
    package['verification']['key'] = verification_key(package['program'], {})
    write_json(path, package)
    report = batch.run(cohort.config)
    assert report['summary']['failed'] == report['summary']['succeeded'] == 1
    assert cohort.calls == ['b']
    assert 'source grouping' in report['rows'][0]['error']


@pytest.mark.parametrize('damage', ['command', 'order', 'incomplete'])
def test_bad_native_results_are_atomic_terminal_failures(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch, damage: str,
) -> None:
    original = cohort.replay

    def broken(job_path: Path, *, timeout: float, stopping: threading.Event,
               stream: socket.socket) -> None:
        data = cohort.payload(job_path)
        if damage == 'command':
            data['result']['records'][0]['command']['action'] = 'invalid'
        elif damage == 'order':
            data['result']['records'][0]['order'] = 9
        else:
            data['result']['operation_completed'] = False
        send_payload(stream, data)

    monkeypatch.setattr(batch, 'run_worker', broken)
    report = batch.run(cohort.config)
    assert report['complete'] and report['summary']['failed'] == 2
    assert all(row['error'] for row in report['rows'])
    assert len(cohort.calls) == 2
    assert batch.run(cohort.config, resume=True)['summary']['failed'] == 2
    assert len(cohort.calls) == 2
    monkeypatch.setattr(batch, 'run_worker', original)
    assert batch.run(cohort.config)['summary']['succeeded'] == 2
    assert len(cohort.calls) == 4


@pytest.mark.parametrize('resume', [False, True])
def test_interrupted_finalization_reuses_committed_sqlite_trajectories(
    cohort: Cohort, resume: bool,
) -> None:
    def interrupt(event: dict[str, Any]) -> None:
        if event['phase'] == 'finalizing':
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        batch.run(cohort.config, on_progress=interrupt)
    assert not store.status(cohort.config.output)['complete']
    with store.connect(cohort.config.output) as connection:
        staged = [store.entry_from_item(item) for item in store.records(connection)]
    assert len(staged) == 2
    blobs = sql_blobs(cohort.config.output)
    assert set(blobs) == {entry.identity for entry in staged}
    assert all(entry.storage == 'sqlite' and entry.vocabulary_fingerprint is None
               for entry in staged)
    assert not list(cohort.config.output.glob('*.stage.*'))
    assert not list(cohort.config.output.glob('*.jsonl.gz'))
    for entry in staged:
        cache.verify_entry(cohort.config.output, entry)
    with pytest.raises(ValueError, match='not finalized'):
        load_dataset(cohort.config.output)
    report = batch.run(cohort.config, resume=resume)
    assert report['complete'] and report['summary']['reused'] == 2
    assert sorted(cohort.calls) == ['a', 'b']
    assert sql_blobs(cohort.config.output) == blobs
    assert not list(cohort.config.output.glob('*.stage.*'))
    assert len(list(load_dataset(cohort.config.output).trajectories)) == 2


def test_sqlite_pipeline_never_compresses_or_reconstructs_full_steps_during_finalization(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch,
) -> None:
    phases: list[str] = []

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail('the SQLite pipeline must not compress or reconstruct full steps to finalize')

    with monkeypatch.context() as finalization:
        finalization.setattr(gzip, 'GzipFile', forbidden)
        finalization.setattr(gzip, 'compress', forbidden)
        finalization.setattr(cache, 'write_trajectory', forbidden)

        def observe(event: dict[str, Any]) -> None:
            if event['phase'] != 'finalizing' or phases:
                return
            phases.append(event['phase'])
            assert not list(cohort.config.output.glob('*.jsonl.gz'))
            assert {path.name for path in cohort.config.output.iterdir()} == {
                '.preprocessing.lock', store.DATABASE_NAME,
                *[path.name for path in cohort.config.output.glob('.preprocess-work-*')],
            }
            finalization.setattr(cache, '_read_trajectory', forbidden)
            finalization.setattr(SceneInput, 'from_dict', forbidden)

        assert batch.run(cohort.config, on_progress=observe)['complete']
    assert phases == ['finalizing']
    assert len(cohort.calls) == 2
    assert not list(cohort.config.output.glob('*.stage.*'))
    assert len(list(load_dataset(cohort.config.output).trajectories)) == 2


def test_interrupt_after_one_packed_entry_resumes_idempotently(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = batch._publish
    calls = 0

    def interrupt(directory: Path, item: dict[str, Any], staged: bytes | None = None) -> None:
        nonlocal calls
        if item.get('entry', {}).get('vocabulary_fingerprint') is not None:
            calls += 1
            if calls == 2:
                raise KeyboardInterrupt
        original(directory, item, staged)

    monkeypatch.setattr(batch, '_publish', interrupt)
    with pytest.raises(KeyboardInterrupt):
        batch.run(cohort.config)
    with store.connect(cohort.config.output) as connection:
        entries = [store.entry_from_item(item) for item in store.records(connection)]
        vocabulary = store.metadata(connection)['vocabulary']
    assert all(entry.storage == 'sqlite' for entry in entries)
    packed = next(entry for entry in entries if entry.vocabulary_fingerprint is not None)
    staged_entry = next(entry for entry in entries if entry.vocabulary_fingerprint is None)
    blobs = sql_blobs(cohort.config.output)
    assert not list(cohort.config.output.glob('*.stage.*'))
    with pytest.raises(ValueError, match='not finalized'):
        load_dataset(cohort.config.output)
    monkeypatch.setattr(batch, '_publish', original)
    report = batch.run(cohort.config, resume=True)
    assert report['complete'] and report['summary']['reused'] == 2
    assert len(cohort.calls) == 2
    with store.connect(cohort.config.output) as connection:
        resumed = [store.entry_from_item(item) for item in store.records(connection)]
        assert store.metadata(connection)['vocabulary'] == vocabulary
        assert connection.execute('SELECT COUNT(*) FROM trajectory_vocabularies').fetchone()[0] == 1
    assert {entry.identity for entry in resumed} == {packed.identity, staged_entry.identity}
    assert {entry.identity: entry.sha256 for entry in resumed} == {
        entry.identity: entry.sha256 for entry in entries
    }
    assert sql_blobs(cohort.config.output) == blobs
    assert not list(cohort.config.output.glob('*.stage.*'))
    assert not list(cohort.config.output.glob('*.jsonl.gz'))
    assert len(list(load_dataset(cohort.config.output).trajectories)) == 2


def test_successful_sql_blob_is_committed_before_the_next_source_starts(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch,
) -> None:
    committed: list[str] = []

    def produce(job_path: Path, *, timeout: float, stopping: threading.Event,
                stream: socket.socket) -> None:
        if cohort.calls:
            with store.connect(cohort.config.output) as connection:
                successes = [item for item in store.records(connection)
                             if item['state'] == 'succeeded']
            assert len(successes) == 1
            entry = store.entry_from_item(successes[0])
            assert entry.storage == 'sqlite' and entry.vocabulary_fingerprint is None
            cache.verify_entry(cohort.config.output, entry)
            committed.append(entry.run_hash)
        cohort.replay(job_path, timeout=timeout, stopping=stopping, stream=stream)

    monkeypatch.setattr(batch, 'run_worker', produce)
    assert batch.run(replace(cohort.config, workers=1))['summary']['succeeded'] == 2
    assert committed == ['a']
    assert not list(cohort.config.output.glob('*.jsonl.gz'))


def test_sql_blob_and_success_row_roll_back_together_if_publication_fails(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch,
) -> None:
    put = store.put
    attempted: list[cache.CacheEntry] = []

    def fail_after_status_write(connection: sqlite3.Connection, item: dict[str, Any]) -> None:
        put(connection, item)
        if item['state'] == 'succeeded':
            attempted.append(store.entry_from_item(item))
            raise ValueError('fixture SQL publication failure')

    with monkeypatch.context() as publication:
        publication.setattr(store, 'put', fail_after_status_write)
        with pytest.raises(ValueError, match='fixture SQL publication failure'):
            batch.run(replace(cohort.config, workers=1))
    assert len(attempted) == 1
    with store.connect(cohort.config.output) as connection:
        assert all(item['state'] == 'pending' and item['entry'] is None
                   for item in store.records(connection))
    with pytest.raises(ValueError):
        cache.verify_entry(cohort.config.output, attempted[0])
    assert not sql_blobs(cohort.config.output)
    assert not list(cohort.config.output.glob('*.jsonl.gz'))


def test_committed_payloads_are_released_before_global_finalization(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch,
) -> None:
    prepare = batch._prepare
    prepared_objects: list[weakref.ReferenceType[batch.PreparedTrajectory]] = []

    def observe_prepare(task: batch.Task, stream: socket.socket,
                        output: Path) -> batch.PreparedTrajectory:
        prepared = prepare(task, stream, output)
        assert isinstance(prepared.staged, bytes) and prepared.staged
        prepared_objects.append(weakref.ref(prepared))
        return prepared

    def observe_progress(event: dict[str, Any]) -> None:
        if event['phase'] == 'finalizing':
            assert len(prepared_objects) == 2
            assert all(reference() is None for reference in prepared_objects)

    monkeypatch.setattr(batch, '_prepare', observe_prepare)
    assert batch.run(cohort.config, on_progress=observe_progress)['complete']


@pytest.mark.parametrize('damage', ['missing', 'corrupt'])
@pytest.mark.parametrize('resume', [False, True])
def test_corrupted_sql_blobs_fail_on_read_without_implicit_scans_or_repair(
    cohort: Cohort, damage: str, resume: bool,
) -> None:
    batch.run(cohort.config)
    with store.connect(cohort.config.output, readonly=False) as connection:
        entry = store.entry_from_item(store.records(connection)[0])
        if damage == 'missing':
            connection.execute('DELETE FROM trajectory_blobs WHERE identity=?', (entry.identity,))
        else:
            connection.execute('UPDATE trajectory_blobs SET content=? WHERE identity=?',
                               (b'corrupt', entry.identity))
    damaged = sql_blobs(cohort.config.output)
    dataset = load_dataset(cohort.config.output)
    assert dataset.train == (0, 1) and dataset.validation == ()
    with pytest.raises(ValueError):
        dataset.trajectories[0]
    # Derived reuse checks the source row and length, without scanning its body.
    with pytest.raises(ValueError, match='metadata or length mismatch'):
        batch.run(cohort.config, resume=resume)
    assert len(cohort.calls) == 2
    assert sql_blobs(cohort.config.output) == damaged
    with pytest.raises(ValueError):
        load_dataset(cohort.config.output).trajectories[0]


@pytest.mark.parametrize('damage', ['snapshot', 'dotnet', 'package', 'prefix', 'catalog', 'version'])
def test_changed_identity_is_rejected_on_resume(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch, damage: str,
) -> None:
    catalog = cohort.config.output.parent / 'catalog.json'
    if damage == 'catalog':
        catalog.write_text(json.dumps(dict(schema='autospire-catalog-v1', game_build='24724944', categories={})))
        cohort.config = replace(cohort.config, catalog=catalog)
    batch.run(cohort.config)
    if damage == 'snapshot':
        (cohort.snapshot / 'engine/fixture.bin').write_text('changed')
    elif damage == 'dotnet':
        run = read_json(cohort.inputs.directory / 'run.json')
        run['inputs']['input_fingerprints'][str(Path(sys.executable).resolve())] = '0' * 64
        write_json(cohort.inputs.directory / 'run.json', run)
    elif damage == 'package':
        path = cohort.inputs.directory / cohort.inputs.rows[0]['package']
        payload = read_json(path)
        payload['note'] = 'changed'
        write_json(path, payload)
    elif damage == 'prefix':
        cohort.config = replace(cohort.config, include_prefixes=False)
    elif damage == 'catalog':
        catalog.write_text(catalog.read_text() + '\n')
    else:
        original = store.versions()
        monkeypatch.setattr(store, 'versions', lambda: dict(original, changed=True))
    with pytest.raises(ValueError, match='changed|unchanged|identity|versions'):
        batch.run(cohort.config, resume=True)
    assert len(cohort.calls) == 2


def test_native_retained_path_discards_only_abandoned_intervals(cohort: Cohort) -> None:
    record = json.loads((cohort.inputs.directory / 'a.records.json').read_bytes())[0]
    records = [dict(record, order=0), dict(kind='capture', name='save', order=1),
               dict(record, order=2, abandoned=True, observation={'bad': 'discarded'}),
               dict(kind='restore', name='save', order=3), dict(record, order=4)]
    steps, orders = validated_trace_steps(dict(run_hash='a', ascension=0), records)
    assert len(steps) == 2 and orders == [0, 4]
    records[-1]['command'] = dict(cmd='replay_action', action='invalid', args={})
    with pytest.raises(ValueError, match='trajectory a'):
        validated_trace_steps(dict(run_hash='a', ascension=0), records)


def test_sql_errors_are_readable_boundaries(tmp_path: Path) -> None:
    config = PreprocessConfig((tmp_path / 'missing',), tmp_path / 'prepared')
    with pytest.raises(ValueError, match='SQL replay batch'):
        batch.check(config)
    with pytest.raises(ValueError, match='preprocessing database'):
        store.status(config.output)


def test_index_corruption_and_preprocessing_versions_are_rejected(cohort: Cohort) -> None:
    batch.run(cohort.config)
    with sqlite3.connect(cohort.config.output / store.DATABASE_NAME) as connection:
        connection.execute("UPDATE trajectories SET row='{}' WHERE run_hash='a'")
    with pytest.raises(ValueError, match='SQL index content'):
        load_dataset(cohort.config.output)


def test_real_frozen_subprocess_executes_once_without_digest_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from game.runtime import OUTPUT_DIRECTORY, REQUIRED_RUNTIME_FILES
    from replay.runtime import identities, prepare_snapshot, verification_identity

    cohort = make_cohort(tmp_path)
    engine = tmp_path / 'protocol-engine'
    for relative in REQUIRED_RUNTIME_FILES:
        path = engine / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{}' if path.suffix == '.json' else 'fixture')
    frame = json.loads((cohort.inputs.directory / 'a.records.json').read_bytes())[0]['observation']
    frame['autospire']['state'] = {key: value for key, value in frame.items() if key != 'autospire'}
    # This executable speaks the actual EngineClient wire protocol; no production engine is used.
    launches = tmp_path / 'engine-launches.txt'
    script = '''import json, sys, uuid
from pathlib import Path
with Path(LAUNCHES).open('a') as stream: stream.write('launch' + chr(10))
frame = json.loads(FRAME)
frame['autospire']['state']['fixture_nonce'] = uuid.uuid4().hex
frame['replay_operation'] = dict(executed=True, completed=True, finished_combats=0)
print(json.dumps(dict(type='ready', replay_execution_version=1)), flush=True)
for line in sys.stdin:
    command = json.loads(line)
    if command['cmd'] == 'quit':
        break
    print(json.dumps(frame), flush=True)
'''.replace('FRAME', repr(json.dumps(frame))).replace('LAUNCHES', repr(str(launches)))
    entry = engine / OUTPUT_DIRECTORY / 'Sts2Headless.dll'
    entry.write_text(script)
    dotnet = Path(sys.executable).resolve()
    monkeypatch.setenv('AUTOSPIRE_DOTNET', str(dotnet))
    versions = identities(engine, dotnet=dotnet)
    snapshot = prepare_snapshot(tmp_path / 'frozen', engine)
    before = validate_snapshot(snapshot)
    for row in cohort.inputs.rows:
        package_path = cohort.inputs.directory / row['package']
        package = read_json(package_path)
        package['verification'].update(identity=verification_identity(versions),
            key=verification_key(package['program'], versions), digest='not-a-current-digest')
        write_json(package_path, package)
    run = read_json(cohort.inputs.directory / 'run.json')
    run.update(snapshot=str(snapshot), identities=versions)
    write_json(cohort.inputs.directory / 'run.json', run)
    cohort.config = replace(cohort.config, timeout=15)
    report = batch.run(cohort.config)
    assert report['summary']['succeeded'] == 2, report
    assert report['complete'] and report['summary']['failed'] == 0
    assert launches.read_text().splitlines() == ['launch', 'launch']
    for row in report['rows']:
        proof = row['provenance']['export_verification']
        assert proof['passes'] == 1
        assert proof['replay_status'] == 'completed'
        assert proof['verification_status'] == 'not_run'
        assert 'digest' not in proof
    assert [len(trajectory) for trajectory in load_dataset(cohort.config.output).trajectories] == [1, 1]
    assert validate_snapshot(snapshot) == before
    assert not list(cohort.config.output.glob('.preprocess-work-*'))
    assert batch.run(cohort.config, resume=True)['summary']['reused'] == 2


def test_transport_timeout_kills_worker_and_descendant_group(tmp_path: Path) -> None:
    import os
    import time

    # A tiny frozen playback stand-in isolates process ownership from the native protocol test.
    files = {
        'replay/__init__.py': '', 'replay/playback/__init__.py': '',
        'replay/runtime.py': 'def identities(*a, **k): return {}\ndef verification_identity(v): return v\n',
        'replay/package.py': "def read_package(p): return {'program': {}, 'verification': {'identity': {}}}\n",
        'replay/playback/execution.py': '''import os, subprocess, sys, time
from pathlib import Path
def visible(frame): return frame
def replay_program(*args, **kwargs):
    process = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    Path('descendant.pid').write_text(str(process.pid))
    time.sleep(30)
''',
    }
    hashes = {'snapshot/src/' + key: hashlib.sha256(value.encode()).hexdigest() for key, value in files.items()}
    snapshot = tmp_path / digest(hashes)
    for name, content in files.items():
        path = snapshot / 'snapshot/src' / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    (snapshot / 'snapshot.json').write_text(json.dumps(hashes))
    package = tmp_path / 'package.json'
    package.write_text('{}')
    dotnet = Path(sys.executable).resolve()
    job = tmp_path / 'job.json'
    job.write_text(json.dumps(dict(snapshot=str(snapshot), snapshot_identity=snapshot.name,
        dotnet=str(dotnet), dotnet_sha256=file_hash(dotnet), identities={}, package=str(package),
        package_sha256=file_hash(package), timeout=1)))
    reader, writer = socket.socketpair()
    with reader, writer, pytest.raises(TimeoutError, match='timeout'):
        run_worker(job, timeout=1, stopping=threading.Event(), stream=writer)
    pid = int((tmp_path / 'descendant.pid').read_text())
    # The group kill may briefly leave a zombie until the OS reaps it.
    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            break
        time.sleep(.02)
    else:
        import subprocess
        result = subprocess.run(['ps', '-o', 'stat=', '-p', str(pid)], capture_output=True, text=True)
        assert 'Z' in result.stdout or not result.stdout


def test_new_run_retries_failures_and_reuses_sql_blob_with_expanded_vocabulary(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch,
) -> None:
    records_path = cohort.inputs.directory / 'b.records.json'
    records = json.loads(records_path.read_bytes())
    records[0]['observation']['autospire']['cards'][0]['kind'] = 'CARD.PREPROCESS_EXTRA'
    records[0]['after']['autospire']['cards'][0]['kind'] = 'CARD.PREPROCESS_EXTRA'
    records_path.write_text(json.dumps(records))

    def fail_b(job_path: Path, *, timeout: float, stopping: threading.Event,
               stream: socket.socket) -> None:
        cohort.replay(job_path, timeout=timeout, stopping=stopping, stream=stream)
        job = json.loads(job_path.read_bytes())
        if read_json(Path(job['package']))['program']['metadata']['source']['id'] == 'b':
            raise ValueError('fixture native launch failure')

    monkeypatch.setattr(batch, 'run_worker', fail_b)
    first = batch.run(cohort.config)
    assert first['summary']['succeeded'] == first['summary']['failed'] == 1
    with store.connect(cohort.config.output) as connection:
        old_vocabulary = store.metadata(connection)['vocabulary_fingerprint']
        old_entry = next(item for item in store.records(connection) if item['state'] == 'succeeded')['entry']
    old_blob = sql_blobs(cohort.config.output)[old_entry['identity']]
    assert batch.run(cohort.config, resume=True)['summary']['failed'] == 1
    assert len(cohort.calls) == 2
    monkeypatch.setattr(batch, 'run_worker', cohort.replay)
    second = batch.run(cohort.config)
    assert second['summary']['reused'] == 1 and second['summary']['succeeded'] == 2
    assert len(cohort.calls) == 3
    dataset = load_dataset(cohort.config.output)
    assert dataset.vocabulary.fingerprint() != old_vocabulary
    with store.connect(cohort.config.output) as connection:
        reused_entry = next(item for item in store.records(connection)
                            if item['run_hash'] == old_entry['run_hash'])['entry']
    assert reused_entry['identity'] == old_entry['identity']
    assert reused_entry['sha256'] == old_entry['sha256']
    assert sql_blobs(cohort.config.output)[old_entry['identity']] == old_blob
    assert reused_entry['vocabulary_fingerprint'] == dataset.vocabulary.fingerprint()
    assert not list(cohort.config.output.glob('*.jsonl.gz'))
    assert all(isinstance(step, ArrayTraceStep) and
               step.array_scene.vocabulary_fingerprint == dataset.vocabulary.fingerprint()
               for steps in dataset.trajectories for step in steps)


def test_lock_prevents_concurrent_writers(cohort: Cohort) -> None:
    import fcntl

    cohort.config.output.mkdir()
    with (cohort.config.output / '.preprocessing.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match='locked'):
            batch.run(cohort.config)
    assert not cohort.calls


def test_streaming_slots_never_exceed_worker_limit_or_write_raw_results(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import time

    original = batch._prepare
    outstanding: list[int] = []

    def slow_prepare(task: batch.Task, stream: socket.socket, output: Path) -> batch.PreparedTrajectory:
        # Give an eager queue time to export the entire tiny cohort before admission.
        time.sleep(.05)
        outstanding.append(len(list(output.glob('.preprocess-work-*/*/job.json'))))
        assert not list(output.glob('.preprocess-work-*/*/result.json'))
        return original(task, stream, output)

    monkeypatch.setattr(batch, '_prepare', slow_prepare)
    assert batch.run(replace(cohort.config, workers=1))['summary']['succeeded'] == 2
    assert outstanding == [1, 1]


@pytest.mark.parametrize('damage', ['truncated', 'deflate'])
def test_bad_source_compression_is_isolated_to_its_source(cohort: Cohort, damage: str) -> None:
    import gzip

    compressed = gzip.compress(b'fixture')
    broken = compressed[:8] if damage == 'truncated' else compressed[:10] + b'\xff' * 20
    with sqlite3.connect(cohort.inputs.database) as connection:
        connection.execute("UPDATE journals SET compressed=? WHERE run_hash='a'", (broken,))
    report = batch.run(cohort.config)
    assert report['summary']['failed'] == report['summary']['succeeded'] == 1
    assert cohort.calls == ['b']
    assert report['rows'][0]['error']


def test_check_reports_source_progress_without_creating_outputs(cohort: Cohort) -> None:
    events: list[dict[str, Any]] = []
    report = batch.check(cohort.config, on_progress=events.append)
    checking = [event for event in events if event['total'] is not None]
    assert checking[0]['completed'] == 0
    assert checking[-1]['completed'] == checking[-1]['total'] == 2
    assert all(event['phase'] == 'checking' for event in events)
    assert report['summary']['eligible'] == 2
    assert not cohort.config.output.exists()


def test_legacy_arrays_reuse_admitted_evidence_and_convert_trace_lengths(cohort: Cohort) -> None:
    batch.run(cohort.config)
    calls = len(cohort.calls)
    with store.connect(cohort.config.output, readonly=False) as connection:
        meta = store.metadata(connection)
        versions = meta['versions']
        versions.pop('source_validation')
        versions['validation'] = '0' * 64
        versions['preprocessing']['implementation'] = 'f' * 64
        for item in store.records(connection):
            entry = item['entry']
            if entry is not None:
                entry.pop('trace_layout', None)
                entry['trace_tokens'] = 999
                connection.execute('UPDATE trajectories SET entry=? WHERE run_hash=?',
                                   (store.encode(entry), item['run_hash']))
        from training.preprocessing.loading import index_fingerprint
        store.set_metadata(connection, dict(versions=versions,
            index_fingerprint=index_fingerprint(store.records(connection))))
    dataset = load_dataset(cohort.config.output)
    assert dataset.trace_lengths == (1, 1)
    assert dataset.train == (0, 1) and dataset.validation == ()
    assert len(cohort.calls) == calls


@pytest.mark.parametrize('field', [
    'format', 'actions', 'scene', 'prepared', 'semantics', 'reference_layout',
])
def test_array_reuse_rejects_changed_input_semantics(
    cohort: Cohort, field: str,
) -> None:
    batch.run(cohort.config)
    with store.connect(cohort.config.output, readonly=False) as connection:
        versions = store.metadata(connection)['versions']
        versions['preprocessing'][field] = 'changed'
        store.set_metadata(connection, dict(versions=versions))
    with pytest.raises(ValueError, match='versions changed'):
        load_dataset(cohort.config.output)


@pytest.mark.parametrize('field', ['implementation', 'reference_layout'])
def test_array_reuse_preserves_source_fingerprint_metadata(
    cohort: Cohort, field: str,
) -> None:
    batch.run(cohort.config)
    expected = load_dataset(cohort.config.output)
    with store.connect(cohort.config.output, readonly=False) as connection:
        versions = store.metadata(connection)['versions']
        versions['preprocessing'][field] = '0' * 64
        store.set_metadata(connection, dict(versions=versions))
    database = cohort.config.output / store.DATABASE_NAME
    provenance = database.read_bytes()
    actual = load_dataset(cohort.config.output)
    assert actual.fingerprint == expected.fingerprint
    assert actual.trace_lengths == expected.trace_lengths
    assert database.read_bytes() == provenance


@pytest.mark.parametrize('field', ['validation', 'source_validation'])
@pytest.mark.parametrize('value', ['', 'z' * 64, None])
def test_array_reuse_rejects_malformed_source_provenance(
    cohort: Cohort, field: str, value: object,
) -> None:
    batch.run(cohort.config)
    with store.connect(cohort.config.output, readonly=False) as connection:
        versions = store.metadata(connection)['versions']
        versions[field] = value
        store.set_metadata(connection, dict(versions=versions))
    with pytest.raises(ValueError, match='versions changed'):
        load_dataset(cohort.config.output)


@pytest.mark.parametrize('module', [
    'training/data/replay.py', 'training/data/dataset.py',
    'game/actions.py', 'game/action_structure.py', 'game/observation.py',
    'game/wire.py', 'game/number_schema.py', 'encoding/scene_input.py',
    'training/preprocessing/worker.py', 'training/preprocessing/batch.py',
    'training/preprocessing/runtime.py',
])
@pytest.mark.parametrize('legacy', [False, True])
def test_array_reuse_preserves_fingerprints_after_validator_source_changes(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch, module: str, legacy: bool,
) -> None:
    batch.run(cohort.config)
    if legacy:
        with store.connect(cohort.config.output, readonly=False) as connection:
            versions = store.metadata(connection)['versions']
            versions.pop('source_validation')
            store.set_metadata(connection, dict(versions=versions))
    expected = load_dataset(cohort.config.output)
    before = (cohort.config.output / store.DATABASE_NAME).read_bytes()
    original_version = store.source_validation_version()
    changed_path = Path(__file__).resolve().parents[3] / 'src' / module
    read_bytes = Path.read_bytes

    def changed_source(path: Path) -> bytes:
        content = read_bytes(path)
        return content + b'\n# validator changed\n' if path == changed_path else content

    # Exercise versioning against a filesystem-content change while preserving
    # declared schemas and avoiding edits to the shared source tree.
    monkeypatch.setattr(Path, 'read_bytes', changed_source)
    assert store.source_validation_version() == original_version
    actual = load_dataset(cohort.config.output)
    assert actual.fingerprint == expected.fingerprint
    assert actual.trace_lengths == expected.trace_lengths
    assert len(read_manifest(cohort.config.output)['runs']) == 2
    assert (cohort.config.output / store.DATABASE_NAME).read_bytes() == before


def test_legacy_conversion_reuses_lengths_and_preserves_validator_provenance(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from training.preprocessing.loading import index_fingerprint, read_manifest

    batch.run(cohort.config)
    with store.connect(cohort.config.output, readonly=False) as connection:
        versions = store.metadata(connection)['versions']
        versions.pop('source_validation')
        for item in store.records(connection):
            entry = item['entry']
            if entry is not None:
                entry.pop('trace_layout', None)
                connection.execute('UPDATE trajectories SET entry=? WHERE run_hash=?',
                                   (store.encode(entry), item['run_hash']))
        store.set_metadata(connection, dict(versions=versions,
            index_fingerprint=index_fingerprint(store.records(connection))))
    database = cohort.config.output / store.DATABASE_NAME
    before = database.read_bytes()
    first = load_dataset(cohort.config.output)
    assert database.read_bytes() == before
    assert first.trace_lengths == (1, 1)
    sidecar = cohort.config.output / 'interleaved-training-index.json'
    provenance = sidecar.read_bytes()
    original_version = store.source_validation_version()

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail('converted length reuse must not read or decompress trajectory blobs')

    monkeypatch.setattr(sql_cache, '_load_sql_entry', forbidden)
    second = load_dataset(cohort.config.output)
    assert second.trace_lengths == first.trace_lengths
    assert second.fingerprint == first.fingerprint

    changed_path = Path(__file__).resolve().parents[3] / 'src/training/data/dataset.py'
    read_bytes = Path.read_bytes

    def changed_source(path: Path) -> bytes:
        content = read_bytes(path)
        return content + b'\n# continuity validator changed\n' if path == changed_path else content

    monkeypatch.setattr(Path, 'read_bytes', changed_source)
    assert store.source_validation_version() == original_version
    loaded = load_dataset(cohort.config.output)
    assert loaded.fingerprint == first.fingerprint
    assert loaded.trace_lengths == first.trace_lengths
    assert len(read_manifest(cohort.config.output)['runs']) == 2
    assert sidecar.read_bytes() == provenance
    assert database.read_bytes() == before


def test_legacy_conversion_rejects_a_changed_source_binding(cohort: Cohort) -> None:
    from training.preprocessing.loading import index_fingerprint

    batch.run(cohort.config)
    with store.connect(cohort.config.output, readonly=False) as connection:
        versions = store.metadata(connection)['versions']
        versions.pop('source_validation')
        store.set_metadata(connection, dict(versions=versions))
    load_dataset(cohort.config.output)
    with store.connect(cohort.config.output, readonly=False) as connection:
        for item in store.records(connection):
            row = dict(item['row'], player_group='changed-player')
            connection.execute('UPDATE trajectories SET row=? WHERE run_hash=?',
                               (store.encode(row), item['run_hash']))
        store.set_metadata(connection, dict(
            index_fingerprint=index_fingerprint(store.records(connection))))
    with pytest.raises(ValueError, match='source binding changed'):
        load_dataset(cohort.config.output)


@pytest.mark.parametrize('damage', [
    'format', 'trace_layout', 'checksum', 'source_index', 'vocabulary',
    'length_count', 'length_value', 'length_type', 'source_validation',
])
def test_legacy_conversion_rejects_corrupt_sidecar(cohort: Cohort, damage: str) -> None:
    batch.run(cohort.config)
    with store.connect(cohort.config.output, readonly=False) as connection:
        versions = store.metadata(connection)['versions']
        versions.pop('source_validation')
        store.set_metadata(connection, dict(versions=versions))
    load_dataset(cohort.config.output)
    path = cohort.config.output / 'interleaved-training-index.json'
    payload = json.loads(path.read_bytes())
    payload.pop('sha256')
    if damage in ('format', 'trace_layout'):
        payload[damage] = 'unknown-future-schema'
    elif damage in ('source_index', 'vocabulary'):
        payload[damage] = '0' * 64
    elif damage == 'length_count':
        payload['lengths'].pop()
    elif damage == 'length_value':
        payload['lengths'][0] = 0
    elif damage == 'length_type':
        payload['lengths'][0] = True
    elif damage == 'source_validation':
        payload[damage] = 'not-a-source-fingerprint'
    checksum = hashlib.sha256(cache._json(payload)).hexdigest()
    path.write_bytes(cache._json(dict(payload, sha256='0' * 64 if damage == 'checksum' else checksum)))
    damaged = path.read_bytes()
    for reader in (load_dataset, read_manifest):
        with pytest.raises(ValueError, match='invalid interleaved-training conversion index'):
            reader(cohort.config.output)
    assert path.read_bytes() == damaged


def test_derived_only_uses_finalized_arrays_without_sources(cohort: Cohort) -> None:
    batch.run(cohort.config)
    before = sql_blobs(cohort.config.output)
    shutil.rmtree(cohort.config.output / 'derived')
    shutil.rmtree(cohort.inputs.directory)
    shutil.rmtree(cohort.snapshot)
    config = replace(cohort.config, batches=(), derived_only=True)
    checked = batch.check(config)
    assert checked['derived'] == dict(built=0, reused=0, missing=2, total=2)
    first = batch.run(config)
    assert first['derived'] == dict(built=2, reused=0, missing=0, total=2)
    second = batch.run(config, resume=True)
    assert second['derived'] == dict(built=0, reused=2, missing=0, total=2)
    assert sql_blobs(cohort.config.output) == before
    assert len(cohort.calls) == 2
    assert all(step.cached_map is not None for trajectory in load_dataset(config.output).trajectories
               for step in trajectory if isinstance(step, ArrayTraceStep))


def test_interleaved_resource_index_preserves_old_sidecar_and_sql(cohort: Cohort) -> None:
    from training.preprocessing.loading import index_fingerprint

    batch.run(cohort.config)
    with store.connect(cohort.config.output, readonly=False) as connection:
        for item in store.records(connection):
            entry = item['entry']
            if entry is not None:
                entry['trace_layout'] = 'fused-decision-v1'
                entry['trace_tokens'] = 1
                connection.execute('UPDATE trajectories SET entry=? WHERE run_hash=?',
                                   (store.encode(entry), item['run_hash']))
        store.set_metadata(connection, dict(
            index_fingerprint=index_fingerprint(store.records(connection))))
    old = cohort.config.output / 'fused-decision-index.json'
    old.write_text('historical index preserved verbatim\n')
    database = cohort.config.output / store.DATABASE_NAME
    before = database.read_bytes()
    result = load_dataset(cohort.config.output)
    assert result.trace_lengths == (1, 1)
    assert database.read_bytes() == before
    assert old.read_text() == 'historical index preserved verbatim\n'
    new = json.loads((cohort.config.output / 'interleaved-training-index.json').read_bytes())
    assert new['trace_layout'] == 'interleaved-training-v1'
    assert load_dataset(cohort.config.output).trace_lengths == result.trace_lengths
