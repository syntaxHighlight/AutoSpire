"""Exercise production spawn workers, coordinator publication and cancellation."""

import json
import multiprocessing
import os
import shutil
import socket
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from encoding.vocabulary import Vocabulary
from tests.training.preprocessing.test_core import make_cohort, sql_blobs
from training.data.cache import CacheEntry
from training.preprocessing import batch, store
from training.preprocessing.loading import load_dataset


def _wait_for(path: Path) -> None:
    deadline = time.monotonic() + 15
    while not path.exists():
        if time.monotonic() > deadline:
            raise RuntimeError(f'parallel peer never started: {path.name}')
        time.sleep(.01)


def _forbid_sql(*args: object, **kwargs: object) -> None:
    raise AssertionError('training subprocess must not publish SQL')


def _overlap(output: Path, stage: str, key: str) -> None:
    store.put = _forbid_sql
    batch._publish = _forbid_sql
    path = output / f'{stage}-{key}.started'
    started = time.monotonic()
    path.write_text(str(os.getpid()))
    _wait_for(output / f'{stage}-{"b" if key == "a" else "a"}.started')
    # Actual Python CPU work, after both processes have entered the same stage.
    cpu_started = time.process_time()
    while time.process_time() - cpu_started < .1:
        sum(index * index for index in range(1000))
    (output / f'{stage}-{key}.json').write_text(json.dumps(dict(
        pid=os.getpid(), started=started, ended=time.monotonic(),
        raw_results=len(list(output.glob('.preprocess-work-*/*/result.json'))))))


def _observed_prepare(task: batch.Task, result: socket.socket, output: Path) -> batch.PreparedTrajectory:
    _overlap(output, 'prepare', task.item['run_hash'])
    prepared = batch._prepare(task, result, output)
    assert prepared.entry.storage == 'sqlite'
    assert prepared.entry.vocabulary_fingerprint is None
    assert isinstance(prepared.staged, bytes) and prepared.staged
    return prepared


def _observed_pack(output: Path, entry: CacheEntry, vocabulary: Vocabulary,
                   data_jit: str = 'off') -> CacheEntry:
    assert entry.storage == 'sqlite'
    _overlap(output, 'pack', entry.run_hash)
    packed = batch._pack(output, entry, vocabulary, data_jit)
    assert packed.storage == 'sqlite'
    assert packed.vocabulary_fingerprint == vocabulary.fingerprint()
    return packed


def _pause_second(output: Path, stage: str, key: str) -> None:
    if key == 'b':
        (output / f'{stage}-blocked.pid').write_text(str(os.getpid()))
        time.sleep(30)
    else:
        _wait_for(output / f'{stage}-blocked.pid')


def _blocked_prepare(task: batch.Task, result: socket.socket, output: Path) -> batch.PreparedTrajectory:
    _pause_second(output, 'prepare', task.item['run_hash'])
    return batch._prepare(task, result, output)


def _blocked_pack(output: Path, entry: CacheEntry, vocabulary: Vocabulary,
                  data_jit: str = 'off') -> CacheEntry:
    _pause_second(output, 'pack', entry.run_hash)
    return batch._pack(output, entry, vocabulary, data_jit)


def _bounded_prepare(task: batch.Task, result: socket.socket, output: Path) -> batch.PreparedTrajectory:
    assert not list(output.glob('.preprocess-work-*/*/result.json'))
    count = len(list(output.glob('.preprocess-work-*/*/job.json')))
    (output / f'backlog-{task.item["run_hash"]}').write_text(str(count))
    return batch._prepare(task, result, output)


def _assert_no_owned_children(before: set[int | None]) -> None:
    assert {process.pid for process in multiprocessing.active_children()} <= before


def test_production_converts_and_packs_in_overlapping_spawn_processes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cohort = make_cohort(tmp_path)
    before = {process.pid for process in multiprocessing.active_children()}
    monkeypatch.setattr(batch, 'run_worker', cohort.replay)
    monkeypatch.setattr(batch, '_prepare', _observed_prepare)
    monkeypatch.setattr(batch, '_pack', _observed_pack)
    publish = batch._publish
    publication_pids: list[int] = []

    def publish_in_coordinator(output: Path, item: dict[str, Any],
                               staged: bytes | None = None) -> None:
        publication_pids.append(os.getpid())
        publish(output, item, staged)

    monkeypatch.setattr(batch, '_publish', publish_in_coordinator)
    report = batch.run(cohort.config)
    assert report['complete'] and report['summary']['succeeded'] == 2
    assert publication_pids == [os.getpid()] * 4
    for stage in ('prepare', 'pack'):
        spans = [json.loads((cohort.config.output / f'{stage}-{key}.json').read_bytes())
                 for key in ('a', 'b')]
        assert len({span['pid'] for span in spans}) == 2
        assert all(span['pid'] != os.getpid() for span in spans)
        assert max(span['started'] for span in spans) < min(span['ended'] for span in spans)
        assert all(span['raw_results'] == 0 for span in spans)
    assert all(row['provenance']['export_verification']['mode'] == 'frozen'
               for row in report['rows'])
    assert len(list(load_dataset(cohort.config.output).trajectories)) == 2
    _assert_no_owned_children(before)


def test_production_worker_slot_covers_export_and_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cohort = make_cohort(tmp_path)
    monkeypatch.setattr(batch, 'run_worker', cohort.replay)
    monkeypatch.setattr(batch, '_prepare', _bounded_prepare)
    report = batch.run(replace(cohort.config, workers=1))
    assert report['summary']['succeeded'] == 2
    assert [(cohort.config.output / f'backlog-{key}').read_text() for key in ('a', 'b')] == ['1', '1']


@pytest.mark.parametrize('stage', ['prepare', 'pack'])
@pytest.mark.parametrize('interrupt', [True, False], ids=['interrupt', 'timeout'])
def test_owned_process_cleanup_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stage: str, interrupt: bool,
) -> None:
    cohort = make_cohort(tmp_path)
    config = replace(cohort.config, timeout=6)
    before = {process.pid for process in multiprocessing.active_children()}
    monkeypatch.setattr(batch, 'run_worker', cohort.replay)
    original = getattr(batch, '_' + stage)
    monkeypatch.setattr(batch, '_' + stage,
                        _blocked_prepare if stage == 'prepare' else _blocked_pack)

    def stop_after_one_publication(event: dict[str, Any]) -> None:
        if not interrupt:
            return
        if stage == 'prepare' and event['phase'] == 'running' and event['succeeded'] == 1:
            raise KeyboardInterrupt
        if stage == 'pack' and event['phase'] == 'finalizing':
            with store.connect(config.output) as connection:
                packed = sum(item['entry']['vocabulary_fingerprint'] is not None
                             for item in store.records(connection))
            if packed == 1:
                raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt if interrupt else TimeoutError):
        batch.run(config, on_progress=stop_after_one_publication)
    _assert_no_owned_children(before)
    blocked_pid = int((config.output / f'{stage}-blocked.pid').read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(blocked_pid, 0)
    assert not list(config.output.glob('.preprocess-work-*'))
    assert not store.status(config.output)['complete']
    with pytest.raises(ValueError, match='not finalized'):
        load_dataset(config.output)
    monkeypatch.setattr(batch, '_' + stage, original)
    report = batch.run(config, resume=True)
    assert report['complete'] and report['summary']['succeeded'] == 2
    assert len(cohort.calls) == (3 if stage == 'prepare' else 2)
    assert len(list(load_dataset(config.output).trajectories)) == 2
    assert len(sql_blobs(config.output)) == 2
    assert not list(config.output.glob('*.jsonl.gz'))
    assert not list(config.output.glob('*.stage.*'))
    _assert_no_owned_children(before)


def test_derived_only_spawn_is_source_free_and_incremental(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cohort = make_cohort(tmp_path)
    monkeypatch.setattr(batch, 'run_worker', cohort.replay)
    assert batch.run(cohort.config)['summary']['succeeded'] == 2
    original = sql_blobs(cohort.config.output)
    shutil.rmtree(cohort.config.output / 'derived')
    shutil.rmtree(cohort.inputs.directory)
    shutil.rmtree(cohort.snapshot)
    config = replace(cohort.config, batches=(), derived_only=True, workers=2)
    before = {process.pid for process in multiprocessing.active_children()}
    report = batch.run(config)
    assert report['derived'] == dict(built=2, reused=0, total=2, missing=0)
    timestamps = {path.name: path.stat().st_mtime_ns
                  for path in (config.output / 'derived').glob('*.npz')}
    assert len(timestamps) == 2
    report = batch.run(config, resume=True)
    assert report['derived'] == dict(built=0, reused=2, total=2, missing=0)
    assert timestamps == {path.name: path.stat().st_mtime_ns
                          for path in (config.output / 'derived').glob('*.npz')}
    assert sql_blobs(config.output) == original
    assert len(cohort.calls) == 2
    assert len(list(load_dataset(config.output).trajectories)) == 2
    _assert_no_owned_children(before)
