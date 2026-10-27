"""Streaming conversion starts before producer completion and publishes atomically."""

import json
import socket
import threading
from dataclasses import replace
from multiprocessing.pool import ThreadPool
from pathlib import Path
from typing import Any

import pytest

from tests.training.preprocessing.test_core import make_cohort, sql_blobs
from training.data import cache
from training.data.replay import TraceRecordStream
from training.preprocessing import batch
from training.preprocessing.worker import MAX_STREAM_MESSAGE_BYTES


def send(stream: socket.socket, message: dict[str, Any]) -> None:
    stream.sendall((json.dumps(message) + '\n').encode())


def test_records_are_converted_before_producer_finishes_without_raw_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cohort = make_cohort(tmp_path)
    converted = threading.Event()
    monkeypatch.setattr(batch, '_cpu_pool', lambda workers: ThreadPool(workers))
    class ObservedStream(TraceRecordStream):
        def feed(self, record: dict[str, Any]) -> None:
            super().feed(record)
            converted.set()

    def produce(job_path: Path, *, timeout: float, stopping: threading.Event,
                stream: socket.socket) -> None:
        payload = cohort.payload(job_path)
        converted.clear()
        for record in payload['result'].pop('records'):
            send(stream, dict(type='record', record=record))
        assert converted.wait(3), 'conversion waited for the complete result'
        assert not (job_path.parent / 'result.json').exists()
        assert {path.name for path in job_path.parent.iterdir()} == {'job.json', 'package.json'}
        send(stream, dict(type='result', payload=payload))

    monkeypatch.setattr(batch, 'TraceRecordStream', ObservedStream)
    monkeypatch.setattr(batch, 'run_worker', produce)
    report = batch.run(replace(cohort.config, workers=1))
    assert report['summary']['succeeded'] == 2
    for row in report['rows']:
        records = json.loads((cohort.inputs.directory / f'{row["run_hash"]}.records.json').read_bytes())
        evidence = row['provenance']['transition_evidence']
        assert evidence['final_after'] == records[-1]['after']
        assert len(evidence['actions']) == 1
    assert not list(cohort.config.output.glob('.preprocess-work-*'))


@pytest.mark.parametrize('damage', ['missing_result', 'truncated', 'unknown', 'trailing',
                                   'duplicate_result', 'oversized', 'failed_result', 'exit_failure'])
def test_broken_stream_never_publishes_a_training_shard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, damage: str,
) -> None:
    cohort = make_cohort(tmp_path)
    monkeypatch.setattr(batch, '_cpu_pool', lambda workers: ThreadPool(workers))

    def produce(job_path: Path, *, timeout: float, stopping: threading.Event,
                stream: socket.socket) -> None:
        payload = cohort.payload(job_path)
        for record in payload['result'].pop('records'):
            send(stream, dict(type='record', record=record))
        if damage == 'missing_result':
            return
        if damage == 'truncated':
            stream.sendall(b'{"type":"result"')
            return
        if damage == 'unknown':
            send(stream, dict(type='unexpected'))
            return
        if damage == 'oversized':
            stream.sendall(b' ' * (MAX_STREAM_MESSAGE_BYTES + 1))
            return
        if damage == 'failed_result':
            payload = dict(status='failed', error='native failure after observations')
        send(stream, dict(type='result', payload=payload))
        if damage == 'trailing':
            send(stream, dict(type='record', record={}))
        elif damage == 'duplicate_result':
            send(stream, dict(type='result', payload=payload))
        elif damage == 'exit_failure':
            raise ValueError('worker failed after emitting success')

    monkeypatch.setattr(batch, 'run_worker', produce)
    report = batch.run(replace(cohort.config, workers=1))
    assert report['summary']['failed'] == 2
    assert not list(cohort.config.output.glob('*.jsonl.gz'))
    assert not list(cohort.config.output.glob('*.stage.*'))
    assert not list(cohort.config.output.glob('.preprocess-work-*'))


def test_producer_failure_after_successful_conversion_never_publishes_sql_blob(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cohort = make_cohort(tmp_path)
    monkeypatch.setattr(batch, '_cpu_pool', lambda workers: ThreadPool(workers))
    staged = threading.Event()
    stages: list[cache.CacheEntry] = []
    prepare = batch._prepare

    def observe_stage(task: batch.Task, stream: socket.socket,
                      output: Path) -> batch.PreparedTrajectory:
        prepared = prepare(task, stream, output)
        assert prepared.entry.storage == 'sqlite'
        assert isinstance(prepared.staged, bytes) and prepared.staged
        assert not list(output.glob('*.stage.*'))
        assert not list(output.glob('*.jsonl.gz'))
        stages.append(prepared.entry)
        staged.set()
        return prepared

    def produce(job_path: Path, *, timeout: float, stopping: threading.Event,
                stream: socket.socket) -> None:
        staged.clear()
        payload = cohort.payload(job_path)
        for record in payload['result'].pop('records'):
            send(stream, dict(type='record', record=record))
        send(stream, dict(type='result', payload=payload))
        stream.shutdown(socket.SHUT_WR)
        assert staged.wait(3), 'producer failure must happen after a complete memory stage exists'
        raise ValueError('producer failed after conversion completed')

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail('failed producers must never submit their memory stages for finalization')

    monkeypatch.setattr(batch, '_prepare', observe_stage)
    monkeypatch.setattr(batch, '_pack', forbidden)
    monkeypatch.setattr(batch, 'run_worker', produce)
    config = replace(cohort.config, workers=1)
    report = batch.run(config)
    assert report['complete'] and report['summary']['failed'] == 2
    assert report['summary']['succeeded'] == 0
    assert all('producer failed after conversion completed' in row['error']
               for row in report['rows'])
    assert sorted(entry.run_hash for entry in stages) == ['a', 'b']
    for entry in stages:
        with pytest.raises(ValueError):
            cache.verify_entry(config.output, entry)
    assert not sql_blobs(config.output)
    assert not list(config.output.glob('*.stage.*'))
    assert not list(config.output.glob('*.jsonl.gz'))
    assert not list(config.output.glob('.preprocess-work-*'))
    assert batch.run(config, resume=True)['summary']['failed'] == 2
    assert len(cohort.calls) == 2


def test_consumer_failure_cancels_its_producer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cohort = make_cohort(tmp_path)
    stopped: list[str] = []
    monkeypatch.setattr(batch, '_cpu_pool', lambda workers: ThreadPool(workers))

    def produce(job_path: Path, *, timeout: float, stopping: threading.Event,
                stream: socket.socket) -> None:
        payload = cohort.payload(job_path)
        record = payload['result']['records'][0]
        record['order'] = 100
        send(stream, dict(type='record', record=record))
        assert stopping.wait(3), 'failed converter left its producer running'
        stopped.append(job_path.parent.name)

    monkeypatch.setattr(batch, 'run_worker', produce)
    report = batch.run(replace(cohort.config, workers=1))
    assert report['summary']['failed'] == 2
    assert len(stopped) == 2
