"""Coordinate frozen SQL replay admission, independent playback and preparation."""

from __future__ import annotations

import concurrent.futures
import fcntl
import hashlib
import json
import multiprocessing
import os
import shutil
import signal
import socket
import sqlite3
import tempfile
import threading
import time
import zlib
from collections.abc import Callable
from contextlib import closing
from dataclasses import asdict, dataclass, replace
from multiprocessing.pool import AsyncResult, Pool
from pathlib import Path
from typing import Any

from encoding.vocabulary import Vocabulary
from replay.artifacts import DATABASE_NAME as REPLAY_DATABASE
from replay.package import read_package
from replay.runtime import verification_identity
from replay.source.storage import read_source
from training.data.cache import CacheEntry, merged_vocabulary
from training.data.dataset import NoDecisionTrajectory
from training.data.derived_cache import derived_path, prepare_derived_trajectory
from training.data.replay import (
    TraceRecordStream,
    validate_trace_admission,
)
from training.data.sql_cache import persist_staged_trajectory, register_vocabulary, stage_trajectory
from training.data.transitions import TransitionEvidenceStream
from training.preprocessing import store
from training.preprocessing.config import PreprocessConfig
from training.preprocessing.loading import index_fingerprint
from training.preprocessing.runtime import export_runtime, freeze_export_runtime
from training.preprocessing.worker import (
    MAX_STREAM_MESSAGE_BYTES,
    file_hash,
    run_worker,
    validate_publication,
    validate_snapshot,
)


@dataclass
class Task:
    item: dict[str, Any]
    package: bytes | None
    runtime: dict[str, Any]


@dataclass(frozen=True)
class PreparedTrajectory:
    entry: CacheEntry
    verification: dict[str, Any]
    staged: bytes | None = None
    transition_evidence: dict[str, Any] | None = None


@dataclass
class StreamingTask:
    task: Task
    directory: Path
    reader: socket.socket
    writer: socket.socket
    exported: concurrent.futures.Future[None]
    converted: AsyncResult[PreparedTrajectory] | None
    started: float
    stopping: threading.Event
    prepared: PreparedTrajectory | None = None
    error: Exception | None = None
    received: bool = False


def _hash(value: object) -> str:
    return hashlib.sha256(store.encode(value).encode()).hexdigest()


def _artifact(connection: sqlite3.Connection, key: str) -> bytes:
    row = connection.execute('SELECT content FROM artifacts WHERE path=?', (key,)).fetchone()
    if row is None or not isinstance(row[0], bytes):
        raise ValueError(f'missing SQL replay artifact: {key}')
    return row[0]


def _package_key(batch: Path, value: object) -> str:
    if not isinstance(value, str):
        raise ValueError('invalid SQL package path')
    path = Path(value)
    path = path if path.is_absolute() else batch / path
    path = path.resolve()
    if not path.is_relative_to(batch) or path.relative_to(batch).parts[0] != 'packages':
        raise ValueError('package must belong to its replay batch')
    return path.relative_to(batch).as_posix()


def _runtime(run: dict[str, Any]) -> dict[str, Any]:
    snapshot = Path(run['snapshot']).resolve()
    snapshot_identity = validate_snapshot(snapshot)
    dotnet = Path(run['config']['dotnet']).resolve()
    expected = run['inputs']['input_fingerprints'].get(str(dotnet))
    if not isinstance(expected, str) or file_hash(dotnet) != expected or not os.access(dotnet, os.X_OK):
        raise ValueError('frozen dotnet identity changed or executable is unavailable')
    return dict(snapshot=str(snapshot), snapshot_identity=snapshot_identity, dotnet=str(dotnet),
                dotnet_sha256=expected, identities=run['identities'])


class _MissingGrouping(ValueError):
    """A journal lacks the seed needed to bind its training identity."""


def _source_row(source: dict[str, Any], raw: bytes) -> dict[str, Any]:
    header = json.loads(next(line for line in raw.splitlines() if line.strip()))
    if not isinstance(header, dict):
        raise ValueError('source header must be an object')
    if type(header['ascension']) is not int or not isinstance(header['character'], str):
        raise ValueError('invalid source ascension/character metadata')
    player, seed = source.get('player_token'), header.get('seed')
    if player is not None and not isinstance(player, str):
        raise ValueError('invalid source player grouping metadata')
    if seed is None or seed == '':
        raise _MissingGrouping('source seed grouping is missing')
    if not isinstance(seed, str):
        raise ValueError('invalid source seed grouping metadata')
    return dict(run_hash=source['run_hash'], source=source, build_id=source.get('build_id'),
                ascension=header['ascension'], seed=seed, character=header['character'],
                player_group=hashlib.sha256(player.encode()).hexdigest() if player else None,
                seed_hash=hashlib.sha256(seed.encode()).hexdigest())


def _source_inputs(item: dict[str, Any]) -> dict[str, Any]:
    """Content and admission inputs; locations and execution reports are provenance."""
    provenance = item['provenance']
    source = {key: value for key, value in provenance['source'].items()
              if key not in ('path', 'storage')}
    runtime = provenance['runtime']
    row = {key: value for key, value in item['row'].items()
           if key not in ('source', 'package', 'exclusion_reason')}
    return dict(row=row, source=source,
                package_sha256=provenance.get('package_sha256'),
                compile_status=provenance['status'].get('compile_status'),
                runtime={key: runtime[key] for key in
                         ('dotnet_sha256', 'identities')})


def _task_identity(item: dict[str, Any], versions: dict[str, Any],
                   config: PreprocessConfig, catalog: dict[str, str] | None) -> str:
    return _hash(dict(inputs=_source_inputs(item), versions=versions,
                      include_prefixes=config.include_prefixes,
                      catalog=None if catalog is None else catalog['sha256']))


def _content_identity(items: list[dict[str, Any]], versions: dict[str, Any], *,
                      include_prefixes: bool, catalog: dict[str, str] | None) -> str:
    return _hash(dict(inputs=[_source_inputs(item) for item in
                              sorted(items, key=lambda item: item['run_hash'])],
                      versions=versions, include_prefixes=include_prefixes,
                      catalog=None if catalog is None else catalog['sha256']))


def _reuse_admission(cached: dict[str, Any] | None,
                     item: dict[str, Any], identity: str) -> bool:
    return (cached is not None and cached['identity'] == identity
            and store.encode(_source_inputs(cached)) == store.encode(_source_inputs(item)))


def _plan(config: PreprocessConfig, on_progress: Callable[[dict[str, Any]], None] | None = None
          ) -> tuple[dict[str, Any], list[Task]]:
    try:
        return _build_plan(config, on_progress)
    except sqlite3.Error as exc:
        raise ValueError(f'cannot read SQL replay batch: {exc}') from exc


def _build_plan(config: PreprocessConfig,
                on_progress: Callable[[dict[str, Any]], None] | None = None
                ) -> tuple[dict[str, Any], list[Task]]:
    tasks: list[Task] = []
    inputs: list[dict[str, Any]] = []
    seen: set[str] = set()
    selected = set(config.run_hashes)
    def checking(detail: str, completed: int = 0, total: int | None = None) -> None:
        if on_progress is not None:
            on_progress(dict(phase='checking', detail=detail, completed=completed, total=total,
                             succeeded=0, failed=0))

    checking('校验实现与 catalog')
    versions = store.versions()
    cached = store.admission_cache(config.output, versions)
    catalog = None
    if config.catalog is not None:
        catalog = dict(path=str(config.catalog.resolve()), sha256=file_hash(config.catalog))
    for batch_value in config.batches:
        batch = batch_value.resolve()
        checking(f'{batch.name} · 读取 SQL 清单')
        with closing(sqlite3.connect((batch / REPLAY_DATABASE).as_uri() + '?mode=ro',
                                    uri=True)) as connection:
            connection.execute('BEGIN')
            if connection.execute('PRAGMA user_version').fetchone()[0] != 1:
                raise ValueError('unsupported SQL replay artifact schema')
            run_bytes = _artifact(connection, 'run.json')
            run_sha = hashlib.sha256(run_bytes).hexdigest()
            run = json.loads(run_bytes)
            status = json.loads(_artifact(connection, 'status.json'))
            if run.get('format') != 'autospire-ir-batch-v1':
                raise ValueError('SQL IR replay batch required')
            sources = [source for manifest in run['inputs']['manifests'].values()
                       for source in manifest['runs']]
            for source in sources:
                key = source['run_hash']
                if key in seen:
                    raise ValueError(f'duplicate run_hash across replay batches: {key}')
                seen.add(key)
            indexed = {row['run_hash']: row for row in status['rows']}
            if (len(indexed) != len(status['rows']) or
                    indexed.keys() - {source['run_hash'] for source in sources}):
                raise ValueError('invalid replay status source identities')
            if len(sources) != run['source_count']:
                raise ValueError('frozen replay manifest/source_count mismatch')
            if not selected and set(indexed) != {source['run_hash'] for source in sources}:
                raise ValueError('replay batch is incomplete; wait for all sources or select run_hashes')
            checking(f'{batch.name} · 校验引擎快照')
            original_runtime = _runtime(run)
            runtime = export_runtime(config, original_runtime)
            fixed_rows: list[dict[str, Any]] = []
            total = sum(not selected or source['run_hash'] in selected for source in sources)
            for source in sources:
                key = source['run_hash']
                if selected and key not in selected:
                    continue
                checking(f'{batch.name} · 来源 {key}', len(fixed_rows), total)
                status_row = indexed.get(key)
                if selected and (status_row is None or not status_row.get('package')):
                    raise ValueError(f'selected source is not published yet: {key}')
                assert status_row is not None
                fixed_rows.append(status_row)
                item: dict[str, Any] = dict(run_hash=key, row=dict(run_hash=key, source=source),
                    state='pending', error=None, reused=False, entry=None,
                    provenance=dict(batch=str(batch), run_sha256=run_sha,
                                    source=source, status=status_row, runtime=runtime))
                package_bytes = None
                try:
                    if not status_row.get('package'):
                        item['state'] = 'unpublished'
                    elif (status_row.get('compile_status') not in ('complete', 'partial') or
                          (status_row['compile_status'] == 'partial' and not config.include_prefixes)):
                        item['state'] = 'excluded'
                        item['row']['exclusion_reason'] = (
                            'partial prefixes disabled' if status_row.get('compile_status') == 'partial'
                            else 'package compile status is not complete/partial')
                    else:
                        raw_source = read_source(source)
                        item['row'] = _source_row(source, raw_source)
                        package_key = _package_key(batch, status_row['package'])
                        package_bytes = _artifact(connection, package_key)
                        package_sha = hashlib.sha256(package_bytes).hexdigest()
                        item['row']['package'] = str(batch / package_key)
                        item['provenance'].update(package_sha256=package_sha, package=package_key)
                        identity = _task_identity(item, versions, config, catalog)
                        if not _reuse_admission(cached.get(key), item, identity):
                            # The first admission validates schema and source exactly once.
                            with tempfile.TemporaryDirectory(prefix='autospire-preprocess-check-') as temporary:
                                package_path = Path(temporary) / 'package.json'
                                package_path.write_bytes(package_bytes)
                                package = read_package(package_path)
                            if package['verification']['identity'] != verification_identity(original_runtime['identities']):
                                raise ValueError('package does not match its frozen replay runtime')
                            end = package['program']['metadata'].get('end', {}).get('kind')
                            if (end == 'prefix') != (status_row['compile_status'] == 'partial'):
                                raise ValueError('package retained path differs from reported compile status')
                            validate_trace_admission(batch, item['row'], None, package=package,
                                                     package_sha256=package_sha, raw_source=raw_source)
                except _MissingGrouping as exc:
                    item.update(state='excluded')
                    item['row']['exclusion_reason'] = str(exc)
                except (OSError, EOFError, zlib.error, ValueError, KeyError, TypeError, StopIteration) as exc:
                    item.update(state='failed', error=f'{type(exc).__name__}: {exc}')
                # Stable per-source identity deliberately omits unrelated batch status progress.
                item['identity'] = _task_identity(item, versions, config, catalog)
                tasks.append(Task(item, package_bytes, runtime))
                checking(f'{batch.name} · 来源 {key}', len(fixed_rows), total)
            inputs.append(dict(batch=str(batch), run_sha256=run_sha,
                               rows=fixed_rows, runtime=runtime))
    if selected - seen:
        raise ValueError(f'unknown selected run_hashes: {sorted(selected - seen)}')
    meta = dict(format=store.FORMAT, output=str(config.output.resolve()), config=config.to_dict(),
                inputs=inputs, catalog=catalog, versions=versions, complete=False,
                finalized=False, phase='checking')
    meta['identity'] = _content_identity([task.item for task in tasks], versions,
        include_prefixes=config.include_prefixes, catalog=catalog)
    return meta, tasks


def check(config: PreprocessConfig, *,
          on_progress: Callable[[dict[str, Any]], None] | None = None) -> dict[str, Any]:
    """Check pinned inputs without creating outputs or launching a native engine."""
    if config.derived_only:
        return _derive_existing(config, on_progress=on_progress, check_only=True)
    meta, tasks = _plan(config, on_progress)
    return store.report(meta, [task.item for task in tasks])


def _publish(output: Path, item: dict[str, Any], staged: bytes | None = None) -> None:
    with store.connect(output, readonly=False) as connection:
        if staged is not None:
            persist_staged_trajectory(connection, store.entry_from_item(item), staged)
        store.put(connection, item)


def _prepare(task: Task, stream: socket.socket, output: Path) -> PreparedTrajectory:
    """Consume bounded wire records, returning one SQL payload for atomic publication."""
    package_bytes = task.package
    if package_bytes is None:
        raise ValueError('missing pinned package bytes')
    if hashlib.sha256(package_bytes).hexdigest() != task.item['provenance']['package_sha256']:
        raise ValueError('worker package bytes changed after input selection')
    # Schema/source admission already checked these exact pinned bytes in planning.
    package = json.loads(package_bytes)
    converter = TraceRecordStream(task.item['row'], package['program'])
    transition_evidence = TransitionEvidenceStream(package['program'])
    payload = None
    with stream, stream.makefile('rb') as messages:
        while line := messages.readline(MAX_STREAM_MESSAGE_BYTES + 1):
            if len(line) > MAX_STREAM_MESSAGE_BYTES or not line.endswith(b'\n'):
                raise ValueError('oversized or truncated preprocessing stream message')
            message = json.loads(line)
            if not isinstance(message, dict) or payload is not None:
                raise ValueError('invalid or trailing preprocessing stream message')
            if message.get('type') == 'record' and isinstance(message.get('record'), dict):
                converter.feed(message['record'])
                transition_evidence.feed(message['record'])
            elif message.get('type') == 'result' and isinstance(message.get('payload'), dict):
                payload = message['payload']
            else:
                raise ValueError('unknown preprocessing stream message')
    if payload is None:
        raise ValueError('preprocessing stream ended without a result')
    verification = validate_publication(payload, package, task.runtime)
    result = payload['result']
    if 'records' in result:
        raise ValueError('preprocessing summary must not contain raw records')
    if result.get('operation_completed') is not True:
        raise ValueError('independent playback ended inside an incomplete native operation')
    steps, orders = converter.finish()
    staged = stage_trajectory(task.item['identity'], task.item['run_hash'], steps, orders)
    return PreparedTrajectory(staged.entry, verification, staged.content, transition_evidence.finish())


def _export(job_path: Path, *, timeout: float, stopping: threading.Event,
            stream: socket.socket) -> None:
    try:
        run_worker(job_path, timeout=timeout, stopping=stopping, stream=stream)
    finally:
        # Also closes the stream on launch failures and test worker substitutes.
        try:
            stream.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def _close_stream(stream: socket.socket) -> None:
    # Shutdown affects copies transferred to a spawn worker as well.
    try:
        stream.shutdown(socket.SHUT_RDWR)
    except OSError:
        pass
    stream.close()


def _initialize_cpu() -> None:
    # Only the coordinator handles Ctrl-C, then terminates/joins all owned workers.
    signal.signal(signal.SIGINT, signal.SIG_IGN)


def _cpu_pool(workers: int) -> Pool:
    return multiprocessing.get_context('spawn').Pool(workers, initializer=_initialize_cpu)


def _pack(output: Path, entry: CacheEntry, vocabulary: Vocabulary,
          data_jit: str = 'off') -> CacheEntry:
    from training.data.cache import prepare_model_inputs

    if entry.storage == 'sqlite':
        # Preserve immutable authoritative arrays; publish a separate training artifact.
        bound = replace(entry, vocabulary_fingerprint=vocabulary.fingerprint())
        if bound.payload_format == 'arrays-v1':
            prepare_derived_trajectory(output, bound, data_jit=data_jit)
        return bound
    if entry.vocabulary_fingerprint == vocabulary.fingerprint():
        return entry
    return prepare_model_inputs(output, entry, vocabulary)


def _finalize(config: PreprocessConfig, meta: dict[str, Any], items: list[dict[str, Any]],
              progress: Callable[[], None], pool: Pool | None) -> None:
    meta.update(phase='finalizing', complete=False, finalized=False)
    with store.connect(config.output, readonly=False) as connection:
        store.set_metadata(connection, meta)
    progress()
    successes = [item for item in items if item['state'] == 'succeeded']
    vocabulary = merged_vocabulary([store.entry_from_item(item) for item in successes])
    if config.catalog is not None:
        if file_hash(config.catalog) != meta['catalog']['sha256']:
            raise ValueError('catalog changed during preprocessing; rebuild the dataset')
        vocabulary = vocabulary.with_catalog(json.loads(config.catalog.read_bytes()))
    # Pin before writing any vocabulary-indexed records. Resume must use the same vocabulary.
    stored = meta.get('vocabulary')
    packed_vocabulary = json.loads(store.encode(asdict(vocabulary)))
    if stored is not None and stored != packed_vocabulary:
        raise ValueError('prepared vocabulary changed; rebuild the dataset')
    meta['vocabulary'] = packed_vocabulary
    meta['vocabulary_fingerprint'] = vocabulary.fingerprint()
    with store.connect(config.output, readonly=False) as connection:
        register_vocabulary(connection, vocabulary)
        store.set_metadata(connection, meta)
    packing: dict[AsyncResult[CacheEntry], tuple[dict[str, Any], CacheEntry, float]] = {}
    pending = iter(successes)

    def submit_next() -> None:
        item = next(pending, None)
        if item is not None:
            assert pool is not None
            original = store.entry_from_item(item)
            result = pool.apply_async(_pack, (config.output, original, vocabulary, config.data_jit))
            packing[result] = item, original, time.monotonic()

    for _ in range(config.workers):
        submit_next()
    while packing:
        for result, (item, original, started) in list(packing.items()):
            if not result.ready():
                if time.monotonic() - started >= config.timeout:
                    raise TimeoutError(f'model packing timeout for {item["run_hash"]}')
                continue
            entry = result.get()
            del packing[result]
            item['entry'] = entry.to_dict()
            _publish(config.output, item)
            if original.storage == 'gzip' and original.filename != entry.filename:
                (config.output / original.filename).unlink(missing_ok=True)
            progress()
            submit_next()
        if packing:
            time.sleep(.02)
    meta.update(complete=True, finalized=True, phase='complete',
                index_fingerprint=index_fingerprint(items))
    with store.connect(config.output, readonly=False) as connection:
        store.set_metadata(connection, meta)
    progress()


def run(config: PreprocessConfig, *, on_progress: Callable[[dict[str, Any]], None] | None = None,
        resume: bool = False) -> dict[str, Any]:
    """Publish one admitted trajectory at a time; failures never become training rows."""
    from encoding.array_kernels import validate_data_jit

    validate_data_jit(config.data_jit)
    output = config.output.resolve()
    if config.derived_only and not (output / store.DATABASE_NAME).exists():
        raise ValueError('derived-only preparation requires an existing finalized dataset')
    output.mkdir(parents=True, exist_ok=True)
    with (output / '.preprocessing.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('preprocessing output is locked by another task') from exc
        try:
            if config.derived_only:
                return _derive_existing(config, on_progress=on_progress)
            return _run_locked(config, on_progress=on_progress, resume=resume)
        except sqlite3.Error as exc:
            raise ValueError(f'cannot write preprocessing database: {exc}') from exc


def _derive_existing(config: PreprocessConfig, *,
                     on_progress: Callable[[dict[str, Any]], None] | None = None,
                     check_only: bool = False) -> dict[str, Any]:
    """Prepare existing arrays without consulting replay inputs or native runtime."""
    from training.preprocessing.loading import _read, _vocabulary

    meta, items = _read(config.output)
    vocabulary = _vocabulary(meta['vocabulary'])
    if vocabulary.fingerprint() != meta.get('vocabulary_fingerprint'):
        raise ValueError('prepared vocabulary fingerprint mismatch')
    entries = [store.entry_from_item(item) for item in items if item['state'] == 'succeeded']
    if not entries:
        raise ValueError('prepared dataset has no successful trajectories')
    if any(entry.vocabulary_fingerprint != vocabulary.fingerprint() for entry in entries):
        raise ValueError('trajectory model inputs use a different vocabulary')
    built = reused = completed = 0

    def report_progress() -> None:
        if on_progress is not None:
            on_progress(dict(phase='derived', completed=completed, total=len(entries),
                             succeeded=completed, failed=0))

    if check_only:
        reused = sum(derived_path(config.output, entry).exists() for entry in entries)
        completed = len(entries)
        report_progress()
    else:
        pending = iter(entries)
        active: dict[AsyncResult[bool], tuple[CacheEntry, float]] = {}
        with _cpu_pool(config.workers) as pool:
            def submit_next() -> None:
                entry = next(pending, None)
                if entry is not None:
                    result = pool.apply_async(prepare_derived_trajectory, (config.output, entry),
                                              dict(data_jit=config.data_jit))
                    active[result] = entry, time.monotonic()

            for _ in range(config.workers):
                submit_next()
            while active:
                for result, (entry, started) in list(active.items()):
                    if not result.ready():
                        if time.monotonic() - started >= config.timeout:
                            raise TimeoutError(f'derived packing timeout for {entry.run_hash}')
                        continue
                    if result.get():
                        built += 1
                    else:
                        reused += 1
                    completed += 1
                    del active[result]
                    report_progress()
                    submit_next()
                if active:
                    time.sleep(.02)
    report = store.report(meta, items)
    report['derived'] = dict(built=built, reused=reused, total=len(entries),
                             missing=len(entries) - reused if check_only else 0)
    return report


def _run_locked(config: PreprocessConfig, *, on_progress: Callable[[dict[str, Any]], None] | None,
                resume: bool) -> dict[str, Any]:
    output = config.output.resolve()
    meta, tasks = _plan(config, on_progress)
    present = (output / store.DATABASE_NAME).exists()
    if resume and not present:
        raise ValueError('cannot resume: preprocessing index is missing')
    previous: dict[str, Any] = {}
    old_meta: dict[str, Any] = {}
    if present:
        with store.connect(output) as connection:
            connection.execute('BEGIN')
            old_meta = store.metadata(connection)
            previous = {item['run_hash']: item for item in store.records(connection)}
        if (old_meta.get('finalized') and old_meta.get('index_fingerprint') !=
                index_fingerprint(list(previous.values()))):
            raise ValueError('prepared SQL index content changed; rebuild in a new directory')
        if not store.compatible_versions(old_meta.get('versions'), meta['versions']):
            raise ValueError('preprocessing declared versions changed; rebuild in a new directory')
        old_identity = _content_identity(list(previous.values()), meta['versions'],
            include_prefixes=old_meta['config']['include_prefixes'], catalog=old_meta.get('catalog'))
        if old_identity != meta['identity']:
            raise ValueError('preprocessing input content changed; use a new output directory')
        # A change to the identity algorithm itself must not rename existing data.
        meta['identity'] = old_meta['identity']
    elif any(path.name != '.preprocessing.lock' for path in output.iterdir()):
        raise ValueError('nonempty output has no preprocessing index')
    store.initialize(output)
    for task in tasks:
        old = previous.get(task.item['run_hash'])
        if old is not None and _task_identity(old, meta['versions'], config, meta.get('catalog')) == task.item['identity']:
            if resume or (config.reuse and old['state'] == 'succeeded' and task.item['state'] == 'pending'):
                if store.encode(_source_inputs(old)) != store.encode(_source_inputs(task.item)):
                    raise ValueError('prepared source provenance changed; rebuild in a new directory')
                task.item = dict(old, reused=old['state'] == 'succeeded')
    items = [task.item for task in tasks]
    meta.update(complete=False, finalized=False, phase='running')
    with store.connect(output, readonly=False) as connection:
        connection.execute('DELETE FROM trajectories')
        connection.execute('DELETE FROM metadata')
        store.set_metadata(connection, meta)
        for item in items:
            store.put(connection, item)
    frozen: set[str] = set()
    for task in tasks:
        identity = _hash(task.runtime)
        if identity not in frozen:
            freeze_export_runtime(task.runtime)
            frozen.add(identity)

    def progress() -> None:
        if on_progress is not None:
            summary = store.summary(items)
            on_progress(dict(summary, phase=meta['phase'], total=summary['eligible']))

    # The held lock proves abandoned task-control directories have no live owner.
    for path in output.glob('.preprocess-work-*'):
        if path.is_dir():
            shutil.rmtree(path)
    progress()
    stopping = threading.Event()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=config.workers)
    pool: Pool | None = None
    active: list[StreamingTask] = []
    with tempfile.TemporaryDirectory(prefix='.preprocess-work-', dir=output) as temporary:
        try:
            if any(item['state'] in ('pending', 'succeeded') for item in items):
                pool = _cpu_pool(config.workers)
            work = Path(temporary)
            pending = iter((index, task) for index, task in enumerate(tasks)
                           if task.item['state'] == 'pending')

            def submit_next() -> None:
                next_task = next(pending, None)
                if next_task is None:
                    return
                index, task = next_task
                directory = work / str(index)
                directory.mkdir()
                assert task.package is not None
                (directory / 'package.json').write_bytes(task.package)
                job = dict(task.runtime, package=str(directory / 'package.json'),
                           timeout=config.timeout,
                           package_sha256=task.item['provenance']['package_sha256'])
                job_path = directory / 'job.json'
                job_path.write_text(store.encode(job))
                reader, writer = socket.socketpair()
                # Kernel buffers enforce backpressure without a coordinator-side queue.
                writer.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 64 * 1024)
                reader.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 64 * 1024)
                try:
                    assert pool is not None
                    task_stopping = threading.Event()
                    converted = pool.apply_async(_prepare, (task, reader, output))
                    exported = executor.submit(_export, job_path, timeout=config.timeout,
                                               stopping=task_stopping, stream=writer)
                    active.append(StreamingTask(task, directory, reader, writer,
                                                exported, converted, time.monotonic(), task_stopping))
                except BaseException:
                    _close_stream(reader)
                    _close_stream(writer)
                    raise

            def finish(task: Task, directory: Path, prepared: PreparedTrajectory | None,
                       error: Exception | None = None) -> None:
                if error is None:
                    assert prepared is not None
                    task.item.update(state='succeeded', entry=prepared.entry.to_dict(), error=None)
                    task.item['provenance']['export_verification'] = prepared.verification
                    if prepared.transition_evidence is not None:
                        task.item['provenance']['transition_evidence'] = prepared.transition_evidence
                else:
                    if prepared is not None and prepared.entry.storage == 'gzip':
                        (output / prepared.entry.filename).unlink(missing_ok=True)
                    if isinstance(error, NoDecisionTrajectory):
                        task.item.update(state='excluded', entry=None, error=None)
                        task.item['row']['exclusion_reason'] = str(error)
                    else:
                        task.item.update(state='failed', entry=None,
                                         error=f'{type(error).__name__}: {error}')
                _publish(output, task.item,
                         prepared.staged if error is None and prepared is not None else None)
                shutil.rmtree(directory)
                progress()
                submit_next()

            for _ in range(config.workers):
                submit_next()
            # One slot owns both producer and consumer until both have exited.
            while active:
                for running in list(active):
                    if not running.received and running.converted is not None and running.converted.ready():
                        running.received = True
                        try:
                            running.prepared = running.converted.get()
                        except (OSError, EOFError, zlib.error, ValueError, KeyError,
                                TypeError, RuntimeError) as exc:
                            running.error = exc
                            running.stopping.set()
                            _close_stream(running.reader)
                            _close_stream(running.writer)
                        finally:
                            # AsyncResult otherwise retains the full serialized trajectory.
                            running.converted = None
                    if running.exported.done() and running.received:
                        try:
                            running.exported.result()
                        except (OSError, EOFError, zlib.error, ValueError, KeyError,
                                TypeError, RuntimeError) as exc:
                            if running.error is None:
                                running.error = exc
                        active.remove(running)
                        _close_stream(running.reader)
                        _close_stream(running.writer)
                        finish(running.task, running.directory, running.prepared, running.error)
                        running.prepared = None
                    elif time.monotonic() - running.started >= config.timeout:
                        raise TimeoutError(
                            f'trajectory preparation timeout for {running.task.item["run_hash"]}')
                if active:
                    stopping.wait(.02)
            _finalize(config, meta, items, progress, pool)
        finally:
            stopping.set()
            for running in active:
                running.stopping.set()
                _close_stream(running.reader)
                _close_stream(running.writer)
            # No thread ever blocks on Pool.apply/get: terminate cannot strand one.
            try:
                if pool is not None:
                    pool.terminate()
                    pool.join()
            finally:
                executor.shutdown(wait=True, cancel_futures=True)
    return store.report(meta, items)
