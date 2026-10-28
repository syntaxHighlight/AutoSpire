"""Compose replay compilation and preprocessing without changing either stage's policy."""

from __future__ import annotations

import fcntl
import json
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from encoding.vocabulary import Vocabulary
from monitoring.replay_ir_progress import ProgressCallback
from replay import artifacts, runtime
from replay.config import load_config as load_replay_config
from replay.jobs import batch as replay
from replay.snapshot import atomic_json
from training.preprocessing import batch as preprocessing
from training.preprocessing import store
from training.preprocessing.config import PreprocessConfig
from training.preprocessing.config import load_config as load_preprocess_config


@dataclass(frozen=True)
class PipelineConfig:
    replay: dict[str, Any]
    preprocess: PreprocessConfig
    paths: tuple[Path, ...] = ()

    @property
    def output(self) -> Path:
        return Path(self.replay['output']).resolve()

    @property
    def state_path(self) -> Path:
        output = self.preprocess.output.resolve()
        return output.parent / f'.{output.name}.data-pipeline.json'


def load_config(replay_path: Path, preprocess_path: Path, *, root: Path,
                workers: int | None = None) -> PipelineConfig:
    replay_config = load_replay_config(replay_path, dict(workers=workers), root=root)
    output = Path(replay_config['output'])
    # Override at load time as well: an unrelated configured batch is never consulted.
    config = load_preprocess_config(preprocess_path, dict(batches=[output], workers=workers),
                                    root=root)
    for key in ('engine', 'dotnet'):
        explicit = getattr(config, key)
        if explicit is not None and explicit.resolve() != Path(replay_config[key]).resolve():
            raise ValueError(f'preprocessing {key} must match replay; rebuild with one runtime')
    return PipelineConfig(replay_config, replace(config, batches=(output,), engine=None, dotnet=None),
                          tuple((root / path).resolve() for path in (replay_path, preprocess_path)))


def _overlap(left: Path, right: Path) -> bool:
    left, right = left.resolve(), right.resolve()
    return left.is_relative_to(right) or right.is_relative_to(left)


def _validate(config: PipelineConfig) -> None:
    if config.replay.get('output_mode', 'single') != 'single':
        raise ValueError('data pipeline requires replay output_mode=single')
    if config.preprocess.batches != (config.output,):
        raise ValueError('preprocessing batches must be bound to replay output')
    if config.preprocess.engine is not None or config.preprocess.dotnet is not None:
        raise ValueError('preprocessing must use the frozen replay runtime')
    outputs = (config.output, config.preprocess.output)
    if _overlap(*outputs):
        raise ValueError('replay and preprocessing outputs must not overlap')
    protected = [*config.paths, Path(config.replay['engine']), Path(config.replay['dotnet']),
                 *(Path(source['manifest']) for source in config.replay['sources'])]
    if config.preprocess.catalog is not None:
        protected.append(config.preprocess.catalog)
    for output in outputs:
        for path in protected:
            if _overlap(output, path):
                raise ValueError(f'output {output} must be separate from input {path}')
    for key in ('snapshot_store', 'probe_cache'):
        if config.replay.get(key) and _overlap(config.preprocess.output, Path(config.replay[key])):
            raise ValueError(f'preprocessing output must be separate from replay {key}')
    if config.preprocess.catalog is not None:
        catalog = json.loads(config.preprocess.catalog.read_bytes())
        if not isinstance(catalog, dict) or not isinstance(catalog.get('categories'), dict):
            raise ValueError('catalog must contain a categories mapping')
        Vocabulary.from_observations(()).with_catalog(catalog)


def _saved(config: PipelineConfig) -> tuple[dict[str, Any], dict[str, Any]] | None:
    if not artifacts.exists(config.output / 'run.json'):
        return None
    run = artifacts.read_json(config.output / 'run.json')
    if not isinstance(run, dict) or run.get('format') != replay.RUN_FORMAT:
        raise ValueError('not an IR replay batch')
    report = (artifacts.read_json(config.output / 'status.json')
              if artifacts.exists(config.output / 'status.json') else dict(rows=[], summary={}))
    return run, report


def _complete(run: dict[str, Any], report: dict[str, Any]) -> bool:
    sources = [source['run_hash'] for manifest in run['inputs']['manifests'].values()
               for source in manifest['runs']]
    rows = report['rows']
    keys = [row['run_hash'] for row in rows]
    if (len(set(sources)) != len(sources) or len(sources) != run['source_count']
            or len(set(keys)) != len(keys) or set(keys) - set(sources)):
        raise ValueError('invalid replay status source identities')
    # Prefixes and terminal unpublished rows are valid batch outcomes.
    return set(keys) == set(sources) and not any(
        row.get('compile_status') == 'candidate' for row in rows)


def _validate_saved(config: PipelineConfig, run: dict[str, Any], inputs: dict[str, Any]) -> None:
    versions = runtime.identities(Path(config.replay['engine']), dotnet=Path(config.replay['dotnet']))
    if run['identities'] != versions:
        raise ValueError('replay runtime identities changed; rebuild in new output directories')
    if run['config'] != config.replay or run['inputs'] != inputs:
        raise ValueError('resume requires unchanged replay configuration and inputs')


def _compact(report: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in report.items() if key != 'rows'}


def _failed(report: dict[str, Any]) -> bool:
    return bool(report.get('summary', {}).get('failed', 0))


def check(config: PipelineConfig, root: Path, *,
          on_progress: ProgressCallback | None = None) -> dict[str, Any]:
    _validate(config)
    started = time.monotonic()
    inputs = replay.check_batch(config.replay, root)
    elapsed = dict(replay=time.monotonic() - started, preprocess=0.0)
    result: dict[str, Any] = dict(phase='check', state='ready', complete=False,
        replay=dict(summary=dict(sources=inputs['source_count']), state='preflight_ok'),
        preprocess=dict(state='waiting_for_replay'), elapsed_seconds=elapsed)
    saved = _saved(config)
    if saved is not None and _complete(*saved):
        _validate_saved(config, saved[0], inputs)
        started = time.monotonic()
        report = preprocessing.check(config.preprocess, on_progress=on_progress)
        elapsed['preprocess'] = time.monotonic() - started
        result['preprocess'] = _compact(report)
        if _failed(report):
            result['state'] = 'failed'
    return result


def _lock_paths(config: PipelineConfig) -> list[Path]:
    return sorted(output.parent / f'.{output.name}.data-pipeline.lock'
                  for output in (config.output, config.preprocess.output.resolve()))


@contextmanager
def _locked(config: PipelineConfig) -> Iterator[None]:
    # Sibling files keep both stage directories pristine for their own preflight.
    with ExitStack() as stack:
        for path in _lock_paths(config):
            path.parent.mkdir(parents=True, exist_ok=True)
            lock = stack.enter_context(path.open('a'))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f'data pipeline output is locked: {path}') from exc
        yield


def _active(config: PipelineConfig) -> bool:
    for path in _lock_paths(config):
        if path.exists():
            with path.open('r') as lock:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    return True
    return False


def run(config: PipelineConfig, root: Path, *, resume: bool = False,
        on_progress: ProgressCallback | None = None) -> dict[str, Any]:
    _validate(config)
    with _locked(config):
        state: dict[str, Any] = dict(phase='replay', state='running', complete=False,
            outputs=dict(replay=str(config.output), preprocess=str(config.preprocess.output)),
            replay=dict(state='pending'), preprocess=dict(state='pending'),
            elapsed_seconds=dict(replay=0.0, preprocess=0.0), stage_started=time.time())
        started = time.monotonic()
        stage = 'replay'

        def save() -> None:
            atomic_json(config.state_path, state)

        def progress(event: dict[str, Any]) -> None:
            if on_progress is not None:
                on_progress(dict(event, stage=state['phase']))

        save()
        try:
            inputs = replay.check_batch(config.replay, root)
            saved = _saved(config) if resume else None
            if resume:
                if saved is None:
                    raise ValueError('cannot resume: replay batch identity is missing')
                _validate_saved(config, saved[0], inputs)
                if ((config.preprocess.output / store.DATABASE_NAME).exists()
                        and not _complete(*saved)):
                    raise ValueError('cannot resume preprocessing with an incomplete replay batch')
            if saved is not None and _complete(*saved):
                report = dict(saved[1], reused=True)
            else:
                report = replay.run_batch(config.replay, root, on_progress=progress, resume=resume)
                state['replay'] = _compact(report)
                saved = _saved(config)
                if saved is None or not _complete(saved[0], report):
                    raise ValueError('replay batch did not finish all sources')
            state['replay'] = _compact(report)
            state['elapsed_seconds']['replay'] = time.monotonic() - started
            # Check again at the handoff: a local engine edited during replay must not
            # silently supply an old snapshot to the rest of this invocation.
            assert saved is not None
            _validate_saved(config, saved[0], inputs)
            state.update(phase='preprocess', stage_started=time.time())
            stage = 'preprocess'
            started = time.monotonic()
            save()
            report = preprocessing.run(config.preprocess, on_progress=progress,
                resume=resume and (config.preprocess.output / store.DATABASE_NAME).exists())
            state['preprocess'] = _compact(report)
            state['elapsed_seconds']['preprocess'] = time.monotonic() - started
            failed = _failed(report)
            if not failed and not report.get('complete'):
                raise ValueError('preprocessing returned an incomplete dataset')
            state.update(phase='preprocess' if failed else 'complete',
                         state='failed' if failed else 'complete', complete=not failed)
            save()
            return state
        except BaseException as exc:
            state['elapsed_seconds'][stage] = time.monotonic() - started
            state.update(state='failed', phase=stage, complete=False,
                         error=f'{type(exc).__name__}: {exc}')
            save()
            raise


def status(config: PipelineConfig) -> dict[str, Any]:
    """Inspect persisted publications; never start workers or require a live engine."""
    tracked = config.state_path.exists()
    state: dict[str, Any] = (json.loads(config.state_path.read_bytes()) if tracked else
             dict(phase='replay', state='not_started', complete=False,
                  replay=dict(state='pending'), preprocess=dict(state='pending'),
                  elapsed_seconds=dict(replay=0.0, preprocess=0.0)))
    outputs = dict(replay=str(config.output), preprocess=str(config.preprocess.output))
    if state.get('outputs', outputs) != outputs:
        raise ValueError('pipeline status belongs to different output directories')
    active = state['state'] == 'running' and _active(config)
    saved = _saved(config)
    if saved is not None:
        state['replay'] = dict(_compact(saved[1]), complete=_complete(*saved))
        if not tracked:
            state['elapsed_seconds']['replay'] = saved[1].get('elapsed_seconds', 0.0)
            state.update(phase='preprocess' if _complete(*saved) else 'replay', state='incomplete')
    if (config.preprocess.output / store.DATABASE_NAME).exists():
        report = store.status(config.preprocess.output)
        state['preprocess'] = _compact(report)
        if _failed(report) and not active:
            state.update(state='failed', phase='preprocess', complete=False)
        elif not tracked:
            complete = bool(report.get('complete') and state['replay'].get('complete'))
            state.update(state='complete' if complete else 'incomplete', complete=complete,
                         phase='complete' if complete else 'preprocess')
    if state['state'] == 'running':
        if active:
            state['elapsed_seconds'][state['phase']] = time.time() - state['stage_started']
        else:
            state.update(state='failed', complete=False, error='pipeline interrupted before completion')
    return dict(state)
