"""Exercise the handoff using real config/artifact/lock IO and mocked stage execution."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest

from cli import data
from cli import data_pipeline as pipeline
from monitoring.replay_ir_progress import ProgressCallback
from replay import artifacts, runtime
from replay.jobs import batch as replay
from replay.snapshot import atomic_json
from training.preprocessing import batch as preprocessing
from training.preprocessing import store
from training.preprocessing.config import PreprocessConfig


@dataclass
class Stages:
    root: Path
    config: pipeline.PipelineConfig
    calls: list[str] = field(default_factory=list)
    replay_resume: list[bool] = field(default_factory=list)
    preprocess_resume: list[bool] = field(default_factory=list)
    fail_replay: bool = False
    fail_preprocess: bool = False
    failed: int = 0
    during_preprocess: Callable[[], None] | None = None

    def identities(self, engine: Path, *, dotnet: Path | None = None) -> dict[str, str]:
        assert dotnet == self.root / 'dotnet'
        return dict(engine=(engine / 'version').read_text(), compiler='compiler-v1')

    def inputs(self) -> dict[str, Any]:
        return dict(source_count=3, manifests=dict(v7=dict(runs=[
            dict(run_hash=key) for key in ('complete', 'prefix', 'unpublished')])),
            input_fingerprints=dict(source=(self.root / 'manifest').read_text()))

    def replay_report(self, count: int = 3) -> dict[str, Any]:
        rows = [dict(run_hash='complete', compile_status='complete', package='package-1'),
                dict(run_hash='prefix', compile_status='partial', package='package-2',
                     error='normal prefix', end='prefix'),
                dict(run_hash='unpublished', compile_status='failed', error='no solution')][:count]
        return dict(rows=rows, summary=dict(sources=count, executable_prefixes=1),
                    elapsed_seconds=12.0)

    def publish(self, count: int = 3) -> None:
        config = self.config.replay
        artifacts.write_json(self.config.output / 'run.json', dict(
            format=replay.RUN_FORMAT, config=config, inputs=self.inputs(), source_count=3,
            identities=self.identities(Path(config['engine']), dotnet=Path(config['dotnet']))))
        artifacts.write_json(self.config.output / 'status.json', self.replay_report(count))

    def replay_check(self, config: dict[str, Any], root: Path) -> dict[str, Any]:
        assert config == self.config.replay and root == self.root
        self.calls.append('replay.check')
        return self.inputs()

    def replay_run(self, config: dict[str, Any], root: Path, *,
                   on_progress: ProgressCallback | None = None,
                   resume: bool = False) -> dict[str, Any]:
        assert config == self.config.replay and root == self.root
        self.calls.append('replay.run')
        self.replay_resume.append(resume)
        if on_progress is not None:
            on_progress(dict(phase='running', completed=0, total=3))
        if self.fail_replay:
            raise RuntimeError('replay stopped')
        self.publish()
        return self.replay_report()

    def preprocess_check(self, config: PreprocessConfig, *,
                         on_progress: ProgressCallback | None = None) -> dict[str, Any]:
        assert config == self.config.preprocess
        self.calls.append('preprocess.check')
        return dict(summary=dict(failed=self.failed), rows=[])

    def preprocess_run(self, config: PreprocessConfig, *,
                       on_progress: ProgressCallback | None = None,
                       resume: bool = False) -> dict[str, Any]:
        assert config.batches == (self.config.output,)
        assert config.engine is None and config.dotnet is None
        assert artifacts.exists(config.batches[0] / 'status.json')
        self.calls.append('preprocess.run')
        self.preprocess_resume.append(resume)
        if on_progress is not None:
            on_progress(dict(phase='running', completed=0, total=2))
        if self.during_preprocess is not None:
            self.during_preprocess()
        if self.fail_preprocess:
            raise RuntimeError('preprocessing stopped')
        return dict(complete=True, summary=dict(succeeded=2-self.failed, failed=self.failed,
                    unpublished=1), rows=[dict(run_hash='complete')])


@pytest.fixture
def stages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Stages:
    (tmp_path / 'engine').mkdir()
    (tmp_path / 'engine' / 'version').write_text('v1')
    (tmp_path / 'dotnet').write_text('dotnet-v1')
    (tmp_path / 'manifest').write_text('source-v1')
    (tmp_path / 'replay.yaml').write_text(
        'engine: engine\ndotnet: dotnet\noutput: replay\n'
        'sources: [{name: v7, manifest: manifest}]\n')
    (tmp_path / 'preprocess.yaml').write_text('batches: [unrelated]\noutput: prepared\n')
    config = pipeline.load_config(Path('replay.yaml'), Path('preprocess.yaml'), root=tmp_path)
    result = Stages(tmp_path, config)
    monkeypatch.setattr(replay, 'check_batch', result.replay_check)
    monkeypatch.setattr(replay, 'run_batch', result.replay_run)
    monkeypatch.setattr(runtime, 'identities', result.identities)
    monkeypatch.setattr(preprocessing, 'check', result.preprocess_check)
    monkeypatch.setattr(preprocessing, 'run', result.preprocess_run)
    monkeypatch.setattr(data, 'ROOT', tmp_path)
    return result


def test_check_without_products_is_read_only(stages: Stages) -> None:
    result = pipeline.check(stages.config, stages.root)
    assert result['state'] == 'ready'
    assert result['preprocess']['state'] == 'waiting_for_replay'
    assert stages.calls == ['replay.check']
    assert not stages.config.output.exists()
    assert not stages.config.preprocess.output.exists()
    assert not stages.config.state_path.exists()


def test_check_defers_partial_replay_and_checks_completed_replay(stages: Stages) -> None:
    stages.publish(1)
    assert pipeline.check(stages.config, stages.root)['state'] == 'ready'
    assert stages.calls == ['replay.check']
    stages.publish()
    stages.failed = 1
    result = pipeline.check(stages.config, stages.root)
    assert result['state'] == 'failed'
    assert stages.calls[-1] == 'preprocess.check'


def test_run_binds_output_and_orders_stages(stages: Stages) -> None:
    events: list[dict[str, Any]] = []
    result = pipeline.run(stages.config, stages.root, on_progress=events.append)
    assert result['complete'] and result['state'] == 'complete'
    assert stages.calls == ['replay.check', 'replay.run', 'preprocess.run']
    assert stages.replay_resume == [False] and stages.preprocess_resume == [False]
    assert [event['stage'] for event in events] == ['replay', 'preprocess']
    assert set(result['elapsed_seconds']) == {'replay', 'preprocess'}
    assert all(value >= 0 for value in result['elapsed_seconds'].values())
    assert 'rows' not in result['replay'] and 'rows' not in result['preprocess']
    assert pipeline.status(stages.config)['complete']


def test_replay_exception_blocks_preprocessing_and_preserves_error(stages: Stages) -> None:
    stages.fail_replay = True
    with pytest.raises(RuntimeError, match='replay stopped'):
        pipeline.run(stages.config, stages.root)
    assert 'preprocess.run' not in stages.calls
    result = pipeline.status(stages.config)
    assert result['state'] == 'failed' and result['phase'] == 'replay'
    assert 'replay stopped' in result['error']


def test_preprocessing_exception_is_saved(stages: Stages) -> None:
    stages.fail_preprocess = True
    with pytest.raises(RuntimeError, match='preprocessing stopped'):
        pipeline.run(stages.config, stages.root)
    result = pipeline.status(stages.config)
    assert result['state'] == 'failed' and result['phase'] == 'preprocess'
    assert result['replay']['summary']['sources'] == 3


@pytest.mark.parametrize('present', [False, True])
def test_resume_complete_replay_never_rebuilds(stages: Stages, present: bool) -> None:
    stages.publish()
    if present:
        stages.config.preprocess.output.mkdir()
        (stages.config.preprocess.output / store.DATABASE_NAME).touch()
    result = pipeline.run(stages.config, stages.root, resume=True)
    assert result['replay']['reused'] is True
    assert stages.calls == ['replay.check', 'preprocess.run']
    assert stages.preprocess_resume == [present]


def test_resume_partial_replay_uses_original_config(stages: Stages) -> None:
    stages.publish(1)
    assert pipeline.run(stages.config, stages.root, resume=True)['complete']
    assert stages.replay_resume == [True]
    assert stages.preprocess_resume == [False]


def test_resume_missing_replay_fails_before_any_execution(stages: Stages) -> None:
    with pytest.raises(ValueError, match='identity is missing'):
        pipeline.run(stages.config, stages.root, resume=True)
    assert stages.calls == ['replay.check']


@pytest.mark.parametrize('change', ['engine', 'source', 'config'])
def test_resume_rejects_changed_runtime_inputs_or_config(stages: Stages, change: str) -> None:
    stages.publish()
    if change == 'engine':
        (stages.root / 'engine' / 'version').write_text('v2')
    elif change == 'source':
        (stages.root / 'manifest').write_text('source-v2')
    else:
        stages.config.replay['search_limit'] += 1
    with pytest.raises(ValueError, match='identities changed|unchanged replay'):
        pipeline.run(stages.config, stages.root, resume=True)
    assert stages.calls == ['replay.check']


def test_partial_replay_cannot_be_mixed_with_existing_preprocessing(stages: Stages) -> None:
    stages.publish(1)
    stages.config.preprocess.output.mkdir()
    (stages.config.preprocess.output / store.DATABASE_NAME).touch()
    with pytest.raises(ValueError, match='incomplete replay'):
        pipeline.run(stages.config, stages.root, resume=True)
    assert stages.calls == ['replay.check']


def test_handoff_rejects_engine_changed_during_replay(stages: Stages,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    original = stages.replay_run

    def run(config: dict[str, Any], root: Path, *, on_progress: ProgressCallback | None = None,
            resume: bool = False) -> dict[str, Any]:
        report = original(config, root, on_progress=on_progress, resume=resume)
        (stages.root / 'engine' / 'version').write_text('v2')
        return report

    monkeypatch.setattr(replay, 'run_batch', run)
    with pytest.raises(ValueError, match='identities changed'):
        pipeline.run(stages.config, stages.root)
    assert 'preprocess.run' not in stages.calls


@pytest.mark.parametrize('key', ['engine', 'dotnet'])
def test_explicit_preprocessing_runtime_is_an_assertion(stages: Stages, key: str) -> None:
    path = stages.root / 'preprocess.yaml'
    value = 'engine' if key == 'engine' else 'dotnet'
    # dotnet must accompany an engine in the preprocessing config.
    path.write_text(f'batches: [other]\noutput: prepared\nengine: engine\n{key}: {value}\n'
                    if key == 'dotnet' else
                    'batches: [other]\noutput: prepared\nengine: engine\n')
    assert pipeline.load_config(Path('replay.yaml'), path, root=stages.root).preprocess.engine is None
    path.write_text(path.read_text().replace(f'{key}: {value}', f'{key}: different'))
    with pytest.raises(ValueError, match=f'{key} must match replay'):
        pipeline.load_config(Path('replay.yaml'), path, root=stages.root)


def test_workers_apply_to_both_stages(stages: Stages) -> None:
    config = pipeline.load_config(Path('replay.yaml'), Path('preprocess.yaml'),
                                  root=stages.root, workers=7)
    assert config.replay['workers'] == config.preprocess.workers == 7


def test_runs_output_mode_is_rejected(stages: Stages) -> None:
    stages.config.replay['output_mode'] = 'runs'
    with pytest.raises(ValueError, match='output_mode=single'):
        pipeline.check(stages.config, stages.root)
    assert stages.calls == []


@pytest.mark.parametrize('output', ['engine/derived', 'replay/derived', '.'])
def test_overlapping_output_paths_are_rejected(stages: Stages, output: str) -> None:
    with pytest.raises(ValueError, match='separate|overlap'):
        config = replace(stages.config, preprocess=replace(
            stages.config.preprocess, output=stages.root / output))
        pipeline.check(config, stages.root)
    assert stages.calls == []


@pytest.mark.parametrize('content', [None, '{}', '{broken'])
def test_missing_or_invalid_catalog_fails_preflight(stages: Stages, content: str | None) -> None:
    path = stages.root / 'catalog.json'
    if content is not None:
        path.write_text(content)
    config = replace(stages.config, preprocess=replace(stages.config.preprocess, catalog=path))
    with pytest.raises((OSError, ValueError)):
        pipeline.check(config, stages.root)
    assert stages.calls == []


def test_pipeline_locks_both_outputs_for_the_entire_handoff(stages: Stages) -> None:
    with pipeline._locked(stages.config):
        for config in (stages.config, replace(stages.config, replay=dict(
                stages.config.replay, output=str(stages.root / 'other-replay')),
                preprocess=replace(stages.config.preprocess, batches=(stages.root / 'other-replay',))),
                replace(stages.config, preprocess=replace(
                    stages.config.preprocess, output=stages.root / 'other-prepared'))):
            with pytest.raises(ValueError, match='locked'):
                pipeline.run(config, stages.root)
    assert stages.calls == []
    assert pipeline.run(stages.config, stages.root)['complete']


def test_status_reads_existing_stages_without_pipeline_state(
    stages: Stages, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stages.publish()
    stages.config.preprocess.output.mkdir()
    (stages.config.preprocess.output / store.DATABASE_NAME).touch()
    monkeypatch.setattr(store, 'status', lambda output: dict(
        complete=True, phase='complete', summary=dict(succeeded=2, failed=0), rows=[]))
    (stages.root / 'engine' / 'version').unlink()
    result = pipeline.status(stages.config)
    assert result['complete'] and result['state'] == 'complete'
    assert result['preprocess']['summary']['succeeded'] == 2
    assert stages.calls == []


def test_status_keeps_active_preprocessing_running_with_failed_sources(
    stages: Stages, monkeypatch: pytest.MonkeyPatch,
) -> None:
    stages.config.preprocess.output.mkdir()
    (stages.config.preprocess.output / store.DATABASE_NAME).touch()
    monkeypatch.setattr(store, 'status', lambda output: dict(
        complete=False, phase='running', summary=dict(failed=1), rows=[]))

    def inspect() -> None:
        result = pipeline.status(stages.config)
        assert result['state'] == 'running' and result['phase'] == 'preprocess'
        assert result['preprocess']['summary']['failed'] == 1
        assert result['elapsed_seconds']['preprocess'] >= 0

    stages.during_preprocess = inspect
    pipeline.run(stages.config, stages.root)


def test_status_marks_abandoned_pipeline_failed(stages: Stages) -> None:
    stages.fail_preprocess = True
    with pytest.raises(RuntimeError):
        pipeline.run(stages.config, stages.root)
    state = pipeline.status(stages.config)
    state.update(state='running', stage_started=0)
    atomic_json(stages.config.state_path, state)
    result = pipeline.status(stages.config)
    assert result['state'] == 'failed' and not result['complete']
    assert 'interrupted' in result['error']


def test_cli_failure_is_nonzero_and_json_is_compact(
    stages: Stages, capsys: pytest.CaptureFixture[str],
) -> None:
    import json

    stages.failed = 1
    assert data.main(['run', '--replay-config', 'replay.yaml', '--preprocess-config',
                      'preprocess.yaml', '--no-progress']) == 1
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report['state'] == 'failed' and not report['complete']
    assert report['preprocess']['summary']['failed'] == 1
    assert 'rows' not in report['preprocess']
    assert captured.err == ''
