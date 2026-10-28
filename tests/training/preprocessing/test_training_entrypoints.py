"""Prepared SQL data must reach training and analysis without a trace manifest."""

import gzip
import json
import math
import shutil
from collections.abc import Callable
from multiprocessing.pool import ThreadPool
from pathlib import Path

import pytest
import torch

from cli.train import main
from encoding.prepared import PreparedSceneInput
from encoding.tensors import Vocabulary
from tests.training.preprocessing.test_core import make_cohort
from training.data.dataset import TraceDataset
from training.preprocessing import batch


def test_cli_trains_and_resumes_direct_sql_without_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cohort = make_cohort(tmp_path)
    monkeypatch.setattr(batch, 'run_worker', cohort.replay)
    monkeypatch.setattr(batch, '_cpu_pool', lambda workers: ThreadPool(workers))
    prepared = batch.run(cohort.config)
    assert prepared['complete'] and prepared['summary']['succeeded'] == 2
    assert len(cohort.calls) == 2
    assert (cohort.config.output / 'preprocessing.sqlite3').is_file()
    assert not (cohort.config.output / 'trace-manifest.json').exists()
    assert not list(cohort.config.output.glob('*.jsonl.gz'))
    shutil.rmtree(cohort.inputs.directory)
    shutil.rmtree(cohort.snapshot)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail('prepared SQL training must not use gzip or rebuild model inputs')

    for name in ('open', 'GzipFile', 'compress', 'decompress'):
        monkeypatch.setattr(gzip, name, forbidden)
    monkeypatch.setattr(PreparedSceneInput, 'from_scene', forbidden)
    monkeypatch.setattr('encoding.tensors.collate', forbidden)
    # SceneInput.from_dict still uses the canonical adapter to validate disk inputs.

    output = tmp_path / 'training'
    args = ['--set', f'data.dataset={cohort.config.output}',
        '--set', f'output.directory={output}',
        '--set', 'data.catalog=""',
            '--set', 'runtime.device=cpu',
            '--set', 'model.scene.width=8',
            '--set', 'model.scene.heads=2',
            '--set', 'model.trace.sdpa.heads=2',
            '--set', 'model.scene.layers=1',
            '--set', 'model.trace.layers=1',
            '--set', 'model.scene.summary_tokens=2',
            '--set', 'runtime.cpu_threads=2',
            '--set', 'optimizer.name=muon',
            '--set', 'lr_schedule.name=constant',
            '--set', 'evaluation.enabled=false',
            '--set', 'logging.tensorboard=false',
            '--set', 'logging.trackio=false']
    assert main(args + ['--set', 'training.epochs=1']) == 0
    checkpoint = output / 'checkpoints' / 'trace-latest.pt'
    first = torch.load(checkpoint, weights_only=True, map_location='cpu')
    assert first['version'] == 'scene-trace-training-v10'
    assert first['epoch'] == 1 and first['global_updates'] == 2
    assert first['phase'] == 'training' and first['position'] == 0
    assert len(first['optimizers']) == 2
    assert all(optimizer['state'] for optimizer in first['optimizers'])
    assert {int(state['step']) for state in first['optimizers'][1]['state'].values()} == {2}
    report = json.loads((output / 'bootstrap-metrics.json').read_text())
    assert report['train_runs'] == 2
    assert 'validation_runs' not in report
    assert report['epochs'][0]['optimizer_updates'] == 2
    assert report['epochs'][0]['effective_actions'] > 0
    assert math.isfinite(report['epochs'][0]['loss'])
    assert 'validation' not in report['epochs'][0]

    assert main(args + ['--set', 'training.epochs=2', '--resume', 'latest']) == 0
    resumed = torch.load(checkpoint, weights_only=True, map_location='cpu')
    assert resumed['epoch'] == 2 and resumed['global_updates'] == 4
    assert resumed['phase'] == 'training' and resumed['position'] == 0
    assert resumed['fingerprint'] == first['fingerprint']
    assert resumed['signature'] == first['signature']
    assert len(resumed['optimizers']) == 2
    assert {int(state['step']) for state in resumed['optimizers'][1]['state'].values()} == {4}
    assert any(not torch.equal(value, resumed['model'][name])
               for name, value in first['model'].items())
    assert all(torch.isfinite(value).all() for value in resumed['model'].values())
    report = json.loads((output / 'bootstrap-metrics.json').read_text())
    assert [row['epoch'] for row in report['epochs']] == [1, 2]
    assert [row['global_updates'] for row in report['epochs']] == [2, 4]
    assert all(row['optimizer_updates'] == 2 and row['effective_actions'] > 0
               and math.isfinite(row['loss']) for row in report['epochs'])
    assert all('validation' not in row for row in report['epochs'])
    assert all(row['autonomous_evaluation'] is None for row in report['epochs'])
    saved = torch.load(output / 'checkpoints' / 'trace-epoch-0002.pt',
                       weights_only=True, map_location='cpu')
    for name, value in resumed['model'].items():
        torch.testing.assert_close(value, saved['model'][name], rtol=0, atol=0)
    assert len(cohort.calls) == 2


def test_analysis_loads_prepared_dataset_and_checks_catalog(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / 'dataset'
    source.mkdir()
    (source / 'preprocessing.sqlite3').touch()
    catalog = json.loads(Path('data/catalog-24724944.json').read_text())
    vocabulary = Vocabulary.from_observations(()).with_catalog(catalog)
    inputs = TraceDataset(((), ()), (0, 1), (), vocabulary, 'prepared-fixture')
    calls: list[Path] = []

    def load(directory: Path, *, validation_fraction: float = 0.0,
             split_seed: int = 42,
             on_progress: Callable[[int, int], None] | None = None) -> TraceDataset:
        assert validation_fraction == 0.0 and split_seed == 42
        calls.append(directory)
        return inputs

    monkeypatch.setattr('training.preprocessing.loading.load_dataset', load)
    output = tmp_path / 'report'
    args = ['--set', f'data.dataset={source}', '--set', f'output.directory={output}', '--analyze']
    assert main(args) == 0
    assert calls == [source]
    assert json.loads((output / 'parameters.json').read_text())['vocabulary_scope'] == 'corpus_and_catalog'

    changed = tmp_path / 'catalog.json'
    changed.write_text(json.dumps(dict(catalog, revision='different')))
    with pytest.raises(ValueError, match='词表与训练 catalog 不一致'):
        main(args + ['--set', f'data.catalog={changed}'])


def test_analysis_does_not_ignore_unfinished_preprocessing(tmp_path: Path) -> None:
    (tmp_path / 'preprocessing.sqlite3').touch()
    with pytest.raises(ValueError, match='preprocessing SQL schema'):
        main(['--set', f'data.dataset={tmp_path}', '--analyze'])


def test_prepared_cli_holdout_reaches_real_validation_and_logs_metrics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    cohort = make_cohort(tmp_path)
    monkeypatch.setattr(batch, 'run_worker', cohort.replay)
    monkeypatch.setattr(batch, '_cpu_pool', lambda workers: ThreadPool(workers))
    batch.run(cohort.config)
    output = tmp_path / 'holdout-training'
    overrides = {
        'data.dataset': str(cohort.config.output), 'output.directory': str(output),
        'data.catalog': '', 'data.validation_fraction': 0.05, 'data.split_seed': 42,
        'runtime.cpu_threads': 1, 'model.scene.width': 8, 'model.scene.heads': 2,
        'model.trace.sdpa.heads': 2, 'model.scene.layers': 1, 'model.trace.layers': 1,
        'model.scene.summary_tokens': 2, 'evaluation.enabled': False,
        'logging.tensorboard': False, 'logging.trackio': False,
    }
    args = [token for key, value in overrides.items()
            for token in ('--set', f'{key}={json.dumps(value)}')]
    assert main(args) == 0
    report = json.loads((output / 'bootstrap-metrics.json').read_text())
    assert report['train_runs'] == report['validation_runs'] == 1
    heldout = report['epochs'][0]['validation']
    assert math.isfinite(heldout['action_loss']) and heldout['effective_actions'] > 0
    membership = json.loads((output / 'dataset-split.json').read_text())
    assert {row['seed_hash'] for row in membership['train']}.isdisjoint(
        row['seed_hash'] for row in membership['validation'])
    assert membership['validation_fraction'] == 0.05
