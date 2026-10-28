"""Prepared SQL data must reach training and analysis without a trace manifest."""

import gzip
import json
import math
import shutil
from collections.abc import Callable, Iterator
from multiprocessing.pool import ThreadPool
from pathlib import Path

import mlx.core as mx
import pytest

from cli.train import main
from encoding.prepared import PreparedSceneInput
from encoding.vocabulary import Vocabulary
from tests.training.preprocessing.test_core import make_cohort
from training.data.dataset import TraceDataset
from training.preprocessing import batch


@pytest.fixture(autouse=True)
def preserve_mlx_device() -> Iterator[None]:
    """CLI entrypoints select their runtime; each test restores its caller's device."""
    previous = mx.default_device()
    try:
        yield
    finally:
        mx.set_default_device(previous)


@pytest.mark.parametrize('holdout', [0., .05])
def test_cli_trains_and_resumes_direct_sql_without_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, holdout: float,
) -> None:
    from training.data.replay import prepare_trace_inputs
    from training.data.transitions import (
        CertifiedTrajectory,
        CertifiedTransition,
        write_transition_sidecar,
    )
    from training.flow_iql_checkpoint import CHECKPOINT_NAME, WORKFLOW_VERSION, load_checkpoint

    cohort = make_cohort(tmp_path)
    monkeypatch.setattr(batch, 'run_worker', cohort.replay)
    monkeypatch.setattr(batch, '_cpu_pool', lambda workers: ThreadPool(workers))
    prepared = batch.run(cohort.config)
    assert prepared['complete'] and prepared['summary']['succeeded'] == 2
    inputs = prepare_trace_inputs(cohort.config.output)
    # The fixture supplies certified returns; certification eligibility itself is
    # covered at the native-transition boundary. Training consumes only arrays.
    certificates = []
    for entry, steps in zip(inputs.trajectories.entries, inputs.trajectories, strict=True):
        step = steps[0]
        assert step.action is not None
        certificates.append(CertifiedTrajectory(entry.run_hash, 'fixture-seed', (0,), (
            CertifiedTransition(0, 0, step.action, .5, None, True, False, True, 0,
                                None, 'native-boundaries-v1', (0,)),
        ), (.5,), None, {}))
    sidecar = tmp_path / 'certified-transitions.json'
    write_transition_sidecar(sidecar, certificates, dataset_fingerprint=inputs.fingerprint)
    shutil.rmtree(cohort.inputs.directory)
    shutil.rmtree(cohort.snapshot)

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail('prepared SQL training must not use gzip or rebuild model inputs')

    for name in ('open', 'GzipFile', 'compress', 'decompress'):
        monkeypatch.setattr(gzip, name, forbidden)
    monkeypatch.setattr(PreparedSceneInput, 'from_scene', forbidden)
    output = tmp_path / 'training'
    settings: dict[str, object] = {
        'data.dataset': str(cohort.config.output), 'data.catalog': '', 'data.transitions': str(sidecar),
        'output.directory': str(output), 'data.validation_fraction': holdout,
        'runtime.device': 'gpu', 'runtime.precision': 'fp32',
        'model.scene.width': 16, 'model.scene.heads': 2, 'model.scene.summary_queries': 2,
        'model.scene.query_layers': 1, 'model.trace.width': 32, 'model.trace.layers': 1,
        'model.trace.repeats': 1, 'model.flow.width': 16, 'model.flow.heads': 2,
        'model.flow.layers': 1, 'model.flow.steps': 2, 'model.flow.beam_width': 2,
        'training.stages.bc_epochs': 1, 'training.stages.mc_epochs': 1, 'training.stages.joint_epochs': 1,
        'training.batching.max_trajectories': 1, 'training.accumulation.mode': 'microbatches',
        'training.accumulation.target': 1, 'training.loader.workers': 0,
        'optimizer.name': 'muon', 'lr_schedule.name': 'constant', 'evaluation.enabled': False,
        'logging.tensorboard': False, 'logging.trackio': False,
        'runtime.memory_guard.soft_gib': 0, 'runtime.memory_guard.hard_gib': 0,
    }
    args = ['--config', 'configs/train/flow-iql.yaml', *(token for key, value in settings.items()
            for token in ('--set', f'{key}={json.dumps(value)}'))]
    assert main(args) == 0
    checkpoint = output / 'checkpoints' / CHECKPOINT_NAME
    state = load_checkpoint(checkpoint)
    assert state['version'] == WORKFLOW_VERSION and state['completed_stages'] == ['bc', 'mc', 'joint']
    assert state['global_updates'] == (3 if holdout else 6)
    assert len(state['optimizers']) == 1
    assert all(bool(mx.all(mx.isfinite(value))) for value in state['model'].values())
    report = json.loads((output / 'flow-iql-report.json').read_text())
    assert all(math.isfinite(row['flow_loss']) for row in report['updates'])
    assert len(report['development']) == (3 if holdout else 0)
    saved = checkpoint.read_bytes()
    assert main(args + ['--resume', 'latest']) == 0
    assert checkpoint.read_bytes() == saved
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
