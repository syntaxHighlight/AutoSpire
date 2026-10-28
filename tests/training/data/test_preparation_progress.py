"""Existing data traversals supply truthful totals without extra array decoding."""

import argparse
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import pytest

from cli import train
from monitoring.terminal import TrainingUI
from replay.artifacts import read_json, write_json
from replay.runtime import verification_key
from tests.training.data.test_replay_sql import make_inputs
from tests.training.preprocessing.test_core import Cohort
from tests.training.preprocessing.test_core import cohort as cohort
from tests.training.test_development_progress import ProgressUI
from tests.training.test_flow_iql_workflow import _fixture
from training import flow_iql
from training.config import parse_args
from training.data import transition_export
from training.data.dataset import TraceDataset
from training.data.replay import prepare_trace_inputs
from training.preprocessing import batch, loading


def certified_cohort(cohort: Cohort) -> None:
    """Supply the serial executor identity required by the real certificate validator."""
    runtime = dict(executor='autospire-replay-executor-v1', protocol='autospire-replay-records-v3')
    run_path = cohort.inputs.directory / 'run.json'
    run = read_json(run_path)
    run['identities'] = runtime
    write_json(run_path, run)
    for row in cohort.inputs.rows:
        path = cohort.inputs.directory / row['package']
        package = read_json(path)
        package['verification'].update(identity=runtime,
                                       key=verification_key(package['program'], runtime))
        write_json(path, package)
    assert batch.run(cohort.config)['complete']


def test_manifest_progress_counts_verified_sources_and_preserves_inputs(tmp_path: Path) -> None:
    make_inputs(tmp_path)
    expected = prepare_trace_inputs(tmp_path)
    progress: list[tuple[int, int]] = []
    actual = prepare_trace_inputs(tmp_path, on_progress=lambda done, total: progress.append((done, total)))
    assert progress == [(0, 2), (1, 2), (2, 2)]
    assert actual.fingerprint == expected.fingerprint
    assert actual.vocabulary == expected.vocabulary
    assert tuple(actual.trajectories) == tuple(expected.trajectories)

    (tmp_path / 'b.records.json').write_text('changed')
    progress.clear()
    with pytest.raises(ValueError, match='trace records content hash mismatch'):
        prepare_trace_inputs(tmp_path, on_progress=lambda done, total: progress.append((done, total)))
    assert progress == [(0, 2), (1, 2)]


def test_sql_preparation_reports_total_without_loading_arrays(
    cohort: Cohort, monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert batch.run(cohort.config)['complete']
    expected = prepare_trace_inputs(cohort.config.output)

    def forbidden_read(*args: object, **kwargs: object) -> None:
        raise AssertionError('length metadata must not load trajectory arrays')

    monkeypatch.setattr(loading, 'read_binary_trace_length', forbidden_read)
    monkeypatch.setattr(loading, 'read_trajectory', forbidden_read)
    progress: list[tuple[int, int]] = []
    actual = prepare_trace_inputs(cohort.config.output,
        on_progress=lambda done, total: progress.append((done, total)))
    assert progress == [(0, 2), (1, 2), (2, 2)]
    assert actual.fingerprint == expected.fingerprint
    assert actual.trace_lengths == expected.trace_lengths

    assert actual.trace_lengths is not None
    monkeypatch.setattr(loading, '_converted_lengths', lambda _directory, _meta, _count:
                        actual.trace_lengths)
    progress.clear()
    converted = prepare_trace_inputs(cohort.config.output,
        on_progress=lambda done, total: progress.append((done, total)))
    assert converted.trace_lengths == expected.trace_lengths
    assert progress == [(0, 2), (2, 2)]


def test_sql_length_failure_keeps_partial_progress(cohort: Cohort) -> None:
    assert batch.run(cohort.config)['complete']
    prepared = loading.load_dataset_metadata(cohort.config.output)
    entries = (prepared.entries[0], replace(prepared.entries[1],
               trace_layout='scene-action-v1', trace_tokens=3))
    progress: list[tuple[int, int]] = []
    with pytest.raises(ValueError, match='invalid alternating Trace length'):
        loading._current_lengths(cohort.config.output, entries, prepared.metadata,
            on_progress=lambda done, total: progress.append((done, total)))
    assert progress == [(0, 2), (1, 2)]


@pytest.mark.parametrize('selected', [None, ('a',)])
def test_transition_export_counts_selected_certificates_without_changing_payload(
    cohort: Cohort, selected: tuple[str, ...] | None,
) -> None:
    certified_cohort(cohort)
    output = cohort.config.output / 'transitions.json'
    expected = transition_export.export_prepared_transitions(
        cohort.config.output, output, run_hashes=selected)
    original = output.read_bytes()
    progress: list[tuple[int, int]] = []
    actual = transition_export.export_prepared_transitions(
        cohort.config.output, output, run_hashes=selected,
        on_progress=lambda done, total: progress.append((done, total)))
    total = 2 if selected is None else 1
    assert progress == [(done, total) for done in range(total + 1)]
    assert actual == expected
    assert output.read_bytes() == original


def test_transition_export_failure_does_not_complete_or_publish(cohort: Cohort) -> None:
    certified_cohort(cohort)
    package = cohort.inputs.directory / cohort.inputs.rows[1]['package']
    payload = read_json(package)
    payload['audit_note'] = 'changed content'
    write_json(package, payload)
    progress: list[tuple[int, int]] = []
    output = cohort.config.output / 'transitions.json'
    with pytest.raises(ValueError, match='package content hash mismatch: b'):
        transition_export.export_prepared_transitions(cohort.config.output, output,
            on_progress=lambda done, total: progress.append((done, total)))
    assert progress == [(0, 2), (1, 2)]
    assert not output.exists()


def test_cli_preparation_displays_source_totals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    make_inputs(tmp_path)
    args = parse_args(['--analyze', '--set', f'data.dataset={tmp_path}',
                       '--set', 'data.catalog=""', '--set', 'logging.trackio=false'])

    def analyze(args: argparse.Namespace, inputs: TraceDataset, ui: TrainingUI, *,
                measure: bool = False) -> int:
        assert len(inputs.trajectories) == 2
        return 0

    monkeypatch.setattr('training.analysis.analyze', analyze)
    ui = ProgressUI()
    previous = mx.default_device()
    try:
        assert train.run(args, ui) == 0
    finally:
        mx.set_default_device(previous)
    assert ui.records == [
        ('准备并校验训练轨迹 · 轨迹', None, 0),
        ('准备并校验训练轨迹 · 轨迹', 2, 0),
        ('准备并校验训练轨迹 · 轨迹', 2, 1),
        ('准备并校验训练轨迹 · 轨迹', 2, 2)]


def test_flow_training_passes_transition_progress_to_ui(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    args, inputs = _fixture(tmp_path)
    sidecar = Path(args.transition_sidecar)
    original = sidecar.read_bytes()
    sidecar.unlink()

    def export(directory: Path, output: Path, *,
               on_progress: Callable[[int, int], None] | None = None) -> dict[str, object]:
        assert directory == args.dataset
        assert on_progress is not None
        on_progress(0, 2)
        on_progress(1, 2)
        on_progress(2, 2)
        output.write_bytes(original)
        return {}

    monkeypatch.setattr(transition_export, 'export_prepared_transitions', export)
    ui = ProgressUI()
    assert flow_iql.train(args, inputs, ui, run_hashes=('closed', 'unknown')) == 0
    records = [record for record in ui.records if 'sidecar' in record[0]]
    assert records == [
        ('导出并认证原生转移 sidecar · 轨迹', None, 0),
        ('导出并认证原生转移 sidecar · 轨迹', 2, 0),
        ('导出并认证原生转移 sidecar · 轨迹', 2, 1),
        ('导出并认证原生转移 sidecar · 轨迹', 2, 2)]
