"""Training options, saved results and the model import boundary."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cli import train
from monitoring.terminal import TrainingUI
from training.config import parse_args

ROOT = Path(__file__).parents[2]


def test_training_entry_applies_overrides_without_mutating_process_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / 'experiment.yaml'
    config.write_text('data:\n  dataset: data/source\ntraining:\n  device: mps\n')
    calls: list[argparse.Namespace] = []

    def run(args: argparse.Namespace, ui: TrainingUI) -> int:
        calls.append(args)
        return 0

    monkeypatch.setattr(train, 'run', run)
    original = list(sys.argv)
    assert train.main(['--config', str(config), '--output', str(tmp_path),
                       '--device', 'cpu', '--resume']) == 0
    assert len(calls) == 1
    assert calls[0].device == 'cpu'
    assert calls[0].dataset == Path('data/source')
    assert calls[0].output == tmp_path
    assert calls[0].resume == 'latest'
    assert sys.argv == original


def test_explicit_dataset_uses_parser_defaults(tmp_path: Path) -> None:
    args = parse_args(['--dataset', str(tmp_path), '--resume', 'point.pt'])
    assert args.config is None
    assert args.dataset == args.output == tmp_path
    assert args.resume == 'point.pt'


def test_default_training_uses_the_current_trace_configuration() -> None:
    args = parse_args([])
    assert args.config == Path('configs/train/scene-trace.yaml')
    assert args.architecture == 'scene-trace'
    assert args.dataset == Path('.local/data/replay-traces')
    assert args.output == Path('.local/training/scene-trace')


def test_help_works_from_real_entry() -> None:
    result = subprocess.run(
        [sys.executable, '-m', 'cli.train', '--help'], capture_output=True, text=True, cwd=ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert '--resume' in result.stdout and '--config' in result.stdout
    assert '--dataset' in result.stdout and '--status' in result.stdout


def test_status_resolves_yaml_output_and_cli_override(tmp_path: Path) -> None:
    output = tmp_path / 'run'
    output.mkdir()
    config = tmp_path / 'experiment.yaml'
    config.write_text(f'output:\n  directory: {output}\ndata:\n  dataset: data/source\n')
    assert parse_args(['--config', str(config), '--status']).output == output
    assert parse_args(['--config', str(config), '--status', '--output', str(tmp_path)]).output == tmp_path


def test_status_reads_saved_results_without_modifying_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    metrics = tmp_path / 'bootstrap-metrics.json'
    metrics.write_text(json.dumps({'epochs': [{'epoch': 2, 'loss': 0.5,
                        'validation': {'loss': 0.6, 'by_scene': {'combat': {'actions': 4, 'correct': 3}}}}]}))
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    assert train.main(['--status', '--output', str(tmp_path)]) == 0
    output = capsys.readouterr().out
    assert '75.0%' in output and '0.6000' in output
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_status_outside_project_does_not_import_torch_or_start_an_engine(tmp_path: Path) -> None:
    code = (
        "import sys; from cli.train import main; "
        "assert main(['--status', '--output', sys.argv[1]]) == 0; "
        "assert 'torch' not in sys.modules; assert 'game.engine' not in sys.modules"
    )
    subprocess.run([sys.executable, '-c', code, str(tmp_path)], cwd=tmp_path, check=True,
                   env=dict(os.environ, PYTHONPATH=str(ROOT / 'src')))
