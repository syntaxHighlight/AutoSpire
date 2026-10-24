"""Module compilation options roundtrip without constraining checkpoint resume."""

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

import pytest
import torch

from monitoring.terminal import TrainingUI
from policy.scene_trace import SceneTracePolicy
from tests.training.test_value_training import _case
from training.analysis import analyze
from training.config import (
    compilation_signature,
    effective_compile_targets,
    parse_args,
    resolved_config,
)
from training.data.dataset import TraceDataset
from training.model_setup import configure_model_runtime
from training.trainer import train


def test_compile_targets_roundtrip_and_cli_overrides(tmp_path: Path) -> None:
    assert effective_compile_targets(parse_args(['--set', f'data.dataset={tmp_path}'])) == []
    config = tmp_path / 'training.yaml'
    legacy = ('training:\n  compile_targets: [query_head, scene]\n'
              '  compile_query_head: true\n')
    config.write_text(legacy)
    arguments = ['--config', str(config), '--set', f'data.dataset={tmp_path}']
    args = parse_args(arguments)
    assert args.compile_targets == ['scene', 'query_head']
    saved = resolved_config(args)
    assert saved['runtime']['compile_targets'] == ['scene', 'query_head']
    config.write_text(json.dumps(saved))
    assert resolved_config(parse_args(['--config', str(config)])) == saved
    config.write_text(legacy)
    assert effective_compile_targets(parse_args(
        arguments + ['--set', 'runtime.compile_targets=[scene]'])) == ['scene']
    assert effective_compile_targets(parse_args(
        arguments + ['--set', 'runtime.compile_targets=[]'])) == []
    assert effective_compile_targets(parse_args(
        arguments + ['--set', 'runtime.compile_targets=[action_encoder]'])) == ['action_encoder']


@pytest.mark.parametrize('value', ['scene', 'null', '[scene, scene]', '[trace]', '[1]', '[true]'])
def test_invalid_yaml_compile_targets_rejected(tmp_path: Path, value: str) -> None:
    config = tmp_path / 'invalid.yaml'
    config.write_text(f'training:\n  compile_targets: {value}\n')
    with pytest.raises(SystemExit):
        parse_args(['--config', str(config), '--set', f'data.dataset={tmp_path}'])


@pytest.mark.parametrize('targets', [['scene', 'scene'], ['trace']])
def test_invalid_cli_compile_targets_rejected(tmp_path: Path, targets: list[str]) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}',
            '--set', f'runtime.compile_targets={json.dumps(targets)}'])


def test_runtime_receives_effective_targets(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls: list[list[str]] = []

    def set_targets(model: SceneTracePolicy, targets: Sequence[str]) -> None:
        calls.append(list(targets))

    monkeypatch.setattr(SceneTracePolicy, 'set_compilation_targets', set_targets)
    model, _ = _case()
    args = parse_args(['--set', f'data.dataset={tmp_path}',
        '--set', 'runtime.compile_targets=[action_encoder, scene, query_head]'])
    configure_model_runtime(model, args)
    assert calls == [['scene', 'action_encoder', 'query_head']]


def test_compilation_signature_records_all_effective_targets() -> None:
    legacy = argparse.Namespace(compile_query_head=True, compile_targets=[])
    explicit = argparse.Namespace(compile_query_head=False, compile_targets=['query_head'])
    assert compilation_signature(legacy) == compilation_signature(explicit) == {
        'compile_query_head': True, 'compile_targets': ['query_head']}
    assert compilation_signature(argparse.Namespace(
        compile_query_head=False, compile_targets=[])) == {
        'compile_query_head': False, 'compile_targets': []}
    explicit.compile_targets = ['query_head', 'action_encoder', 'scene']
    assert compilation_signature(explicit) == {
        'compile_query_head': True, 'compile_targets': ['scene', 'action_encoder', 'query_head']}


def test_analysis_reports_effective_query_compilation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def set_targets(model: SceneTracePolicy, targets: Sequence[str]) -> None:
        pass

    monkeypatch.setattr(SceneTracePolicy, 'set_compilation_targets', set_targets)
    model, traces = _case()
    inputs = TraceDataset(traces[:1], (0,), (), model.vocabulary, 'compile-targets-fixture')
    args = parse_args(['--set', f'data.dataset={tmp_path}', '--analyze',
        '--set', 'runtime.compile_targets=[query_head]'])
    assert not args.compile_query_head
    assert analyze(args, inputs, TrainingUI(manage_signals=False)) == 0
    report = json.loads((tmp_path / 'parameters.json').read_text())
    assert report['compile_targets'] == ['query_head']
    assert report['compile_query_head'] is True
    assert resolved_config(args)['runtime']['compile_targets'] == ['query_head']


@pytest.mark.parametrize('query', [False, True])
def test_current_checkpoint_resumes_with_changed_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, query: bool,
) -> None:
    # Runtime compilation is independently tested by the model suite. This exercises
    # real updates and checkpoint I/O without backend compilation or native games.
    def set_targets(model: SceneTracePolicy, targets: Sequence[str]) -> None:
        pass

    monkeypatch.setattr(SceneTracePolicy, 'set_compilation_targets', set_targets)
    model, traces = _case()
    inputs = TraceDataset(traces[:1], (0,), (), model.vocabulary, 'compile-targets-fixture')
    options = ['--set', f"data.dataset={tmp_path / 'data'}",
        '--set', f"output.directory={tmp_path / 'run'}",
               '--set', 'model.scene.width=8',
               '--set', 'model.scene.heads=2',
               '--set', 'model.trace.sdpa.heads=2',
               '--set', 'model.scene.layers=1',
               '--set', 'model.trace.layers=1',
               '--set', 'model.scene.summary_tokens=2',
               '--set', 'runtime.cpu_threads=1',
               '--set', 'evaluation.enabled=false',
               '--set', 'logging.tensorboard=false',
               '--set', 'logging.trackio=false']
    targets = ['query_head'] if query else []
    first = parse_args(options + ['--set', f'runtime.compile_targets={json.dumps(targets)}'])
    assert train(first, inputs, TrainingUI(manage_signals=False)) == 0
    checkpoint = torch.load(tmp_path / 'run/checkpoints/trace-latest.pt', weights_only=True)
    assert 'compile_targets' not in checkpoint['signature']
    assert 'compile_query_head' not in checkpoint['signature']
    # Existing execution metadata does not become a compatibility requirement.
    checkpoint['signature'].update(compile_targets=targets, compile_query_head=query)
    torch.save(checkpoint, tmp_path / 'run/checkpoints/trace-latest.pt')
    resumed = parse_args(options + ['--resume', 'latest',
        '--set', 'training.epochs=2',
        '--set', f'runtime.compile_targets={json.dumps(targets)}'])
    assert train(resumed, inputs, TrainingUI(manage_signals=False)) == 0
    restored = torch.load(tmp_path / 'run/checkpoints/trace-latest.pt', weights_only=True)
    assert restored['global_updates'] == checkpoint['global_updates'] * 2
    assert restored['signature'] == {
        key: value for key, value in checkpoint['signature'].items()
        if key not in ('compile_targets', 'compile_query_head')}
    report = json.loads((tmp_path / 'run/bootstrap-metrics.json').read_text())
    assert report['compile_targets'] == (['query_head'] if query else [])
    assert report['compile_query_head'] is query
    changed = parse_args(options + ['--resume', 'latest',
        '--set', 'training.epochs=3',
        '--set', 'runtime.compile_targets=[scene, query_head]',
                                   '--set', 'training.activation_checkpointing=false'])
    assert train(changed, inputs, TrainingUI(manage_signals=False)) == 0
    report = json.loads((tmp_path / 'run/bootstrap-metrics.json').read_text())
    assert report['compile_targets'] == ['scene', 'query_head']
    assert len(report['epochs']) == 3
