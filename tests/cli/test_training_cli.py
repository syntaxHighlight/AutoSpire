"""Training options, saved results and the model import boundary."""

import argparse
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import pytest

from cli import train
from monitoring.terminal import TrainingUI
from training.config import load_config, parse_args, resolved_config

ROOT = Path(__file__).parents[2]


@pytest.mark.parametrize('mode', ['--evaluate', '--evaluate-games'])
def test_evaluation_modes_accept_checkpoint_and_reject_training_options(mode: str) -> None:
    args = parse_args([mode, '--checkpoint', 'latest'])
    assert args.evaluate is (mode == '--evaluate')
    assert args.evaluate_games is (mode == '--evaluate-games')
    assert args.checkpoint == Path('latest')
    for conflicting in ('--resume', '--smoke'):
        with pytest.raises(SystemExit):
            parse_args([mode, conflicting])


def test_evaluation_modes_are_mutually_exclusive() -> None:
    with pytest.raises(SystemExit):
        parse_args(['--evaluate', '--evaluate-games'])


@pytest.mark.parametrize('mode', ['--evaluate', '--evaluate-games'])
def test_evaluation_entry_routes_to_checkpoint_without_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str,
) -> None:
    from encoding.vocabulary import Vocabulary
    from training import flow_iql
    from training.data import replay
    from training.data.dataset import TraceDataset

    vocabulary = Vocabulary.from_observations(())
    inputs = TraceDataset((), (), (), vocabulary, vocabulary.fingerprint())
    monkeypatch.setattr(replay, 'prepare_trace_inputs', lambda *_args, **_kwargs: inputs)
    calls: list[bool] = []

    def evaluate(args: argparse.Namespace, prepared: TraceDataset, ui: TrainingUI) -> int:
        assert prepared is inputs
        calls.append(args.evaluate_games)
        return 0

    monkeypatch.setattr(flow_iql, 'evaluate_checkpoint', evaluate)
    monkeypatch.setattr(flow_iql, 'train', lambda *_args, **_kwargs:
                        pytest.fail('independent evaluation must not train'))
    args = parse_args([mode, '--set', f'data.dataset={tmp_path}', '--set', 'data.catalog=""'])
    assert train.run(args, TrainingUI()) == 0
    assert calls == [mode == '--evaluate-games']


@pytest.mark.parametrize('options', [
    ['--inspect', '--analyze'], ['--inspect', '--resume'], ['--inspect', '--status'],
    ['--export-only'], ['--inspect', '--checkpoint', 'model.pt'],
    ['--inspect', '--inspect-port', '0'], ['--inspect', '--inspect-port', '65536'],
    ['--inspect', '--inspect-view', 'unknown'],
])
def test_inspection_rejects_conflicting_modes(options: list[str]) -> None:
    with pytest.raises(SystemExit):
        parse_args(options)


def test_export_only_does_not_launch_netron(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    def export(args: argparse.Namespace, ui: TrainingUI) -> Path:
        assert args.inspect and args.export_only
        return tmp_path / 'model.onnx.json'

    monkeypatch.setattr(train, 'run', export)
    assert train.main(['--inspect', '--export-only']) == 0


def test_inspection_defaults_to_combined_and_can_select_previous_views() -> None:
    assert parse_args(['--inspect']).inspect_view == 'combined'
    assert parse_args(['--inspect', '--inspect-view', 'modules']).inspect_view == 'modules'
    assert parse_args(['--inspect', '--inspect-view', 'operators']).inspect_view == 'operators'


def test_training_entry_applies_overrides_without_mutating_process_argv(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = tmp_path / 'experiment.yaml'
    config.write_text('data:\n  dataset: data/source\nruntime:\n  device: gpu\n')
    calls: list[argparse.Namespace] = []

    def run(args: argparse.Namespace, ui: TrainingUI) -> int:
        calls.append(args)
        return 0

    monkeypatch.setattr(train, 'run', run)
    original = list(sys.argv)
    assert train.main(['--config', str(config), '--set', f'output.directory={tmp_path}',
                       '--set', 'runtime.device=cpu', '--resume']) == 0
    assert len(calls) == 1
    assert calls[0].device == 'cpu'
    assert calls[0].dataset == Path('data/source')
    assert calls[0].output == tmp_path
    assert calls[0].resume == 'latest'
    assert sys.argv == original


def test_explicit_dataset_uses_parser_defaults(tmp_path: Path) -> None:
    args = parse_args(['--set', f'data.dataset={tmp_path}', '--resume', 'point.pt'])
    assert args.config is None
    assert args.dataset == args.output == tmp_path
    assert args.resume == 'point.pt'
    assert args.bucket_size == args.batch_tokens == args.accumulation_tokens == 0
    assert args.eval_enabled
    assert resolved_config(args)['data'] == {
        'dataset': str(tmp_path), 'catalog': 'data/catalog-24724944.json',
        'validation_fraction': 0.0, 'split_seed': 42, 'transitions': str(tmp_path / 'transitions-v1.json'),
    }
    assert args.validation_fraction == 0.0
    assert args.split_seed == 42
    assert not parse_args(['--set', f'data.dataset={tmp_path}',
        '--set', 'evaluation.enabled=false']).eval_enabled


def test_scene_query_dimensions_configure_model_and_resolve(tmp_path: Path) -> None:
    from training.model_setup import model_config

    args = parse_args(['--set', f'data.dataset={tmp_path}', '--set', 'model.scene.width=32',
                       '--set', 'model.scene.summary_queries=3', '--set', 'model.scene.layers=2'])
    config = model_config(args)
    assert (config.dimension, config.summary_queries, config.query_layers) == (32, 3, 2)
    assert resolved_config(args)['model']['scene']['summary_queries'] == 3


@pytest.mark.parametrize('field', [
    'identity_width', 'category_width', 'number_width', 'attribute_width',
])
@pytest.mark.parametrize('invalid', ['0', '-1', 'true', '1.5', 'auto'])
def test_scene_field_widths_reject_invalid_values(
    tmp_path: Path, field: str, invalid: str,
) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}',
                    '--set', f'model.scene.fields.{field}={invalid}'])


@pytest.mark.parametrize('key,value', [('validation_fraction', '0.2'), ('split_seed', '42')])
def test_split_options_use_canonical_yaml_and_overrides(
    tmp_path: Path, key: str, value: str,
) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', '--' + key.replace('_', '-'), value])
    config = tmp_path / 'obsolete.yaml'
    config.write_text(f'data:\n  dataset: data/source\n  {key}: {value}\n')
    expected = float(value) if key == 'validation_fraction' else int(value)
    assert load_config(config)[key] == expected
    assert getattr(parse_args(['--config', str(config)]), key) == expected
    override = parse_args(['--set', f'data.dataset={tmp_path}', '--set', f'data.{key}={value}'])
    assert getattr(override, key) == expected


def test_trace_batching_yaml_and_cli_overrides(tmp_path: Path) -> None:
    config = tmp_path / 'batching.yaml'
    config.write_text('data:\n  dataset: data/source\ntraining:\n  batching:\n    length_sort_window: 128\n'
                      '    max_padded_events: 4096\n    max_trajectories: 8\n'
                      '  accumulation:\n    mode: tokens\n    target: 16384\n')
    args = parse_args(['--config', str(config), '--set', 'training.batching.max_padded_events=2048',
                       '--set', 'training.accumulation.mode=microbatches',
                       '--set', 'training.accumulation.target=3'])
    assert (args.bucket_size, args.batch_tokens, args.batch_size) == (128, 2048, 8)
    assert (args.accumulation_tokens, args.accumulation_steps) == (0, 3)


@pytest.mark.parametrize('path', ['training.batching.length_sort_window', 'training.batching.max_padded_events', 'training.accumulation.target'])
def test_negative_batching_settings_are_rejected(path: str, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', '--set', f'{path}=-1'])


def test_default_training_uses_the_current_trace_configuration() -> None:
    args = parse_args([])
    assert args.config == Path('configs/train/flow-iql.yaml')
    assert args.dataset == Path(load_config(args.config)['dataset'])
    assert args.output == Path(load_config(args.config)['output'])
    configured = load_config(args.config)
    assert (args.bucket_size, args.batch_tokens, args.batch_size) == (
        configured['bucket_size'], configured['batch_tokens'], configured['batch_size'])
    assert args.accumulation_tokens == configured['accumulation_tokens']
    assert (args.scene_batch_size, args.scene_entity_slots) == (
        configured['scene_batch_size'], configured['scene_entity_slots'])
    assert args.flow_beam_width == 32
    assert args.checkpoint_every_steps == 100
    assert args.checkpoint_keep_last == 3


def test_scene_batching_config_and_cli_overrides(tmp_path: Path) -> None:
    config = tmp_path / 'scene-batching.yaml'
    config.write_text('data:\n  dataset: data/source\nruntime:\n  scene_batching:\n'
                      '    max_scenes: 7\n    max_entities: 1234\n')
    args = parse_args(['--config', str(config), '--set', 'runtime.scene_batching.max_scenes=5'])
    assert (args.scene_batch_size, args.scene_entity_slots) == (5, 1234)
    assert load_config(config)['scene_entity_slots'] == 1234


def test_data_loader_config_defaults_and_cli_overrides(tmp_path: Path) -> None:
    defaults = parse_args(['--set', f'data.dataset={tmp_path}'])
    assert defaults.data_workers == 0
    assert defaults.prefetch_factor == 1
    config = tmp_path / 'loader.yaml'
    config.write_text('data:\n  dataset: data/source\ntraining:\n  loader:\n'
                      '    workers: 2\n    prefetch_batches: 3\n')
    args = parse_args(['--config', str(config),
        '--set', 'training.loader.workers=1',
        '--set', 'training.loader.prefetch_batches=4'])
    assert (args.data_workers, args.prefetch_factor) == (1, 4)
    assert resolved_config(args)['training']['loader']['workers'] == 1


@pytest.mark.parametrize('options', [
    ['--set', 'training.loader.workers=-1'], ['--set', 'training.loader.prefetch_batches=0'],
])
def test_invalid_data_loader_settings_are_rejected(
    options: list[str], tmp_path: Path,
) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', *options])


@pytest.mark.parametrize('path', [
    'runtime.scene_batching.max_scenes', 'runtime.scene_batching.max_entities',
])
def test_scene_batching_budgets_must_be_positive(path: str, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', '--set', f'{path}=0'])


@pytest.mark.parametrize('field', [
    'max_scenes', 'max_entities',
])
def test_nonpositive_scene_batching_yaml_is_rejected(field: str, tmp_path: Path) -> None:
    config = tmp_path / 'invalid-scene-batching.yaml'
    config.write_text(f'data:\n  dataset: data/source\nruntime:\n  scene_batching:\n    {field}: -1\n')
    with pytest.raises(SystemExit):
        parse_args(['--config', str(config)])


def test_checkpoint_frequency_and_retention_config_override(tmp_path: Path) -> None:
    config = tmp_path / 'checkpoint-config.yaml'
    config.write_text('data:\n  dataset: data/source\ncheckpoint:\n'
                      '  every_updates: 0\n  keep_last: 5\n')
    args = parse_args(['--config', str(config), '--set', 'checkpoint.every_updates=17',
                       '--set', 'checkpoint.keep_last=2'])
    assert (args.checkpoint_every_steps, args.checkpoint_keep_last) == (17, 2)
    assert resolved_config(args)['checkpoint']['keep_last'] == 2


@pytest.mark.parametrize('option,value', [
    ('--set', 'checkpoint.every_updates=-1'), ('--set', 'checkpoint.keep_last=0'),
])
def test_invalid_checkpoint_settings_are_rejected(
    option: str, value: str, tmp_path: Path,
) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', option, value])


def test_nonpositive_checkpoint_retention_yaml_is_rejected(tmp_path: Path) -> None:
    config = tmp_path / 'invalid-checkpoint-config.yaml'
    config.write_text('data:\n  dataset: data/source\ncheckpoint:\n  keep_last: 0\n')
    with pytest.raises(SystemExit):
        parse_args(['--config', str(config)])


def test_measure_options_are_independent_and_validated(tmp_path: Path) -> None:
    defaults = parse_args(['--set', f'data.dataset={tmp_path}', '--measure'])
    assert (defaults.measure_warmup, defaults.measure_steps,
            defaults.measure_memory_interval_ms) == (1, 3, 10.0)
    measured = parse_args(['--set', f'data.dataset={tmp_path}', '--measure', '--measure-warmup', '0',
                           '--measure-steps', '2', '--measure-memory-interval-ms', '2.5'])
    assert (measured.measure_warmup, measured.measure_steps,
            measured.measure_memory_interval_ms) == (0, 2, 2.5)
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', '--measure-warmup', '0'])


@pytest.mark.parametrize('option,value', [
    ('--measure-warmup', '-1'), ('--measure-steps', '0'),
    ('--measure-memory-interval-ms', '0'), ('--measure-memory-interval-ms', 'nan'),
    ('--measure-memory-interval-ms', 'inf'),
])
def test_invalid_measure_settings_are_rejected(
    option: str, value: str, tmp_path: Path,
) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', '--measure', option, value])


def test_live_dashboard_configuration_and_override(tmp_path: Path) -> None:
    assert parse_args(['--set', f'data.dataset={tmp_path}']).live_dashboard
    config = tmp_path / 'dashboard.yaml'
    config.write_text(f'data:\n  dataset: {tmp_path}\nlogging:\n  live_dashboard: false\n')
    args = parse_args(['--config', str(config)])
    assert not args.live_dashboard
    assert resolved_config(args)['logging']['live_dashboard'] is False
    assert parse_args(['--config', str(config),
        '--set', 'logging.live_dashboard=true']).live_dashboard
    assert not parse_args(['--set', f'data.dataset={tmp_path}',
        '--set', 'logging.live_dashboard=false']).live_dashboard


@pytest.mark.parametrize('options,expected', [
    (['--set', 'logging.trackio=true'], True), (['--set', 'logging.trackio=true',
        '--set', 'logging.live_dashboard=false'], False),
    (['--set', 'logging.trackio=false'], False), (['--set', 'logging.trackio=true', '--analyze'], False),
    (['--set', 'logging.trackio=true', '--measure'], False), (['--set', 'logging.trackio=true', '--evaluate'], False),
    (['--set', 'logging.trackio=true', '--evaluate-games'], False),
])
def test_training_entry_integrates_dashboard_without_changing_other_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, options: list[str], expected: bool,
) -> None:
    from monitoring import tracking

    events: list[str] = []

    @contextmanager
    def dashboard(**kwargs: object) -> Iterator[None]:
        assert kwargs['enabled'] is expected
        assert kwargs['host'] == '0.0.0.0'
        assert kwargs['port'] == 17860
        events.append('enter')
        try:
            yield
        finally:
            events.append('exit')

    def run(args: argparse.Namespace, ui: TrainingUI) -> int:
        events.append('run')
        return 0

    monkeypatch.setattr(tracking, 'training_dashboard', dashboard)
    monkeypatch.setattr(train, 'run', run)
    assert train.main(['--set', f'data.dataset={tmp_path}',
                       '--set', 'logging.dashboard_host=0.0.0.0',
                       '--set', 'logging.dashboard_port=17860', *options]) == 0
    assert events == ['enter', 'run', 'exit']


def test_independent_dashboard_does_not_start_training(monkeypatch: pytest.MonkeyPatch) -> None:
    from monitoring import tracking

    launches: list[dict[str, object]] = []

    def launch(**kwargs: object) -> None:
        launches.append(kwargs)

    def run(args: argparse.Namespace, ui: TrainingUI) -> int:
        pytest.fail('dashboard-only mode must not train')

    monkeypatch.setattr(tracking, 'launch_dashboard', launch)
    monkeypatch.setattr(train, 'run', run)
    assert train.main(['--dashboard', '--set', 'logging.dashboard_host=0.0.0.0',
                       '--set', 'logging.dashboard_port=17860']) == 0
    assert len(launches) == 1
    assert launches[0]['host'] == '0.0.0.0'
    assert launches[0]['port'] == 17860


def test_dashboard_defaults_to_loopback_and_records_configured_host(tmp_path: Path) -> None:
    config = tmp_path / 'minimal.yaml'
    config.write_text('{}\n')
    assert parse_args(['--dashboard', '--config', str(config)]).dashboard_host == '127.0.0.1'
    args = parse_args(['--dashboard', '--set', 'logging.dashboard_host=0.0.0.0'])
    assert resolved_config(args)['logging']['dashboard_host'] == '0.0.0.0'


@pytest.mark.parametrize('host', ['', ' ', '127.0.0.1\n'])
def test_dashboard_cli_rejects_empty_or_whitespace_host(host: str) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--dashboard', '--set', f'logging.dashboard_host={json.dumps(host)}'])


def test_help_works_from_real_entry() -> None:
    result = subprocess.run(
        [sys.executable, '-m', 'cli.train', '--help'], capture_output=True, text=True, cwd=ROOT,
    )
    assert result.returncode == 0, result.stderr
    assert '--resume' in result.stdout and '--config' in result.stdout
    assert '--set' in result.stdout and '--status' in result.stdout
    assert '--dataset' not in result.stdout
    assert '--evaluate' in result.stdout and '--evaluate-games' in result.stdout
    help_text = ' '.join(result.stdout.split())
    assert 'offline development set only' in help_text
    assert 'native games only' in help_text and '--eval-enabled' not in result.stdout
    assert '--validation-fraction' not in result.stdout and '--split-seed' not in result.stdout


def test_status_resolves_yaml_output_and_cli_override(tmp_path: Path) -> None:
    output = tmp_path / 'run'
    output.mkdir()
    config = tmp_path / 'experiment.yaml'
    config.write_text(f'output:\n  directory: {output}\ndata:\n  dataset: data/source\n')
    assert parse_args(['--config', str(config), '--status']).output == output
    assert parse_args(['--config', str(config), '--status',
        '--set', f'output.directory={tmp_path}']).output == tmp_path


def test_status_reads_saved_results_without_modifying_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    metrics = tmp_path / 'bootstrap-metrics.json'
    metrics.write_text(json.dumps({'epochs': [
        {'epoch': 2, 'loss': 0.5, 'autonomous_evaluation': {
            'complete': True, 'metrics': {'games': 10, 'macro_win_rate': 0.3,
                                        'victory': 3, 'death': 5, 'timeout': 1, 'engine_error': 1,
                                        'ironclad/win_rate': 0.5}}},
        {'epoch': 3, 'loss': 0.4, 'autonomous_evaluation': None},
    ]}))
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    assert train.main(['--status', '--set', f'output.directory={tmp_path}']) == 0
    output = capsys.readouterr().out
    assert '已完成 epoch：3' in output and '训练损失：0.4000' in output
    assert '真实游戏评估 epoch：2' in output and '评估完成：是' in output
    assert '评估局数：10' in output and '角色等权胜率：30.0%' in output
    assert 'IRONCLAD | 暂无结果 | 50.0% | 暂无结果 | 暂无结果' in output
    assert '胜 / 负 / 超时 / 引擎错误：3 / 5 / 1 / 1' in output
    assert '验证损失' not in output and '准确率' not in output
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize('saved', [
    {}, {'epochs': []}, {'epochs': None}, {'epochs': [None]},
    {'epochs': [{'epoch': 1, 'loss': 0.5, 'validation': {'loss': 0.6}}]},
    {'epochs': [{'epoch': 1, 'autonomous_evaluation': {'metrics': None}}]},
])
def test_status_without_games_omits_offline_validation(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], saved: dict[str, object],
) -> None:
    (tmp_path / 'bootstrap-metrics.json').write_text(json.dumps(saved))
    assert train.main(['--status', '--set', f'output.directory={tmp_path}']) == 0
    output = capsys.readouterr().out
    assert '真实游戏评估：暂无结果' in output
    assert '验证损失' not in output and '准确率' not in output


def test_status_outside_project_does_not_import_torch_or_start_an_engine(tmp_path: Path) -> None:
    code = (
        "import sys; from cli.train import main; "
        "assert main(['--status', '--set', f'output.directory={sys.argv[1]}']) == 0; "
        "assert 'torch' not in sys.modules; assert 'mlx.core' not in sys.modules; assert 'game.engine' not in sys.modules"
    )
    subprocess.run([sys.executable, '-c', code, str(tmp_path)], cwd=tmp_path, check=True,
                   env=dict(os.environ, PYTHONPATH=str(ROOT / 'src')))


@pytest.mark.parametrize('mode', [None, '--dry-run', '--smoke', '--evaluate', '--evaluate-games', '--inspect',
                                  '--analyze', '--measure', '--status', '--dashboard'])
def test_memory_supervision_is_only_for_full_flow_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str | None,
) -> None:
    from training import memory_restart

    supervised: list[list[str]] = []

    def supervise(command: list[str], *, max_restarts: int) -> int:
        assert max_restarts == 2
        supervised.append(command)
        return 0

    monkeypatch.setattr(memory_restart, 'supervise', supervise)
    monkeypatch.setattr(train, 'run', lambda _args, _ui: 0)
    from monitoring import tracking
    monkeypatch.setattr(tracking, 'launch_dashboard', lambda **_kwargs: None)
    from monitoring import model_viewer
    monkeypatch.setattr(model_viewer, 'netron_backend', lambda: None)
    argv = ['--config', 'configs/train/flow-iql.yaml', '--set', f'output.directory={tmp_path}',
            '--set', 'logging.trackio=false', '--set', 'runtime.device=cpu']
    if mode is not None:
        argv.append(mode)
    assert train.main(argv) == 0
    assert supervised == ([] if mode is not None else [[sys.executable, '-m', 'cli.train', *argv]])


def test_supervised_child_never_recursively_supervises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from training import memory_restart

    monkeypatch.setenv(memory_restart.CHILD_TOKEN_ENV, 'child-token')
    monkeypatch.setattr(memory_restart, 'supervise', lambda *_args, **_kwargs:
                        pytest.fail('child recursively supervised'))
    monkeypatch.setattr(train, 'run', lambda _args, _ui: 0)
    assert train.main(['--config', 'configs/train/flow-iql.yaml',
                       '--set', f'output.directory={tmp_path}',
                       '--set', 'logging.trackio=false', '--set', 'runtime.device=cpu']) == 0


def test_status_reads_committed_mlx_progress_without_loading_the_checkpoint(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    path = tmp_path / 'checkpoints' / 'flow-iql-latest.safetensors'
    path.parent.mkdir()
    path.write_bytes(b'status does not load this native checkpoint')
    (tmp_path / 'flow-iql-progress.json').write_text(json.dumps(dict(
        stage='joint', phase='training', global_updates=17,
        latest_update=dict(flow_loss=.25, q_loss=.1, v_loss=.05, decisions=20, trace_positions=39))))
    before = {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    assert train.main(['--status', '--set', f'output.directory={tmp_path}']) == 0
    result = capsys.readouterr().out
    assert '训练阶段：joint' in result and '已提交更新：17' in result
    assert 'flow-iql-latest.safetensors' in result and 'Flow loss：0.2500' in result
    assert {p: p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()} == before
