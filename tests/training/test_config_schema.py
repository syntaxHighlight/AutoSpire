"""Canonical configuration has one owner for each option and unambiguous aliases."""

import json
from pathlib import Path

import pytest

from training.config import load_config, parse_args, resolved_config


def test_inference_cache_directory_roundtrips_and_cli_can_disable(tmp_path: Path) -> None:
    source = tmp_path / 'cache.yaml'
    source.write_text('runtime:\n  inference_cache_directory: .local/cache/inference-aot\n')
    args = parse_args(['--config', str(source), '--set', f'data.dataset={tmp_path}'])
    assert args.inference_cache_directory == '.local/cache/inference-aot'
    exported = resolved_config(args)
    assert exported['runtime']['inference_cache_directory'] == '.local/cache/inference-aot'
    source.write_text(json.dumps(exported))
    assert resolved_config(parse_args(['--config', str(source)])) == exported
    disabled = parse_args(['--config', str(source), '--set',
                           'runtime.inference_cache_directory=null'])
    assert disabled.inference_cache_directory is None
    assert resolved_config(disabled)['runtime']['inference_cache_directory'] is None


def test_inference_cache_directory_defaults_to_disabled(tmp_path: Path) -> None:
    args = parse_args(['--set', f'data.dataset={tmp_path}'])
    assert args.inference_cache_directory is None


@pytest.mark.parametrize('value', ['false', '12', '[]', '{}', '""', '"  "'])
def test_inference_cache_directory_rejects_invalid_values(tmp_path: Path, value: str) -> None:
    with pytest.raises(SystemExit, match='2'):
        parse_args(['--set', f'data.dataset={tmp_path}', '--set',
                    f'runtime.inference_cache_directory={value}'])


def test_legacy_configuration_exports_only_canonical_paths(tmp_path: Path) -> None:
    source = tmp_path / 'legacy.yaml'
    source.write_text('model:\n  dimension: 32\n  trace_width: 0\n  action_head_dimension: 0\n'
                      'trace:\n  accumulation_tokens: 123\n  accumulation_steps: 9\n'
                      'training:\n  threads: 2\n  compile_query_head: true\n'
                      'mps:\n  fast_math: true\nschedule:\n  name: cosine\n'
                      'checkpoint:\n  every_steps: 7\nevaluation:\n  workers: 2\n'
                      '  batch_size: 3\n  max_actions: 4\n')
    args = parse_args(['--config', str(source), '--set', f'data.dataset={tmp_path}'])
    exported = resolved_config(args)
    assert set(exported) == {'model', 'runtime', 'training', 'optimizer', 'lr_schedule',
                             'data', 'checkpoint', 'output', 'logging', 'evaluation'}
    assert exported['model']['scene']['width'] == 32
    assert exported['model']['trace']['width'] == 'auto'
    assert exported['model']['action_head'] == {'width': 'auto', 'heads': 'auto'}
    assert exported['runtime']['cpu_threads'] == 2
    assert exported['runtime']['compile_targets'] == ['query_head']
    assert exported['runtime']['mps']['fast_math'] is True
    assert exported['training']['accumulation'] == {'mode': 'tokens', 'target': 123}
    assert exported['checkpoint']['every_updates'] == 7
    assert exported['evaluation']['engine_workers'] == 2
    assert exported['evaluation']['inference_batch_size'] == 3
    assert exported['evaluation']['max_engine_steps'] == 4
    source.write_text(json.dumps(exported))
    assert resolved_config(parse_args(['--config', str(source)])) == exported


@pytest.mark.parametrize('document', [
    'model:\n  dimension: 128\n  scene:\n    width: 128\n',
    'training:\n  threads: 4\nruntime:\n  cpu_threads: 4\n',
    'mps:\n  fast_math: true\nruntime:\n  mps:\n    fast_math: true\n',
    'schedule:\n  name: constant\nlr_schedule:\n  name: constant\n',
    'evaluation:\n  workers: 4\n  engine_workers: 4\n',
    'checkpoint:\n  every_steps: 100\n  every_updates: 100\n',
    'trace:\n  accumulation_tokens: 8\ntraining:\n  accumulation:\n'
    '    mode: tokens\n    target: 8\n',
    'trace:\n  accumulation_steps: 1\ntraining:\n  accumulation:\n'
    '    mode: tokens\n    target: 8\n',
])
def test_duplicate_yaml_aliases_are_rejected_even_when_equal(
    tmp_path: Path, document: str,
) -> None:
    path = tmp_path / 'duplicate.yaml'
    path.write_text(document)
    with pytest.raises(ValueError, match='Duplicate configuration aliases'):
        load_config(path)


@pytest.mark.parametrize('document', [
    'model:\n  scene:\n    width: true\n',
    'model:\n  trace:\n    sdpa:\n      heads: 1.5\n',
    'model:\n  action_head:\n    heads: invalid\n',
    'runtime:\n  device: metal\n',
    'runtime:\n  cpu_threads: false\n',
    'training:\n  loader:\n    jit: false\n',
    'training:\n  accumulation:\n    mode: steps\n    target: 1\n',
    'training:\n  accumulation:\n    mode: tokens\n    target: 0\n',
    'training:\n  accumulation:\n    mode: tokens\n',
    'training:\n  accumulation:\n    target: 4\n',
    'evaluation:\n  inference_batch_size: true\n',
    'evaluation:\n  batch_wait_ms: true\n',
    'evaluation:\n  batch_wait_ms: -1\n',
    'evaluation:\n  batch_wait_ms: .inf\n',
    'evaluation:\n  batch_wait_ms: .nan\n',
])
def test_canonical_types_and_enums_are_validated(tmp_path: Path, document: str) -> None:
    path = tmp_path / 'invalid.yaml'
    path.write_text(document)
    with pytest.raises(SystemExit):
        parse_args(['--config', str(path), '--set', f'data.dataset={tmp_path}'])


@pytest.mark.parametrize('options,expected', [
    ([], (80, 1)),
    (['--set', 'training.accumulation.mode=microbatches',
        '--set', 'training.accumulation.target=3'], (0, 3)),
    (['--set', 'training.accumulation.mode=tokens',
        '--set', 'training.accumulation.target=40'], (40, 1)),
    (['--set', 'training.accumulation.mode=microbatches',
        '--set', 'training.accumulation.target=1'], (0, 1)),
    (['--set', 'training.accumulation.mode=tokens',
        '--set', 'training.accumulation.target=40',
        '--set', 'training.accumulation.mode=microbatches',
        '--set', 'training.accumulation.target=3'], (0, 3)),
    (['--set', 'training.accumulation.mode=microbatches',
        '--set', 'training.accumulation.target=3',
        '--set', 'training.accumulation.mode=tokens',
        '--set', 'training.accumulation.target=40'], (40, 1)),
])
def test_cli_accumulation_switches_yaml_mode(
    tmp_path: Path, options: list[str], expected: tuple[int, int],
) -> None:
    path = tmp_path / 'tokens.yaml'
    path.write_text('training:\n  accumulation:\n    mode: tokens\n    target: 80\n')
    args = parse_args(['--config', str(path), '--set', f'data.dataset={tmp_path}', *options])
    assert (args.accumulation_tokens, args.accumulation_steps) == expected


def test_tokens_cli_overrides_microbatch_yaml(tmp_path: Path) -> None:
    path = tmp_path / 'microbatches.yaml'
    path.write_text('training:\n  accumulation:\n    mode: microbatches\n    target: 3\n')
    args = parse_args(['--config', str(path), '--set', f'data.dataset={tmp_path}',
                       '--set', 'training.accumulation.mode=tokens',
                       '--set', 'training.accumulation.target=40'])
    assert resolved_config(args)['training']['accumulation'] == {'mode': 'tokens', 'target': 40}


def test_set_paths_override_canonical_yaml(tmp_path: Path) -> None:
    path = tmp_path / 'config.yaml'
    path.write_text('model:\n  scene:\n    width: 64\n    heads: 4\n'
                    '  action_head:\n    width: auto\n    heads: auto\n'
                    'runtime:\n  cpu_threads: 3\n')
    args = parse_args(['--config', str(path), '--set', f'data.dataset={tmp_path}',
                       '--set', 'model.scene.width=32',
                       '--set', 'model.scene.heads=2',
                       '--set', 'model.action_head.heads=4',
                       '--set', 'runtime.cpu_threads=2', '--set', 'evaluation.engine_workers=3',
                       '--set', 'evaluation.inference_batch_size=5',
                       '--set', 'evaluation.max_engine_steps=6',
                       '--set', 'checkpoint.every_updates=7'])
    assert (args.dimension, args.heads, args.action_heads, args.threads) == (32, 2, 4, 2)
    assert (args.eval_workers, args.eval_batch_size, args.eval_max_actions,
            args.checkpoint_every_steps) == (3, 5, 6, 7)


@pytest.mark.parametrize('options', [
    ['--dimension', '32', '--scene-width', '32'],
    ['--eval-workers=2', '--eval-engine-workers=2'],
])
def test_removed_cli_aliases_rejected(tmp_path: Path, options: list[str]) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', *options])


def test_unknown_evaluation_fast_math_has_migration_hint(tmp_path: Path) -> None:
    path = tmp_path / 'config.yaml'
    path.write_text('evaluation:\n  fast_math: true\n')
    with pytest.raises(ValueError, match=r'move it to runtime\.mps\.fast_math'):
        load_config(path)


def test_seed_holdout_configuration_roundtrips(tmp_path: Path) -> None:
    args = parse_args(['--set', f'data.dataset={tmp_path}', '--set',
                       'data.validation_fraction=0.05', '--set', 'data.split_seed=42'])
    assert args.validation_fraction == 0.05 and args.split_seed == 42
    exported = resolved_config(args)
    assert exported['data']['validation_fraction'] == 0.05
    assert exported['data']['split_seed'] == 42
    path = tmp_path / 'holdout.yaml'
    path.write_text(json.dumps(exported))
    assert resolved_config(parse_args(['--config', str(path)])) == exported


@pytest.mark.parametrize('fraction', ['-0.1', '1', '.nan', '.inf'])
def test_invalid_seed_holdout_fraction_rejected(tmp_path: Path, fraction: str) -> None:
    with pytest.raises(SystemExit, match='2'):
        parse_args(['--set', f'data.dataset={tmp_path}', '--set',
                    f'data.validation_fraction={fraction}'])
