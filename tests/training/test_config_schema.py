"""The production configuration describes one MLX model and roundtrips exactly."""

import json
from pathlib import Path

import pytest

from policy.mlx_config import MLXPolicyConfig
from training.config import load_config, parse_args, resolved_config


def test_defaults_match_the_shared_mlx_model_and_native_execution(tmp_path: Path) -> None:
    args = parse_args(['--set', f'data.dataset={tmp_path}'])
    model = MLXPolicyConfig()
    assert (args.dimension, args.heads, args.summary_queries, args.query_layers) == (
        model.dimension, model.scene_heads, model.summary_queries, model.query_layers)
    assert args.scene_repeats == model.scene_repeats == 2
    assert (args.trace_width, args.trace_layers, args.trace_loops, args.max_decisions) == (
        model.trace_dimension, model.trace_layers, model.trace_loops, model.max_decisions)
    assert (args.flow_dimension, args.flow_heads, args.flow_layers, args.flow_steps) == (
        model.flow_dimension, model.flow_heads, model.flow_layers, model.flow_steps)
    assert args.flow_beam_width == model.flow_beam_width
    assert (args.gdn_chunk_size, args.recompute) == (64, True)
    assert (args.scene_batch_size, args.scene_entity_slots) == (32, 8192)
    assert args.cache_limit_gib == 2.0
    exported = resolved_config(args)
    assert 'architecture' not in exported['model']
    assert 'backend' not in exported['model']['trace']
    assert 'action_head' not in exported['model']
    assert 'mps' not in exported['runtime']
    assert 'workflow' not in exported['training']
    assert 'tensorboard' not in exported['logging']
    assert not hasattr(args, 'tensorboard')
    path = tmp_path / 'resolved.yaml'
    path.write_text(json.dumps(exported))
    assert resolved_config(parse_args(['--config', str(path)])) == exported


@pytest.mark.parametrize('value', ['true', 'false'])
def test_removed_tensorboard_setting_explains_migration_in_yaml_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], value: str,
) -> None:
    path = tmp_path / 'obsolete.yaml'
    path.write_text(f'logging:\n  tensorboard: {value}\n')
    message = 'remove logging.tensorboard; TensorBoard support has been removed'
    with pytest.raises(ValueError, match=message):
        load_config(path)
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}',
                    '--set', f'logging.tensorboard={value}'])
    assert message in capsys.readouterr().err


@pytest.mark.parametrize('assignment', [
    'model.architecture=scene-trace', 'model.action_head.mode=flow',
    'model.scene.summary_tokens=4',
    'model.trace.backend=gdn2', 'model.trace.gdn2.heads=16',
    'model.trace.gdn.heads=16', 'model.trace.gdn.key_width=128',
    'model.trace.sdpa.heads=8', 'model.limits.trace_tokens=32768',
    'training.workflow=flow-iql', 'training.activation_checkpointing=true',
    'training.epochs=4', 'runtime.scene_attention=tilelang',
    'runtime.mps.fast_math=false', 'runtime.cpu_threads=4',
    'runtime.compile_targets=[scene]', 'runtime.inference_cache_directory=cache',
    'model.flow.schedule=linear',
])
def test_obsolete_architecture_and_framework_settings_are_rejected(
    tmp_path: Path, assignment: str,
) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', '--set', assignment])


def test_fixed_flow_schedule_is_rejected_in_yaml(tmp_path: Path) -> None:
    path = tmp_path / 'obsolete.yaml'
    path.write_text('model:\n  flow:\n    schedule: linear\n')
    with pytest.raises(ValueError, match='Unknown configuration field: model.flow.schedule'):
        load_config(path)


@pytest.mark.parametrize(('old', 'new'), [
    ('model.scene.query_layers', 'model.scene.layers'),
    ('runtime.scene_batching.max_entity_slots', 'runtime.scene_batching.max_entities'),
    ('training.batching.max_padded_tokens', 'training.batching.max_padded_events'),
    ('training.batching.length_bucket_size', 'training.batching.length_sort_window'),
])
def test_renamed_fields_explain_migration_in_yaml_and_cli(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], old: str, new: str,
) -> None:
    path = tmp_path / 'obsolete.yaml'
    path.write_text(f'{old}: 2\n')
    message = f'replace {old} with {new}'
    with pytest.raises(ValueError, match=message):
        load_config(path)
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', '--set', f'{old}=2'])
    assert message in capsys.readouterr().err


def test_event_and_scene_group_budgets_export_only_the_new_public_keys(tmp_path: Path) -> None:
    args = parse_args(['--set', f'data.dataset={tmp_path}',
                       '--set', 'training.batching.max_padded_events=1234',
                       '--set', 'training.batching.length_sort_window=17',
                       '--set', 'runtime.scene_batching.max_entities=5678'])
    assert (args.batch_tokens, args.bucket_size, args.scene_entity_slots) == (1234, 17, 5678)
    exported = resolved_config(args)
    assert exported['training']['batching'] == {
        'max_trajectories': 1, 'max_padded_events': 1234, 'length_sort_window': 17,
    }
    assert exported['runtime']['scene_batching'] == {'max_scenes': 32, 'max_entities': 5678}
    assert exported['model']['scene']['layers'] == args.query_layers
    assert 'query_layers' not in exported['model']['scene']


@pytest.mark.parametrize('document', [
    'runtime:\n  device: cpu\n  device: cpu\n',
    'runtime.device: cpu\nruntime:\n  device: cpu\n',
])
def test_duplicate_yaml_fields_remain_errors(tmp_path: Path, document: str) -> None:
    path = tmp_path / 'duplicate.yaml'
    path.write_text(document)
    with pytest.raises(ValueError, match='[Dd]uplicate'):
        load_config(path)


@pytest.mark.parametrize('assignment', [
    'model.scene.width=true', 'model.scene.layers=0',
    'model.scene.summary_queries=1.5', 'model.trace.repeats=-1',
    'model.trace.width=auto', 'model.flow.heads=7', 'model.limits.decisions=0',
    'runtime.gdn.chunk_size=0', 'runtime.recompute=1', 'runtime.compile.enabled=null',
    'training.loader.workers=-1', 'training.loader.backend=invalid',
    'training.iql.tau=1', 'training.iql.gamma=-1', 'training.iql.ema_rate=0',
    'training.stages.mc_epochs=2', 'training.loss.q_weight=-1',
    'optimizer.muon_adjust_lr_fn=match_rms_adamw',
    'evaluation.batch_wait_ms=.nan', 'evaluation.ascensions=[true]',
    'evaluation.unknown=4', 'model.scene=3',
])
def test_invalid_values_are_rejected_at_the_parse_boundary(
    tmp_path: Path, assignment: str,
) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}', '--set', assignment])


@pytest.mark.parametrize(('mode', 'target', 'expected'), [
    ('tokens', 65535, (65535, 1)), ('microbatches', 3, (0, 3)),
])
def test_trace_position_accumulation_roundtrips(
    tmp_path: Path, mode: str, target: int, expected: tuple[int, int],
) -> None:
    path = tmp_path / 'budget.yaml'
    path.write_text('training:\n  accumulation:\n    mode: tokens\n    target: 8192\n')
    args = parse_args(['--config', str(path), '--set', f'data.dataset={tmp_path}',
                       '--set', f'training.accumulation.mode={mode}',
                       '--set', f'training.accumulation.target={target}'])
    assert (args.accumulation_tokens, args.accumulation_steps) == expected
    assert args.max_decisions == 32768  # Full decision coverage, independent from 2T-1 positions.
    assert resolved_config(args)['training']['accumulation'] == {'mode': mode, 'target': target}


def test_yaml_accumulation_requires_both_fields(tmp_path: Path) -> None:
    path = tmp_path / 'partial.yaml'
    path.write_text('training:\n  accumulation:\n    mode: tokens\n')
    with pytest.raises(ValueError, match='requires both'):
        load_config(path)


def test_default_preset_selects_one_native_model_and_preserves_training_controls() -> None:
    args = parse_args([])
    assert args.config == Path('configs/train/flow-iql.yaml')
    assert (args.device, args.precision, args.optimizer) == ('gpu', 'bf16', 'muon')
    assert (args.bc_epochs, args.mc_epochs, args.joint_epochs) == (4, 0, 2)
    assert (args.batch_tokens, args.accumulation_tokens, args.max_decisions) == (2048, 8192, 32768)
    assert (args.dimension, args.heads, args.summary_queries, args.query_layers,
            args.scene_repeats) == (256, 8, 6, 2, 2)
    assert (args.trace_width, args.trace_layers, args.trace_loops) == (512, 1, 2)
    assert (args.flow_dimension, args.flow_layers) == (256, 2)
    assert (args.scene_batch_size, args.scene_entity_slots) == (64, 8192)
    assert args.flow_beam_width == 32
    assert args.cache_limit_gib == 2.0
    assert args.transition_sidecar.endswith('transitions-v1.json')
    assert args.validation_fraction == .05 and args.eval_workers == 32
