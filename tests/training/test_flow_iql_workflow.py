"""Bounded staged training and resume through the public workflow boundary."""

import argparse
from pathlib import Path

import torch

from encoding.tensors import Vocabulary
from monitoring.terminal import TrainingUI
from training.config import parse_args
from training.data.dataset import TraceDataset
from training.model_setup import model_config


def test_flow_iql_production_config_parses_without_starting_training() -> None:
    args = parse_args(['--config', 'configs/train/flow-iql.yaml', '--dry-run'])
    assert args.workflow == 'flow-iql'
    assert (args.bc_epochs, args.mc_epochs, args.joint_epochs) == (4, 1, 4)
    assert args.output.name == 'flow-iql-v1'
    assert args.eval_ascensions == [0]
    assert args.eval_seed != 20261018
    config = model_config(args, Vocabulary.from_observations(()))
    assert config.action_mode == 'flow'
    assert config.flow_steps == 16 and config.flow_beam_width == 8


def _fixture(directory: Path) -> tuple[argparse.Namespace, TraceDataset]:
    from tests.policy.test_complete_action_distribution import selection
    from tests.policy.test_complete_action_value import terminal
    from training.data.dataset import TraceDataset
    from training.data.transitions import (
        CertifiedTrajectory,
        CertifiedTransition,
        write_transition_sidecar,
    )

    _, step = selection()
    assert step.action is not None
    datasets = TraceDataset(((step, step, terminal(True)), (step,)), (0, 1), (),
                            Vocabulary.from_observations([step.observation]), 'fixture-dataset')
    certificates = (
        CertifiedTrajectory('closed', 'seed1', (0, 1, 2), (
            CertifiedTransition(0, 0, step.action, .01, 1, False, False, True, 0, None,
                                'native-boundaries-v1', (0,)),
            CertifiedTransition(1, 1, step.action, 1., None, True, False, True, 0, None,
                                'native-boundaries-v1', (1,)),
        ), (1.01, 1.), None, {'source_reload': 0}),
        CertifiedTrajectory('unknown', 'seed2', (0,), (
            CertifiedTransition(0, 0, step.action, None, None, False, True, False, 0,
                                'unknown_successor', 'native-boundaries-v1', (0,)),
        ), None, {'decision': 'combat_play'}, {'source_reload': 1}),
    )
    sidecar = directory / 'transitions.json'
    write_transition_sidecar(sidecar, certificates, dataset_fingerprint=datasets.fingerprint)
    values = {
        'data.dataset': str(directory), 'data.catalog': '""', 'data.transitions': str(sidecar),
        'output.directory': str(directory / 'baseline'), 'runtime.device': 'cpu',
        'runtime.precision': 'fp32', 'runtime.cpu_threads': '1', 'runtime.compile_targets': '[]',
        'model.scene.width': '8', 'model.scene.heads': '2', 'model.scene.layers': '1',
        'model.scene.repeats': '1', 'model.scene.summary_tokens': '2',
        'model.trace.backend': 'sdpa', 'model.trace.sdpa.heads': '2',
        'model.trace.layers': '1', 'model.trace.repeats': '1',
        'model.action_head.width': '8', 'model.action_head.heads': '2',
        'model.value_head.width': '8', 'model.flow.layers': '1', 'model.flow.steps': '2',
        'model.flow.beam_width': '2', 'training.stages.bc_epochs': '1',
        'training.stages.joint_epochs': '1', 'training.batching.max_trajectories': '1',
        'training.batching.max_padded_tokens': '0', 'training.batching.length_bucket_size': '0',
        'training.accumulation.mode': 'microbatches', 'training.accumulation.target': '1',
        'training.loader.workers': '0', 'training.loader.jit': 'off', 'optimizer.name': 'adamw',
        'lr_schedule.name': 'constant', 'logging.trackio': 'false', 'logging.tensorboard': 'false',
        'evaluation.enabled': 'false', 'checkpoint.every_updates': '1',
    }
    arguments = ['--config', 'configs/train/flow-iql.yaml']
    for key, value in values.items():
        arguments.extend(('--set', f'{key}={value}'))
    return parse_args(arguments), datasets


def test_flow_iql_three_stages_and_resume_preserve_parameters_and_random_stream(tmp_path: Path) -> None:
    from policy.scene_trace import SceneTracePolicy
    from training.data.dataset import TraceDataset
    from training.flow_iql import train

    args, inputs = _fixture(tmp_path)
    assert isinstance(inputs, TraceDataset)
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    baseline = torch.load(args.output / 'checkpoints/flow-iql-latest.pt', weights_only=True)
    assert baseline['completed_stages'] == ['bc', 'mc', 'joint']
    assert baseline['global_updates'] == 5
    assert baseline['ema']['_extra_state']['update_count'] == 2
    assert not any('flow_head' in name or 'value_head' in name for name in baseline['ema'])
    deployed = SceneTracePolicy.from_pretrained(args.output / 'model')
    assert deployed.policy_config.action_mode == 'flow'
    assert not any(name.startswith('q_head') for name in deployed.state_dict())

    args.output = tmp_path / 'resumed'
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown'),
                 stop_after_updates=4) == 130
    pending = torch.load(args.output / 'checkpoints/flow-iql-latest.pt', weights_only=True)
    assert pending['stage'] == 'joint' and pending['update_index'] == 1
    args.resume = 'latest'
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    resumed = torch.load(args.output / 'checkpoints/flow-iql-latest.pt', weights_only=True)
    for name, value in baseline['model'].items():
        torch.testing.assert_close(value, resumed['model'][name], rtol=0, atol=0)
    for name, value in baseline['ema'].items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, resumed['ema'][name], rtol=0, atol=0)
        else:
            assert value == resumed['ema'][name]
    torch.testing.assert_close(baseline['rng'], resumed['rng'], rtol=0, atol=0)
    torch.testing.assert_close(baseline['flow_rng'], resumed['flow_rng'], rtol=0, atol=0)


def test_metadata_preflight_checks_qualification_without_creating_output(tmp_path: Path) -> None:
    from training.data.dataset import TraceDataset
    from training.flow_iql import train

    args, inputs = _fixture(tmp_path)
    assert isinstance(inputs, TraceDataset)
    args.dry_run = True
    args.device = 'mps'  # No device allocation or availability requirement.
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    assert not args.output.exists()


def test_qualification_counts_exclude_unknown_tail_and_keep_behaviour(tmp_path: Path) -> None:
    from training.data.dataset import TraceDataset
    from training.flow_iql import train

    args, inputs = _fixture(tmp_path)
    assert isinstance(inputs, TraceDataset)
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    state = torch.load(args.output / 'checkpoints/flow-iql-latest.pt', weights_only=True)
    history = state['history']
    bc, mc, joint = ([row for row in history if row['stage'] == stage]
                     for stage in ('bc', 'mc', 'joint'))
    assert sum(row['flow_count'] for row in bc) == 3
    assert sum(row['q_count'] for row in mc) == 1  # closed trajectories, equal weight
    assert sum(row['q_count'] for row in joint) == 2
    assert sum(row.get('unit_weight_fallback', 0) for row in joint) == 1
    assert sum(row['flow_count'] for row in joint) == 3


def test_changed_sidecar_is_rejected_before_resuming(tmp_path: Path) -> None:
    import pytest

    from training.data.dataset import TraceDataset
    from training.data.transitions import load_transition_sidecar, write_transition_sidecar
    from training.flow_iql import train

    args, inputs = _fixture(tmp_path)
    assert isinstance(inputs, TraceDataset)
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown'), stop_after_updates=1) == 130
    path = Path(args.transition_sidecar)
    certificates = load_transition_sidecar(path, dataset_fingerprint=inputs.fingerprint)
    certificates['closed'].metadata['audit_note'] = 'changed'
    write_transition_sidecar(path, tuple(certificates.values()), dataset_fingerprint=inputs.fingerprint)
    args.resume = 'latest'
    with pytest.raises(ValueError, match='changed data/configuration'):
        train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown'))


def test_mps_bf16_three_stage_smoke_and_resume(tmp_path: Path) -> None:
    import pytest

    from training.data.dataset import TraceDataset
    from training.flow_iql import train

    if not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    args, inputs = _fixture(tmp_path)
    assert isinstance(inputs, TraceDataset)
    args.device, args.precision, args.trace_backend = 'mps', 'bf16', 'gdn2'
    args.compile_targets = ['scene', 'action_encoder', 'query_head']
    args.inference_cache_directory = None
    args.gdn2_heads = 2
    args.gdn2_key_dimension = args.gdn2_value_dimension = 8
    args.smoke = True
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    baseline = torch.load(args.output / 'smoke/checkpoints/flow-iql-latest.pt',
                          weights_only=True, map_location='cpu')
    assert baseline['global_updates'] == 3
    args.output = tmp_path / 'mps-resumed'
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown'), stop_after_updates=2) == 130
    args.resume = 'latest'
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    resumed = torch.load(args.output / 'smoke/checkpoints/flow-iql-latest.pt',
                         weights_only=True, map_location='cpu')
    # BF16 MPS reductions can vary in accumulation order. Keep state and RNG
    # exact, while bounding numerical differences in FP32 master parameters.
    assert resumed['global_updates'] == baseline['global_updates']
    assert resumed['completed_stages'] == baseline['completed_stages']
    for key in ('rng', 'flow_rng', 'device_rng'):
        torch.testing.assert_close(baseline[key], resumed[key], rtol=0, atol=0)
    for name, value in baseline['model'].items():
        torch.testing.assert_close(value, resumed['model'][name], rtol=2e-3, atol=2e-5)
    for name, value in baseline['ema'].items():
        if isinstance(value, torch.Tensor):
            torch.testing.assert_close(value, resumed['ema'][name], rtol=1e-6, atol=1e-6)
        else:
            assert value == resumed['ema'][name]
    assert resumed['ema']['_extra_state']['update_count'] == 1


def test_completed_resume_preserves_artifacts_without_restarting_phases(tmp_path: Path) -> None:
    from training.data.dataset import TraceDataset
    from training.flow_iql import train

    args, inputs = _fixture(tmp_path)
    assert isinstance(inputs, TraceDataset)
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    checkpoint = args.output / 'checkpoints/flow-iql-latest.pt'
    modified = checkpoint.stat().st_mtime_ns
    args.resume = 'latest'
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    assert checkpoint.stat().st_mtime_ns == modified


def test_development_generation_is_bounded_and_does_not_advance_training_rng(tmp_path: Path) -> None:
    import json
    from dataclasses import replace

    from training.data.dataset import TraceDataset
    from training.flow_iql import FlowIQLModel, bind_data, evaluate, train

    args, inputs = _fixture(tmp_path)
    assert isinstance(inputs, TraceDataset)
    inputs = replace(inputs, train=(0,), validation=(1,))
    args.eval_action_limit = 1
    data = bind_data(args, inputs, run_hashes=('closed', 'unknown'))
    model = FlowIQLModel(model_config(args, inputs.vocabulary))
    original_rng = torch.get_rng_state().clone()
    first = evaluate(model, args, inputs, data)
    second = evaluate(model, args, inputs, data)
    assert first == second
    assert model.training
    torch.testing.assert_close(torch.get_rng_state(), original_rng, rtol=0, atol=0)
    groups = first['groups']
    assert isinstance(groups, dict)
    assert groups['all']['decisions'] == groups['all']['decoded_actions'] == 1
    assert groups['all']['td_count'] == 0  # Unknown final_after is never a V successor.
    assert groups['all']['unweighted_flow_loss'] > 0
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    report = json.loads((args.output / 'flow-iql-report.json').read_text())
    assert [row['stage'] for row in report['development']] == ['bc', 'mc', 'joint']


def _prepared_metadata(directory: Path, *, damage: str = '') -> None:
    from dataclasses import asdict

    from training.data.cache import CacheEntry
    from training.preprocessing import store
    from training.preprocessing.loading import index_fingerprint

    directory.mkdir()
    vocabulary = Vocabulary.from_observations(())
    entry = CacheEntry('a' * 64, 'metadata', 'b' * 64, 1, 1, 1, {}, (),
                       'd' * 64 if damage == 'vocabulary' else vocabulary.fingerprint(),
                       'sqlite', 'arrays-v1')
    row: dict[str, object] = dict(run_hash='metadata', seed_hash='seed')
    if damage in ('run_hash', 'seed_hash', 'player_group'):
        row[damage] = 7
    item = dict(run_hash='metadata', identity='c' * 64, row=row, provenance={},
                state='succeeded', entry=entry.to_dict(), error=None, reused=False)
    store.initialize(directory)
    with store.connect(directory, readonly=False) as connection:
        store.put(connection, item)
        store.set_metadata(connection, dict(format=store.FORMAT, complete=True, finalized=True,
            versions=store.versions(), index_fingerprint=index_fingerprint([item]),
            identity='fixture-metadata', vocabulary=asdict(vocabulary),
            vocabulary_fingerprint=vocabulary.fingerprint()))


def test_cli_dry_run_missing_sidecar_reads_only_metadata_without_array_blobs(tmp_path: Path) -> None:
    from cli.train import run

    args, _ = _fixture(tmp_path)
    directory = tmp_path / 'prepared-metadata'
    _prepared_metadata(directory)
    args.dataset = directory
    args.transition_sidecar = str(directory / 'not-yet-certified.json')
    args.validation_fraction = 0.
    args.dry_run = True
    assert run(args, TrainingUI()) == 0
    assert not Path(args.transition_sidecar).exists()
    assert not (directory / 'fused-decision-index.json').exists()
    assert not args.output.exists()


def test_cli_preflight_rejects_the_same_identity_damage_as_training_without_array_blobs(
    tmp_path: Path,
) -> None:
    import pytest

    from cli.train import run
    from training.preprocessing.loading import load_dataset

    args, _ = _fixture(tmp_path)
    for damage, message in (('vocabulary', 'different vocabulary'),
                            ('run_hash', 'source/seed identity'),
                            ('seed_hash', 'source/seed identity'),
                            ('player_group', 'player identity')):
        directory = tmp_path / damage
        _prepared_metadata(directory, damage=damage)
        args.dataset = directory
        args.transition_sidecar = str(directory / 'missing-sidecar.json')
        args.validation_fraction = 0.
        args.dry_run = True
        with pytest.raises(ValueError, match=message):
            load_dataset(directory)
        with pytest.raises(ValueError, match=message):
            run(args, TrainingUI())
        assert not (directory / 'fused-decision-index.json').exists()
        assert not args.output.exists()
