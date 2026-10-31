"""Resume real staged MLX updates through the existing workflow entrypoint."""

import argparse
import json
import random
from dataclasses import asdict, replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from encoding.vocabulary import Vocabulary
from game.actions import ActionSpace
from game.observation import ObservationAdapter
from monitoring.terminal import TrainingUI
from policy.mlx_model import RawDecision
from training.config import parse_args
from training.data.dataset import TraceDataset
from training.data.transitions import (
    CertifiedTrajectory,
    CertifiedTransition,
    write_transition_sidecar,
)
from training.flow_iql import evaluate, train
from training.flow_iql_checkpoint import load_checkpoint


def test_resume_identity_ignores_loader_scheduling_and_preserves_jit(tmp_path: Path) -> None:
    from training.flow_iql_checkpoint import WORKFLOW_VERSION, validate_resume

    old = {'training': {'loader': {'backend': 'process', 'workers': 2,
                                  'prefetch_batches': 4, 'jit': 'off'}}}
    current = {'training': {'loader': {'workers': 0, 'prefetch_batches': 1, 'jit': 'off'}}}
    state = {'version': WORKFLOW_VERSION, 'signature': old, 'phase': 'training'}
    validate_resume(state, current, tmp_path)
    assert old['training']['loader']['backend'] == 'process'
    changed = {'training': {'loader': {'jit': 'numba'}}}
    with pytest.raises(ValueError, match='incompatible'):
        validate_resume(state, changed, tmp_path)


def fixture(directory: Path, *, mc_epochs: int = 1) -> tuple[argparse.Namespace, TraceDataset]:
    raw = json.loads((Path(__file__).parents[1] / 'fixtures/protocol/characters.json').read_text())['characters']['Silent']
    observation = ObservationAdapter(game_build='24724944', ascension=10).encode(raw['before'])
    step = RawDecision(observation, ActionSpace.from_response(raw['before']), tuple(raw['action']))
    assert step.action is not None
    inputs = TraceDataset(((step, step), (step,)), (0, 1), (),
                          Vocabulary.from_observations([observation]), 'workflow-fixture')
    certificates = (
        CertifiedTrajectory('closed', 'seed1', (0, 1), (
            CertifiedTransition(0, 0, step.action, .01, 1, False, False, True, 0, None, 'native-boundaries-v1', (0,)),
            CertifiedTransition(1, 1, step.action, 1., None, True, False, True, 0, None, 'native-boundaries-v1', (1,)),
        ), (1.01, 1.), None, {'source_reload': 0}),
        CertifiedTrajectory('unknown', 'seed2', (0,), (
            CertifiedTransition(0, 0, step.action, None, None, False, True, False, 0,
                                'unknown_successor', 'native-boundaries-v1', (0,)),
        ), None, None, {'source_reload': 1}),
    )
    sidecar = directory / 'transitions.json'
    write_transition_sidecar(sidecar, certificates, dataset_fingerprint=inputs.fingerprint)
    settings = {
        'data.dataset': str(directory), 'data.catalog': '""', 'data.transitions': str(sidecar),
        'output.directory': str(directory / 'baseline'), 'runtime.device': 'gpu',
        'runtime.precision': 'fp32', 'runtime.compile.mode': 'off',
        'model.scene.width': '16', 'model.scene.heads': '2', 'model.scene.summary_queries': '2',
        'model.scene.layers': '1', 'model.trace.width': '32', 'model.trace.layers': '1',
        'model.trace.repeats': '1', 'model.flow.width': '16', 'model.flow.heads': '2',
        'model.flow.layers': '1', 'model.flow.steps': '2', 'model.flow.beam_width': '2',
        'training.stages.bc_epochs': '1', 'training.stages.mc_epochs': str(mc_epochs),
        'training.stages.joint_epochs': '1', 'training.batching.max_trajectories': '1',
        'training.batching.max_padded_events': '0', 'training.batching.length_sort_window': '0',
        'training.accumulation.mode': 'microbatches', 'training.accumulation.target': '1',
        'training.loader.workers': '0', 'training.loader.jit': 'off', 'optimizer.name': 'adamw',
        'lr_schedule.name': 'cosine', 'logging.trackio': 'false',
        'evaluation.enabled': 'false', 'checkpoint.every_updates': '1',
        'runtime.memory_guard.soft_gib': '0', 'runtime.memory_guard.hard_gib': '0',
    }
    arguments = ['--config', 'configs/train/flow-iql.yaml']
    for key, value in settings.items():
        arguments.extend(('--set', f'{key}={value}'))
    return parse_args(arguments), inputs


def test_resume_identity_excludes_cache_budget_and_accepts_legacy_signature(tmp_path: Path) -> None:
    from training.flow_iql_checkpoint import WORKFLOW_VERSION, _signature, validate_resume
    from training.flow_iql_learning import BoundData

    args, inputs = fixture(tmp_path)
    data = BoundData((), 'sidecar', {})
    legacy_signature = _signature(args, inputs, data, inputs.train)
    assert 'cache_limit_gib' not in legacy_signature
    assert 'runtime' not in legacy_signature
    state = {'version': WORKFLOW_VERSION, 'signature': legacy_signature, 'phase': 'training'}
    for budget in (0.0, 0.5, 4.0):
        args.cache_limit_gib = budget
        current = _signature(args, inputs, data, inputs.train)
        assert current == legacy_signature
        validate_resume(state, current, tmp_path)


def test_resume_identity_excludes_legacy_logging_configuration(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from training import flow_iql_checkpoint
    from training.config import resolved_config
    from training.flow_iql_learning import BoundData

    args, inputs = fixture(tmp_path)
    data = BoundData((), 'sidecar', {})
    signature = flow_iql_checkpoint._signature(args, inputs, data, inputs.train)
    legacy_configuration = resolved_config(args)
    legacy_configuration['logging']['tensorboard'] = True
    monkeypatch.setattr(flow_iql_checkpoint, 'resolved_config', lambda _args: legacy_configuration)
    legacy_signature = flow_iql_checkpoint._signature(args, inputs, data, inputs.train)
    assert 'logging' not in signature
    assert legacy_signature == signature
    flow_iql_checkpoint.validate_resume(
        {'version': flow_iql_checkpoint.WORKFLOW_VERSION, 'signature': legacy_signature,
         'phase': 'training'}, signature, tmp_path)


def test_skipped_mc_resumes_with_target_and_no_value_warmup_updates(tmp_path: Path) -> None:
    args, inputs = fixture(tmp_path, mc_epochs=0)
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    baseline = load_checkpoint(args.output / 'checkpoints/flow-iql-latest.safetensors')
    assert baseline['global_updates'] == 4
    assert {row['stage'] for row in baseline['history']} == {'bc', 'joint'}
    assert baseline['ema'] is not None
    args.output = tmp_path / 'resumed'
    args.data_workers = 2
    args.prefetch_factor = 2
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown'),
                 stop_after_updates=3) == 130
    args.resume = 'latest'
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    actual = load_checkpoint(args.output / 'checkpoints/flow-iql-latest.safetensors')
    for name in ('model', 'optimizers', 'ema', 'flow_rng', 'global_updates'):
        equal(baseline[name], actual[name])


def test_accumulated_update_prefetch_resumes_like_synchronous_training(tmp_path: Path) -> None:
    args, inputs = fixture(tmp_path)
    args.accumulation_steps = 2
    args.prefetch_factor = 1
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    baseline = load_checkpoint(args.output / 'checkpoints/flow-iql-latest.safetensors')
    assert baseline['global_updates'] == 3
    args.output = tmp_path / 'resumed'
    # Two microbatches per update exceed the one-task submission window.
    args.data_workers = 1
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown'),
                 stop_after_updates=1) == 130
    args.resume = 'latest'
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    actual = load_checkpoint(args.output / 'checkpoints/flow-iql-latest.safetensors')
    for name in ('model', 'optimizers', 'schedulers', 'ema', 'rng', 'python_rng', 'flow_rng',
                 'global_updates', 'completed_stages', 'weight_version'):
        equal(baseline[name], actual[name])


@pytest.mark.parametrize('workers', [0, 2])
def test_failed_optimizer_update_does_not_overwrite_last_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int,
) -> None:
    from mlx.optimizers import AdamW

    args, inputs = fixture(tmp_path)
    args.data_workers, args.prefetch_factor = workers, 2
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown'),
                 stop_after_updates=1) == 130
    checkpoint = args.output / 'checkpoints/flow-iql-latest.safetensors'
    saved = checkpoint.read_bytes()
    original = AdamW.apply_gradients

    def fail_after_state_mutation(self: AdamW, gradients: dict[str, object],
                                  parameters: dict[str, object]) -> dict[str, object]:
        original(self, gradients, parameters)
        raise RuntimeError('injected optimizer failure')

    monkeypatch.setattr(AdamW, 'apply_gradients', fail_after_state_mutation)
    args.resume = 'latest'
    with pytest.raises(RuntimeError, match='injected optimizer failure'):
        train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown'))
    assert checkpoint.read_bytes() == saved
    monkeypatch.setattr(AdamW, 'apply_gradients', original)
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0


def equal(left: object, right: object) -> None:
    if isinstance(left, mx.array) and isinstance(right, mx.array):
        assert left.dtype == right.dtype
        if mx.issubdtype(left.dtype, mx.floating):
            np.testing.assert_allclose(np.asarray(left.astype(mx.float32)), np.asarray(right.astype(mx.float32)),
                                       rtol=2e-4, atol=3e-6)
        else:
            np.testing.assert_array_equal(np.asarray(left), np.asarray(right))
    elif isinstance(left, dict) and isinstance(right, dict):
        assert left.keys() == right.keys()
        for key in left:
            equal(left[key], right[key])
    elif isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            equal(a, b)
    elif isinstance(left, float) and isinstance(right, float):
        assert left == pytest.approx(right, rel=2e-6, abs=1e-7)
    else:
        assert left == right


@pytest.mark.parametrize(('boundary', 'bc_epochs'), [(1, 1), (2, 1), (3, 1), (4, 1), (3, 2)])
def test_three_stage_resume_matches_uninterrupted_next_updates(
    tmp_path: Path, boundary: int, bc_epochs: int,
) -> None:
    args, inputs = fixture(tmp_path)
    args.bc_epochs = bc_epochs
    args.optimizer = 'muon' if boundary == 3 else 'adamw'
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    baseline = load_checkpoint(args.output / 'checkpoints/flow-iql-latest.safetensors')
    assert baseline['global_updates'] == 2 * bc_epochs + 3
    assert baseline['completed_stages'] == ['bc', 'mc', 'joint']
    args.output = tmp_path / 'resumed'
    args.data_workers = 2
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown'), stop_after_updates=boundary) == 130
    pending = load_checkpoint(args.output / 'checkpoints/flow-iql-latest.safetensors')
    assert pending['global_updates'] == boundary
    args.resume = 'latest'
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    actual = load_checkpoint(args.output / 'checkpoints/flow-iql-latest.safetensors')
    for name in ('model', 'optimizers', 'schedulers', 'ema', 'rng', 'python_rng', 'flow_rng',
                 'global_updates', 'completed_stages', 'weight_version'):
        equal(baseline[name], actual[name])


def test_development_uses_private_streams_and_semantic_complete_action_counts(tmp_path: Path) -> None:
    from policy.flow_iql import FlowIQLModel
    from training.flow_iql import bind_data
    from training.model_setup import configure_model_runtime, model_config
    from training.runtime import initialize_runtime

    args, inputs = fixture(tmp_path)
    inputs = replace(inputs, train=(0,), validation=(1,))
    initialize_runtime(args)
    model = FlowIQLModel(inputs.vocabulary, model_config(args), seed=args.seed + 1)
    configure_model_runtime(model, args)
    data = bind_data(args, inputs, run_hashes=('closed', 'unknown'))
    key, global_rng, python_rng = mx.array(model.policy.training_key), mx.array(mx.random.state[0]), random.getstate()
    first = evaluate(model, args, inputs, data)
    equal(first, evaluate(model, args, inputs, data))
    equal(key, model.policy.training_key)
    equal(global_rng, mx.random.state[0])
    assert random.getstate() == python_rng
    groups = first['groups']
    assert isinstance(groups, dict)
    assert groups['all']['decisions'] == groups['all']['decoded_actions'] == 1
    assert groups['all']['td_count'] == 0
    assert first['trace_positions'] == 1


@pytest.mark.parametrize('workers', [0, 2])
def test_resource_stop_keeps_committed_update_and_resumes(tmp_path: Path, workers: int) -> None:
    from training.memory_guard import GIB, MemoryGuard

    args, inputs = fixture(tmp_path)
    args.data_workers, args.prefetch_factor = workers, 2
    readings = iter([GIB, GIB, 21 * GIB, 21 * GIB])
    guard = MemoryGuard(soft_gib=16, hard_gib=20, device='gpu', cleanup=lambda: None,
                        read_memory=lambda: {'physical_footprint_bytes': next(readings)})
    ui = TrainingUI()
    assert train(args, inputs, ui, run_hashes=('closed', 'unknown'), memory_guard=guard) == 75
    assert not ui.defer_interrupt
    state = load_checkpoint(args.output / 'checkpoints/flow-iql-latest.safetensors')
    assert state['global_updates'] == state['update_index'] == 1
    from cli.status import report

    status = report(args.output)
    assert '训练阶段：bc' in status and '已提交更新：1' in status
    assert 'flow-iql-latest.safetensors' in status
    args.resume = 'latest'
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    assert load_checkpoint(args.output / 'checkpoints/flow-iql-latest.safetensors')['global_updates'] == 5


def test_reporting_exception_saves_successful_update_before_reraising(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from monitoring.tracking import TrackingRun

    args, inputs = fixture(tmp_path)
    original = TrackingRun.log

    def broken(self: TrackingRun, metrics: object, *, step: int) -> bool:
        raise RuntimeError('monitoring unavailable')

    monkeypatch.setattr(TrackingRun, 'log', broken)
    ui = TrainingUI()
    with pytest.raises(RuntimeError, match='monitoring unavailable'):
        train(args, inputs, ui, run_hashes=('closed', 'unknown'))
    assert not ui.defer_interrupt
    state = load_checkpoint(args.output / 'checkpoints/flow-iql-latest.safetensors')
    assert state['global_updates'] == state['update_index'] == state['weight_version'] == 1
    monkeypatch.setattr(TrackingRun, 'log', original)
    args.resume = 'latest'
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0


def test_bf16_three_stage_restore_is_finite_and_preserves_precision(tmp_path: Path) -> None:
    args, inputs = fixture(tmp_path)
    args.precision = 'bf16'
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown'), stop_after_updates=3) == 130
    args.resume = 'latest'
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    state = load_checkpoint(args.output / 'checkpoints/flow-iql-latest.safetensors')
    assert state['global_updates'] == 5
    model, target = state['model'], state['ema']
    assert isinstance(model, dict) and isinstance(target, dict)
    arrays = list(model.values()) + list(target['parameters'].values())
    assert all(isinstance(value, mx.array) and value.dtype == mx.float32
               and bool(mx.all(mx.isfinite(value))) for value in arrays)


def test_changed_data_identity_and_old_checkpoint_are_rejected_without_overwrite(tmp_path: Path) -> None:
    args, inputs = fixture(tmp_path)
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown'), stop_after_updates=1) == 130
    path = args.output / 'checkpoints/flow-iql-latest.safetensors'
    content = path.read_bytes()
    args.resume = 'latest'
    with pytest.raises(ValueError, match='dataset identity mismatch'):
        train(args, replace(inputs, fingerprint='changed'), TrainingUI(), run_hashes=('closed', 'unknown'))
    assert path.read_bytes() == content
    old = tmp_path / 'old.pt'
    old.write_bytes(b'old Torch checkpoint')
    with pytest.raises(ValueError, match='MLX checkpoint'):
        load_checkpoint(old)
    assert old.read_bytes() == b'old Torch checkpoint'


@pytest.mark.parametrize('identity', ['model_version', 'schema'])
def test_evaluation_rejects_old_model_identity_before_runtime_initialization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, identity: str,
) -> None:
    import training.flow_iql_validation as validation
    from policy.contracts import schema_fingerprint
    from policy.mlx_config import MODEL_VERSION
    from training.flow_iql_checkpoint import WORKFLOW_VERSION
    from training.model_setup import model_config

    args, inputs = fixture(tmp_path)
    signature: dict[str, object] = dict(
        dataset=inputs.fingerprint, model=asdict(model_config(args)),
        vocabulary=inputs.vocabulary.fingerprint(), model_version=MODEL_VERSION,
        schema=schema_fingerprint(),
    )
    signature[identity] = 'query-scene-interleaved-flow-mlx-v1' if identity == 'model_version' else 'old-schema'

    def old_checkpoint(path: Path) -> dict[str, object]:
        return dict(version=WORKFLOW_VERSION, signature=signature)

    def unexpected_runtime(options: argparse.Namespace) -> None:
        pytest.fail('incompatible identity must be rejected before GPU/model initialization')

    monkeypatch.setattr(validation, 'load_checkpoint', old_checkpoint)
    monkeypatch.setattr(validation, 'initialize_runtime', unexpected_runtime)
    with pytest.raises(ValueError, match='data/model identity'):
        validation.evaluate_checkpoint(args, inputs, TrainingUI())


@pytest.mark.parametrize('stage', ['bc', 'mc', 'joint'])
def test_restored_state_reproduces_the_live_models_next_update(tmp_path: Path, stage: str) -> None:
    from policy.flow_iql import FlowIQLModel
    from training.flow_iql import bind_data, update
    from training.flow_iql_checkpoint import (
        Progress,
        _signature,
        restore_training_state,
        save_training_state,
    )
    from training.model_setup import configure_model_runtime, model_config
    from training.optimizers import build_optimizers, build_schedulers
    from training.runtime import initialize_runtime

    args, inputs = fixture(tmp_path)
    initialize_runtime(args)
    model = FlowIQLModel(inputs.vocabulary, model_config(args), seed=args.seed + 1)
    configure_model_runtime(model, args)
    optimizers = build_optimizers(model, args, output_heads=model.optimizer_output_heads(), total_steps=5)
    schedules = build_schedulers(optimizers, args, 5)
    data = bind_data(args, inputs, run_hashes=('closed', 'unknown'))
    batches = [([inputs.trajectories[0]], data.certificates[:1])]
    target = model.make_q_target(rate=args.iql_ema_rate) if stage == 'joint' else None
    model.set_stage(stage)
    optimizers[0].init(model.trainable_parameters())
    update(model, optimizers, batches, stage=stage, args=args, ema=target)
    position = ('bc', 'mc', 'joint').index(stage)
    progress = Progress(stage_index=position, global_updates=1, update_index=1,
                        completed_stages=list(('bc', 'mc', 'joint')[:position]))
    path = tmp_path / 'next-update.safetensors'
    save_training_state(path, _signature(args, inputs, data, inputs.train), progress, model,
                        optimizers, schedules, ema=target)
    expected_metrics = update(model, optimizers, batches, stage=stage, args=args, ema=target)
    restored = FlowIQLModel(inputs.vocabulary, model_config(args), seed=args.seed + 1)
    configure_model_runtime(restored, args)
    restored_optimizers = build_optimizers(restored, args, output_heads=restored.optimizer_output_heads(), total_steps=5)
    restored_schedules = build_schedulers(restored_optimizers, args, 5)
    _, restored_target = restore_training_state(load_checkpoint(path), restored, restored_optimizers,
                                               restored_schedules, args=args)
    restored.set_stage(stage)
    restored_optimizers[0].init(restored.trainable_parameters())
    actual_metrics = update(restored, restored_optimizers, batches, stage=stage, args=args, ema=restored_target)
    for name in ('flow_loss', 'q_loss', 'v_loss', 'grad_norm'):
        assert actual_metrics[name] == pytest.approx(expected_metrics[name], rel=2e-4, abs=3e-6)
    equal(model.parameter_arrays(), restored.parameter_arrays())
    equal(optimizers[0].state, restored_optimizers[0].state)
    equal(model.policy.training_key, restored.policy.training_key)
    if target is not None and restored_target is not None:
        equal(target.parameter_arrays(), restored_target.parameter_arrays())
        assert target.metadata() == restored_target.metadata()


def test_independent_checkpoint_evaluation_preserves_training_and_counts_full_model(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from tests.training.test_evaluation_workflow import JournaledGames
    from training import game_evaluation
    from training.flow_iql import evaluate_checkpoint

    args, inputs = fixture(tmp_path)
    inputs = replace(inputs, train=(0,), validation=(1,))
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    checkpoint = args.output / 'checkpoints/flow-iql-latest.safetensors'
    saved = checkpoint.read_bytes()
    status = (args.output / 'training-status.json').read_bytes()
    monkeypatch.setattr(game_evaluation, 'prepare_engine', lambda _args: 'fixture-engine')
    games = JournaledGames([])
    monkeypatch.setattr(game_evaluation, 'run_games', games.run)
    ui = TrainingUI()
    args.checkpoint = Path('latest')
    assert evaluate_checkpoint(args, inputs, ui, run_hashes=('closed', 'unknown')) == 0
    assert checkpoint.read_bytes() == saved
    assert (args.output / 'training-status.json').read_bytes() == status
    training = json.loads((args.output / 'parameter-report.json').read_text())
    evaluation = json.loads((args.output / 'evaluation-parameters.json').read_text())
    for name in ('total_parameters', 'trainable_parameters', 'target_parameters', 'modules'):
        assert training[name] == evaluation[name]
    assert evaluation['target_parameters'] > 0
    assert ui.metadata['parameters'] == evaluation['total_parameters']
    result = json.loads((args.output / 'checkpoint-evaluation.json').read_text())
    development = json.loads(Path(result['development']).read_text())
    assert development['metrics']['decisions'] == development['metrics']['decoded_actions'] == 1
