"""Bounded staged training and resume through the public workflow boundary."""

import argparse
import json
from collections.abc import Callable, Mapping
from pathlib import Path

import pytest
import torch

from encoding.tensors import Vocabulary
from monitoring.terminal import TrainingUI
from monitoring.tracking import TrackingRun
from policy.scene_trace import SceneTracePolicy
from training.config import parse_args
from training.data.dataset import TraceDataset
from training.evaluation import EvaluationReport, GameResult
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
        'runtime.memory_guard.soft_gib': '0', 'runtime.memory_guard.hard_gib': '0',
    }
    arguments = ['--config', 'configs/train/flow-iql.yaml']
    for key, value in values.items():
        arguments.extend(('--set', f'{key}={value}'))
    return parse_args(arguments), datasets


def _assert_checkpoint_value_equal(left: object, right: object) -> None:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, dict) and isinstance(right, dict):
        assert left.keys() == right.keys()
        for key in left:
            _assert_checkpoint_value_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        assert len(left) == len(right)
        for a, b in zip(left, right, strict=True):
            _assert_checkpoint_value_equal(a, b)
    else:
        assert left == right


@pytest.mark.parametrize(('low_readings', 'stage', 'update_index', 'global_updates'), [
    (0, 'bc', 0, 0), (2, 'bc', 1, 1), (10, 'joint', 1, 4), (8, 'joint', 0, 3),
])
def test_memory_hard_stop_after_update_or_stage_resumes_exactly(
    tmp_path: Path, low_readings: int, stage: str, update_index: int, global_updates: int,
) -> None:
    from training.flow_iql import train
    from training.memory_guard import GIB, MemoryGuard

    args, inputs = _fixture(tmp_path)
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    baseline = torch.load(args.output / 'checkpoints/flow-iql-latest.pt', weights_only=True)
    args.output = tmp_path / 'protected'
    args.memory_guard_soft_gib, args.memory_guard_hard_gib = 16., 20.
    readings = iter([GIB] * low_readings + [21 * GIB, 21 * GIB])
    guard = MemoryGuard(soft_gib=16, hard_gib=20, device='cpu',
                        read_memory=lambda: {'physical_footprint_bytes': next(readings)},
                        cleanup=lambda: None)
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown'),
                 memory_guard=guard) == 75
    pending = torch.load(args.output / 'checkpoints/flow-iql-latest.pt', weights_only=True)
    assert (pending['stage'], pending['update_index'], pending['global_updates']) == (
        stage, update_index, global_updates)
    if stage == 'joint':
        assert pending['ema']['_extra_state']['update_count'] == update_index
    args.resume = 'latest'
    args.memory_guard_soft_gib = args.memory_guard_hard_gib = 0.
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    resumed = torch.load(args.output / 'checkpoints/flow-iql-latest.pt', weights_only=True)
    for key in ('model', 'ema', 'optimizers', 'schedulers', 'rng', 'python_rng', 'flow_rng',
                'completed_stages', 'global_updates', 'validations', 'signature'):
        _assert_checkpoint_value_equal(baseline[key], resumed[key])


def test_memory_hard_stop_in_development_replays_uncommitted_validation(tmp_path: Path) -> None:
    from dataclasses import replace

    from training.flow_iql import train
    from training.memory_guard import GIB, MemoryGuard

    args, inputs = _fixture(tmp_path)
    inputs = replace(inputs, train=(0,), validation=(1,))
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    baseline = torch.load(args.output / 'checkpoints/flow-iql-latest.pt', weights_only=True)
    args.output = tmp_path / 'protected-dev'
    readings = iter([GIB] * 5 + [21 * GIB, 21 * GIB])
    guard = MemoryGuard(soft_gib=16, hard_gib=20, device='cpu',
                        read_memory=lambda: {'physical_footprint_bytes': next(readings)},
                        cleanup=lambda: None)
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown'),
                 memory_guard=guard) == 75
    pending = torch.load(args.output / 'checkpoints/flow-iql-latest.pt', weights_only=True)
    assert (pending['stage'], pending['epoch'], pending['global_updates']) == ('bc', 1, 1)
    assert pending['completed_stages'] == pending['validations'] == []
    assert not (args.output / 'bc-development.json').exists()
    event = json.loads((args.output / 'memory-guard.jsonl').read_text())
    assert event['boundary'] == 'after_development_trajectory' and event['trigger'] == 'hard'
    assert event['before_bytes'] == event['after_bytes'] == 21 * GIB
    assert event['reclaimed_bytes'] == 0 and event['hard_stop'] is True
    args.resume = 'latest'
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    resumed = torch.load(args.output / 'checkpoints/flow-iql-latest.pt', weights_only=True)
    for key in ('model', 'ema', 'optimizers', 'schedulers', 'rng', 'python_rng', 'flow_rng',
                'completed_stages', 'global_updates', 'validations'):
        _assert_checkpoint_value_equal(baseline[key], resumed[key])


@pytest.mark.parametrize('fail_ui', [False, True])
def test_memory_guard_log_io_failure_still_checkpoints_last_complete_update(
    tmp_path: Path, fail_ui: bool,
) -> None:
    from training.flow_iql import train
    from training.memory_guard import GIB, MemoryGuard

    args, inputs = _fixture(tmp_path)
    # Simulate an unwritable event log without making checkpoints unwritable.
    (args.output / 'memory-guard.jsonl').mkdir(parents=True)
    readings = iter([GIB, GIB, 21 * GIB, 21 * GIB])
    guard = MemoryGuard(soft_gib=16, hard_gib=20, device='cpu',
                        read_memory=lambda: {'physical_footprint_bytes': next(readings)},
                        cleanup=lambda: None)
    class UnwritableLogUI(TrainingUI):
        def log(self, message: str) -> None:
            raise OSError('UI log storage unavailable')

    ui = UnwritableLogUI() if fail_ui else TrainingUI()
    assert train(args, inputs, ui, run_hashes=('closed', 'unknown'),
                 memory_guard=guard) == 75
    pending = torch.load(args.output / 'checkpoints/flow-iql-latest.pt', weights_only=True)
    assert pending['global_updates'] == pending['update_index'] == len(pending['history']) == 1
    assert pending['stage'] == 'bc' and pending['phase'] == 'training'


class _JournaledGames:
    """Native evaluation boundary: persist a result before calling progress, always close."""

    def __init__(self) -> None:
        self.pressured = False
        self.starts = 0
        self.closed = 0
        self.epochs: list[int] = []

    def run(
        self, args: argparse.Namespace, model: SceneTracePolicy, ui: TrainingUI, *,
        epoch: int, engine_identity: str, round_index: int = 1, global_step: int | None = None,
        on_progress: Callable[[EvaluationReport, int], None] | None = None,
    ) -> dict[str, object]:
        self.epochs.append(epoch)
        journal = args.output / 'fake-game-journal.json'
        if not journal.exists():
            self.starts += 1
            journal.write_text('{"completed_games": 1}')
        self.pressured = True
        try:
            report = EvaluationReport('fixture', (
                GameResult('IRONCLAD', 'fixture', 'victory', 1, .1, 1, 1, 0),
            ), 1, ('IRONCLAD',))
            if on_progress is not None:
                on_progress(report, 0)
            return {'complete': True, 'global_step': global_step,
                    'metrics': report.metrics(), 'suite': 'fixture', 'ascension': 0}
        finally:
            self.closed += 1


def test_game_progress_memory_stop_resumes_evaluation_without_repeating_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from training import game_evaluation
    from training.flow_iql import train
    from training.memory_guard import GIB, MemoryGuard

    args, inputs = _fixture(tmp_path)
    args.eval_enabled = True
    games = _JournaledGames()
    monkeypatch.setattr(game_evaluation, 'prepare_engine', lambda _args: 'fixture-engine')
    monkeypatch.setattr(game_evaluation, 'run_games', games.run)
    guard = MemoryGuard(soft_gib=16, hard_gib=20, device='cpu', cleanup=lambda: None,
                        read_memory=lambda: {'physical_footprint_bytes':
                                             (21 if games.pressured else 1) * GIB})
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown'),
                 memory_guard=guard) == 75
    path = args.output / 'checkpoints/flow-iql-latest.pt'
    pending = torch.load(path, weights_only=True)
    assert pending['phase'] == 'evaluation' and pending['stage'] == 'complete'
    assert pending['global_updates'] == 5 and games.starts == games.closed == 1
    args.resume = 'latest'
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    resumed = torch.load(path, weights_only=True)
    assert resumed['phase'] == 'complete' and games.starts == 1 and games.closed == 2
    for key in ('model', 'ema', 'optimizers', 'schedulers', 'rng', 'python_rng', 'flow_rng',
                'global_updates', 'history'):
        _assert_checkpoint_value_equal(pending[key], resumed[key])


def test_independent_game_progress_memory_stop_preserves_training_checkpoint_and_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from training import game_evaluation
    from training.flow_iql import evaluate_checkpoint, train
    from training.memory_guard import GIB, MemoryGuard

    args, inputs = _fixture(tmp_path)
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    path = args.output / 'checkpoints/flow-iql-latest.pt'
    original = path.read_bytes()
    games = _JournaledGames()
    monkeypatch.setattr(game_evaluation, 'prepare_engine', lambda _args: 'fixture-engine')
    monkeypatch.setattr(game_evaluation, 'run_games', games.run)
    guard = MemoryGuard(soft_gib=16, hard_gib=20, device='cpu', cleanup=lambda: None,
                        read_memory=lambda: {'physical_footprint_bytes':
                                             (21 if games.pressured else 1) * GIB})
    assert evaluate_checkpoint(args, inputs, TrainingUI(), memory_guard=guard) == 130
    assert path.read_bytes() == original and games.starts == games.closed == 1
    assert evaluate_checkpoint(args, inputs, TrainingUI()) == 0
    assert path.read_bytes() == original and games.starts == 1 and games.closed == 2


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


@pytest.mark.parametrize('forced_only', [False, True])
def test_endpoint_accuracy_uses_counts_across_microbatches_and_omits_empty_ratios(
    tmp_path: Path, forced_only: bool,
) -> None:
    from dataclasses import replace

    from game.actions import ActionSpace, CardSelection
    from training.flow_iql import FlowIQLModel, bind_data, update

    args, inputs = _fixture(tmp_path)
    data = bind_data(args, inputs, run_hashes=('closed', 'unknown'))
    original = inputs.trajectories[0][0]
    commands = {('end_turn',): {'cmd': 'action', 'action': 'end_turn', 'args': {}}}
    if not forced_only:
        commands[('leave_room',)] = {'cmd': 'action', 'action': 'leave_room', 'args': {}}
    first = replace(original, space=ActionSpace('operation-choice', commands), action=('end_turn',))
    second = first
    if not forced_only:
        assert original.space.selection is not None
        candidates = dict(list(original.space.selection.candidates.items())[:2])
        second = replace(original, space=ActionSpace('selection', {}, CardSelection(candidates, 0, 2)),
                         action=('select_cards', *candidates, 'finish'))
    certificates = tuple(replace(certificate, transitions=tuple(
        replace(transition, action=step.action) for transition in certificate.transitions))
        for certificate, step in zip(data.certificates, (first, second), strict=True))
    model = FlowIQLModel(model_config(args, inputs.vocabulary))
    model.set_stage('bc')
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
    details = update(model, [torch.optim.AdamW(model.parameters(), lr=args.lr)], [
        ([(first, first)], (certificates[0],)), ([(second,)], (certificates[1],)),
    ], stage='bc', args=args, generator=torch.Generator().manual_seed(19), ema=None)
    if forced_only:
        assert details['denoising_endpoint_slots'] == details['denoising_endpoint_actions'] == 0
        assert 'denoising_endpoint_slot_accuracy' not in details
        assert 'denoising_endpoint_action_accuracy' not in details
    else:
        # First microbatch: two correct one-slot actions. Second: one correct
        # slot out of three, so averaging the two microbatch ratios is wrong.
        assert details['denoising_endpoint_slots'] == 5
        assert details['denoising_endpoint_actions'] == 3
        assert details['denoising_endpoint_slot_accuracy'] == pytest.approx(3 / 5)
        assert details['denoising_endpoint_action_accuracy'] == pytest.approx(2 / 3)


def test_bc_logs_only_endpoint_ratios_and_active_losses_with_update_learning_rate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from training.flow_iql import train

    observations: list[tuple[int, dict[str, object]]] = []

    def record(self: TrackingRun, metrics: Mapping[str, object], *, step: int) -> bool:
        observations.append((step, dict(metrics)))
        return True

    monkeypatch.setattr(TrackingRun, 'log', record)
    args, inputs = _fixture(tmp_path)
    args.lr_schedule, args.warmup_ratio = 'cosine', .2
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown'),
                 stop_after_updates=1) == 130
    step, metrics = observations[-1]
    assert step == 1
    assert {'bc/flow_loss', 'bc/grad_norm', 'bc/shared_grad_norm',
            'bc/denoising_endpoint_slot_accuracy', 'bc/denoising_endpoint_action_accuracy'} <= metrics.keys()
    assert not any(key.startswith(('bc/q_', 'bc/v_')) for key in metrics)
    assert {key for key in metrics if 'denoising_endpoint' in key} == {
        'bc/denoising_endpoint_slot_accuracy', 'bc/denoising_endpoint_action_accuracy'}
    assert metrics['optimizer/AdamW/lr'] == pytest.approx(args.lr / 2)
    checkpoint = torch.load(args.output / 'checkpoints/flow-iql-latest.pt', weights_only=True)
    assert checkpoint['optimizers'][0]['param_groups'][0]['lr'] == pytest.approx(args.lr)
    assert checkpoint['history'][0]['q_loss'] == checkpoint['history'][0]['v_loss'] == 0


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


@pytest.mark.parametrize('failure', ['checkpoint', 'cleanup'])
def test_failed_memory_cleanup_or_checkpoint_never_publishes_retry_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str,
) -> None:
    from training.flow_iql import train
    from training.memory_guard import GIB, MemoryGuard
    from training.memory_restart import CHILD_TOKEN_ENV, RECEIPT_ENV

    args, inputs = _fixture(tmp_path)
    receipt = tmp_path / 'receipt.json'
    monkeypatch.setenv(CHILD_TOKEN_ENV, 'test-child')
    monkeypatch.setenv(RECEIPT_ENV, str(receipt))

    def cleanup() -> None:
        if failure == 'cleanup':
            raise RuntimeError('device cleanup failed')
        # Fault the real atomic publication after trainer startup created the directory.
        (args.output / 'checkpoints/flow-iql-latest.pt').mkdir()

    guard = MemoryGuard(soft_gib=16, hard_gib=20, device='cpu', cleanup=cleanup,
                        read_memory=lambda: {'physical_footprint_bytes': 21 * GIB})
    with pytest.raises(OSError if failure == 'checkpoint' else RuntimeError):
        train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown'), memory_guard=guard)
    assert not receipt.exists()


def test_saved_guard_receipt_matches_committed_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from training.flow_iql import train
    from training.memory_guard import GIB, MemoryGuard
    from training.memory_restart import CHILD_TOKEN_ENV, RECEIPT_ENV

    args, inputs = _fixture(tmp_path)
    receipt = tmp_path / 'receipt.json'
    monkeypatch.setenv(CHILD_TOKEN_ENV, 'test-child')
    monkeypatch.setenv(RECEIPT_ENV, str(receipt))
    readings = iter([GIB, GIB, 21 * GIB, 21 * GIB])
    guard = MemoryGuard(soft_gib=16, hard_gib=20, device='cpu', cleanup=lambda: None,
                        read_memory=lambda: {'physical_footprint_bytes': next(readings)})
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown'),
                 memory_guard=guard) == 75
    record = json.loads(receipt.read_text())
    pending = torch.load(record['checkpoint'], weights_only=True)
    assert record['token'] == 'test-child'
    assert record['progress'] == ['training', 0, 0, 1, 1]
    assert pending['update_index'] == pending['global_updates'] == 1


@pytest.mark.parametrize('epoch,trained_values', [(1, False), (2, True)])
def test_independent_evaluation_uses_snapshot_progress_and_full_development(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, epoch: int, trained_values: bool,
) -> None:
    from dataclasses import replace

    from training import game_evaluation
    from training.flow_iql import evaluate_checkpoint, train

    args, inputs = _fixture(tmp_path)
    inputs = replace(inputs, train=(0,), validation=(1,))
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    args.checkpoint = args.output / f'checkpoints/trace-epoch-{epoch:04d}.pt'
    saved = args.checkpoint.read_bytes()
    latest = (args.output / 'checkpoints/flow-iql-latest.pt').read_bytes()
    training_status = (args.output / 'training-status.json').read_bytes()
    games = _JournaledGames()
    monkeypatch.setattr(game_evaluation, 'prepare_engine', lambda _args: 'fixture-engine')
    monkeypatch.setattr(game_evaluation, 'run_games', games.run)
    metrics: list[dict[str, object]] = []

    def record(self: TrackingRun, values: Mapping[str, object], step: int) -> bool:
        metrics.append(dict(values))
        return True

    monkeypatch.setattr(TrackingRun, 'log', record)
    evaluation_ui = TrainingUI()
    assert evaluate_checkpoint(args, inputs, evaluation_ui, run_hashes=('closed', 'unknown')) == 0
    from training.flow_iql import FlowIQLModel

    expected_model = FlowIQLModel(model_config(args, inputs.vocabulary))
    assert evaluation_ui.metadata['parameters'] == sum(p.numel() for p in expected_model.parameters())
    result = json.loads((args.output / 'checkpoint-evaluation.json').read_text())
    development = json.loads(Path(result['development']).read_text())
    assert result['epoch'] == games.epochs[0] == epoch
    assert development['metrics']['decoded_actions'] == development['metrics']['decisions'] == 1
    assert ('q_mean' in development['metrics']) == trained_values
    assert development['report']['decoded_action_limit'] == 1  # Full held-out set, not limit 64.
    assert any('validation/decoded_action_accuracy' in row for row in metrics)
    assert args.checkpoint.read_bytes() == saved
    assert (args.output / 'checkpoints/flow-iql-latest.pt').read_bytes() == latest
    assert (args.output / 'training-status.json').read_bytes() == training_status
