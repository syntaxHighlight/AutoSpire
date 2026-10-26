"""Advantage phases and weighted updates preserve complete-action normalization."""

import argparse
from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import TypedDict

import pytest
import torch

from tests.training.test_value_training import _case
from training.config import parse_args, resolved_config
from training.trainer import advantage_strength, update


class _AdvantageSettings(TypedDict):
    advantage_strength: float
    advantage_temperature: float
    advantage_min_weight: float
    advantage_max_weight: float


def test_advantage_schedule_uses_the_resumable_update_boundary(tmp_path: Path) -> None:
    args = parse_args(['--set', f'data.dataset={tmp_path}',
                       '--set', 'training.advantage.enabled=true'])
    assert advantage_strength(args, epoch=0, update_index=9, update_count=10) == 0
    assert advantage_strength(args, epoch=1, update_index=0, update_count=10) == 0
    assert advantage_strength(args, epoch=1, update_index=5, update_count=10) == 0.5
    assert advantage_strength(args, epoch=2, update_index=0, update_count=10) == 1
    args.advantage_ramp_epochs = 0
    assert advantage_strength(args, epoch=1, update_index=0, update_count=10) == 1
    args.advantage_enabled = False
    assert advantage_strength(args, epoch=2, update_index=0, update_count=10) == 0
    assert resolved_config(args)['training']['advantage']['enabled'] is False


@pytest.mark.parametrize('assignment', [
    'warmup_epochs=-1', 'ramp_epochs=-1', 'temperature=0',
    'temperature=.nan', 'min_weight=0', 'min_weight=1.1', 'max_weight=0.9',
])
def test_invalid_advantage_settings_fail_at_configuration_boundary(
    tmp_path: Path, assignment: str,
) -> None:
    with pytest.raises(SystemExit):
        parse_args(['--set', f'data.dataset={tmp_path}',
                    '--set', f'training.advantage.{assignment}'])


def test_weighted_update_normalizes_over_the_whole_accumulation_window() -> None:
    model, traces = _case()
    reference = deepcopy(model)
    # A fixed pre-action baseline makes weights depend on the known return,
    # so the unequal trajectory lengths exercise the accumulation denominator.
    with torch.no_grad():
        model.value_head.output.weight.zero_()
        model.value_head.output.bias.zero_()
        reference.load_state_dict(model.state_dict())
    settings: _AdvantageSettings = dict(advantage_strength=1.0, advantage_temperature=0.5,
                    advantage_min_weight=0.2, advantage_max_weight=5.0)
    actual = update(model, [torch.optim.SGD(model.parameters(), lr=0.01)],
                    [[traces[0]], [traces[1]], [traces[2]]], **settings)
    optimizer = torch.optim.SGD(reference.parameters(), lr=0.01)
    result = reference.supervise(reference.encode(list(traces)), **settings)
    assert result.value_loss_sum is not None
    objective = (result.loss_sum / result.action_weight_sum
                 + result.value_loss_sum / result.value_count)
    torch.autograd.backward(objective)
    norm = torch.nn.utils.clip_grad_norm_(reference.parameters(), 1.0)
    optimizer.step()
    assert actual['weighted_policy_loss'] == pytest.approx(
        float(result.loss_sum.detach() / result.action_weight_sum), rel=2e-5)
    assert actual['action_loss'] == pytest.approx(
        float(result.unweighted_loss_sum.detach()) / result.action_count, rel=2e-5)
    assert actual['action_weight_sum'] == pytest.approx(float(result.action_weight_sum))
    assert actual['grad_norm'] == pytest.approx(float(norm), rel=2e-5)
    for observed, expected in zip(model.parameters(), reference.parameters(), strict=True):
        torch.testing.assert_close(observed, expected, rtol=2e-5, atol=2e-7)


def test_advantage_checkpoint_resume_matches_uninterrupted_training(tmp_path: Path) -> None:
    from monitoring.terminal import TrainingUI
    from training.data.dataset import TraceDataset
    from training.trainer import train

    model, traces = _case()
    inputs = TraceDataset(traces, (0, 1, 2), (), model.vocabulary, 'fixed-dataset')
    common = ['--set', f'data.dataset={tmp_path}', '--set', 'evaluation.enabled=false',
              '--set', 'logging.tensorboard=false', '--set', 'model.scene.width=8',
              '--set', 'model.scene.heads=2', '--set', 'model.scene.layers=1',
              '--set', 'model.scene.summary_tokens=2', '--set', 'model.trace.layers=1',
              '--set', 'model.trace.sdpa.heads=2', '--set', 'training.advantage.enabled=true',
              '--set', 'training.accumulation.mode=microbatches',
              '--set', 'training.accumulation.target=2']
    whole = tmp_path / 'whole'
    split = tmp_path / 'split'
    with TrainingUI(manage_signals=False) as ui:
        assert train(parse_args([*common, '--set', f'output.directory={whole}',
                                 '--set', 'training.epochs=2']), inputs, ui) == 0
    with TrainingUI(manage_signals=False) as ui:
        assert train(parse_args([*common, '--set', f'output.directory={split}',
                                 '--set', 'training.epochs=1']), inputs, ui) == 0
    with TrainingUI(manage_signals=False) as ui:
        assert train(parse_args([*common, '--set', f'output.directory={split}',
                                 '--set', 'training.epochs=2', '--resume', 'latest']), inputs, ui) == 0
    expected = torch.load(whole / 'checkpoints/trace-latest.pt', weights_only=True)
    actual = torch.load(split / 'checkpoints/trace-latest.pt', weights_only=True)
    assert actual['global_updates'] == expected['global_updates'] == 4
    assert actual['signature'] == expected['signature']
    torch.testing.assert_close(actual['model'], expected['model'], rtol=0, atol=0)
    torch.testing.assert_close(actual['optimizers'], expected['optimizers'], rtol=0, atol=0)
    for observed, reference in zip(actual['report']['epochs'], expected['report']['epochs'], strict=True):
        for key in ('action_loss', 'weighted_policy_loss', 'action_weight_sum', 'value_loss'):
            assert observed[key] == reference[key]


def test_advantage_mid_epoch_resume_preserves_weights_and_phase(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from monitoring.terminal import TrainingUI
    from training import trainer
    from training.data.dataset import TraceDataset

    class StopAtUpdateBoundary(TrainingUI):
        def summary(self, values: Mapping[str, object]) -> None:
            super().summary(values)
            # Stop after a nonzero ramp update, before this epoch completes.
            if values.get('更新步') == 2:
                self.stop_requested = True

    model, traces = _case()
    inputs = TraceDataset(traces, (0, 1, 2), (), model.vocabulary, 'fixed-dataset')
    common = ['--set', f'data.dataset={tmp_path}', '--set', 'evaluation.enabled=false',
              '--set', 'logging.tensorboard=false', '--set', 'model.scene.width=8',
              '--set', 'model.scene.heads=2', '--set', 'model.scene.layers=1',
              '--set', 'model.scene.summary_tokens=2', '--set', 'model.trace.layers=1',
              '--set', 'model.trace.sdpa.heads=2', '--set', 'training.advantage.enabled=true',
              '--set', 'training.advantage.warmup_epochs=0',
              '--set', 'training.advantage.ramp_epochs=1', '--set', 'training.epochs=2',
              '--set', 'training.accumulation.mode=microbatches',
              '--set', 'training.accumulation.target=1']
    phases: dict[str, list[float]] = {}
    original_strength = trainer.advantage_strength

    def record_strength(args: argparse.Namespace, *, epoch: int, update_index: int,
                        update_count: int) -> float:
        strength = original_strength(args, epoch=epoch, update_index=update_index,
                                     update_count=update_count)
        phases.setdefault(args.output.name, []).append(strength)
        return strength

    monkeypatch.setattr(trainer, 'advantage_strength', record_strength)
    whole, split = tmp_path / 'whole-mid', tmp_path / 'split-mid'
    with TrainingUI(manage_signals=False) as ui:
        assert trainer.train(parse_args([*common, '--set', f'output.directory={whole}']),
                             inputs, ui) == 0
    with StopAtUpdateBoundary(manage_signals=False) as ui:
        assert trainer.train(parse_args([*common, '--set', f'output.directory={split}']),
                             inputs, ui) == 130
    interrupted = torch.load(split / 'checkpoints/trace-latest.pt', weights_only=True)
    assert interrupted['epoch'] == 0 and interrupted['position'] == 2
    assert interrupted['global_updates'] == 2
    assert interrupted['weighted_total'] > 0 and interrupted['weight_sum'] > 0
    assert interrupted['weight_sum'] != pytest.approx(interrupted['count'])
    assert interrupted['weighted_total'] != pytest.approx(interrupted['total'])
    assert phases[split.name] == pytest.approx([0, 1 / 3])
    with TrainingUI(manage_signals=False) as ui:
        assert trainer.train(parse_args([*common, '--set', f'output.directory={split}',
                                         '--resume', 'latest']), inputs, ui) == 0
    expected = torch.load(whole / 'checkpoints/trace-latest.pt', weights_only=True)
    actual = torch.load(split / 'checkpoints/trace-latest.pt', weights_only=True)
    assert phases[split.name] == phases[whole.name] == [0, 1 / 3, 2 / 3, 1, 1, 1]
    assert actual['global_updates'] == expected['global_updates'] == 6
    torch.testing.assert_close(actual['model'], expected['model'], rtol=0, atol=0)
    torch.testing.assert_close(actual['optimizers'], expected['optimizers'], rtol=0, atol=0)
    for observed, reference in zip(actual['report']['epochs'], expected['report']['epochs'], strict=True):
        for key in ('loss', 'action_loss', 'weighted_policy_loss', 'action_weight_sum', 'value_loss'):
            assert observed[key] == reference[key]
