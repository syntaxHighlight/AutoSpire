"""Bounded development batches retain source-order noise, labels and diagnostics."""

import gc
import weakref
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from encoding.vocabulary import Vocabulary
from monitoring.terminal import TrainingUI
from policy.action_layout import ProjectionDiagnostics
from policy.flow_iql import FlowIQLModel
from policy.mlx_model import DecisionFeatures, MLXPolicy, TrajectoryFeatures
from policy.mlx_session import generate_batch
from tests.policy.test_mlx_special_actions import selection_decision
from tests.policy.test_mlx_unordered_actions import unordered_decision
from tests.training.test_flow_iql_workflow import _fixture, _JournaledGames
from tests.training.test_mlx_workflow_resume import equal
from training import flow_iql_validation as validation
from training.data.dataset import TraceDataset
from training.flow_iql import train
from training.flow_iql_learning import BoundData
from training.model_setup import model_config


def test_development_batches_preserve_noise_actions_and_full_coverage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    args, inputs = _fixture(tmp_path)
    original = validation.bind_data(args, inputs, run_hashes=('closed', 'unknown'))
    combat = inputs.trajectories[0][0]
    steps = (unordered_decision(), combat, selection_decision('ordered'), combat, unordered_decision())
    transitions = []
    for index, step in enumerate(steps):
        assert step.action is not None
        last = index == len(steps) - 1
        transitions.append(replace(original.certificates[0].transitions[int(last)],
            decision_index=index, record_order=index, action=step.action,
            next_index=None if last else index + 1))
    certificate = replace(original.certificates[0], transitions=tuple(transitions),
                          mc_returns=None, record_orders=tuple(range(len(steps))))
    inputs = TraceDataset((steps,), (0,), (0,), Vocabulary.from_observations(
        [step.observation for step in steps]), 'mixed-batch-fixture')
    data = BoundData((certificate,), 'fixture-sidecar', {0: 2 * len(steps)})
    model = FlowIQLModel(inputs.vocabulary, model_config(args), seed=args.seed)
    batch_lengths: list[int] = []
    streams: list[np.ndarray] = []
    actions: list[tuple[str, ...]] = []

    def track(model: MLXPolicy, features: Sequence[DecisionFeatures], keys: Sequence[mx.array], *,
              sample: bool, on_indexed_projection: Callable[[int, ProjectionDiagnostics], None] | None = None,
              ) -> tuple[list[tuple[str, ...]], list[mx.array], list[mx.array]]:
        batch_lengths.append(len(features))
        streams.extend(np.asarray(key).copy() for key in keys)
        result = generate_batch(model, features, keys, sample=sample,
                                on_indexed_projection=on_indexed_projection)
        actions.extend(result[0])
        return result

    monkeypatch.setattr(validation, 'generate_batch', track)
    args.eval_action_limit = len(steps)
    args.eval_batch_size = 1
    expected = validation.evaluate(model, args, inputs, data)
    assert batch_lengths == [1] * len(steps)
    expected_streams, expected_actions = streams.copy(), actions.copy()
    batch_lengths.clear()
    streams.clear()
    actions.clear()
    args.eval_batch_size = 3
    actual = validation.evaluate(model, args, inputs, data)
    equal(expected, actual)
    assert batch_lengths == [3, 2]
    np.testing.assert_array_equal(streams, expected_streams)
    assert actions == expected_actions
    assert actual['scenes'] == len(steps)
    assert actual['endpoint_set_count'] == actual['decoded_set_count'] == 2
    groups = actual['groups']
    assert isinstance(groups, dict)
    assert groups['all']['decisions'] == groups['all']['decoded_actions'] == len(steps)
    assert len([name for name in groups if name.startswith('scene/')]) > 1

    args.eval_action_limit = 0
    report = validation.evaluate(model, args, inputs, data)
    no_decode_groups = report['groups']
    assert isinstance(no_decode_groups, dict)
    for label, row in groups.items():
        for name, value in row.items():
            if name in ('unweighted_flow_loss', 'denoising_endpoint_slot_accuracy',
                        'denoising_endpoint_action_accuracy', 'td_rmse', 'td_bias'):
                assert no_decode_groups[label][name] == pytest.approx(value, rel=2e-6, abs=2e-6)
    assert report['endpoint_set_count'] == 2
    assert no_decode_groups['all']['decoded_actions'] == 0


def test_generation_diagnostics_keep_original_indices_after_shape_grouping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from policy import mlx_session

    args, inputs = _fixture(tmp_path)
    model = FlowIQLModel(inputs.vocabulary, model_config(args), seed=args.seed)
    features = model.features([inputs.trajectories[0]]).decisions
    monkeypatch.setattr(mlx_session, 'flow_groups', lambda _references, _layouts: ((1,), (0,)))
    indexed: list[tuple[int, ProjectionDiagnostics]] = []
    legacy: list[ProjectionDiagnostics] = []
    actions, scores, keys = generate_batch(model.policy, features,
        [mx.random.key(1), mx.random.key(2)], sample=False, on_projection=legacy.append,
        on_indexed_projection=lambda index, diagnostic: indexed.append((index, diagnostic)))
    assert [index for index, _ in indexed] == [1, 0]
    assert legacy == [diagnostic for _, diagnostic in indexed]
    assert len(actions) == len(scores) == len(keys) == 2
    for action, step in zip(actions, inputs.trajectories[0], strict=True):
        step.space.command(action, revision=step.space.revision)


def test_games_checkpoint_does_not_bind_sidecar_or_restore_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from training import game_evaluation

    args, inputs = _fixture(tmp_path, mc_epochs=0)
    assert train(args, inputs, TrainingUI(), run_hashes=('closed', 'unknown')) == 0
    args.evaluate_games = True
    args.transition_sidecar = tmp_path / 'missing-sidecar.json'
    inputs = replace(inputs, train=(1,), validation=(0,))

    def unexpected(*_arguments: object, **_options: object) -> None:
        pytest.fail('game-only evaluation must not load certificates or EMA')

    monkeypatch.setattr(validation, 'bind_data', unexpected)
    monkeypatch.setattr(validation, 'make_target', unexpected)
    monkeypatch.setattr(game_evaluation, 'prepare_engine', lambda _args: 'fixture-engine')
    monkeypatch.setattr(game_evaluation, 'run_games', _JournaledGames().run)
    assert validation.evaluate_checkpoint(args, inputs, TrainingUI()) == 0


def test_development_releases_every_decision_before_the_next_trajectory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    args, inputs = _fixture(tmp_path)
    data = validation.bind_data(args, inputs, run_hashes=('closed', 'unknown'))
    inputs = replace(inputs, train=(), validation=(0, 1))
    model = FlowIQLModel(inputs.vocabulary, model_config(args), seed=args.seed)
    references: list[weakref.ReferenceType[DecisionFeatures]] = []
    original = FlowIQLModel.features
    completed: list[str] = []

    def assert_released() -> None:
        gc.collect()
        assert all(reference() is None for reference in references)

    def features(self: FlowIQLModel, batch: Sequence[Sequence[object]], *,
                 chunk_size: int | None = 64, recompute: bool = True) -> TrajectoryFeatures:
        assert_released()
        result = original(self, batch, chunk_size=chunk_size, recompute=recompute)
        references.extend(weakref.ref(decision) for decision in result.decisions)
        return result

    def check_memory(boundary: str) -> None:
        if boundary == 'after_development_trajectory':
            assert_released()
            completed.append(boundary)

    monkeypatch.setattr(FlowIQLModel, 'features', features)
    validation.evaluate(model, args, inputs, data, check_memory=check_memory)
    assert len(completed) == 2
