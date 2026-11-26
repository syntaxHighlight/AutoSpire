"""Bounded host preparation through the production GRPO update."""

from collections.abc import Sequence
from itertools import pairwise
from threading import Event, Thread, current_thread

import mlx.core as mx
import pytest
from mlx.optimizers import Adam
from mlx.utils import tree_flatten

from autospire.actions import ActionRoot, ActionSpace, CompleteAction
from autospire.config import ModelConfig
from autospire.grpo import GRPOOptions, Rollout, TrainingLossRequest, train_grpo
from autospire.mlx_model.inputs import EntityVocabulary, SceneRecords, known
from autospire.mlx_model.policy import (
    ScenePolicy,
    TrainingBatchPlan,
    TrainingNumericInputs,
)
from autospire.mlx_model.transitions import PolicyTrainingStep


def _policy() -> ScenePolicy:
    vocabulary = EntityVocabulary.from_catalog({"definitions": [], "accepted_tag_vocabulary": []}, "a" * 64)
    return ScenePolicy(vocabulary, ModelConfig(16, 2, 2, 1, 1, 1, history_architecture="gru"))


def _group() -> tuple[Rollout[PolicyTrainingStep], ...]:
    scenes = tuple(SceneRecords.from_observation({
        "player": {"hp": known(hp), "combat": {"state": "not_applicable"}},
        "scene": {"type": "map", "battle": {"state": "not_applicable"}},
    }) for hp in (30, 29, 28, 27))
    action = CompleteAction("leave", scope="room")
    space = ActionSpace((ActionRoot(action=action), ActionRoot(action=CompleteAction("end_turn"))))
    return tuple(Rollout(
        tuple(PolicyTrainingStep.from_transition(before, after, space, action)
              for before, after in pairwise(path)),
        float(reward), (-0.7, -0.7, -0.7),
    ) for reward, path in enumerate((scenes, scenes[::-1])))


@pytest.mark.parametrize("history_adjoint", [False, True])
def test_prefetch_preserves_update_and_history_boundary(monkeypatch: pytest.MonkeyPatch, history_adjoint: bool) -> None:
    caller = current_thread()
    calls: list[tuple[tuple[tuple[int, ...], ...], bool, Thread]] = []
    next_preparation_started = Event()
    first_batch_started = Event()
    with mx.stream(mx.cpu):
        serial, prefetch = _policy(), _policy()
        prefetch.update(serial.parameters())
        serial_optimizer, prefetch_optimizer = Adam(0.001), Adam(0.001)
        original_prepare = prefetch.prepare_training_batch
        original_numeric = prefetch.training_numeric_inputs

        def prepare(
            requests: Sequence[TrainingLossRequest[PolicyTrainingStep]], *, include_history: bool, debug_validation: bool,
        ) -> TrainingBatchPlan:
            calls.append((tuple(positions for _, positions, _, _ in requests), include_history, current_thread()))
            if current_thread() is not caller:
                next_preparation_started.set()
                assert first_batch_started.wait(timeout=5)
            return original_prepare(requests, include_history=include_history, debug_validation=debug_validation)

        def numeric(
            plan: TrainingBatchPlan, readout_rows: Sequence[mx.array] | None = None, *, debug_validation: bool,
        ) -> TrainingNumericInputs:
            if plan.requests[0][1] == (0,):
                assert next_preparation_started.wait(timeout=5)
                first_batch_started.set()
            return original_numeric(plan, readout_rows, debug_validation=debug_validation)

        monkeypatch.setattr(prefetch, "prepare_training_batch", prepare)
        monkeypatch.setattr(prefetch, "training_numeric_inputs", numeric)
        groups = (_group(),)
        options = GRPOOptions(decisions_per_gradient_block=1)
        baseline = train_grpo(serial, serial_optimizer, groups, options=options, device_batch_budget={},
                              history_episode_adjoint=history_adjoint)
        actual = train_grpo(prefetch, prefetch_optimizer, groups, options=options, device_batch_budget={},
                            history_episode_adjoint=history_adjoint, prefetch_training_batches=True)

        assert actual.to_json()["prefetchTrainingBatches"] is True
        assert actual.loss == pytest.approx(baseline.loss, abs=1e-6)
        assert actual.history_adjoint_cohort_count == baseline.history_adjoint_cohort_count == int(history_adjoint)
        assert actual.device_batch_count == baseline.device_batch_count == len(calls) == 3
        assert [positions for positions, _, _ in calls] == [((0,), (0,)), ((1,), (1,)), ((2,), (2,))]
        assert all(include_history == (not history_adjoint) for _, include_history, _ in calls)
        assert calls[0][2] is caller and calls[1][2] is calls[2][2] and calls[1][2] is not caller
        for reference, candidate in ((serial.parameters(), prefetch.parameters()),
                                     (serial_optimizer.state, prefetch_optimizer.state)):
            for (name, expected), (actual_name, observed) in zip(tree_flatten(reference), tree_flatten(candidate), strict=True):
                assert name == actual_name
                assert mx.allclose(expected, observed, atol=1e-6).item(), name


def test_background_preparation_failure_joins_worker_before_return(monkeypatch: pytest.MonkeyPatch) -> None:
    caller = current_thread()
    workers: list[Thread] = []
    with mx.stream(mx.cpu):
        model, optimizer = _policy(), Adam(0.001)
        original_prepare = model.prepare_training_batch
        initial = dict(tree_flatten(model.parameters()))

        def prepare(
            requests: Sequence[TrainingLossRequest[PolicyTrainingStep]], *, include_history: bool, debug_validation: bool,
        ) -> TrainingBatchPlan:
            if current_thread() is not caller:
                workers.append(current_thread())
                raise RuntimeError("next training batch preparation failed")
            return original_prepare(requests, include_history=include_history, debug_validation=debug_validation)

        monkeypatch.setattr(model, "prepare_training_batch", prepare)
        with pytest.raises(RuntimeError, match="next training batch preparation failed"):
            train_grpo(model, optimizer, (_group(),), options=GRPOOptions(decisions_per_gradient_block=1),
                       device_batch_budget={}, prefetch_training_batches=True)

        assert len(workers) == 1 and not workers[0].is_alive()
        assert optimizer.step.item() == 0
        assert all(mx.array_equal(initial[name], value).item() for name, value in tree_flatten(model.parameters()))
        model.host.reset_training_cache(0)
        assert model.host.metrics()["work_entries"] == 0


@pytest.mark.parametrize(("debug_validation", "profile_device_memory"), [(True, False), (False, True)])
def test_diagnostics_keep_an_explicit_prefetch_request_serial(
    monkeypatch: pytest.MonkeyPatch, debug_validation: bool, profile_device_memory: bool,
) -> None:
    caller = current_thread()
    with mx.stream(mx.cpu):
        model = _policy()
        original_prepare = model.prepare_training_batch

        def prepare(
            requests: Sequence[TrainingLossRequest[PolicyTrainingStep]], *, include_history: bool, debug_validation: bool,
        ) -> TrainingBatchPlan:
            assert current_thread() is caller
            return original_prepare(requests, include_history=include_history, debug_validation=debug_validation)

        monkeypatch.setattr(model, "prepare_training_batch", prepare)
        metrics = train_grpo(model, Adam(0.001), (_group(),), options=GRPOOptions(decisions_per_gradient_block=1),
                             device_batch_budget={}, prefetch_training_batches=True, verify_behavior=False,
                             debug_validation=debug_validation, profile_device_memory=profile_device_memory)
        assert metrics.did_update and metrics.device_batch_count == 3
        assert metrics.to_json()["prefetchTrainingBatches"] is False
        host = model.host.metrics()
        assert all(host[f"loss_{key}"] == 0 for key in ("scene_builds", "root_builds", "target_scans", "history_builds"))
