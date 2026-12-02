from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import inf, nextafter

import mlx.core as mx
import pytest
from mlx import nn
from mlx.optimizers import Adam, AdamW, MultiOptimizer
from mlx.utils import tree_flatten, tree_map

from autospire.config import MOONLIGHT_MUON_KIND
from autospire.critic_inputs import CriticInputs
from autospire.json_types import JSONObject
from autospire.mlx_model.recipe_batching import RecipeDecisionWork, RecipeTrainingMemory
from autospire.training.critic_credit import CriticCreditStep
from autospire.training.optimizing import MoonlightMuon, make_optimizer, muon_parameter_names
from autospire.training.rloo import (
    RLOOBehaviorAuditError,
    RLOODeviceProfile,
    RLOOError,
    RLOOOptions,
    Rollout,
    TrainingLossRequest,
    _ModelLosses,
    group_advantages,
    train_rloo,
)

pytestmark = pytest.mark.metal
_LARGE_BUDGET = 128 << 20


@pytest.fixture(autouse=True)
def use_cpu() -> Iterator[None]:
    with mx.stream(mx.cpu):
        yield


@dataclass(frozen=True)
class _Space:
    has_choice: bool


@dataclass(frozen=True)
class _Step:
    space: _Space
    value: float
    targets: tuple[float, ...] = ()
    singular: bool = False
    scene_rows: int = 32
    history_pool_rows: int = 1


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = mx.array(0.0, dtype=mx.float32)
        self._history_calls: list[tuple[int, ...]] = []
        self._batch_calls: list[tuple[tuple[int, ...], ...]] = []

    def training_history_readouts(self, episodes: Sequence[tuple[Sequence[_Step], int]]) -> list[mx.array]:
        self._history_calls.append(tuple(last for _, last in episodes))
        return [self._project_history(mx.array([
            sum(step.value for step in steps[:position]) for position in range(last + 1)
        ], dtype=mx.float32)).reshape(last + 1, 1, 1) for steps, last in episodes]

    def _project_history(self, prefixes: mx.array) -> mx.array:
        return prefixes

    def _prediction(self, step: _Step, prefix: mx.array) -> mx.array:
        weight = mx.sqrt(self.weight) if step.singular else self.weight
        return weight * (step.value + prefix)

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[_Step]], *, readout_rows: Sequence[mx.array],
    ) -> list[_ModelLosses]:
        self._batch_calls.append(tuple(positions for _, positions, _, _ in requests))
        rows = iter(readout_rows)
        results: list[_ModelLosses] = []
        for steps, positions, choices, include_difference in requests:
            policy: list[mx.array | None] = []
            difference: list[mx.array | None] = []
            for position, choice in zip(positions, choices, strict=True):
                step = steps[position]
                prediction = self._prediction(step, next(rows).reshape(()))
                policy.append(prediction - 2 if choice else None)
                difference.append((prediction - step.targets[0]) ** 2 if include_difference and step.targets else None)
            results.append((policy, difference))
        assert next(rows, None) is None
        return results

    def training_memory_work(
        self, steps: Sequence[_Step], *, include_policy: Sequence[bool], include_difference: Sequence[bool],
        include_critic: Sequence[bool] | None = None,
    ) -> tuple[RecipeDecisionWork, ...]:
        critic_flags = (False,) * len(steps) if include_critic is None else include_critic
        return tuple(RecipeDecisionWork(1, step.history_pool_rows, step.scene_rows * (int(policy or critic) + int(difference)),
                                        0, int(difference))
                     for step, policy, difference, critic in zip(
                         steps, include_policy, include_difference, critic_flags, strict=True,
                     ))

    def training_memory(self, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory:
        # Background allocations in MLX do not change the test's planned batch boundaries.
        return RecipeTrainingMemory(
            active_bytes=0, gradient_bytes=gradient_bytes, width=1, heads=1, scene_layers=1, scene_hidden=1,
            scene_compute_bytes=4, history_slots=1, history_layers=1, history_hidden=1,
        )


def _scene_budget(model: _Model, *, rows: int, episodes: int, longest: int, auxiliary_rows: int = 0) -> int:
    gradient_bytes = 4 * sum(parameter.size for _, parameter in tree_flatten(model.trainable_parameters()))
    memory = model.training_memory(0, gradient_bytes)
    resident_bytes = memory.history_resident_bytes(episodes, longest)
    return memory.scene(0, rows, 0, auxiliary_rows, resident_bytes).peak_bytes


def test_rloo_group_advantages_use_raw_leave_one_out_score_deltas() -> None:
    assert group_advantages((7.0, 7.0, 7.0)) == (0.0, 0.0, 0.0)
    assert group_advantages((2.0, 0.0, 3.0)) == (0.5, -2.5, 2.0)
    higher = nextafter(1.0, inf)
    assert group_advantages((1.0, higher)) == (1.0 - higher, higher - 1.0)
    with pytest.raises(RLOOError, match="two finite"):
        group_advantages((4, inf))
    with pytest.raises(RLOOError, match="Nonfinite RLOO advantage"):
        group_advantages((-1e308, 1e308))


class _CriticModel(_Model):
    def __init__(self) -> None:
        super().__init__()
        self.value_weight = mx.array(0.2, dtype=mx.float32)
        self._critic_decisions = 0
        self._joint_critic_decisions = 0

    def training_critic_values(
        self, requests: Sequence[TrainingLossRequest[_Step]], *, readout_rows: Sequence[mx.array],
        critic_inputs: Sequence[CriticInputs],
    ) -> mx.array:
        self._critic_decisions += len(critic_inputs)
        return self._value_predictions(requests, readout_rows)

    def _value_predictions(
        self, requests: Sequence[TrainingLossRequest[_Step]], readout_rows: Sequence[mx.array],
    ) -> mx.array:
        return self.value_weight * mx.array([steps[i].value for steps, rows, _, _ in requests for i in rows])

    def training_batch_critic_losses(
        self, requests: Sequence[TrainingLossRequest[_Step]], *, readout_rows: Sequence[mx.array],
        critic_inputs: Sequence[CriticInputs | None],
    ) -> tuple[list[_ModelLosses], list[mx.array | None]]:
        self._joint_critic_decisions += sum(inputs is not None for inputs in critic_inputs)
        losses = self.training_batch_losses(requests, readout_rows=readout_rows)
        values = self._value_predictions(requests, readout_rows)
        return losses, [value if inputs is not None else None for value, inputs in zip(values, critic_inputs, strict=True)]


class _CriticWithSharedHistory(_CriticModel):
    def __init__(self) -> None:
        super().__init__()
        self.history_weight = mx.array(0.0, dtype=mx.float32)

    def _project_history(self, prefixes: mx.array) -> mx.array:
        return self.history_weight * prefixes

    def _value_predictions(
        self, requests: Sequence[TrainingLossRequest[_Step]], readout_rows: Sequence[mx.array],
    ) -> mx.array:
        base = super()._value_predictions(requests, readout_rows)
        shared = self.weight * mx.array([steps[i].value for steps, rows, _, _ in requests for i in rows])
        return base + shared + mx.stack(readout_rows).reshape(-1)


@pytest.mark.parametrize("balanced", [False, True])
def test_rloo_critic_credit_uses_detached_preupdate_values_and_trains_on_remaining_score(balanced: bool) -> None:
    steps = (_Step(_Space(True), 1), _Step(_Space(True), 2))
    episode = Rollout(
        steps, 1.0, (-2.0, -2.0),
        critic_inputs=tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(2)),
        critic_credit=(CriticCreditStep(0.0, True, 1), CriticCreditStep(0.25, True, 1)),
    )
    model, optimizer = _CriticModel(), Adam(0.001)
    metrics = train_rloo(
        model, optimizer, ((episode, episode),), training_memory_budget_bytes=_LARGE_BUDGET, debug_validation=True,
        options=RLOOOptions(
            difference_weight=0, critic_value_weight=0.5, critic_credit_weight=1, combat_lambda=0,
            critic_value_reduction="balancedByPhase" if balanced else "perDecision",
        ),
    )
    assert model._critic_decisions == 4 and model._joint_critic_decisions == 0
    # Values .2 and .4 give TD residuals .45 and .35 against a frozen run-start residual .8.
    assert metrics.tied_group_count == 1 and metrics.policy_objective_decision_count == metrics.critic_decisions == 4
    assert metrics.policy_loss == pytest.approx(-1.6)
    assert metrics.critic_value_loss == pytest.approx(0.38125)
    assert metrics.critic_explained_variance == pytest.approx(-2.24, abs=1e-5)
    assert metrics.critic_combat_value_loss == metrics.critic_value_loss
    assert metrics.critic_combat_explained_variance == metrics.critic_explained_variance
    assert metrics.critic_combat_decisions == 4 and metrics.critic_between_combat_decisions == 0
    assert metrics.critic_between_combat_value_loss is None
    assert metrics.critic_between_combat_explained_variance is None
    assert metrics.loss == pytest.approx(-1.6 + 0.5 * 0.38125)
    assert optimizer.state["weight"]["m"].item() == pytest.approx(0.17)
    assert optimizer.state["value_weight"]["m"].item() == pytest.approx(-0.075)


def test_rloo_critic_value_gradient_reaches_shared_parameters_and_causal_history() -> None:
    steps = (_Step(_Space(True), 1, scene_rows=4096), _Step(_Space(True), 2, scene_rows=4096))
    episode = Rollout(
        steps, 1.0, (-2.0, -2.0),
        critic_inputs=tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(2)),
        critic_credit=(CriticCreditStep(0.0, True, 1), CriticCreditStep(0.25, True, 1)),
    )
    model, optimizer = _CriticWithSharedHistory(), Adam(0.001)
    # Exercise two actor batches regardless of the dispatch cost used by the planner.
    budget = _scene_budget(model, rows=8192, episodes=2, longest=1)
    metrics = train_rloo(
        model, optimizer, ((episode, episode),), training_memory_budget_bytes=budget,
        options=RLOOOptions(difference_weight=0, critic_value_weight=0.5, critic_credit_weight=1, combat_lambda=0),
    )
    assert metrics.device_batch_count == 2 and metrics.critic_device_batch_count == 1
    assert model._critic_decisions == 4
    # The shared weight gets both the actor's decision gradient and the value gradient.
    # The value residual at the second step also reaches the previous step's history.
    assert optimizer.state["weight"]["m"].item() == pytest.approx(0.05)
    assert optimizer.state["history_weight"]["m"].item() == pytest.approx(-0.0175)
    assert optimizer.state["value_weight"]["m"].item() == pytest.approx(-0.075)


def test_rloo_critic_warmup_does_one_value_forward_without_credit() -> None:
    episode = Rollout(
        (_Step(_Space(True), 1),), 1.0, (-2.0,),
        critic_inputs=(CriticInputs("only", None, None, None, None, None),),
        critic_credit=(CriticCreditStep(0.0, True, 1),),
    )
    model, optimizer = _CriticModel(), Adam(0.001)
    metrics = train_rloo(
        model, optimizer, ((episode, episode),), training_memory_budget_bytes=_LARGE_BUDGET,
        options=RLOOOptions(
            difference_weight=0, critic_value_weight=0.5, critic_credit_weight=1, critic_warmup_rounds=1,
        ).for_round(1),
    )
    assert model._critic_decisions == 0 and model._joint_critic_decisions == 2
    assert metrics.device_batch_count == 1 and metrics.critic_device_batch_count == 0
    assert metrics.policy_objective_decision_count == 0 and metrics.critic_decisions == 2
    assert metrics.critic_value_loss == pytest.approx(0.64)
    assert optimizer.state["value_weight"]["m"].item() == pytest.approx(-0.08)


def test_rloo_only_batches_selected_actor_steps_and_keeps_all_critic_steps() -> None:
    steps = (_Step(_Space(False), 1), _Step(_Space(True), 2), _Step(_Space(False), 3))
    episode = Rollout(
        steps, 1.0, (0.0, -2.0, 0.0),
        critic_inputs=tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(3)),
        critic_credit=tuple(CriticCreditStep(position / 4, True, 1) for position in range(3)),
    )
    model, optimizer = _CriticModel(), Adam(0.001)
    metrics = train_rloo(
        model, optimizer, ((episode, episode),), training_memory_budget_bytes=_LARGE_BUDGET,
        debug_validation=True, profile_device_memory=True,
        options=RLOOOptions(difference_weight=0, critic_value_weight=0.5, critic_credit_weight=1, combat_lambda=0),
    )
    assert metrics.device_profile is not None
    assert [row["decisions"] for row in metrics.device_profile.intervals if row["phase"] == "gradient_batch"] == [2]
    assert [row["decisions"] for row in metrics.device_profile.intervals if row["phase"] == "critic_gradient_batch"] == [6]
    assert metrics.policy_loss == pytest.approx(-0.7)
    assert metrics.critic_value_loss == pytest.approx((0.8**2 + 0.35**2 + 0.1**2) / 3)
    assert optimizer.step.item() == 1


@pytest.mark.parametrize(
    ("balanced", "value_loss", "value_moment"),
    [(False, 0.2575, -0.04), (True, 0.353125, -0.05)],
)
def test_rloo_critic_weights_and_measures_mixed_phases(
    balanced: bool, value_loss: float, value_moment: float,
) -> None:
    episode = Rollout(
        tuple(_Step(_Space(True), value) for value in (1, 2, 3)), 1.0, (-2.0,) * 3,
        critic_inputs=tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(3)),
        critic_credit=(
            CriticCreditStep(0.0, False), CriticCreditStep(0.25, True, 1), CriticCreditStep(0.5, True, 1),
        ),
    )
    model, optimizer = _CriticModel(), Adam(0.001)
    metrics = train_rloo(
        model, optimizer, ((episode, episode),), training_memory_budget_bytes=_LARGE_BUDGET,
        options=RLOOOptions(
            difference_weight=0, critic_value_weight=0.5, combat_credit_weight=1, between_combat_credit_weight=0,
            combat_lambda=0, critic_value_reduction="balancedByPhase" if balanced else "perDecision",
        ),
    )
    assert metrics.policy_loss == pytest.approx(-2.5)
    assert metrics.policy_objective_decision_count == metrics.critic_combat_decisions == 4
    assert metrics.critic_decisions == 6 and metrics.critic_between_combat_decisions == 2
    assert metrics.critic_combat_value_loss == pytest.approx(0.06625)
    assert metrics.critic_between_combat_value_loss == pytest.approx(0.64)
    assert metrics.critic_explained_variance == pytest.approx(-2.24, abs=1e-5)
    assert metrics.critic_combat_explained_variance == pytest.approx(-2.24, abs=1e-5)
    assert metrics.critic_between_combat_explained_variance is None
    assert metrics.critic_value_loss == pytest.approx(value_loss)
    assert metrics.loss == pytest.approx(-2.5 + 0.5 * value_loss)
    assert optimizer.state["weight"]["m"].item() == pytest.approx(0.645)
    assert optimizer.state["value_weight"]["m"].item() == pytest.approx(value_moment)


def test_rloo_configures_phase_credit_and_disables_only_credit_during_warmup() -> None:
    options = RLOOOptions.from_config({
        "differenceWeight": 0.25, "behaviorLogProbabilityTolerance": 1e-4,
        "criticCreditWeight": 0.8, "combatCreditWeight": 0, "criticWarmupRounds": 2,
        "criticValueReduction": "balancedByPhase", "maxGradNorm": 3,
    }, critic_enabled=True)
    assert options.combat_credit_weight == 0 and options.between_combat_credit_weight is None
    assert options.critic_credit_weight == 0.8
    first = options.for_round(1)
    assert first == options.for_round(2)
    assert first.critic_credit_weight == first.combat_credit_weight == first.between_combat_credit_weight == 0
    assert first.critic_value_weight == options.critic_value_weight == 0.5
    assert first.critic_value_reduction == options.critic_value_reduction == "balancedByPhase"
    assert first.difference_weight == options.difference_weight == 0.25
    assert first.max_grad_norm == options.max_grad_norm == 3
    assert options.for_round(3) is options


@pytest.mark.parametrize("field", [
    {"combatCreditWeight": 1.01}, {"betweenCombatCreditWeight": -0.1}, {"criticValueReduction": "sum"},
    {"criticWarmupRounds": -1}, {"maxGradNorm": 0},
])
def test_rloo_rejects_invalid_phase_and_clipping_configuration(field: JSONObject) -> None:
    with pytest.raises(ValueError):
        RLOOOptions.from_config({
            "differenceWeight": 0.25, "behaviorLogProbabilityTolerance": 1e-4, **field,
        }, critic_enabled=True)


@pytest.mark.parametrize("split", [False, True])
def test_rloo_clips_accumulated_gradient_once_per_update(split: bool) -> None:
    model, optimizer = _HistoryModel(), Adam(0.001)
    forced, choice = _Space(False), _Space(True)
    groups = ((
        Rollout((_Step(forced, 8), _Step(choice, 7)), 1.0, (0, -2.0)),
        Rollout((_Step(forced, 0), _Step(choice, 1)), 0.0, (0, -2.0)),
    ),)
    budget = _scene_budget(model, rows=32, episodes=1, longest=1) if split else _LARGE_BUDGET
    metrics = train_rloo(
        model, optimizer, groups, training_memory_budget_bytes=budget, options=RLOOOptions(max_grad_norm=0.25),
    )
    assert metrics.device_batch_count == (2 if split else 1)
    assert metrics.gradient_norm == pytest.approx(5.0)
    assert metrics.gradient_clip_scale == pytest.approx(0.05)
    assert optimizer.state["weight"]["m"].item() == pytest.approx(-0.015)
    assert optimizer.state["history_weight"]["m"].item() == pytest.approx(-0.020)


def test_rloo_sums_episode_log_probabilities_and_uses_original_group_slots() -> None:
    choice, forced = _Space(True), _Space(False)
    groups = (
        (
            Rollout((_Step(choice, 1, (1,)), _Step(forced, 2, (2,)), _Step(choice, 3)), 2, (-1, 0, -3)),
            Rollout((_Step(choice, 1),), 0, (-3,)),
            Rollout((_Step(forced, 1),), 3, (0,)),
        ),
        (Rollout((_Step(choice, 2),), 3, (-2,)), Rollout((_Step(forced, 1),), 0, (0,))),
        (Rollout((_Step(choice, 1, (3,)),), 4, (-2,)), Rollout((_Step(forced, 1),), 4, (0,))),
        (Rollout((_Step(forced, 1),), 0, (0,)), Rollout((_Step(forced, 1),), 1, (0,))),
    )
    auxiliary = ((_Step(choice, 4, (4,)),),)
    split_model, full_model = _Model(), _Model()
    split_optimizer, full_optimizer = Adam(0.001), Adam(0.001)

    split_budget = _scene_budget(split_model, rows=64, episodes=5, longest=2, auxiliary_rows=2)
    split = train_rloo(split_model, split_optimizer, groups, auxiliary=auxiliary,
                       options=RLOOOptions(), training_memory_budget_bytes=split_budget)
    full = train_rloo(full_model, full_optimizer, groups, auxiliary=auxiliary,
                      options=RLOOOptions(), training_memory_budget_bytes=_LARGE_BUDGET)
    # Group 1 uses advantages (0.5, -2.5, 2), logp sums (-4, -2, 0), and derivatives (7, 1, 0).
    # Its loss and gradient are -1 and -1/3. Group 2 contributes +3 and -3.
    # The tied and forced-only groups contribute zero, and all four groups count in the mean.
    expected_policy = 1 / 2
    expected_gradient = -5 / 6
    assert split.policy_loss == pytest.approx(expected_policy)
    assert split.difference_loss == pytest.approx(7.5)
    assert split.loss == pytest.approx(expected_policy + 0.5 * 7.5)
    assert split.max_behavior_log_probability_error is None
    assert split.to_json()["maxBehaviorLogProbabilityError"] is None
    assert split.group_count == 4 and split.tied_group_count == 1
    assert split.policy_decision_count == 5 and split.policy_objective_decision_count == 4
    assert split.difference_decision_count == 4 and split.difference_only_decision_count == 3
    assert split.did_update and full.did_update
    assert split.device_batch_count > full.device_batch_count == 1
    assert full.multi_episode_batch_count == 1 and full.max_episode_batch_width == 5
    assert split.estimated_peak_active_bytes is not None and split.estimated_peak_active_bytes <= split_budget
    assert split.loss == pytest.approx(full.loss)
    assert split_model.weight.item() == pytest.approx(full_model.weight.item())
    assert split_optimizer.step.item() == full_optimizer.step.item() == 1
    assert split_optimizer.state["weight"]["m"].item() == pytest.approx(0.1 * (expected_gradient - 0.5 * 13))
    assert split_optimizer.state["weight"]["m"].item() == pytest.approx(full_optimizer.state["weight"]["m"].item())


def test_rloo_forced_episode_reward_contributes_to_advantage_and_ties_skip_update() -> None:
    model, optimizer = _Model(), Adam(0.001)
    choice = Rollout((_Step(_Space(True), 1),), 0, (-2,))
    tie = Rollout((_Step(_Space(False), 1),), 0, (0,))
    win = Rollout(tie.steps, 1, (0,))
    options = RLOOOptions(difference_weight=0)
    tied = train_rloo(model, optimizer, ((choice, tie),), options=options, training_memory_budget_bytes=_LARGE_BUDGET)
    assert tied.tied_group_count == tied.policy_decision_count == 1
    assert tied.policy_objective_decision_count == 0
    assert not tied.did_update and optimizer.step.item() == 0
    assert model._history_calls == model._batch_calls == []

    updated = train_rloo(model, optimizer, ((choice, win),), options=options, training_memory_budget_bytes=_LARGE_BUDGET)
    assert updated.policy_loss == -1
    assert updated.did_update and optimizer.step.item() == 1


def test_rloo_tied_group_only_scores_successor_targets_in_normal_training() -> None:
    class SuccessorOnlyModel(_Model):
        def training_batch_losses(
            self, requests: Sequence[TrainingLossRequest[_Step]], *, readout_rows: Sequence[mx.array],
        ) -> list[_ModelLosses]:
            assert all(include_difference and not any(choices) for _, _, choices, include_difference in requests)
            return super().training_batch_losses(requests, readout_rows=readout_rows)

    model, optimizer = SuccessorOnlyModel(), Adam(0.001)
    choice = _Space(True)
    observed = Rollout((_Step(choice, 2, (3,)),), 1, (-2,))
    masked = Rollout((_Step(choice, 1),), 1, (-2,))
    metrics = train_rloo(model, optimizer, ((observed, masked),), options=RLOOOptions(),
                         training_memory_budget_bytes=_LARGE_BUDGET)

    assert metrics.tied_group_count == 1 and metrics.policy_decision_count == 2
    assert metrics.policy_objective_decision_count == metrics.policy_loss == 0
    assert metrics.difference_decision_count == metrics.difference_only_decision_count == 1
    assert metrics.difference_loss == 9
    assert metrics.did_update and optimizer.step.item() == 1 and model.weight.item() > 0


@pytest.mark.parametrize(("bad_log", "singular", "message"), [
    (-1.5, False, "Recorded behavior log probability"),
    (-2, True, "Nonfinite RLOO gradient"),
])
def test_rloo_rejects_later_bad_batch_before_any_publication(bad_log: float, singular: bool, message: str) -> None:
    model, optimizer = _Model(), Adam(0.001)
    choice, forced = _Space(True), _Space(False)
    steps = (_Step(choice, 1), _Step(choice, 2, singular=singular))
    groups = ((Rollout(steps, 1, (-2, bad_log)), Rollout((_Step(forced, 1),), 0, (0,))),)
    with pytest.raises(RLOOError, match=message):
        train_rloo(model, optimizer, groups, options=RLOOOptions(),
                   training_memory_budget_bytes=_scene_budget(model, rows=32, episodes=1, longest=1),
                   debug_validation=not singular)
    assert model._batch_calls == [((0,),), ((1,),)]
    assert model.weight.item() == optimizer.step.item() == 0
    assert "weight" not in optimizer.state


@pytest.mark.parametrize("reward", [1, 2])
def test_rloo_audit_points_to_original_episode_and_choice_in_one_forward(reward: float) -> None:
    model, optimizer = _Model(), Adam(0.001)
    choice, forced = _Space(True), _Space(False)
    steps = (_Step(forced, 1), _Step(choice, 1), _Step(forced, 1), _Step(choice, 1))
    groups = ((Rollout((_Step(forced, 1),), 1, (0,)), Rollout(steps, reward, (0, -1.984375, 0, -1.875))),)
    options = RLOOOptions(behavior_log_probability_tolerance=0.005)
    with pytest.raises(RLOOBehaviorAuditError) as caught:
        train_rloo(model, optimizer, groups, options=options, training_memory_budget_bytes=_LARGE_BUDGET,
                   debug_validation=True)
    error = caught.value
    assert (error.episode_index, error.position, error.choice_index) == (1, 3, 1)
    assert (error.error, error.tolerance) == (0.125, 0.005)
    assert model._batch_calls == [((1, 3),)]
    assert model.weight.item() == optimizer.step.item() == 0


class _RecordingAdam(Adam):
    def __init__(self) -> None:
        super().__init__(0.001)
        self.calls = 0

    def apply_gradients(self, gradients: dict[str, mx.array], parameters: dict[str, mx.array]) -> dict[str, mx.array]:
        self.calls += 1
        return super().apply_gradients(gradients, parameters)


@pytest.mark.parametrize("max_grad_norm", [None, 1.0])
def test_rloo_checks_accumulated_gradient_before_calling_optimizer(max_grad_norm: float | None) -> None:
    model, optimizer = _Model(), _RecordingAdam()
    choice, forced = _Space(True), _Space(False)
    steps = (_Step(choice, 1, singular=True), _Step(choice, 2))
    groups = ((Rollout(steps, 1, (-2, -2)), Rollout((_Step(forced, 1),), 0, (0,))),)
    with pytest.raises(RLOOError, match="Nonfinite RLOO gradient"):
        train_rloo(model, optimizer, groups, options=RLOOOptions(max_grad_norm=max_grad_norm),
                   training_memory_budget_bytes=_scene_budget(model, rows=32, episodes=1, longest=1))
    assert model._batch_calls == [((0,),), ((1,),)]
    assert optimizer.calls == optimizer.step.item() == model.weight.item() == 0


class _FailingAdam(Adam):
    fail = True

    def apply_gradients(self, gradients: dict[str, mx.array], parameters: dict[str, mx.array]) -> dict[str, mx.array]:
        updated = super().apply_gradients(gradients, parameters)
        if self.fail:
            raise RuntimeError("optimizer failed after building its update")
        return updated


def test_rloo_optimizer_failure_keeps_prior_slots_and_can_retry() -> None:
    model, optimizer = _Model(), _FailingAdam(0.001)
    groups = ((Rollout((_Step(_Space(True), 1),), 1, (-2,)), Rollout((_Step(_Space(False), 1),), 0, (0,))),)
    options = RLOOOptions(difference_weight=0)
    with pytest.raises(RuntimeError, match="optimizer failed"):
        train_rloo(model, optimizer, groups, options=options, training_memory_budget_bytes=_LARGE_BUDGET)
    assert model.weight.item() == optimizer.step.item() == 0
    assert "weight" not in optimizer.state

    optimizer.fail = False
    assert train_rloo(model, optimizer, groups, options=options, training_memory_budget_bytes=_LARGE_BUDGET).did_update
    assert optimizer.step.item() == 1 and model.weight.item() != 0


def test_rloo_rejects_nonfinite_adam_slots_from_a_finite_gradient() -> None:
    model, optimizer = _Model(), Adam(0.001)
    # A finite policy gradient overflows Adam's FP32 squared moment.
    groups = ((Rollout((_Step(_Space(True), 1e20),), 1, (-2,)),
               Rollout((_Step(_Space(False), 1),), 0, (0,))),)
    with pytest.raises(RLOOError, match="Nonfinite RLOO optimizer update"):
        train_rloo(model, optimizer, groups, options=RLOOOptions(difference_weight=0),
                   training_memory_budget_bytes=_LARGE_BUDGET)
    assert model.weight.item() == optimizer.step.item() == 0
    assert "weight" not in optimizer.state


@pytest.mark.parametrize("device", [mx.cpu, mx.gpu])
def test_rloo_clips_a_large_finite_gradient_without_norm_overflow(device: mx.DeviceType) -> None:
    model, optimizer = _Model(), Adam(0.001)
    groups = ((Rollout((_Step(_Space(True), 1e38),), 1, (-2,)),
               Rollout((_Step(_Space(False), 1),), 0, (0,))),)
    with mx.stream(device):
        metrics = train_rloo(model, optimizer, groups, options=RLOOOptions(difference_weight=0, max_grad_norm=0.01),
                             training_memory_budget_bytes=_LARGE_BUDGET)
    assert metrics.gradient_norm == pytest.approx(5e37)
    assert metrics.gradient_clip_scale == pytest.approx(2e-40, rel=1e-6, abs=0)
    assert optimizer.state["weight"]["m"].item() == pytest.approx(-0.001)


def test_rloo_memory_budget_keeps_one_decision_in_the_same_batch() -> None:
    model, optimizer = _Model(), Adam(0.001)
    choice = _Space(True)
    steps = (_Step(choice, 1, (1,)), _Step(choice, 2), _Step(choice, 3))
    forced = (_Step(_Space(False), 1),)
    groups = ((Rollout(steps, 1, (-2, -2, -2)), Rollout(forced, 0, (0,))),)
    budget = _scene_budget(model, rows=64, episodes=1, longest=2, auxiliary_rows=1)
    metrics = train_rloo(model, optimizer, groups, options=RLOOOptions(), training_memory_budget_bytes=budget)
    assert model._batch_calls == [((0,),), ((1, 2),)]
    assert metrics.device_batch_count == 2
    assert metrics.estimated_peak_active_bytes == budget
    assert metrics.difference_decision_count == 1
    assert metrics.policy_decision_count == 3
    assert metrics.policy_loss == pytest.approx(3)


def test_rloo_rejects_a_budget_that_cannot_fit_one_decision_before_forward() -> None:
    model, optimizer = _Model(), _RecordingAdam()
    chosen = (_Step(_Space(True), 1, (1,)),)
    forced = (_Step(_Space(False), 1),)
    groups = ((Rollout(chosen, 1, (-2,)), Rollout(forced, 0, (0,))),)
    budget = _scene_budget(model, rows=64, episodes=1, longest=0, auxiliary_rows=1)
    with pytest.raises(RLOOError, match="cannot fit episode 0"):
        train_rloo(model, optimizer, groups, options=RLOOOptions(), training_memory_budget_bytes=budget - 1)
    assert model._history_calls == model._batch_calls == []
    assert model.weight.item() == optimizer.calls == optimizer.step.item() == 0


class _HistoryModel(_Model):
    def __init__(self) -> None:
        super().__init__()
        self.history_weight = mx.array(0.0, dtype=mx.float32)

    def _project_history(self, prefixes: mx.array) -> mx.array:
        return self.history_weight * prefixes

    def _prediction(self, step: _Step, prefix: mx.array) -> mx.array:
        return self.weight * step.value + prefix


def test_rloo_reuses_bounded_histories_with_exact_gradients() -> None:
    choice, forced = _Space(True), _Space(False)
    # The first episode's pooled history is too large to share a cohort. Its two scene decisions also exceed the
    # budget together, whereas all three decisions in the second cohort fit in one batch.
    long_history = (_Step(forced, 2, history_pool_rows=230_000), _Step(choice, 1, scene_rows=96),
                    _Step(forced, 3), _Step(choice, 1, scene_rows=96))
    groups = ((
        Rollout(long_history, 1, (0, -2, 0, -2)),
        Rollout((_Step(choice, 4), _Step(forced, 1), _Step(choice, 3)), 0, (-2, 0, -2)),
    ),)
    auxiliary = ((_Step(forced, 2), _Step(choice, 2, (3,))),)
    model, optimizer, baseline_optimizer = _HistoryModel(), Adam(0.001), Adam(0.001)

    def direct_objective(weight: mx.array, history_weight: mx.array) -> mx.array:
        first_log_sum = 2 * weight + (2 + 6) * history_weight - 4
        second_log_sum = 7 * weight + (0 + 5) * history_weight - 4
        successor = 2 * weight + 2 * history_weight
        return (second_log_sum - first_log_sum) / 2 + 0.5 * (successor - 3) ** 2

    params = {"weight": model.weight, "history_weight": model.history_weight}
    expected_loss, (scene_gradient, history_gradient) = mx.value_and_grad(direct_objective, argnums=(0, 1))(
        params["weight"], params["history_weight"],
    )
    expected_params = baseline_optimizer.apply_gradients({"weight": scene_gradient, "history_weight": history_gradient},
                                                         params)

    budget = _scene_budget(model, rows=96, episodes=2, longest=2, auxiliary_rows=1)
    result = train_rloo(model, optimizer, groups, auxiliary=auxiliary, options=RLOOOptions(),
                        training_memory_budget_bytes=budget)
    assert result.history_adjoint_cohort_count == 2
    assert model._history_calls == [(3,), (3,), (2, 1), (2, 1)]
    assert model._batch_calls == [((1,),), ((3,),), ((0, 2), (1,))]
    assert result.multi_episode_batch_count == 1
    assert result.loss == pytest.approx(expected_loss.item())
    assert result.max_behavior_log_probability_error is None
    assert result.gradient_norm is result.gradient_clip_scale is None
    for name in ("weight", "history_weight"):
        moment = optimizer.state[name]["m"].item()
        assert moment != 0 and moment == pytest.approx(baseline_optimizer.state[name]["m"].item())
        assert model[name].item() == pytest.approx(expected_params[name].item())
    assert optimizer.step.item() == baseline_optimizer.step.item() == 1


def test_rloo_aborts_history_replay_when_a_late_batch_fails_audit() -> None:
    model, optimizer = _HistoryModel(), Adam(0.001)
    choice, forced = _Space(True), _Space(False)
    steps = (_Step(choice, 1), _Step(choice, 3))
    groups = ((Rollout(steps, 1, (-2, -1.5)), Rollout((_Step(forced, 2),), 0, (0,))),)
    with pytest.raises(RLOOError, match="Recorded behavior log probability"):
        train_rloo(model, optimizer, groups, options=RLOOOptions(),
                   training_memory_budget_bytes=_scene_budget(model, rows=32, episodes=1, longest=1),
                   debug_validation=True)
    assert model._batch_calls == [((0,),), ((1,),)]
    assert model._history_calls == [(1,)]
    assert model.weight.item() == model.history_weight.item() == optimizer.step.item() == 0


def test_rloo_debug_validates_logs_and_only_reports_executed_audits() -> None:
    model, optimizer = _Model(), Adam(0.001)
    choice = (_Step(_Space(True), 1),)
    forced = Rollout((_Step(_Space(False), 1),), 0, (0,))
    options = RLOOOptions(difference_weight=0, behavior_log_probability_tolerance=0.005)
    with pytest.raises(RLOOError, match="requires settled steps and their behavior log probabilities"):
        train_rloo(model, optimizer, ((Rollout(choice, 1, (float("nan"),)), forced),), options=options,
                   training_memory_budget_bytes=_LARGE_BUDGET, debug_validation=True)
    groups = ((Rollout(choice, 1, (-2 + 0.002,)), forced),)
    audited = train_rloo(model, optimizer, groups, options=options, training_memory_budget_bytes=_LARGE_BUDGET,
                         debug_validation=True)
    assert audited.max_behavior_log_probability_error == pytest.approx(0.002, abs=1e-7)
    unaudited = train_rloo(model, optimizer, groups, options=options, training_memory_budget_bytes=_LARGE_BUDGET)
    assert unaudited.max_behavior_log_probability_error is None


def test_rloo_profile_keeps_memory_peak_observed_between_training_packets(monkeypatch: pytest.MonkeyPatch) -> None:
    peak = 120

    def reset() -> None:
        nonlocal peak
        peak = 10

    monkeypatch.setattr(mx, "get_peak_memory", lambda: peak)
    monkeypatch.setattr(mx, "reset_peak_memory", reset)
    profile = RLOODeviceProfile()
    profile.start()
    assert peak == 10 and profile.peak_active_bytes == 120
    profile.start()
    assert profile.peak_active_bytes == 120


def test_rloo_profiles_synchronized_update_separately_from_scalar_metrics() -> None:
    model, optimizer = _HistoryModel(), Adam(0.001)
    choice, forced = _Space(True), _Space(False)
    steps = (_Step(forced, 2), _Step(choice, 3))
    groups = ((Rollout(steps, 1, (0, -2)), Rollout((_Step(forced, 2),), 0, (0,))),)
    result = train_rloo(model, optimizer, groups, options=RLOOOptions(), training_memory_budget_bytes=_LARGE_BUDGET,
                        profile_device_memory=True)
    profile = result.device_profile
    assert profile is not None
    assert "device_profile" not in result.to_json()
    assert result.gradient_norm == pytest.approx(3.25**0.5)
    assert result.to_json()["gradientClipScale"] == 1.0
    phases = ["history_forward", "gradient_batch", "history_backward", "gradient_validation", "optimizer"]
    assert [entry["phase"] for entry in profile.intervals] == phases
    assert set(profile.phases) == {"batch_planning"} | {
        f"{phase}_{stage}" for phase in phases for stage in ("graph", "evaluation")
    }
    assert all(seconds >= 0 for seconds in profile.phases.values())
    for entry in profile.intervals:
        peak, active = entry["peak_active_bytes"], entry["evaluated_active_bytes"]
        assert type(peak) is int and type(active) is int and 0 <= active <= peak <= profile.peak_active_bytes
    assert result.did_update and optimizer.step.item() == 1


def test_muon_routes_hidden_linears_and_recurrent_matrices_only() -> None:
    model = nn.Module()
    model.backbone = nn.Module()
    model.backbone.layers = nn.Module()
    model.backbone.layers.blocks = [nn.Module()]
    model.backbone.layers.blocks[0].projection = nn.Linear(4, 4)
    model.history = nn.Module()
    model.history.mingru = nn.Module()
    model.history.mingru.layers = [nn.Linear(4, 8)]
    model.history.pool_in = nn.Linear(4, 4)
    model.critic = nn.Module()
    model.critic.transformer = nn.Sequential(nn.Linear(4, 4), nn.RMSNorm(4))
    model.critic.readout_hidden = nn.Linear(4, 8)
    model.critic.readout = nn.Linear(8, 1)
    model.critic.upgrade_projection = nn.Linear(1, 4)
    model.critic.embedding = nn.Embedding(3, 4)
    model.critic.query = mx.ones((2, 4))

    expected = frozenset({
        "backbone.layers.blocks.0.projection.weight", "history.mingru.layers.0.weight", "history.pool_in.weight",
        "critic.transformer.layers.0.weight", "critic.readout_hidden.weight",
    })
    assert muon_parameter_names(model) == expected
    optimizer = make_optimizer(model, {"kind": MOONLIGHT_MUON_KIND, "learningRate": 0.01})
    assert isinstance(optimizer, MultiOptimizer)
    assert isinstance(optimizer.optimizers[0], MoonlightMuon)
    assert isinstance(optimizer.optimizers[1], AdamW)
    parameters = model.trainable_parameters()
    updated = optimizer.apply_gradients(tree_map(mx.ones_like, parameters), parameters)
    mx.eval(updated, optimizer.state)
    muon, adamw = optimizer.state["states"]
    assert {path.removesuffix(".v") for path, _ in tree_flatten(muon) if path.endswith(".v")} == expected
    assert {path.removesuffix(".m") for path, _ in tree_flatten(adamw) if path.endswith(".m")} == (
        {path for path, _ in tree_flatten(parameters)} - expected
    )
    assert muon["step"].item() == adamw["step"].item() == 1
