from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from math import exp, inf, log, nextafter
from statistics import pvariance
from typing import Any, Literal

import pytest
import torch
from torch import nn
from torch.optim import Adam

from autospire.critic_inputs import CriticInputs
from autospire.json_types import JSONObject
from autospire.torch_model.critic import hl_gauss_cross_entropy, hl_gauss_expected_value
from autospire.training.batch_planning import BatchCandidate
from autospire.training.batching import RecipeDecisionWork, RecipeTrainingMemory
from autospire.training.critic_credit import CriticCreditStep, critic_credit_and_targets
from autospire.training.rloo import (
    RLOOBehaviorAuditError,
    RLOOError,
    RLOOOptions,
    Rollout,
    TrainingLossRequest,
    _ModelLosses,
    _plan_recipe_update,
    _prepare,
    group_advantages,
    train_rloo,
)
from autospire.training.rloo_math import TrainingBatchLosses

_LARGE_BUDGET = 128 << 20


def _adam_step(optimizer: Adam, param: nn.Parameter) -> int:
    state = optimizer.state.get(param)
    return int(state["step"].item()) if state and "step" in state else 0


def _adam_moment(optimizer: Adam, param: nn.Parameter) -> float:
    return float(optimizer.state[param]["exp_avg"].item())


@dataclass(frozen=True)
class _Step:
    has_choice: bool
    value: float
    targets: tuple[float, ...] = ()
    singular: bool = False
    scene_rows: int = 32
    history_pool_rows: int = 1
    root_score_bytes: int = 0


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self._history_calls = 0
        self._batch_calls = 0

    def training_history_readouts(self, episodes: Sequence[tuple[Sequence[_Step], int]]) -> list[torch.Tensor]:
        self._history_calls += 1
        device = self.weight.device
        return [self._project_history(torch.tensor([
            sum(step.value for step in steps[:position]) for position in range(last + 1)
        ], dtype=torch.float32, device=device)).reshape(last + 1, 1, 1) for steps, last in episodes]

    def _project_history(self, prefixes: torch.Tensor) -> torch.Tensor:
        return prefixes

    def _prediction(self, step: _Step, prefix: torch.Tensor) -> torch.Tensor:
        weight = torch.sqrt(self.weight) if step.singular else self.weight
        return weight * (step.value + prefix)

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[_Step]], *, readout_rows: Sequence[torch.Tensor],
    ) -> _ModelLosses:
        self._batch_calls += 1
        device = self.weight.device
        policy, difference, entropies = [], [], []
        for (steps, positions, choices, include_difference), block_readouts in zip(requests, readout_rows, strict=True):
            assert len(block_readouts) == len(positions)
            for position, choice, prefix in zip(positions, choices, block_readouts, strict=True):
                step = steps[position]
                prediction = self._prediction(step, prefix.reshape(()))
                if choice:
                    policy.append(prediction - 2)
                    entropies.append(0.5 + 0.1 * prediction)
                if include_difference and step.targets:
                    difference.append((prediction - step.targets[0]) ** 2)
        empty = torch.empty(0, device=device)
        return TrainingBatchLosses(
            torch.stack(policy) if policy else empty, torch.stack(difference) if difference else empty,
            torch.stack(entropies) if entropies else empty,
        )

    def training_memory_work(
        self, steps: Sequence[_Step], *, include_policy: Sequence[bool], include_difference: Sequence[bool],
    ) -> tuple[RecipeDecisionWork, ...]:
        return tuple(RecipeDecisionWork(1, step.history_pool_rows, step.scene_rows * (int(policy) + int(difference)),
                                        0, int(difference), root_score_bytes=step.root_score_bytes if policy else 0)
                     for step, policy, difference in zip(steps, include_policy, include_difference, strict=True))

    def training_memory(self, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory:
        # Background allocations do not change the test's planned batch boundaries.
        return RecipeTrainingMemory(
            active_bytes=0, gradient_bytes=gradient_bytes, width=1, heads=1, scene_layers=1, scene_hidden=1,
            scene_compute_bytes=4, history_slots=1, history_layers=1, history_pool_pads_keys=True,
        )


def _scene_budget(model: _Model, *, rows: int, episodes: int, longest: int, auxiliary_rows: int = 0) -> int:
    del auxiliary_rows
    gradient_bytes = 4 * sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    memory = model.training_memory(0, gradient_bytes)
    resident_bytes = memory.history_resident_bytes(episodes, longest)
    planned = memory.plan_scenes((RecipeDecisionWork(0, 0, rows, 0, 0),), resident_bytes=resident_bytes, budget_bytes=1 << 60)
    assert planned is not None
    return planned[0].peak_bytes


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
    def __init__(self, *, bins: int = 5) -> None:
        super().__init__()
        self.bins = bins
        self.value_weight = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))
        self._critic_decisions = 0

    def training_critic_values(
        self, requests: Sequence[TrainingLossRequest[_Step]], *, readout_rows: Sequence[torch.Tensor],
        critic_inputs: Sequence[CriticInputs],
    ) -> torch.Tensor:
        self._critic_decisions += len(critic_inputs)
        return self._value_logits(requests, readout_rows)

    def _value_logits(
        self, requests: Sequence[TrainingLossRequest[_Step]], readout_rows: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        device = self.value_weight.device
        features = torch.tensor(
            [steps[i].value for steps, rows, _, _ in requests for i in rows], dtype=torch.float32, device=device,
        )
        slopes = torch.linspace(-1.0, 1.0, self.bins, dtype=torch.float32, device=device)
        return (self.value_weight * features)[:, None] * slopes[None, :]


class _CriticWithSharedHistory(_CriticModel):
    def __init__(self, *, bins: int = 5) -> None:
        super().__init__(bins=bins)
        self.history_weight = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def _project_history(self, prefixes: torch.Tensor) -> torch.Tensor:
        return self.history_weight * prefixes

    def _value_logits(
        self, requests: Sequence[TrainingLossRequest[_Step]], readout_rows: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        device = self.value_weight.device
        base = super()._value_logits(requests, readout_rows)
        shared = self.weight * torch.tensor(
            [steps[i].value for steps, rows, _, _ in requests for i in rows], dtype=torch.float32, device=device,
        )
        slopes = torch.linspace(-1.0, 1.0, self.bins, dtype=torch.float32, device=device)
        return base + (shared + torch.cat(list(readout_rows)).reshape(-1))[:, None] * slopes[None, :]


@pytest.mark.parametrize("balanced", [False, True])
def test_rloo_critic_uses_hl_gauss_td_lambda_and_unbiased_gae(balanced: bool) -> None:
    steps = (_Step(True, 1), _Step(True, 2))
    credit = (CriticCreditStep(0.25, True, 1), CriticCreditStep(0.40, True, 1))
    episode = Rollout(
        steps, 1.0, (-2.0, -2.0),
        critic_inputs=tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(2)),
        critic_credit=credit,
    )
    model = _CriticModel(bins=5)
    optimizer = Adam(model.parameters(), lr=0.001)
    with torch.no_grad():
        init_logits = model._value_logits([(steps, (0, 1), (True, True), False)], ())
        init_values = hl_gauss_expected_value(init_logits).tolist()
    plan = critic_credit_and_targets(
        credit, init_values, score=1.0, group_advantage=0.0, combat_lambda=0.0,
        between_combat_lambda=0.9, credit_weight=1.0,
    )
    expected_ce = hl_gauss_cross_entropy(init_logits, torch.tensor(plan.value_targets, dtype=torch.float32)).tolist()
    expected_value_loss = sum(expected_ce) / 2
    expected_policy_loss = 2.0 * sum(plan.advantages)  # -sum((-2.0) * adv) * 0.5 * 2 episodes

    metrics = train_rloo(
        model, optimizer, ((episode, episode),), training_memory_budget_bytes=_LARGE_BUDGET, debug_validation=True,
        options=RLOOOptions(
            difference_weight=0, critic_value_weight=0.5, critic_credit_weight=1.0, combat_lambda=0.0,
            policy_reduction="episodeSum",
            critic_value_reduction="balancedByPhase" if balanced else "perDecision",
        ),
    )
    # The target logits also drive the backward pass.
    assert model._critic_decisions == 4
    mc_targets = (0.75, 0.60)
    mc_residuals = tuple(v - t for v, t in zip(init_values, mc_targets, strict=True))
    assert metrics.tied_group_count == 1 and metrics.policy_objective_decision_count == metrics.critic_decisions == 4
    assert metrics.policy_loss == pytest.approx(expected_policy_loss, abs=1e-5)
    assert metrics.critic_value_loss == pytest.approx(expected_value_loss, abs=1e-5)
    assert metrics.critic_explained_variance == pytest.approx(
        1 - pvariance(mc_residuals) / pvariance(mc_targets), abs=1e-5,
    )
    assert metrics.critic_combat_value_loss == pytest.approx(expected_value_loss, abs=1e-5)
    assert metrics.critic_combat_explained_variance == metrics.critic_explained_variance
    assert metrics.critic_combat_decisions == 4 and metrics.critic_between_combat_decisions == 0
    assert metrics.critic_between_combat_value_loss is None
    assert metrics.critic_between_combat_explained_variance is None
    assert metrics.loss == pytest.approx(expected_policy_loss + 0.5 * expected_value_loss, abs=1e-5)
    assert _adam_moment(optimizer, model.value_weight) != 0.0


def test_rloo_critic_value_gradient_reaches_shared_parameters_and_causal_history() -> None:
    steps = (_Step(True, 1, scene_rows=4096), _Step(True, 2, scene_rows=4096))
    episode = Rollout(
        steps, 0.10, (-2.0, -2.0),
        critic_inputs=tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(2)),
        critic_credit=(CriticCreditStep(0.0, True, 1), CriticCreditStep(0.03, True, 1)),
    )
    model = _CriticWithSharedHistory()
    optimizer = Adam(model.parameters(), lr=0.001)
    # Exercise two actor batches regardless of the dispatch cost used by the planner.
    budget = _scene_budget(model, rows=8192, episodes=2, longest=1)
    metrics = train_rloo(
        model, optimizer, ((episode, episode),), training_memory_budget_bytes=budget,
        options=RLOOOptions(difference_weight=0, critic_value_weight=0.5, critic_credit_weight=1, combat_lambda=0),
    )
    assert metrics.device_batch_count == 2 and metrics.critic_device_batch_count == 1
    assert model._critic_decisions == 4
    assert _adam_moment(optimizer, model.weight) != 0.0
    assert _adam_moment(optimizer, model.history_weight) != 0.0
    assert _adam_moment(optimizer, model.value_weight) != 0.0


def test_rloo_critic_warmup_trains_hl_gauss_without_policy_credit() -> None:
    episode = Rollout(
        (_Step(True, 1),), 0.3, (-2.0,),
        critic_inputs=(CriticInputs("only", None, None, None, None, None),),
        critic_credit=(CriticCreditStep(0.1, True, 1),),
    )
    model = _CriticModel(bins=5)
    optimizer = Adam(model.parameters(), lr=0.001)
    with torch.no_grad():
        init_logits = model._value_logits([(episode.steps, (0,), (True,), False)], ())
    expected_ce = hl_gauss_cross_entropy(init_logits, torch.tensor([0.2], dtype=torch.float32)).item()

    metrics = train_rloo(
        model, optimizer, ((episode, episode),), training_memory_budget_bytes=_LARGE_BUDGET,
        options=RLOOOptions(
            difference_weight=0, critic_value_weight=0.5, critic_credit_weight=1, critic_warmup_rounds=1,
        ).for_round(1),
    )
    assert metrics.device_batch_count == 0 and metrics.critic_device_batch_count == 1
    assert metrics.policy_objective_decision_count == 0 and metrics.critic_decisions == 2
    assert metrics.critic_value_loss == pytest.approx(expected_ce, abs=1e-5)
    assert metrics.loss == pytest.approx(0.5 * expected_ce, abs=1e-5)
    assert _adam_moment(optimizer, model.value_weight) != 0.0


def test_rloo_only_batches_selected_actor_steps_and_keeps_all_critic_steps() -> None:
    steps = (_Step(False, 1), _Step(True, 2), _Step(False, 3))
    credit = (CriticCreditStep(0.0, True, 1), CriticCreditStep(0.0, True, 1), CriticCreditStep(0.0, True, 1))
    episode = Rollout(
        steps, 1.0, (0.0, -2.0, 0.0),
        critic_inputs=tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(3)),
        critic_credit=credit,
    )
    model = _CriticModel(bins=5)
    optimizer = Adam(model.parameters(), lr=0.001)
    metrics = train_rloo(
        model, optimizer, ((episode, episode),), training_memory_budget_bytes=_LARGE_BUDGET,
        debug_validation=True,
        options=RLOOOptions(difference_weight=0, critic_value_weight=0.5, critic_credit_weight=1, combat_lambda=0),
    )
    assert metrics.device_batch_count == 1
    assert metrics.critic_device_batch_count == 1
    assert metrics.policy_objective_decision_count == 2
    assert metrics.critic_decisions == 6
    assert model._critic_decisions == 6
    assert _adam_step(optimizer, model.weight) == 1


@pytest.mark.parametrize("post_combat_feature", [2.0, 6.0])
def test_rloo_combat_credit_bootstraps_from_a_forced_post_combat_decision(post_combat_feature: float) -> None:
    steps = (_Step(True, 1), _Step(False, post_combat_feature))
    credit = (CriticCreditStep(0.1, True, 1), CriticCreditStep(0.3, False, 1))
    episode = Rollout(
        steps, 0.6, (-2.0, 0.0),
        critic_inputs=(
            CriticInputs("battle", None, None, None, None, None),
            CriticInputs("reward", None, None, None, None, None),
        ),
        critic_credit=credit,
    )
    model = _CriticModel(bins=5)
    optimizer = Adam(model.parameters(), lr=0.001)
    with torch.no_grad():
        init_vals = hl_gauss_expected_value(model._value_logits([(steps, (0, 1), (True, False), False)], ())).tolist()
    combat_credit = (0.3 - 0.1) + init_vals[1] - init_vals[0]
    metrics = train_rloo(
        model, optimizer, ((episode, episode),), training_memory_budget_bytes=_LARGE_BUDGET,
        options=RLOOOptions(
            difference_weight=0, critic_value_weight=0.5, critic_credit_weight=1, combat_lambda=0,
            policy_reduction="episodeSum",
        ),
    )
    assert metrics.tied_group_count == 1 and metrics.policy_objective_decision_count == 2
    assert metrics.policy_loss == pytest.approx(2.0 * combat_credit, abs=1e-5)
    assert _adam_moment(optimizer, model.weight) == pytest.approx(-0.1 * combat_credit, abs=1e-5)


@pytest.mark.parametrize("balanced", [False, True])
def test_rloo_critic_weights_and_measures_mixed_phases(balanced: bool) -> None:
    steps = tuple(_Step(True, value) for value in (1, 2, 3))
    credit = (CriticCreditStep(0.0, False), CriticCreditStep(0.25, True, 1), CriticCreditStep(0.50, True, 1))
    episode = Rollout(
        steps, 1.0, (-2.0,) * 3,
        critic_inputs=tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(3)),
        critic_credit=credit,
    )
    model = _CriticModel(bins=5)
    optimizer = Adam(model.parameters(), lr=0.001)
    with torch.no_grad():
        init_logits = model._value_logits([(steps, (0, 1, 2), (True, True, True), False)], ())
        init_vals = hl_gauss_expected_value(init_logits).tolist()
    plan = critic_credit_and_targets(
        credit, init_vals, score=1.0, group_advantage=0.0, combat_lambda=0.0,
        between_combat_lambda=0.9, credit_weight=0.0, combat_credit_weight=1.0, between_combat_credit_weight=0.0,
    )
    ce = hl_gauss_cross_entropy(init_logits, torch.tensor(plan.value_targets, dtype=torch.float32)).tolist()
    between_loss = ce[0]
    combat_loss = (ce[1] + ce[2]) / 2
    combat_weight = 0.5 if balanced else 2 / 3
    expected_value_loss = combat_weight * combat_loss + (1 - combat_weight) * between_loss
    expected_policy_loss = 2.0 * (plan.advantages[1] + plan.advantages[2])

    metrics = train_rloo(
        model, optimizer, ((episode, episode),), training_memory_budget_bytes=_LARGE_BUDGET,
        options=RLOOOptions(
            difference_weight=0, critic_value_weight=0.5, combat_credit_weight=1, between_combat_credit_weight=0,
            combat_lambda=0, policy_reduction="episodeSum",
            critic_value_reduction="balancedByPhase" if balanced else "perDecision",
        ),
    )
    mc_targets = (1.0, 0.75, 0.50)
    mc_residuals = tuple(v - t for v, t in zip(init_vals, mc_targets, strict=True))
    assert metrics.policy_loss == pytest.approx(expected_policy_loss, abs=1e-5)
    assert metrics.policy_objective_decision_count == metrics.critic_combat_decisions == 4
    assert metrics.critic_decisions == 6 and metrics.critic_between_combat_decisions == 2
    assert metrics.critic_combat_value_loss == pytest.approx(combat_loss, abs=1e-5)
    assert metrics.critic_between_combat_value_loss == pytest.approx(between_loss, abs=1e-5)
    assert metrics.critic_explained_variance == pytest.approx(
        1 - pvariance(mc_residuals) / pvariance(mc_targets), abs=1e-5,
    )
    assert metrics.critic_combat_explained_variance == pytest.approx(
        1 - pvariance(mc_residuals[1:]) / pvariance(mc_targets[1:]), abs=1e-5,
    )
    assert metrics.critic_between_combat_explained_variance is None
    assert metrics.critic_value_loss == pytest.approx(expected_value_loss, abs=1e-5)
    assert metrics.loss == pytest.approx(expected_policy_loss + 0.5 * expected_value_loss, abs=1e-5)


def test_critic_predictions_preserve_episode_order_across_device_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    def episode(values: tuple[float, ...], score: float) -> Rollout[_Step]:
        return Rollout(
            tuple(_Step(True, x) for x in values), score, (-2.0,) * len(values),
            critic_inputs=tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(len(values))),
            critic_credit=tuple(CriticCreditStep(i * 0.1, True, 1) for i in range(len(values))),
        )

    groups = ((episode((1, 2, 4), 1.0), episode((7, 8), 0.6)),)

    def update() -> tuple[int, tuple[float, ...]]:
        model = _CriticModel()
        optimizer = Adam(model.parameters(), lr=0.001)
        metrics = train_rloo(
            model, optimizer, groups, training_memory_budget_bytes=_LARGE_BUDGET,
            options=RLOOOptions(difference_weight=0, critic_value_weight=0.5, critic_credit_weight=1.0),
        )
        assert model._critic_decisions == (5 if metrics.critic_device_batch_count == 1 else 10)
        return metrics.critic_device_batch_count, (
            metrics.loss, metrics.policy_loss, _adam_moment(optimizer, model.value_weight), _adam_moment(optimizer, model.weight),
        )

    count, reference = update()
    assert count == 1
    monkeypatch.setattr(RecipeTrainingMemory, "plan_critic", lambda *args, **kwargs: (
        BatchCandidate(1, 1, 1), BatchCandidate(4, 1, 1), BatchCandidate(5, 1, 1),
    ))
    count, split = update()
    assert count == 3
    assert split == pytest.approx(reference, abs=1e-6)


def test_rloo_configures_phase_credit_and_disables_only_credit_during_warmup() -> None:
    options = RLOOOptions.from_config({
        "differenceWeight": 0.25, "behaviorLogProbabilityTolerance": 1e-4,
        "criticCreditWeight": 0.8, "combatCreditWeight": 0, "criticWarmupRounds": 2,
        "maxGradNorm": 3,
    })
    assert options.combat_credit_weight == 0 and options.between_combat_credit_weight is None
    assert options.critic_credit_weight == 0.8
    assert options.policy_reduction == "balancedByPhase"
    assert options.critic_value_reduction == "balancedByPhase"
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
    {"criticWarmupRounds": -1}, {"maxGradNorm": 0}, {"maxPolicyLag": 1}, {"updateEpochs": 2},
])
def test_rloo_rejects_invalid_phase_and_clipping_configuration(field: JSONObject) -> None:
    with pytest.raises(ValueError):
        RLOOOptions.from_config({
            "differenceWeight": 0.25, "behaviorLogProbabilityTolerance": 1e-4, **field,
        })


@pytest.mark.parametrize("split", [False, True])
def test_rloo_clips_accumulated_gradient_once_per_update(split: bool) -> None:
    model = _HistoryModel()
    optimizer = Adam(model.parameters(), lr=0.001)
    forced, choice = False, True
    groups = ((
        Rollout((_Step(forced, 8), _Step(choice, 7)), 1.0, (0, -2.0)),
        Rollout((_Step(forced, 0), _Step(choice, 1)), 0.0, (0, -2.0)),
    ),)
    budget = _scene_budget(model, rows=32, episodes=1, longest=1) if split else _LARGE_BUDGET
    metrics = train_rloo(
        model, optimizer, groups, training_memory_budget_bytes=budget,
        options=RLOOOptions(max_grad_norm=0.25, policy_reduction="episodeSum"),
    )
    assert metrics.device_batch_count == (2 if split else 1)
    assert metrics.gradient_norm == pytest.approx(5.0)
    assert metrics.gradient_clip_scale == pytest.approx(0.05)
    assert _adam_moment(optimizer, model.weight) == pytest.approx(-0.015)
    assert _adam_moment(optimizer, model.history_weight) == pytest.approx(-0.020)


def test_rloo_sums_episode_log_probabilities_and_uses_original_group_slots() -> None:
    choice, forced = True, False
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
    split_optimizer = Adam(split_model.parameters(), lr=0.001)
    full_optimizer = Adam(full_model.parameters(), lr=0.001)

    split_budget = _scene_budget(split_model, rows=64, episodes=5, longest=2, auxiliary_rows=2)
    episode_sum = RLOOOptions(policy_reduction="episodeSum")
    split = train_rloo(split_model, split_optimizer, groups, auxiliary=auxiliary,
                       options=episode_sum, training_memory_budget_bytes=split_budget)
    full = train_rloo(full_model, full_optimizer, groups, auxiliary=auxiliary,
                      options=episode_sum, training_memory_budget_bytes=_LARGE_BUDGET)
    # Group 1 uses advantages (0.5, -2.5, 2), logp sums (-4, -2, 0), and derivatives (7, 1, 0).
    # Its loss and gradient are -1 and -1/3. Group 2 contributes +3 and -3.
    # The tied and forced-only groups contribute zero, and all four groups count in the mean.
    expected_policy = 1 / 2
    expected_gradient = -5 / 6
    assert split.policy_loss == pytest.approx(expected_policy)
    assert split.difference_loss == pytest.approx(7.5)
    assert split.loss == pytest.approx(expected_policy + 7.5)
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
    assert _adam_step(split_optimizer, split_model.weight) == _adam_step(full_optimizer, full_model.weight) == 1
    assert _adam_moment(split_optimizer, split_model.weight) == pytest.approx(0.1 * (expected_gradient - 13))
    assert _adam_moment(split_optimizer, split_model.weight) == pytest.approx(_adam_moment(full_optimizer, full_model.weight))


def test_lagged_rloo_requires_ppo_clip_epsilon() -> None:
    model = _Model()
    optimizer = Adam(model.parameters(), lr=0.001)
    choice = True
    groups = ((
        Rollout((_Step(choice, 2),), 1, (-2 - log(4),)),
        Rollout((_Step(choice, 1),), 0, (-2 + log(2),)),
    ),)

    with pytest.raises(RLOOError, match="ppoClipEpsilon"):
        train_rloo(
            model, optimizer, groups, options=RLOOOptions(difference_weight=0),
            training_memory_budget_bytes=_LARGE_BUDGET, group_lags=(1,),
        )

    metrics = train_rloo(
        model, optimizer, groups, options=RLOOOptions(difference_weight=0, ppo_clip_epsilon=0.2, policy_objective="ppo"),
        training_memory_budget_bytes=_LARGE_BUDGET, group_lags=(1,), debug_validation=True,
    )
    assert metrics.max_behavior_log_probability_error is None
    assert metrics.ppo_clip_fraction == pytest.approx(1.0)
    assert metrics.approx_kl is not None and metrics.approx_kl > 0.0


def test_rloo_forced_episode_reward_contributes_to_advantage_and_ties_skip_update() -> None:
    model = _Model()
    optimizer = Adam(model.parameters(), lr=0.001)
    choice = Rollout((_Step(True, 1),), 0, (-2,))
    tie = Rollout((_Step(False, 1),), 0, (0,))
    win = Rollout(tie.steps, 1, (0,))
    options = RLOOOptions(difference_weight=0, policy_reduction="episodeSum")
    tied = train_rloo(model, optimizer, ((choice, tie),), options=options, training_memory_budget_bytes=_LARGE_BUDGET)
    assert tied.tied_group_count == tied.policy_decision_count == 1
    assert tied.policy_objective_decision_count == 0
    assert not tied.did_update and _adam_step(optimizer, model.weight) == 0
    assert tied.device_batch_count == 0
    assert model._history_calls == model._batch_calls == 0

    updated = train_rloo(model, optimizer, ((choice, win),), options=options, training_memory_budget_bytes=_LARGE_BUDGET)
    assert updated.policy_loss == -1
    assert updated.did_update and _adam_step(optimizer, model.weight) == 1


def test_rloo_tied_group_only_scores_successor_targets_in_normal_training() -> None:
    class SuccessorOnlyModel(_Model):
        def training_batch_losses(
            self, requests: Sequence[TrainingLossRequest[_Step]], *, readout_rows: Sequence[torch.Tensor],
        ) -> _ModelLosses:
            assert all(include_difference and not any(choices) for _, _, choices, include_difference in requests)
            return super().training_batch_losses(requests, readout_rows=readout_rows)

    model = SuccessorOnlyModel()
    optimizer = Adam(model.parameters(), lr=0.001)
    choice = True
    observed = Rollout((_Step(choice, 2, (3,)),), 1, (-2,))
    masked = Rollout((_Step(choice, 1),), 1, (-2,))
    metrics = train_rloo(model, optimizer, ((observed, masked),), options=RLOOOptions(),
                         training_memory_budget_bytes=_LARGE_BUDGET)

    assert metrics.tied_group_count == 1 and metrics.policy_decision_count == 2
    assert metrics.policy_objective_decision_count == metrics.policy_loss == 0
    assert metrics.difference_decision_count == metrics.difference_only_decision_count == 1
    assert metrics.difference_loss == 9
    assert metrics.did_update and _adam_step(optimizer, model.weight) == 1 and model.weight.item() > 0


@pytest.mark.parametrize(("bad_log", "singular", "message"), [
    (-1.5, False, "Recorded behavior log probability"),
    (-2, True, "Nonfinite RLOO gradient"),
])
def test_rloo_rejects_later_bad_batch_before_any_publication(bad_log: float, singular: bool, message: str) -> None:
    model = _Model()
    optimizer = Adam(model.parameters(), lr=0.001)
    choice, forced = True, False
    steps = (_Step(choice, 1), _Step(choice, 2, singular=singular))
    groups = ((Rollout(steps, 1, (-2, bad_log)), Rollout((_Step(forced, 1),), 0, (0,))),)
    with pytest.raises(RLOOError, match=message):
        train_rloo(model, optimizer, groups, options=RLOOOptions(),
                   training_memory_budget_bytes=_scene_budget(model, rows=32, episodes=1, longest=1),
                   debug_validation=not singular)
    assert model._batch_calls >= 2
    assert model.weight.item() == _adam_step(optimizer, model.weight) == 0
    assert model.weight not in optimizer.state


@pytest.mark.parametrize("reward", [1, 2])
def test_rloo_audit_points_to_original_episode_and_choice_in_one_forward(reward: float) -> None:
    model = _Model()
    optimizer = Adam(model.parameters(), lr=0.001)
    choice, forced = True, False
    steps = (_Step(forced, 1), _Step(choice, 1), _Step(forced, 1), _Step(choice, 1))
    groups = ((Rollout((_Step(forced, 1),), 1, (0,)), Rollout(steps, reward, (0, -1.984375, 0, -1.875))),)
    options = RLOOOptions(behavior_log_probability_tolerance=0.005)
    with pytest.raises(RLOOBehaviorAuditError) as caught:
        train_rloo(model, optimizer, groups, options=options, training_memory_budget_bytes=_LARGE_BUDGET,
                   debug_validation=True)
    error = caught.value
    assert (error.episode_index, error.position, error.choice_index) == (1, 3, 1)
    assert (error.error, error.tolerance) == (0.125, 0.005)
    assert model._batch_calls == 1
    assert model.weight.item() == _adam_step(optimizer, model.weight) == 0


def test_audit_uses_first_failing_block_and_earliest_tied_maximum() -> None:
    model = _Model()
    steps = (_Step(True, 1), _Step(False, 1), _Step(True, 1), _Step(True, 1))
    first = Rollout(steps, 1, (-1.99, 0, -1.875, -1.875))
    later = Rollout(steps, 0, (-1, 0, -2, -2))
    with pytest.raises(RLOOBehaviorAuditError) as caught:
        train_rloo(model, Adam(model.parameters()), ((first, later),), options=RLOOOptions(),
                   training_memory_budget_bytes=_LARGE_BUDGET, debug_validation=True)
    assert model._batch_calls == 1
    error = caught.value
    assert (error.episode_index, error.position, error.choice_index, error.error) == (0, 2, 1, 0.125)


@pytest.mark.parametrize(("reduction", "scale"), [("episodeSum", 0.25), ("balancedByPhase", 1 / 3)])
def test_mixed_batch_ppo_gradient_and_statistics_exclude_audit_only_choices(
    reduction: Literal["episodeSum", "balancedByPhase"], scale: float,
) -> None:
    model = _Model()
    optimizer = Adam(model.parameters())
    hi = Rollout((_Step(True, 2, (1,)), _Step(False, 1), _Step(True, 2)), 1, (-2.5, 0, -2))
    lo = Rollout((_Step(True, 3, (2,)),), 0, (-2.1,))
    tied = Rollout((_Step(True, 4),), 1, (-2.625,))
    metrics = train_rloo(
        model, optimizer, ((hi, lo), (tied, tied)), training_memory_budget_bytes=_LARGE_BUDGET,
        options=RLOOOptions(policy_reduction=reduction, ppo_clip_epsilon=0.2, policy_objective="ppo",
                            difference_weight=0.25, behavior_log_probability_tolerance=0.7),
        debug_validation=True,
    )
    assert model._batch_calls == 1
    # Only the first positive advantage is clipped. The remaining policy slopes are 5 and 3.
    expected_policy = (-1.2 - 1 + exp(0.1)) * scale
    expected_gradient = (-5 + 3 * exp(0.1)) * scale - 0.25 * (2 * 1 + 3 * 2)
    assert metrics.policy_loss == pytest.approx(expected_policy)
    assert metrics.difference_loss == pytest.approx(2.5)
    assert metrics.loss == pytest.approx(expected_policy + 0.25 * 2.5)
    assert _adam_moment(optimizer, model.weight) == pytest.approx(0.1 * expected_gradient)
    assert metrics.max_behavior_log_probability_error == pytest.approx(0.625)
    assert metrics.ppo_clip_fraction == pytest.approx(1 / 3)
    assert metrics.approx_kl == pytest.approx((exp(0.5) - 1.5 + exp(0.1) - 1.1) / 3)


class _RecordingAdam(Adam):
    def __init__(self, params: Iterable[nn.Parameter]) -> None:
        super().__init__(params, lr=0.001)
        self.calls = 0

    def step(self, closure: Any = None) -> Any:
        self.calls += 1
        return super().step(closure)


@pytest.mark.parametrize("max_grad_norm", [None, 1.0])
def test_rloo_checks_accumulated_gradient_before_calling_optimizer(max_grad_norm: float | None) -> None:
    model = _Model()
    optimizer = _RecordingAdam(model.parameters())
    choice, forced = True, False
    steps = (_Step(choice, 1, singular=True), _Step(choice, 2))
    groups = ((Rollout(steps, 1, (-2, -2)), Rollout((_Step(forced, 1),), 0, (0,))),)
    with pytest.raises(RLOOError, match="Nonfinite RLOO gradient"):
        train_rloo(model, optimizer, groups, options=RLOOOptions(max_grad_norm=max_grad_norm),
                   training_memory_budget_bytes=_scene_budget(model, rows=32, episodes=1, longest=1))
    assert model._batch_calls >= 2
    assert optimizer.calls == _adam_step(optimizer, model.weight) == model.weight.item() == 0


class _FailingAdam(Adam):
    fail = True

    def step(self, closure: Any = None) -> Any:
        result = super().step(closure)
        if self.fail:
            raise RuntimeError("optimizer failed after building its update")
        return result


def test_rloo_optimizer_failure_keeps_prior_slots_and_can_retry() -> None:
    model = _Model()
    optimizer = _FailingAdam(model.parameters(), lr=0.001)
    groups = ((Rollout((_Step(True, 1),), 1, (-2,)), Rollout((_Step(False, 1),), 0, (0,))),)
    options = RLOOOptions(difference_weight=0)
    with pytest.raises(RuntimeError, match="optimizer failed"):
        train_rloo(model, optimizer, groups, options=options, training_memory_budget_bytes=_LARGE_BUDGET)
    assert model.weight.item() == _adam_step(optimizer, model.weight) == 0
    assert not optimizer.state.get(model.weight)

    optimizer.fail = False
    assert train_rloo(model, optimizer, groups, options=options, training_memory_budget_bytes=_LARGE_BUDGET).did_update
    assert _adam_step(optimizer, model.weight) == 1 and model.weight.item() != 0


def test_rloo_rejects_nonfinite_adam_slots_from_a_finite_gradient() -> None:
    model = _Model()
    optimizer = Adam(model.parameters(), lr=0.001)
    # A finite policy gradient overflows Adam's FP32 squared moment (exp_avg_sq = (1 - beta2) * g^2).
    groups = ((Rollout((_Step(True, 1e22),), 1, (-2,)),
               Rollout((_Step(False, 1),), 0, (0,))),)
    with pytest.raises(RLOOError, match="Nonfinite RLOO optimizer update"):
        train_rloo(model, optimizer, groups, options=RLOOOptions(difference_weight=0),
                   training_memory_budget_bytes=_LARGE_BUDGET)
    assert model.weight.item() == _adam_step(optimizer, model.weight) == 0
    assert not optimizer.state.get(model.weight)


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")),
])
def test_rloo_clips_a_large_finite_gradient_without_norm_overflow(device: str) -> None:
    model = _Model().to(device)
    optimizer = Adam(model.parameters(), lr=0.001)
    groups = ((Rollout((_Step(True, 1e38),), 1, (-2,)),
               Rollout((_Step(False, 1),), 0, (0,))),)
    metrics = train_rloo(
        model, optimizer, groups,
        options=RLOOOptions(difference_weight=0, max_grad_norm=0.01, policy_reduction="episodeSum"),
        training_memory_budget_bytes=_LARGE_BUDGET,
    )
    assert metrics.gradient_norm == pytest.approx(5e37)
    assert metrics.gradient_clip_scale == pytest.approx(2e-40, rel=1e-6, abs=0)
    assert _adam_moment(optimizer, model.weight) == pytest.approx(-0.001)


def test_rloo_memory_budget_keeps_one_decision_in_the_same_batch() -> None:
    model = _Model()
    optimizer = Adam(model.parameters(), lr=0.001)
    choice = True
    steps = (_Step(choice, 1, (1,)), _Step(choice, 2), _Step(choice, 3))
    forced = (_Step(False, 1),)
    groups = ((Rollout(steps, 1, (-2, -2, -2)), Rollout(forced, 0, (0,))),)
    budget = _scene_budget(model, rows=64, episodes=1, longest=2, auxiliary_rows=1)
    metrics = train_rloo(model, optimizer, groups, options=RLOOOptions(policy_reduction="episodeSum"),
                         training_memory_budget_bytes=budget)
    assert metrics.device_batch_count == 2
    assert metrics.estimated_peak_active_bytes is not None and metrics.estimated_peak_active_bytes <= budget
    assert metrics.difference_decision_count == 1
    assert metrics.policy_decision_count == 3
    assert metrics.policy_loss == pytest.approx(3)


@pytest.mark.parametrize(("scene_lengths", "cohort_count"), [((32, 32), 1), ((32, 96, 32), 3), ((96, 96), 2)])
def test_rloo_widens_history_cohorts_for_short_actor_scenes(
    scene_lengths: tuple[int, ...], cohort_count: int,
) -> None:
    model = _Model()
    episode_lengths = (32, 80, 32)[:len(scene_lengths)]
    groups = (tuple(Rollout(tuple(_Step(True, 1, scene_rows=scene_rows) for _ in range(length)),
                            float(length), (-2,) * length)
                    for length, scene_rows in zip(episode_lengths, scene_lengths, strict=True)),)
    episodes, _, _ = _prepare(groups, (), RLOOOptions(), debug_validation=False)
    memory = replace(model.training_memory(0, 4), history_slots=12, history_layers=4)
    plan = _plan_recipe_update(model, episodes, memory=memory, budget_bytes=_LARGE_BUDGET,
                               optimizer_peak_bytes=memory.optimizer_peak(muon=False))
    assert len(plan.cohorts) == cohort_count
    assert [(block.episode.index, block.positions) for cohort in plan.cohorts for block in cohort.episodes] == [
        (index, tuple(range(length))) for index, length in enumerate(episode_lengths)
    ]
    if cohort_count == 1:
        assert len(plan.cohorts[0].batches) == 1
        assert plan.cohorts[0].batches[0].blocks == plan.cohorts[0].episodes
    assert plan.peak_bytes <= _LARGE_BUDGET


@pytest.mark.parametrize("scene_rows", [32, 128])
def test_rloo_rejects_a_budget_that_cannot_fit_one_decision_before_forward(scene_rows: int) -> None:
    model = _Model()
    optimizer = _RecordingAdam(model.parameters())
    chosen = (_Step(True, 1, (1,), scene_rows=scene_rows),)
    forced = (_Step(False, 1),)
    groups = ((Rollout(chosen, 1, (-2,)), Rollout(forced, 0, (0,))),)
    budget = _scene_budget(model, rows=2 * scene_rows, episodes=1, longest=0)
    with pytest.raises(RLOOError, match="cannot fit episode 0"):
        train_rloo(model, optimizer, groups, options=RLOOOptions(), training_memory_budget_bytes=budget - 1)
    assert model._history_calls == model._batch_calls == 0
    assert model.weight.item() == optimizer.calls == _adam_step(optimizer, model.weight) == 0


class _HistoryModel(_Model):
    def __init__(self) -> None:
        super().__init__()
        self.history_weight = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def _project_history(self, prefixes: torch.Tensor) -> torch.Tensor:
        return self.history_weight * prefixes

    def _prediction(self, step: _Step, prefix: torch.Tensor) -> torch.Tensor:
        return self.weight * step.value + prefix


def test_rloo_reuses_bounded_histories_with_exact_gradients() -> None:
    choice, forced = True, False
    # The first episode's pooled history is too large to share a cohort. Its two scene decisions also exceed the
    # budget together, whereas all three decisions in the second cohort fit in one batch.
    long_history = (_Step(forced, 2, history_pool_rows=120), _Step(choice, 1, scene_rows=96),
                    _Step(forced, 3), _Step(choice, 1, scene_rows=96))
    groups = ((
        Rollout(long_history, 1, (0, -2, 0, -2)),
        Rollout((_Step(choice, 4), _Step(forced, 1), _Step(choice, 3)), 0, (-2, 0, -2)),
    ),)
    auxiliary = ((_Step(forced, 2), _Step(choice, 2, (3,))),)
    model = _HistoryModel()
    optimizer = Adam(model.parameters(), lr=0.001)
    baseline = _HistoryModel()
    baseline_optimizer = Adam(baseline.parameters(), lr=0.001)

    def direct_objective(weight: torch.Tensor, history_weight: torch.Tensor) -> torch.Tensor:
        first_log_sum = 2 * weight + (2 + 6) * history_weight - 4
        second_log_sum = 7 * weight + (0 + 5) * history_weight - 4
        successor = 2 * weight + 2 * history_weight
        return (second_log_sum - first_log_sum) / 2 + (successor - 3) ** 2

    expected_loss = direct_objective(baseline.weight, baseline.history_weight)
    expected_loss.backward()
    baseline_optimizer.step()

    budget = _scene_budget(model, rows=96, episodes=2, longest=2, auxiliary_rows=1)
    result = train_rloo(model, optimizer, groups, auxiliary=auxiliary,
                        options=RLOOOptions(policy_reduction="episodeSum"),
                        training_memory_budget_bytes=budget)
    assert result.history_adjoint_cohort_count == 2
    assert result.device_batch_count >= 3
    assert result.multi_episode_batch_count == 1
    assert result.estimated_peak_active_bytes is not None and result.estimated_peak_active_bytes <= budget
    assert result.loss == pytest.approx(expected_loss.item())
    assert result.max_behavior_log_probability_error is None
    assert result.gradient_norm is result.gradient_clip_scale is None
    for actual, expected in ((model.weight, baseline.weight), (model.history_weight, baseline.history_weight)):
        moment = _adam_moment(optimizer, actual)
        assert moment != 0 and moment == pytest.approx(_adam_moment(baseline_optimizer, expected))
        assert actual.item() == pytest.approx(expected.item())
    assert _adam_step(optimizer, model.weight) == _adam_step(baseline_optimizer, baseline.weight) == 1


def test_rloo_aborts_history_replay_when_a_late_batch_fails_audit() -> None:
    model = _HistoryModel()
    optimizer = Adam(model.parameters(), lr=0.001)
    choice, forced = True, False
    steps = (_Step(choice, 1), _Step(choice, 3))
    groups = ((Rollout(steps, 1, (-2, -1.5)), Rollout((_Step(forced, 2),), 0, (0,))),)
    with pytest.raises(RLOOError, match="Recorded behavior log probability"):
        train_rloo(model, optimizer, groups, options=RLOOOptions(),
                   training_memory_budget_bytes=_scene_budget(model, rows=32, episodes=1, longest=1),
                   debug_validation=True)
    assert model._batch_calls >= 2
    assert model._history_calls == 1
    assert model.weight.item() == model.history_weight.item() == _adam_step(optimizer, model.weight) == 0


def test_rloo_debug_validates_logs_and_only_reports_executed_audits() -> None:
    model = _Model()
    optimizer = Adam(model.parameters(), lr=0.001)
    choice = (_Step(True, 1),)
    forced = Rollout((_Step(False, 1),), 0, (0,))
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


def test_ppo_bidirectional_clipping_and_multi_epoch_updates() -> None:
    choice = True
    # Current logp at weight=0 is -2.0.
    # Behavior logp = -2.5 -> log_ratio = +0.5 -> ratio = exp(0.5) ≈ 1.6487 > 1.2 (clipped for positive adv).
    # Behavior logp = -1.5 -> log_ratio = -0.5 -> ratio = exp(-0.5) ≈ 0.6065 < 0.8 (clipped for negative adv).
    hi = Rollout((_Step(choice, 1),), 1.0, (-2.5,))
    lo = Rollout((_Step(choice, 1),), 0.0, (-1.5,))
    model = _Model()
    optimizer = Adam(model.parameters(), lr=0.01)
    metrics = train_rloo(
        model, optimizer, ((hi, lo),), training_memory_budget_bytes=_LARGE_BUDGET,
        options=RLOOOptions(difference_weight=0, ppo_clip_epsilon=0.2, policy_objective="ppo", policy_reduction="perDecision"),
    )
    # Both decisions exceed the 0.2 clip band in the clipped direction -> zero policy gradient!
    assert metrics.ppo_clip_fraction == pytest.approx(1.0)
    assert metrics.approx_kl is not None and metrics.approx_kl > 0.0
    assert _adam_moment(optimizer, model.weight) == pytest.approx(0.0, abs=1e-6)

    # On-policy multi-epoch update (update_epochs=2) steps the optimizer twice and reports finite KL.
    on_hi = Rollout((_Step(choice, 1),), 1.0, (-2.0,))
    on_lo = Rollout((_Step(choice, 2),), 0.0, (-2.0,))
    m2 = _Model()
    opt2 = Adam(m2.parameters(), lr=0.05)
    m2_metrics = train_rloo(
        m2, opt2, ((on_hi, on_lo),), training_memory_budget_bytes=_LARGE_BUDGET, debug_validation=True,
        options=RLOOOptions(
            difference_weight=0, ppo_clip_epsilon=0.2, policy_objective="ppo", update_epochs=2, policy_reduction="perDecision",
        ),
    )
    assert _adam_step(opt2, m2.weight) == 2
    assert m2_metrics.max_behavior_log_probability_error == pytest.approx(0.0, abs=1e-6)
    assert m2_metrics.approx_kl is not None and m2_metrics.approx_kl > 0.0
    assert m2_metrics.did_update


def test_domain_separated_entropy_balanced_policy_and_advantage_norm_floor() -> None:
    # 3 combat steps + 1 between-combat step per episode -> balancedByPhase gives 50%/50% gradient weight.
    steps = (_Step(True, 1), _Step(True, 1), _Step(True, 1), _Step(True, 10))
    credit = (
        CriticCreditStep(0.0, True, 1), CriticCreditStep(0.0, True, 1),
        CriticCreditStep(0.0, True, 1), CriticCreditStep(0.0, False, 1),
    )
    inputs = tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(4))
    hi = Rollout(steps, 0.01, (-2.0,) * 4, critic_inputs=inputs, critic_credit=credit)
    lo = Rollout(steps, 0.00, (-2.0,) * 4, critic_inputs=inputs, critic_credit=credit)

    model = _CriticModel(bins=5)
    optimizer = Adam(model.parameters(), lr=0.001)
    metrics = train_rloo(
        model, optimizer, ((hi, lo),), training_memory_budget_bytes=_LARGE_BUDGET,
        options=RLOOOptions(
            difference_weight=0.0, critic_value_weight=0.5, critic_credit_weight=0.0,
            policy_reduction="balancedByPhase", advantage_norm_floor=0.02,
            combat_entropy_weight=0.01, between_combat_entropy_weight=0.04,
            ppo_clip_epsilon=0.2,
        ),
    )
    assert metrics.combat_entropy == pytest.approx(0.5, abs=1e-5)
    assert metrics.between_combat_entropy == pytest.approx(0.5, abs=1e-5)
    assert metrics.combat_mean_prob == pytest.approx(exp(-2.0), abs=1e-5)
    assert metrics.between_combat_mean_prob == pytest.approx(exp(-2.0), abs=1e-5)
    # Raw RLOO advantages are +-0.01 (rms 0.01 < floor 0.02) -> scaled by 1/0.02 to +-0.5.
    # For symmetric hi/lo at weight=0 (logp=-2, r=1), policy surrogate cancels out, leaving pure entropy term:
    # -(0.01 * 0.5 + 0.04 * 0.5) = -0.025.
    assert metrics.policy_loss == pytest.approx(-0.025, abs=1e-5)
    # Entropy d/dw = +0.1 * x, so -entropy_weight * mean(dH/dw) pushes weight positive!
    assert _adam_moment(optimizer, model.weight) < 0.0


def test_history_graph_reuse_matches_replay_and_refreshes_after_ppo_step() -> None:
    class Model(_CriticWithSharedHistory):
        def __init__(self, *, tiled: bool) -> None:
            super().__init__()
            self.tiled = tiled
            self.preparations = 0
            self.grad_modes: list[bool] = []

        def training_memory(self, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory:
            return replace(
                super().training_memory(active_bytes, gradient_bytes),
                triton_attention=self.tiled, history_pool_pads_keys=False,
                critic_layers=1, critic_feed_forward=1,
            )

        def prepare_history_batch(self, episodes: Sequence[tuple[Sequence[_Step], int]]) -> object:
            self.preparations += 1
            return tuple(episodes)

        def encode_prepared_history(self, prepared: object) -> list[torch.Tensor]:
            assert isinstance(prepared, tuple)
            self.grad_modes.append(torch.is_grad_enabled())
            return self.training_history_readouts(prepared)

    steps = (_Step(True, 1), _Step(True, 2), _Step(True, 3))
    group = tuple(
        Rollout(
            steps, reward, (-2.0,) * len(steps),
            critic_inputs=tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(len(steps))),
            critic_credit=tuple(CriticCreditStep(0.01 * i, True, 1) for i in range(len(steps))),
        ) for reward in (0.1, 0.7)
    )
    options = RLOOOptions(
        difference_weight=0, critic_value_weight=0.5, critic_credit_weight=1, combat_lambda=0,
        update_epochs=2, ppo_clip_epsilon=0.2,
    )

    def run(tiled: bool):
        model = Model(tiled=tiled)
        optimizer = Adam(model.parameters(), lr=0.001)
        result = train_rloo(
            model, optimizer, (group,), training_memory_budget_bytes=_LARGE_BUDGET, options=options,
        )
        return model, optimizer, result

    baseline, baseline_optimizer, reference = run(False)
    actual, optimizer, result = run(True)
    # One frozen credit pass followed by both PPO epochs.
    assert actual._critic_decisions == baseline._critic_decisions == 18
    assert baseline.grad_modes == [False, True, False, True]
    assert actual.grad_modes == [True, True] and actual.preparations == 1
    assert result.loss == pytest.approx(reference.loss)
    assert result.history_adjoint_cohort_count == reference.history_adjoint_cohort_count
    assert _adam_moment(optimizer, actual.history_weight) != 0.0
    torch.testing.assert_close(actual.state_dict(), baseline.state_dict())
    torch.testing.assert_close(optimizer.state_dict(), baseline_optimizer.state_dict())


def test_history_replays_when_activation_and_policy_do_not_fit_together() -> None:
    class Model(_HistoryModel):
        def training_memory(self, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory:
            return replace(
                super().training_memory(active_bytes, gradient_bytes),
                triton_attention=True, history_pool_pads_keys=False,
            )

    model = Model()
    steps = (_Step(False, 1, history_pool_rows=1_100_000), _Step(True, 2, scene_rows=1_100_000))
    groups = ((Rollout(steps, 1, (0, -2)), Rollout((_Step(False, 1),), 0, (0,))),)
    optimizer = Adam(model.parameters(), lr=0.001)
    result = train_rloo(
        model, optimizer, groups, options=RLOOOptions(difference_weight=0), training_memory_budget_bytes=_LARGE_BUDGET,
    )
    assert model._history_calls == 2
    assert result.device_batch_count == result.history_adjoint_cohort_count == 1
    assert result.estimated_peak_active_bytes is not None and result.estimated_peak_active_bytes <= _LARGE_BUDGET
    assert _adam_moment(optimizer, model.history_weight) != 0


@pytest.mark.parametrize("lag", [1, 2])
def test_mixed_policy_lags_audit_only_fresh_groups_and_clip_all_choices(lag: int) -> None:
    model = _Model()
    optimizer = Adam(model.parameters())
    options = RLOOOptions(
        difference_weight=0, ppo_clip_epsilon=0.2, policy_objective="ppo", behavior_log_probability_tolerance=0.005,
    )
    stale = (Rollout((_Step(True, 2),), 1, (-2 - log(4),)), Rollout((_Step(True, 1),), 0, (-2 + log(2),)))
    current = (Rollout((_Step(True, 2),), 1, (-2.001,)), Rollout((_Step(True, 1),), 0, (-2,)))
    with pytest.raises(RLOOBehaviorAuditError) as failure:
        train_rloo(
            model, optimizer, (stale, stale), group_lags=(lag, 0), options=options,
            training_memory_budget_bytes=_LARGE_BUDGET, debug_validation=True,
        )
    assert failure.value.episode_index == 2
    assert _adam_step(optimizer, model.weight) == 0
    metrics = train_rloo(
        model, optimizer, (stale, current), group_lags=(lag, 0), options=options,
        training_memory_budget_bytes=_LARGE_BUDGET, debug_validation=True,
    )
    assert metrics.group_count == 2 and metrics.did_update
    assert metrics.max_behavior_log_probability_error == pytest.approx(0.001, abs=1e-7)
    assert metrics.ppo_clip_fraction == pytest.approx(0.5)
    assert metrics.approx_kl == pytest.approx((3 - log(4) - 0.5 + log(2) + exp(0.001) - 1.001) / 4)


@pytest.mark.parametrize("lags", [(), (0, 1), (-1,)])
def test_policy_lags_must_match_groups(lags: tuple[int, ...]) -> None:
    model = _Model()
    run = Rollout((_Step(True, 2),), 1, (-2,))
    with pytest.raises(RLOOError, match="policy lag per group"):
        train_rloo(
            model, Adam(model.parameters()), ((run, run),), group_lags=lags, options=RLOOOptions(),
            training_memory_budget_bytes=_LARGE_BUDGET,
        )


def test_prefetch_training_pipeline_matches_direct_gradients_and_metrics() -> None:
    import threading

    class PrefetchModel(_HistoryModel):
        def __init__(self) -> None:
            super().__init__()
            self.prepared_threads: list[int] = []
            self.consumed_prepared = 0

        def prepare_training_batch(
            self, requests: Sequence[TrainingLossRequest[_Step]],
        ) -> int:
            self.prepared_threads.append(threading.get_ident())
            return len(requests)

        def training_batch_losses(
            self, requests: Sequence[TrainingLossRequest[_Step]], *, readout_rows: Sequence[torch.Tensor],
            prepared: object | None = None,
        ) -> TrainingBatchLosses[torch.Tensor]:
            if prepared is not None:
                self.consumed_prepared += 1
            return super().training_batch_losses(requests, readout_rows=readout_rows)

    baseline = _HistoryModel()
    prefetched = PrefetchModel()
    prefetched.load_state_dict(baseline.state_dict())
    # Force multiple device batches so the prefetcher overlaps CPU packing with GPU work.
    steps_a = (_Step(True, 2, scene_rows=700_000), _Step(True, 3, scene_rows=700_000))
    steps_b = (_Step(True, 1, scene_rows=700_000), _Step(True, 4, scene_rows=700_000))
    groups = ((Rollout(steps_a, 1.0, (-2.0, -3.0)), Rollout(steps_b, 0.0, (-1.0, -4.0))),)
    options = RLOOOptions(difference_weight=0.0, ppo_clip_epsilon=0.2)
    base_opt = Adam(baseline.parameters(), lr=0.01)
    pref_opt = Adam(prefetched.parameters(), lr=0.01)

    base_metrics = train_rloo(
        baseline, base_opt, groups, options=options, training_memory_budget_bytes=120 << 20,
    )
    pref_metrics = train_rloo(
        prefetched, pref_opt, groups, options=options, training_memory_budget_bytes=120 << 20,
    )

    assert pref_metrics.device_batch_count >= 2
    assert prefetched.consumed_prepared == pref_metrics.device_batch_count
    assert any(tid != threading.get_ident() for tid in prefetched.prepared_threads)
    assert pref_metrics.loss == pytest.approx(base_metrics.loss, rel=1e-5, abs=1e-6)
    assert pref_metrics.policy_loss == pytest.approx(base_metrics.policy_loss, rel=1e-5, abs=1e-6)
    torch.testing.assert_close(prefetched.state_dict(), baseline.state_dict(), rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(pref_opt.state_dict(), base_opt.state_dict(), rtol=1e-5, atol=1e-6)


def test_prefetch_training_pipeline_cleans_up_on_exception() -> None:
    import threading

    started_second = threading.Event()

    class FailingPrefetchModel(_HistoryModel):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def prepare_training_batch(
            self, requests: Sequence[TrainingLossRequest[_Step]],
        ) -> object:
            self.calls += 1
            if self.calls == 2:
                started_second.set()
            return len(requests)

        def training_batch_losses(
            self, requests: Sequence[TrainingLossRequest[_Step]], *, readout_rows: Sequence[torch.Tensor],
            prepared: object | None = None,
        ) -> TrainingBatchLosses[torch.Tensor]:
            del prepared
            return super().training_batch_losses(requests, readout_rows=readout_rows)

    model = FailingPrefetchModel()
    steps_a = (_Step(True, 2, scene_rows=700_000), _Step(True, 3, scene_rows=700_000))
    steps_b = (_Step(True, 1, scene_rows=700_000), _Step(True, 4, scene_rows=700_000))
    # Intentionally mismatch behavior logp on first step so microbatch 0 raises RLOOBehaviorAuditError.
    groups = ((Rollout(steps_a, 1.0, (0.0, -3.0)), Rollout(steps_b, 0.0, (-1.0, -4.0))),)
    options = RLOOOptions(difference_weight=0.0, behavior_log_probability_tolerance=0.001)
    optimizer = Adam(model.parameters(), lr=0.01)

    with pytest.raises(RLOOBehaviorAuditError):
        train_rloo(
            model, optimizer, groups, options=options,
            training_memory_budget_bytes=120 << 20, debug_validation=True,
        )
    assert started_second.is_set()
    assert _adam_step(optimizer, model.weight) == 0


def test_vectorized_backward_history_matches_per_episode_contraction() -> None:
    from autospire.training.rloo import _CohortAdjoint

    torch.manual_seed(271)
    weights = torch.randn(4, 3, requires_grad=True)
    ref_weights = weights.detach().clone().requires_grad_(True)
    inputs = [torch.randn(length, 2, 4) for length in (3, 5, 2, 4)]
    cotangents: list[torch.Tensor | None] = [
        torch.randn(3, 2, 3),
        None,
        torch.randn(2, 2, 3),
        torch.randn(4, 2, 3),
    ]

    # Reference per-episode sum
    ref_readouts = [x @ ref_weights for x in inputs]
    ref_terms = [
        torch.sum(r.float() * c)
        for r, c in zip(ref_readouts, cotangents, strict=True)
        if c is not None
    ]
    ref_contraction = torch.sum(torch.stack(ref_terms))
    ref_contraction.backward()

    # Vectorized _CohortAdjoint.backward_history
    readouts = [x @ weights for x in inputs]
    adjoint: _CohortAdjoint[_Step] = _CohortAdjoint(
        model=_Model(),
        queries=(),
        episode_indices={},
        readouts=[r.detach() for r in readouts],
        cotangents=cotangents,
        prepared_history=None,
        graph_readouts=readouts,
    )
    actual_contraction = adjoint.backward_history()
    assert actual_contraction is not None
    torch.testing.assert_close(actual_contraction, ref_contraction.detach(), rtol=1e-5, atol=1e-6)
    assert weights.grad is not None and ref_weights.grad is not None
    torch.testing.assert_close(weights.grad, ref_weights.grad, rtol=1e-5, atol=1e-6)


def test_cispo_preserves_gradient_above_clip_and_damps_collapsed_negative_advantage() -> None:
    import torch

    from autospire.training.rloo import _batch_report, _Block
    from autospire.training.rloo_math import PolicyScales, PreparedEpisode, RLOOOptions, TrainingBatchLosses

    step = _Step(value=0.0, has_choice=True, targets=())
    # Positive advantage with high ratio r = exp(1.0) ≈ 2.718 > 1 + 0.28:
    # PPO zeroes gradient; CISPO keeps gradient scaled by (1 + 0.28) * adv.
    ep_pos = PreparedEpisode(0, (step,), (True,), (False,), (-2.0,), 1.0, 1.0, True)
    block_pos = _Block(ep_pos, (0,))
    scales = PolicyScales(1.0, 1.0, 0.0, 0.0)
    zero = torch.empty(0)

    lp_ppo = torch.tensor([-1.0], requires_grad=True)
    loss_ppo, _, _ = _batch_report(
        (block_pos,), TrainingBatchLosses(lp_ppo, zero, torch.tensor([0.5])), 0.0,
        RLOOOptions(ppo_clip_epsilon=0.28, policy_objective="ppo"),
        debug_validation=False, audit_behavior=False, advantages_by_episode={0: (1.0,)},
        policy_scales=scales, device=torch.device("cpu"),
    )
    loss_ppo.backward()
    assert lp_ppo.grad is not None and float(lp_ppo.grad.item()) == pytest.approx(0.0)

    lp_cispo = torch.tensor([-1.0], requires_grad=True)
    loss_cispo, stats_cispo, _ = _batch_report(
        (block_pos,), TrainingBatchLosses(lp_cispo, zero, torch.tensor([0.5])), 0.0,
        RLOOOptions(policy_objective="cispo", cispo_clip_high=0.28),
        debug_validation=False, audit_behavior=False, advantages_by_episode={0: (1.0,)},
        policy_scales=scales, device=torch.device("cpu"),
    )
    loss_cispo.backward()
    assert lp_cispo.grad is not None and float(lp_cispo.grad.item()) == pytest.approx(-1.28)
    assert float(stats_cispo[0, 11].item()) == pytest.approx(1.0)  # clip_sum == 1

    # Negative advantage with collapsed ratio r = exp(-3.0) ≈ 0.0498:
    # CISPO lower bound is 0.0, so gradient is smoothly damped by r (NOT clamped up to 1 - eps).
    lp_neg = torch.tensor([-5.0], requires_grad=True)
    loss_neg, _, _ = _batch_report(
        (block_pos,), TrainingBatchLosses(lp_neg, zero, torch.tensor([0.5])), 0.0,
        RLOOOptions(policy_objective="cispo", cispo_clip_high=0.28),
        debug_validation=False, audit_behavior=False, advantages_by_episode={0: (-1.0,)},
        policy_scales=scales, device=torch.device("cpu"),
    )
    loss_neg.backward()
    assert lp_neg.grad is not None and float(lp_neg.grad.item()) == pytest.approx(float(torch.tensor(-3.0).exp().item()))


def test_running_normalization_gives_identical_scales_across_short_and_long_microbatches() -> None:
    from autospire.training.rloo_math import RLOOOptions, RunningNormalization

    norm = RunningNormalization(decay=0.9)
    opts = RLOOOptions(policy_reduction="balancedByPhase", advantage_norm_floor=0.02, combat_entropy_weight=0.01)
    norm.bootstrap_if_needed(
        4, policy_combat=400, policy_between=80, critic_combat=400, critic_between=80,
        difference_count=480, combat_adv_sq_mean=0.25, between_adv_sq_mean=0.04,
    )
    # Target 16 groups: scales are frozen for the whole round regardless of microbatch length.
    p_scales = norm.policy_scales(16, opts)
    assert p_scales.combat_policy == pytest.approx(0.5 / 1600.0)
    assert p_scales.between_policy == pytest.approx(0.5 / 320.0)
    assert p_scales.combat_entropy == pytest.approx(0.01 / 1600.0)
    assert norm.advantage_scales(0.02) == (pytest.approx(0.5), pytest.approx(0.2))
    # End-of-round EMA update blends smoothly.
    norm.update(
        16, policy_combat=3200, policy_between=640, critic_combat=3200, critic_between=640,
        difference_count=3840, combat_adv_sq_mean=0.25, between_adv_sq_mean=0.04,
    )
    assert norm.policy_combat_per_group == pytest.approx(0.9 * 100.0 + 0.1 * 200.0)


def test_vtrace_pass1_filters_to_combat_choices_prefetches_and_matches_fallback() -> None:
    import threading

    class _VtraceSpyModel(_CriticModel):
        def __init__(self) -> None:
            super().__init__()
            self.vtrace_positions: list[tuple[int, ...]] = []
            self.prepared_threads: list[int] = []
            self.consumed_prepared = 0

        def prepare_training_batch(
            self, requests: Sequence[TrainingLossRequest[_Step]],
        ) -> int:
            self.prepared_threads.append(threading.get_ident())
            return len(requests)

        def training_batch_losses(
            self, requests: Sequence[TrainingLossRequest[_Step]], *, readout_rows: Sequence[torch.Tensor],
            prepared: object | None = None,
        ) -> TrainingBatchLosses[torch.Tensor]:
            del prepared
            return super().training_batch_losses(requests, readout_rows=readout_rows)

        def training_policy_log_probs(
            self, requests: Sequence[TrainingLossRequest[_Step]], *, readout_rows: Sequence[torch.Tensor],
            prepared: object | None = None,
        ) -> torch.Tensor:
            if prepared is not None:
                self.consumed_prepared += 1
            for _, positions, choices, include_diff in requests:
                assert not include_diff and all(choices)
                self.vtrace_positions.append(tuple(positions))
            return super().training_batch_losses(requests, readout_rows=readout_rows).log_probs

    # Steps: 0=combat choice, 1=combat forced(no choice), 2=noncombat choice, 3=combat choice.
    # Use large scene_rows to split into multiple actor batches so Pass 1 exercises multi-batch V-trace prefetch.
    steps_a = (
        _Step(True, -1.0, scene_rows=700_000),
        _Step(False, -0.5),
        _Step(True, -2.0, scene_rows=700_000),
        _Step(True, -1.5, scene_rows=700_000),
    )
    steps_b = (
        _Step(True, -1.2, scene_rows=700_000),
        _Step(False, -0.6),
        _Step(True, -1.8, scene_rows=700_000),
        _Step(True, -1.1, scene_rows=700_000),
    )
    credit = (
        CriticCreditStep(0.0, True, battle=1),
        CriticCreditStep(0.05, True, battle=1),
        CriticCreditStep(0.15, False, battle=1),
        CriticCreditStep(0.20, True, battle=2),
    )
    private = (CriticInputs("decision", None, None, None, None, None),) * 4
    group = (
        Rollout(steps_a, 0.8, (-2.5, 0.0, -0.4, -3.0), critic_inputs=private, critic_credit=credit),
        Rollout(steps_b, 0.3, (-0.8, 0.0, -3.5, -0.7), critic_inputs=private, critic_credit=credit),
    )
    opts = RLOOOptions(
        difference_weight=0.0, critic_value_weight=0.5, critic_credit_weight=0.5,
        policy_objective="cispo", cispo_clip_high=0.28, vtrace_rho_bar=1.0, vtrace_c_bar=1.0, vtrace_min_lag=2,
    )
    spy = _VtraceSpyModel()
    ref = _CriticModel()
    ref.load_state_dict(spy.state_dict())

    main_thread = threading.get_ident()
    spy_metrics = train_rloo(
        spy, Adam(spy.parameters(), lr=0.01), (group,), options=opts,
        training_memory_budget_bytes=120 << 20, group_lags=(2,),
    )
    ref_metrics = train_rloo(
        ref, Adam(ref.parameters(), lr=0.01), (group,), options=opts,
        training_memory_budget_bytes=120 << 20, group_lags=(2,),
    )

    assert spy_metrics.vtrace_episodes == 2
    # Only combat choice positions (0 and 3) are evaluated in Pass 1; step 1 (forced) and step 2 (non-combat) skipped.
    flat_vtrace = sorted(pos for group_pos in spy.vtrace_positions for pos in group_pos)
    assert flat_vtrace == [0, 0, 3, 3]
    assert spy.consumed_prepared >= 2
    assert any(tid != main_thread for tid in spy.prepared_threads)
    torch.testing.assert_close(spy.weight, ref.weight, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(spy.value_weight, ref.value_weight, rtol=1e-6, atol=1e-6)
    assert spy_metrics.policy_loss == pytest.approx(ref_metrics.policy_loss, rel=1e-6, abs=1e-6)
    assert spy_metrics.critic_value_loss == pytest.approx(ref_metrics.critic_value_loss, rel=1e-6, abs=1e-6)


def test_recipe_policy_training_policy_log_probs_matches_training_batch_losses() -> None:
    from test_recipe_critic import _decode, _rows

    from autospire import public_decision_pb as wire
    from autospire.config import CriticConfig
    from autospire.torch_model.recipe_policy import RecipePolicy, RecipeStep, RecipeTargets

    torch.manual_seed(314)
    model = RecipePolicy(8, 8, operations=("end", "play"), roles=(), critic=CriticConfig(layers=1), critic_move_count=2)
    root_frame = _decode(
        _rows(0, 1, 2),
        wire.RecipeRouteDomain(actions=[
            wire.RecipeActionRoute(operation="end"),
            wire.RecipeActionRoute(operation="play", command_ordinal=1),
        ]),
        sections=(("context", 1), ("combat", 1), ("enemies", 1)),
    )
    choice_frame = _decode(
        _rows(0, 1, 2),
        wire.RecipeRouteDomain(actions=[
            wire.RecipeActionRoute(operation="end"),
            wire.RecipeActionRoute(
                operation="play", command_ordinal=1,
                choice=wire.RecipeChoiceRoute(command_ordinal=1, rows=[1, 2], maximum=2, cancelable=True),
            ),
        ]),
        sections=(("context", 1), ("combat", 1), ("enemies", 1)),
    )
    root_step = RecipeStep(
        root_frame, 1, None, RecipeTargets((), root_frame.entities, ()),
        model.prepare_decision(root_frame), after=root_frame,
    )
    choice_step = RecipeStep(
        choice_frame, 1, (0,), RecipeTargets((), choice_frame.entities, ()),
        model.prepare_decision(choice_frame), after=choice_frame,
        choice_prefixes=(((), (0, 1, "cancel"), 0), ((0,), (1, "submit", "cancel"), "submit")),
    )
    readout = model.history.empty_history(torch.float32)[None].repeat((2, 1, 1))
    request = ((root_step, choice_step), (0, 1), (True, True), False)

    with torch.no_grad():
        full = model.training_batch_losses((request,), readout_rows=(readout,))
        prepared = model.prepare_training_batch((request,))
        fast = model.training_policy_log_probs((request,), readout_rows=(readout,), prepared=prepared)
    torch.testing.assert_close(fast, full.log_probs, rtol=0.0, atol=0.0)


def test_round_diagnostics_preserve_optimizer_and_streaming_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.training.credit_diagnostics import CreditDiagnostics
    from autospire.training.lag_diagnostics import LagDiagnostics
    from autospire.training.rloo import StreamingRLOOAccumulator
    from autospire.training.rloo_math import RunningNormalization

    episode = Rollout(
        (_Step(True, 1),), 0.3, (-2.0,),
        critic_inputs=(CriticInputs("only", None, None, None, None, None),),
        critic_credit=(CriticCreditStep(0.1, True, 1),),
    )
    pair = (episode, replace(episode, reward=0.9))
    groups = (pair, (episode, episode), pair)
    options = RLOOOptions(
        difference_weight=0, critic_value_weight=0.5, critic_credit_weight=0.5,
        ppo_clip_epsilon=0.2, cispo_clip_high=0.28,
    )

    def update():
        model = _CriticModel()
        opt = Adam(model.parameters(), lr=0.001)
        metrics = train_rloo(
            model, opt, groups, group_lags=(0, 1, 1), training_memory_budget_bytes=_LARGE_BUDGET,
            options=replace(options, update_epochs=2),
        )
        return metrics, model, opt

    batch, model, opt = update()
    assert batch.policy_lag_diagnostics["1"]["decision_count"] == 4
    assert batch.credit_diagnostics["combat"]["decision_count"] == 6
    assert batch.to_json()["creditDiagnostics"] == batch.credit_diagnostics
    streaming = _CriticModel()
    acc = StreamingRLOOAccumulator(streaming, Adam(streaming.parameters(), lr=0.001), training_memory_budget_bytes=_LARGE_BUDGET)
    acc.begin_round(options, target_groups=3, running_norm=RunningNormalization())
    acc.accumulate_microbatch(groups[:1], group_lags=(0,))
    acc.accumulate_microbatch(groups[1:], group_lags=(1, 1))
    combined = acc.finalize_round()
    assert combined.credit_diagnostics == batch.credit_diagnostics
    assert combined.policy_lag_diagnostics == batch.policy_lag_diagnostics
    monkeypatch.setattr(CreditDiagnostics, "add", lambda *args: None)
    monkeypatch.setattr(LagDiagnostics, "add", lambda *args: None)
    baseline, reference, ref_opt = update()
    assert baseline == replace(batch, credit_diagnostics={}, policy_lag_diagnostics={})
    assert reference._critic_decisions == model._critic_decisions
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(opt.state_dict(), ref_opt.state_dict(), rtol=0, atol=0)


def test_scale_matched_credit_blending_balances_rloo_and_gae_in_batch_and_streaming() -> None:
    from autospire.training.rloo import StreamingRLOOAccumulator
    from autospire.training.rloo_math import RunningNormalization

    # Construct a 5:1 scale mismatch: RLOO advantage is +-0.50 while combat GAE is +0.10 (with constant v=0.5).
    # Without scale matching, ep_b blends 0.5*(-0.50) + 0.5*(+0.10) = -0.20, reversing 50% of GAE mass.
    # With advantage_norm_floor=0.02, combat_gae_factor=5.0 balances both terms 50/50 -> 0% reversed GAE mass.
    credit = (CriticCreditStep(0.0, True, battle=1), CriticCreditStep(0.10, False, battle=1))
    private = (CriticInputs("c", None, None, None, None, None), CriticInputs("b", None, None, None, None, None))
    ep_a = Rollout(
        (_Step(True, 0.0), _Step(True, 0.0)), 0.65, (-1.0, -1.0),
        critic_inputs=private, critic_credit=credit,
    )
    ep_b = Rollout(
        (_Step(True, 0.0), _Step(True, 0.0)), 0.15, (-1.0, -1.0),
        critic_inputs=private, critic_credit=credit,
    )

    unscaled_opts = RLOOOptions(
        difference_weight=0.0, critic_value_weight=0.5, critic_credit_weight=0.5,
        combat_lambda=0.0, between_combat_lambda=0.0, advantage_norm_floor=None,
    )
    m_unscaled = _CriticModel()
    unscaled_metrics = train_rloo(
        m_unscaled, Adam(m_unscaled.parameters(), lr=0.001), ((ep_a, ep_b),),
        options=unscaled_opts, training_memory_budget_bytes=_LARGE_BUDGET,
    )
    unscaled_combat = unscaled_metrics.credit_diagnostics["combat"]
    assert isinstance(unscaled_combat, dict)
    assert unscaled_combat["rloo_gae_rms_ratio"] == pytest.approx(5.0, rel=1e-4)
    assert unscaled_combat["gae_reversed_mass_fraction"] == pytest.approx(0.5, abs=1e-6)

    scaled_opts = replace(unscaled_opts, advantage_norm_floor=0.02)
    m_batch = _CriticModel()
    batch_metrics = train_rloo(
        m_batch, Adam(m_batch.parameters(), lr=0.001), ((ep_a, ep_b),),
        options=scaled_opts, training_memory_budget_bytes=_LARGE_BUDGET,
    )
    combat_diag = batch_metrics.credit_diagnostics["combat"]
    assert isinstance(combat_diag, dict)
    assert combat_diag["rloo_gae_rms_ratio"] == pytest.approx(5.0, rel=1e-4)
    assert combat_diag["gae_reversed_mass_fraction"] == pytest.approx(0.0, abs=1e-6)

    # Streaming accumulator with RunningNormalization must match on bootstrap and record the 5:1 factor in EMA.
    m_stream = _CriticModel()
    m_stream.load_state_dict(m_batch.state_dict())
    norm = RunningNormalization(decay=0.9)
    acc = StreamingRLOOAccumulator(m_stream, Adam(m_stream.parameters(), lr=0.001), training_memory_budget_bytes=_LARGE_BUDGET)
    acc.begin_round(scaled_opts, target_groups=1, running_norm=norm)
    acc.accumulate_microbatch(((ep_a, ep_b),))
    stream_metrics = acc.finalize_round()
    stream_combat = stream_metrics.credit_diagnostics["combat"]
    assert isinstance(stream_combat, dict)
    assert stream_combat["gae_reversed_mass_fraction"] == pytest.approx(0.0, abs=1e-6)
    assert norm.credit_gae_factors(0.02)[0] == pytest.approx(5.0, rel=1e-4)
