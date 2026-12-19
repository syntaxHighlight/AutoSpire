from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from math import exp, inf, nextafter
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
from autospire.training.critic_credit import CriticCreditStep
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
    character: str = "Ironclad"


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
        critic_inputs: Sequence[CriticInputs] | None = None, **kwargs: object,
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
                                        0, root_score_bytes=step.root_score_bytes if policy else 0)
                     for step, policy, difference in zip(steps, include_policy, include_difference, strict=True))

    def training_memory(self, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory:
        # Background allocations do not change the test's planned batch boundaries.
        return RecipeTrainingMemory(
            active_bytes=0, gradient_bytes=gradient_bytes, width=1, heads=1, scene_layers=1, scene_hidden=1,
            scene_compute_bytes=4, history_slots=1, history_layers=1, history_pool_pads_keys=True,
        )


def _scene_budget(model: _Model, *, rows: int, episodes: int, longest: int, critic_decisions: int = 0) -> int:
    gradient_bytes = 4 * sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    memory = model.training_memory(0, gradient_bytes)
    resident_bytes = memory.history_resident_bytes(episodes, longest)
    shapes = (RecipeDecisionWork(0, 0, rows, 0),) + (RecipeDecisionWork(0, 0, 0, 0, critic_tokens=3),) * critic_decisions
    planned = memory.plan_scenes(shapes, resident_bytes=resident_bytes, budget_bytes=1 << 60)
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


class _ValueHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))


class _CriticModel(_Model):
    hl_gauss_sigma_ratio = 1.25

    def __init__(self, *, bins: int = 5) -> None:
        super().__init__()
        self.bins = bins
        self.critic = _ValueHead()
        self._critic_decisions = 0
        self.frozen_batch_sizes: list[int] = []

    def training_critic_values(
        self, requests: Sequence[TrainingLossRequest[_Step]], *, readout_rows: Sequence[torch.Tensor],
        critic_inputs: Sequence[CriticInputs], **kwargs: object,
    ) -> torch.Tensor:
        assert not torch.is_grad_enabled()
        self._critic_decisions += len(critic_inputs)
        self.frozen_batch_sizes.append(len(critic_inputs))
        return self._value_logits(requests, readout_rows)

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[_Step]], *, readout_rows: Sequence[torch.Tensor],
        critic_inputs: Sequence[CriticInputs] | None = None, **kwargs: object,
    ) -> _ModelLosses:
        assert torch.is_grad_enabled()
        losses = super().training_batch_losses(requests, readout_rows=readout_rows)
        if critic_inputs is None:
            return losses
        assert len(critic_inputs) == sum(len(rows) for _, rows, _, _ in requests)
        return losses._replace(critic_logits=self._value_logits(requests, readout_rows))

    def _value_logits(
        self, requests: Sequence[TrainingLossRequest[_Step]], readout_rows: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        device = self.critic.weight.device
        features = torch.tensor(
            [steps[i].value for steps, rows, _, _ in requests for i in rows], dtype=torch.float32, device=device,
        )
        slopes = torch.linspace(-1.0, 1.0, self.bins, dtype=torch.float32, device=device)
        return (self.critic.weight * features)[:, None] * slopes[None, :]


class _CriticWithSharedHistory(_CriticModel):
    def __init__(self, *, bins: int = 5) -> None:
        super().__init__(bins=bins)
        self.history_weight = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def _project_history(self, prefixes: torch.Tensor) -> torch.Tensor:
        return self.history_weight * prefixes

    def _value_logits(
        self, requests: Sequence[TrainingLossRequest[_Step]], readout_rows: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        device = self.critic.weight.device
        base = super()._value_logits(requests, readout_rows)
        shared = self.weight * torch.tensor(
            [steps[i].value for steps, rows, _, _ in requests for i in rows], dtype=torch.float32, device=device,
        )
        slopes = torch.linspace(-1.0, 1.0, self.bins, dtype=torch.float32, device=device)
        return base + (shared + torch.cat(list(readout_rows)).reshape(-1))[:, None] * slopes[None, :]


@pytest.mark.parametrize("balanced", [False, True])
def test_tied_battles_train_hl_gauss_on_mc_and_policy_on_per_step_gae(balanced: bool) -> None:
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
    mc_targets = (0.75, 0.60)
    deltas = (0.15 + init_values[1] - init_values[0], 0.60 - init_values[1])
    expected_value_loss = hl_gauss_cross_entropy(init_logits, torch.tensor(mc_targets)).mean().item()
    expected_policy_loss = 2.0 * sum(deltas)

    metrics = train_rloo(
        model, optimizer, ((episode, episode),), training_memory_budget_bytes=_LARGE_BUDGET, debug_validation=True,
        options=RLOOOptions(
            critic_value_weight=0.5, combat_lambda=0.0,
            policy_reduction="episodeSum",
            critic_value_reduction="balancedByPhase" if balanced else "perDecision",
        ),
    )
    assert model._critic_decisions == 4 and model._batch_calls == 1
    assert _adam_moment(optimizer, model.weight) == pytest.approx(-0.1 * (deltas[0] + 3 * deltas[1]), abs=1e-6)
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
    assert _adam_moment(optimizer, model.critic.weight) != 0.0


@pytest.mark.parametrize("split", [False, True])
def test_joint_combat_and_critic_gradients_match_direct_history_autograd(split: bool) -> None:
    model = _CriticWithSharedHistory()
    with torch.no_grad():
        model.weight.fill_(0.05)
        model.history_weight.fill_(0.02)
    optimizer = Adam(model.parameters(), lr=0.001)
    steps = (_Step(True, 1, scene_rows=4096), _Step(True, 2, scene_rows=4096))
    features = torch.tensor([1., 2.])
    histories = model.history_weight * torch.tensor([0., 1.])
    logits = ((model.critic.weight + model.weight) * features + histories)[:, None] * torch.linspace(-1., 1., 5)
    # At lambda=1 a battle ending the run has advantage MC remaining progress minus frozen value.
    expected_targets = torch.tensor([0.55, 0.45])
    advantages = expected_targets - hl_gauss_expected_value(logits.detach())
    log_probs = model.weight * (features + histories) - 2
    expected_policy = -(log_probs * advantages).mean()
    expected_value = hl_gauss_cross_entropy(logits, expected_targets).mean()
    expected_grads = torch.autograd.grad(expected_policy + 0.5 * expected_value, tuple(model.parameters()))
    episode = Rollout(
        steps, 0.65, log_probs.detach().tolist(),
        critic_inputs=tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(2)),
        critic_credit=(CriticCreditStep(0.1, True, 1), CriticCreditStep(0.2, True, 1)),
    )
    budget = _scene_budget(model, rows=4096, episodes=2, longest=1, critic_decisions=1) if split else _LARGE_BUDGET
    metrics = train_rloo(
        model, optimizer, ((episode, episode),), training_memory_budget_bytes=budget, debug_validation=True,
        options=RLOOOptions(critic_value_weight=0.5, combat_lambda=1, critic_trunk_grad_scale=1),
    )
    assert metrics.group_count == metrics.tied_group_count == 1
    assert metrics.device_batch_count == (4 if split else 1)
    assert metrics.policy_objective_decision_count == metrics.critic_decisions == 4
    assert metrics.difference_decision_count == 0
    assert metrics.max_behavior_log_probability_error == pytest.approx(0.0)
    assert metrics.mean_abs_advantage == pytest.approx(advantages.abs().mean().item())
    assert metrics.policy_loss == pytest.approx(expected_policy.item(), abs=1e-6)
    assert metrics.critic_value_loss == pytest.approx(expected_value.item(), abs=1e-6)
    for parameter, gradient in zip(model.parameters(), expected_grads, strict=True):
        assert _adam_step(optimizer, parameter) == 1
        assert _adam_moment(optimizer, parameter) == pytest.approx(0.1 * gradient.item(), abs=1e-6)


def test_full_run_forced_history_consumes_memory_budget_before_any_forward() -> None:
    model = _CriticModel()
    episode = Rollout(
        (_Step(False, 2, history_pool_rows=100_000_000), _Step(True, 1)), 0.5, (0., -2.),
        critic_inputs=(CriticInputs("step", None, None, None, None, None),) * 2,
        critic_credit=(CriticCreditStep(0., False),) * 2,
    )
    peer = replace(episode, steps=(_Step(False, 2), _Step(True, 1)))
    with pytest.raises(RLOOError, match="cannot fit episode 0"):
        train_rloo(
            model, Adam(model.parameters()), ((episode, peer),), training_memory_budget_bytes=_LARGE_BUDGET,
            options=RLOOOptions(critic_value_weight=1.0),
        )
    assert model._history_calls == model._batch_calls == model._critic_decisions == 0


def test_rloo_uses_raw_complete_returns_across_critic_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    steps = (_Step(True, 1), _Step(True, 2))
    episode = Rollout(
        steps, 0.8, (),
        critic_inputs=tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(2)),
        critic_credit=(CriticCreditStep(0.1, True, 1), CriticCreditStep(0.2, True, 1)),
    )
    model = _CriticModel()
    optimizer = Adam(model.parameters(), lr=0.001)
    monkeypatch.setattr(RecipeTrainingMemory, "plan_critic", lambda *args, **kwargs: (
        BatchCandidate(1, 1, 1), BatchCandidate(4, 1, 1),
    ))
    with torch.no_grad():
        logits = model._value_logits([(steps, (0, 1), (True, True), False)], ()).repeat(2, 1)
        expected = hl_gauss_cross_entropy(logits, torch.tensor([0.7, 0.6, 0.4, 0.3])).mean().item()
    metrics = train_rloo(
        model, optimizer, ((episode, replace(episode, reward=0.5)),), training_memory_budget_bytes=_LARGE_BUDGET,
        options=RLOOOptions(critic_value_weight=0.5, combat_lambda=0),
    )
    # Two independent frozen batches are reassembled into one joint backward.
    assert model.frozen_batch_sizes == [1, 3]
    assert metrics.critic_device_batch_count == metrics.device_batch_count == 1
    first, last = hl_gauss_expected_value(logits[:2]).tolist()
    expected_abs = (2 * abs(0.1 + last - first) + abs(0.6 - last) + abs(0.3 - last)) / 4
    assert metrics.mean_abs_advantage == pytest.approx(expected_abs)
    assert metrics.critic_value_loss == pytest.approx(expected, abs=1e-6)
    assert model._critic_decisions == 4
    assert _adam_step(optimizer, model.critic.weight) == 1


def test_critic_only_gradient_reaches_shared_parameters_and_causal_history() -> None:
    steps = (_Step(True, 1, scene_rows=4096), _Step(True, 2, scene_rows=4096))
    episode = Rollout(
        steps, 0.10, (-2.0, -2.0),
        critic_inputs=tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(2)),
        critic_credit=(CriticCreditStep(0.0, False), CriticCreditStep(0.03, False)),
    )
    model = _CriticWithSharedHistory()
    optimizer = Adam(model.parameters(), lr=0.001)
    # A tied noncombat group has no policy gradient.
    budget = _scene_budget(model, rows=8192, episodes=2, longest=1, critic_decisions=2)
    metrics = train_rloo(
        model, optimizer, ((episode, episode),), training_memory_budget_bytes=budget,
        options=RLOOOptions(critic_value_weight=0.5, combat_lambda=0),
    )
    assert metrics.device_batch_count == metrics.critic_device_batch_count == 2
    assert metrics.policy_objective_decision_count == 0
    assert model._critic_decisions == 4
    assert _adam_moment(optimizer, model.weight) != 0.0
    assert _adam_moment(optimizer, model.history_weight) != 0.0
    assert _adam_moment(optimizer, model.critic.weight) != 0.0


def test_noncombat_ties_train_hl_gauss_from_mc_without_policy_credit() -> None:
    episode = Rollout(
        (_Step(True, 1),), 0.3, (-2.0,),
        critic_inputs=(CriticInputs("only", None, None, None, None, None),),
        critic_credit=(CriticCreditStep(0.1, False),),
    )
    model = _CriticModel(bins=5)
    optimizer = Adam(model.parameters(), lr=0.001)
    with torch.no_grad():
        init_logits = model._value_logits([(episode.steps, (0,), (True,), False)], ())
    expected_ce = hl_gauss_cross_entropy(init_logits, torch.tensor([0.2], dtype=torch.float32)).item()

    metrics = train_rloo(
        model, optimizer, ((episode, episode),), training_memory_budget_bytes=_LARGE_BUDGET,
        options=RLOOOptions(critic_value_weight=0.5),
    )
    assert metrics.device_batch_count == metrics.critic_device_batch_count == 1
    assert metrics.policy_objective_decision_count == 0 and metrics.critic_decisions == 2
    assert metrics.critic_value_loss == pytest.approx(expected_ce, abs=1e-5)
    assert metrics.loss == pytest.approx(0.5 * expected_ce, abs=1e-5)
    assert _adam_moment(optimizer, model.critic.weight) != 0.0


def test_joint_batch_trains_all_values_and_only_selected_actor_steps() -> None:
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
        options=RLOOOptions(critic_value_weight=0.5, combat_lambda=0),
    )
    assert metrics.device_batch_count == 1
    assert metrics.critic_device_batch_count == 1
    assert metrics.policy_objective_decision_count == 2
    assert metrics.critic_decisions == 6
    assert model._critic_decisions == 6
    assert _adam_step(optimizer, model.weight) == 1


@pytest.mark.parametrize("post_combat_feature", [2.0, 6.0])
def test_gae_combat_credit_bootstraps_from_a_forced_post_combat_decision(post_combat_feature: float) -> None:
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
            critic_value_weight=0.5, combat_lambda=0,
            policy_reduction="episodeSum",
        ),
    )
    assert metrics.tied_group_count == 1 and metrics.policy_objective_decision_count == 2
    assert metrics.policy_loss == pytest.approx(2.0 * combat_credit, abs=1e-5)
    assert _adam_moment(optimizer, model.weight) == pytest.approx(-0.1 * combat_credit, abs=1e-5)


@pytest.mark.parametrize("balanced", [False, True])
def test_mc_critic_weights_and_measures_mixed_phases(balanced: bool) -> None:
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
    mc_targets = (1.0, 0.75, 0.50)
    ce = hl_gauss_cross_entropy(init_logits, torch.tensor(mc_targets)).tolist()
    between_loss = ce[0]
    combat_loss = (ce[1] + ce[2]) / 2
    combat_weight = 0.5 if balanced else 2 / 3
    expected_value_loss = combat_weight * combat_loss + (1 - combat_weight) * between_loss
    expected_policy_loss = 2.0 * (0.75 - init_vals[1])  # Tied noncombat credit is zero.

    metrics = train_rloo(
        model, optimizer, ((episode, episode),), training_memory_budget_bytes=_LARGE_BUDGET,
        options=RLOOOptions(
            critic_value_weight=0.5,
            combat_lambda=0, policy_reduction="episodeSum",
            critic_value_reduction="balancedByPhase" if balanced else "perDecision",
        ),
    )
    mc_residuals = tuple(v - t for v, t in zip(init_vals, mc_targets, strict=True))
    assert metrics.policy_loss == pytest.approx(expected_policy_loss, abs=1e-5)
    assert metrics.policy_objective_decision_count == 4 and metrics.critic_combat_decisions == 4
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


def test_critic_predictions_preserve_episode_order_across_device_batches() -> None:
    def episode(values: tuple[float, ...], score: float) -> Rollout[_Step]:
        return Rollout(
            tuple(_Step(True, x, scene_rows=1) for x in values), score, (-2.0,) * len(values),
            critic_inputs=tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(len(values))),
            critic_credit=tuple(CriticCreditStep(i * 0.1, True, 1) for i in range(len(values))),
        )

    groups = ((episode((1, 2, 4, 5, 6), 1.0), episode((7, 8), 0.6)),)

    def update(budget: int) -> tuple[int, tuple[float, ...]]:
        model = _CriticModel()
        optimizer = Adam(model.parameters(), lr=0.001)
        metrics = train_rloo(
            model, optimizer, groups, training_memory_budget_bytes=budget,
            options=RLOOOptions(critic_value_weight=0.5),
        )
        assert model._critic_decisions == 7
        return metrics.critic_device_batch_count, (
            metrics.loss, metrics.policy_loss, _adam_moment(optimizer, model.critic.weight), _adam_moment(optimizer, model.weight),
        )

    count, reference = update(_LARGE_BUDGET)
    assert count == 1
    # Room for three values at a time. After length sorting the first
    # batch spans both episodes and the longer episode covers all three.
    count, split = update(1800)
    assert count == 3
    assert split == pytest.approx(reference, abs=1e-6)


def test_shared_history_and_joint_batches_preserve_global_credit_and_gradients() -> None:
    class Model(_CriticWithSharedHistory):
        def training_memory(self, active_bytes: int, gradient_bytes: int) -> RecipeTrainingMemory:
            return replace(
                super().training_memory(active_bytes, gradient_bytes),
                triton_attention=True, history_pool_pads_keys=False, critic_layers=8,
            )

    options = RLOOOptions(
        critic_value_weight=0.6, advantage_norm_floor=0.05, combat_entropy_weight=0.01,
        between_combat_entropy_weight=0.03, max_grad_norm=0.1, difference_weight=0.2,
    )
    group = []
    for index, length in enumerate((5, 2, 4, 3, 2)):
        steps = tuple(
            _Step(j % 3 != 1, (index + j) * 0.4, (0.3,) if j % 3 == 1 else (), scene_rows=1, history_pool_rows=96)
            for j in range(length)
        )
        logs = tuple(
            0.05 * (step.value + 0.04 * sum(s.value for s in steps[:j])) - 2
            for j, step in enumerate(steps)
        )
        group.append(Rollout(
            steps, 0.2 + 0.1 * index, logs,
            critic_inputs=tuple(CriticInputs(str(j), None, None, None, None, None) for j in range(length)),
            critic_credit=tuple(CriticCreditStep(j * 0.02, (index + j) % 3 != 0, 1) for j in range(length)),
        ))
    groups = (group,)

    def run(budget: int):
        model = Model()
        with torch.no_grad():
            model.weight.fill_(0.05)
            model.history_weight.fill_(0.04)
        optimizer = Adam(model.parameters(), lr=0.001)
        metrics = train_rloo(
            model, optimizer, groups, training_memory_budget_bytes=budget, options=options, debug_validation=True,
        )
        assert all(_adam_step(optimizer, p) == 1 for p in model.parameters())
        return model, optimizer, metrics

    _, reference_optimizer, expected = run(_LARGE_BUDGET)
    assert expected.critic_device_batch_count == expected.history_adjoint_cohort_count == 1

    # Keep all 16 joint rows in one batch while splitting the history scans.
    budget = 30_000
    actual, optimizer, result = run(budget)
    episodes, *_ = _prepare(groups, (), options, debug_validation=True)
    plan = _plan_recipe_update(
        actual, episodes, memory=actual.training_memory(0, 12), budget_bytes=budget, optimizer_peak_bytes=0,
    )
    assert [(b.history_length, b.episode.index) for c in plan.cohorts for b in c.episodes] == [
        (1, 1), (1, 4), (2, 3), (3, 2), (4, 0),
    ]
    assert actual._history_calls == 2 * len(plan.cohorts)
    assert result.estimated_peak_active_bytes is not None and result.estimated_peak_active_bytes <= budget
    assert result.history_adjoint_cohort_count == len(plan.cohorts) > 1
    assert actual._critic_decisions == result.critic_decisions == 16
    assert result.difference_decision_count == result.difference_only_decision_count == 6
    assert actual._batch_calls == result.device_batch_count == result.critic_device_batch_count == 1
    assert result.max_behavior_log_probability_error == pytest.approx(0.0, abs=1e-6)
    assert result.actor_gradient_clip_scale is not None and result.actor_gradient_clip_scale < 1.0
    for name in (
        "mean_abs_advantage", "policy_loss", "difference_loss", "critic_value_loss", "critic_explained_variance", "loss",
        "combat_entropy", "between_combat_entropy", "actor_gradient_norm", "actor_gradient_clip_scale",
        "critic_gradient_norm", "critic_gradient_clip_scale",
    ):
        assert getattr(result, name) == pytest.approx(getattr(expected, name), abs=1e-6)
    torch.testing.assert_close(optimizer.state_dict(), reference_optimizer.state_dict(), rtol=1e-5, atol=1e-7)


@pytest.mark.parametrize("experts", [False, True])
def test_length_packing_shares_successor_training_across_interleaved_cohorts(experts: bool) -> None:
    class Model(_CriticModel):
        has_character_experts = experts

    model = Model()
    memory = replace(
        model.training_memory(0, 8), history_slots=4, history_layers=2, history_pool_pads_keys=False, triton_attention=True,
    )
    private = CriticInputs("decision", None, None, None, None, None)
    groups = tuple((Rollout(
        (_Step(True, 1, (0.5,), scene_rows=1, character=character),) * length, 0.5, (-2.,) * length,
        (private,) * length, (CriticCreditStep(0., True, 1),) * length,
    ),) * 2 for length in (21, 192) * 12 for character in ("Ironclad", "Silent"))
    options = RLOOOptions(critic_value_weight=0.5, difference_weight=1.0)
    episodes, *_ = _prepare(groups, (), options, debug_validation=False)

    packed = _plan_recipe_update(model, episodes, memory=memory, budget_bytes=_LARGE_BUDGET, optimizer_peak_bytes=0)
    assert len(packed.cohorts) == 2
    assert all(len({b.history_length for b in c.episodes}) == 1 for c in packed.cohorts)
    assert len(packed.shared_batches) == (2 if experts else 1)
    for batch in packed.shared_batches:
        assert all(all(b.episode.covered) for b in batch.blocks)
        assert {b.history_length for b in batch.blocks} == {20, 191}
        assert len({b.episode.steps[0].character for b in batch.blocks}) == (1 if experts else 2)
    assert sorted(b.episode.index for a in packed.shared_batches for b in a.blocks) == list(range(96))


def test_late_invalid_frozen_predictions_prevent_any_backward() -> None:
    class FailingCritic(_CriticModel):
        def _value_logits(self, requests, readout_rows):
            result = super()._value_logits(requests, readout_rows)
            if self._critic_decisions > 2:
                assert self.critic.weight.grad is None
                return result * float("nan")
            return result

    model = FailingCritic()
    optimizer = Adam(model.parameters())
    initial = model.critic.weight.detach().clone()
    episode = Rollout(
        (_Step(True, 1, scene_rows=1),) * 2, 0.05, (-2.,) * 2,
        critic_inputs=(CriticInputs("step", None, None, None, None, None),) * 2,
        critic_credit=(CriticCreditStep(0., True, 1),) * 2,
    )
    with pytest.raises(RLOOError, match="Invalid frozen critic predictions"):
        train_rloo(
            model, optimizer, ((episode, episode),), training_memory_budget_bytes=1200,
            options=RLOOOptions(critic_value_weight=0.5),
        )
    assert model._critic_decisions == 4 and model._batch_calls == 0
    assert not optimizer.state and all(p.grad is None for p in model.parameters())
    torch.testing.assert_close(model.critic.weight, initial)


@pytest.mark.parametrize("field", [
    {"combatLambda": 1.01}, {"criticMaxGradNorm": 0}, {"criticTrunkGradScale": -0.1}, {"criticValueReduction": "sum"},
    {"maxGradNorm": 0}, {"advantageNormFloor": 0},
])
def test_rejects_invalid_phase_and_gradient_configuration(field: JSONObject) -> None:
    with pytest.raises(ValueError):
        RLOOOptions.from_config({"behaviorLogProbabilityTolerance": 1e-4, **field})


@pytest.mark.parametrize("split", [False, True])
def test_rloo_clips_accumulated_gradient_once_per_update(split: bool) -> None:
    model = _HistoryModel()
    optimizer = Adam(model.parameters(), lr=0.001)
    forced, choice = False, True
    groups = ((
        Rollout((_Step(forced, 8), _Step(choice, 7)), 1.0, (0, -2.0)),
        Rollout((_Step(forced, 0), _Step(choice, 1)), 0.0, (0, -2.0)),
    ),)
    budget = _scene_budget(model, rows=32, episodes=2, longest=1) if split else _LARGE_BUDGET
    metrics = train_rloo(
        model, optimizer, groups, training_memory_budget_bytes=budget,
        options=RLOOOptions(max_grad_norm=0.25, policy_reduction="episodeSum"),
    )
    assert metrics.device_batch_count == (2 if split else 1)
    assert metrics.actor_gradient_norm == pytest.approx(5.0)
    assert metrics.actor_gradient_clip_scale == pytest.approx(0.05)
    assert _adam_moment(optimizer, model.weight) == pytest.approx(-0.015)
    assert _adam_moment(optimizer, model.history_weight) == pytest.approx(-0.020)


@pytest.mark.parametrize(("actor_limit", "critic_limit"), [(10.0, 0.01), (0.01, 10.0), (0.5, 0.1)])
def test_joint_update_clips_actor_and_critic_gradients_independently(actor_limit: float, critic_limit: float) -> None:
    model = _CriticModel()
    model.hl_gauss_sigma_ratio = 0.625
    optimizer = Adam(model.parameters(), lr=0.001)
    steps = (_Step(True, 4),)
    episode = Rollout(
        steps, 0.1, (-2.0,), critic_inputs=(CriticInputs("final", None, None, None, None, None),),
        critic_credit=(CriticCreditStep(0.1, True, 1),),
    )
    # Both runs end with zero remaining progress. The actor sees -V and
    # the head sees a Gaussian target at zero, with a non-default bandwidth.
    logits = model._value_logits([(steps, (0,), (True,), False)], ())
    actor_grad = 4 * hl_gauss_expected_value(logits.detach()).item()
    value_loss = hl_gauss_cross_entropy(logits, torch.tensor([0.0]), sigma_ratio=model.hl_gauss_sigma_ratio).mean()
    critic_grad = torch.autograd.grad(0.5 * value_loss, model.critic.weight)[0].item()
    assert 0.5 < actor_grad < 10.0 and 0.1 < critic_grad < 10.0

    metrics = train_rloo(
        model, optimizer, ((episode, episode),),
        options=RLOOOptions(critic_value_weight=0.5, max_grad_norm=actor_limit, critic_max_grad_norm=critic_limit),
        training_memory_budget_bytes=_scene_budget(model, rows=32, episodes=2, longest=0, critic_decisions=1),
    )
    assert metrics.critic_device_batch_count == metrics.device_batch_count == 2
    assert metrics.actor_gradient_norm == pytest.approx(actor_grad)
    assert metrics.critic_gradient_norm == pytest.approx(critic_grad)
    assert metrics.actor_gradient_clip_scale == pytest.approx(min(1.0, actor_limit / actor_grad))
    assert metrics.critic_gradient_clip_scale == pytest.approx(min(1.0, critic_limit / critic_grad))
    assert _adam_moment(optimizer, model.weight) == pytest.approx(0.1 * min(actor_limit, actor_grad))
    assert _adam_moment(optimizer, model.critic.weight) == pytest.approx(0.1 * min(critic_limit, critic_grad))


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

    split_budget = _scene_budget(split_model, rows=64, episodes=5, longest=2)
    episode_sum = RLOOOptions(difference_weight=1, policy_reduction="episodeSum")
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
            self, requests: Sequence[TrainingLossRequest[_Step]], *, readout_rows: Sequence[torch.Tensor], **kwargs: object,
        ) -> _ModelLosses:
            assert all(include_difference and not any(choices) for _, _, choices, include_difference in requests)
            return super().training_batch_losses(requests, readout_rows=readout_rows)

    model = SuccessorOnlyModel()
    optimizer = Adam(model.parameters(), lr=0.001)
    choice = True
    observed = Rollout((_Step(choice, 2, (3,)),), 1, (-2,))
    masked = Rollout((_Step(choice, 1),), 1, (-2,))
    metrics = train_rloo(model, optimizer, ((observed, masked),), options=RLOOOptions(difference_weight=1),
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


@pytest.mark.parametrize(("reduction", "scale"), [("episodeSum", 0.25), ("balancedByPhase", 1 / 5)])
def test_policy_gradient_ignores_behavior_probabilities_but_normalizes_over_all_choices(
    reduction: Literal["episodeSum", "balancedByPhase"], scale: float,
) -> None:
    model = _Model()
    optimizer = Adam(model.parameters())
    hi = Rollout((_Step(True, 2, (1,)), _Step(False, 1), _Step(True, 2)), 1, (-2.5, 0, -2))
    lo = Rollout((_Step(True, 3, (2,)),), 0, (-2.1,))
    tied = Rollout((_Step(True, 4),), 1, (-2.625,))
    metrics = train_rloo(
        model, optimizer, ((hi, lo), (tied, tied)), training_memory_budget_bytes=_LARGE_BUDGET,
        options=RLOOOptions(policy_reduction=reduction,
                            difference_weight=0.25, behavior_log_probability_tolerance=0.7),
        debug_validation=True,
    )
    assert model._batch_calls == 1
    # Even a large (but tolerated) audit discrepancy cannot reweight the gradient.
    expected_policy = 2 * scale
    expected_gradient = (-2 - 5 + 3) * scale - 0.25 * (2 * 1 + 3 * 2)
    assert metrics.policy_loss == pytest.approx(expected_policy)
    assert metrics.difference_loss == pytest.approx(2.5)
    assert metrics.loss == pytest.approx(expected_policy + 0.25 * 2.5)
    assert _adam_moment(optimizer, model.weight) == pytest.approx(0.1 * expected_gradient)
    assert metrics.max_behavior_log_probability_error == pytest.approx(0.625)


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


def test_rloo_debug_optimizer_failure_keeps_prior_slots_and_can_retry() -> None:
    model = _Model()
    optimizer = _FailingAdam(model.parameters(), lr=0.001)
    groups = ((Rollout((_Step(True, 1),), 1, (-2,)), Rollout((_Step(False, 1),), 0, (0,))),)
    options = RLOOOptions(difference_weight=0)
    with pytest.raises(RuntimeError, match="optimizer failed"):
        train_rloo(model, optimizer, groups, options=options, training_memory_budget_bytes=_LARGE_BUDGET, debug_validation=True)
    assert model.weight.item() == _adam_step(optimizer, model.weight) == 0
    assert not optimizer.state.get(model.weight)

    optimizer.fail = False
    assert train_rloo(model, optimizer, groups, options=options, training_memory_budget_bytes=_LARGE_BUDGET).did_update
    assert _adam_step(optimizer, model.weight) == 1 and model.weight.item() != 0


@pytest.mark.parametrize("debug", [False, True])
def test_rloo_rejects_nonfinite_adam_slots_from_a_finite_gradient(debug: bool) -> None:
    model = _Model()
    optimizer = Adam(model.parameters(), lr=0.001)
    # A finite policy gradient overflows Adam's FP32 squared moment (exp_avg_sq = (1 - beta2) * g^2).
    groups = ((Rollout((_Step(True, 1e22),), 1, (-2,)),
               Rollout((_Step(False, 1),), 0, (0,))),)
    with pytest.raises(RLOOError, match="Nonfinite RLOO optimizer update"):
        train_rloo(model, optimizer, groups, options=RLOOOptions(difference_weight=0),
                   training_memory_budget_bytes=_LARGE_BUDGET, debug_validation=debug)
    if debug:
        assert model.weight.item() == _adam_step(optimizer, model.weight) == 0
        assert not optimizer.state.get(model.weight)
    else:
        assert _adam_step(optimizer, model.weight) == 1
        assert torch.isinf(optimizer.state[model.weight]["exp_avg_sq"]).all()
    assert model.weight.grad is None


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
    assert metrics.actor_gradient_norm == pytest.approx(5e37)
    assert metrics.actor_gradient_clip_scale == pytest.approx(2e-40, rel=1e-6, abs=0)
    assert _adam_moment(optimizer, model.weight) == pytest.approx(-0.001)


def test_rloo_memory_budget_keeps_one_decision_in_the_same_batch() -> None:
    model = _Model()
    optimizer = Adam(model.parameters(), lr=0.001)
    choice = True
    steps = (_Step(choice, 1, (1,)), _Step(choice, 2), _Step(choice, 3))
    forced = (_Step(False, 1),)
    groups = ((Rollout(steps, 1, (-2, -2, -2)), Rollout(forced, 0, (0,))),)
    budget = _scene_budget(model, rows=64, episodes=1, longest=2)
    metrics = train_rloo(model, optimizer, groups, options=RLOOOptions(difference_weight=1, policy_reduction="episodeSum"),
                         training_memory_budget_bytes=budget)
    assert metrics.device_batch_count == 2
    assert metrics.estimated_peak_active_bytes is not None and metrics.estimated_peak_active_bytes <= budget
    assert metrics.difference_decision_count == 1
    assert metrics.policy_decision_count == 3
    assert metrics.policy_loss == pytest.approx(3)


@pytest.mark.parametrize(("scene_lengths", "cohort_count"), [((32, 32), 1), ((32, 96, 32), 2), ((96, 96), 2)])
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
        (index, tuple(range(length))) for index, length in sorted(enumerate(episode_lengths), key=lambda pair: pair[1])
    ]
    assert len(plan.shared_batches) == 1
    assert plan.shared_batches[0].blocks == tuple(block for cohort in plan.cohorts for block in cohort.episodes)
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
        train_rloo(model, optimizer, groups, options=RLOOOptions(difference_weight=1), training_memory_budget_bytes=budget - 1)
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

    options = RLOOOptions(difference_weight=1, policy_reduction="episodeSum")
    scene_budget = _scene_budget(model, rows=96, episodes=3, longest=2)
    # The long prefix pools [120, 1, 1] records. Its padded K/V exceed a single scene's workspace.
    memory = model.training_memory(0, sum(p.nbytes for p in model.parameters()))
    history, _ = memory.history_peak(1, 3, 3, 3, 120, pool_rows=122)
    budget = history + memory.history_resident_bytes(1, 2) + memory.history_resident_bytes(1, 1)
    assert budget > scene_budget
    for limit in (scene_budget, budget - 1):
        with pytest.raises(RLOOError, match="cannot fit episode 0 with its causal history"):
            train_rloo(model, optimizer, groups, auxiliary=auxiliary, options=options, training_memory_budget_bytes=limit)
    assert model._history_calls == model._batch_calls == 0
    result = train_rloo(model, optimizer, groups, auxiliary=auxiliary, options=options, training_memory_budget_bytes=budget)
    assert result.history_adjoint_cohort_count == 2
    assert result.device_batch_count >= 3
    assert result.multi_episode_batch_count == 1
    assert result.estimated_peak_active_bytes == budget
    assert result.loss == pytest.approx(expected_loss.item())
    assert result.max_behavior_log_probability_error is None
    assert result.actor_gradient_norm is result.actor_gradient_clip_scale is None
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


def test_policy_objectives_follow_nonzero_fp32_loss_weights_after_long_combat() -> None:
    gradients: list[torch.Tensor] = []

    class RecordingModel(_CriticModel):
        def training_batch_losses(self, *args: Any, **kwargs: Any) -> _ModelLosses:
            losses = super().training_batch_losses(*args, **kwargs)
            losses.log_probs.register_hook(gradients.append)
            return losses

    # Identical frozen values leave just the terminal residual times lambda**distance.
    steps = 48
    episode = Rollout(
        (_Step(True, 1, (0.,)),) * steps, 0.75, (-2.,) * steps,
        critic_inputs=tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(steps)),
        critic_credit=(CriticCreditStep(0., True, 1),) * steps,
    )
    model = RecordingModel()
    metrics = train_rloo(
        model, Adam(model.parameters(), lr=0.001), ((episode, episode),), training_memory_budget_bytes=_LARGE_BUDGET,
        options=RLOOOptions(critic_value_weight=0.5, difference_weight=1.0, combat_lambda=0.1),
    )
    nonzero = int(torch.cat(gradients).count_nonzero())
    assert 0 < nonzero < 2 * steps
    assert metrics.policy_objective_decision_count == nonzero
    assert metrics.difference_only_decision_count == 2 * steps - nonzero


@pytest.mark.parametrize(("combat_entropy", "between_entropy", "combat_gain", "objectives"), [
    (0.02, 0.0, 0.0, 2),
    (0.0, 0.02, 0.0, 4),
    (0.0, 0.02, 0.125, 6),
])
def test_policy_objectives_count_only_choices_with_credit_or_phase_entropy(
    combat_entropy: float, between_entropy: float, combat_gain: float, objectives: int,
) -> None:
    # Tied runs have zero RLOO credit. Identical Critic predictions make the
    # combat advantage exactly the progress earned before leaving the battle.
    episode = Rollout(
        (_Step(True, 1, (0.,)),) * 3, 0.5, (-2.,) * 3,
        critic_inputs=tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(3)),
        critic_credit=(
            CriticCreditStep(0., True, 1), CriticCreditStep(combat_gain, False, 1), CriticCreditStep(combat_gain, False, 1),
        ),
    )
    model = _CriticModel()
    optimizer = Adam(model.parameters(), lr=0.001)
    metrics = train_rloo(
        model, optimizer, ((episode, episode),), training_memory_budget_bytes=_LARGE_BUDGET,
        options=RLOOOptions(
            critic_value_weight=0.5, difference_weight=1.0,
            combat_entropy_weight=combat_entropy, between_combat_entropy_weight=between_entropy,
        ),
    )
    assert metrics.policy_decision_count == metrics.difference_decision_count == 6
    assert metrics.policy_objective_decision_count == objectives
    assert metrics.difference_only_decision_count == 6 - objectives
    assert metrics.policy_loss == pytest.approx(combat_gain - 0.5 * (combat_entropy + between_entropy))
    # The history prefixes give feature 1 in combat and mean feature 2.5 outside.
    gradient = -0.5 * combat_gain - 0.1 * (combat_entropy + 2.5 * between_entropy)
    assert _adam_moment(optimizer, model.weight) == pytest.approx(0.1 * gradient)


@pytest.mark.parametrize("audit", [False, True])
def test_between_combat_entropy_alone_does_not_update_unphased_ties(audit: bool) -> None:
    episode = Rollout((_Step(True, 1),), 0.5, (-2.,))
    model = _Model()
    optimizer = Adam(model.parameters(), lr=0.001)
    metrics = train_rloo(
        model, optimizer, ((episode, episode),), training_memory_budget_bytes=_LARGE_BUDGET,
        options=RLOOOptions(between_combat_entropy_weight=0.02), debug_validation=audit,
    )
    assert metrics.policy_decision_count == 2 and metrics.policy_objective_decision_count == 0
    assert metrics.policy_loss == 0 and not metrics.did_update and _adam_step(optimizer, model.weight) == 0
    assert metrics.max_behavior_log_probability_error == (0.0 if audit else None)


def test_domain_separated_entropy_balanced_policy_and_advantage_norm_floor() -> None:
    # 3 combat steps + 1 between-combat step per episode -> balancedByPhase gives 50%/50% gradient weight.
    steps = (_Step(True, 1), _Step(True, 1), _Step(True, 1), _Step(True, 10))
    credit = (
        CriticCreditStep(0.0, True, 1), CriticCreditStep(0.0, True, 1),
        CriticCreditStep(0.0, True, 1), CriticCreditStep(0.0, False, 1),
    )
    inputs = tuple(CriticInputs(str(i), None, None, None, None, None) for i in range(4))
    hi = Rollout(steps, 0.01, (-2.0,) * 4, critic_inputs=inputs, critic_credit=credit)
    lo = Rollout((*steps[:3], _Step(True, 5)), 0.00, (-2.0,) * 4, critic_inputs=inputs, critic_credit=credit)

    model = _CriticModel(bins=5)
    optimizer = Adam(model.parameters(), lr=0.001)
    with torch.no_grad():
        # Each battle has two zero deltas, then a jump to the post-combat estimate.
        raw_combat = []
        for run in (hi, lo):
            logits = model._value_logits([(run.steps, (0, 3), (True, True), False)], ())
            start, end = hl_gauss_expected_value(logits).tolist()
            raw_combat.extend((end - start) * 0.95**i for i in (2, 1, 0))
        rms = (sum(a * a for a in raw_combat) / 6) ** 0.5
        assert rms > 0.02
        combat = [a / rms for a in raw_combat]
    metrics = train_rloo(
        model, optimizer, ((hi, lo),), training_memory_budget_bytes=_LARGE_BUDGET,
        options=RLOOOptions(
            critic_value_weight=0.5,
            policy_reduction="balancedByPhase", advantage_norm_floor=0.02,
            combat_entropy_weight=0.01, between_combat_entropy_weight=0.04,
        ),
    )
    assert metrics.combat_entropy == pytest.approx(0.5, abs=1e-5)
    assert metrics.between_combat_entropy == pytest.approx(0.5, abs=1e-5)
    assert metrics.combat_mean_prob == pytest.approx(exp(-2.0), abs=1e-5)
    assert metrics.between_combat_mean_prob == pytest.approx(exp(-2.0), abs=1e-5)
    # Noncombat credit (+/-0.01) scales to +/-0.5. Equal logp cancels the
    # noncombat surrogate value, while the unequal features retain its derivative.
    assert metrics.policy_loss == pytest.approx(sum(combat) / 6 - 0.025, abs=1e-5)
    combat_grad = -sum(a * x for a, x in zip(combat, (1, 2, 3) * 2, strict=True)) / 12
    between_grad = -0.5 * (13 - 8) / 4
    entropy_grad = -0.1 * (0.01 * 2 + 0.04 * (13 + 8) / 2)
    assert _adam_moment(optimizer, model.weight) == pytest.approx(0.1 * (combat_grad + between_grad + entropy_grad))


def test_frozen_and_backward_history_reuse_the_same_prepared_layout() -> None:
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
        critic_value_weight=0.5, combat_lambda=0,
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
    assert actual._critic_decisions == baseline._critic_decisions == 6
    assert actual.grad_modes == baseline.grad_modes == [False, True]
    assert actual.preparations == baseline.preparations == 1
    assert _adam_step(optimizer, actual.weight) == 1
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


def test_prefetch_training_pipeline_matches_direct_gradients_and_metrics() -> None:
    import threading

    class PrefetchModel(_HistoryModel):
        def __init__(self) -> None:
            super().__init__()
            self.prepared_threads: list[int] = []
            self.consumed_prepared = 0

        def prepare_training_batch(
            self, requests: Sequence[TrainingLossRequest[_Step]], *, critic_inputs: Sequence[CriticInputs] | None = None,
        ) -> int:
            self.prepared_threads.append(threading.get_ident())
            return len(requests)

        def training_batch_losses(
            self, requests: Sequence[TrainingLossRequest[_Step]], *, readout_rows: Sequence[torch.Tensor],
            prepared: object | None = None, **kwargs: object,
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
    options = RLOOOptions()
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
            self, requests: Sequence[TrainingLossRequest[_Step]], *, critic_inputs: Sequence[CriticInputs] | None = None,
        ) -> object:
            self.calls += 1
            if self.calls == 2:
                started_second.set()
            return len(requests)

        def training_batch_losses(
            self, requests: Sequence[TrainingLossRequest[_Step]], *, readout_rows: Sequence[torch.Tensor],
            prepared: object | None = None, **kwargs: object,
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

    # Vectorized _CohortAdjoint.backward_history replays the same projections.
    class ProjectionModel(_Model):
        def training_history_readouts(self, episodes: Sequence[tuple[Sequence[_Step], int]]) -> list[torch.Tensor]:
            return [x @ weights for x in inputs]

    adjoint: _CohortAdjoint[_Step] = _CohortAdjoint(
        model=ProjectionModel(),
        queries=(),
        episode_indices={},
        readouts=[r.detach() for r in ref_readouts],
        cotangents=cotangents,
        prepared_history=None,
    )
    actual_contraction = adjoint.backward_history()
    assert actual_contraction is not None
    torch.testing.assert_close(actual_contraction, ref_contraction.detach(), rtol=1e-5, atol=1e-6)
    assert weights.grad is not None and ref_weights.grad is not None
    torch.testing.assert_close(weights.grad, ref_weights.grad, rtol=1e-5, atol=1e-6)
