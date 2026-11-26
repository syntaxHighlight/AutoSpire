from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import expm1, inf, log, nextafter

import mlx.core as mx
import pytest
from mlx import nn
from mlx.optimizers import Adam, AdamW, MultiOptimizer, Muon
from mlx.utils import tree_flatten, tree_map

from autospire.config import HistoryArchitecture, ModelConfig
from autospire.grpo import (
    GRPOBehaviorAuditError,
    GRPOError,
    GRPOOptions,
    Rollout,
    TrainingLossRequest,
    clipped_policy_loss,
    group_advantages,
    make_optimizer,
    muon_parameter_names,
    train_grpo,
)
from autospire.json_types import JSONObject

pytestmark = pytest.mark.metal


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


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = mx.array(0.0, dtype=mx.float32)

    def training_losses(
        self, steps: Sequence[_Step], *, positions: Sequence[int],
        include_policy: Sequence[bool], include_difference: bool,
    ) -> tuple[list[mx.array | None], list[mx.array | None]]:
        policy: list[mx.array | None] = []
        difference: list[mx.array | None] = []
        for position, choice in zip(positions, include_policy, strict=True):
            step = steps[position]
            weight = mx.sqrt(self.weight) if step.singular else self.weight
            prediction = weight * sum(previous.value for previous in steps[:position + 1])
            policy.append(prediction - 2 if choice else None)
            difference.append((prediction - step.targets[0]) ** 2 if include_difference and step.targets else None)
        return policy, difference


def test_grpo_group_advantages_and_signed_clipping() -> None:
    assert group_advantages((7.0, 7.0, 7.0)) == (0.0, 0.0, 0.0)
    assert group_advantages((1.0, nextafter(1.0, inf))) == (-1.0, 1.0)
    assert group_advantages((-1e308, 1e308)) == (-1.0, 1.0)
    with pytest.raises(GRPOError, match="two finite"):
        group_advantages((4, inf))
    ratios = mx.array([0.5, 1.5])
    assert clipped_policy_loss(ratios, 1, 0.2).tolist() == pytest.approx([-0.5, -1.2])
    assert clipped_policy_loss(ratios, -1, 0.2).tolist() == pytest.approx([0.8, 1.5])


def test_grpo_objective_weights_history_kl_and_difference_independently() -> None:
    choice, forced = _Space(True), _Space(False)
    groups = (
        (
            Rollout(
                (_Step(choice, 1, (1,)), _Step(forced, 2, (2,)), _Step(choice, 3)), 1,
                (-2 - log(0.6), float("nan"), -2 - log(1.4)), (-1.8, float("nan"), -2.2),
            ),
            Rollout((_Step(choice, 1),), 0, (-2 - log(1.1),), (-1.6,)),
        ),
        (Rollout((_Step(choice, 1, (3,)),), 4, (-2,), (-2.4,)), Rollout((_Step(forced, 1),), 4, (0,))),
        (Rollout((_Step(forced, 1),), 0, (0,)), Rollout((_Step(forced, 1),), 1, (0,))),
    )
    auxiliary = ((_Step(choice, 4, (4,)),),)
    split_model, full_model = _Model(), _Model()
    split_optimizer, full_optimizer = Adam(0.001), Adam(0.001)

    split = train_grpo(split_model, split_optimizer, groups, auxiliary=auxiliary,
                       options=GRPOOptions(kl_weight=0.4, decisions_per_gradient_block=1))
    full = train_grpo(full_model, full_optimizer, groups, auxiliary=auxiliary,
                      options=GRPOOptions(kl_weight=0.4, decisions_per_gradient_block=16))
    expected_kl = ((expm1(0.2) - 0.2 + expm1(-0.2) + 0.2) / 8
                   + (expm1(0.4) - 0.4) / 4 + (expm1(-0.4) + 0.4) / 2)
    assert split.policy_loss == pytest.approx(0.05)
    assert split.difference_loss == pytest.approx(7.5)
    assert split.reference_kl == pytest.approx(expected_kl)
    assert split.loss == pytest.approx(0.05 + 0.5 * 7.5 + 0.4 * expected_kl)
    assert split.clip_fraction == 0.5
    assert split.max_behavior_log_probability_error is None
    assert split.to_json()["maxBehaviorLogProbabilityError"] is None
    assert split.group_count == 3 and split.tied_group_count == 1
    assert split.policy_decision_count == split.policy_objective_decision_count == 4
    assert split.difference_decision_count == 4 and split.difference_only_decision_count == 2
    assert split.did_update and full.did_update
    assert split.loss == pytest.approx(full.loss)
    assert split_model.weight.item() == pytest.approx(full_model.weight.item())
    assert split_optimizer.step.item() == full_optimizer.step.item() == 1
    kl_gradient = -(expm1(0.2) + 6 * expm1(-0.2)) / 8 - expm1(0.4) / 4 - expm1(-0.4) / 2
    assert split_optimizer.state["weight"]["m"].item() == pytest.approx(0.1 * (0.2 - 0.5 * 13 + 0.4 * kl_gradient))
    assert split_optimizer.state["weight"]["m"].item() == pytest.approx(full_optimizer.state["weight"]["m"].item())


def test_grpo_forced_episode_reward_contributes_to_advantage_and_ties_skip_update() -> None:
    model, optimizer = _Model(), Adam(0.001)
    choice = Rollout((_Step(_Space(True), 1),), 0, (-2,))
    tie = Rollout((_Step(_Space(False), 1),), 0, (0,))
    win = Rollout(tie.steps, 1, (0,))
    tied = train_grpo(model, optimizer, ((choice, tie),), options=GRPOOptions(difference_weight=0))
    assert tied.tied_group_count == tied.policy_decision_count == 1
    assert tied.policy_objective_decision_count == 0
    assert not tied.did_update and optimizer.step.item() == 0

    updated = train_grpo(model, optimizer, ((choice, win),), options=GRPOOptions(difference_weight=0))
    assert updated.policy_loss == 1
    assert updated.did_update and optimizer.step.item() == 1


@pytest.mark.parametrize(("bad_log", "singular", "message"), [
    (-1.5, False, "Recorded behavior log probability"),
    (-2, True, "Nonfinite GRPO gradient"),
])
def test_grpo_rejects_later_bad_block_before_any_publication(bad_log: float, singular: bool, message: str) -> None:
    model, optimizer = _Model(), Adam(0.001)
    choice, forced = _Space(True), _Space(False)
    steps = (_Step(choice, 1), _Step(choice, 2, singular=singular))
    groups = ((Rollout(steps, 1, (-2, bad_log)), Rollout((_Step(forced, 1),), 0, (0,))),)
    with pytest.raises(GRPOError, match=message):
        train_grpo(model, optimizer, groups, options=GRPOOptions(decisions_per_gradient_block=1),
                   debug_validation=not singular)
    assert model.weight.item() == optimizer.step.item() == 0
    assert "weight" not in optimizer.state


class _AuditProbe(_Model):
    def __init__(self) -> None:
        super().__init__()
        self._calls: list[tuple[int, ...]] = []

    def training_losses(
        self, steps: Sequence[_Step], *, positions: Sequence[int],
        include_policy: Sequence[bool], include_difference: bool,
    ) -> tuple[list[mx.array | None], list[mx.array | None]]:
        self._calls.append(tuple(positions))
        return super().training_losses(steps, positions=positions, include_policy=include_policy,
                                       include_difference=include_difference)


@pytest.mark.parametrize("reward", [1, 2])
def test_grpo_audit_points_to_original_episode_and_choice_in_one_forward(reward: float) -> None:
    model, optimizer = _AuditProbe(), Adam(0.001)
    choice, forced = _Space(True), _Space(False)
    steps = (_Step(forced, 1), _Step(choice, 1), _Step(forced, 1), _Step(choice, 1))
    groups = ((Rollout((_Step(forced, 1),), 1, (0,)), Rollout(steps, reward, (0, -1.984375, 0, -1.875))),)
    options = GRPOOptions(behavior_log_probability_tolerance=0.005)
    with pytest.raises(GRPOBehaviorAuditError) as caught:
        train_grpo(model, optimizer, groups, options=options, debug_validation=True)
    error = caught.value
    assert (error.episode_index, error.position, error.choice_index) == (1, 3, 1)
    assert (error.error, error.tolerance) == (0.125, 0.005)
    assert model._calls == [(1, 3)]
    assert model.weight.item() == optimizer.step.item() == 0


class _RecordingAdam(Adam):
    def __init__(self) -> None:
        super().__init__(0.001)
        self.calls = 0

    def apply_gradients(self, gradients: dict[str, mx.array], parameters: dict[str, mx.array]) -> dict[str, mx.array]:
        self.calls += 1
        return super().apply_gradients(gradients, parameters)


def test_grpo_checks_accumulated_gradient_before_calling_optimizer() -> None:
    model, optimizer = _AuditProbe(), _RecordingAdam()
    choice, forced = _Space(True), _Space(False)
    steps = (_Step(choice, 1, singular=True), _Step(choice, 2))
    groups = ((Rollout(steps, 1, (-2, -2)), Rollout((_Step(forced, 1),), 0, (0,))),)
    with pytest.raises(GRPOError, match="Nonfinite GRPO gradient"):
        train_grpo(model, optimizer, groups, options=GRPOOptions(decisions_per_gradient_block=1))
    assert model._calls == [(0,), (1,)]
    assert optimizer.calls == optimizer.step.item() == model.weight.item() == 0


class _FailingAdam(Adam):
    fail = True

    def apply_gradients(self, gradients: dict[str, mx.array], parameters: dict[str, mx.array]) -> dict[str, mx.array]:
        updated = super().apply_gradients(gradients, parameters)
        if self.fail:
            raise RuntimeError("optimizer failed after building its update")
        return updated


def test_grpo_optimizer_failure_keeps_prior_slots_and_can_retry() -> None:
    model, optimizer = _Model(), _FailingAdam(0.001)
    groups = ((Rollout((_Step(_Space(True), 1),), 1, (-2,)), Rollout((_Step(_Space(False), 1),), 0, (0,))),)
    options = GRPOOptions(difference_weight=0)
    with pytest.raises(RuntimeError, match="optimizer failed"):
        train_grpo(model, optimizer, groups, options=options)
    assert model.weight.item() == optimizer.step.item() == 0
    assert "weight" not in optimizer.state

    optimizer.fail = False
    assert train_grpo(model, optimizer, groups, options=options).did_update
    assert optimizer.step.item() == 1 and model.weight.item() != 0


def test_grpo_rejects_nonfinite_adam_slots_from_a_finite_gradient() -> None:
    model, optimizer = _Model(), Adam(0.001)
    # A finite policy gradient overflows Adam's FP32 squared moment.
    groups = ((Rollout((_Step(_Space(True), 1e20),), 1, (-2,)),
               Rollout((_Step(_Space(False), 1),), 0, (0,))),)
    with pytest.raises(GRPOError, match="Nonfinite GRPO optimizer update"):
        train_grpo(model, optimizer, groups, options=GRPOOptions(difference_weight=0))
    assert model.weight.item() == optimizer.step.item() == 0
    assert "weight" not in optimizer.state


class _PackedModel(_Model):
    def __init__(self, architecture: HistoryArchitecture) -> None:
        super().__init__()
        self.configuration = ModelConfig(16, 2, 3, 1, 1, 1, history_architecture=architecture)
        self._packed_widths: list[int] = []

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[_Step]],
    ) -> list[tuple[list[mx.array | None], list[mx.array | None]]]:
        self._packed_widths.append(len(requests))
        assert len({id(steps) for steps, _, _, _ in requests}) == len(requests)
        return [self.training_losses(steps, positions=positions, include_policy=policy, include_difference=difference)
                for steps, positions, policy, difference in requests]

    def training_device_work(
        self, steps: Sequence[_Step], *, include_policy: Sequence[bool], include_difference: Sequence[bool],
    ) -> tuple[tuple[int, ...], tuple[tuple[int, int, int], ...]]:
        views = tuple(int(policy) + int(difference)
                      for policy, difference in zip(include_policy, include_difference, strict=True))
        return (3,) * len(steps), tuple((2 * views, 4 * views, 16 * views) for views in views)


@pytest.mark.parametrize(("budget", "architecture", "batch_counts"), [
    ({}, "transformer", (2, 2, 3, 0)),
    ({"maximumEpisodes": 1}, "transformer", (5, 0, 1, 0)),
    ({"maximumSceneTokens": 2}, "transformer", (5, 0, 1, 0)),
    ({"maximumSceneAttentionPairs": 4}, "transformer", (5, 0, 1, 0)),
    ({"maximumSceneActivationBytes": 16}, "transformer", (5, 0, 1, 0)),
    ({"maximumHistoryAttentionPairs": 8}, "transformer", (3, 1, 3, 1)),
    ({"maximumHistoryRecurrentCells": 5}, "gru", (3, 1, 3, 0)),
    ({"maximumHistoryFieldRows": 4}, "transformer", (4, 1, 2, 2)),
    ({"maximumHistorySteps": 1}, "transformer", (4, 1, 2, 2)),
])
def test_grpo_packs_losses_within_each_device_budget(
    budget: JSONObject, architecture: HistoryArchitecture, batch_counts: tuple[int, int, int, int],
) -> None:
    choice, forced = _Space(True), _Space(False)
    groups = ((
        Rollout((_Step(forced, 2), _Step(choice, 1), _Step(forced, 3), _Step(choice, 1)), 1, (0, -2, 0, -2),
                (0, -2.3, 0, -1.9)),
        Rollout((_Step(choice, 4), _Step(forced, 1), _Step(choice, 3)), 0, (-2, 0, -2), (-1.6, 0, -2.3)),
    ),)
    auxiliary = ((_Step(forced, 2), _Step(choice, 2, (3,))),)
    options = GRPOOptions(kl_weight=0.2, decisions_per_gradient_block=2)
    baseline, packed = _Model(), _PackedModel(architecture)
    baseline_optimizer, packed_optimizer = Adam(0.001), Adam(0.001)

    # A model offering only training_losses retains the one-episode path.
    oracle = train_grpo(baseline, baseline_optimizer, groups, auxiliary=auxiliary, options=options,
                        device_batch_budget=budget)
    result = train_grpo(packed, packed_optimizer, groups, auxiliary=auxiliary, options=options, device_batch_budget=budget)
    assert (oracle.device_batch_count, oracle.max_episode_batch_width) == (5, 1)
    assert (result.device_batch_count, result.multi_episode_batch_count, result.max_episode_batch_width,
            result.budget_overflow_block_count) == batch_counts
    assert len(packed._packed_widths) == result.multi_episode_batch_count
    assert max(packed._packed_widths, default=1) == result.max_episode_batch_width
    assert result.loss == pytest.approx(oracle.loss)
    assert result.policy_loss == pytest.approx(oracle.policy_loss)
    assert result.reference_kl == pytest.approx(oracle.reference_kl)
    assert result.difference_loss == pytest.approx(oracle.difference_loss)
    assert result.max_behavior_log_probability_error is oracle.max_behavior_log_probability_error is None
    assert result.did_update and oracle.did_update
    assert packed_optimizer.step.item() == baseline_optimizer.step.item() == 1
    assert packed_optimizer.state["weight"]["m"].item() == pytest.approx(baseline_optimizer.state["weight"]["m"].item())
    assert packed.weight.item() == pytest.approx(baseline.weight.item())


def test_grpo_splits_a_scene_block_to_keep_individual_views_intact() -> None:
    packed, optimizer = _PackedModel("transformer"), Adam(0.001)
    choice = _Space(True)
    steps = (_Step(choice, 1, (1,)), _Step(choice, 2), _Step(choice, 3))
    forced = (_Step(_Space(False), 1),)
    groups = ((Rollout(steps, 1, (-2, -2, -2)), Rollout(forced, 0, (0,))),)
    metrics = train_grpo(packed, optimizer, groups, options=GRPOOptions(), device_batch_budget={"maximumSceneTokens": 2})
    assert metrics.device_batch_count == 3
    assert metrics.budget_overflow_block_count == 1
    assert metrics.difference_decision_count == 1
    assert metrics.policy_decision_count == 3
    assert metrics.policy_loss == pytest.approx(-1)


class _AdjointModel(_PackedModel):
    def __init__(self) -> None:
        super().__init__("transformer")
        self.history_weight = mx.array(0.0, dtype=mx.float32)
        self._history_calls: list[tuple[int, ...]] = []

    def training_history_readouts(self, episodes: Sequence[tuple[Sequence[_Step], int]]) -> list[mx.array]:
        self._history_calls.append(tuple(position for _, position in episodes))
        return [mx.stack([
            self.history_weight * sum(step.value for step in steps[:position]) for position in range(last + 1)
        ]).reshape(last + 1, 1, 1) for steps, last in episodes]

    def training_losses(
        self, steps: Sequence[_Step], *, positions: Sequence[int],
        include_policy: Sequence[bool], include_difference: bool,
    ) -> tuple[list[mx.array | None], list[mx.array | None]]:
        requests = ((steps, tuple(positions), tuple(include_policy), include_difference),)
        return self.training_batch_losses(requests)[0]

    def training_batch_losses(
        self, requests: Sequence[TrainingLossRequest[_Step]], *, readout_rows: Sequence[mx.array] | None = None,
    ) -> list[tuple[list[mx.array | None], list[mx.array | None]]]:
        if readout_rows is None:
            histories = self.training_history_readouts([(steps, positions[-1]) for steps, positions, _, _ in requests])
            readout_rows = [history[position] for history, (_, positions, _, _) in zip(histories, requests, strict=True)
                            for position in positions]
        rows = iter(readout_rows)
        results: list[tuple[list[mx.array | None], list[mx.array | None]]] = []
        for steps, positions, choices, difference in requests:
            policy: list[mx.array | None] = []
            losses: list[mx.array | None] = []
            for position, with_policy in zip(positions, choices, strict=True):
                step = steps[position]
                value = self.weight * step.value + next(rows).reshape(())
                policy.append(value - 2 if with_policy else None)
                losses.append((value - step.targets[0]) ** 2 if difference and step.targets else None)
            results.append((policy, losses))
        return results


def test_grpo_adjoint_reuses_bounded_histories_with_exact_gradients() -> None:
    choice, forced = _Space(True), _Space(False)
    groups = ((
        Rollout((_Step(forced, 2), _Step(choice, 1), _Step(forced, 3), _Step(choice, 1)), 1, (0, -2, 0, -2)),
        Rollout((_Step(choice, 4), _Step(forced, 1), _Step(choice, 3)), 0, (-2, 0, -2)),
    ),)
    auxiliary = ((_Step(forced, 2), _Step(choice, 2, (3,))),)
    options = GRPOOptions(decisions_per_gradient_block=2)
    baseline, adjoint = _AdjointModel(), _AdjointModel()
    baseline_optimizer, adjoint_optimizer = Adam(0.001), Adam(0.001)
    baseline_result = train_grpo(baseline, baseline_optimizer, groups, auxiliary=auxiliary, options=options)
    result = train_grpo(adjoint, adjoint_optimizer, groups, auxiliary=auxiliary, options=options,
                        device_batch_budget={"maximumHistoryAttentionPairs": 10}, history_episode_adjoint=True)
    assert result.history_adjoint_cohort_count == 2
    assert adjoint._history_calls == [(3,), (3,), (2, 1), (2, 1)]
    assert result.multi_episode_batch_count == 1
    assert result.loss == pytest.approx(baseline_result.loss)
    assert result.max_behavior_log_probability_error is baseline_result.max_behavior_log_probability_error is None
    for name in ("weight", "history_weight"):
        moment = adjoint_optimizer.state[name]["m"].item()
        assert moment != 0 and moment == pytest.approx(baseline_optimizer.state[name]["m"].item())
        assert adjoint[name].item() == pytest.approx(baseline[name].item())
    assert adjoint_optimizer.step.item() == baseline_optimizer.step.item() == 1


def test_grpo_adjoint_aborts_before_publication_when_a_late_block_fails_audit() -> None:
    model, optimizer = _AdjointModel(), Adam(0.001)
    choice, forced = _Space(True), _Space(False)
    steps = (_Step(choice, 1), _Step(choice, 3))
    groups = ((Rollout(steps, 1, (-2, -1.5)), Rollout((_Step(forced, 2),), 0, (0,))),)
    with pytest.raises(GRPOError, match="Recorded behavior log probability"):
        train_grpo(model, optimizer, groups, options=GRPOOptions(decisions_per_gradient_block=1),
                   history_episode_adjoint=True, debug_validation=True)
    assert model._history_calls == [(1,)]
    assert model.weight.item() == model.history_weight.item() == optimizer.step.item() == 0


def test_grpo_debug_validates_logs_and_only_reports_executed_audits() -> None:
    model, optimizer = _Model(), Adam(0.001)
    choice = (_Step(_Space(True), 1),)
    forced = Rollout((_Step(_Space(False), 1),), 0, (0,))
    options = GRPOOptions(difference_weight=0, behavior_log_probability_tolerance=0.005)
    with pytest.raises(GRPOError, match="requires settled steps and their behavior log probabilities"):
        train_grpo(model, optimizer, ((Rollout(choice, 1, (float("nan"),)), forced),), options=options,
                   debug_validation=True)
    groups = ((Rollout(choice, 1, (-2 + 0.002,)), forced),)
    audited = train_grpo(model, optimizer, groups, options=options, debug_validation=True)
    assert audited.max_behavior_log_probability_error == pytest.approx(0.002, abs=1e-7)
    later_epoch = train_grpo(model, optimizer, groups, options=options, debug_validation=True, verify_behavior=False)
    assert later_epoch.max_behavior_log_probability_error is None


def test_grpo_profiles_synchronized_update_separately_from_scalar_metrics() -> None:
    model, optimizer = _AdjointModel(), Adam(0.001)
    choice, forced = _Space(True), _Space(False)
    steps = (_Step(forced, 2), _Step(choice, 3))
    groups = ((Rollout(steps, 1, (0, -2)), Rollout((_Step(forced, 2),), 0, (0,))),)
    result = train_grpo(model, optimizer, groups, options=GRPOOptions(), history_episode_adjoint=True,
                        profile_device_memory=True)
    profile = result.device_profile
    assert profile is not None
    assert "device_profile" not in result.to_json()
    phases = ["history_forward", "gradient_batch", "history_backward", "gradient_validation", "optimizer"]
    assert [entry["phase"] for entry in profile.intervals] == phases
    assert set(profile.phases) == {
        f"{phase}_{stage}" for phase in phases for stage in ("graph", "evaluation")
    }
    assert all(seconds >= 0 for seconds in profile.phases.values())
    for entry in profile.intervals:
        peak, active = entry["peak_active_bytes"], entry["evaluated_active_bytes"]
        assert type(peak) is int and type(active) is int and 0 <= active <= peak <= profile.peak_active_bytes
    assert result.did_update and optimizer.step.item() == 1


def test_muon_routes_hidden_linears_and_gru_matrices_only() -> None:
    model = nn.Module()
    model.backbone = nn.Module()
    model.backbone.layers = nn.Module()
    model.backbone.layers.blocks = [nn.Module()]
    model.backbone.layers.blocks[0].projection = nn.Linear(4, 4)
    model.history = nn.Module()
    model.history.gru = nn.Module()
    model.history.gru.layers = [nn.GRU(4, 4)]
    model.history.pool_in = nn.Linear(4, 4)
    model.rootCandidate = nn.Linear(4, 4)

    expected = frozenset({
        "backbone.layers.blocks.0.projection.weight", "history.gru.layers.0.Wx", "history.gru.layers.0.Wh",
        "history.pool_in.weight",
    })
    assert muon_parameter_names(model) == expected
    optimizer = make_optimizer(model, {"kind": "muon", "learningRate": 0.01, "adamWLearningRate": 0.001})
    assert isinstance(optimizer, MultiOptimizer)
    assert isinstance(optimizer.optimizers[0], Muon)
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


def test_compiled_history_gradient_preserves_frozen_layer_slots() -> None:
    from autospire.actions import ActionRoot, ActionSpace, CompleteAction
    from autospire.grpo import _accumulate, _CompiledHistoryAdjoint
    from autospire.mlx_model.inputs import EntityVocabulary, SceneRecords, known
    from autospire.mlx_model.policy import ScenePolicy
    from autospire.mlx_model.transitions import PolicyTrainingStep

    vocabulary = EntityVocabulary.from_catalog({"definitions": [], "accepted_tag_vocabulary": []}, "a" * 64)
    model = ScenePolicy(vocabulary, ModelConfig(16, 2, 3, 2, 1, 1, history_architecture="gru"))
    assert model.history.gru is not None
    model.history.gru.layers[-1].freeze()
    before = SceneRecords.from_observation({"player": {"hp": known(30)}, "scene": {"type": "map"}})
    after = SceneRecords.from_observation({"player": {"hp": known(31)}, "scene": {"type": "map"}})
    action = CompleteAction("leave", scope="room")
    step = PolicyTrainingStep.from_transition(before, after, ActionSpace([ActionRoot(action=action)]), action)
    compiled, readouts = _CompiledHistoryAdjoint.prepare(model, [((step,), 1)])
    assert compiled is not None
    params = model.trainable_parameters()
    history_params = {name: value for name, value in params.items() if name in ("encoder", "history")}
    value, gradients = compiled.gradient([mx.ones_like(readouts[0])], params, history_params)
    combined = _accumulate(tree_map(mx.zeros_like, history_params), gradients)
    assert combined["history"]["gru"]["layers"][-1] == {}
    assert mx.isfinite(value).item()
