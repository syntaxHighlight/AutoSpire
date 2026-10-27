"""Hand-worked numerical contracts for complete-action IQL objectives."""

import torch

from policy.iql import iql_losses


def test_iql_distinguishes_terminal_unknown_and_truncated_successors() -> None:
    q1 = torch.tensor([0., 0., float('nan'), 0.], requires_grad=True)
    q2 = torch.tensor([0., 0., float('nan'), 0.], requires_grad=True)
    values = torch.tensor([0., 0., float('nan'), 0.], requires_grad=True)
    rewards = torch.tensor([1., 2., float('nan'), 3.], requires_grad=True)
    next_values = torch.tensor([4., float('nan'), float('nan'), 5.], requires_grad=True)
    target_q1 = torch.tensor([2., 4., float('nan'), 6.], requires_grad=True)
    target_q2 = torch.tensor([3., 2., float('nan'), 7.], requires_grad=True)
    result = iql_losses(
        q1, q2, values, rewards=rewards, next_values=next_values,
        target_q1=target_q1, target_q2=target_q2,
        td_valid=torch.tensor([True, True, True, True]),
        terminated=torch.tensor([False, True, False, False]),
        has_successor=torch.tensor([True, False, False, True]),
    )
    torch.testing.assert_close(result.td_targets, torch.tensor([5., 2., 0., 8.]))
    assert result.q.count == result.v.count == 3
    assert result.q.loss_sum.item() == 186.
    torch.testing.assert_close(result.v.loss_sum, torch.tensor(30.8))
    assert result.advantage_weights[2].item() == 1.
    assert not result.td_targets.requires_grad
    assert not result.advantage_weights.requires_grad
    gradients = torch.autograd.grad(result.q.mean() + result.v.mean(),
                                    (q1, values, rewards, next_values, target_q1, target_q2),
                                    allow_unused=True)
    q_grad, v_grad, *target_gradients = gradients
    assert all(gradient is None for gradient in target_gradients)
    assert q_grad is not None and q_grad[2].item() == 0.
    assert v_grad is not None and v_grad[2].item() == 0.


def test_random_rewards_fit_mean_while_v_fits_action_expectile() -> None:
    def objective(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        result = iql_losses(
            q.expand(2), q.expand(2), v.expand(2), rewards=torch.tensor([0., 2.]),
            next_values=torch.zeros(2), target_q1=torch.tensor([0., 2.]),
            target_q2=torch.tensor([1., 3.]), td_valid=torch.ones(2, dtype=torch.bool),
            terminated=torch.ones(2, dtype=torch.bool),
            has_successor=torch.zeros(2, dtype=torch.bool),
        )
        return result.q.mean() + result.v.mean()

    # For equally likely rewards 0/2, ordinary MSE is stationary at 1.
    # For equally likely action Qs 0/2, tau=.7 is stationary at 1.4.
    q, v = torch.tensor(1., requires_grad=True), torch.tensor(1.4, requires_grad=True)
    q_grad, v_grad = torch.autograd.grad(objective(q, v), (q, v))
    torch.testing.assert_close(q_grad, torch.tensor(0.))
    torch.testing.assert_close(v_grad, torch.tensor(0.), atol=1e-7, rtol=0)
    assert objective(q, v) < objective(q + .1, v)
    assert objective(q, v) < objective(q, v - .1)


def test_iql_microbatch_sums_and_gradients_match_full_batch() -> None:
    q = torch.tensor([.5, 1., 2., 3.], requires_grad=True)
    v = torch.tensor([.1, .2, .3, .4], requires_grad=True)

    def objective(part: slice) -> tuple[torch.Tensor, float]:
        size = q[part].numel()
        result = iql_losses(
            q[part], q[part] + 1, v[part], rewards=torch.tensor([0., 1., 2., 3.])[part],
            next_values=torch.zeros(size), target_q1=q[part] + 2,
            target_q2=q[part] + 1, td_valid=torch.tensor([True, False, True, True])[part],
            terminated=torch.ones(size, dtype=torch.bool),
            has_successor=torch.zeros(size, dtype=torch.bool),
        )
        return result.q.loss_sum + result.v.loss_sum, result.q.count

    full, count = objective(slice(None))
    first, first_count = objective(slice(0, 1))
    rest, rest_count = objective(slice(1, None))
    assert first_count + rest_count == count == 3
    torch.testing.assert_close(first + rest, full)
    expected = torch.autograd.grad(full / count, (q, v))
    actual = torch.autograd.grad((first + rest) / count, (q, v))
    for left, right in zip(actual, expected, strict=True):
        torch.testing.assert_close(left, right)


def test_iql_nonfinite_active_inputs_and_overflow_fail_before_update() -> None:
    import pytest

    for field in ('q1', 'q2', 'values', 'rewards', 'next_values', 'target_q1', 'target_q2'):
        tensors = {name: torch.zeros(1) for name in
                   ('q1', 'q2', 'values', 'rewards', 'next_values', 'target_q1', 'target_q2')}
        tensors[field][0] = float('nan')
        with pytest.raises(ValueError, match='nonfinite'):
            iql_losses(tensors['q1'], tensors['q2'], tensors['values'], rewards=tensors['rewards'],
                       next_values=tensors['next_values'], target_q1=tensors['target_q1'],
                       target_q2=tensors['target_q2'], td_valid=torch.tensor([True]),
                       terminated=torch.tensor([False]), has_successor=torch.tensor([True]))
    with pytest.raises(ValueError, match='nonfinite Q loss'):
        iql_losses(torch.tensor([1e30]), torch.zeros(1), torch.zeros(1),
                   rewards=torch.zeros(1), next_values=torch.zeros(1), target_q1=torch.zeros(1),
                   target_q2=torch.zeros(1), td_valid=torch.tensor([True]),
                   terminated=torch.tensor([True]), has_successor=torch.tensor([False]))


def test_empty_iql_mask_keeps_zero_gradients_and_unit_weights() -> None:
    q = torch.tensor([float('nan')], requires_grad=True)
    result = iql_losses(q, q, q, rewards=q, next_values=q, target_q1=q, target_q2=q,
                        td_valid=torch.tensor([False]), terminated=torch.tensor([False]),
                        has_successor=torch.tensor([False]))
    assert result.q.count == result.v.count == 0
    assert result.advantage_weights.item() == 1
    loss = result.q.mean() + result.v.mean()
    assert loss.item() == 0
    gradient, = torch.autograd.grad(loss, q)
    assert gradient.item() == 0


def test_advantage_clipping_handles_extreme_finite_values_without_gradients() -> None:
    q = torch.tensor([-1000., 1000.], requires_grad=True)
    v = torch.zeros(2, requires_grad=True)
    result = iql_losses(q, q, v, rewards=v, next_values=v, target_q1=q, target_q2=q,
                        td_valid=torch.ones(2, dtype=torch.bool),
                        terminated=torch.ones(2, dtype=torch.bool),
                        has_successor=torch.zeros(2, dtype=torch.bool))
    torch.testing.assert_close(result.advantage_weights, torch.tensor([.2, 5.]))
    assert not result.advantage_weights.requires_grad


def test_mc_averages_trajectories_and_preserves_denominators_when_split() -> None:
    from policy.iql import mc_losses

    # One one-step return 2 and one three-step return 0, with predictions zero:
    # twin-Q loss is (8 + 0)/2 = 4; V loss is (4 + 0)/2 = 2.
    q = torch.zeros(5, requires_grad=True)
    targets = torch.tensor([2., 0., 0., 0., float('nan')], requires_grad=True)
    valid = torch.tensor([True, True, True, True, False])
    lengths = torch.tensor([1, 3, 3, 3, 0])
    full = mc_losses(q, q, q, targets, valid=valid, trajectory_lengths=lengths)
    assert full.valid_count == 4
    assert abs(full.q.count - 2.) < 1e-6
    torch.testing.assert_close(full.q.mean(), torch.tensor(4.))
    torch.testing.assert_close(full.v.mean(), torch.tensor(2.))
    first = mc_losses(q[:2], q[:2], q[:2], targets[:2], valid=valid[:2],
                      trajectory_lengths=lengths[:2])
    rest = mc_losses(q[2:], q[2:], q[2:], targets[2:], valid=valid[2:],
                     trajectory_lengths=lengths[2:])
    count = first.q.count + rest.q.count
    torch.testing.assert_close(first.q.mean(count) + rest.q.mean(count), full.q.mean())
    _, target_gradient = torch.autograd.grad(full.q.mean() + full.v.mean(), (q, targets),
                                            allow_unused=True)
    assert target_gradient is None


def test_twin_q_reads_state_and_complete_action_and_exposes_minimum() -> None:
    from policy.iql import TwinQHead

    torch.manual_seed(4)
    critic = TwinQHead(4, 3, hidden_dimension=8)
    state = torch.randn(2, 4, requires_grad=True)
    action = torch.randn(2, 3, requires_grad=True)
    prediction = critic(state, action)
    assert prediction.q1.shape == prediction.q2.shape == (2,)
    assert not torch.equal(prediction.q1, prediction.q2)
    torch.testing.assert_close(prediction.minimum, torch.minimum(prediction.q1, prediction.q2))
    # Each independent readout learns through both inputs, including a last action
    # for which no successor state was encoded.
    for q in (prediction.q1, prediction.q2):
        state_grad, action_grad = torch.autograd.grad(q.sum(), (state, action), retain_graph=True)
        assert bool((state_grad.abs().sum(-1) > 0).all())
        assert bool((action_grad.abs().sum(-1) > 0).all())


class _QModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scene = torch.nn.Linear(2, 2, bias=False)
        self.action_encoder = torch.nn.Linear(2, 2, bias=False)
        self.trace = torch.nn.Linear(2, 2, bias=False)
        self.q = torch.nn.Linear(2, 1, bias=False)
        self.flow_head = torch.nn.Linear(2, 50)
        self.value_head = torch.nn.Linear(2, 1)
        self.start_action = torch.nn.Parameter(torch.zeros(2))
        self.register_buffer('version', torch.tensor(1))

    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        result: torch.Tensor = self.q(self.trace(
            self.scene(state) + self.action_encoder(action) + self.start_action))
        return result


def test_ema_covers_full_q_path_excludes_flow_and_restores_next_update() -> None:
    from policy.iql import QTargetEMA

    torch.manual_seed(3)
    online = _QModel()
    paths = ('scene', 'trace', 'action_encoder', 'q')
    ema = QTargetEMA(online, factory=_QModel, module_paths=paths,
                     parameter_names=('start_action',), buffer_names=('version',))
    assert ema.target.flow_head is None and ema.target.value_head is None
    assert not any(parameter.requires_grad for parameter in ema.parameters())
    assert not any('flow_head' in key or 'value_head' in key for key in ema.state_dict())
    state, action = torch.randn(1, 2), torch.randn(1, 2)
    torch.testing.assert_close(online(state, action), ema.target(state, action))
    initial = {name: parameter.detach().clone() for name, parameter in ema.target.named_parameters()}
    with torch.no_grad():
        for parameter in online.parameters():
            parameter.add_(2.)
        online.version.fill_(4)
    ema.update(online, optimizer_step_succeeded=False)
    assert ema.update_count == 0
    for name, parameter in ema.target.named_parameters():
        torch.testing.assert_close(parameter, initial[name])
    ema.update(online, optimizer_step_succeeded=True)
    assert ema.update_count == 1
    for name, parameter in ema.target.named_parameters():
        torch.testing.assert_close(parameter, initial[name] + .01)
    assert ema.target.version.item() == 4
    restored = QTargetEMA(online, factory=_QModel, module_paths=paths, rate=.5,
                          parameter_names=('start_action',), buffer_names=('version',))
    restored.load_state_dict(ema.state_dict())
    assert restored.rate == .005 and restored.update_count == 1
    ema.train()
    assert not ema.target.training
    ema.update(online, optimizer_step_succeeded=True)
    restored.update(online, optimizer_step_succeeded=True)
    torch.testing.assert_close(restored.target(state, action), ema.target(state, action))
    ema.synchronize(online)
    torch.testing.assert_close(online(state, action), ema.target(state, action))


def test_nonfinite_ema_source_fails_without_partially_mutating_target() -> None:
    import pytest

    from policy.iql import QTargetEMA

    online = _QModel()
    ema = QTargetEMA(online, factory=_QModel, module_paths=('scene', 'q'))
    initial = {name: tensor.detach().clone() for name, tensor in ema.target.state_dict().items()}
    with torch.no_grad():
        online.scene.weight.add_(2)
        online.q.weight.fill_(float('nan'))
    with pytest.raises(ValueError, match='nonfinite'):
        ema.update(online, optimizer_step_succeeded=True)
    for name, tensor in ema.target.state_dict().items():
        torch.testing.assert_close(tensor, initial[name])
    assert ema.update_count == 0


def test_ema_factory_works_after_scene_trace_runtime_configuration() -> None:
    import argparse

    from policy.iql import QTargetEMA
    from policy.scene_trace import SceneTracePolicy
    from tests.policy.test_complete_action_distribution import selection
    from training.model_setup import configure_model_runtime

    online, step = selection()
    assert step.action is not None
    with torch.no_grad():
        expected = online.log_prob(online.encode([[step, step]]), [step.action])
    runtime = argparse.Namespace(
        activation_checkpointing=True, precision='float32', scene_attention='sdpa',
        compile_targets=['query_head'], compile_query_head=False,
        scene_batch_size=8, scene_entity_slots=8192, scene_attention_cells=524288,
    )
    configure_model_runtime(online, runtime)
    ema = QTargetEMA(
        online, factory=lambda: SceneTracePolicy(online.policy_config),
        module_paths=tuple(name for name, _ in online.named_children() if name != 'value_head'),
        parameter_names=('start_action',),
    )
    # The fresh target has its own execution policy, rather than online closures.
    assert online.compilation_targets == ('query_head',)
    assert ema.target.compilation_targets == ()
    assert not ema.target.activation_checkpointing
    runtime.compile_targets = []
    configure_model_runtime(ema.target, runtime)
    with torch.no_grad():
        actual = ema.target.log_prob(ema.target.encode([[step, step]]), [step.action])
    torch.testing.assert_close(actual, expected)
    assert ema.target.value_head is None
    assert ema.target.compilation_targets == ()


def test_mc_trajectory_denominator_works_without_float64_on_mps() -> None:
    import pytest

    from policy.iql import mc_losses

    if not torch.backends.mps.is_available():
        pytest.skip('MPS unavailable')
    q = torch.zeros(4, dtype=torch.bfloat16, device='mps', requires_grad=True)
    returns = torch.tensor([2., 0., 0., 0.], device='mps')
    valid = torch.ones(4, dtype=torch.bool, device='mps')
    lengths = torch.tensor([1, 3, 3, 3], device='mps')
    full = mc_losses(q, q, q, returns, valid=valid, trajectory_lengths=lengths)
    first = mc_losses(q[:2], q[:2], q[:2], returns[:2], valid=valid[:2],
                      trajectory_lengths=lengths[:2])
    rest = mc_losses(q[2:], q[2:], q[2:], returns[2:], valid=valid[2:],
                     trajectory_lengths=lengths[2:])
    assert abs(full.q.count - 2.) < 1e-6
    count = first.q.count + rest.q.count
    torch.testing.assert_close(full.q.mean().cpu(), torch.tensor(4.))
    torch.testing.assert_close(full.v.mean().cpu(), torch.tensor(2.))
    torch.testing.assert_close(first.q.mean(count) + rest.q.mean(count), full.q.mean())
