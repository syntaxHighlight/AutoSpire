"""Bounded staged updates keep certification, shared gradients and atomic commits."""

import argparse

import mlx.core as mx
import numpy as np
import pytest
from mlx.optimizers import SGD
from mlx.utils import tree_flatten

from policy.flow_iql import FlowIQLModel
from policy.mlx_model import RawDecision
from tests.policy.test_mlx_policy import decision, model_for
from training.data.transitions import CertifiedTrajectory, CertifiedTransition
from training.flow_iql_learning import update
from training.mlx_learning import update_bc
from training.mlx_optimizers import PerParameterAdamW


def settings() -> argparse.Namespace:
    return argparse.Namespace(iql_tau=.7, iql_gamma=1., advantage_temperature=1.,
        advantage_min_weight=.2, advantage_max_weight=5., q_loss_weight=1.,
        value_loss_weight=1., flow_loss_weight=1., recompute=True, gdn_chunk_size=2)


def setup() -> tuple[FlowIQLModel, RawDecision, tuple[CertifiedTrajectory, ...]]:
    step = decision()
    base = model_for(step)
    mx.random.seed(41)
    model = FlowIQLModel(base.vocabulary, base.policy_config, seed=23)
    assert step.action is not None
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
    return model, step, certificates


def arrays(model: FlowIQLModel) -> dict[str, np.ndarray]:
    return {name: np.array(value) for name, value in model.parameter_arrays().items()}


def test_real_bc_mc_and_joint_updates_freeze_then_unfreeze_one_shared_backbone() -> None:
    model, step, certificates = setup()
    batches = [([(step, step), (step,)], certificates)]
    optimizer = PerParameterAdamW(1e-3, weight_decay=.01)
    before = arrays(model)
    bc = update(model, [optimizer], batches, stage='bc', args=settings(), ema=None)
    assert bc['flow_count'] == 3 and bc['q_count'] == 0 and bc['shared_grad_norm'] > 0
    assert bc['decisions'] == bc['scenes'] == 3
    assert bc['trace_positions'] == 4 and bc['trajectories'] == 2
    assert bc['candidate_states'] > 3
    after_bc = arrays(model)
    changed = {name for name in before if not np.array_equal(before[name], after_bc[name])}
    assert any(name.startswith('policy.scene.') for name in changed)
    assert any(name.startswith('policy.trace.') for name in changed)
    assert any(name.startswith('policy.flow.') for name in changed)
    assert all(not name.startswith(('q_head.', 'policy.value_head.', 'policy.q_action_encoder.')) for name in changed)
    key = np.array(model.policy.training_key)
    mc = update(model, [optimizer], batches, stage='mc', args=settings(), ema=None)
    assert mc['q_count'] == mc['v_count'] == 1 and mc['shared_grad_norm'] == 0
    after_mc = arrays(model)
    changed = {name for name in before if not np.array_equal(after_bc[name], after_mc[name])}
    assert any(name.startswith('q_head.') for name in changed)
    assert any(name.startswith('policy.value_head.') for name in changed)
    assert all(name.startswith(('q_head.', 'policy.value_head.', 'policy.q_action_encoder.')) for name in changed)
    np.testing.assert_array_equal(np.array(model.policy.training_key), key)
    ema = model.make_q_target(rate=.2)
    joint = update(model, [optimizer], batches, stage='joint', args=settings(), ema=ema)
    assert joint['flow_count'] == 3 and joint['q_count'] == 2 and joint['unit_weight_fallback'] == 1
    assert joint['shared_grad_norm'] > 0 and ema.update_count == 1
    assert model.policy.weight_version == 3 and float(optimizer.state['step']) == 3
    # The backbone and actor update in BC/joint; critics update in MC/joint.
    # Frozen stages neither decay a leaf nor advance its Adam bias correction.
    assert int(optimizer.state['policy']['scene_input']['weight']['updates']) == 2
    assert int(optimizer.state['policy']['action_encoder']['output']['weight']['updates']) == 2
    assert int(optimizer.state['policy']['flow']['output']['weight']['updates']) == 2
    assert int(optimizer.state['policy']['value_head']['output']['weight']['updates']) == 2
    assert int(optimizer.state['q_head']['q1']['output']['weight']['updates']) == 2
    after = arrays(model)
    assert any(not np.array_equal(after[name], after_mc[name]) for name in after if name.startswith('policy.scene.'))
    assert not np.array_equal(np.array(model.policy.training_key), key)
    for name, value in ema.parameter_arrays().items():
        np.testing.assert_allclose(np.array(value), .8 * after_mc[name] + .2 * after[name], atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize('stage', ['bc', 'mc', 'joint'])
def test_microbatch_losses_and_parameter_updates_match_unsplit(stage: str) -> None:
    first, step, certificates = setup()
    second, _, _ = setup()
    first_ema = first.make_q_target(rate=.2) if stage == 'joint' else None
    second_ema = second.make_q_target(rate=.2) if stage == 'joint' else None
    together = update(first, [SGD(1e-3)], [([(step, step), (step,)], certificates)],
                      stage=stage, args=settings(), ema=first_ema)
    split = update(second, [SGD(1e-3)],
        [([(step, step)], certificates[:1]), ([(step,)], certificates[1:])],
        stage=stage, args=settings(), ema=second_ema)
    for name in ('flow_loss', 'q_loss', 'v_loss', 'grad_norm', 'shared_grad_norm'):
        np.testing.assert_allclose(together[name], split[name], atol=3e-6, rtol=5e-5, err_msg=name)
    expected = arrays(first)
    for name, value in arrays(second).items():
        np.testing.assert_allclose(value, expected[name], atol=3e-6, rtol=2e-4, err_msg=name)


def test_nonfinite_optimizer_result_rolls_back_online_target_state_rng_and_version() -> None:
    model, step, certificates = setup()
    ema = model.make_q_target(rate=.2)
    optimizer = PerParameterAdamW(float('inf'))
    before, target = arrays(model), {name: np.array(value) for name, value in ema.parameter_arrays().items()}
    key = np.array(model.policy.training_key)
    state_leaves: list[tuple[str, mx.array]] = []
    tree_flatten(optimizer.state, destination=state_leaves)
    state = [(name, np.array(value)) for name, value in state_leaves]
    with pytest.raises(ValueError, match='nonfinite'):
        update(model, [optimizer], [([(step, step), (step,)], certificates)],
               stage='joint', args=settings(), ema=ema)
    for name, value in arrays(model).items():
        np.testing.assert_array_equal(value, before[name])
    for name, target_value in ema.parameter_arrays().items():
        np.testing.assert_array_equal(np.array(target_value), target[name])
    restored: list[tuple[str, mx.array]] = []
    tree_flatten(optimizer.state, destination=restored)
    assert [name for name, _ in restored] == [name for name, _ in state]
    for (_, actual), (_, expected) in zip(restored, state, strict=True):
        np.testing.assert_array_equal(np.array(actual), expected)
    assert ema.update_count == model.policy.weight_version == 0
    np.testing.assert_array_equal(np.array(model.policy.training_key), key)


def test_standalone_bc_has_the_same_failed_commit_guarantee() -> None:
    step = decision()
    model = model_for(step)
    before = {name: np.array(value) for name, value in model.parameter_arrays().items()}
    key = np.array(model.training_key)
    optimizer = PerParameterAdamW(float('inf'))
    with pytest.raises(ValueError, match='nonfinite'):
        update_bc(model, [optimizer], [[(step,)]])
    for name, value in model.parameter_arrays().items():
        np.testing.assert_array_equal(np.array(value), before[name])
    assert float(optimizer.state['step']) == 0 and model.weight_version == 0
    np.testing.assert_array_equal(np.array(model.training_key), key)


def test_bf16_update_keeps_independent_target_precision_and_finite_critic_losses() -> None:
    model, step, certificates = setup()
    model.set_dtype(mx.bfloat16)
    ema = model.make_q_target(rate=.2)
    assert {value.dtype for value in ema.parameter_arrays().values()} == {mx.bfloat16}
    result = update(model, [PerParameterAdamW(1e-3)], [([(step, step), (step,)], certificates)],
                    stage='joint', args=settings(), ema=ema)
    assert np.isfinite(result['q_loss']) and np.isfinite(result['v_loss'])
    assert np.isfinite(result['flow_loss']) and ema.update_count == 1
    assert {value.dtype for value in ema.parameter_arrays().values()} == {mx.bfloat16}


def test_real_joint_update_uses_the_aggregate_muon_factory_without_duplicate_ownership() -> None:
    from mlx.optimizers.optimizers import MultiOptimizer

    from tests.training.test_mlx_optimizer_factory import options
    from training.optimizers import build_optimizers

    model, step, certificates = setup()
    optimizers = build_optimizers(model, options(), output_heads=model.optimizer_output_heads())
    assert len(optimizers) == 1 and isinstance(optimizers[0], MultiOptimizer)
    ema = model.make_q_target(rate=.2)
    result = update(model, optimizers, [([(step, step), (step,)], certificates)],
                    stage='joint', args=settings(), ema=ema)
    assert result['shared_grad_norm'] > 0 and result['updated'] == ema.update_count == 1
    assert all(int(child.step) == 1 for child in optimizers[0].optimizers)
