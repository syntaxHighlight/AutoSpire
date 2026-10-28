"""Bounded staged updates keep certification, shared gradients and commit boundaries."""

import argparse
from collections.abc import Sequence
from dataclasses import replace

import mlx.core as mx
import numpy as np
import pytest
from mlx.optimizers import SGD, AdamW
from mlx.optimizers.optimizers import Optimizer

from policy.flow_iql import FlowIQLModel
from policy.iql import QTargetEMA
from policy.mlx_model import RawDecision
from tests.policy.test_mlx_policy import decision, model_for
from training.data.transitions import CertifiedTrajectory, CertifiedTransition
from training.flow_iql_learning import update as _update
from training.mlx_learning import update_bc


class FailingAdamW(AdamW):
    def apply_gradients(self, gradients: dict[str, object],
                        parameters: dict[str, object]) -> dict[str, object]:
        super().apply_gradients(gradients, parameters)
        raise RuntimeError('injected optimizer failure')


def update(model: FlowIQLModel, optimizers: Sequence[Optimizer],
           batches: Sequence[tuple[Sequence[Sequence[object]], tuple[CertifiedTrajectory, ...]]], *,
           stage: str, args: argparse.Namespace,
           ema: QTargetEMA[FlowIQLModel] | None) -> dict[str, float]:
    model.set_stage(stage)
    for optimizer in optimizers:
        optimizer.init(model.trainable_parameters())  # type: ignore[no-untyped-call]
    return _update(model, optimizers, batches, stage=stage, args=args, ema=ema)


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
    optimizer = AdamW(1e-3, weight_decay=.01)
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
    after = arrays(model)
    assert any(not np.array_equal(after[name], after_mc[name]) for name in after if name.startswith('policy.scene.'))
    assert not np.array_equal(np.array(model.policy.training_key), key)
    for name, value in ema.parameter_arrays().items():
        np.testing.assert_allclose(np.array(value), .8 * after_mc[name] + .2 * after[name], atol=2e-6, rtol=2e-5)


@pytest.mark.parametrize('stage', ['bc', 'mc', 'joint'])
@pytest.mark.parametrize('precision', [mx.float32, mx.bfloat16], ids=['fp32', 'bf16'])
def test_microbatch_losses_and_parameter_updates_match_unsplit(
    stage: str, precision: mx.Dtype,
) -> None:
    first, step, certificates = setup()
    second, _, _ = setup()
    first.policy.set_compute_dtype(precision)
    second.policy.set_compute_dtype(precision)
    before = arrays(first)
    first_ema = first.make_q_target(rate=.2) if stage == 'joint' else None
    second_ema = second.make_q_target(rate=.2) if stage == 'joint' else None
    together = update(first, [SGD(1e-3)], [([(step, step), (step,)], certificates)],
                      stage=stage, args=settings(), ema=first_ema)
    split = update(second, [SGD(1e-3)],
        [([(step, step)], certificates[:1]), ([(step,)], certificates[1:])],
        stage=stage, args=settings(), ema=second_ema)
    for name in ('flow_loss', 'q_loss', 'v_loss', 'grad_norm', 'shared_grad_norm'):
        # BF16 batched matmuls can round differently when the microbatch shape changes.
        relative_tolerance = 2e-3 if precision == mx.bfloat16 else 5e-5
        np.testing.assert_allclose(together[name], split[name], atol=3e-6,
                                   rtol=relative_tolerance, err_msg=name)
    expected = arrays(first)
    for name, value in arrays(second).items():
        if precision == mx.bfloat16:
            # Compare the actual update, not weights whose large initial values could
            # hide a missing update. Allow 2% relative L2 error plus one FP32
            # rounding interval per stored weight (subtraction exposes that rounding).
            delta = expected[name] - before[name]
            error = (value - before[name]) - delta
            rounding = np.linalg.norm(np.spacing(before[name]))
            assert np.linalg.norm(error) <= .02 * np.linalg.norm(delta) + rounding, name
        else:
            np.testing.assert_allclose(value, expected[name], atol=3e-6, rtol=2e-4, err_msg=name)


def test_optimizer_failure_stops_before_rng_version_or_target_commit() -> None:
    model, step, certificates = setup()
    ema = model.make_q_target(rate=.2)
    optimizer = FailingAdamW(1e-3)
    key = np.array(model.policy.training_key)
    with pytest.raises(RuntimeError, match='injected optimizer failure'):
        update(model, [optimizer], [([(step, step), (step,)], certificates)],
               stage='joint', args=settings(), ema=ema)
    # The caller must terminate this run and retain its last complete checkpoint.
    # In-memory optimizer state is deliberately not transactional.
    assert int(optimizer.step) == 1
    assert ema.update_count == model.policy.weight_version == 0
    np.testing.assert_array_equal(np.array(model.policy.training_key), key)


def test_standalone_bc_stops_before_rng_and_version_commit_on_failure() -> None:
    step = decision()
    model = model_for(step)
    key = np.array(model.training_key)
    optimizer = FailingAdamW(1e-3)
    model.value_head.freeze()
    model.q_action_encoder.freeze()
    optimizer.init(model.trainable_parameters())  # type: ignore[no-untyped-call]
    with pytest.raises(RuntimeError, match='injected optimizer failure'):
        update_bc(model, [optimizer], [[(step,)]])
    assert int(optimizer.step) == 1 and model.weight_version == 0
    np.testing.assert_array_equal(np.array(model.training_key), key)


def test_bf16_update_keeps_independent_target_precision_and_finite_critic_losses() -> None:
    model, step, certificates = setup()
    model.policy.set_compute_dtype(mx.bfloat16)
    ema = model.make_q_target(rate=.2)
    assert {value.dtype for value in ema.parameter_arrays().values()} == {mx.float32}
    result = update(model, [AdamW(1e-3)], [([(step, step), (step,)], certificates)],
                    stage='joint', args=settings(), ema=ema)
    assert np.isfinite(result['q_loss']) and np.isfinite(result['v_loss'])
    assert np.isfinite(result['flow_loss']) and ema.update_count == 1
    assert {value.dtype for value in ema.parameter_arrays().values()} == {mx.float32}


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


def test_nonfinite_active_return_is_rejected_before_any_optimizer_commit() -> None:
    model, step, certificates = setup()
    certificates = (replace(certificates[0], mc_returns=(float('nan'), 1.)), certificates[1])
    optimizer = AdamW(1e-3)
    before = arrays(model)
    with pytest.raises(ValueError, match='nonfinite'):
        update(model, [optimizer], [([(step, step), (step,)], certificates)],
               stage='mc', args=settings(), ema=None)
    assert int(optimizer.step) == model.policy.weight_version == 0
    for name, value in arrays(model).items():
        np.testing.assert_array_equal(value, before[name])
