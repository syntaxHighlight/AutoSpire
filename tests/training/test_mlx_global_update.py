"""Whole-model compilation preserves staged updates, live inputs and recovery."""

from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest
from mlx.optimizers import SGD, AdamW
from numpy.typing import NDArray

from game.observation import integer
from policy.flow_iql import FlowIQLModel
from policy.mlx_execution import Compilation, configure_execution, execution_for
from policy.mlx_model import RawDecision
from tests.training.test_mlx_iql_learning import arrays, settings, setup, update
from tests.training.test_mlx_workflow_resume import equal, fixture
from training.data.transitions import CertifiedTrajectory
from training.flow_iql import bind_data
from training.flow_iql_checkpoint import (
    Progress,
    _signature,
    load_checkpoint,
    restore_training_state,
    save_training_state,
)
from training.model_setup import configure_model_runtime, model_config
from training.optimizers import build_optimizers, build_schedulers
from training.runtime import initialize_runtime

Batch = tuple[Sequence[Sequence[object]], tuple[CertifiedTrajectory, ...]]


def changed_step(step: RawDecision, hp: int) -> RawDecision:
    """Change only numeric payloads, retaining the public layout and array capacities."""
    return replace(step, observation=replace(step.observation, entities=tuple(
        replace(entity, numbers={**entity.numbers, 'hp': integer(hp)})
        if entity.entity_type == 'enemy' else entity for entity in step.observation.entities)))


def changed_certificates(certificates: tuple[CertifiedTrajectory, ...], offset: float
                         ) -> tuple[CertifiedTrajectory, ...]:
    closed = certificates[0]
    return (replace(closed,
        transitions=tuple(replace(transition, reward=(transition.reward or 0.) + offset)
                          for transition in closed.transitions),
        mc_returns=tuple(value + offset for value in closed.mc_returns or ())), *certificates[1:])


def batches(step: RawDecision, certificates: tuple[CertifiedTrajectory, ...]) -> list[Batch]:
    return [([(step, step), (step,)], certificates)]


def global_traces(execution: Compilation) -> dict[str, int]:
    traces: dict[str, int] = {}
    for (_, scope, method), kernel in execution._kernels.items():
        key = f'{scope}/{method}'
        traces[key] = traces.get(key, 0) + kernel.traces
    return traces


def assert_metrics(expected: Mapping[str, float], actual: Mapping[str, float], *,
                   precision: str = 'fp32') -> None:
    for name in ('flow_loss', 'unweighted_flow_loss', 'q_loss', 'v_loss', 'grad_norm',
                 'shared_grad_norm', 'flow_count', 'q_count', 'v_count'):
        assert actual[name] == pytest.approx(expected[name],
            rel=.025 if precision == 'bf16' else 3e-4, abs=5e-6), name


def assert_parameter_update(expected: FlowIQLModel, actual: FlowIQLModel,
                            before: Mapping[str, NDArray[np.float32]],
                            actual_before: Mapping[str, NDArray[np.float32]], *,
                            precision: str = 'fp32') -> None:
    """Compare update deltas so large initial weights cannot hide a missing update."""
    reference, compiled = arrays(expected), arrays(actual)
    assert reference.keys() == compiled.keys() == before.keys() == actual_before.keys()
    for name, origin in before.items():
        delta = reference[name] - origin
        error = (compiled[name] - actual_before[name]) - delta
        rounding = np.linalg.norm(np.spacing(origin))
        relative = .03 if precision == 'bf16' else .002
        assert np.linalg.norm(error) <= relative * np.linalg.norm(delta) + rounding, name
        assert np.all(np.isfinite(compiled[name])), name


@pytest.mark.parametrize('stage', ['bc', 'mc', 'joint'])
@pytest.mark.parametrize('precision', ['fp32', 'bf16'])
def test_global_updates_match_off_and_reuse_graph_for_changed_payloads(
    stage: str, precision: str,
) -> None:
    eager, step, certificates = setup()
    compiled, _, _ = setup()
    dtype = mx.bfloat16 if precision == 'bf16' else mx.float32
    for model in (eager, compiled):
        model.policy.set_compute_dtype(dtype)
        model.policy.set_graph_options(2, True)
    configure_execution(eager, 'off')
    execution = configure_execution(compiled, 'global')
    eager_target = eager.make_q_target(rate=.2) if stage == 'joint' else None
    compiled_target = compiled.make_q_target(rate=.2) if stage == 'joint' else None
    eager_optimizer, compiled_optimizer = SGD(1e-3), SGD(1e-3)
    initial_traces: dict[str, int] | None = None
    target_traces: dict[str, int] | None = None
    first_loss = None
    for index, hp in enumerate((73, 999, 17)):
        current = changed_step(step, hp)
        batch = batches(current, changed_certificates(certificates, index * .37))
        before = arrays(eager)
        actual_before = arrays(compiled)
        expected = update(eager, [eager_optimizer], batch, stage=stage,
                          args=settings(), ema=eager_target)
        actual = update(compiled, [compiled_optimizer], batch, stage=stage,
                        args=settings(), ema=compiled_target)
        assert_metrics(expected, actual, precision=precision)
        assert_parameter_update(eager, compiled, before, actual_before, precision=precision)
        equal(eager.policy.training_key, compiled.policy.training_key)
        assert compiled.policy.weight_version == index + 1
        assert int(compiled_optimizer.step) == index + 1
        traces = global_traces(execution)
        expected_regions = {'trace/bounded_chunk/forward'}
        if stage != 'mc':
            expected_regions |= {'trace/bounded_chunk/vjp',
                                 'flow/bounded_flow/forward', 'flow/bounded_flow/vjp'}
        assert {name for name in traces if not name.startswith('scene/')} == expected_regions
        assert 'scene/scene_core/forward' in traces
        assert not any(name.startswith('scene/fields/') for name in traces)
        assert ('scene/scene_core/vjp' in traces) == (stage != 'mc')
        if initial_traces is None:
            initial_traces = traces
        else:
            assert traces == initial_traces
        if first_loss is None:
            first_loss = actual['flow_loss'] if stage == 'bc' else actual['v_loss']
        elif index == 2:
            assert (actual['flow_loss'] if stage == 'bc' else actual['v_loss']) != pytest.approx(
                first_loss, rel=1e-5, abs=1e-7)
        if eager_target is not None and compiled_target is not None:
            equal(eager_target.parameter_arrays(), compiled_target.parameter_arrays())
            assert compiled_target.update_count == index + 1
            target_execution = execution_for(compiled_target.target)
            assert target_execution is not None
            current_target_traces = global_traces(target_execution)
            assert 'scene/scene_core/forward' in current_target_traces
            assert 'trace/bounded_chunk/forward' in current_target_traces
            assert all(name.endswith('/forward') for name in current_target_traces)
            if target_traces is None:
                target_traces = current_target_traces
            else:
                assert current_target_traces == target_traces


def test_global_stage_switch_updates_only_owned_parameters_and_commits_ema() -> None:
    eager, step, certificates = setup()
    compiled, _, _ = setup()
    for model in (eager, compiled):
        model.policy.set_graph_options(2, True)
    configure_execution(eager, 'off')
    execution = configure_execution(compiled, 'global')
    eager_optimizer = AdamW(1e-3, weight_decay=.01)
    compiled_optimizer = AdamW(1e-3, weight_decay=.01)
    initial_parameters = arrays(eager)
    eager_target = compiled_target = None
    previous_kernel = None
    previous_stage = None
    for index, stage in enumerate(('bc', 'mc', 'joint', 'joint')):
        if stage == 'joint' and eager_target is None:
            eager_target, compiled_target = eager.make_q_target(rate=.2), compiled.make_q_target(rate=.2)
        before = arrays(eager)
        owned_before = arrays(compiled)
        eager_target_before = {} if eager_target is None else arrays(eager_target.target)
        target_before = ({} if compiled_target is None else
                         {name: np.asarray(value).copy()
                          for name, value in compiled_target.parameter_arrays().items()})
        batch = batches(changed_step(step, 101 + index), certificates)
        expected = update(eager, [eager_optimizer], batch, stage=stage,
                          args=settings(), ema=eager_target)
        actual = update(compiled, [compiled_optimizer], batch, stage=stage,
                        args=settings(), ema=compiled_target)
        assert_metrics(expected, actual)
        assert_parameter_update(eager, compiled, before, owned_before)
        after = arrays(compiled)
        changed = {name for name in owned_before
                   if not np.array_equal(owned_before[name], after[name])}
        critics = ('q_head.', 'policy.value_head.', 'policy.q_action_encoder.')
        if stage == 'mc':
            assert changed and all(name.startswith(critics) for name in changed)
            assert actual['shared_grad_norm'] == 0
        else:
            assert any(name.startswith('policy.scene.') for name in changed)
            assert any(name.startswith('policy.trace.') for name in changed)
            assert any(name.startswith('policy.flow.') for name in changed)
            if stage == 'bc':
                assert not any(name.startswith(critics) for name in changed)
            else:
                assert any(name.startswith('q_head.') for name in changed)
        kernel = execution._kernels[(id(compiled.policy.trace), 'trace', 'bounded_chunk/forward')]
        if previous_stage == stage:
            assert kernel is previous_kernel
        elif previous_kernel is not None:
            assert kernel is not previous_kernel
        previous_kernel, previous_stage = kernel, stage
        if eager_target is not None and compiled_target is not None:
            assert compiled_target.update_count == index - 1
            for name, value in compiled_target.parameter_arrays().items():
                np.testing.assert_allclose(np.asarray(value), .8 * target_before[name] + .2 * after[name],
                                           atol=3e-6, rtol=3e-5, err_msg=name)
            assert_parameter_update(eager_target.target, compiled_target.target,
                                    eager_target_before, target_before)
            expected_target, actual_target = arrays(eager_target.target), arrays(compiled_target.target)
            for name, reference in expected_target.items():
                accumulated = reference - initial_parameters[name]
                rounding = np.linalg.norm(np.spacing(initial_parameters[name]))
                assert np.linalg.norm(actual_target[name] - reference) <= (
                    .002 * np.linalg.norm(accumulated) + rounding), name
    assert compiled.policy.weight_version == int(compiled_optimizer.step) == 4
    equal(eager.policy.training_key, compiled.policy.training_key)
    equal(eager_optimizer.state, compiled_optimizer.state)


@pytest.mark.parametrize('stage', ['bc', 'mc', 'joint'])
def test_global_checkpoint_restore_reproduces_next_update_with_a_warm_cache(
    tmp_path: Path, stage: str,
) -> None:
    args, inputs = fixture(tmp_path)
    args.compile_mode = 'global'
    initialize_runtime(args)
    model = FlowIQLModel(inputs.vocabulary, model_config(args), seed=args.seed + 1)
    configure_model_runtime(model, args)
    optimizers = build_optimizers(model, args, output_heads=model.optimizer_output_heads(), total_steps=5)
    schedules = build_schedulers(optimizers, args, 5)
    data = bind_data(args, inputs, run_hashes=('closed', 'unknown'))
    batch: list[Batch] = [([inputs.trajectories[0]], data.certificates[:1])]
    target = model.make_q_target(rate=args.iql_ema_rate) if stage == 'joint' else None
    update(model, optimizers, batch, stage=stage, args=args, ema=target)
    position = ('bc', 'mc', 'joint').index(stage)
    progress = Progress(stage_index=position, global_updates=1, update_index=1,
                        completed_stages=list(('bc', 'mc', 'joint')[:position]))
    path = tmp_path / 'global-next-update.safetensors'
    save_training_state(path, _signature(args, inputs, data, inputs.train), progress,
                        model, optimizers, schedules, ema=target)
    expected = update(model, optimizers, batch, stage=stage, args=args, ema=target)

    # Trace with different weights before loading, so a stale captured parameter
    # tree cannot pass merely because restoration built a fresh callable.
    mx.random.seed(args.seed + 77)
    restored = FlowIQLModel(inputs.vocabulary, model_config(args), seed=args.seed + 1)
    configure_model_runtime(restored, args)
    restored_optimizers = build_optimizers(restored, args,
        output_heads=restored.optimizer_output_heads(), total_steps=5)
    restored_schedules = build_schedulers(restored_optimizers, args, 5)
    warm_target = restored.make_q_target(rate=args.iql_ema_rate) if stage == 'joint' else None
    update(restored, restored_optimizers, batch, stage=stage, args=args, ema=warm_target)
    execution = execution_for(restored)
    assert execution is not None and 'trace/bounded_chunk/forward' in global_traces(execution)
    saved = load_checkpoint(path)
    resumed, restored_target = restore_training_state(saved, restored, restored_optimizers,
                                                      restored_schedules, args=args)
    assert resumed.stage == stage and resumed.global_updates == 1
    actual = update(restored, restored_optimizers, batch, stage=stage, args=args, ema=restored_target)
    assert_metrics(expected, actual)
    equal(model.parameter_arrays(), restored.parameter_arrays())
    equal(optimizers[0].state, restored_optimizers[0].state)
    equal(model.policy.training_key, restored.policy.training_key)
    assert model.policy.weight_version == restored.policy.weight_version == 2
    if target is not None and restored_target is not None:
        equal(target.parameter_arrays(), restored_target.parameter_arrays())
        assert target.metadata() == restored_target.metadata()
