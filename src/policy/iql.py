"""Native MLX complete-action critics and additive MC/IQL objectives."""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

import mlx.core as mx
from mlx.nn.layers.activations import silu
from mlx.nn.layers.base import Module
from mlx.nn.layers.linear import Linear
from mlx.utils import tree_flatten


@dataclass(frozen=True)
class TwinQPrediction:
    q1: mx.array
    q2: mx.array

    @property
    def minimum(self) -> mx.array:
        return mx.minimum(self.q1, self.q2)


class ValueHead(Module):
    """FP32 scalar readout with one compact nonlinear hidden layer."""
    def __init__(self, dimension: int, hidden: int | None = None) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # Native Module lacks annotations.
        hidden = 256 if hidden is None else hidden
        if min(dimension, hidden) <= 0:
            raise ValueError('value head dimensions must be positive')
        self.input = Linear(dimension, hidden)
        self.output = Linear(hidden, 1)

    def __call__(self, states: mx.array) -> mx.array:
        return self.output(silu(self.input(states.astype(mx.float32)))).squeeze(-1)


class TwinQHead(Module):
    """Independent readouts sharing only state and complete-action features."""
    def __init__(self, state_dimension: int, action_dimension: int,
                 hidden_dimension: int | None = None) -> None:
        super().__init__()  # type: ignore[no-untyped-call]  # Native Module lacks annotations.
        hidden = 256 if hidden_dimension is None else hidden_dimension
        if min(state_dimension, action_dimension, hidden) <= 0:
            raise ValueError('Q head dimensions must be positive')
        self.state_dimension = state_dimension
        self.action_dimension = action_dimension
        self.q1 = ValueHead(state_dimension + action_dimension, hidden)
        self.q2 = ValueHead(state_dimension + action_dimension, hidden)

    def __call__(self, states: mx.array, actions: mx.array) -> TwinQPrediction:
        if (states.ndim != 2 or actions.ndim != 2 or states.shape[0] != actions.shape[0]
                or states.shape[1] != self.state_dimension or actions.shape[1] != self.action_dimension):
            raise ValueError('Q inputs must be aligned state and complete-action matrices')
        combined = mx.concatenate([states, actions], axis=-1)
        return TwinQPrediction(self.q1(combined), self.q2(combined))


@dataclass(frozen=True)
class LossTerm:
    loss_sum: mx.array
    count: float | mx.array

    def mean(self, global_count: float | mx.array | None = None) -> mx.array:
        count = self.count if global_count is None else global_count
        if isinstance(count, (float, int)):
            if not math.isfinite(count) or count < 0:
                raise ValueError('loss denominator must be finite and nonnegative')
            return self.loss_sum / (count if count else 1.)
        return self.loss_sum / mx.where(count > 0, count, 1.)


@dataclass(frozen=True)
class IQLLosses:
    q: LossTerm
    v: LossTerm
    td_targets: mx.array
    value_targets: mx.array
    advantage_weights: mx.array
    valid: mx.array


@dataclass(frozen=True)
class MCLosses:
    q: LossTerm
    v: LossTerm
    valid_count: int | mx.array


def _vectors(reference: mx.array, **vectors: mx.array) -> None:
    for name, value in (('Q1 predictions', reference), *vectors.items()):
        if value.ndim != 1 or value.shape != reference.shape or not mx.issubdtype(value.dtype, mx.floating):
            raise ValueError(f'{name} must be a matching floating vector')


def _mask(reference: mx.array, name: str, value: mx.array) -> None:
    if value.shape != reference.shape or value.dtype != mx.bool_:
        raise ValueError(f'{name} must be a matching boolean vector')


def finite_many(values: Sequence[tuple[str, mx.array]]) -> None:
    """Validate evaluated arithmetic before callers commit any mutable state."""
    if not values:
        return
    if not bool(mx.all(mx.stack([mx.all(mx.isfinite(value)) for _, value in values]))):
        for name, value in values:
            if not bool(mx.all(mx.isfinite(value))):
                raise ValueError(f'nonfinite {name}')


def _active(value: mx.array, valid: mx.array) -> mx.array:
    # Mask before arithmetic: unknown rows may contain NaNs and must have zero
    # gradients as well as zero loss. Boolean advanced indexing is not required.
    return mx.where(valid, value.astype(mx.float32), 0.)


def mc_losses(q1: mx.array, q2: mx.array, values: mx.array, returns: mx.array, *,
              valid: mx.array, trajectory_lengths: mx.array,
              count: float | mx.array | None = None, valid_count: int | None = None) -> MCLosses:
    """Average decisions within each certified closed trajectory, then trajectories."""
    _vectors(q1, q2=q2, values=values, returns=returns)
    _mask(q1, 'valid', valid)
    if trajectory_lengths.shape != q1.shape or trajectory_lengths.dtype not in (mx.int32, mx.int64):
        raise ValueError('trajectory lengths must be matching integer vectors')
    predictions = [_active(value, valid) for value in (q1, q2, values, returns)]
    first, second, baseline, target = predictions
    target = mx.stop_gradient(target)
    weights = mx.where(valid, 1. / mx.maximum(trajectory_lengths, 1), 0.)
    q_sum = (((first - target).square() + (second - target).square()) * weights).sum()
    v_sum = ((baseline - target).square() * weights).sum()
    mass = weights.sum() if count is None else count
    active_count = valid.sum() if valid_count is None else valid_count
    return MCLosses(LossTerm(q_sum, mass), LossTerm(v_sum, mass), active_count)


def validate_iql_options(*, tau: float, gamma: float, temperature: float,
                         advantage_min: float, advantage_max: float) -> None:
    """Validate static objective settings before preparing differentiated work."""
    if not math.isfinite(tau) or not 0 < tau < 1:
        raise ValueError('expectile tau must be finite and in (0, 1)')
    if not math.isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError('discount must be finite and in [0, 1]')
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('advantage temperature must be finite and positive')
    if not (math.isfinite(advantage_min) and math.isfinite(advantage_max) and 0 < advantage_min <= advantage_max):
        raise ValueError('advantage bounds must be finite, positive and ordered')


def iql_losses(q1: mx.array, q2: mx.array, values: mx.array, *, rewards: mx.array,
               next_values: mx.array, target_q1: mx.array, target_q2: mx.array,
               td_valid: mx.array, terminated: mx.array, has_successor: mx.array,
               tau: float | mx.array = .7, gamma: float | mx.array = 1.,
               temperature: float | mx.array = 1., advantage_min: float | mx.array = .2,
               advantage_max: float | mx.array = 5.,
               count: float | mx.array | None = None) -> IQLLosses:
    _vectors(q1, q2=q2, values=values, rewards=rewards, next_values=next_values,
             target_q1=target_q1, target_q2=target_q2)
    for name, mask in (('td_valid', td_valid), ('terminated', terminated), ('has_successor', has_successor)):
        _mask(q1, name, mask)
    valid = td_valid & (terminated | has_successor)
    bootstrap = valid & ~terminated
    first, second, baseline, reward, target1, target2 = [
        _active(value, valid) for value in (q1, q2, values, rewards, target_q1, target_q2)]
    successor = _active(next_values, bootstrap)
    td_targets = mx.stop_gradient(reward + gamma * successor)
    value_targets = mx.stop_gradient(mx.minimum(target1, target2))
    # Array-valued options belong to compiled runtime inputs; validation stays
    # at the caller's configuration boundary and never reads a tracer on CPU.
    log_min = math.log(advantage_min) if isinstance(advantage_min, (float, int)) else mx.log(advantage_min)
    log_max = math.log(advantage_max) if isinstance(advantage_max, (float, int)) else mx.log(advantage_max)
    weights = mx.exp(mx.clip((value_targets - baseline) / temperature, log_min, log_max))
    advantage_weights = mx.stop_gradient(mx.where(valid, weights, 1.))
    q_sum = ((first - td_targets).square() + (second - td_targets).square()).sum()
    residual = value_targets - baseline
    v_sum = (mx.where(residual >= 0, tau, 1 - tau) * residual.square()).sum()
    mass = valid.sum() if count is None else count
    return IQLLosses(LossTerm(q_sum, mass), LossTerm(v_sum, mass), td_targets,
                     value_targets, advantage_weights, valid)


ModelT = TypeVar('ModelT', bound=Module)


def parameter_arrays(model: Module) -> dict[str, mx.array]:
    flattened: list[tuple[str, mx.array]] = []
    tree_flatten(model.parameters(), destination=flattened)  # type: ignore[no-untyped-call]
    return dict(flattened)


class QTargetEMA(Generic[ModelT]):
    """Independent frozen full Q feature path; actor/V weights are absent."""
    def __init__(self, online: ModelT, *, factory: Callable[[], ModelT],
                 module_paths: Sequence[str], rate: float = .005) -> None:
        if not math.isfinite(rate) or not 0 < rate <= 1:
            raise ValueError('EMA rate must be finite and in (0, 1]')
        self.module_paths = tuple(module_paths)
        if not self.module_paths or any(not path for path in self.module_paths):
            raise ValueError('EMA needs an explicit complete Q path')
        self.rate = rate
        self.update_count = 0
        self.target = factory()
        if self.target is online:
            raise ValueError('EMA factory must construct an independent model')
        def prune(module: Module, prefix: str = '') -> None:
            for name, value in list(module.items()):
                path = prefix + name
                selected = any(path == root or path.startswith(root + '.') for root in self.module_paths)
                ancestor = any(root.startswith(path + '.') for root in self.module_paths)
                if isinstance(value, Module):
                    if not selected and not ancestor:
                        del module[name]
                    elif not selected:
                        prune(value, path + '.')
                elif isinstance(value, mx.array) and not selected:
                    del module[name]
        prune(self.target)
        self.target.freeze()
        self.target.eval()
        self.synchronize(online)

    def parameter_arrays(self) -> dict[str, mx.array]:
        return parameter_arrays(self.target)

    def metadata(self) -> dict[str, object]:
        return dict(module_paths=self.module_paths, rate=self.rate, update_count=self.update_count)

    def restore_metadata(self, metadata: object) -> None:
        if not isinstance(metadata, dict) or metadata.get('module_paths') != self.module_paths:
            raise ValueError('EMA checkpoint Q path differs')
        rate, count = metadata.get('rate'), metadata.get('update_count')
        if (not isinstance(rate, (float, int)) or not math.isfinite(rate) or not 0 < rate <= 1
                or type(count) is not int or not isinstance(count, int) or count < 0):
            raise ValueError('invalid EMA checkpoint rate or update count')
        self.rate, self.update_count = float(rate), count

    def candidates(self, online: ModelT, *, synchronize: bool = False) -> dict[str, mx.array]:
        sources = parameter_arrays(online)
        result = {}
        for name, target in self.parameter_arrays().items():
            source = sources.get(name)
            if source is None or source.shape != target.shape:
                raise ValueError(f'EMA source state differs for {name}')
            source = source.astype(mx.float32)
            result[name] = mx.stop_gradient(source if synchronize else
                target.astype(mx.float32) * (1 - self.rate) + source * self.rate)
        if synchronize:
            finite_many([(f'EMA initialization {name}', value) for name, value in result.items()])
        return result

    def commit(self, candidates: dict[str, mx.array], *, advance: bool) -> None:
        self.target.load_weights(list(candidates.items()), strict=True)
        if advance:
            self.update_count += 1

    def synchronize(self, online: ModelT) -> None:
        self.commit(self.candidates(online, synchronize=True), advance=False)

    def update(self, online: ModelT, *, optimizer_step_succeeded: bool) -> None:
        if optimizer_step_succeeded:
            self.commit(self.candidates(online), advance=True)
