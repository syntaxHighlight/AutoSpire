"""Complete-action critic readouts and composable MC/IQL numerical objectives.

Scene/Trace and complete-action encoding belong to the caller. The target Q
path is an EMA copy; next_values are the online V evaluated before the update.
"""

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Generic, Self, TypeVar

import torch
from torch import Tensor, nn

from policy.complete_action import SwiGLU


@dataclass(frozen=True)
class TwinQPrediction:
    q1: Tensor
    q2: Tensor

    @property
    def minimum(self) -> Tensor:
        return torch.minimum(self.q1, self.q2)


class TwinQHead(nn.Module):
    """Independent readouts of shared state and complete-action representations."""

    def __init__(self, state_dimension: int, action_dimension: int,
                 hidden_dimension: int | None = None) -> None:
        super().__init__()
        hidden_dimension = state_dimension if hidden_dimension is None else hidden_dimension
        if min(state_dimension, action_dimension, hidden_dimension) <= 0:
            raise ValueError('Q head dimensions must be positive')
        self.state_dimension = state_dimension
        self.action_dimension = action_dimension
        self.q1 = nn.Sequential(nn.Linear(state_dimension + action_dimension, hidden_dimension),
                                SwiGLU(hidden_dimension), nn.Linear(hidden_dimension, 1))
        self.q2 = nn.Sequential(nn.Linear(state_dimension + action_dimension, hidden_dimension),
                                SwiGLU(hidden_dimension), nn.Linear(hidden_dimension, 1))

    def forward(self, states: Tensor, complete_actions: Tensor) -> TwinQPrediction:
        if (states.ndim != 2 or complete_actions.ndim != 2
                or states.shape[0] != complete_actions.shape[0]
                or states.shape[1] != self.state_dimension
                or complete_actions.shape[1] != self.action_dimension):
            raise ValueError('Q inputs must be aligned state and complete-action matrices')
        combined = torch.cat((states, complete_actions), dim=-1)
        q1: Tensor = self.q1(combined).squeeze(-1)
        q2: Tensor = self.q2(combined).squeeze(-1)
        return TwinQPrediction(q1, q2)


@dataclass(frozen=True)
class LossTerm:
    """An unreduced numerator and its additive denominator across microbatches."""

    loss_sum: Tensor
    count: float

    def mean(self, global_count: float | None = None) -> Tensor:
        count = self.count if global_count is None else global_count
        if not math.isfinite(count) or count < 0:
            raise ValueError('loss denominator must be finite and nonnegative')
        if count == 0:
            if self.count != 0:
                raise ValueError('nonempty loss cannot have a zero denominator')
            return self.loss_sum
        return self.loss_sum / count


@dataclass(frozen=True)
class IQLLosses:
    q: LossTerm
    v: LossTerm
    td_targets: Tensor
    value_targets: Tensor
    advantage_weights: Tensor
    valid: Tensor


@dataclass(frozen=True)
class MCLosses:
    q: LossTerm
    v: LossTerm
    valid_count: int


def _vectors(reference: Tensor, **vectors: Tensor) -> None:
    if reference.ndim != 1 or not reference.is_floating_point():
        raise ValueError('Q predictions must be floating vectors')
    for name, value in vectors.items():
        if value.shape != reference.shape or value.device != reference.device:
            raise ValueError(f'{name} must match the prediction shape and device')
        if not value.is_floating_point():
            raise ValueError(f'{name} must be floating point')


def _mask(reference: Tensor, name: str, value: Tensor) -> None:
    if value.shape != reference.shape or value.device != reference.device or value.dtype != torch.bool:
        raise ValueError(f'{name} must be a boolean vector matching predictions')


def _finite(name: str, value: Tensor) -> None:
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f'nonfinite {name}')


def _finite_many(named_values: Sequence[tuple[str, Tensor]]) -> None:
    # One host synchronization per device on the successful path. Only a
    # failure pays for individual checks to identify the originating field.
    groups: dict[torch.device, list[tuple[str, Tensor]]] = {}
    for name, value in named_values:
        groups.setdefault(value.device, []).append((name, value))
    for group in groups.values():
        finite = torch.stack([torch.isfinite(value).all() for _, value in group]).all()
        if not bool(finite):
            for name, value in group:
                _finite(name, value)


def _precision(value: Tensor) -> Tensor:
    return value.float() if value.dtype in (torch.float16, torch.bfloat16) else value


def mc_losses(
    q1: Tensor, q2: Tensor, values: Tensor, returns: Tensor, *, valid: Tensor,
    trajectory_lengths: Tensor,
) -> MCLosses:
    """Initialize Q/V from closed returns, averaging decisions then trajectories.

    trajectory_lengths is each decision's full number of valid decisions in its
    trajectory, even when that trajectory spans microbatches. The denominator is
    additive trajectory mass (sum of reciprocal lengths), possibly fractional
    in one microbatch. Aggregate denominators before backward for equal weighting.
    The caller certifies that valid rows belong to genuine closed trajectories.
    """
    _vectors(q1, q2=q2, values=values, returns=returns)
    _mask(q1, 'valid', valid)
    if (trajectory_lengths.shape != q1.shape or trajectory_lengths.device != q1.device
            or trajectory_lengths.dtype not in (torch.int32, torch.int64)):
        raise ValueError('trajectory lengths must be integer vectors matching predictions')
    lengths = trajectory_lengths[valid]
    if bool((lengths <= 0).any()):
        raise ValueError('valid MC decisions need positive trajectory lengths')
    _finite_many([(name, tensor[valid]) for name, tensor in (
        ('Q1 predictions', q1), ('Q2 predictions', q2), ('V predictions', values),
        ('MC return', returns))])
    target = _precision(returns[valid]).detach()
    weights = 1 / lengths.to(dtype=target.dtype)
    q_sum = (((_precision(q1[valid]) - target).square()
              + (_precision(q2[valid]) - target).square()) * weights).sum()
    v_sum = ((_precision(values[valid]) - target).square() * weights).sum()
    _finite_many([('MC Q loss', q_sum), ('MC V loss', v_sum)])
    # Preserve additive trajectory mass in CPU FP64: MPS cannot materialize
    # float64 tensors. The loss and its gradients remain on the original device.
    count = float(weights.detach().cpu().double().sum().item())
    return MCLosses(LossTerm(q_sum, count), LossTerm(v_sum, count), int(valid.sum().item()))


def iql_losses(
    q1: Tensor, q2: Tensor, values: Tensor, *, rewards: Tensor, next_values: Tensor,
    target_q1: Tensor, target_q2: Tensor, td_valid: Tensor, terminated: Tensor,
    has_successor: Tensor, tau: float = 0.7, gamma: float = 1.0,
    temperature: float = 1.0, advantage_min: float = 0.2, advantage_max: float = 5.0,
) -> IQLLosses:
    """Fit Q to actual reward + detached online next-V and V to target min-Q.

    td_valid certifies continuity and observed reward. Nonterminal rows also
    require a genuine successor decision, including at a truncated boundary.
    Unknown rows have zero loss and unit policy weight, even with NaN placeholders.
    Q's numerator sums both squared errors; V uses expectile squared error.
    Pass shared global counts to LossTerm.mean when accumulating microbatches.
    """
    if not math.isfinite(tau) or not 0 < tau < 1:
        raise ValueError('expectile tau must be finite and in (0, 1)')
    if not math.isfinite(gamma) or not 0 <= gamma <= 1:
        raise ValueError('discount must be finite and in [0, 1]')
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('advantage temperature must be finite and positive')
    if not (math.isfinite(advantage_min) and math.isfinite(advantage_max)
            and 0 < advantage_min <= advantage_max):
        raise ValueError('advantage bounds must be finite, positive and ordered')
    _vectors(q1, q2=q2, values=values, rewards=rewards, next_values=next_values,
             target_q1=target_q1, target_q2=target_q2)
    for name, mask in (('td_valid', td_valid), ('terminated', terminated),
                       ('has_successor', has_successor)):
        _mask(q1, name, mask)
    valid = td_valid & (terminated | has_successor)
    bootstrap = valid & ~terminated
    _finite_many([(name, tensor[valid]) for name, tensor in (
        ('Q1 predictions', q1), ('Q2 predictions', q2), ('V predictions', values),
        ('reward', rewards), ('target Q1', target_q1), ('target Q2', target_q2))]
        + [('next V', next_values[bootstrap])])
    with torch.no_grad():
        td_targets = torch.zeros_like(_precision(q1))
        td_targets[valid] = _precision(rewards[valid])
        td_targets[bootstrap] += gamma * _precision(next_values[bootstrap])
        value_targets = torch.zeros_like(td_targets)
        value_targets[valid] = torch.minimum(_precision(target_q1[valid]),
                                            _precision(target_q2[valid]))
        advantage_weights = torch.ones_like(td_targets)
        advantage = (value_targets[valid] - _precision(values[valid])) / temperature
        advantage_weights[valid] = advantage.clamp(math.log(advantage_min),
                                                   math.log(advantage_max)).exp()
    q_sum = ((_precision(q1[valid]) - td_targets[valid]).square()
             + (_precision(q2[valid]) - td_targets[valid]).square()).sum()
    residual = value_targets[valid] - _precision(values[valid])
    v_sum = (torch.where(residual >= 0, tau, 1 - tau) * residual.square()).sum()
    _finite_many([('TD target', td_targets[valid]), ('Q loss', q_sum), ('V loss', v_sum)])
    count = float(valid.sum().item())
    return IQLLosses(LossTerm(q_sum, count), LossTerm(v_sum, count), td_targets,
                     value_targets, advantage_weights, valid)


ModelT = TypeVar('ModelT', bound=nn.Module)


class QTargetEMA(nn.Module, Generic[ModelT]):
    """A frozen, pruned model preserving the original model's Q forward methods.

    The factory must construct a fresh, unconfigured model of the same shape.
    Configure the target's runtime independently *after* construction: compiled
    online closures/dispatchers must never be copied into the target. Only chosen
    module subtrees and explicitly named root parameters/buffers persist. Omitted
    modules are None; target forwards must only use the declared full Q path.
    No optimizer is created or copied. The caller runs target forwards in no_grad.
    """

    def __init__(
        self, online: ModelT, *, factory: Callable[[], ModelT], module_paths: Sequence[str],
        parameter_names: Sequence[str] = (), buffer_names: Sequence[str] = (), rate: float = 0.005,
    ) -> None:
        super().__init__()
        if not math.isfinite(rate) or not 0 < rate <= 1:
            raise ValueError('EMA rate must be finite and in (0, 1]')
        self.module_paths = tuple(module_paths)
        self.parameter_names = tuple(parameter_names)
        self.buffer_names = tuple(buffer_names)
        self.rate = rate
        self.update_count = 0
        if not self.module_paths and not self.parameter_names and not self.buffer_names:
            raise ValueError('EMA needs an explicit complete Q path')
        if any(not path for path in self.module_paths):
            raise ValueError('EMA module paths must name submodules, not the whole policy')
        for path in self.module_paths:
            online.get_submodule(path)
        for name in self.parameter_names:
            online.get_parameter(name)
        for name in self.buffer_names:
            online.get_buffer(name)
        target = factory()
        if target is online:
            raise ValueError('EMA factory must construct an independent model')
        self._prune(target)
        # Clone registered tensors directly to preserve mixed precision, device,
        # parameter aliases, and nonpersistent buffers without online closures.
        copies: dict[int, Tensor] = {}
        source_values: list[tuple[str, Tensor]] = []
        for is_parameter, destinations, sources in (
            (True, list(target.named_parameters(remove_duplicate=False)),
             dict(online.named_parameters(remove_duplicate=False))),
            (False, list(target.named_buffers(remove_duplicate=False)),
             dict(online.named_buffers(remove_duplicate=False))),
        ):
            for name, destination in destinations:
                source = sources.get(name)
                if source is None or source.shape != destination.shape:
                    raise ValueError(f'EMA factory shape differs for {name}')
                source_values.append((f'EMA source {name}', source))
                if id(source) not in copies:
                    clone = source.detach().clone()
                    copies[id(source)] = nn.Parameter(clone, requires_grad=False) if (
                        is_parameter) else clone
                parent, _, leaf = name.rpartition('.')
                setattr(target.get_submodule(parent), leaf, copies[id(source)])
        _finite_many(source_values)
        self.target = target.requires_grad_(False)
        self.train(False)

    def _selected(self, name: str, explicit: tuple[str, ...]) -> bool:
        return name in explicit or any(name.startswith(path + '.') for path in self.module_paths)

    def _prune(self, target: ModelT) -> None:
        for path in self.module_paths:
            target.get_submodule(path)
        for name in self.parameter_names:
            target.get_parameter(name)
        for name in self.buffer_names:
            target.get_buffer(name)
        for name, _ in list(target.named_parameters()):
            if not self._selected(name, self.parameter_names):
                parent, _, leaf = name.rpartition('.')
                target.get_submodule(parent).register_parameter(leaf, None)
        for name, _ in list(target.named_buffers()):
            if not self._selected(name, self.buffer_names):
                parent, _, leaf = name.rpartition('.')
                target.get_submodule(parent).register_buffer(leaf, None)
        for name, _ in list(target.named_modules())[::-1]:
            if name and not any(name == path or name.startswith(path + '.')
                                or path.startswith(name + '.') for path in self.module_paths):
                # A module ancestor of an explicit parameter/buffer is also
                # retained, even if no whole subtree was selected.
                if any(item.startswith(name + '.') for item in
                       self.parameter_names + self.buffer_names):
                    continue
                parent, _, leaf = name.rpartition('.')
                setattr(target.get_submodule(parent), leaf, None)

    def target_module(self, path: str) -> nn.Module:
        return self.target.get_submodule(path)

    def train(self, mode: bool = True) -> Self:
        # Target dropout/checkpoint behavior must not follow the online model.
        super().train(False)
        return self

    def get_extra_state(self) -> dict[str, object]:
        return {'module_paths': self.module_paths, 'parameter_names': self.parameter_names,
                'buffer_names': self.buffer_names, 'rate': self.rate,
                'update_count': self.update_count}

    def set_extra_state(self, state: object) -> None:
        if not isinstance(state, dict):
            raise ValueError('invalid EMA checkpoint metadata')
        if (state.get('module_paths') != self.module_paths
                or state.get('parameter_names') != self.parameter_names
                or state.get('buffer_names') != self.buffer_names):
            raise ValueError('EMA checkpoint Q path differs')
        rate, count = state.get('rate'), state.get('update_count')
        if (not isinstance(rate, (float, int)) or not math.isfinite(rate) or not 0 < rate <= 1
                or not isinstance(count, int) or count < 0):
            raise ValueError('invalid EMA checkpoint rate or update count')
        self.rate, self.update_count = float(rate), count

    def _sources(self, online: ModelT) -> list[tuple[Tensor, Tensor, bool]]:
        online_parameters = dict(online.named_parameters(remove_duplicate=False))
        online_buffers = dict(online.named_buffers(remove_duplicate=False))
        tensors = []
        for is_parameter, targets, sources in (
            (True, self.target.named_parameters(), online_parameters),
            (False, self.target.named_buffers(), online_buffers),
        ):
            for name, target in targets:
                source = sources.get(name)
                if (source is None or source.shape != target.shape or source.dtype != target.dtype
                        or source.device != target.device):
                    raise ValueError(f'EMA source state differs for {name}')
                tensors.append((target, source, is_parameter))
        _finite_many([(f'EMA source {index}', source) for index, (_, source, _) in enumerate(tensors)]
                     + [(f'EMA target {index}', target)
                        for index, (target, _, _) in enumerate(tensors)])
        return tensors

    @torch.no_grad()
    def synchronize(self, online: ModelT) -> None:
        """Copy the complete Q path after MC initialization, before IQL starts."""
        for target, source, _ in self._sources(online):
            target.copy_(source)

    @torch.no_grad()
    def update(self, online: ModelT, *, optimizer_step_succeeded: bool) -> None:
        """Advance exactly once after a successful online optimizer update."""
        if not optimizer_step_succeeded:
            return
        updates = []
        for target, source, is_parameter in self._sources(online):
            value = target * (1 - self.rate) + source * self.rate if is_parameter else source
            updates.append((target, value))
        _finite_many([('EMA update', value) for _, value in updates])
        for target, value in updates:
            target.copy_(value)
        self.update_count += 1
