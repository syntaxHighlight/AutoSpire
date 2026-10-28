"""Stage-aware adapters around maintained native MLX optimizer updates.

Use these concrete optimizers directly or inside native MultiOptimizer role
filters. Omit frozen leaves from the gradient tree; zero gradients are updates.
Initialization is optional and incremental, and apply_gradients keeps MLX's
contract of returning only the gradient-shaped tree. Native update(model, grads)
merges those changed leaves into the model.

Persist the complete native state tree, including per-parameter AdamW updates.
Restore it after constructing the same optimizer configuration and schedules;
there is no conversion from the former optimizer format.
"""

import math
from collections.abc import Callable

import mlx.core as mx
from mlx.optimizers.optimizers import AdamW, Muon, Optimizer


class _IncrementalState(Optimizer):
    """Extend native leaf state without discarding previously updated parameters."""

    def _init_missing(self, parameters: object, state: object) -> object:
        if isinstance(parameters, (list, tuple)):
            if not isinstance(state, (list, tuple, dict)) or isinstance(state, dict) and state:
                raise ValueError('optimizer state sequence mismatch')
            items = list(state)
            items.extend({} for _ in range(len(parameters) - len(items)))
            for index, value in enumerate(parameters):
                items[index] = self._init_missing(value, items[index])
            return type(parameters)(items)
        if not isinstance(state, dict):
            raise ValueError('optimizer state mapping mismatch')
        if isinstance(parameters, dict):
            for key, value in parameters.items():
                state[key] = self._init_missing(value, state.get(key, {}))
        elif isinstance(parameters, mx.array):
            if not state:
                self.init_single(parameters, state)
        else:
            raise ValueError('optimizer parameters must be arrays in a dict/list/tuple tree')
        return state

    def init[T](self, parameters: dict[str, T]) -> None:
        self._init_missing(parameters, self.state)
        self._initialized = True

    def apply_gradients[G, P](self, gradients: dict[str, G], parameters: dict[str, P]) -> dict[str, G]:
        # Native Optimizer only initializes its first gradient tree. Later
        # stages can expose new leaves or list indices; initialize those only.
        self.init(gradients)
        result: dict[str, G] = super().apply_gradients(gradients, parameters)
        return result


class DecoupledMuon(_IncrementalState, Muon):
    """Retain the configured decay/shape scaling; use native MLX orthogonalization.

    MLX 0.32.4 Muon couples decay into the gradient. The previous training
    contract decays parameters separately. Native MLX Newton–Schulz arithmetic
    follows the gradient dtype instead of forcing the former Torch BF16 path;
    this is a new optimizer format, not a legacy-state conversion.
    """

    def __init__(self, learning_rate: float | Callable[[mx.array], mx.array], *,
                 momentum: float = .95, weight_decay: float = .01,
                 adjust_lr_fn: str = 'original') -> None:
        if adjust_lr_fn not in {'original', 'match_rms_adamw'}:
            raise ValueError('unsupported Muon learning-rate adjustment')
        if not math.isfinite(weight_decay) or weight_decay < 0:
            raise ValueError('Muon weight decay must be finite and nonnegative')
        if not math.isfinite(momentum) or not 0 <= momentum < 1:
            raise ValueError('Muon momentum must be in [0, 1)')
        if isinstance(learning_rate, (float, int)) and (
                not math.isfinite(learning_rate) or learning_rate < 0):
            raise ValueError('Muon learning rate must be finite and nonnegative')
        super().__init__(learning_rate, momentum=momentum, weight_decay=0.)
        self.decoupled_weight_decay = weight_decay
        self.adjust_lr_fn = adjust_lr_fn

    def apply_single(self, gradient: mx.array, parameter: mx.array,
                     state: dict[str, mx.array]) -> mx.array:
        if parameter.ndim != 2 or gradient.shape != parameter.shape:
            raise ValueError('Muon requires matching matrix parameters and gradients')
        # Passing a zero parameter obtains the native update without subtracting
        # nearly equal parameter arrays. Native weight_decay is deliberately zero.
        delta: mx.array = super().apply_single(gradient, mx.zeros_like(parameter), state)
        if self.adjust_lr_fn == 'match_rms_adamw':
            rows, columns = parameter.shape
            delta = delta * (.2 * max(rows, columns) ** .5 / max(1, rows / columns) ** .5)
        learning_rate: mx.array = self.learning_rate
        return parameter * (1 - learning_rate * self.decoupled_weight_decay) + delta


class PerParameterAdamW(_IncrementalState, AdamW):
    """Native AdamW with bias correction counted from each parameter's updates.

    ``state['step']`` still counts complete optimizer calls for the learning-rate
    schedule. Each parameter leaf stores ``updates`` alongside native ``m`` and
    ``v``; frozen parameters receive no update or decay and keep their state.
    """

    def __init__(self, learning_rate: float | Callable[[mx.array], mx.array], *,
                 betas: tuple[float, float] = (.9, .999), eps: float = 1e-8,
                 weight_decay: float = .01) -> None:
        self._parameter_step: mx.array | None = None
        super().__init__(learning_rate, betas=list(betas), eps=eps,
                         weight_decay=weight_decay, bias_correction=True)

    @property
    def step(self) -> mx.array:
        if self._parameter_step is not None:
            return self._parameter_step
        global_step: mx.array = super().step
        return global_step

    def init_single(self, parameter: mx.array, state: dict[str, mx.array]) -> None:
        super().init_single(parameter, state)
        state['updates'] = mx.array(0, dtype=mx.uint64)

    def apply_single(self, gradient: mx.array, parameter: mx.array,
                     state: dict[str, mx.array]) -> mx.array:
        parameter_step = state['updates'] + 1
        previous_step = self._parameter_step
        self._parameter_step = parameter_step
        try:
            result: mx.array = super().apply_single(gradient, parameter, state)
            state['updates'] = parameter_step
            return result
        finally:
            self._parameter_step = previous_step
