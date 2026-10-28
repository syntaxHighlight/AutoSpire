"""Small compatibility adapter around MLX's maintained Muon implementation."""

import math
from collections.abc import Callable

import mlx.core as mx
from mlx.optimizers.optimizers import Muon


class DecoupledMuon(Muon):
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
