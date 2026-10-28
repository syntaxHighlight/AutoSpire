"""One transactional optimizer commit shared by BC and Flow/IQL."""

from typing import TypeVar

import mlx.core as mx
from mlx.nn.layers.base import Module
from mlx.optimizers.optimizers import Optimizer
from mlx.utils import tree_flatten, tree_map

from policy.iql import QTargetEMA, finite_many

ModelT = TypeVar('ModelT', bound=Module)


def apply_update(model: ModelT, optimizer: Optimizer, gradients: dict[str, object], *,
                 ema: QTargetEMA[ModelT] | None = None) -> None:
    """Roll back all mutable arrays when lazy evaluation or an optimizer fails.

    MLX arrays are immutable; copying the container tree preserves exact old
    arrays without another model allocation. Keys and weight versions are
    committed by the caller only after this transaction returns successfully.
    """
    parameters = model.parameters()  # type: ignore[no-untyped-call]
    state = tree_map(lambda value: value, optimizer.state)
    old_target = None if ema is None else ema.parameter_arrays()
    old_count = None if ema is None else ema.update_count
    try:
        candidates = optimizer.apply_gradients(gradients, parameters)
        # Clipping and optimizer scalar arithmetic can promote a BF16 leaf.
        # Preserve the model precision contract at the parameter commit seam;
        # optimizer moments retain their own native arithmetic precision.
        candidates = tree_map(lambda value, parameter: value.astype(parameter.dtype),
                              candidates, parameters)
        flattened: list[tuple[str, mx.array]] = []
        tree_flatten(optimizer.state, destination=flattened)
        candidate_arrays: list[tuple[str, mx.array]] = []
        tree_flatten(candidates, destination=candidate_arrays)
        mx.eval(candidates, optimizer.state)
        finite_many([(f'updated parameter {name}', value) for name, value in candidate_arrays]
                    + [(f'optimizer state {name}', value) for name, value in flattened])
        model.update(candidates)
        if ema is not None:
            ema.update(model, optimizer_step_succeeded=True)
    except BaseException:
        model.update(parameters)
        optimizer.state = state
        if ema is not None and old_target is not None and old_count is not None:
            ema.commit(old_target, advance=False)
            ema.update_count = old_count
        raise
