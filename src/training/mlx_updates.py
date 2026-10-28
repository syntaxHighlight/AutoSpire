"""Native optimizer commit shared by BC and Flow/IQL.

Failures stop training. The workflow keeps the last complete checkpoint rather
than attempting an in-memory transaction across optimizer and EMA updates.
"""

from typing import TypeVar

import mlx.core as mx
from mlx.nn.layers.base import Module
from mlx.optimizers.optimizers import Optimizer

from policy.iql import QTargetEMA

ModelT = TypeVar('ModelT', bound=Module)


def apply_update(model: ModelT, optimizer: Optimizer, gradients: dict[str, object], *,
                 ema: QTargetEMA[ModelT] | None = None) -> None:
    """Apply FP32 gradients without snapshots or repeated full-state scans.

    Loss and global gradient norm are checked by the caller. Optimizer output
    and internal state are not exhaustively checked at every update. Static
    configuration, initialization and precision checks belong to stage entry.
    """
    parameters = model.parameters()  # type: ignore[no-untyped-call]
    candidates = optimizer.apply_gradients(gradients, parameters)
    mx.eval(candidates, optimizer.state)
    model.update(candidates)
    if ema is not None:
        ema.update(model, optimizer_step_succeeded=True)
        mx.eval(ema.target.parameters())  # type: ignore[no-untyped-call]
