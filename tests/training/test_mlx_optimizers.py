"""Native optimizer lifecycle at stage boundaries, with FP32 update storage."""

import mlx.core as mx
import numpy as np
import pytest
from mlx.nn.layers.linear import Linear
from mlx.optimizers.optimizers import AdamW, Muon
from mlx.utils import tree_flatten


def flattened(tree: object) -> list[tuple[str, mx.array]]:
    leaves: list[tuple[str, mx.array]] = []
    tree_flatten(tree, destination=leaves)
    return leaves


@pytest.mark.parametrize('algorithm', ['adamw', 'muon'])
def test_stage_initialization_preserves_momentum_and_frozen_parameters(algorithm: str) -> None:
    model = Linear(2, 2)
    optimizer = AdamW(.01, weight_decay=.2) if algorithm == 'adamw' else Muon(.01)
    model.freeze(keys=['bias'])
    optimizer.init(model.trainable_parameters())  # type: ignore[no-untyped-call]
    optimizer.update(model, {'weight': mx.full((2, 2), .2)})
    before = np.asarray(model.weight).copy()
    state = {name: np.asarray(value).copy() for name, value in flattened(optimizer.state['weight'])}
    model.unfreeze(keys=['bias'])
    model.freeze(keys=['weight'])
    optimizer.init(model.trainable_parameters())  # type: ignore[no-untyped-call]
    optimizer.update(model, {'bias': mx.full((2,), .1)})
    np.testing.assert_array_equal(np.asarray(model.weight), before)
    for name, value in flattened(optimizer.state['weight']):
        np.testing.assert_array_equal(np.asarray(value), state[name])
    model.unfreeze()
    optimizer.init(model.trainable_parameters())  # type: ignore[no-untyped-call]
    optimizer.update(model, {'weight': mx.full((2, 2), .3), 'bias': mx.full((2,), .1)})
    assert not np.array_equal(np.asarray(model.weight), before)
    assert int(optimizer.step) == 3
    assert all(value.dtype == mx.float32 for _, value in flattened(optimizer.state)
               if mx.issubdtype(value.dtype, mx.floating))
