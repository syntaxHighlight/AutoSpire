from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import pytest

from autospire.history import DecisionRef
from autospire.mlx_model.geometry import plan_scene_packs, scene_geometry

if TYPE_CHECKING:
    from autospire.mlx_model.scene import SceneExecution


@dataclass(frozen=True)
class _Relation:
    source: int
    target: int
    kind: int


@dataclass(frozen=True)
class _ActionRelation:
    action_position: int
    scene_position: int
    role: int


@pytest.mark.metal
@pytest.mark.parametrize("execution", ["eager", "compiled"])
def test_scene_layer_entry_preserves_readouts_and_gradients(execution: SceneExecution) -> None:
    mx = pytest.importorskip("mlx.core")
    from mlx.utils import tree_flatten

    from autospire.mlx_model.scene import SceneTransformer

    mx.random.seed(140)
    model = SceneTransformer(width=16, heads=2, layers=4, precision="bfloat16")
    model.configure_execution(cache_entries=16, compact_relation_bias=True)
    view = model.action_view(mx.random.normal((5, 16)), mx.random.normal((2, 16)))
    relations = (_Relation(0, 1, 0), _Relation(0, 1, 1), _Relation(3, 0, 1))
    plan = plan_scene_packs((scene_geometry(2, 5, 3, relations),), compact_relation_bias=True)
    prepared = model.prepare_execution((view,), plan, execution=execution)
    batch = prepared.batches[0]
    numeric = model._numeric
    compiled = execution == "compiled"
    weights = prepared.weights
    baseline = numeric.forward(weights, batch, compiled=compiled)
    layer_entry = numeric.layer_entry(weights, batch, compiled=compiled)
    reused = numeric.forward(weights, batch, compiled=compiled, layer_entry=layer_entry)
    assert mx.array_equal(reused, baseline).item()
    cotangent = mx.random.normal(baseline.shape)
    d_baseline = numeric.vjp(weights, batch, cotangent, compiled=compiled)
    d_reused = numeric.vjp(weights, batch, cotangent, compiled=compiled, layer_entry=layer_entry)
    _assert_gradients_close(tree_flatten(d_baseline), tree_flatten(d_reused))
    assert mx.any(d_reused[1][:2] != 0).item()
    assert mx.any(d_reused[0][1] != 0).item()
    assert mx.all(d_reused[1][plan.work.tokens:] == 0).item()


@pytest.mark.metal
@pytest.mark.parametrize("execution", ["eager", "compiled"])
def test_sampling_checkpoints_repack_policy_and_difference_views(execution: SceneExecution) -> None:
    mx = pytest.importorskip("mlx.core")
    from mlx.utils import tree_flatten

    from autospire.mlx_model.scene import (
        SceneActivationCache,
        SceneForwardInput,
        SceneTransformer,
    )

    mx.random.seed(719)
    model = SceneTransformer(width=16, heads=2, layers=4, precision="bfloat16")
    model.configure_execution(cache_entries=16, compact_relation_bias=True)
    history = mx.random.normal((2, 16))
    scene_a, scene_b = mx.random.normal((5, 16)), mx.random.normal((100, 16))
    policy_a, policy_b = model.action_view(scene_a, history), model.action_view(scene_b, history)
    difference_a = SceneForwardInput(scene_a, history, mx.random.normal((3, 16)))
    relations = (_Relation(0, 1, 0), _Relation(0, 1, 1), _Relation(3, 1, 0))
    geometry_a = scene_geometry(2, 5, 3, relations)
    geometry_b = scene_geometry(2, 100, 3, relations)
    geometry_difference = scene_geometry(2, 5, 3, relations, (_ActionRelation(0, 2, 0),))
    online_plan = plan_scene_packs((geometry_a, geometry_b))
    online_views = policy_a, policy_b
    online_capacity = 128 if execution == "compiled" else online_plan.work.tokens
    size = online_capacity * 16 * 2  # Packed BF16 activations.
    cache = SceneActivationCache(size)
    key_a, key_b = DecisionRef("a", 2), DecisionRef("b", 10)
    base_online = model.forward(online_views, plan=online_plan, execution=execution)
    captured = model.forward(online_views, plan=online_plan, execution=execution, retain=(cache, (key_a, key_b)))
    assert all(mx.array_equal(a, b).item() for (_, a), (_, b) in zip(base_online, captured, strict=True))
    assert cache.resident_bytes == size
    assert cache.metrics()["admitted"] == 2

    key_c = DecisionRef("c", 7)
    dropped = model.forward(online_views, plan=online_plan, execution=execution, retain=(cache, (None, key_c)))
    assert cache.metrics()["dropped"] == 1
    assert all(mx.array_equal(a, b).item() for (_, a), (_, b) in zip(base_online, dropped, strict=True))
    assert not cache.has_any((key_c, DecisionRef("a", 2)))
    # The policy view moves to a different slot in a pack. The difference
    # view has the same shape and needs its own attention and relation edges.
    training_plan = plan_scene_packs((geometry_difference, geometry_a), compact_relation_bias=True)
    training_views = difference_a, policy_a
    base = model.prepare_execution(training_views, training_plan, execution=execution)
    reused = model.prepare_execution(training_views, training_plan, execution=execution, reuse=(cache, (None, key_a)))
    if execution == "compiled":
        assert base.batches[0].capacity.tokens == 256
        assert base.batches[0].capacity.pairs == 32_768
    assert reused.reused_keys == (key_a,)
    base_out, reused_out = model.forward_numeric(base), model.forward_numeric(reused)
    base_rows = model.read_numeric_outputs(training_plan, base_out)
    reused_rows = model.read_numeric_outputs(training_plan, reused_out)
    assert all(mx.array_equal(a, b).item()
               for pair in zip(base_rows, reused_rows, strict=True) for a, b in zip(*pair, strict=True))
    cotangents = tuple(mx.random.normal(rows.shape) for rows in base_out)
    d_base, d_reused = model.numeric_vjp(base, cotangents), model.numeric_vjp(reused, cotangents)
    _assert_gradients_close(tree_flatten(d_base), tree_flatten(d_reused))

    cache.discard(reused.reused_keys)
    assert cache.resident_bytes == size
    cache.discard((key_b,))
    assert cache.resident_bytes == 0
    assert cache.peak_bytes == size
    after_release = model.prepare_execution(training_views, training_plan, execution=execution,
                                            reuse=(cache, (None, key_a)))
    assert after_release.reused_keys == ()

    disabled = SceneActivationCache(0)
    fallback = model.forward(online_views, plan=online_plan, execution=execution,
                             retain=(disabled, (key_a, key_b)))
    assert disabled.resident_bytes == 0
    assert all(mx.array_equal(a, b).item() for (_, a), (_, b) in zip(base_online, fallback, strict=True))


def _assert_gradients_close[T](baseline: list[tuple[str, T]], reused: list[tuple[str, T]]) -> None:
    import mlx.core as mx

    for (name, expected), (_, actual) in zip(baseline, reused, strict=True):
        assert isinstance(expected, mx.array) and isinstance(actual, mx.array)
        absolute = 0.015625 if expected.dtype == mx.bfloat16 else 1e-6
        np.testing.assert_allclose(
            np.asarray(actual.astype(mx.float32)), np.asarray(expected.astype(mx.float32)),
            atol=absolute, rtol=0.01, err_msg=name,
        )
