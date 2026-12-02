from dataclasses import dataclass, replace

import numpy as np
import pytest

from autospire.mlx_model.geometry import ScenePackLimits, SceneWork, plan_scene_packs, scene_geometry


@dataclass(frozen=True)
class Relation:
    source: int
    target: int
    kind: int


@dataclass(frozen=True)
class ActionRelation:
    action_position: int
    scene_position: int
    role: int


def test_geometry_deduplicates_exact_edges_and_preserves_different_kinds() -> None:
    first = Relation(0, 1, 0)
    different_kind = Relation(0, 1, 1)
    action = ActionRelation(1, 0, 2)
    geometry = scene_geometry(2, 3, 2, (first, first, different_kind), (action, action))
    assert geometry.edges == ((2, 3, 0), (2, 3, 1), (6, 2, 6), (2, 6, 7))
    assert geometry.work == SceneWork(7, 49, 1, 4)
    plan = plan_scene_packs((geometry, scene_geometry(0, 1, 0, (Relation(0, 0, 1),))),
                            compact_relation_bias=True)
    assert plan.work == SceneWork(8, 50, 2, 5)
    layout = plan.packs[0].layout
    assert layout.offsets.tolist() == [0, 7, 8]
    assert layout.bias_offsets.tolist() == [0, 49, 50]
    assert layout.edge_positions.tolist() == [17, 17, 44, 20, 49]
    assert layout.edge_segments.tolist() == [0, 0, 0, 0, 1]
    assert layout.edge_kinds.tolist() == [0, 1, 6, 7, 1]
    assert not layout.edge_positions.flags.writeable
    route = plan.packs[0].bias_route
    assert route is not None and route.row_count == 5
    assert route.pair_rows[layout.edge_positions].tolist() == route.edge_rows.tolist() == [1, 1, 3, 2, 4]
    with pytest.raises(ValueError, match="action relation"):
        scene_geometry(0, 1, 0, action_relations=(action,))
    with pytest.raises(ValueError, match="int32"):
        scene_geometry(0, 46_341, 0)


def test_physical_plan_preserves_order_and_keeps_oversize_scene_intact() -> None:
    edge = Relation(0, 1, 0)
    small = scene_geometry(0, 2, 0, (edge,))
    oversized = scene_geometry(0, 9, 0)
    tiny = scene_geometry(0, 1, 0)
    plan = plan_scene_packs((small, small, oversized, tiny, tiny),
                            limits=ScenePackLimits(tokens=4, pairs=7, segments=1, edges=1))
    assert tuple(list(pack.indices) for pack in plan.packs) == ([0], [1], [2], [3], [4])
    assert plan.packs[0].split_reasons == ("pairs", "segments", "edges")
    assert plan.packs[2].oversize_reasons == ("tokens", "pairs")
    assert plan.packs[2].layout.token_count == 9
    assert plan.packs[2].layout.pair_count == 81
    assert plan.work == SceneWork(15, 91, 5, 2)
    assert plan_scene_packs(()).packs == ()


@pytest.mark.parametrize(("occupied", "dtype"), [(65_535, np.uint16), (65_536, np.uint32)])
def test_compact_scene_bias_route_preserves_the_last_row(
    occupied: int, dtype: type[np.uint16 | np.uint32],
) -> None:
    from autospire.mlx_model.geometry import compact_relation_bias_route
    from kernels.scene_layout import SceneLayout

    positions = np.concatenate((np.arange(occupied, dtype=np.int32), np.array([0], dtype=np.int32)))
    layout = SceneLayout(np.array([0, 257], dtype=np.int32), np.array([0, 257**2], dtype=np.int32),
                         positions, np.zeros_like(positions), np.zeros_like(positions), 257)
    route = compact_relation_bias_route(layout)
    assert route.pair_rows.dtype == dtype
    assert route.row_count == occupied + 1
    assert route.pair_rows[occupied - 1] == occupied
    assert route.pair_rows[occupied] == 0
    assert route.edge_rows[[0, -1]].tolist() == [1, 1]


@pytest.mark.metal
def test_compact_scene_bias_is_used_only_for_eager_training(monkeypatch: pytest.MonkeyPatch) -> None:
    mx = pytest.importorskip("mlx.core")
    from autospire.mlx_model.scene import SceneTransformer
    from kernels import mlx_scene_attention

    mx.random.seed(22)
    model = SceneTransformer(width=16, heads=2, layers=2, precision="bfloat16")
    views = (model.action_view(mx.random.normal((3, 16)), mx.zeros((1, 16))),
             model.action_view(mx.random.normal((2, 16)), mx.zeros((0, 16))))
    geometry = (scene_geometry(1, 3, 3, (Relation(0, 1, 0), Relation(0, 1, 1))),
                scene_geometry(0, 2, 3))
    plan = plan_scene_packs(geometry, limits=ScenePackLimits(tokens=7), compact_relation_bias=True)
    routes = [pack.bias_route for pack in plan.packs]
    assert routes[0] is not None and routes[0].row_count == 2
    assert routes[1] is not None and routes[1].row_count == 1
    target = mx.random.normal((3, 16))
    seen = []
    apply = mlx_scene_attention.tiled_attention

    def track(*args: mx.array, edges: mlx_scene_attention.SceneEdges | None = None,
              pair_rows: mx.array | None = None) -> mx.array:
        seen.append(pair_rows is not None)
        return apply(*args, edges=edges, pair_rows=pair_rows)

    monkeypatch.setattr(mlx_scene_attention, "tiled_attention", track)

    def objective(weights: mx.array) -> tuple[mx.array, mx.array]:
        model.relation_weights = weights
        rows = model.forward(views, plan=plan, differentiate=True)[0][0]
        return mx.sum(rows.astype(mx.float32) * target), rows

    weights = model.relation_weights
    baseline, d_baseline = mx.value_and_grad(objective)(weights)
    assert seen and not any(seen)
    model.configure_execution(cache_entries=16, compact_relation_bias=True)
    seen.clear()
    compact, d_compact = mx.value_and_grad(objective)(weights)
    model.relation_weights = weights
    assert seen and all(seen)
    assert mx.array_equal(baseline[1], compact[1]).item()
    assert mx.any(d_baseline != 0).item()
    np.testing.assert_allclose(np.asarray(d_baseline), np.asarray(d_compact), atol=1e-7, rtol=1e-6)
    seen.clear()
    mx.eval(model.forward(views, plan=plan))
    assert seen and not any(seen)


@pytest.mark.metal
def test_compiled_scene_changes_layout_weights_and_cotangent_without_retracing() -> None:
    mx = pytest.importorskip("mlx.core")
    from mlx.utils import tree_flatten

    from autospire.mlx_model.numeric_compile import SceneNumericExecution, scene_numeric_batch
    from autospire.mlx_model.scene import SceneTransformer

    mx.random.seed(17)
    model = SceneTransformer(width=16, heads=2, layers=1, precision="bfloat16")
    numeric = SceneNumericExecution(model.layers.packed_structure())
    rng = np.random.default_rng(31)
    observed = []
    for variant, relations in enumerate(((Relation(0, 1, 0), Relation(0, 1, 1)), (Relation(1, 0, 1),), ())):
        geometries = (scene_geometry(1, 3 + variant, 3, relations), scene_geometry(0, 4, 3))
        if variant:
            geometries += (scene_geometry(0, 2, 3),)
        plan = plan_scene_packs(geometries)
        inputs = [model.action_view(mx.array(rng.standard_normal((g.scene_length, 16), dtype=np.float32)),
                                    mx.zeros((g.history_length, 16))) for g in geometries]
        model.relation_weights = model.relation_weights + 0.25 * variant
        model.layers.final_norm.weight = model.layers.final_norm.weight + 0.5 * variant
        prepared = model.prepare_execution(inputs, plan)
        weights, tokens = model.execution_values(inputs, plan)
        batch = scene_numeric_batch(tokens[0], plan.packs[0].layout, prepared.batches[0].capacity)
        tail = mx.full((batch.capacity.tokens - plan.work.tokens, 16), 17, dtype=mx.bfloat16)
        batch = replace(batch, tokens=mx.concatenate((tokens[0], tail)))
        cotangent = mx.array(rng.uniform(-1, 1, batch.tokens.shape).astype(np.float32))
        mx.eval(weights, batch.tokens, batch.layout, cotangent)
        eager = numeric.forward(weights, batch)
        compiled = numeric.forward(weights, batch, compiled=True)
        eager_grad = numeric.vjp(weights, batch, cotangent, compiled=False)
        compiled_grad = numeric.vjp(weights, batch, cotangent)
        mx.eval(eager, compiled, eager_grad, compiled_grad)
        assert mx.array_equal(eager, compiled).item()
        assert mx.all(compiled[plan.work.tokens:] == 0).item()
        assert mx.all(compiled_grad[1][plan.work.tokens:] == 0).item()
        for (name, eager_leaf), (_, compiled_leaf) in zip(tree_flatten(eager_grad), tree_flatten(compiled_grad), strict=True):
            np.testing.assert_allclose(np.asarray(compiled_leaf.astype(mx.float32)),
                                       np.asarray(eager_leaf.astype(mx.float32)), atol=0.015625, rtol=0.01,
                                       err_msg=name)
        relation_grad = compiled_grad[0][1]
        assert mx.any(relation_grad != 0).item() == bool(relations)
        observed.append(compiled[0, 0].item())
        expected_traces = 1 if relations else 2
        assert numeric.metrics.forward_traces == numeric.metrics.adjoint_traces == expected_traces
    metrics = numeric.metrics
    assert (metrics.entries, metrics.forward_calls, metrics.forward_traces) == (2, 3, 2)
    assert (metrics.adjoint_calls, metrics.adjoint_traces) == (3, 2)
    assert metrics.allocated == SceneWork(768, 98_304, 24, 256)
    assert observed[0] != observed[1]


@pytest.mark.metal
def test_scene_numeric_round_trip_isolates_segments_and_evicts_callables() -> None:
    mx = pytest.importorskip("mlx.core")
    from autospire.mlx_model.scene import SceneTransformer

    mx.random.seed(42)
    model = SceneTransformer(width=16, heads=2, layers=2, precision="bfloat16", compile_cache_entries=1)
    scene0, scene1 = mx.random.normal((3, 16)), mx.random.normal((4, 16))
    view0 = model.action_view(scene0, mx.zeros((0, 16)))
    view1 = model.action_view(scene1, mx.zeros((0, 16)))
    geometry0, geometry1 = scene_geometry(0, 3, 3), scene_geometry(0, 4, 3)
    plan = plan_scene_packs((geometry0, geometry1))
    packed = model.prepare_execution((view0, view1), plan)
    encoded = model.forward_numeric(packed)
    outputs = model.read_numeric_outputs(plan, encoded)
    mutated = model.forward((view0, replace(view1, scene=scene1 * 15)), plan=plan, execution="compiled")
    assert all(mx.array_equal(left, right).item() for left, right in zip(outputs[0], mutated[0], strict=True))
    assert not mx.array_equal(outputs[1][0], mutated[1][0]).item()

    cotangent = mx.ones_like(encoded[0]).at[geometry0.length:].subtract(1)
    _, (d_tokens,) = model.numeric_vjp(packed, (cotangent,))
    assert d_tokens.shape == (plan.work.tokens, 16)
    assert mx.all(d_tokens[geometry0.length:] == 0).item()
    assert model.numeric_metrics.adjoint_traces == 1

    nine = plan_scene_packs((geometry0,) * 9)
    mx.eval(model.forward((view0,) * 9, plan=nine, execution="compiled"))
    mx.eval(model.forward((view0, view1), plan=plan, execution="compiled"))
    assert model.numeric_metrics.entries == 1
    assert model.numeric_metrics.evictions == 4
    assert model.numeric_metrics.forward_traces == 4


@pytest.mark.metal
def test_compiled_training_merges_adjacent_sampling_buckets() -> None:
    mx = pytest.importorskip("mlx.core")
    from autospire.mlx_model.scene import SceneTransformer

    model = SceneTransformer(width=16, heads=2, layers=1, precision="bfloat16")
    for length in (120, 144):
        scene_rows = length - model.action_slot_count
        view = model.action_view(mx.ones((scene_rows, 16)), mx.zeros((0, 16)))
        plan = plan_scene_packs((scene_geometry(0, scene_rows, model.action_slot_count),))
        mx.eval(model.forward((view,), plan=plan, execution="compiled"))
        prepared = model.prepare_execution((view,), plan)
        outputs = model.forward_numeric(prepared)
        d_weights, (d_tokens,) = model.numeric_vjp(prepared, (mx.ones_like(outputs[0]),))
        mx.eval(d_weights, d_tokens)
        assert d_tokens.shape == (length, 16)

    metrics = model.numeric_metrics
    assert (metrics.forward_calls, metrics.forward_traces) == (4, 2)
    assert (metrics.adjoint_calls, metrics.adjoint_traces) == (2, 1)
    assert metrics.allocated.tokens == 128 + 3 * 256
    assert metrics.allocated.pairs == 16_384 + 3 * 32_768


@pytest.mark.metal
def test_scene_plan_routes_mixed_views_across_packs_and_counts_eager_fallback() -> None:
    mx = pytest.importorskip("mlx.core")
    from autospire.mlx_model.scene import SceneForwardInput, SceneTransformer

    mx.random.seed(81)
    model = SceneTransformer(width=16, heads=2, layers=1, precision="bfloat16")
    action_view = model.action_view(mx.random.normal((4, 16)), mx.zeros((0, 16)))
    difference_view = SceneForwardInput(mx.random.normal((2, 16)), mx.zeros((1, 16)), mx.random.normal((2, 16)))
    plans = (scene_geometry(0, 4, 3), scene_geometry(1, 2, 2))
    plan = plan_scene_packs(plans, limits=ScenePackLimits(tokens=5))
    assert len(plan.packs) == 2
    assert plan.packs[0].oversize_reasons == ("tokens",)
    result = model.forward((action_view, difference_view), plan=plan, execution="compiled")
    assert [(scene.shape[0], tail.shape[0]) for scene, tail in result] == [(4, 3), (2, 2)]
    for row, view in zip(result, (action_view, difference_view), strict=True):
        for left, right in zip(row, model.forward((view,))[0], strict=True):
            np.testing.assert_allclose(np.asarray(left.astype(mx.float32)), np.asarray(right.astype(mx.float32)),
                                       atol=0.015625, rtol=0)
    assert model.numeric_metrics.eager_fallbacks == (("capacity", 1),)
    assert model.numeric_metrics.forward_traces == 1
