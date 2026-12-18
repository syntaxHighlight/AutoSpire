"""Consolidated static Actor packing, CUDA Graph replay, and PyO3 out-buffer equivalence tests."""

from __future__ import annotations

from dataclasses import replace
from itertools import accumulate, pairwise
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from autospire.config import CharacterExpertsConfig
from autospire.recipes import DecisionRecipes, RecipeAction, RecipeRelation, RecipeRoutes, RecipeRows
from autospire.representation.packing import (
    HistoryRecords,
    PackedScenePlan,
    PreparedRecipeBatch,
    plan_scene_gather,
)
from autospire.representation.recipe_steps import OperandRoutes
from autospire.representation.scene_layout import SceneEncoding
from autospire.representation.symbols import RELATIONS, validate_symbols
from autospire.torch_model.actor_graph import _ACTOR_GRAPH_BUCKETS
from autospire.torch_model.layers import (
    pack_static_scene_tiles,
    policy_norm,
)
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.scene_encoder import PreparedScene, SceneEncoder, _scene_bucket, pad_scene
from autospire.torch_model.static_actions import (
    prepare_actions,
    prepare_actions_direct,
    sample_actions,
    static_actions_layout,
)
from autospire.torch_model.static_backbone import prepare_backbone, run_backbone
from autospire.torch_model.static_history import (
    prepare_static_history,
    prepare_static_history_direct,
    static_history_layout,
)
from autospire.torch_model.visible_round import VisibleRound
from kernels.torch_device import DeviceColumns, cuda_graph_capture
from kernels.torch_scene_attention import PackedSceneAttention

# ---------------------------------------------------------------------------
# Static Actions (CPU padding/overflow + CUDA Graph replay)
# ---------------------------------------------------------------------------

def _action_policy() -> RecipePolicy:
    return RecipePolicy(
        8, 64, operations=("wait", "use"), roles=("source", "target"), categories=("a", "b"),
        logit_softcap=2.0,
    )


def _action_decision(model: RecipePolicy, count: int):
    rows = RecipeRows(2, np.arange(3, dtype=np.uint32), np.arange(2, dtype=np.uint32), None)
    actions = tuple(RecipeAction("use" if i else "wait", i, ()) for i in range(count))
    item = model.prepare_decision(DecisionRecipes("1", rows, (), (), RecipeRoutes(actions)))
    if count == 1:
        return item
    return replace(item, actions=replace(
        item.actions,
        row=OperandRoutes((0, 1), (0, 1), (0, 1)), preview=OperandRoutes((1,), (1,), (0,)),
        category=OperandRoutes((1,), (0,), (1,)), scalar=OperandRoutes((0,), (1,), (-5,)),
        position=OperandRoutes((1,), (1,), (3,)),
    ))


def test_root_routes_static_padding_and_overflow() -> None:
    model = _action_policy()
    forced, mixed = (_action_decision(model, size) for size in (1, 3))
    root = model.prepare_root_batch([forced, mixed], [17, 19], None)
    padded = prepare_actions(root, 16)
    assert padded is not None
    pairs, arguments, starts, draws = padded
    assert all(c.dtype == np.int32 for c in (pairs, arguments, starts))
    assert draws.dtype == np.float32
    np.testing.assert_array_equal(draws[:2], root.sampling.uniforms)
    np.testing.assert_array_equal(np.diff(starts), [1, 3] + [1] * 14)
    start = root.plan.output_spans[1][0]
    np.testing.assert_array_equal(pairs.reshape(-1, 4)[:4], [
        [0, 0, 0, 0], [0, start, 0, 2], [1, start, 2, 6], [1, start, 6, 6],
    ])
    np.testing.assert_array_equal(arguments.reshape(-1, 3)[:6], [
        [0, 0, start + model._entity_offset], [2, 1, -5],
        [0, 1, start + model._entity_offset + 1], [1, 1, root.scene.starts[1]], [3, 0, 1], [4, 1, 3],
    ])
    full = prepare_actions(model.prepare_root_batch([forced] * 16, list(range(16)), None), 16)
    assert full is not None and [x.size for x in full] == [x.size for x in padded]
    assert prepare_actions(root, 1) is None
    assert prepare_actions(model.prepare_root_batch([_action_decision(model, 65)], [5], None), 16) is None
    assert prepare_actions(model.prepare_root_batch([_action_decision(model, 17)] * 16, list(range(16)), None), 16) is None


def test_dense_action_bucket_covers_wide_segments_and_checks_total_capacity() -> None:
    model = _action_policy()
    item = _action_decision(model, 144)
    root = model.prepare_root_batch([item], [5], None)
    assert prepare_actions(root, 64) is None
    packed = prepare_actions(root, 128)
    assert packed is not None
    np.testing.assert_array_equal(np.diff(packed[2]), [144] + [1] * 127)
    full = model.prepare_root_batch([item] * 14, list(range(14)), None)
    assert prepare_actions(full, 128) is None  # Dummy segments need space too.


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
@pytest.mark.parametrize("bucket,choices", [(16, 3), (128, 144)])
def test_static_action_graph_replays_tail_and_refreshed_weights(bucket: int, choices: int) -> None:
    torch.manual_seed(110)
    model = _action_policy().to("cuda").eval()
    model.enable_frozen_cache()
    forced, mixed = (_action_decision(model, size) for size in (1, choices))
    raw = torch.randn((128, 64), device="cuda")
    context = policy_norm(model.scene.final_norm, raw)
    keys = torch.randn_like(context)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    for step, items in enumerate(([mixed, forced] * 8, [forced, mixed], [mixed])):
        rng = list(range(len(items)))
        root = model.prepare_root_batch(items, rng, None)
        host = prepare_actions(root, bucket)
        assert host is not None
        if step == 0:
            columns = tuple(torch.from_numpy(c).cuda() for c in host)
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                sample_actions(model, context, keys, columns)
            torch.cuda.current_stream().wait_stream(stream)
            with cuda_graph_capture(), torch.cuda.graph(graph, stream=stream):
                sampled = sample_actions(model, context, keys, columns)
        else:
            for dst, src in zip(columns, host, strict=True):
                dst.copy_(torch.from_numpy(src))
            model.operation_embeddings.weight[0].add_(2.5)
            model._refresh_frozen_cache()
        graph.replay()
        states = model._score_decisions(
            items, packed_keys=keys, key_spans=[(2 * i, 2 * i + 2) for i in range(len(items))],
            packed_output=raw, output_spans=root.plan.output_spans, packed_actions=root.actions,
        )
        expected, expected_logp = model.sample_roots_arrays(states, rng)
        torch.testing.assert_close(sampled[0, :len(items)], expected.float(), atol=0, rtol=0)
        torch.testing.assert_close(sampled[1, :len(items)], expected_logp, atol=0.005, rtol=0)
        assert sampled[:, len(items):].eq(0).all()


# ---------------------------------------------------------------------------
# Static Scene (CPU/BF16 equivalence, overflow rejection, CUDA Graph replay)
# ---------------------------------------------------------------------------

def _mixed_scenes() -> tuple[SceneEncoding, ...]:
    nested = SceneEncoding(
        7, None, None,
        (
            (RecipeRelation(2, 3, "parameter", 1), RecipeRelation(2, 4, "intent", None)),
            (RecipeRelation(1, 2, "effect", 0),),
            (RecipeRelation(0, 1, "upgrade_preview", 4),),
        ),
        (RecipeRelation(0, 5, "power", 1), RecipeRelation(0, 6, "power", 0)),
        owner_tags=((0, 0), (5, 0), (5, 1), (6, 1)),
    )
    travel = SceneEncoding(4, None, None, (), (), map_edges=((0, 1), (0, 2), (1, 3)), map_hops=3)
    return (nested, replace(travel, map_hops=1), replace(travel, map_hops=2), travel)


def _scene_columns(scene: PreparedScene, device: torch.device) -> DeviceColumns:
    assert scene.indices is not None and scene.weights is not None
    return DeviceColumns(
        (scene.indices, scene.weights),
        (torch.as_tensor(scene.indices, dtype=torch.int32, device=device), torch.as_tensor(scene.weights, device=device)),
    )


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("layouts", [
    _mixed_scenes(), (SceneEncoding(3, None, None, (), ()),),
    (SceneEncoding(3, None, None, (), (), owner_tags=((1, 3),)),),
    (_mixed_scenes()[-1],),
])
@torch.no_grad()
def test_static_scene_matches_dynamic(dtype: torch.dtype, layouts: tuple[SceneEncoding, ...]) -> None:
    torch.manual_seed(613)
    encoder = SceneEncoder(32, {"power": 0} if any(layout.relations for layout in layouts) else {})
    encoder.fold_kind_bias.weight.normal_()
    encoder.fold_kind_scale.weight.normal_()
    scene = encoder.prepare(layouts)
    n = scene.starts[-1]
    rows = torch.randn(64, 32).to(dtype)
    expected = encoder.encode_prepared(scene, rows[:n])[0]
    static = pad_scene(scene, len(rows))
    assert static is not None
    actual = encoder.encode_prepared(static, rows, _scene_columns(static, rows.device))[0]
    torch.testing.assert_close(actual[:n], expected)


def test_static_scene_rejects_overflow_without_truncating_edges() -> None:
    encoder = SceneEncoder(32, {"power": 0})
    nested, _, _, travel = _mixed_scenes()
    for oversized in (
        replace(travel, map_hops=4),
        replace(nested, folds=nested.folds + nested.folds[:1]),
        replace(nested, owner_tags=((0, 64),)),
        replace(nested, relations=tuple(nested.relations) * 17),
        replace(nested, owner_tags=nested.owner_tags * 5),
        replace(travel, map_edges=travel.map_edges * 33),
    ):
        assert pad_scene(encoder.prepare([oversized]), 64) is None
    assert pad_scene(encoder.prepare([nested]), nested.row_count) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph required")
@torch.no_grad()
def test_static_scene_replay_changes_message_depth_and_owners() -> None:
    device = torch.device("cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        encoder = SceneEncoder(64, {"power": 0}).to(device)
        rows = torch.randn(64, 64, device=device, dtype=torch.bfloat16)
        initial = pad_scene(encoder.prepare([SceneEncoding(3, None, None, (), ())]), len(rows))
        assert initial is not None
        columns = _scene_columns(initial, device)
        encoder.encode_prepared(initial, rows, columns)
        graph = torch.cuda.CUDAGraph()
        with cuda_graph_capture(), torch.cuda.graph(graph, stream=stream):
            out = encoder.encode_prepared(initial, rows, columns)[0]
        encoder.encode_raw((SceneEncoding(2, None, None, (), (), owner_tags=((1, 65),)),), rows[:2])
        for layouts in (_mixed_scenes(), _mixed_scenes()[-1:], _mixed_scenes()[:1]):
            prepared = encoder.prepare(layouts)
            n = prepared.starts[-1]
            expected = encoder.encode_prepared(prepared, rows[:n])[0]
            static = pad_scene(prepared, len(rows))
            assert static is not None
            updated = _scene_columns(static, device)
            columns[initial.indices].copy_(updated[static.indices])
            columns[initial.weights].copy_(updated[static.weights])
            graph.replay()
            torch.testing.assert_close(out[:n], expected)


# ---------------------------------------------------------------------------
# Static Backbone (tile grid routing + CUDA Graph replay with character experts)
# ---------------------------------------------------------------------------

def _backbone_model() -> RecipePolicy:
    return RecipePolicy(
        16, 64, operations=("play", "end"), roles=("source",), compute_dtype=torch.bfloat16,
        heads=4, schedule="AB | C", history_slots=1,
        character_experts=CharacterExpertsConfig(layers="B", shared_width=64, expert_width=32, characters=("A", "B")),
    ).eval()


def _backbone_plan(rows: tuple[int, ...], names: tuple[str, ...]) -> PackedScenePlan:
    return plan_scene_gather(
        [SceneEncoding(n, None, None, (), ()) for n in rows], tuple(accumulate(rows, initial=0)), 1, characters=names,
    )


def test_static_tiles_bound_fragmentation_and_route_active_rows() -> None:
    model = _backbone_model()
    model.enable_frozen_cache()
    plans = (
        _backbone_plan((126,), ("B",)),
        _backbone_plan((31, 31, 31, 27), ("B", "A", "B", "A")),
        _backbone_plan((1, 2), ("A", "B")),
    )
    shapes = set()
    for plan in plans:
        columns = prepare_backbone(model, plan, 4, 128)
        assert columns is not None and all(column.dtype == np.int32 for column in columns)
        shapes.add(tuple(column.shape for column in columns))
        offsets, scenes, starts, groups, experts = columns
        tiles = [(i, row) for i, (a, b) in enumerate(pairwise(plan.starts)) for row in range(a, b, 32)]
        assert list(zip(scenes[:len(tiles)], starts[:len(tiles)], strict=True)) == tiles
        assert np.all(offsets[scenes[len(tiles):]] == offsets[scenes[len(tiles):] + 1])
        np.testing.assert_array_equal(offsets[:len(plan.starts)], plan.starts)
        for name, start, stop in plan.character_slices:
            assert np.all(experts[groups[start:stop]] == ("A", "B").index(name))
    assert len(shapes) == 1
    assert prepare_backbone(model, plans[1], 3, 128) is None
    assert prepare_backbone(model, plans[1], 4, 127) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_static_backbone_visible_rows_match_learner_after_expert_permutation() -> None:
    from autospire.torch_model.actor_graph import _gathers

    torch.manual_seed(754)
    model = _backbone_model().cuda()
    block = model.scene.blocks[1]
    for expert in block.character_experts.values():
        expert.feed_forward_out.weight.normal_(std=0.08)
        expert.feed_forward_out.bias.normal_(std=0.03)
    model.enable_frozen_cache()
    model.refresh_training_weights()
    items = []
    for i, (name, n) in enumerate((("B", 11), ("A", 9), ("B", 12))):
        rows = RecipeRows(n, np.arange(n + 1, dtype=np.uint32), np.arange(n, dtype=np.uint32), None)
        routes = RecipeRoutes((RecipeAction("end", 0, ()),))
        items.append(model.prepare_decision(DecisionRecipes(str(i), rows, (), (), routes), character=name))
    root = model.prepare_root_batch(items, [4, 7, 8], None, resident=True)
    plan = root.plan
    assert plan.output_spans[1][0] > plan.output_spans[2][0]
    columns = prepare_backbone(model, plan, 4, 256)
    assert columns is not None
    tokens = torch.randn((256, 64), device=model.device)
    context = run_backbone(model, tokens, tuple(torch.as_tensor(c, device=model.device) for c in columns))
    _, visible_ids = _gathers(root, model.history.slots, 4)
    actual = VisibleRound(model.device, 64, model.history.slots, 256)
    actual.append(items, context.index_select(0, torch.as_tensor(visible_ids, device=model.device)))

    # Recompute with the learner's per-character linear projections, without
    # the frozen weight table, static tile grid or actor gather indices.
    layout = PackedSceneAttention.for_layout(
        plan.starts, head_width=16, dtype=torch.bfloat16, device=model.device,
    )
    expected_context = model.scene.packed(
        tokens, layout.bind(), compute_dtype=torch.bfloat16, character_slices=plan.character_slices,
    )
    expected = VisibleRound(model.device, 64, model.history.slots, 256)
    expected.append_context(items, expected_context, plan.output_spans)
    assert actual.used == expected.used == plan.starts[-1] - len(items) * model.history.slots
    torch.testing.assert_close(actual.rows[:actual.used], expected.rows[:expected.used], atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_static_backbone_replay_reroutes_after_weight_refresh() -> None:
    model = _backbone_model().cuda()
    block = model.scene.blocks[1]
    block.feed_forward_out.weight.zero_()
    block.feed_forward_out.bias.zero_()
    expert = block.character_experts["B"]
    expert.feed_forward_out.bias[0] = 1
    model.enable_frozen_cache()
    tokens = torch.randn((128, 64), device="cuda")
    plans = (_backbone_plan((70,), ("A",)), _backbone_plan((32, 3, 36), ("B", "A", "B")), _backbone_plan((2,), ("B",)))
    initial = prepare_backbone(model, plans[0], 4, 128)
    assert initial is not None
    columns = tuple(torch.as_tensor(c, device="cuda") for c in initial)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run_backbone(model, tokens, columns)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with cuda_graph_capture(), torch.cuda.graph(graph, stream=stream):
        output = run_backbone(model, tokens, columns)

    for plan in plans:
        expert.feed_forward_out.bias[0] += 1
        model.scene.final_norm.weight[1] += 1
        model._refresh_frozen_cache()
        inputs = prepare_backbone(model, plan, 4, 128)
        assert inputs is not None
        for dst, src in zip(columns, inputs, strict=True):
            dst.copy_(torch.from_numpy(src))
        tokens.normal_()
        graph.replay()
        layout = PackedSceneAttention.for_layout(
            plan.starts, head_width=16, dtype=torch.bfloat16, device=tokens.device,
        )
        attention = layout.bind()
        expected = model.scene.packed(
            tokens, attention, compute_dtype=torch.bfloat16, character_slices=plan.character_slices,
            cached_qkv=model._frozen_qkv, cached_ffn=model._frozen_ffn,
        )
        assert output.dtype == torch.float32
        n = plan.starts[-1]
        torch.testing.assert_close(output[:n], expected[:n], atol=1e-3, rtol=1e-3)


# ---------------------------------------------------------------------------
# PyO3 out-buffer single-pass direct packing equivalence
# ---------------------------------------------------------------------------

def _alloc_out(layout: tuple[tuple[int, object], ...]) -> tuple[np.ndarray, ...]:
    return tuple(
        np.empty(n, dtype=np.float32 if dt == torch.float32 else np.int32)
        for n, dt in layout
    )


def test_pack_static_scene_tiles_native_matches_numpy() -> None:
    starts = (0, 17, 17, 65, 100, 100, 128)
    bucket_len, block, max_scenes = 256, 32, 8
    ref_off, ref_sc, ref_st, ref_cap = pack_static_scene_tiles(
        starts, bucket_len=bucket_len, block=block, max_scenes=max_scenes, out=None,
    )
    out = (np.full_like(ref_off, 999), np.full_like(ref_sc, 999), np.full_like(ref_st, 999))
    nat_off, nat_sc, nat_st, nat_cap = pack_static_scene_tiles(
        starts, bucket_len=bucket_len, block=block, max_scenes=max_scenes, out=out,
    )
    assert nat_cap == ref_cap
    assert np.array_equal(nat_off, ref_off)
    assert np.array_equal(nat_sc, ref_sc)
    assert np.array_equal(nat_st, ref_st)


def test_pack_static_actions_native_matches_numpy() -> None:
    batch = 4
    ops = np.array([3, 7, 11], dtype=np.int64)
    vals = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    owners = np.array([2, 0, 2, 1, 0], dtype=np.int64)
    roles = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    packed = np.concatenate([ops, vals, owners, roles])
    routes = SimpleNamespace(
        operations=ops, packed=packed,
        row=SimpleNamespace(values=vals[0:1]), preview=SimpleNamespace(values=vals[1:2]),
        scalar=SimpleNamespace(values=vals[2:3]), category=SimpleNamespace(values=vals[3:4]),
        position=SimpleNamespace(values=vals[4:5]),
    )
    plan = SimpleNamespace(
        routes=routes, root_starts=np.array([0, 2, 3], dtype=np.int64),
        root_owners=np.array([0, 0, 1], dtype=np.int64), output_starts=np.array([100, 200], dtype=np.int64),
    )
    root = SimpleNamespace(
        actions=plan, sampling=SimpleNamespace(width=2, uniforms=np.array([0.1, 0.9], dtype=np.float32)),
    )
    ref = prepare_actions(root, batch, out=None)  # type: ignore[arg-type]
    assert ref is not None
    nat = prepare_actions(root, batch, out=_alloc_out(static_actions_layout(batch)))  # type: ignore[arg-type]
    assert nat is not None
    for a, b in zip(nat, ref, strict=True):
        assert np.array_equal(a, b)


def test_pack_static_history_native_matches_numpy() -> None:
    batch = 4
    n_before, n_after, n_action, n_operands, n_change = 3, 2, 8, 6, 10
    rec_indices = np.arange(n_before + n_after + n_action + n_operands + n_change, dtype=np.int64)
    records = HistoryRecords(rec_indices, (n_before, n_after, n_action, n_operands, n_change))
    recipes = PreparedRecipeBatch(
        (2,), np.array([1, 2, 3, 4, 5], dtype=np.uint32),
        np.array([0, 2, 5], dtype=np.uint32), np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32),
    )
    previous = SimpleNamespace(
        batch=recipes, boundaries=np.array([0, 2, 5], dtype=np.int64),
        position_values=np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
    )
    settled = ([0, 2], [1, 1], previous)
    ref = prepare_static_history(settled, batch, records=records, out=None)  # type: ignore[arg-type]
    assert ref is not None
    nat = prepare_static_history(settled, batch, records=records, out=_alloc_out(static_history_layout(batch)))  # type: ignore[arg-type]
    assert nat is not None
    for a, b in zip(nat, ref, strict=True):
        assert np.array_equal(a, b)


def test_actor_graph_dense_buckets() -> None:
    assert _ACTOR_GRAPH_BUCKETS == (4, 8, 16, 24, 32, 48, 64, 128)


def test_pack_static_scene_direct_matches_prepare_and_pad() -> None:
    encoder = SceneEncoder(width=16, relation_ids=validate_symbols(RELATIONS))
    layouts = [
        SceneEncoding(
            row_count=12, input_rows=None, output_rows=None,
            folds=((RecipeRelation(0, 1, "effect", 0), RecipeRelation(0, 2, "parameter", 1)),),
            relations=(RecipeRelation(3, 4, "target_damage", 0),),
            owner_tags=((5, 1), (6, 2)), map_edges=((7, 8), (8, 9)), map_hops=2,
        ),
        SceneEncoding(
            row_count=10, input_rows=None, output_rows=None,
            folds=((RecipeRelation(1, 2, "intent", 0),),),
            relations=(RecipeRelation(2, 3, "preview_target", 0),),
            owner_tags=((4, 0),), map_edges=((5, 6),), map_hops=1,
        ),
    ]
    rows = 128
    ref_padded = pad_scene(encoder.prepare(layouts), rows, out=None)
    assert ref_padded is not None and ref_padded.indices is not None and ref_padded.weights is not None
    shape = _scene_bucket(rows)
    out_edges = np.full(sum(shape.lengths), 999, dtype=np.int32)
    out_weights = np.full(sum(shape.sizes), 999.0, dtype=np.float32)
    direct = encoder.prepare_static_into(layouts, rows, (out_edges, out_weights))
    assert direct is not None and direct.indices is not None and direct.weights is not None
    assert np.array_equal(direct.indices, ref_padded.indices)
    assert np.allclose(direct.weights, ref_padded.weights, atol=1e-6)


def test_pack_settled_steps_direct_matches_reference() -> None:
    from struct import Struct

    from autospire.representation.packing import history_records, pack_settled_steps
    from autospire.representation.recipe_steps import ActionRoutes, ObservedSectionRows, OperandRoutes
    from autospire.representation.symbols import CATEGORIES, OPERATIONS, ROLES

    pack_rec = Struct("=4q").pack
    op_ids = validate_symbols(OPERATIONS)
    role_ids = validate_symbols(ROLES)
    cat_ids = validate_symbols(CATEGORIES)

    # Step 0: operands=1, old=2, new=1, removed=1 -> 5 rows
    csr0 = RecipeRows(
        5,
        np.array([0, 1, 2, 3, 6, 9], dtype=np.uint32),
        np.array([1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.uint32),
        np.array([1.0, 2.0, 1.0, 0.5, 1.0, 1.5, 2.5, 1.0, 3.0], dtype=np.float32),
    )
    # Strided (2, 2) view simulating BorrowedFrame[:, 1:]
    raw_before0 = np.array([[99, 1, 2], [88, 3, 4]], dtype=np.uint32)
    obs0 = ObservedSectionRows(
        (0, 1), (0,), raw_before0[:, 1:], np.array([[5, 6]], dtype=np.uint32),
    )
    act0 = ActionRoutes(
        np.array([3], dtype=np.int64),
        OperandRoutes(np.array([0], dtype=np.int64), np.array([2], dtype=np.int64), np.array([0], dtype=np.int64)),
        OperandRoutes(np.array([0], dtype=np.int64), np.array([4], dtype=np.int64), np.array([17], dtype=np.int64)),
        OperandRoutes((), (), ()),
        OperandRoutes((), (), ()),
    )
    step0 = SimpleNamespace(
        history_record=pack_rec(1, 2, 1, 1),
        history_action=act0,
        history_csr=csr0,
        history_before=csr0._slice(0, 4),
        history_after=csr0._slice(4, 5),
        observed=obs0,
    )

    # Step 1: operands=0, old=1, new=2, removed=0 -> 3 rows, coefficients=None
    csr1 = RecipeRows(
        3,
        np.array([0, 2, 3, 5], dtype=np.uint32),
        np.array([10, 11, 12, 13, 14], dtype=np.uint32),
        None,
    )
    obs1 = ObservedSectionRows(
        (0,), (0, 1), np.array([[0, 1]], dtype=np.uint32), np.array([[2, 3], [4, 5]], dtype=np.uint32),
    )
    act1 = ActionRoutes(
        np.array([5], dtype=np.int64),
        OperandRoutes((), (), ()),
        OperandRoutes((), (), ()),
        OperandRoutes(np.array([0], dtype=np.int64), np.array([1], dtype=np.int64), np.array([2], dtype=np.int64)),
        OperandRoutes((), (), ()),
    )
    step1 = SimpleNamespace(
        history_record=pack_rec(0, 1, 2, 0),
        history_action=act1,
        history_csr=csr1,
        history_before=csr1._slice(0, 1),
        history_after=csr1._slice(1, 3),
        observed=obs1,
    )

    steps = (step0, step1)
    active = [0, 3]
    batch = 4
    packed = pack_settled_steps(steps, operation_ids=op_ids, role_ids=role_ids, category_ids=cat_ids)  # type: ignore[arg-type]
    records = history_records(packed)
    ref = prepare_static_history((active, [1, 1], packed), batch, records=records, out=None)
    assert ref is not None
    nat = prepare_static_history_direct(
        (active, [1, 1], steps), batch, out=_alloc_out(static_history_layout(batch)),  # type: ignore[arg-type]
    )
    assert nat is not None
    for idx, (a, b) in enumerate(zip(nat, ref, strict=True)):
        if a.dtype == np.float32:
            assert np.allclose(a, b, atol=1e-6), f"float mismatch at col {idx}"
        else:
            assert np.array_equal(a, b), f"int mismatch at col {idx}"
    # Overflow / multi-step returns None cleanly
    assert prepare_static_history_direct(([0], [2], [step0]), batch, out=_alloc_out(static_history_layout(batch))) is None  # type: ignore[arg-type]


def test_pack_static_actions_direct_matches_reference() -> None:
    from autospire.recipes import RecipeError
    from autospire.representation.packing import pack_decision_actions
    from autospire.representation.recipe_steps import ActionRoutes, OperandRoutes

    act0 = ActionRoutes(
        np.array([3, 7], dtype=np.int64),
        OperandRoutes(np.array([1], dtype=np.int64), np.array([1], dtype=np.int64), np.array([2], dtype=np.int64)),
        OperandRoutes(np.array([0], dtype=np.int64), np.array([3], dtype=np.int64), np.array([30], dtype=np.int64)),
        OperandRoutes(np.array([1], dtype=np.int64), np.array([4], dtype=np.int64), np.array([40], dtype=np.int64)),
        OperandRoutes(np.array([0], dtype=np.int64), np.array([5], dtype=np.int64), np.array([50], dtype=np.int64)),
        OperandRoutes(np.array([0], dtype=np.int64), np.array([2], dtype=np.int64), np.array([1], dtype=np.int64)),
    )
    act1 = ActionRoutes(
        np.array([11], dtype=np.int64),
        OperandRoutes(np.array([0], dtype=np.int64), np.array([1], dtype=np.int64), np.array([0], dtype=np.int64)),
        OperandRoutes((), (), ()),
        OperandRoutes((), (), ()),
        OperandRoutes((), (), ()),
        OperandRoutes((), (), ()),
    )
    items = (SimpleNamespace(actions=act0), SimpleNamespace(actions=act1))
    key_starts = (0, 5, 9)
    key_spans = ((0, 5), (5, 9))
    output_spans = ((10, 20), (20, 28))
    entity_offset = 3
    uniforms = np.array([0.1, 0.9], dtype=np.float32)
    batch = 4
    packed = pack_decision_actions(items, key_spans, output_spans, entity_offset=entity_offset)  # type: ignore[arg-type]
    root = SimpleNamespace(actions=packed, sampling=SimpleNamespace(width=2, uniforms=uniforms))
    ref = prepare_actions(root, batch, out=None)  # type: ignore[arg-type]
    assert ref is not None
    nat = prepare_actions_direct(
        items, key_starts, output_spans, entity_offset, uniforms, 2, batch,  # type: ignore[arg-type]
        out=_alloc_out(static_actions_layout(batch)),
    )
    assert nat is not None
    for a, b in zip(nat, ref, strict=True):
        assert np.array_equal(a, b)
    # Out-of-span row reference raises RecipeError
    bad_item = SimpleNamespace(actions=ActionRoutes(
        np.array([3], dtype=np.int64),
        OperandRoutes(np.array([0], dtype=np.int64), np.array([1], dtype=np.int64), np.array([99], dtype=np.int64)),
        OperandRoutes((), (), ()), OperandRoutes((), (), ()), OperandRoutes((), (), ()), OperandRoutes((), (), ()),
    ))
    with pytest.raises(RecipeError, match="Row reference outside local span"):
        prepare_actions_direct(
            (bad_item,), (0, 5), ((10, 20),), entity_offset, np.array([0.5], dtype=np.float32), 1, batch,  # type: ignore[arg-type]
            out=_alloc_out(static_actions_layout(batch)),
        )


def test_pack_static_entities_and_gathers_matches_numpy() -> None:
    from autospire.engine.native_ext import load_native_extension
    from autospire.torch_model.actor_graph import _gathers

    ext = load_native_extension()
    batch = 4
    slots = [2, 0]
    history_slots = 2
    plan = SimpleNamespace(
        gather=np.array([0, 1, 2, 5, 6, 0, 3, 4, 7], dtype=np.int32),
        output_spans=((0, 5), (5, 9)),
    )
    root = SimpleNamespace(plan=plan)
    ref_gather, ref_visible = _gathers(root, history_slots, batch)  # type: ignore[arg-type]
    p0 = PreparedRecipeBatch(
        (2,), np.array([10, 11, 12], dtype=np.uint32), np.array([0, 1, 3], dtype=np.uint32),
        np.array([1.0, 2.0, 3.0], dtype=np.float32),
    )
    p1 = PreparedRecipeBatch(
        (1,), np.array([20, 21], dtype=np.uint32), np.array([0, 2], dtype=np.uint32), None,
    )
    out_slots = np.zeros(batch, dtype=np.int32)
    out_indices = np.zeros(16, dtype=np.int32)
    out_offsets = np.zeros(10, dtype=np.int32)
    out_weights = np.zeros(16, dtype=np.float32)
    out_gather = np.full(batch * 64, 99, dtype=np.int32)
    out_visible = np.full(batch * 64, 99, dtype=np.int32)
    assert ext.pack_static_entities_and_gathers_into(
        np.asarray(slots, dtype=np.int32),
        [(p0.offsets, p0.indices, p0.coefficients), (p1.offsets, p1.indices, p1.coefficients)],
        plan.gather, list(plan.output_spans), history_slots, batch,
        out_slots, out_indices, out_offsets, out_weights, out_gather, out_visible,
    )
    assert np.array_equal(out_slots, np.array([2, 0, -1, -1], dtype=np.int32))
    assert np.array_equal(out_indices[:5], np.array([10, 11, 12, 20, 21], dtype=np.int32))
    assert np.array_equal(out_offsets, np.array([0, 1, 3, 5, 5, 5, 5, 5, 5, 5], dtype=np.int32))
    assert np.allclose(out_weights[:5], np.array([1.0, 2.0, 3.0, 1.0, 1.0], dtype=np.float32))
    assert np.array_equal(out_gather, ref_gather)
    assert np.array_equal(out_visible, ref_visible)
