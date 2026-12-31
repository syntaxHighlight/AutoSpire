"""Consolidated static Actor packing, CUDA Graph replay, and PyO3 out-buffer equivalence tests."""

from __future__ import annotations

from copy import replace
from itertools import accumulate
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from autospire.config import CharacterExpertsConfig
from autospire.recipes import RecipeAction, RecipeRelation
from autospire.representation.packing import (
    PackedScenePlan,
    PreparedRecipeBatch,
    plan_scene_gather,
)
from autospire.representation.recipe_steps import OperandRoutes
from autospire.representation.scene_layout import SceneEncoding
from autospire.torch_model.actor_graph import prepare_backbone, run_backbone
from autospire.torch_model.layers import policy_norm
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.scene_encoder import PreparedScene
from autospire.torch_model.static_actions import (
    prepare_actions_direct,
    sample_actions,
    static_actions_layout,
)
from autospire.torch_model.static_buckets import ACTOR_GRAPH_BUCKETS
from kernels.torch_device import DeviceColumns, cuda_graph_capture
from kernels.torch_scene_attention import PackedSceneAttention

# ---------------------------------------------------------------------------
# Static Actions (CPU padding/overflow + CUDA Graph replay)
# ---------------------------------------------------------------------------

def _action_policy() -> RecipePolicy:
    from autospire.representation.scene_schema import OPERATIONS, ROLES

    return RecipePolicy(
        8, 64, operations=OPERATIONS, roles=ROLES,
        logit_softcap=2.0,
    )


def _action_decision(model: RecipePolicy, count: int):
    from tests.autospire.conftest import native_decision

    actions = tuple(RecipeAction("play_card" if i else "end_turn", i, ()) for i in range(count))
    item = model.prepare_decision(native_decision("1", [[0], [1]], actions=actions, in_combat=1))
    if count == 1:
        return item
    return replace(item, actions=replace(
        item.actions,
        row=OperandRoutes((0, 1), (0, 1), (0, 1)), preview=OperandRoutes((1,), (1,), (0,)),
        scalar=OperandRoutes((0, 1), (1, 0), (-5, 1)),
        position=OperandRoutes((1,), (1,), (3,)),
        _native=None,
    ))


def _pack_actions(model: RecipePolicy, items: list, keys: list[int], batch: int) -> tuple[np.ndarray, ...] | None:
    root = model.prepare_root_batch(items, keys, resident=True)
    return prepare_actions_direct(
        items, root.scene.starts, root.plan.output_spans, model._entity_offset,
        root.sampling.uniforms, root.sampling.width, batch, out=_alloc_out(static_actions_layout(batch)),
    )


def test_root_routes_static_padding_and_overflow() -> None:
    model = _action_policy()
    forced, mixed = (_action_decision(model, size) for size in (1, 3))
    root = model.prepare_root_batch([forced, mixed], [17, 19], resident=True)
    padded = prepare_actions_direct(
        [forced, mixed], root.scene.starts, root.plan.output_spans, model._entity_offset,
        root.sampling.uniforms, root.sampling.width, 16, out=_alloc_out(static_actions_layout(16)),
    )
    assert padded is not None
    pairs, arguments, starts, draws, scene_kinds, groups, group_starts, char_ids, style_ids = padded
    assert all(c.dtype == np.int32 for c in (pairs, arguments, starts, scene_kinds, char_ids, style_ids))
    assert draws.dtype == np.float32
    assert groups.dtype == group_starts.dtype == np.int32
    np.testing.assert_array_equal(groups[:18], [0, 1, 2, 2, *range(3, 17)])
    np.testing.assert_array_equal(np.diff(group_starts), [1, 2] + [1] * 14)
    assert (groups[18:] == -1).all()
    np.testing.assert_array_equal(draws[:2], root.sampling.uniforms)
    np.testing.assert_array_equal(np.diff(starts), [1, 3] + [1] * 14)
    start = root.plan.output_spans[1][0]
    op_end, op_play = model._operation_ids["end_turn"], model._operation_ids["play_card"]
    np.testing.assert_array_equal(pairs.reshape(-1, 4)[:4], [
        [op_end, 0, 0, 0], [op_end, start, 0, 2], [op_play, start, 2, 6], [op_play, start, 6, 6],
    ])
    np.testing.assert_array_equal(arguments.reshape(-1, 3)[:6], [
        [0, 0, start + model._entity_offset], [2, 1, -5],
        [0, 1, start + model._entity_offset + 1], [1, 1, root.scene.starts[1]], [2, 0, 1], [3, 1, 3],
    ])
    full = _pack_actions(model, [forced] * 16, list(range(16)), 16)
    assert full is not None and [x.size for x in full] == [x.size for x in padded]
    assert _pack_actions(model, [forced, mixed], [17, 19], 1) is None
    assert _pack_actions(model, [_action_decision(model, 65)], [5], 16) is not None
    assert _pack_actions(model, [_action_decision(model, 257)], [5], 16) is None
    assert _pack_actions(model, [_action_decision(model, 17)] * 16, list(range(16)), 16) is None


def test_batch_sampling_returns_joint_log_probs_in_native_order() -> None:
    model = _action_policy()
    items = [_action_decision(model, size) for size in (3, 1, 4)]
    keys = [101, 202, 303]
    root = model.prepare_root_batch(items, keys)
    decisions = model.decisions(items, root=root)
    ordinals, selected = model.sample_roots_arrays(decisions, keys, prepared=root.sampling)
    for i, decision in enumerate(decisions):
        assert torch.equal(selected[i], decision.root_log_probs[ordinals[i]])


def test_dense_action_bucket_covers_wide_segments_and_checks_total_capacity() -> None:
    model = _action_policy()
    item = _action_decision(model, 144)
    assert _pack_actions(model, [item], [5], 64) is not None
    packed = _pack_actions(model, [item], [5], 128)
    assert packed is not None
    np.testing.assert_array_equal(np.diff(packed[2]), [144] + [1] * 127)
    assert _pack_actions(model, [item] * 14, list(range(14)), 128) is None  # Dummy segments need space too.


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
        root = model.prepare_root_batch(items, rng, resident=True)
        host = _pack_actions(model, items, rng, bucket)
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
            model.operation_embeddings.weight[model._operation_ids["play_card"]].add_(2.5)
            model.action_head.group_attn.out.weight.normal_(std=0.1)
            model.publish_compute_weights("all")
        graph.replay()
        from autospire.torch_model.action_head import score_decisions

        states = score_decisions(
            model.action_head,
            items,
            device=model.device,
            entity_offset=model._entity_offset,
            packed_keys=keys,
            key_spans=[(2 * i, 2 * i + 2) for i in range(len(items))],
            packed_output=raw,
            output_spans=root.plan.output_spans,
            packed_actions=root.actions,
            final_norm=model.scene.final_norm,
            operation_embeddings=model.operation_embeddings,
            role_embeddings=model.role_embeddings,
            scalar_weight=model.scalar_weight,
            position_weight=model.position_weight,
            compute_dtype=model.entities.compute_dtype,
        )
        expected, expected_logp = model.sample_roots_arrays(states, rng)
        torch.testing.assert_close(sampled[0, :len(items)], expected.float(), atol=0, rtol=0)
        torch.testing.assert_close(sampled[1, :len(items)], expected_logp, atol=0.005, rtol=0)
        assert sampled[:, len(items):].eq(0).all()


# ---------------------------------------------------------------------------
# Static Scene (CPU/BF16 equivalence, overflow rejection, CUDA Graph replay)
# ---------------------------------------------------------------------------

def _mixed_scenes() -> tuple[SceneEncoding, ...]:
    folded = SceneEncoding(
        7, None, None,
        (
            RecipeRelation(2, 3, "parameter", 1),
            RecipeRelation(2, 4, "intent", None),
            RecipeRelation(1, 2, "effect", 0),
            RecipeRelation(0, 1, "previous_intent", 4),
        ),
        _owner_tags=((0, 0, 12, -1), (5, 0, 13, -1), (5, 1, 14, -1), (6, 1, 15, 0)),
    )
    travel = SceneEncoding(4, None, None, ())
    return (folded, travel, travel, travel)


def _scene_columns(scene: PreparedScene, device: torch.device) -> DeviceColumns:
    assert scene.indices is not None and scene.weights is not None
    return DeviceColumns(
        (scene.indices, scene.weights),
        (torch.as_tensor(scene.indices, dtype=torch.int32, device=device), torch.as_tensor(scene.weights, device=device)),
    )


# ---------------------------------------------------------------------------
# Static Backbone (tile grid routing + CUDA Graph replay with character experts)
# ---------------------------------------------------------------------------

def _backbone_model() -> RecipePolicy:
    from autospire.representation.scene_schema import OPERATIONS, ROLES

    return RecipePolicy(
        16, 64, operations=OPERATIONS, roles=ROLES, compute_dtype=torch.bfloat16,
        heads=4, schedule="AB",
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
        cu_seq, groups, experts = columns
        assert cu_seq.shape == (5,)
        np.testing.assert_array_equal(cu_seq[:len(plan.starts)], plan.starts)
        assert np.all(cu_seq[len(plan.starts):] == plan.starts[-1])
        for name, start, stop in plan.character_slices:
            assert np.all(experts[groups[start:stop]] == ("A", "B").index(name))
    assert len(shapes) == 1
    assert prepare_backbone(model, plans[1], 3, 128) is None
    assert prepare_backbone(model, plans[1], 4, 127) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_static_backbone_visible_rows_match_learner_after_expert_permutation() -> None:
    torch.manual_seed(754)
    model = _backbone_model().cuda().eval()
    block = model.scene.blocks[1]
    assert block.character_experts is not None
    block.character_experts.w_out.normal_(std=0.08)
    model.refresh_training_weights()
    model.enable_frozen_cache()
    from tests.autospire.conftest import native_decision

    items = []
    for i, (name, n) in enumerate((("B", 11), ("A", 9), ("B", 12))):
        decision = native_decision(
            f"d-{i}",
            [[j] for j in range(n)],
            sections=[("hand", n)],
            actions=[RecipeAction("end_turn", 0, ())],
        )
        items.append(model.prepare_decision(decision, character=name))
    root = model.prepare_root_batch(items, [4, 7, 8], resident=True)
    plan = root.plan
    # Requests are B, A, B. The encoder packs A first and preserves order within B.
    assert plan.output_spans == ((10, 22), (0, 10), (22, 35))
    columns = prepare_backbone(model, plan, 4, 256)
    assert columns is not None
    tokens = torch.randn((256, 64), device=model.device)
    context = run_backbone(model, tokens, tuple(torch.as_tensor(c, device=model.device) for c in columns))
    visible_ids = [idx for start, stop in plan.output_spans for idx in range(start, stop)]
    actual = context.index_select(0, torch.as_tensor(visible_ids, device=model.device))

    # Recompute with the learner's per-character linear projections, without
    # the frozen weight table, static tile grid or actor gather indices.
    layout = PackedSceneAttention.for_layout(
        plan.starts, head_width=16, dtype=torch.bfloat16, device=model.device,
    )
    expected_context = model.scene.packed(
        tokens, layout.bind(), compute_dtype=torch.bfloat16, character_slices=plan.character_slices,
    )
    expected = torch.cat([expected_context[start:stop] for start, stop in plan.output_spans])
    assert len(actual) == len(expected) == plan.starts[-1]
    torch.testing.assert_close(actual, expected, atol=2e-2, rtol=2e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.no_grad()
def test_static_backbone_replay_reroutes_after_weight_refresh() -> None:
    model = _backbone_model().cuda().eval()
    block = model.scene.blocks[1]
    block.feed_forward_out.weight.zero_()
    experts = block.character_experts
    assert experts is not None
    expert_row = experts.w_out[experts.name_to_index["B"], 0]
    expert_row.fill_(0.25)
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
        expert_row.add_(0.25)
        model.scene.final_norm.weight[1] += 1
        model.publish_compute_weights("all")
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
        )
        assert output.dtype == torch.float32
        n = plan.starts[-1]
        torch.testing.assert_close(output[:n], expected[:n], atol=3e-2, rtol=3e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_compact_actor_promotes_without_truncating_context(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.torch_model import actor_graph
    from tests.autospire.conftest import native_decision

    torch.manual_seed(301)
    with torch.cuda.stream(torch.cuda.Stream()):
        model = _backbone_model().cuda()
        model.enable_frozen_cache()
        graphs = actor_graph.ActorGraphs(model)
        actions = (RecipeAction("end_turn", 0, ()), RecipeAction("play_card", 1, ()))
        for total, width in ((128, 4), (129, 8), (256, 8)):
            frame = native_decision("compact", [[i % 16] for i in range(total - 1)], actions=actions)
            item = model.prepare_decision(frame, character="A")
            root = model.prepare_root_batch([item], [19], resident=True)
            assert root.plan.starts[-1] == total
            plan = graphs.prepare(root)
            assert plan is not None and plan.batch == width
            flight = graphs.launch(plan, [item], capture_context=True)
            assert flight is not None and flight.context is not None and len(flight.context) == total
            draw, logp, _ = graphs.finish(flight)[0]
            # Replay the same scene with extra padding and unused action slots.
            with monkeypatch.context() as patch:
                patch.setattr(actor_graph, "ACTOR_GRAPH_BUCKETS", ACTOR_GRAPH_BUCKETS[2:])
                padded = graphs.prepare(root)
            assert padded is not None and padded.batch == 16
            reference = graphs.launch(padded, [item], capture_context=True)
            assert reference is not None and reference.context is not None
            ref_draw, ref_logp, _ = graphs.finish(reference)[0]
            assert draw == ref_draw
            assert logp == pytest.approx(ref_logp, abs=0.005)
            torch.testing.assert_close(flight.context, reference.context, atol=0.03, rtol=0.03)


def test_actor_graph_dense_buckets() -> None:
    assert tuple(b.label for b in ACTOR_GRAPH_BUCKETS) == (
        "4@128", "8@256", "16@512", "24@768", "32@1024", "48@1536",
        "64@2048", "64@3072", "64", "128@4096", "128@6144", "128",
    )


# ---------------------------------------------------------------------------
# PyO3 out-buffer single-pass direct packing equivalence
# ---------------------------------------------------------------------------

def _alloc_out(layout: tuple[tuple[int, object], ...]) -> tuple[np.ndarray, ...]:
    return tuple(
        np.empty(n, dtype=np.float32 if dt == torch.float32 else np.int32)
        for n, dt in layout
    )


def test_pack_static_entities_and_gathers_matches_numpy() -> None:
    from autospire.engine.native import load_native_extension

    ext = load_native_extension()
    batch = 4
    plan = SimpleNamespace(
        gather=np.array([0, 1, 2, 0, 3], dtype=np.int32),
        output_spans=((0, 3), (3, 5)),
    )
    p0 = PreparedRecipeBatch(
        (2,), np.array([10, 11, 12], dtype=np.uint32), np.array([0, 1, 3], dtype=np.uint32),
        np.array([1.0, 2.0, 3.0], dtype=np.float32),
    )
    p1 = PreparedRecipeBatch(
        (1,), np.array([20, 21], dtype=np.uint32), np.array([0, 2], dtype=np.uint32), None,
    )
    out_indices = np.zeros(16, dtype=np.int32)
    out_offsets = np.zeros(10, dtype=np.int32)
    out_weights = np.zeros(16, dtype=np.float32)
    out_gather = np.full(batch * 64, 99, dtype=np.int32)
    out_visible = np.full(batch * 64, 99, dtype=np.int32)
    assert ext.pack_static_entities_and_gathers_into(
        [(p0.offsets, p0.indices, p0.coefficients), (p1.offsets, p1.indices, p1.coefficients)],
        plan.gather, list(plan.output_spans),
        out_indices, out_offsets, out_weights, out_gather, out_visible,
    )
    assert np.array_equal(out_indices[:5], np.array([10, 11, 12, 20, 21], dtype=np.int32))
    assert np.array_equal(out_offsets, np.array([0, 1, 3, 5, 5, 5, 5, 5, 5, 5], dtype=np.int32))
    assert np.allclose(out_weights[:5], np.array([1.0, 2.0, 3.0, 1.0, 1.0], dtype=np.float32))
    assert np.array_equal(out_gather[:5], plan.gather)
    assert np.array_equal(out_visible[:5], np.array([0, 1, 2, 3, 4], dtype=np.int32))
    # Inverted or negative output spans must fail cleanly without wrapping length.
    for bad_spans in ([(3, 2)], [(-1, 2)]):
        assert not ext.pack_static_entities_and_gathers_into(
            [(p0.offsets, p0.indices, p0.coefficients)],
            plan.gather, bad_spans,
            out_indices, out_offsets, out_weights, out_gather, out_visible,
        )
