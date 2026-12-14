from dataclasses import replace

import numpy as np
import pytest
import torch

from autospire.recipes import DecisionRecipes, RecipeAction, RecipeRoutes, RecipeRows
from autospire.representation.recipe_steps import OperandRoutes
from autospire.torch_model.layers import policy_norm
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.static_actions import prepare_actions, sample_actions
from kernels.torch_device import cuda_graph_capture


def _policy() -> RecipePolicy:
    return RecipePolicy(8, 64, operations=("wait", "use"), roles=("source", "target"), categories=("a", "b"),
                        logit_softcap=2.0)


def _decision(model: RecipePolicy, count: int):
    rows = RecipeRows(2, np.arange(3, dtype=np.uint32), np.arange(2, dtype=np.uint32), None)
    actions = tuple(RecipeAction("use" if i else "wait", i, (), None) for i in range(count))
    item = model.prepare_decision(DecisionRecipes("1", rows, (), (), RecipeRoutes(actions, None)))
    if count == 1:
        return item
    return replace(item, actions=replace(
        item.actions,
        row=OperandRoutes((0, 1), (0, 1), (0, 1)), preview=OperandRoutes((1,), (1,), (0,)),
        category=OperandRoutes((1,), (0,), (1,)), scalar=OperandRoutes((0,), (1,), (-5,)),
        position=OperandRoutes((1,), (1,), (3,)),
    ))


def test_root_routes_static_padding_and_overflow() -> None:
    model = _policy()
    forced, mixed = (_decision(model, size) for size in (1, 3))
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
    assert prepare_actions(model.prepare_root_batch([_decision(model, 65)], [5], None), 16) is None
    assert prepare_actions(model.prepare_root_batch([_decision(model, 17)] * 16, list(range(16)), None), 16) is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_static_action_graph_replays_tail_and_refreshed_weights() -> None:
    torch.manual_seed(110)
    model = _policy().to("cuda").eval()
    model.enable_frozen_cache()
    forced, mixed = (_decision(model, size) for size in (1, 3))
    raw = torch.randn((128, 64), device="cuda")
    context = policy_norm(model.scene.final_norm, raw)
    keys = torch.randn_like(context)
    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream()
    for step, items in enumerate(([mixed, forced] * 8, [forced, mixed], [mixed])):
        rng = list(range(len(items)))
        root = model.prepare_root_batch(items, rng, None)
        host = prepare_actions(root, 16)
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
