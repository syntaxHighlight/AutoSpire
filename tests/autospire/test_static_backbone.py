"""The full Actor graph must reuse each tile plan across different scene layouts."""

from itertools import accumulate, pairwise

import numpy as np
import pytest
import torch

from autospire.config import CharacterExpertsConfig
from autospire.representation.packing import PackedScenePlan, plan_scene_gather
from autospire.representation.scene_layout import SceneEncoding
from autospire.torch_model.layers import CharacterExpertFFN, TransformerLayer
from autospire.torch_model.recipe_policy import RecipePolicy
from autospire.torch_model.static_backbone import prepare_backbone, run_backbone
from kernels.torch_device import cuda_graph_capture
from kernels.torch_scene_attention import PackedSceneAttention


def _model() -> RecipePolicy:
    return RecipePolicy(
        16, 64, operations=("play", "end"), roles=("source",), compute_dtype=torch.bfloat16,
        heads=4, schedule="AB | C", history_slots=1,
        character_experts=CharacterExpertsConfig(layers="B", shared_width=64, expert_width=32, characters=("A", "B")),
    ).eval()


def _plan(rows: tuple[int, ...], names: tuple[str, ...]) -> PackedScenePlan:
    return plan_scene_gather(
        [SceneEncoding(n, None, None, (), ()) for n in rows], tuple(accumulate(rows, initial=0)), 1, characters=names,
    )


def test_static_tiles_bound_fragmentation_and_route_active_rows() -> None:
    model = _model()
    model.enable_frozen_cache()
    plans = (
        _plan((126,), ("B",)),
        _plan((31, 31, 31, 27), ("B", "A", "B", "A")),
        _plan((1, 2), ("A", "B")),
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
def test_static_backbone_replay_reroutes_after_weight_refresh() -> None:
    model = _model().cuda()
    block = model.scene.blocks[1]
    assert isinstance(block, TransformerLayer)
    # Isolate expert selection from fused-vs-split output projection rounding.
    block.feed_forward_out.weight.zero_()
    block.feed_forward_out.bias.zero_()
    expert = block.character_experts["B"]
    assert isinstance(expert, CharacterExpertFFN)
    expert.feed_forward_out.bias[0] = 1
    model.enable_frozen_cache()
    tokens = torch.randn((128, 64), device="cuda")
    plans = (_plan((70,), ("A",)), _plan((32, 3, 36), ("B", "A", "B")), _plan((2,), ("B",)))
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
        attention = layout.bind(torch.tensor(plan.starts, dtype=torch.int32, device=tokens.device))
        expected = model.scene.packed(
            tokens, attention, compute_dtype=torch.bfloat16, character_slices=plan.character_slices,
            cached_qkv=model._frozen_qkv, cached_ffn=model._frozen_ffn, cached_split_ffn=model._frozen_split_ffn,
        )
        assert output.dtype == torch.float32
        n = plan.starts[-1]
        torch.testing.assert_close(output[:n], expected[:n], atol=1e-3, rtol=1e-3)
