"""Static actor scenes preserve eager messages and reject out-of-bucket layouts."""

from dataclasses import replace

import pytest
import torch

from autospire.recipes import RecipeRelation
from autospire.representation.scene_layout import SceneEncoding
from autospire.torch_model.scene_encoder import PreparedScene, SceneEncoder, pad_scene
from kernels.torch_device import DeviceColumns, cuda_graph_capture


def _mixed() -> tuple[SceneEncoding, ...]:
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
    # The active map edge set shrinks on both later hops.
    travel = SceneEncoding(4, None, None, (), (), map_edges=((0, 1), (0, 2), (1, 3)), map_hops=3)
    return (nested, replace(travel, map_hops=1), replace(travel, map_hops=2), travel)


def _columns(scene: PreparedScene, device: torch.device) -> DeviceColumns:
    assert scene.indices is not None and scene.weights is not None
    return DeviceColumns(
        (scene.indices, scene.weights),
        (torch.as_tensor(scene.indices, dtype=torch.int32, device=device), torch.as_tensor(scene.weights, device=device)),
    )


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
@pytest.mark.parametrize("layouts", [
    _mixed(), (SceneEncoding(3, None, None, (), ()),),
    (SceneEncoding(3, None, None, (), (), owner_tags=((1, 3),)),),
    (_mixed()[-1],),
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
    actual = encoder.encode_prepared(static, rows, _columns(static, rows.device))[0]
    torch.testing.assert_close(actual[:n], expected)


def test_static_scene_rejects_overflow_without_truncating_edges() -> None:
    encoder = SceneEncoder(32, {"power": 0})
    nested, _, _, travel = _mixed()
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
        columns = _columns(initial, device)
        encoder.encode_prepared(initial, rows, columns)
        graph = torch.cuda.CUDAGraph()
        with cuda_graph_capture(), torch.cuda.graph(graph, stream=stream):
            out = encoder.encode_prepared(initial, rows, columns)[0]
        # An eager miss may require a larger tag table before the next replay.
        encoder.encode_raw((SceneEncoding(2, None, None, (), (), owner_tags=((1, 65),)),), rows[:2])
        for layouts in (_mixed(), _mixed()[-1:], _mixed()[:1]):
            prepared = encoder.prepare(layouts)
            n = prepared.starts[-1]
            expected = encoder.encode_prepared(prepared, rows[:n])[0]
            static = pad_scene(prepared, len(rows))
            assert static is not None
            updated = _columns(static, device)
            columns[initial.indices].copy_(updated[static.indices])
            columns[initial.weights].copy_(updated[static.weights])
            graph.replay()
            torch.testing.assert_close(out[:n], expected)
