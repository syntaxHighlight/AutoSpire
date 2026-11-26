from importlib.resources import files

import numpy as np
import pytest

from kernels import scene_layout
from kernels.scene_layout import SceneEdge, build_scene_layout, pack_scene_layout


def test_metal_sources_are_package_resources() -> None:
    sources = files("kernels").joinpath("metal")
    for name in ("Common.h", "Forward.metal", "Backward.metal", "EdgeBackward.metal"):
        resource = sources.joinpath(name)
        assert resource.is_file()
        assert resource.read_text(encoding="utf-8").strip()


def test_packed_scene_layout_preserves_directed_duplicate_edge_rows() -> None:
    edges = (SceneEdge(0, 0, 0, 1), SceneEdge(0, 0, 0, 2),
             SceneEdge(2, 0, 4, 3), SceneEdge(2, 4, 0, 3))
    layout = build_scene_layout((33, 0, 5), edges)
    packed = pack_scene_layout(((33, ((0, 0, 1), (0, 0, 2))), (0, ()), (5, ((0, 4, 3), (4, 0, 3)))))
    assert (layout.token_count, layout.pair_count, layout.max_segment_length) == (38, 1114, 33)
    assert layout.offsets.tolist() == [0, 33, 33, 38]
    assert layout.bias_offsets.tolist() == [0, 1089, 1089, 1114]
    assert layout.edge_positions.tolist() == [0, 0, 1093, 1109]
    assert layout.edge_segments.tolist() == [0, 0, 2, 2]
    assert layout.edge_kinds.tolist() == [1, 2, 3, 3]
    for metadata in (layout.offsets, layout.bias_offsets, layout.edge_positions,
                     layout.edge_segments, layout.edge_kinds):
        assert metadata.dtype == np.int32
        assert not metadata.flags.writeable
    assert packed.max_segment_length == layout.max_segment_length
    for name in ("offsets", "bias_offsets", "edge_positions", "edge_segments", "edge_kinds"):
        actual = getattr(packed, name)
        np.testing.assert_array_equal(actual, getattr(layout, name), strict=True)
        assert not actual.flags.writeable


def test_no_scenes_still_has_a_zero_offset() -> None:
    layout = build_scene_layout(())
    assert layout.offsets.tolist() == layout.bias_offsets.tolist() == [0]
    assert layout.token_count == layout.pair_count == layout.max_segment_length == 0
    assert layout.edge_positions.shape == (0,)


@pytest.mark.parametrize("lengths", ((-1,), (46341,), (40000, 40000)))
def test_reject_out_of_bounds_scene_shapes(lengths: tuple[int, ...]) -> None:
    with pytest.raises(ValueError):
        build_scene_layout(lengths)


@pytest.mark.parametrize("edge", (SceneEdge(1, 0, 0, 0), SceneEdge(0, 0, 2, 0),
                                  SceneEdge(2, 0, 0, 0), SceneEdge(0, 0, 0, -1)))
def test_reject_out_of_bounds_scene_edges(edge: SceneEdge) -> None:
    with pytest.raises(ValueError, match="scene relation"):
        build_scene_layout((2, 0), (edge,))


def test_pack_checks_aggregate_pair_and_launch_capacity(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="int32 indexing"):
        pack_scene_layout(((40_000, ()), (40_000, ())))

    monkeypatch.setattr(scene_layout, "_INT32_MAX", 512)
    assert pack_scene_layout(((1, ()),) * 3).token_count == 3
    with pytest.raises(ValueError, match="int32 indexing"):
        pack_scene_layout(((1, ()),) * 4)
    assert pack_scene_layout(((1, ((0, 0, 0),) * 16),)).edge_positions.size == 16
    with pytest.raises(ValueError, match="int32 indexing"):
        pack_scene_layout(((1, ((0, 0, 0),) * 17),))
