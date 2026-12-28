"""Field-level scene checks shared by the six-character native frame test."""

from dataclasses import fields

import numpy as np

from autospire.recipes import DecisionRecipes
from autospire.representation.scene_layout import SceneEncoding, scene_layout
from autospire.torch_model.scene_encoder import _compile_scene_edges


def _check_encoding(actual: SceneEncoding) -> None:
    compiled = actual._compiled_edges
    assert compiled is not None and compiled is _compile_scene_edges(actual)
    for field in fields(compiled):
        value = getattr(compiled, field.name)
        if field.name == "fold" and value is not None:
            for column in value:
                assert not column.flags.writeable and column.flags.c_contiguous
        elif isinstance(value, np.ndarray):
            assert not value.flags.writeable and value.flags.c_contiguous


def check_native_scene(decision: DecisionRecipes) -> None:
    for depth in (0, 2, 4):
        scene = scene_layout(decision, noncombat_map_depth=depth)
        assert scene._native is not None
        actor = scene.actor_encoding()
        assert actor is scene.actor_encoding()
        _check_encoding(actor)
        retained = tuple(range(scene.row_count)) if scene.retained is None else tuple(scene.retained.tolist())
        for rows in ((), retained[:1], retained[::-2], retained):
            _check_encoding(scene.target_encoding(rows))


def test_compiled_slice_keeps_closed_rollout_alive() -> None:
    import gc
    from pathlib import Path

    import pytest

    from autospire.config import DEFAULT_NONCOMBAT_MAP_DEPTH
    from autospire.engine.native import default_extension_path, load_native_extension
    from autospire.engine.rollout import NativeRollout
    from autospire.engine.training_vocabulary import InstalledVocabulary
    from autospire.representation.scene_layout import unpack_native_eager_batch

    root = Path(__file__).resolve().parents[2]
    fork = root / "vendor" / "spire-sim"
    if not default_extension_path(fork).is_file():
        pytest.skip("compiled _spire_native extension not present")
    installed = InstalledVocabulary.load(load_native_extension(fork), root, fork)
    run = NativeRollout.new_batched(
        installed, [("Silent", "native-scene-lifetime", 0, "r0", 0, 101, True, False)],
        workers=1, capacity=1, max_steps=1, privileged=False, timeout_ms=10_000,
    )
    try:
        batch, ended, done = run.take_batch(1, 1, 65536, 10_000)
        assert batch is not None and not ended and not done
        (boundary,) = unpack_native_eager_batch(batch, scene_depth=DEFAULT_NONCOMBAT_MAP_DEPTH)
        used = run.stats()["live_frame_bytes"]
        scene = scene_layout(boundary.decision)
        assert run.stats()["live_frame_bytes"] > used
        actor = scene.actor_encoding()
        compiled = actor._compiled_edges
        assert compiled is not None
        column = next(
            array for array in (
                compiled.fold[0] if compiled.fold is not None else None, compiled.tag_rows,
            )
            if array is not None
        )[:1]
        expected = column.copy()
    finally:
        run.close()
    del batch, boundary, run, scene, actor, compiled
    gc.collect()
    np.testing.assert_array_equal(column, expected, strict=True)
    assert not column.flags.writeable
    del column
    gc.collect()
