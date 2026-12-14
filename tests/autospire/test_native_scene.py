"""Field-level scene checks shared by the six-character native frame test."""

from dataclasses import fields, replace

import numpy as np

from autospire.recipes import DecisionRecipes
from autospire.representation.scene_layout import SceneEncoding, scene_layout
from autospire.representation.symbols import RELATIONS, validate_symbols
from autospire.torch_model.scene_encoder import _compile_scene_edges


def _encoding(actual: SceneEncoding, reference: SceneEncoding) -> None:
    assert actual == reference
    assert actual.message_count == reference.message_count
    compiled = actual._compiled_edges
    ids = validate_symbols(RELATIONS)
    assert compiled is not None and compiled is _compile_scene_edges(actual, ids)
    expected = _compile_scene_edges(reference, ids)
    for field in fields(expected):
        value, other = getattr(compiled, field.name), getattr(expected, field.name)
        if field.name == "fold_depths":
            for level, target in zip(value, other, strict=True):
                for column, wanted in zip(level, target, strict=True):
                    assert not column.flags.writeable and column.flags.c_contiguous
                    np.testing.assert_array_equal(column, wanted, strict=True)
        elif isinstance(value, np.ndarray):
            assert not value.flags.writeable and value.flags.c_contiguous
            np.testing.assert_array_equal(value, other, strict=True, err_msg=field.name)
        else:
            assert value == other


def check_native_scene(decision: DecisionRecipes) -> None:
    reference = replace(decision, native_frame=None)
    for depth in (0, 2, 4):
        scene = scene_layout(decision, noncombat_map_depth=depth)
        expected = scene_layout(reference, noncombat_map_depth=depth)
        assert scene._native is not None and scene == expected
        actor = scene.actor_encoding()
        assert actor is scene.actor_encoding()
        _encoding(actor, expected.actor_encoding())
        retained = tuple(range(scene.row_count)) if expected.retained is None else expected.retained
        for rows in ((), retained[:1], retained[::-2], retained):
            _encoding(scene.target_encoding(rows), expected.target_encoding(rows))


def test_compiled_slice_keeps_closed_rollout_alive() -> None:
    import gc
    from pathlib import Path
    from weakref import ref

    import pytest

    from autospire.engine.native_rollout import NativeRollout
    from autospire.engine.rust_session import _library_filename, _load_rust_library
    from autospire.engine.training_vocabulary import InstalledVocabulary

    root = Path(__file__).resolve().parents[2]
    fork = root / "vendor" / "spire-sim"
    library = fork / "target" / "campaign" / "release" / _library_filename()
    if not library.is_file():
        pytest.skip("compiled libspire_native not present")
    installed = InstalledVocabulary.load(_load_rust_library(str(library)), root, fork)
    run = NativeRollout(
        installed, [("Silent", "native-scene-lifetime", 0)], workers=1, capacity=1, max_steps=1,
        privileged=False, timeout_ms=10_000,
    )
    try:
        boundary, = run.take(1, wait_ms=10_000)
        used = run.stats()["live_frame_bytes"]
        scene = scene_layout(boundary.decision())
        assert run.stats()["live_frame_bytes"] > used
        actor = scene.actor_encoding()
        compiled = actor._compiled_edges
        assert compiled is not None
        column = next(
            array for array in (compiled.rel_src, compiled.map_src, compiled.tag_rows)
            if array is not None
        )[:1]
        expected = column.copy()
    finally:
        run.close()
    owner = ref(run)
    del boundary, run, scene, actor, compiled
    gc.collect()
    assert owner() is not None
    np.testing.assert_array_equal(column, expected, strict=True)
    del column
    gc.collect()
    assert owner() is None
