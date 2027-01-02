"""Verification tests for the PyO3 3.14t + rust-numpy `_spire_native` extension."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor

from autospire.engine.native import default_extension_path, load_native_extension


def test_native_extension_loads_without_enabling_gil() -> None:
    ext = load_native_extension()
    assert load_native_extension(default_extension_path().resolve()) is ext
    tag, gil_disabled = ext.abi_info()
    assert tag.startswith("spire-native-pyo3-")
    assert gil_disabled is True
    assert not getattr(sys, "_is_gil_enabled", lambda: False)()


def test_native_extension_rust_numpy_kernels() -> None:
    ext = load_native_extension()
    packed = ext.pack_v8_batch([])
    assert packed.total_tokens == 0
    assert packed.policy_count == 0
    assert packed.token_starts.tolist() == [0]


def test_native_extension_free_threaded_concurrent_calls() -> None:
    ext = load_native_extension()

    def worker(_tid: int) -> bool:
        for _ in range(25):
            packed = ext.pack_v8_batch([])
            if packed.total_tokens != 0 or packed.token_starts.tolist() != [0]:
                return False
        return True

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(worker, range(8)))
    assert all(results)
    assert not getattr(sys, "_is_gil_enabled", lambda: False)()


def test_make_test_frame_smoke() -> None:
    from pathlib import Path

    from autospire.engine import load_catalog
    from autospire.engine.native_frame import BorrowedFrame
    from autospire.engine.training_vocabulary import SECTIONS
    from autospire.representation.scene_layout import native_layout

    repo = Path(__file__).resolve().parents[2]
    fork = repo / "vendor" / "spire-sim"
    vocab = load_catalog(fork, repo)
    ext = load_native_extension(fork)

    # Minimal 2-entity frame: 1 player row + 1 card row, 1 legal operation.
    player_sec = SECTIONS.index("player")
    hand_sec = SECTIONS.index("hand")
    raw_frame = ext.make_test_frame(
        vocab._raw,
        sections=[(player_sec, 1), (hand_sec, 1)],
        offsets=[0, 1, 2],
        indices=[1, 2],
        coefficients=[1.0, 1.0],
        edges=[],
        operations=[0],
        operands=[],
        act=1,
        floor=1,
        outcome=0,
        in_combat=1,
        player_hp_fraction=0.75,
    )
    frame = BorrowedFrame(raw_frame)
    assert frame.view.act == 1
    assert frame.view.floor == 1
    assert frame.view.in_combat == 1
    assert abs(frame.view.player_hp_fraction - 0.75) < 1e-6
    decision = frame.decision("test:0")
    assert decision.entities.row_count == 2
    scene = native_layout(frame, 3)
    assert scene.row_count == 2
    assert scene._native is not None

    def read_lazy(_: int) -> bool:
        enc = scene._native.actor
        return (
            enc.folds == ()
            and enc.owner_tags == ()
            and enc._compiled_edges is not None
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(read_lazy, range(16)))
