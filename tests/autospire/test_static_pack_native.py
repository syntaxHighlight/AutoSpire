"""Bit-for-bit equivalence tests for PyO3 out-buffer static packing kernels."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from autospire.representation.packing import HistoryRecords, PreparedRecipeBatch
from autospire.torch_model.layers import pack_static_scene_tiles
from autospire.torch_model.static_actions import prepare_actions, static_actions_layout
from autospire.torch_model.static_history import prepare_static_history, static_history_layout


def _alloc_out(layout: tuple[tuple[int, object], ...]) -> tuple[np.ndarray, ...]:
    import torch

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
    out = (
        np.full_like(ref_off, 999),
        np.full_like(ref_sc, 999),
        np.full_like(ref_st, 999),
    )
    nat_off, nat_sc, nat_st, nat_cap = pack_static_scene_tiles(
        starts, bucket_len=bucket_len, block=block, max_scenes=max_scenes, out=out,
    )
    assert nat_cap == ref_cap
    assert np.array_equal(nat_off, ref_off)
    assert np.array_equal(nat_sc, ref_sc)
    assert np.array_equal(nat_st, ref_st)


def test_pack_static_actions_native_matches_numpy() -> None:
    batch = 4
    # 3 actions across 2 scenes, 5 operands across 5 kinds [1, 1, 1, 1, 1]
    ops = np.array([3, 7, 11], dtype=np.int64)
    vals = np.array([10, 20, 30, 40, 50], dtype=np.int64)
    owners = np.array([2, 0, 2, 1, 0], dtype=np.int64)
    roles = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    packed = np.concatenate([ops, vals, owners, roles])
    routes = SimpleNamespace(
        operations=ops,
        packed=packed,
        row=SimpleNamespace(values=vals[0:1]),
        preview=SimpleNamespace(values=vals[1:2]),
        scalar=SimpleNamespace(values=vals[2:3]),
        category=SimpleNamespace(values=vals[3:4]),
        position=SimpleNamespace(values=vals[4:5]),
    )
    plan = SimpleNamespace(
        routes=routes,
        root_starts=np.array([0, 2, 3], dtype=np.int64),
        root_owners=np.array([0, 0, 1], dtype=np.int64),
        output_starts=np.array([100, 200], dtype=np.int64),
    )
    root = SimpleNamespace(
        actions=plan,
        sampling=SimpleNamespace(width=2, uniforms=np.array([0.1, 0.9], dtype=np.float32)),
    )
    ref = prepare_actions(root, batch, out=None)  # type: ignore[arg-type]
    assert ref is not None
    out = _alloc_out(static_actions_layout(batch))
    nat = prepare_actions(root, batch, out=out)  # type: ignore[arg-type]
    assert nat is not None
    for a, b in zip(nat, ref, strict=True):
        assert np.array_equal(a, b)


def test_pack_static_history_native_matches_numpy() -> None:
    batch = 4
    n_before, n_after, n_action, n_operands, n_change = 3, 2, 16, 6, 10
    rec_indices = np.arange(n_before + n_after + n_action + n_operands + n_change, dtype=np.int64)
    records = HistoryRecords(rec_indices, (n_before, n_after, n_action, n_operands, n_change))
    csr_indices = np.array([1, 2, 3, 4, 5], dtype=np.uint32)
    csr_offsets = np.array([0, 2, 5], dtype=np.uint32)
    csr_coeffs = np.array([1.0, 2.0, 3.0, 4.0, 5.0], dtype=np.float32)
    recipes = PreparedRecipeBatch((2,), csr_indices, csr_offsets, csr_coeffs)
    previous = SimpleNamespace(
        batch=recipes,
        boundaries=np.array([0, 2, 5], dtype=np.int64),
        position_values=np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32),
    )
    settled = ([0, 2], [1, 1], previous)
    ref = prepare_static_history(settled, batch, records=records, out=None)  # type: ignore[arg-type]
    assert ref is not None
    out = _alloc_out(static_history_layout(batch))
    nat = prepare_static_history(settled, batch, records=records, out=out)  # type: ignore[arg-type]
    assert nat is not None
    for a, b in zip(nat, ref, strict=True):
        assert np.array_equal(a, b)
