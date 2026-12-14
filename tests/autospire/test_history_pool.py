"""Parity and lifetime checks for actor-owned causal state."""

import numpy as np
import pytest
import torch

from autospire.recipes import DecisionRecipes, RecipeAction, RecipeOperand, RecipeRoutes, RecipeRows
from autospire.representation.packing import history_records
from autospire.torch_model.history import HistoryEncoder, HistoryPool
from autospire.torch_model.recipe_policy import RecipePolicy, RecipeStep, RecipeTargets
from autospire.torch_model.static_history import advance_static_history, prepare_static_history
from kernels.torch_device import cuda_graph_capture

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=_CUDA)])
@torch.inference_mode()
def test_resident_history_reordering_idle_padding_retry_and_ragged_fallback(device: str) -> None:
    torch.manual_seed(71)
    encoder = HistoryEncoder(width=48, heads=3, layers=2, slots=4, output_width=24).to(device)
    pool = HistoryPool(encoder, 5)
    assert pool.recurrent.shape == (5, 2, 4, 48) and pool.latest.shape == (5, 4, 24)
    before = pool.recurrent.data_ptr(), pool.latest.data_ptr()

    vectors = torch.randn(4, 4, 48, device=device)
    ids = torch.tensor([2, -1, 4, -1], device=device, dtype=torch.int32)
    rows = pool.advance(ids, vectors).view(4, 4, 24)
    first, second = encoder.extend_recurrent_packed([None, None], vectors[[0, 2]], (1, 1))
    torch.testing.assert_close(rows[0], first.latest)
    torch.testing.assert_close(rows[2], second.latest)
    assert rows[[1, 3]].eq(0).all()
    assert pool.latest[[0, 1, 3]].eq(0).all()

    ids = torch.tensor([4, 2, 0], device=device, dtype=torch.int32)
    mask = torch.tensor([0, 1, 0], device=device, dtype=torch.int32)
    rows = pool.advance(ids, vectors[:3], mask).view(3, 4, 24)
    latest, = encoder.extend_recurrent_packed([first], vectors[1:2], (1,))
    torch.testing.assert_close(rows, torch.stack((second.latest, latest.latest, torch.zeros_like(second.latest))))
    torch.testing.assert_close(pool.recurrent[4], torch.stack(second.recurrent))
    pool.reset(4)
    assert pool.recurrent[4].eq(0).all() and pool.latest[4].eq(0).all()
    torch.testing.assert_close(pool.recurrent[2], torch.stack(latest.recurrent))

    fallback = pool.advance_packed(ids, vectors, [0, 1], [3, 1]).view(3, 4, 24)
    retried, continued = encoder.extend_recurrent_packed([None, latest], vectors, (3, 1))
    torch.testing.assert_close(fallback[0], retried.latest, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fallback[1], continued.latest)
    assert fallback[2].eq(0).all()
    pool.reset()
    assert pool.recurrent.eq(0).all() and pool.latest.eq(0).all()
    assert (pool.recurrent.data_ptr(), pool.latest.data_ptr()) == before


def _settled(device: str):
    model = RecipePolicy(
        16, 32, operations=("play",), roles=("source",), history_slots=2, history_layers=2,
        compute_dtype=torch.bfloat16, heads=2,
    ).to(device)
    action = RecipeAction("play", 0, (RecipeOperand("source", "row", 1),), None)

    def frame(index: int) -> DecisionRecipes:
        rows = RecipeRows(2, np.arange(3, dtype=np.uint32), np.array([1, index], np.uint32), np.array([1., .25], np.float32))
        return DecisionRecipes(str(index), rows, (), (), RecipeRoutes((action,), None))

    old, new = frame(2), frame(3)
    targets = RecipeTargets((1,), new.entities, (1,), (0,))
    step = RecipeStep(old, 0, None, targets, after=new)
    same = RecipeStep(new, 0, None, RecipeTargets((), new.entities, ()), after=new)
    return model, model.prepare_settled_steps((step, same))


def test_static_history_packs_only_real_record_destinations_and_bounds() -> None:
    _, packed = _settled("cpu")
    records = history_records(packed)
    columns = prepare_static_history(([0, 2], [1, 1], packed), 16, records=records)
    empty = prepare_static_history(None, 16)
    assert columns is not None and empty is not None
    assert [(x.shape, x.dtype) for x in columns] == [(x.shape, x.dtype) for x in empty]
    assert all(x.ndim == 1 and x.dtype in (np.int32, np.float32) for x in columns)
    ids, offsets, weights, source, target, actions, operands, changes, positions, starts, advance = columns
    batch = packed.batch
    np.testing.assert_array_equal(ids[:batch.indices.size], batch.indices)
    np.testing.assert_array_equal(offsets[:batch.row_count + 1], batch.offsets)
    assert (offsets[batch.row_count:] == batch.indices.size).all()
    np.testing.assert_array_equal(weights[:batch.indices.size], batch.coefficients)
    np.testing.assert_array_equal(advance, [1, 0, 1] + [0] * 13)
    n_before, n_after, n_actions, n_operands, _ = records.sizes
    assert n_before and n_after
    assert packed.position_values is not None
    np.testing.assert_array_equal(positions[:packed.position_values.size], packed.position_values.ravel())
    changes = changes.reshape(-1, 2)
    real_changes = changes[changes[:, 0] >= 0]
    actual = np.concatenate((source[:n_before], target[:n_after], actions[:n_actions], operands[:n_operands], real_changes.ravel()))
    np.testing.assert_array_equal(actual, records.indices)
    np.testing.assert_array_equal(np.diff(starts), [1 + n_before + n_after, 0, 1] + [0] * 13)
    assert prepare_static_history(([0], [2], packed), 16) is None
    assert prepare_static_history(([0, 2], [1, 1], packed), 2) is None


@_CUDA
@torch.inference_mode()
def test_static_history_graph_respects_warmup_and_in_place_weight_refresh() -> None:
    torch.manual_seed(72)
    model, packed = _settled("cuda")
    model.enable_frozen_cache()
    assert model.history._pool_cache is not None
    pointers = [v.data_ptr() for v in model.history._pool_cache]
    pool = HistoryPool(model.history, 4)
    host = prepare_static_history(([0, 2], [1, 1], packed), 16)
    assert host is not None
    columns = tuple(torch.from_numpy(v).cuda() for v in host)
    ids = torch.full((16,), -1, dtype=torch.int32, device="cuda")
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        advance_static_history(model, pool, ids, columns)
    torch.cuda.current_stream().wait_stream(stream)
    with cuda_graph_capture(), torch.cuda.graph(graph, stream=stream):
        output = advance_static_history(model, pool, ids, columns)
    assert pool.recurrent.eq(0).all() and pool.latest.eq(0).all()

    ids[:3] = torch.tensor([3, 1, 0], device="cuda")
    for _ in range(2):
        pool.reset()
        graph.replay()
        vectors = model._encode_settled_vectors(packed)
        expected = model.history.extend_recurrent_packed([None, None], vectors, (1, 1))
        rows = output.view(16, 2, 32)
        for index, row in zip((0, 2), expected, strict=True):
            torch.testing.assert_close(rows[index], row.latest, rtol=1e-5, atol=1e-5)
        assert rows[1].eq(0).all() and rows[3:].eq(0).all()
        model.disable_frozen_cache()
        model.history.pooling_attention.value_proj.weight.mul_(0.2)
        model.enable_frozen_cache()
        assert [v.data_ptr() for v in model.history._pool_cache] == pointers


@pytest.mark.parametrize("changes", [24, 40])
def test_dense_settled_history_fits_real_batches_or_falls_back_without_truncation(changes: int) -> None:
    model, _ = _settled("cpu")
    action = RecipeAction("play", 0, (RecipeOperand("source", "row", 1),), None)
    rows = RecipeRows(changes, np.arange(changes + 1, dtype=np.uint32), np.ones(changes, np.uint32), None)
    frame = DecisionRecipes("dense", rows, (), (), RecipeRoutes((action,), None))
    indices = tuple(range(changes))
    updated = RecipeRows(changes, rows.offsets, np.full(changes, 2, np.uint32), None)
    after = DecisionRecipes("updated", updated, (), (), RecipeRoutes((action,), None))
    step = RecipeStep(frame, 0, None, RecipeTargets(indices, updated, indices), after=after)
    packed = model.prepare_settled_steps([step] * 32)
    columns = prepare_static_history((list(range(32)), [1] * 32, packed), 32)
    if changes == 40:
        assert columns is None
    else:
        assert columns is not None
        np.testing.assert_array_equal(np.diff(columns[-2]), np.diff(packed.boundaries) + 1)
