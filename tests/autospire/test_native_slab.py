"""Direct uploads must preserve CPU reference semantics and own their storage."""

import ctypes
from pathlib import Path

import numpy as np
import pytest
import torch

from autospire.config import CriticConfig
from autospire.critic_inputs import CriticDrawOrder, CriticInputs
from autospire.engine import native_batch, native_slab
from autospire.recipes import DecisionRecipes, RecipeAction, RecipeError, RecipeOperand, RecipeRoutes, RecipeRows
from autospire.representation.recipe_steps import RecipeStep, RecipeTargets
from autospire.torch_model.recipe_policy import RecipePolicy
from kernels import torch_device


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_slab_survives_replay_and_reuses_completed_slots(monkeypatch: pytest.MonkeyPatch) -> None:
    pool = torch_device.PinnedSlabPool()
    monkeypatch.setattr(torch_device, "pinned_slabs", pool)
    device = torch.device("cuda")
    streams = torch.cuda.Stream(), torch.cuda.Stream()

    def replay(i: int) -> list[torch.Tensor]:
        source = RecipeRows(1, np.array([0, 1], np.uint32), np.array([i], np.uint32), None)
        slab = native_slab.pack(device, (np.arange(200 + i, dtype=np.int32),), rows=(source,))
        assert slab is not None and slab.recipes is not None
        out = []
        for stream in streams:
            with torch.cuda.stream(stream):
                out.append(slab.transfer.bind(device)[slab.recipes.indices])
        return out

    for i in range(8):
        result = replay(i)
        for stream in streams:
            stream.synchronize()
        assert [column.item() for column in result] == [i, i]
    assert pool.stats() == dict(acquisitions=8, allocations=1, allocated_bytes=4096)


@pytest.fixture(autouse=True)
def install(monkeypatch: pytest.MonkeyPatch) -> None:
    release = Path(__file__).resolve().parents[2] / "vendor/spire-sim/target/campaign/release"
    library = next((path for path in release.glob("libspire_native.*") if path.suffix in {".dylib", ".so"}), None)
    if library is None:
        pytest.skip("requires built Rust engine")
    monkeypatch.setattr(native_batch, "_library", None)
    native_batch.install(ctypes.CDLL(str(library)))


def test_mixed_slab_preserves_slices_sparse_weights_and_storage() -> None:
    device = torch.device("cpu")
    source = RecipeRows(
        4, np.array([0, 1, 1, 3, 4], np.uint16), np.array([3, 5, 6, 9], np.uint16),
        np.array([1.5, 0, -1], np.float32), np.array([0, 2, 3], np.uint32),
    )
    tail = RecipeRows(1, np.array([0, 1], np.uint32), np.array([70000], np.uint32), None)
    unaligned = np.frombuffer(b"x" + np.array([-3, 9], np.int32).tobytes(), np.int32, offset=1)
    strided = np.array([3, 8, 5], np.uint8)[::2]
    weights = np.array([[0.5, 1.5]], np.float32)
    slab = native_slab.pack(device, (unaligned, None, strided), (weights,), rows=(source._slice(1, 3), tail))
    assert slab is not None and slab.recipes is not None
    batch = slab.recipes
    assert batch.row_counts == (2, 1)
    assert batch.offsets.tolist() == [0, 0, 2, 3]
    assert batch.indices.tolist() == [5, 6, 70000]
    assert batch.coefficients is not None and batch.coefficients.tolist() == [1, 0, 1]
    views = slab.transfer.bind(device)
    for column in (batch.offsets, batch.indices, batch.coefficients):
        assert not column.flags.writeable
        assert views[column].data_ptr() == column.ctypes.data
    for column in (unaligned, strided, weights):
        assert views[column].untyped_storage().data_ptr() == batch.indices.ctypes.data
        assert views[column].tolist() == column.ravel().tolist()
    weights.fill(0)
    strided.fill(0)
    tail.indices.fill(0)
    replay = slab.transfer.bind(device)
    assert replay[weights].tolist() == [0.5, 1.5]
    assert replay[strided].tolist() == [3, 5]
    assert replay[batch.indices].tolist() == [5, 6, 70000]


def test_slab_rejects_bad_span_before_publishing() -> None:
    invalid = RecipeRows(2, np.array([1, 3, 2], np.uint32), np.array([2], np.uint32), None)
    with pytest.raises(RecipeError, match="recipe span"):
        native_slab.pack(torch.device("cpu"), (), rows=(invalid,))


def test_actor_history_policy_and_critic_match_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(53)
    model = RecipePolicy(4100, 8, operations=("use", "wait"), roles=("source",), critic=CriticConfig(layers=1))
    rows = RecipeRows(2, np.arange(3, dtype=np.uint32), np.array([1, 2], np.uint32), np.array([0.5, 1.5], np.float32))
    actions = (RecipeAction("use", 0, (RecipeOperand("source", "row", 1),)), RecipeAction("wait", 1, ()))
    frame = DecisionRecipes("r", rows, (("context", 1), ("hand", 1)), (), RecipeRoutes(actions))
    item = model.prepare_decision(frame)
    step = RecipeStep(frame, 0, RecipeTargets((1,), rows, (1,)), item, after=frame)
    private = CriticInputs("r", CriticDrawOrder(np.array([4098, 0, 4099], np.uint32), np.zeros(3, np.uint32)),
                           None, None, None, None)

    def evaluate() -> tuple[torch.Tensor, ...]:
        settled = model.prepare_settled_steps((step,))
        root = model.prepare_root_batch((item, item), (1, 2), ([1], [1], settled)).bind(model.device)
        assert (root.uploaded is not None) == (native_batch._library is not None)
        caches = model._advance_histories_prepared((None, None), [1], [1], settled, root.history)
        states = model.decisions((item, item), caches, root=root)
        history = model.prepare_history_batch((((step, step), 2),))
        assert (history.transfer is not None) == (native_batch._library is not None)
        readout, = model.encode_prepared_history(history)
        requests = (((step, step), (0, 1), (True, True), False),)
        losses = model.training_batch_losses(requests, readout_rows=(readout[:2],))
        value = model.training_critic_values(requests, readout_rows=(readout[:2],), critic_inputs=(private, private))
        gradient, = torch.autograd.grad(losses.log_probs.sum() + readout.sum(), model.entities.embedding.weight)
        return states[0].root_log_probs, states[1].root_log_probs, readout, losses.log_probs, value, gradient

    actual = evaluate()
    monkeypatch.setattr(native_batch, "_library", None)
    torch.testing.assert_close(actual, evaluate())


def test_compact_history_keeps_pair_boundaries_without_rebuilding_descriptors(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = memoryview((ctypes.c_uint32 * 7)(0, 0, 2, 10, 11, 0x3F800000, 0x3F000000)).toreadonly()
    full = RecipeRows(2, np.frombuffer(raw, np.uint32, 3), np.frombuffer(raw, np.uint32, 2, 12),
                      np.frombuffer(raw, np.float32, 2, 20))
    groups = (full._slice(0, 1), full._slice(1, 2)) * 3
    monkeypatch.setattr(native_batch, "describe_csr", lambda _: pytest.fail("rebuilt split descriptors"))
    slab = native_slab.pack(torch.device("cpu"), (), rows=groups, compact=(full,) * 3)
    assert slab is not None and slab.recipes is not None
    batch = slab.recipes
    assert batch.row_counts == (1, 1) * 3
    assert batch.indices.tolist() == [10, 11] * 3
    assert batch.offsets.tolist() == [0, 0, 2, 2, 4, 4, 6]
    assert batch.coefficients is not None and batch.coefficients.tolist() == [1, 0.5] * 3


def test_history_slab_borrows_numpy_columns_with_distinct_storage(monkeypatch: pytest.MonkeyPatch) -> None:
    # Native settlement publishes NumPy slices. A restored step can also have
    # three separate buffers, so never infer either term address from offsets.
    dense = np.array([0, 1, 2, 9, 17, 0x3F800000, 0xBF000000], np.uint32)
    dense.setflags(write=False)
    native = RecipeRows(2, dense[:3], dense[3:5], dense[5:].view(np.float32))
    restored = RecipeRows(1, np.array([0, 1], np.uint32), np.array([7], np.uint32), np.array([0.25], np.float32))
    empty = RecipeRows(0, np.zeros(1, np.uint32), np.empty(0, np.uint32), np.empty(0, np.float32))
    monkeypatch.setattr(native_batch, "describe_csr", lambda _: pytest.fail("rebuilt split descriptors"))
    groups = (native._slice(0, 1), native._slice(1, 2), empty, restored)
    slab = native_slab.pack(torch.device("cpu"), (), rows=groups, compact=(native, empty, restored))
    assert slab is not None and slab.recipes is not None
    restored.indices.fill(0)
    batch = slab.recipes
    assert batch.row_counts == (1, 1, 0, 1)
    assert batch.offsets.tolist() == [0, 1, 2, 3]
    assert batch.indices.tolist() == [9, 17, 7]
    assert batch.coefficients is not None and batch.coefficients.tolist() == [1.0, -0.5, 0.25]
    assert not batch.coefficients.flags.writeable


def test_history_descriptor_uses_generic_path_for_strided_or_sparse_columns() -> None:
    offsets = np.arange(3, dtype=np.uint32)
    indices = np.arange(4, dtype=np.uint32)
    values = np.ones(2, np.float32)
    assert native_batch.describe_history([RecipeRows(2, offsets, indices[::2], values)]) is None
    assert native_batch.describe_history([RecipeRows(2, offsets, indices[:2], values, indices[:2])]) is None
