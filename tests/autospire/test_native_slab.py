"""Direct uploads must preserve CPU reference semantics and own their storage."""


import numpy as np
import pytest
import torch

from autospire.config import CriticConfig
from autospire.critic_inputs import CriticDrawOrder, CriticInputs
from autospire.engine import packing as native_slab
from autospire.engine.native import default_extension_path
from autospire.recipes import RecipeAction, RecipeError, RecipeOperand, RecipeRows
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
def require_native_ext() -> None:
    if not default_extension_path().is_file():
        pytest.skip("requires built Rust engine")


def test_mixed_slab_preserves_slices_dense_weights_and_storage() -> None:
    device = torch.device("cpu")
    source = RecipeRows(
        4, np.array([0, 1, 1, 3, 4], np.uint16), np.array([3, 5, 6, 9], np.uint16),
        np.array([1.5, 1.0, 0.0, -1.0], np.float32),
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


def test_actor_policy_and_critic_match_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.representation.scene_schema import OPERATIONS, ROLES
    from tests.autospire.conftest import native_decision, native_step

    torch.manual_seed(53)
    model = RecipePolicy(4100, 8, operations=OPERATIONS, roles=ROLES, critic=CriticConfig(layers=1))
    actions = (RecipeAction("play_card", 0, (RecipeOperand("source", "row", 1),)), RecipeAction("end_turn", 1, ()))
    frame = native_decision(
        "r", [[1], [2]], coefficients=[0.5, 1.5],
        sections=(("player", 1), ("hand", 1)), actions=actions,
    )
    after = native_decision(
        "r2", [[1], [2]], coefficients=[0.5, 1.5],
        sections=(("player", 1), ("hand", 1)), actions=actions,
        previous=frame, pairs=((1, 1),),
    )
    item = model.prepare_decision(frame)
    step = native_step(frame, after, 0, prepared=item)
    private = CriticInputs("r", CriticDrawOrder(np.array([4098, 0, 4099], np.uint32), np.zeros(3, np.uint32)),
                           None, None, None, None)

    def evaluate() -> tuple[torch.Tensor, ...]:
        root = model.prepare_root_batch((item, item), (1, 2)).bind(model.device)
        assert root.uploaded is not None
        states = model.decisions((item, item), root=root)
        requests = (((step, step), (0, 1), (True, True), False),)
        losses = model.training_batch_losses(requests)
        value = model.training_critic_values(requests, critic_inputs=(private, private))
        gradient, = torch.autograd.grad(losses.log_probs.sum(), model.entities.embedding.weight)
        return states[0].root_log_probs, states[1].root_log_probs, losses.log_probs, value, gradient

    actual = evaluate()
    torch.testing.assert_close(actual, evaluate())
