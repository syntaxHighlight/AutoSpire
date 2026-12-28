"""Direct uploads must preserve CPU reference semantics and own their storage."""


import numpy as np
import pytest
import torch

from autospire.config import CriticConfig
from autospire.engine import packing as native_slab
from autospire.engine.native import default_extension_path
from autospire.recipes import RecipeAction, RecipeError, RecipeOperand, RecipeRows
from autospire.representation.critic_inputs import CriticDrawOrder, CriticInputs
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
    from tests.autospire._native_support import native_decision, native_step

    torch.manual_seed(53)
    model = RecipePolicy(4100, 8, operations=OPERATIONS, roles=ROLES, critic=CriticConfig(layers=1))
    # Give critic readout non-trivial weights so the four output columns are clearly distinct.
    with torch.no_grad():
        for head in (model.critic.readout_between, model.critic.readout_combat):
            head.weight.normal_(0.0, 0.5)
            head.bias.copy_(torch.tensor([0.2, -0.35, 0.7, -0.15]))

    actions_a = (
        RecipeAction("play_card", 0, (RecipeOperand("source", "row", 1), RecipeOperand("target", "row", 2))),
        RecipeAction("play_card", 1, (RecipeOperand("source", "row", 1),)),
        RecipeAction("end_turn", 2, ()),
    )
    frame_a = native_decision(
        "ra", [[1], [2], [3]], coefficients=[0.5, 1.5, 0.75],
        sections=(("player", 1), ("hand", 1), ("enemies", 1)), actions=actions_a,
    )
    after_a = native_decision(
        "ra2", [[1], [2], [3]], coefficients=[0.5, 1.5, 0.75],
        sections=(("player", 1), ("hand", 1), ("enemies", 1)), actions=actions_a,
    )

    actions_b = (
        RecipeAction("play_card", 0, (RecipeOperand("source", "row", 1),)),
        RecipeAction("end_turn", 1, ()),
    )
    frame_b = native_decision(
        "rb", [[4], [2]], coefficients=[1.25, 0.25],
        sections=(("player", 1), ("hand", 1)), actions=actions_b,
    )
    after_b = native_decision(
        "rb2", [[4], [2]], coefficients=[1.25, 0.25],
        sections=(("player", 1), ("hand", 1)), actions=actions_b,
    )

    item_a = model.prepare_decision(frame_a)
    item_b = model.prepare_decision(frame_b)
    step_a = native_step(frame_a, after_a, 1, prepared=item_a)
    step_b = native_step(frame_b, after_b, 0, prepared=item_b)
    private_a = CriticInputs(
        "ra", CriticDrawOrder(np.array([4098, 0, 4099], np.uint32), np.array([0, 1, 0], np.uint32)),
        None, None, None, None,
    )
    private_b = CriticInputs(
        "rb", CriticDrawOrder(np.array([4097, 4099], np.uint32), np.array([1, 0], np.uint32)),
        None, None, None, None,
    )

    # 1. Batched slab path under test.
    root = model.prepare_root_batch((item_a, item_b), (1, 2)).bind(model.device)
    assert root.uploaded is not None
    states = model.decisions((item_a, item_b), root=root)
    requests = (((step_a, step_b), (0, 1), (True, True)),)
    prepared = model.prepare_training_batch(requests, critic_inputs=(private_a, private_b))
    assert prepared.transfer is not None
    losses = model.training_batch_losses(requests, critic_inputs=(private_a, private_b), prepared=prepared)
    assert losses.critic_logits is not None
    critic_values = model.training_critic_values(requests, critic_inputs=(private_a, private_b))
    shared_grad, = torch.autograd.grad(losses.log_probs.sum(), model.entities.embedding.weight)

    # 2. Independent per-sample reference path with native slab packing disabled
    #    (never calls training_critic_values or batched training_batch_losses).
    monkeypatch.setattr(native_slab, "pack", lambda *args, **kwargs: None)
    ref_state_a = model.decisions((item_a,))[0]
    ref_state_b = model.decisions((item_b,))[0]
    ref_log_probs = torch.stack((
        ref_state_a.root_log_probs[step_a.command_ordinal],
        ref_state_b.root_log_probs[step_b.command_ordinal],
    ))
    ref_grad, = torch.autograd.grad(ref_log_probs.sum(), model.entities.embedding.weight)

    def _independent_critic(state_tokens: torch.Tensor, priv: CriticInputs, scene_kind: int) -> torch.Tensor:
        layout = model.critic.plan_batch((0, state_tokens.shape[0]), (priv,), scene_kinds=(scene_kind,))
        batch = layout.bind(model.device, None)
        return model.critic.forward_prepared(batch, state_tokens, None, None, model.entities.embedding)[0]

    with torch.no_grad():
        ref_critic_values = torch.stack((
            _independent_critic(ref_state_a.context_tokens, private_a, item_a.scene_kind),
            _independent_critic(ref_state_b.context_tokens, private_b, item_b.scene_kind),
        ))

    # Sanity-check input asymmetry and distinct critic columns so swaps/shifts cannot mask errors.
    assert not torch.allclose(ref_critic_values[0], ref_critic_values[1], atol=1e-4)
    assert not torch.allclose(ref_critic_values[:, 0], ref_critic_values[:, 1], atol=1e-4)
    assert not torch.allclose(ref_critic_values[:, 1], ref_critic_values[:, 2], atol=1e-4)
    assert torch.any(ref_grad[2] != 0).item()

    torch.testing.assert_close(states[0].root_log_probs, ref_state_a.root_log_probs)
    torch.testing.assert_close(states[1].root_log_probs, ref_state_b.root_log_probs)
    torch.testing.assert_close(losses.log_probs, ref_log_probs)
    torch.testing.assert_close(losses.critic_logits, ref_critic_values)
    torch.testing.assert_close(critic_values, ref_critic_values)
    torch.testing.assert_close(shared_grad, ref_grad)
