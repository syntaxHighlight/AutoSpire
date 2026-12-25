from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from autospire.config import CharacterExpertsConfig, CriticConfig
from autospire.critic_inputs import CriticInputs
from autospire.recipes import RecipeAction
from autospire.torch_model.layers import TransformerLayer, TransformerStack, refresh_training_weights
from autospire.torch_model.recipe_policy import RecipePolicy, RecipeStep


def _policy() -> RecipePolicy:
    from autospire.representation.scene_schema import OPERATIONS, ROLES

    return RecipePolicy(
        32, 16, operations=OPERATIONS, roles=ROLES, schedule="AB | C",
        heads=2, compute_dtype=torch.bfloat16, critic=CriticConfig(layers=2),
    )


def _step() -> RecipeStep:
    from tests.autospire.conftest import native_decision, native_step

    actions = (RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()))
    before = native_decision("r0", [[1], [2]], actions=actions)
    after = native_decision("r1", [[1], [2]], actions=actions, previous=before, pairs=((0, 1),))
    return native_step(before, after, 0)


class _WeightCasts(TorchDispatchMode):
    """Identify parameter casts and QKV concatenations independently of activation shapes."""

    def __init__(self, policy: RecipePolicy | TransformerStack) -> None:
        super().__init__()
        self.sources = {p.data_ptr() for p in policy.parameters()}
        if isinstance(policy, RecipePolicy) and policy.successor_head._teacher is not None:
            self.sources.update(p.data_ptr() for p in policy.successor_head._teacher.entities.parameters())
        self.concatenated: list[torch.Tensor] = []
        self.casts: list[torch.Size] = []

    def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
        result = func(*args, **(kwargs or {}))
        if func == torch.ops.aten.cat.default and all(
            t.untyped_storage().data_ptr() in self.sources for t in args[0]
        ):
            self.concatenated.append(result)  # Keep the allocator from recycling a tracked address.
            self.sources.add(result.data_ptr())
        if func in (torch.ops.aten._to_copy.default, torch.ops.aten.copy_.default):
            source = args[0] if func == torch.ops.aten._to_copy.default else args[1]
            if result.dtype == torch.bfloat16 and source.dtype == torch.float32 and source.data_ptr() in self.sources:
                self.casts.append(source.shape)
        return result


def _forwards(policy: RecipePolicy, step: RecipeStep) -> tuple[torch.Tensor, ...]:
    decision = policy.decisions((policy.prepare_decision(step.decision),))[0]
    logits = policy.training_critic_values(
        (((step,), (0,), (False,), False),),
        critic_inputs=(CriticInputs(step.decision.revision, None, None, None, None, None),),
    )
    from autospire.torch_model.successor import prepare_teacher_targets

    targets = policy.successor_head.targets_from_prepared(
        prepare_teacher_targets((step,), scene_encoder=policy.scene_encoder, device=policy.device),
        entities=policy.entities, scene_encoder=policy.scene_encoder, removed=policy.removed, device=policy.device,
    )
    return decision.root_log_probs, logits, decision.context_tokens, targets


def test_frozen_forwards_reuse_compute_weights_after_update() -> None:
    policy, step = _policy(), _step()
    keys = set(policy.state_dict())
    policy.scene_ema_parameters()
    with torch.no_grad(), _WeightCasts(policy) as eager:
        reference = _forwards(policy, step)
    assert (32, 16) in eager.casts and (48, 16) in eager.casts
    with torch.inference_mode(), policy.frozen_weights(), _WeightCasts(policy) as frozen:
        torch.testing.assert_close(_forwards(policy, step), reference)
    assert not frozen.casts
    assert not policy._frozen_cache_valid
    assert set(policy.state_dict()) == keys
    block = policy.scene.blocks[0]
    layers = (block.self_attention.out_proj, block.feed_forward_in, block.feed_forward_out)
    copies = [layer.frozen_weight for layer in layers]
    embedding = policy.entities._embedding_buf.tensor
    assert embedding is not None and not embedding.is_inference()
    with torch.no_grad():
        for layer in layers:
            layer.weight.add_(0.1)
        policy.entities.embedding.weight.add_(0.25)
        updated = _forwards(policy, step)
    with policy.frozen_weights(), _WeightCasts(policy) as refreshed:
        torch.testing.assert_close(_forwards(policy, step), updated)
    assert not refreshed.casts
    assert policy.entities._embedding_buf.tensor is embedding
    torch.testing.assert_close(embedding, policy.entities.embedding.weight.bfloat16())
    for layer, old in zip(layers, copies, strict=True):
        assert layer.frozen_weight is old
        torch.testing.assert_close(old, layer.weight.bfloat16())
    assert not torch.equal(reference[2], updated[2])


def test_exception_disables_snapshot_and_restores_gradients() -> None:
    policy, step = _policy(), _step()
    with pytest.raises(RuntimeError, match="abort"), policy.frozen_weights():
        raise RuntimeError("abort")
    assert not policy._frozen_cache_valid
    decision = policy.decisions((policy.prepare_decision(step.decision),))[0]
    decision.root_log_probs[0].backward()
    for name in ("entities.embedding.weight", "entities.entity_ffn_out.weight", "scene.blocks.0.feed_forward_in.weight"):
        grad = policy.get_parameter(name).grad
        assert grad is not None and grad.dtype == torch.float32 and grad.count_nonzero()


def test_migration_rebuilds_active_cache_on_destination() -> None:
    policy = _policy()
    policy.enable_frozen_cache()
    old = policy.entities._embedding_buf.tensor
    policy.to("cuda" if torch.cuda.is_available() else "meta")
    new = policy.entities._embedding_buf.tensor
    assert new is not None and new is not old and new.device == policy.device
    block = policy.scene.blocks[0]
    projection = block.self_attention.out_proj.frozen_weight
    assert projection is not None and projection.device == policy.device


def test_ema_refreshes_and_restores_embedding_in_place() -> None:
    from autospire.torch_model.successor import prepare_teacher_targets

    policy, step = _policy(), _step()
    snapshot = policy.scene_ema_parameters()
    teacher = policy.successor_head._teacher
    assert teacher is not None
    cache = teacher.entities._embedding_buf.tensor
    assert cache is not None
    prepared = prepare_teacher_targets((step,), scene_encoder=policy.scene_encoder, device=policy.device)
    before = policy.successor_head.targets_from_prepared(
        prepared, entities=policy.entities, scene_encoder=policy.scene_encoder,
        removed=policy.removed, device=policy.device,
    )
    with torch.no_grad():
        policy.entities.embedding.weight.add_(1)
    policy.advance_scene_ema(0.5)
    assert teacher.entities._embedding_buf.tensor is cache
    torch.testing.assert_close(cache, (snapshot["entities.embedding.weight"] + 0.5).bfloat16())
    after = policy.successor_head.targets_from_prepared(
        prepared, entities=policy.entities, scene_encoder=policy.scene_encoder,
        removed=policy.removed, device=policy.device,
    )
    assert not torch.equal(before, after)
    policy.load_scene_ema_parameters(snapshot)
    assert teacher.entities._embedding_buf.tensor is cache
    restored = policy.successor_head.targets_from_prepared(
        prepared, entities=policy.entities, scene_encoder=policy.scene_encoder,
        removed=policy.removed, device=policy.device,
    )
    torch.testing.assert_close(restored, before)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_actor_replay_and_critic_do_not_recast_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from autospire.torch_model.recipe_runtime import RecipeActor, _Request, _RootInputs

    monkeypatch.setenv("AUTOSPIRE_CUDA_GRAPH", "1")
    from autospire.representation.scene_schema import OPERATIONS, ROLES

    policy = RecipePolicy(
        32, 64, operations=OPERATIONS, roles=ROLES, schedule="AB | C",
        heads=4, compute_dtype=torch.bfloat16, critic=CriticConfig(layers=2),
    ).cuda().eval()
    step = _step()
    policy.scene_ema_parameters()

    async def exercise() -> None:
        async with RecipeActor(policy, width=1, wait_seconds=0, work_limit=128, concurrency=1) as actor:
            root = _RootInputs(policy.prepare_decision(step.decision))
            requests = [_Request(root, 42, 1, 0, lambda _: None, lambda _: None, lambda: False)]
            prepared_capture = actor._prepare_batch(requests)
            assert prepared_capture.static is not None

            def profile() -> None:
                with _WeightCasts(policy) as capture:
                    reference, = actor._sample(requests, prepared_capture)
                assert not capture.casts
                policy.scene.seal_cuda_graphs()
                prepared_replay = actor._prepare_batch(requests)
                hits = policy.scene.cuda_graph_stats()["hits"]
                with torch.no_grad(), torch.profiler.profile() as profiler, _WeightCasts(policy) as replay:
                    sample, = actor._sample(requests, prepared_replay)
                    _forwards(policy, step)
                assert any(e.device_type == torch.autograd.DeviceType.CUDA for e in profiler.events())
                assert policy.scene.cuda_graph_stats()["hits"] > hits
                assert sample.ordinal == reference.ordinal
                assert sample.logp == pytest.approx(reference.logp, abs=0.005)
                assert not replay.casts

            await actor.run(profile)

    asyncio.run(exercise())


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_training_weights_avoid_microbatch_projection_casts_and_concatenations(device: str) -> None:
    stack = TransformerStack(
        32, 4, 2, 64, expert_layers=(0,), shared_hidden=16, expert_hidden=32, characters=("A", "B"),
    ).to(device)
    x = torch.randn(45, 32, device=device)

    def attend(
        qkv: torch.Tensor,
        q_norm: torch.nn.RMSNorm | None = None,
        k_norm: torch.nn.RMSNorm | None = None,
        *,
        inplace: bool = False,
    ) -> torch.Tensor:
        del q_norm, k_norm, inplace
        q, k, v = qkv.unbind(1)
        return q + k + v

    def run() -> None:
        stack.packed(
            x, attend, compute_dtype=torch.bfloat16, normalize=False,
            character_slices=(("A", 0, 22), ("B", 22, 45)), layer_order=(0, 1, 0),
        ).sum().backward()

    with _WeightCasts(stack) as eager:
        run()
    assert (96, 32) in eager.casts
    with _WeightCasts(stack) as refresh:
        refresh_training_weights(stack)
    assert refresh.concatenated
    with _WeightCasts(stack) as training:
        run()
        run()
    assert not training.casts
    assert not training.concatenated

    # No-grad Learner passes (e.g. GAE frozen Critic predictions)
    # must also reuse training_weights without re-casting or concatenating experts.
    with torch.no_grad(), _WeightCasts(stack) as no_grad_cached:
        cached_out = stack.packed(
            x, attend, compute_dtype=torch.bfloat16, normalize=False,
            character_slices=(("A", 0, 22), ("B", 22, 45)), layer_order=(0, 1, 0),
        )
    assert not no_grad_cached.casts
    assert not no_grad_cached.concatenated
    # Explicit frozen cache (FrozenLinear.frozen) must still take precedence over training_weights in no-grad mode.
    for b in stack.blocks:
        b.self_attention.qkv_proj.publish_compute_weights(torch.bfloat16)
        assert b.self_attention.qkv_proj.frozen_weight is not None
        b.self_attention.qkv_proj.frozen_weight.zero_()
    with torch.no_grad():
        frozen_out = stack.packed(
            x, attend, compute_dtype=torch.bfloat16, normalize=False,
            character_slices=(("A", 0, 22), ("B", 22, 45)), layer_order=(0, 1, 0),
        )
    for b in stack.blocks:
        b.self_attention.qkv_proj.clear_compute_weights(release=True)
    assert not torch.allclose(frozen_out, cached_out)
    for layer in stack.blocks:
        layer.clear_compute_weights(release=True)
    with torch.no_grad():
        eager_out = stack.packed(
            x, attend, compute_dtype=torch.bfloat16, normalize=False,
            character_slices=(("A", 0, 22), ("B", 22, 45)), layer_order=(0, 1, 0),
        )
    torch.testing.assert_close(cached_out, eager_out, rtol=2e-2, atol=2e-2)


def test_critic_only_snapshot_does_not_block_nested_full_frozen_weights() -> None:
    policy, step = _policy(), _step()
    with policy.frozen_weights(critic_only=True):
        assert not policy._frozen_cache_valid
        assert not policy.scene.blocks[0].self_attention.qkv_proj.frozen
        with policy.frozen_weights(), _WeightCasts(policy) as nested:
            assert policy._frozen_cache_valid
            assert policy.scene.blocks[0].self_attention.qkv_proj.frozen
            decision, = policy.decisions((policy.prepare_decision(step.decision),))
            assert decision.root_log_probs.numel() > 0
        assert not nested.casts
        assert not policy._frozen_cache_valid
    assert not policy._frozen_cache_valid


@pytest.mark.parametrize("use_experts", [False, True])
def test_critic_only_frozen_weights_preserves_training_weights_in_place(use_experts: bool) -> None:
    from autospire.representation.scene_schema import OPERATIONS, ROLES

    experts = CharacterExpertsConfig("AB", 8, 8, ("Ironclad", "Silent")) if use_experts else None
    policy = RecipePolicy(
        32, 16, operations=OPERATIONS, roles=ROLES, schedule="AB | C",
        heads=2, compute_dtype=torch.bfloat16, critic=CriticConfig(layers=2),
        character_experts=experts,
    )
    refresh_training_weights(policy)

    def block_ptrs(block: TransformerLayer) -> tuple[int, ...]:
        cw = block.compute_weights
        assert cw is not None
        ptrs = [t.data_ptr() for t in cw.attention.copies]
        for key in sorted(cw.ffns, key=lambda item: "" if item is None else item):
            ptrs.extend(t.data_ptr() for t in cw.ffns[key].copies)
        if cw.frozen_ffn is not None:
            ptrs.extend((cw.frozen_ffn.inputs.data_ptr(), cw.frozen_ffn.outputs.data_ptr()))
        return tuple(ptrs)

    blocks = policy.critic.transformer.blocks
    for block in blocks:
        assert block.compute_weights is not None
        assert block.compute_weights.frozen is False
    before_ptrs = [block_ptrs(block) for block in blocks]

    with (
        patch.object(TransformerLayer, "fused_ffn_parameters", side_effect=AssertionError("repacked FFN")),
        policy.frozen_weights(critic_only=True),
    ):
        # On CPU, CriticHead activates blocks[:-1]; on CUDA, all blocks are active.
        expected_frozen = len(blocks) if policy.device.type == "cuda" else len(blocks) - 1
        for idx, block in enumerate(blocks):
            assert block.compute_weights is not None
            assert block.compute_weights.frozen is (idx < expected_frozen)
            assert block_ptrs(block) == before_ptrs[idx]

    for idx, block in enumerate(blocks):
        assert block.compute_weights is not None
        assert block.compute_weights.frozen is False
        assert not block.self_attention.qkv_proj.frozen
        assert not block.self_attention.out_proj.frozen
        assert block_ptrs(block) == before_ptrs[idx]


def test_frozen_linear_is_bias_free() -> None:
    from autospire.torch_model.frozen_weights import FrozenLinear

    layer = FrozenLinear(8, 16)
    assert layer.bias is None
    assert not hasattr(layer, "_bias_buf")
    assert not hasattr(layer, "frozen_bias")
    with pytest.raises(ValueError, match="FrozenLinear is bias-free"):
        FrozenLinear(8, 16, bias=True)
    with pytest.raises(ValueError, match="FrozenLinear is bias-free"):
        FrozenLinear(8, 16, True)
