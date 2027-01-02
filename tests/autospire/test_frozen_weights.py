from __future__ import annotations

from typing import Any

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from autospire.config import CharacterExpertsConfig, CriticConfig
from autospire.recipes import RecipeAction
from autospire.representation.critic_inputs import CriticInputs
from autospire.torch_model.layers import TransformerLayer, TransformerStack, refresh_training_weights
from autospire.torch_model.recipe_policy import RecipePolicy, RecipeStep


def _policy() -> RecipePolicy:
    from autospire.representation.scene_schema import OPERATIONS, ROLES

    return RecipePolicy(
        32, 16, operations=OPERATIONS, roles=ROLES, schedule="AB",
        heads=2, compute_dtype=torch.bfloat16, critic=CriticConfig(layers=2),
    )


def _step() -> RecipeStep:
    from tests.autospire.conftest import native_decision, native_step

    actions = (RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ()))
    before = native_decision("r0", [[1], [2]], actions=actions)
    after = native_decision("r1", [[1], [2]], actions=actions)
    return native_step(before, after, 0)


class _WeightCasts(TorchDispatchMode):
    """Identify parameter casts and QKV concatenations independently of activation shapes."""

    def __init__(self, policy: RecipePolicy | TransformerStack) -> None:
        super().__init__()
        self.sources = {p.data_ptr() for p in policy.parameters()}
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
        (((step,), (0,), (False,)),),
        critic_inputs=(CriticInputs(step.decision.revision, None, None, None, None, None),),
    )
    return decision.root_log_probs, logits, decision.context_tokens


def test_frozen_forwards_reuse_compute_weights_after_update() -> None:
    policy, step = _policy(), _step()
    keys = set(policy.state_dict())
    with torch.no_grad(), _WeightCasts(policy) as eager:
        reference = _forwards(policy, step)
    assert (64, 16) in eager.casts and (16, 64) in eager.casts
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
    assert old is not None
    if policy.device.type == "cuda":
        assert new is None
    else:
        assert new is not None and new is not old and new.device == policy.device
    block = policy.scene.blocks[0]
    projection = block.self_attention.out_proj.frozen_weight
    assert projection is not None and projection.device == policy.device


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_actor_replay_and_critic_do_not_recast_parameters(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    from contextlib import closing
    from pathlib import Path

    from autospire.engine.native import default_extension_path, load_native_extension
    from autospire.engine.rollout import NativeRollout
    from autospire.engine.training_vocabulary import InstalledVocabulary, numeric_symbol_ids
    from autospire.representation.scene_layout import unpack_native_eager_batch
    from autospire.representation.scene_schema import OPERATIONS, ROLES
    from autospire.torch_model.recipe_runtime import RecipeActor
    from tests.autospire._native_support import native_step

    root = Path(__file__).resolve().parents[2]
    fork = root / "vendor/spire-sim"
    if not default_extension_path(fork).is_file():
        pytest.skip("requires built Rust engine")

    monkeypatch.setenv("AUTOSPIRE_CUDA_GRAPH", "1")
    vocab = InstalledVocabulary.load(load_native_extension(fork), root, fork)
    policy = RecipePolicy(
        vocab.table_size,
        64,
        operations=OPERATIONS,
        roles=ROLES,
        schedule="AB",
        heads=4,
        compute_dtype=torch.bfloat16,
        critic=CriticConfig(layers=2),
        critic_move_count=len(vocab.moves),
        numeric_symbol_ids=numeric_symbol_ids(vocab),
    ).cuda().eval()

    starts = [("Ironclad", "frozen-cuda-graph", 0, "r0", 0, 42, True, False)]
    run = NativeRollout.new_batched(
        vocab, starts, workers=1, capacity=1, privileged=False, max_steps=8, timeout_ms=5000, scene_depth=5,
    )

    async def exercise() -> None:
        with closing(run):
            batch_obj, _, _ = run.take_batch(1, 1, 65536, 5000)
            assert batch_obj is not None and len(batch_obj) == 1
            eager_item, = unpack_native_eager_batch(batch_obj, scene_depth=5)
            step = native_step(eager_item.decision, eager_item.decision, 0)

            async with RecipeActor(policy, width=1, wait_seconds=0, work_limit=128, concurrency=1) as actor:
                assert actor.graphs is not None
                graphs = actor.graphs
                static_capture = graphs.prepare_native_batch(batch_obj)
                assert static_capture is not None

                def profile() -> None:
                    with _WeightCasts(policy) as capture:
                        flight = graphs.launch_native(static_capture, len(batch_obj))
                        assert flight is not None
                        ref_ords, ref_logps = graphs.finish_native(flight)
                        assert ref_logps is not None
                    assert not capture.casts
                    policy.scene.seal_cuda_graphs()
                    static_replay = graphs.prepare_native_batch(batch_obj)
                    assert static_replay is not None
                    replays = policy.scene.cuda_graph_stats()["replays"]
                    with torch.no_grad(), torch.profiler.profile() as profiler, _WeightCasts(policy) as replay:
                        replay_flight = graphs.launch_native(static_replay, len(batch_obj))
                        assert replay_flight is not None
                        rep_ords, rep_logps = graphs.finish_native(replay_flight)
                        assert rep_logps is not None
                        _forwards(policy, step)
                    assert any(e.device_type == torch.autograd.DeviceType.CUDA for e in profiler.events())
                    assert policy.scene.cuda_graph_stats()["replays"] > replays
                    assert rep_ords == ref_ords
                    assert rep_logps[0] == pytest.approx(ref_logps[0], abs=0.005)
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
    assert not refresh.concatenated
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
    from autospire.torch_model.frozen_weights import clear_compute_weights, publish_compute_weights

    for b in stack.blocks:
        publish_compute_weights(b.self_attention.qkv_proj, torch.bfloat16)
        assert b.self_attention.qkv_proj.frozen_weight is not None
        b.self_attention.qkv_proj.frozen_weight.zero_()
    with torch.no_grad():
        frozen_out = stack.packed(
            x, attend, compute_dtype=torch.bfloat16, normalize=False,
            character_slices=(("A", 0, 22), ("B", 22, 45)), layer_order=(0, 1, 0),
        )
    for b in stack.blocks:
        clear_compute_weights(b.self_attention.qkv_proj, release=True)
    assert not torch.allclose(frozen_out, cached_out)
    clear_compute_weights(stack, release=True)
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
        32, 16, operations=OPERATIONS, roles=ROLES, schedule="AB",
        heads=2, compute_dtype=torch.bfloat16, critic=CriticConfig(layers=2),
        character_experts=experts,
    )
    refresh_training_weights(policy)

    def block_ptrs(block: TransformerLayer) -> tuple[int, ...]:
        from autospire.torch_model.frozen_weights import iter_compute_bindings

        ptrs: list[int] = []
        for binding in iter_compute_bindings(block):
            assert binding.buffer.tensor is not None
            ptrs.append(binding.buffer.tensor.data_ptr())
        return tuple(ptrs)

    blocks = policy.critic.transformer.blocks
    for block in blocks:
        assert block.compute_weights is not None
        assert block.compute_weights.frozen is False
    before_ptrs = [block_ptrs(block) for block in blocks]

    with policy.frozen_weights(critic_only=True):
        for idx, block in enumerate(blocks):
            assert block.compute_weights is not None
            assert block.compute_weights.frozen is True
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


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")),
])
def test_refresh_training_weights_tracks_adamw_updates_for_zero_init_action_head(device: str) -> None:
    """AdamW-updated FrozenLinear BF16 caches (including zero-init ActionHead layers) must refresh every step."""
    from autospire.config import OptimizerConfig
    from autospire.representation.scene_schema import OPERATIONS, ROLES
    from autospire.training.optimizing import make_optimizer
    from autospire.training.rloo_update import commit_gradient_step

    torch.manual_seed(0)
    policy = RecipePolicy(
        32, 16, operations=OPERATIONS, roles=ROLES, schedule="AB",
        heads=2, compute_dtype=torch.bfloat16, critic=CriticConfig(layers=1),
    ).to(device)
    step = _step()
    opt = make_optimizer(policy, OptimizerConfig(learning_rate=1e-2, weight_decay=0.0))
    policy.train()
    policy.refresh_training_weights()

    film = policy.action_head.scene_film
    cross_out = policy.action_head.cross_attn.out_proj
    cross_qkv = policy.action_head.cross_attn.qkv_proj
    v0_film = film.weight._version
    v0_out = cross_out.weight._version

    def _loss() -> torch.Tensor:
        dec = policy.decisions((policy.prepare_decision(step.decision),))[0]
        return -dec.root_log_probs[0]

    # Step 1 updates zero-initialized scene_film and cross_attn.out via AdamW.
    _loss().backward()
    commit_gradient_step(policy, opt, max_grad_norm=None, critic_max_grad_norm=None)
    assert film.weight._version > v0_film
    assert cross_out.weight._version > v0_out
    assert film.weight.abs().max().item() > 0.0
    assert cross_out.weight.abs().max().item() > 0.0
    if device == "cuda":
        assert film._weight_buf.tensor is not None
        assert cross_out._weight_buf.tensor is not None
        torch.testing.assert_close(film._weight_buf.tensor, film.weight.detach().bfloat16())
        torch.testing.assert_close(cross_out._weight_buf.tensor, cross_out.weight.detach().bfloat16())

    # Step 2 must backprop non-zero gradients through updated cross_attn.out into cross_attn.qkv.
    opt.zero_grad(set_to_none=True)
    _loss().backward()
    assert cross_qkv.weight.grad is not None and cross_qkv.weight.grad.abs().max().item() > 0.0

    # Training-cached forward must match fresh eval forward (no drift between BF16 cache and FP32 master).
    with torch.no_grad():
        cached_lp = policy.decisions((policy.prepare_decision(step.decision),))[0].root_log_probs.clone()
    policy.clear_compute_weights("all", release=True)
    with torch.no_grad(), policy.frozen_weights():
        fresh_lp = policy.decisions((policy.prepare_decision(step.decision),))[0].root_log_probs.clone()
    torch.testing.assert_close(cached_lp, fresh_lp, rtol=1e-2, atol=1e-2)
