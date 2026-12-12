"""Unit tests for CUDA Graph helpers, in-place frozen-cache refresh, and CUDA parity."""

from __future__ import annotations

from struct import pack

import numpy as np
import pytest
import torch

from autospire import public_decision_pb as wire
from autospire.config import CharacterExpertsConfig
from autospire.recipes import DecisionRecipes
from autospire.torch_model.layers import (
    TransformerStack,
    _CudaGraphCache,
    cuda_graph_enabled,
    cuda_graph_key,
    pack_static_grouped_slices,
    pack_static_scene_tiles,
    tile_capacity,
)
from autospire.torch_model.recipe_policy import RecipePolicy
from kernels.torch_scene_attention import PackedSceneAttention


def _make_decision(entities: list[int], action_count: int = 2, *, table_size: int = 32) -> DecisionRecipes:
    rows = wire.RecipeRows(
        row_count=len(entities),
        offsets_u32=pack(f"<{len(entities) + 1}I", *range(len(entities) + 1)),
        indices_u32=pack(f"<{len(entities)}I", *entities),
    )
    actions = [wire.RecipeActionRoute(operation="end")]
    for i in range(1, action_count):
        actions.append(wire.RecipeActionRoute(operation="play", command_ordinal=i))
    frame = wire.DecisionRecipes(
        revision="decision",
        vocabulary_id="test",
        entities=rows,
        routes=wire.RecipeRouteDomain(actions=actions),
    )
    return DecisionRecipes.from_wire(
        wire.DecisionRecipes.from_binary(frame.to_binary()),
        revision="decision",
        table_size=table_size,
    )


def test_tile_capacity_bucketing() -> None:
    assert tile_capacity(0) == 16
    assert tile_capacity(1) == 16
    assert tile_capacity(16) == 16
    assert tile_capacity(17) == 32
    assert tile_capacity(32) == 32
    assert tile_capacity(33) == 48
    assert tile_capacity(48) == 48
    assert tile_capacity(49) == 64
    assert tile_capacity(65) == 96
    assert tile_capacity(512) == 512
    assert tile_capacity(513) == 640
    assert tile_capacity(640) == 640


def test_pack_static_scene_tiles_variable_and_empty_scenes() -> None:
    starts = (0, 10, 10, 45, 78)
    bucket_len = 128
    offsets, tile_scene, tile_start, tile_cap = pack_static_scene_tiles(starts, bucket_len=bucket_len)

    assert offsets.dtype == np.int32
    assert offsets.size == bucket_len + 3
    assert tile_cap == 16
    assert tile_scene.size == tile_cap
    assert tile_start.size == tile_cap

    # Non-empty scenes: [0, 10), [10, 45), [45, 78) -> lengths 10, 35, 33 -> tiles 1, 2, 2 = 5 active tiles.
    np.testing.assert_array_equal(offsets[:4], np.array([0, 10, 45, 78], dtype=np.int32))
    dummy_scene = bucket_len + 1
    assert int(offsets[dummy_scene]) == 0
    assert int(offsets[dummy_scene + 1]) == 0

    np.testing.assert_array_equal(tile_scene[:5], np.array([0, 1, 1, 2, 2], dtype=np.int32))
    np.testing.assert_array_equal(tile_start[:5], np.array([0, 10, 42, 45, 77], dtype=np.int32))
    # Trailing dummy tiles must all point to the empty sentinel scene with q_start=0.
    assert np.all(tile_scene[5:] == dummy_scene)
    assert np.all(tile_start[5:] == 0)


def test_pack_static_grouped_slices_padding_and_permutation() -> None:
    char_index = {"IRONCLAD": 0, "SILENT": 1, "DEFECT": 2, "WATCHER": 3}
    slices = (("WATCHER", 0, 20), ("IRONCLAD", 20, 50))
    offs, group_ids, order_ids = pack_static_grouped_slices(slices, char_index, bucket_len=64)

    assert offs.dtype == np.int32
    assert group_ids.dtype == np.int64
    assert order_ids.dtype == np.int64
    np.testing.assert_array_equal(offs, np.array([20, 64], dtype=np.int32))
    np.testing.assert_array_equal(order_ids, np.array([3, 0], dtype=np.int64))
    assert group_ids.size == 64
    assert np.all(group_ids[:20] == 0)
    assert np.all(group_ids[20:] == 1)


def test_cuda_graph_key_and_lru_cache() -> None:
    k1 = cuda_graph_key(
        bucket_len=128, tile_cap=16, layer_order=(0, 1), normalize=False,
        char_mode=("grouped", 2), device_index=0,
    )
    k2 = cuda_graph_key(
        bucket_len=256, tile_cap=32, layer_order=(0, 1), normalize=False,
        char_mode=("grouped", 2), device_index=0,
    )
    k3 = cuda_graph_key(
        bucket_len=128, tile_cap=16, layer_order=(0, 1), normalize=False,
        char_mode=("single", "IRONCLAD"), device_index=0,
    )

    cache = _CudaGraphCache(max_entries=2)
    assert cache.get(k1) is None
    cache.put(k1, "g1")
    cache.put(k2, "g2")
    assert len(cache) == 2
    # Touch k1 so k2 becomes LRU.
    assert cache.get(k1) == "g1"
    cache.put(k3, "g3")
    assert len(cache) == 2
    assert cache.get(k2) is None
    assert cache.get(k1) == "g1"
    assert cache.get(k3) == "g3"
    assert cache.evictions == 1
    cache.clear()
    assert len(cache) == 0


def test_cuda_graph_env_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AUTOSPIRE_CUDA_GRAPH", raising=False)
    monkeypatch.delenv("AUTOSPIRE_CUDA_TRITON_KERNELS", raising=False)
    assert cuda_graph_enabled()

    monkeypatch.setenv("AUTOSPIRE_CUDA_GRAPH", "0")
    assert not cuda_graph_enabled()

    monkeypatch.setenv("AUTOSPIRE_CUDA_GRAPH", "1")
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "0")
    assert not cuda_graph_enabled()


def test_refresh_frozen_cache_updates_in_place_preserving_data_ptrs() -> None:
    torch.manual_seed(42)
    chars = ("IRONCLAD", "SILENT", "DEFECT", "WATCHER")
    policy = RecipePolicy(
        16, 16,
        operations=("play", "end"),
        roles=("source",),
        compute_dtype=torch.bfloat16,
        heads=2,
        schedule="AB | C",
        character_experts=CharacterExpertsConfig(
            layers="B", shared_width=16, expert_width=8, characters=chars,
        ),
    )

    # Enable inside inference_mode to ensure frozen tensors are never inference tensors.
    with torch.inference_mode():
        policy.enable_frozen_cache()

    assert policy._frozen_qkv is not None
    assert policy._frozen_ffn is not None
    assert policy._frozen_split_ffn is not None
    assert policy._frozen_operation_table is not None

    qkv_ptrs = [t.data_ptr() for t in policy._frozen_qkv]
    op_ptr = policy._frozen_operation_table.data_ptr()
    expert_ffn = policy._frozen_ffn[1]
    expert_split = policy._frozen_split_ffn[1]
    assert expert_ffn is not None and expert_split is not None
    ffn_ptrs = {
        name: (pair[0][0].data_ptr(), pair[0][1].data_ptr(), pair[1][0].data_ptr(), pair[1][1].data_ptr())
        for name, pair in expert_ffn.items()
    }
    (sh_in, sh_out), exp_only, (_, in_w_t, in_b, out_w_t, out_b) = expert_split
    split_ptrs = (
        sh_in[0].data_ptr(), sh_in[1].data_ptr(), sh_out[0].data_ptr(), sh_out[1].data_ptr(),
        in_w_t.data_ptr(), in_b.data_ptr(), out_w_t.data_ptr(), out_b.data_ptr(),
        *(exp_only[c][0][0].data_ptr() for c in chars),
    )
    old_qkv_clone = policy._frozen_qkv[0].clone()
    old_stacked_clone = in_w_t.clone()

    # Simulate round boundary: disable_frozen_cache -> weight update -> enable_frozen_cache.
    policy.disable_frozen_cache()
    assert not policy._frozen_cache_valid
    with torch.no_grad():
        for param in policy.parameters():
            param.mul_(0.5).add_(0.05)
    policy.enable_frozen_cache()
    assert policy._frozen_cache_valid

    assert [t.data_ptr() for t in policy._frozen_qkv] == qkv_ptrs
    assert policy._frozen_operation_table.data_ptr() == op_ptr
    expert_ffn_after = policy._frozen_ffn[1]
    expert_split_after = policy._frozen_split_ffn[1]
    assert expert_ffn_after is not None and expert_split_after is not None
    assert {
        name: (pair[0][0].data_ptr(), pair[0][1].data_ptr(), pair[1][0].data_ptr(), pair[1][1].data_ptr())
        for name, pair in expert_ffn_after.items()
    } == ffn_ptrs
    (sh_in2, sh_out2), exp_only2, (_, in_w_t2, in_b2, out_w_t2, out_b2) = expert_split_after
    assert (
        sh_in2[0].data_ptr(), sh_in2[1].data_ptr(), sh_out2[0].data_ptr(), sh_out2[1].data_ptr(),
        in_w_t2.data_ptr(), in_b2.data_ptr(), out_w_t2.data_ptr(), out_b2.data_ptr(),
        *(exp_only2[c][0][0].data_ptr() for c in chars),
    ) == split_ptrs

    # Values must have actually updated in place.
    assert not torch.equal(old_qkv_clone, policy._frozen_qkv[0])
    assert not torch.equal(old_stacked_clone, in_w_t2)

    # Also verify load_weights() refreshes in-place while preserving pointers.
    updated_state = {name: val.detach().clone() * 0.25 for name, val in policy.state_dict().items()}
    policy.load_weights(updated_state, strict=True)
    assert [t.data_ptr() for t in policy._frozen_qkv] == qkv_ptrs
    assert policy._frozen_operation_table.data_ptr() == op_ptr

    # CPU/MPS must not report CUDA Graph eligibility.
    dummy_tokens = torch.zeros((32, 16), dtype=torch.float32)
    with torch.inference_mode():
        assert not policy.scene.can_use_cuda_graph(
            dummy_tokens, (0, 16), compute_dtype=torch.bfloat16,
            cached_qkv=policy._frozen_qkv, cached_ffn=policy._frozen_ffn,
            cached_split_ffn=policy._frozen_split_ffn,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_packed_parity_variable_layouts() -> None:
    torch.manual_seed(7)
    device = torch.device("cuda")
    stack = TransformerStack(width=64, heads=4, layers=3, hidden=128).to(device).eval()
    cached_qkv = tuple(
        block.self_attention.fused_qkv_weight(torch.bfloat16).detach()
        for block in stack.blocks
    )

    bucket_len = 128
    layouts = (
        (0, 20, 55, 90),
        (0, 40, 110),
        (0, 5, 17, 17, 63, 100),
    )
    with torch.inference_mode():
        for step, starts in enumerate(layouts):
            tokens = torch.randn((bucket_len, 64), device=device, dtype=torch.float32)
            offsets = torch.tensor(starts, dtype=torch.int32, device=device)
            attn = PackedSceneAttention.for_layout(
                starts, head_width=16, dtype=torch.bfloat16, device=device,
            ).bind(offsets)
            eager = stack.packed(
                tokens, attn, compute_dtype=torch.bfloat16, normalize=False, cached_qkv=cached_qkv,
            )
            graphed = stack.packed_cuda_graph(
                tokens, starts, compute_dtype=torch.bfloat16, normalize=False, cached_qkv=cached_qkv,
            )
            active = starts[-1]
            torch.testing.assert_close(graphed[:active], eager[:active], atol=1e-3, rtol=1e-3)
            if step == 0:
                assert stack.cuda_graph_stats()["entries"] == 1
        # All 3 layouts fit in tile_cap=16 for bucket_len=128 -> single graph entry, 2 replays!
        stats = stack.cuda_graph_stats()
        assert stats["entries"] == 1
        assert stats["hits"] == 2
        assert stats["misses"] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_mixed_characters_and_weight_update_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(99)
    device = torch.device("cuda")
    chars = ("IRONCLAD", "SILENT", "DEFECT", "WATCHER")
    policy = RecipePolicy(
        32, 64,
        operations=("play", "end"),
        roles=("source",),
        compute_dtype=torch.bfloat16,
        heads=4,
        schedule="ABC | D",
        character_experts=CharacterExpertsConfig(
            layers="BC", shared_width=64, expert_width=32, characters=chars,
        ),
    ).to(device).eval()
    policy.enable_frozen_cache()

    frames = [_make_decision(list(range(1, 5 + i)), table_size=32) for i in range(4)]

    def run_pair(batch_chars: tuple[str, ...]) -> tuple[torch.Tensor, torch.Tensor]:
        prepared = tuple(
            policy.prepare_decision(frames[i % len(frames)], character=char)
            for i, char in enumerate(batch_chars)
        )
        histories = (None,) * len(prepared)
        with torch.inference_mode():
            monkeypatch.setenv("AUTOSPIRE_CUDA_GRAPH", "0")
            eager_decs = policy.decisions(prepared, histories)
            monkeypatch.setenv("AUTOSPIRE_CUDA_GRAPH", "1")
            graph_decs = policy.decisions(prepared, histories)
        eager_lp = torch.cat([d.root_log_probs for d in eager_decs], dim=0)
        graph_lp = torch.cat([d.root_log_probs for d in graph_decs], dim=0)
        return eager_lp, graph_lp

    # 1. Single character
    e1, g1 = run_pair(("IRONCLAD", "IRONCLAD"))
    torch.testing.assert_close(g1, e1, atol=2e-3, rtol=2e-3)

    # 2. Mixed subset (2 characters) and reversed permutation (reuses same graph!)
    e2a, g2a = run_pair(("IRONCLAD", "WATCHER"))
    torch.testing.assert_close(g2a, e2a, atol=2e-3, rtol=2e-3)
    misses_before = policy.scene.cuda_graph_stats()["misses"]
    e2b, g2b = run_pair(("WATCHER", "SILENT"))
    torch.testing.assert_close(g2b, e2b, atol=2e-3, rtol=2e-3)
    assert policy.scene.cuda_graph_stats()["misses"] == misses_before

    # 3. All 4 characters in two permutations
    e4a, g4a = run_pair(("IRONCLAD", "SILENT", "DEFECT", "WATCHER"))
    torch.testing.assert_close(g4a, e4a, atol=2e-3, rtol=2e-3)
    misses_before_perm = policy.scene.cuda_graph_stats()["misses"]
    e4b, g4b = run_pair(("WATCHER", "DEFECT", "SILENT", "IRONCLAD"))
    torch.testing.assert_close(g4b, e4b, atol=2e-3, rtol=2e-3)
    assert policy.scene.cuda_graph_stats()["misses"] == misses_before_perm

    # 4. Weight update + in-place refresh must stay accurate WITHOUT re-capturing any graph!
    misses_before_update = policy.scene.cuda_graph_stats()["misses"]
    policy.disable_frozen_cache()
    with torch.no_grad():
        for param in policy.parameters():
            param.mul_(0.8).add_(0.02)
    policy.enable_frozen_cache()

    e4_after, g4_after = run_pair(("IRONCLAD", "SILENT", "DEFECT", "WATCHER"))
    torch.testing.assert_close(g4_after, e4_after, atol=2e-3, rtol=2e-3)
    assert not torch.allclose(g4a, g4_after)
    assert policy.scene.cuda_graph_stats()["misses"] == misses_before_update
