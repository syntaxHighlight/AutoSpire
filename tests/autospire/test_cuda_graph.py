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
    CharacterExpertFFN,
    TransformerLayer,
    TransformerStack,
    _CudaGraphCache,
    _prepare_grouped_slices,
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
    assert tile_cap == 6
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


def test_graph_tile_capacity_covers_fragmented_scenes_without_changing_normal_layouts() -> None:
    # Same row capacity, but layouts on opposite sides of the old 32-tile boundary.
    small = pack_static_scene_tiles((0, 1024), bucket_len=1024)
    ragged = pack_static_scene_tiles(tuple(range(0, 991, 45)), bucket_len=1024)
    assert small[-1] == ragged[-1] == 48
    starts = tuple(range(0, 1025, 8))
    offsets, scenes, rows, cap = pack_static_scene_tiles(starts, bucket_len=1024)
    assert cap >= len(starts) - 1
    np.testing.assert_array_equal(offsets[scenes[:128]], starts[:-1])
    np.testing.assert_array_equal(rows[:128], starts[:-1])


@pytest.mark.parametrize("order", [(1,), (3, 0), (2, 1, 3), (2, 3, 0, 1)])
def test_pack_static_grouped_slices_padding_and_permutation(order: tuple[int, ...]) -> None:
    char_index = {str(i): i for i in range(4)}
    slices = [(str(i), j * 9, (j + 1) * 9) for j, i in enumerate(order)]
    groups, experts = pack_static_grouped_slices(slices, char_index, bucket_len=64)
    assert groups.shape == (64,) and experts.shape == (4,)
    assert np.all(groups[:-1] <= groups[1:])
    expected = [i for i in order for _ in range(9)] + [order[-1]] * (64 - 9 * len(order))
    np.testing.assert_array_equal(experts[groups], expected)


def test_cuda_graph_key_and_lru_cache() -> None:
    k1 = cuda_graph_key(bucket_len=128, tile_cap=6, layer_order=(0, 1), normalize=False, device_index=0)
    k2 = cuda_graph_key(bucket_len=256, tile_cap=12, layer_order=(0, 1), normalize=False, device_index=0)
    k3 = cuda_graph_key(bucket_len=128, tile_cap=16, layer_order=(0, 1), normalize=False, device_index=0)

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
            cached_qkv=policy._frozen_qkv,
            cached_split_ffn=policy._frozen_split_ffn,
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("worker", [False, True])
def test_cuda_graph_packed_parity_variable_layouts(worker: bool) -> None:
    if worker:
        from kernels.torch_device import DeviceExecutor

        with DeviceExecutor("actor", torch.device("cuda")) as owner:
            owner.submit(_check_graph_layouts).result()
    else:
        _check_graph_layouts()


def _check_graph_layouts() -> None:
    torch.manual_seed(7)
    device = torch.device("cuda")
    stack = TransformerStack(width=64, heads=4, layers=3, hidden=128).to(device).eval()
    weights = []
    for block in stack.blocks:
        assert isinstance(block, TransformerLayer)
        weights.append(block.self_attention.fused_qkv_weight(torch.bfloat16).detach())
    cached_qkv = tuple(weights)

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
            assert graphed is not None
            active = starts[-1]
            torch.testing.assert_close(graphed[:active], eager[:active], atol=1e-3, rtol=1e-3)
            if step == 0:
                assert stack.cuda_graph_stats()["entries"] == 1
        # All three layouts fit in the six tiles reserved for 128 rows.
        stats = stack.cuda_graph_stats()
        assert stats["entries"] == 1
        assert stats["hits"] == 2
        assert stats["misses"] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_graph_expert_routing_across_tiles_and_padding() -> None:
    from kernels._triton_cuda import triton_grouped_linear

    torch.manual_seed(17)
    x = torch.randn((96, 64), device="cuda", dtype=torch.bfloat16)
    weights = torch.randn((5, 64, 64), device="cuda", dtype=x.dtype) * 0.125
    bias = torch.randn((5, 64), device="cuda", dtype=x.dtype)
    index = {str(i): i for i in range(5)}
    groups = torch.zeros(96, dtype=torch.int32, device="cuda")
    experts = torch.zeros(5, dtype=torch.int32, device="cuda")

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        triton_grouped_linear(x, weights, bias, groups, experts)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = triton_grouped_linear(x, weights, bias, groups, experts)

    for slices in [
        (("2", 0, 76),),
        (("4", 0, 7), ("0", 7, 11), ("3", 11, 64), ("1", 64, 89)),
        (("1", 0, 40), ("4", 40, 55)),
    ]:
        ids, order = pack_static_grouped_slices(slices, index, bucket_len=len(x))
        groups.copy_(torch.from_numpy(ids))
        experts.copy_(torch.from_numpy(order))
        graph.replay()
        expected = torch.empty_like(x)
        for name, start, stop in (*slices[:-1], (*slices[-1][:2], len(x))):
            i = index[name]
            expected[start:stop] = x[start:stop].float() @ weights[i].float() + bias[i].float()
        torch.testing.assert_close(out, expected, atol=0.001, rtol=0.01)
        weights.mul_(0.5)
        bias.add_(0.25)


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
    with torch.no_grad():
        for block in policy.scene.blocks:
            if isinstance(block, TransformerLayer) and block.has_character_experts:
                for j, name in enumerate(chars):
                    expert = block.character_experts[name]
                    assert isinstance(expert, CharacterExpertFFN)
                    expert.feed_forward_out.bias[j] = 0.25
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
            keys = tuple(range(len(prepared)))
            eager_actions, eager_logp = policy.sample_roots_arrays(eager_decs, keys)
            graph_actions, graph_logp = policy.sample_roots_arrays(graph_decs, keys)
            assert torch.equal(eager_actions, graph_actions)
            assert torch.isfinite(graph_logp).all()
            torch.testing.assert_close(graph_logp, eager_logp, atol=0.005, rtol=0)
            assert all(0 <= i < len(d.choices) for i, d in zip(graph_actions.tolist(), graph_decs, strict=True))
        eager_lp = torch.cat([d.root_log_probs for d in eager_decs], dim=0)
        graph_lp = torch.cat([d.root_log_probs for d in graph_decs], dim=0)
        return eager_lp, graph_lp

    # 1. Single character
    e1, g1 = run_pair(("IRONCLAD", "IRONCLAD"))
    torch.testing.assert_close(g1, e1, atol=2e-3, rtol=2e-3)

    single_misses = policy.scene.cuda_graph_stats()["misses"]

    # 2. Mixed subset (2 characters) and reversed permutation (reuses same graph!)
    contiguous, captured = run_pair(("SILENT", "DEFECT"))
    torch.testing.assert_close(captured, contiguous, atol=2e-3, rtol=2e-3)
    e2a, g2a = run_pair(("IRONCLAD", "WATCHER"))
    torch.testing.assert_close(g2a, e2a, atol=2e-3, rtol=2e-3)
    misses_before = policy.scene.cuda_graph_stats()["misses"]
    assert misses_before == single_misses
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

    policy.scene.seal_cuda_graphs()
    before = policy.scene.cuda_graph_stats()
    for group in (("SILENT",) * 4, ("WATCHER", "IRONCLAD") * 2, ("DEFECT", "IRONCLAD", "SILENT", "DEFECT")):
        ref, actual = run_pair(group)
        torch.testing.assert_close(actual, ref, atol=2e-3, rtol=2e-3)
    tail, direct = run_pair(("WATCHER",) * 12)
    torch.testing.assert_close(tail, direct)
    _, _ = run_pair(("DEFECT", "SILENT"))
    after = policy.scene.cuda_graph_stats()
    assert after["fallbacks"] == before["fallbacks"] + 1
    assert after["captures"] == before["captures"]
    assert after["hits"] == before["hits"] + 4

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


@pytest.mark.parametrize("order", [(1, 2), (2, 0), (2, 0, 1)])
def test_frozen_expert_selection_preserves_active_order(order: tuple[int, ...]) -> None:
    slices = [(str(i), j*j, (j+1)**2) for j, i in enumerate(order)]
    plan = _prepare_grouped_slices(slices, torch.device("cpu"), {str(i): i for i in range(3)})
    assert plan.offsets.tolist() == [stop for _, _, stop in slices]
    table = torch.arange(3)
    assert plan.selection is not None
    assert table[plan.selection][plan.group_ids].tolist() == [
        int(name) for name, start, stop in slices for _ in range(start, stop)
    ]
    assert isinstance(plan.selection, slice) == (order == (1, 2))


def test_warmup_admission_and_permanent_seal() -> None:
    cache = _CudaGraphCache(max_entries=1)
    a = cuda_graph_key(bucket_len=32, tile_cap=16, layer_order=(0,), normalize=False,
                       device_index=0)
    b = (64, *a[1:])
    cache.begin_warmup()
    assert not cache.admit(a)
    assert not cache.admit(b)
    assert not cache.admit(a)  # The candidate list is bounded too.
    assert cache.admit(a)
    cache.put(a, "ready")
    cache.seal()
    assert cache.get(a) == "ready"
    assert not cache.admit(b)
    cache.clear()
    assert cache.get(a) is None and not cache.admit(a)
    assert cache.stats()["captures"] == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_capture_exception_does_not_publish(monkeypatch: pytest.MonkeyPatch) -> None:
    stack = TransformerStack(width=64, heads=4, layers=1, hidden=128).cuda().eval()
    block = stack.blocks[0]
    assert isinstance(block, TransformerLayer)
    weights = (block.self_attention.fused_qkv_weight(torch.bfloat16).detach(),)
    tokens = torch.randn((32, 64), device="cuda")

    def fail(*args, **kwargs):
        raise RuntimeError("capture failed")

    with torch.inference_mode(), monkeypatch.context() as scoped:
        scoped.setattr(torch.cuda, "graph", fail)
        with pytest.raises(RuntimeError, match="capture failed"):
            stack.packed_cuda_graph(tokens, (0, 20), compute_dtype=torch.bfloat16, cached_qkv=weights)
    assert stack.cuda_graph_stats()["entries"] == 0
    with torch.inference_mode():
        assert stack.packed_cuda_graph(tokens, (0, 20), compute_dtype=torch.bfloat16, cached_qkv=weights) is not None
    stack.cpu()
    assert stack.cuda_graph_stats()["entries"] == 0
