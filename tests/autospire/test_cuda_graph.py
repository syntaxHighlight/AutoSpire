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
    TransformerLayer,
    _CudaGraphCache,
    _prepare_grouped_slices,
    cuda_graph_enabled,
    cuda_graph_key,
    pack_static_grouped_slices,
    pack_static_scene_tiles,
    tile_capacity,
)
from autospire.torch_model.recipe_policy import RecipePolicy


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

    block = policy.scene.blocks[1]
    # Rounding each bias separately would lose the residual before cancellation.
    with torch.no_grad():
        block.feed_forward_out.bias.fill_(1.003)
        block.character_experts[chars[0]].feed_forward_out.bias.fill_(-1.)

    # Enable inside inference_mode to ensure frozen tensors are never inference tensors.
    with torch.inference_mode():
        policy.enable_frozen_cache()

    assert policy._frozen_qkv is not None
    assert policy._frozen_ffn is not None
    assert policy._frozen_operation_table is not None

    qkv_ptrs = [t.data_ptr() for t in policy._frozen_qkv]
    op_ptr = policy._frozen_operation_table.data_ptr()

    def check_ffn() -> tuple[int, ...]:
        assert policy._frozen_ffn is not None
        table = policy._frozen_ffn[1]
        assert table is not None
        stacked = (*table.inputs, *table.outputs)
        assert all(t.is_contiguous() and not t.is_inference() for t in stacked)
        assert table.char_index == {name: i for i, name in enumerate(chars)}
        ptrs = [t.data_ptr() for t in stacked]
        for i, name in enumerate(chars):
            inputs, outputs = table.for_character(name)
            expected_in, expected_out = block.fused_ffn_parameters(name)
            bias = block.feed_forward_out.bias + block.character_experts[name].feed_forward_out.bias
            assert torch.equal(outputs[1], bias.bfloat16())
            for actual, rows, expected in zip((*inputs, *outputs), stacked, (*expected_in, *expected_out), strict=True):
                assert actual.data_ptr() == rows[i].data_ptr()
                ptrs.append(actual.data_ptr())
                torch.testing.assert_close(actual, expected.bfloat16(), atol=0, rtol=0)
        return tuple(ptrs)

    ffn_ptrs = check_ffn()
    old_qkv_clone = policy._frozen_qkv[0].clone()
    expert_ffn = policy._frozen_ffn[1]
    assert expert_ffn is not None
    old_stacked_clone = expert_ffn.inputs[0].clone()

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
    assert check_ffn() == ffn_ptrs
    assert not torch.equal(old_qkv_clone, policy._frozen_qkv[0])
    assert not torch.equal(old_stacked_clone, expert_ffn.inputs[0])

    # Also verify load_weights() refreshes in-place while preserving pointers.
    updated_state = {name: val.detach().clone() * 0.25 for name, val in policy.state_dict().items()}
    policy.load_weights(updated_state, strict=True)
    assert check_ffn() == ffn_ptrs
    assert [t.data_ptr() for t in policy._frozen_qkv] == qkv_ptrs
    assert policy._frozen_operation_table.data_ptr() == op_ptr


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
    for group in (("SILENT",) * 4, ("WATCHER", "IRONCLAD") * 2, ("DEFECT", "IRONCLAD", "SILENT", "DEFECT")):
        ref, actual = run_pair(group)
        torch.testing.assert_close(actual, ref, atol=2e-3, rtol=2e-3)
    tail, direct = run_pair(("WATCHER",) * 12)
    torch.testing.assert_close(tail, direct)
    _, _ = run_pair(("DEFECT", "SILENT"))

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
    rows = slices[-1][2]
    plan = _prepare_grouped_slices(slices, torch.device("cpu"), {str(i): i for i in range(3)}, rows + 5)
    assert plan.expert_ids[plan.group_ids].tolist() == [
        int(name) for name, start, stop in slices for _ in range(start, stop)
    ] + [order[-1]] * 5
    assert plan.group_ids.untyped_storage().data_ptr() == plan.expert_ids.untyped_storage().data_ptr()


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


def _whole_policy(device: str) -> RecipePolicy:
    policy = RecipePolicy(
        32, 64, operations=("play", "end"), roles=("source",), compute_dtype=torch.bfloat16,
        history_slots=2, heads=4, schedule="AB | C", character_experts=CharacterExpertsConfig(
            layers="B", shared_width=64, expert_width=32, characters=("IRONCLAD", "SILENT"),
        ),
    ).to(device).eval()
    policy.enable_frozen_cache()
    return policy


@pytest.fixture
def cpu_actor_host(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from autospire.torch_model.actor_graph import _Host

    # Exercise the actual slab layout on CPU, including reinterpretation of FP32 fields.
    def _cpu_allocate(layout: tuple[tuple[int, torch.dtype], ...], batch: int) -> _Host:
        words = sum(n for n, _ in layout)
        inputs = torch.empty(words, dtype=torch.int32)
        raw = inputs.numpy()
        views: list[np.ndarray] = []
        offset = 0
        for length, dtype in layout:
            part = raw[offset:offset + length]
            views.append(part.view(np.float32) if dtype == torch.float32 else part)
            offset += length
        return _Host(inputs, torch.empty((2, batch), dtype=torch.float32), Mock(), tuple(views))

    monkeypatch.setattr(_Host, "allocate", _cpu_allocate)


def test_whole_actor_double_buffer_and_visible_permutation(cpu_actor_host: None) -> None:
    from autospire.torch_model.actor_graph import ActorGraphs

    model = _whole_policy("cpu")
    graphs = ActorGraphs(model, 8, host_slots=2)
    items = [model.prepare_decision(_make_decision(list(range(i + 2))), character=char)
             for i, char in enumerate(("SILENT", "IRONCLAD", "SILENT"))]
    root = model.prepare_root_batch(items, [42, 43, 44], None, resident=True)
    first = graphs.prepare(root, [5, 2, 6])
    assert first is not None
    saved = first.host.inputs.clone()
    second = graphs.prepare(root, [1, 0, 3])
    assert second is not None and second.host is not first.host
    torch.testing.assert_close(first.host.inputs, saved)
    columns = saved.split([size for size, _ in first.layout])
    assert columns[0][:4].tolist() == [5, 2, 6, -1]
    np.testing.assert_array_equal(columns[-1].view(torch.float32)[:3].numpy(), root.sampling.uniforms)
    assert root.plan.output_spans == ((0, 5), (12, 18), (5, 12))
    assert columns[7][:12].tolist() == [0, 3, 4, 12, 15, 16, 17, 5, 8, 9, 10, 11]
    assert columns[6][:5].tolist() == [0, 1, 2, 9, 10]
    graphs.release(first)
    third = graphs.prepare(root, [0, 2, 6])
    assert third is not None and third.host is first.host
    assert graphs.prepare(root, list(range(65))) is None


def test_whole_actor_resident_csr(cpu_actor_host: None, monkeypatch: pytest.MonkeyPatch) -> None:
    from dataclasses import replace

    from autospire.recipes import RecipeRows
    from autospire.torch_model import recipe_policy
    from autospire.torch_model.actor_graph import ActorGraphs

    model = _whole_policy("cpu")
    graphs = ActorGraphs(model, 8)
    frame = _make_decision([4, 7])
    mixed = replace(frame, entities=RecipeRows(
        2, np.array([0, 0, 3], np.uint16), np.array([1, 2, 6], np.uint16),
        np.array([0.5, -1], np.float32), np.array([0, 2], np.uint32),
    ))
    items = [model.prepare_decision(f, character="SILENT") for f in (mixed, frame, mixed)]
    keys = [0, 1, 2]
    eager = model.prepare_root_batch(items, keys, None)
    with monkeypatch.context() as patch:
        patch.setattr(recipe_policy, "concat_prepared_recipe_batches", lambda _: pytest.fail("intermediate CSR"))
        root = model.prepare_root_batch(items, keys, None, resident=True)
        static = graphs.prepare(root, keys)
    assert static is not None
    cols = static.host.inputs.split([size for size, _ in static.layout])
    assert cols[1][:8].tolist() == [1, 2, 6, 4, 7, 1, 2, 6]
    assert cols[2][:6].tolist() == [0, 0, 3, 4, 5, 5]
    assert cols[2][6:].eq(8).all()
    assert cols[3].view(torch.float32)[:8].tolist() == [0.5, 1, -1, 1, 1, 0.5, 1, -1]
    # The dedicated benchmark path consumes the reference batch. A sealed
    # graph miss consumes the original pieces through eager execution.
    dedicated = graphs.prepare(eager, keys, dedicated=True)
    assert dedicated is not None and dedicated.host is not static.host
    other = dedicated.host.inputs.split([size for size, _ in dedicated.layout])
    for i in (1, 2, 3):
        torch.testing.assert_close(other[i][:8], cols[i][:8])
    torch.testing.assert_close(model._encoded_entities(items, root), model._encoded_entities(items, eager))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_whole_actor_capture_replay_seal_prefix_and_refresh() -> None:
    from autospire.torch_model.actor_graph import ActorGraphs
    from autospire.torch_model.visible_round import VisibleRound

    torch.manual_seed(214)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        model = _whole_policy("cuda")
        graphs = ActorGraphs(model, 32)
        frame = wire.DecisionRecipes(
            revision="choice", vocabulary_id="test",
            entities=wire.RecipeRows(row_count=2, offsets_u32=pack("<III", 0, 1, 2), indices_u32=pack("<II", 1, 2)),
            routes=wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(rows=[0, 1], minimum=1, maximum=2, ordered=True)),
        )
        choice = model.prepare_decision(DecisionRecipes.from_wire(frame, revision="choice", table_size=32), character="SILENT")
        ordinary = model.prepare_decision(_make_decision([2, 5, 7]), character="IRONCLAD")
        visible = VisibleRound(model.device, 64, 2, 128)
        model.scene.begin_graph_warmup()
        for i, items in enumerate(([choice], [ordinary, choice, ordinary], [ordinary] * 4)):
            keys = list(range(len(items)))
            root = model.prepare_root_batch(items, keys, None, resident=True)
            static = graphs.prepare(root, keys)
            assert static is not None
            reference = model.decisions(items, [None] * len(items), readouts=graphs.pool.latest[:len(items)].flatten(0, 1))
            expected, logps = model.sample_roots_arrays(reference, keys)
            samples = graphs.sample(static, root, items, visible)
            assert samples is not None
            assert [s[0] for s in samples] == expected.tolist()
            torch.testing.assert_close(torch.tensor([s[1] for s in samples]), logps.cpu(), atol=.005, rtol=0)
            if i == 0:
                retained = samples[0][2]
                tokens = retained.context_tokens.clone()
                preview = retained.entity_keys.clone()
                model.scene.seal_cuda_graphs()
                model.operation_embeddings.weight.mul_(0.1)
                model.entities.embedding.weight.add_(0.1)
                model._refresh_frozen_cache()
            else:
                torch.testing.assert_close(retained.context_tokens, tokens)
                torch.testing.assert_close(retained.entity_keys, preview)
        root = model.prepare_root_batch([ordinary] * 5, list(range(5)), None, resident=True)
        assert graphs.prepare(root, list(range(5))) is None
        stats = model.scene.cuda_graph_stats()
        assert stats["captures"] == 1 and stats["hits"] == 2 and stats["fallbacks"] == 1

        # The second replay writes the same graph's context and key buffers
        # before the first draw has been read back by the host.
        first = model.prepare_root_batch([choice], [0], None, resident=True)
        second = model.prepare_root_batch([ordinary], [1], None, resident=True)
        a = graphs.prepare(first, [0])
        b = graphs.prepare(second, [1])
        assert a is not None and b is not None and a.host is not b.host
        first_flight = graphs.launch(a, first, [choice], visible)
        assert first_flight is not None
        _, context, keys_out, _ = first_flight.entry.outputs
        expected_context = context[:first.plan.output_spans[0][1]].clone()
        expected_keys = keys_out[:first.scene.starts[1]].clone()
        second_flight = graphs.launch(b, second, [ordinary], visible)
        assert second_flight is not None and second_flight.entry is first_flight.entry
        saved = graphs.finish(first_flight)[0][2]
        graphs.finish(second_flight)
        torch.testing.assert_close(saved.context_tokens, expected_context)
        torch.testing.assert_close(saved.entity_keys, expected_keys)
        assert not a.host.busy and not b.host.busy


def test_actor_graphs_prepare_skips_busy_host_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.torch_model import actor_graph as ag
    from autospire.torch_model.actor_graph import ActorGraphs

    def cpu_host(layout: tuple[tuple[int, torch.dtype], ...], batch: int) -> ag._Host:
        inputs = torch.empty(sum(n for n, _ in layout), dtype=torch.int32)
        results = torch.empty((2, batch), dtype=torch.float32)
        raw = inputs.numpy()
        views, offset = [], 0
        for length, dtype in layout:
            part = raw[offset:offset + length]
            views.append(part.view(np.float32) if dtype == torch.float32 else part)
            offset += length
        return ag._Host(inputs, results, None, tuple(views))  # type: ignore[arg-type]

    monkeypatch.setenv("AUTOSPIRE_CUDA_GRAPH", "1")
    monkeypatch.setattr(ag._Host, "allocate", staticmethod(cpu_host))
    model = _whole_policy("cpu")
    graphs = ActorGraphs(model, 8, host_slots=2)
    item = model.prepare_decision(_make_decision([1, 2]), character="IRONCLAD")
    root = model.prepare_root_batch([item], [0], None, resident=True)

    first = graphs.prepare(root, [0])
    assert first is not None and first.slot_index == 0 and first.host.busy

    # Slot 0 is claimed by prepare(); next prepare() must claim slot 1.
    second = graphs.prepare(root, [0])
    assert second is not None and second.slot_index == 1 and second.host.busy

    # If both slots are busy, prepare safely falls back to None.
    assert graphs.prepare(root, [0]) is None

    # Once slot 0 is released, it becomes available again.
    graphs.release(first)
    third = graphs.prepare(root, [0])
    assert third is not None and third.slot_index == 0
    graphs.release(second)
    graphs.release(third)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_greedy_ragged_eager_and_graph_share_first_max_and_replay() -> None:
    from autospire.torch_model.actor_graph import ActorGraphs

    with torch.cuda.stream(torch.cuda.Stream()):
        model = _whole_policy("cuda")
        graphs = ActorGraphs(model, 4)
        items = [model.prepare_decision(_make_decision([i, i + 1], i + 1), character="IRONCLAD") for i in range(3)]
        slots = [0, 1, 2]
        eager = model.prepare_root_batch(items, slots, None).bind(model.device)
        states = model.decisions(items, (None,) * 3, root=eager)
        indices, logps = model.sample_roots_arrays(states, slots, prepared=eager.sampling, greedy=True)
        assert indices.tolist() == [int(state.root_log_probs.argmax()) for state in states]
        root = model.prepare_root_batch(items, slots, None, resident=True)
        sampled = graphs.prepare(root, slots)
        assert sampled is not None
        assert graphs.sample(sampled, root, items, None) is not None
        model.scene.seal_cuda_graphs()
        root.sampling.uniforms.fill(-1)
        greedy = graphs.prepare(root, slots)
        assert greedy is not None
        result = graphs.sample(greedy, root, items, None)
        assert result is not None
        assert [ordinal for ordinal, _, _ in result] == indices.tolist()
        torch.testing.assert_close(torch.tensor([p for _, p, _ in result]), logps.cpu(), atol=0.005, rtol=0)
        assert model.scene.cuda_graph_stats()["captures"] == 1
