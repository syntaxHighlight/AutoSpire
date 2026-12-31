"""Unit tests for CUDA Graph helpers, in-place frozen-cache refresh, and CUDA parity."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
import torch

from autospire.config import CharacterExpertsConfig
from autospire.recipes import DecisionRecipes, RecipeAction
from autospire.torch_model.actor_graph import (
    _CudaGraphCache,
    _prepare_grouped_slices,
    cuda_graph_enabled,
    pack_static_grouped_slices,
)
from autospire.torch_model.layers import TransformerLayer
from autospire.torch_model.recipe_policy import RecipePolicy


def _make_decision(entities: list[int], action_count: int = 2, *, table_size: int = 32) -> DecisionRecipes:
    from tests.autospire.conftest import native_decision

    del table_size
    actions = [RecipeAction("end_turn", 0, ())]
    for i in range(1, action_count):
        actions.append(RecipeAction("play_card", i, ()))
    return native_decision("decision", [[e] for e in entities], actions=tuple(actions))


def test_summary_graph_transfers_only_ordinals_and_releases_slab(cpu_actor_host: None) -> None:
    from unittest.mock import Mock

    from autospire.torch_model.actor_graph import ActorGraphs, _Captured

    model = _whole_policy("cpu")
    graphs = ActorGraphs(model)
    item = model.prepare_decision(_make_decision([1, 2], 3), character="IRONCLAD")
    plan = graphs.prepare(model.prepare_root_batch([item] * 3, [0, 1, 2], resident=True))
    assert plan is not None and plan.batch == 4
    host = plan.host
    host.results.fill_(99)
    draws = torch.tensor([[2.0, 0.0, 1.0, 0.0], [-0.7, 0.0, -1.2, 0.0]])
    entry = _Captured(Mock(), torch.empty_like(host.inputs), (draws, torch.empty(0)))
    model.scene._cuda_graphs.put(graphs._graph_key(plan.spec), entry)
    flight = graphs.launch_native(plan, 3, read_logps=False)
    assert flight is not None and graphs.finish_native(flight) == ([2, 0, 1], None)
    assert host.results[1].tolist() == [99] * 4 and not host.busy
    host.busy = True
    flight = graphs.launch_native(plan, 3)
    assert flight is not None and graphs.finish_native(flight) == ([2, 0, 1], draws[1, :3].tolist())
    assert not host.busy


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_static_sampler_marks_invalid_draws_before_ordinal_only_readback() -> None:
    from kernels._triton_actor import static_sample_roots

    scores = torch.tensor([float("inf"), -1.0] * 2 + [-18.0, -1.523e-8], device="cuda")
    draws = torch.tensor([-1.0, 0.5, -1.0], device="cuda")
    starts = torch.tensor([0, 2, 4, 6], dtype=torch.int32, device="cuda")
    ordinals, selected = static_sample_roots(scores, draws, starts)
    assert ordinals.tolist() == [-1, -1, 1]
    assert torch.equal(selected[2], scores[-1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_static_sampler_uses_strict_joint_cdf_and_first_greedy_max_across_tiles() -> None:
    from kernels._triton_actor import static_sample_roots

    probabilities = torch.tensor([0.3, 0.4, 0.3, 0.5, 0.5, 1.0], device="cuda")
    wide = torch.full((256,), 1 / 256, device="cuda")
    logp = torch.cat((probabilities, wide, wide, wide)).log()
    starts = torch.tensor([0, 3, 5, 6, 262, 518, 774], dtype=torch.int32, device="cuda")
    draws = torch.tensor([-1.0, 0.5, 0.0, 0.5, -1e-9, -1.0], device="cuda")
    ordinals, selected = static_sample_roots(logp, draws, starts)
    assert ordinals.tolist() == [1, 1, 0, 128, 255, 0]
    assert torch.equal(selected, logp[starts[:-1] + ordinals])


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
    from autospire.torch_model.actor_graph import ActorGraphs
    from autospire.torch_model.static_buckets import ACTOR_GRAPH_BUCKETS

    graphs = ActorGraphs(_whole_policy("cpu"))
    # Same batch width, different backbone capacities must never share a capture.
    k1, k2, k3 = (graphs._graph_key(bucket) for bucket in ACTOR_GRAPH_BUCKETS if bucket.batch == 64)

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
        schedule="AB",
        character_experts=CharacterExpertsConfig(
            layers="B", shared_width=16, expert_width=8, characters=chars,
        ),
    )

    block = policy.scene.blocks[1]
    assert block.character_experts is not None
    with torch.no_grad():
        block.feed_forward_out.weight.fill_(1.003)
        block.character_experts.w_out[block.character_experts.name_to_index[chars[0]]].fill_(-1.)

    # Enable inside inference_mode to ensure frozen tensors are never inference tensors.
    with torch.inference_mode():
        policy.enable_frozen_cache()

    qkv_weights = [b.self_attention.qkv_proj.frozen_weight for b in policy.scene.blocks]
    assert all(w is not None for w in qkv_weights)
    assert block.character_experts.frozen_w_in is not None and block.character_experts.frozen_w_out is not None

    qkv_ptrs = [t.data_ptr() for t in qkv_weights if t is not None]
    op_ptr = policy.operation_embeddings.weight.data_ptr()

    def check_ffn() -> tuple[int, ...]:
        ce = block.character_experts
        assert ce is not None and ce.frozen_w_in is not None and ce.frozen_w_out is not None
        assert block.feed_forward_in.frozen_weight is not None and block.feed_forward_out.frozen_weight is not None
        stacked = (
            block.feed_forward_in.frozen_weight,
            block.feed_forward_out.frozen_weight,
            ce.frozen_w_in,
            ce.frozen_w_out,
        )
        assert all(t.is_contiguous() and not t.is_inference() for t in stacked)
        assert ce.name_to_index == {name: i for i, name in enumerate(chars)}
        torch.testing.assert_close(ce.frozen_w_in, ce.w_in.bfloat16(), atol=0, rtol=0)
        torch.testing.assert_close(ce.frozen_w_out, ce.w_out.bfloat16(), atol=0, rtol=0)
        return tuple(t.data_ptr() for t in stacked)

    ffn_ptrs = check_ffn()
    first_qkv = policy.scene.blocks[0].self_attention.qkv_proj.frozen_weight
    assert first_qkv is not None
    old_qkv_clone = first_qkv.clone()
    old_stacked_clone = block.character_experts.frozen_w_in[0].clone()

    # Simulate round boundary: disable_frozen_cache -> weight update -> enable_frozen_cache.
    policy.disable_frozen_cache()
    assert not policy._frozen_cache_valid
    with torch.no_grad():
        for param in policy.parameters():
            param.mul_(0.5).add_(0.05)
    policy.enable_frozen_cache()
    assert policy._frozen_cache_valid

    cur_qkvs = [b.self_attention.qkv_proj.frozen_weight for b in policy.scene.blocks]
    assert [t.data_ptr() for t in cur_qkvs if t is not None] == qkv_ptrs
    assert policy.operation_embeddings.weight.data_ptr() == op_ptr
    assert check_ffn() == ffn_ptrs
    assert cur_qkvs[0] is not None and not torch.equal(old_qkv_clone, cur_qkvs[0])
    assert not torch.equal(old_stacked_clone, block.character_experts.frozen_w_in[0])

    # Also verify load_weights() refreshes in-place while preserving pointers.
    updated_state = {name: val.detach().clone() * 0.25 for name, val in policy.state_dict().items()}
    policy.load_weights(updated_state, strict=True)
    assert check_ffn() == ffn_ptrs
    assert [b.self_attention.qkv_proj.frozen_weight.data_ptr() for b in policy.scene.blocks if b.self_attention.qkv_proj.frozen_weight is not None] == qkv_ptrs
    assert policy.operation_embeddings.weight.data_ptr() == op_ptr


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_graph_expert_routing_across_tiles_and_padding() -> None:
    from kernels._triton_cuda import triton_grouped_linear

    torch.manual_seed(17)
    x = torch.randn((96, 64), device="cuda", dtype=torch.bfloat16)
    weights = torch.randn((5, 64, 64), device="cuda", dtype=x.dtype) * 0.125
    index = {str(i): i for i in range(5)}
    groups = torch.zeros(96, dtype=torch.int32, device="cuda")
    experts = torch.zeros(5, dtype=torch.int32, device="cuda")

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        triton_grouped_linear(x, weights, groups, experts)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out = triton_grouped_linear(x, weights, groups, experts)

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
            expected[start:stop] = x[start:stop].float() @ weights[i].float()
        torch.testing.assert_close(out, expected, atol=0.001, rtol=0.01)
        weights.mul_(0.5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cuda_graph_mixed_characters_and_weight_update_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTOSPIRE_CUDA_GRAPH", "1")
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
        _check_mixed_graph_replay()


def _check_mixed_graph_replay() -> None:
    from autospire.torch_model.actor_graph import ActorGraphs

    torch.manual_seed(99)
    device = torch.device("cuda")
    chars = ("IRONCLAD", "SILENT", "DEFECT", "WATCHER")
    from autospire.representation.scene_schema import OPERATIONS, ROLES

    policy = RecipePolicy(
        32, 64,
        operations=OPERATIONS,
        roles=ROLES,
        compute_dtype=torch.bfloat16,
        heads=4,
        schedule="ABC",
        character_experts=CharacterExpertsConfig(
            layers="BC", shared_width=64, expert_width=32, characters=chars,
        ),
    ).to(device).eval()
    with torch.no_grad():
        for block in policy.scene.blocks:
            if isinstance(block, TransformerLayer) and block.character_experts is not None:
                for j in range(len(chars)):
                    block.character_experts.w_out[j, j].fill_(0.25)
    policy.enable_frozen_cache()

    frames = [_make_decision(list(range(1, 5 + i)), table_size=32) for i in range(4)]

    graphs = ActorGraphs(policy)

    def run_pair(batch_chars: tuple[str, ...], *, atol: float = 0.005) -> torch.Tensor:
        items = [policy.prepare_decision(frames[i % len(frames)], character=char)
                 for i, char in enumerate(batch_chars)]
        size = len(items)
        slots = list(range(size))
        keys = [0 if i % 2 else 3 for i in slots]
        eager = policy.decisions(items)
        actions, expected = policy.sample_roots_arrays(eager, keys)
        root = policy.prepare_root_batch(items, keys, resident=True)
        plan = graphs.prepare(root)
        assert plan is not None
        samples = graphs.sample(plan, items)
        assert samples is not None
        assert [s[0] for s in samples] == actions.tolist()
        actual = torch.tensor([s[1] for s in samples])
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected.cpu(), atol=atol, rtol=0)
        return actual

    run_pair(("IRONCLAD",) * 2)
    assert policy.scene.cuda_graph_stats()["captures"] == 1
    for group in (("SILENT", "DEFECT"), ("IRONCLAD", "WATCHER"), ("WATCHER", "SILENT")):
        run_pair(group)
    before = run_pair(chars)
    run_pair(chars[::-1])
    stats = policy.scene.cuda_graph_stats()
    assert stats["captures"] == stats["misses"] == 1 and stats["hits"] == 5

    policy.scene.seal_cuda_graphs()
    for group in (("SILENT",) * 4, ("WATCHER", "IRONCLAD") * 2, ("DEFECT", "IRONCLAD", "SILENT", "DEFECT")):
        run_pair(group)
    # No graph was captured for larger batches.
    tail = [policy.prepare_decision(frames[0], character="WATCHER")] * 12
    slots = list(range(len(tail)))
    assert graphs.prepare(policy.prepare_root_batch(tail, slots, resident=True)) is None

    policy.disable_frozen_cache()
    for param in policy.parameters():
        param.mul_(0.8).add_(0.02)
    policy.enable_frozen_cache()
    # A uniform shift can amplify rounding differences between the two attention paths.
    # Also check the refreshed graph against a fresh capture bit for bit.
    after = run_pair(chars, atol=0.01)
    assert not torch.allclose(before, after)
    stats = policy.scene.cuda_graph_stats()
    assert stats["captures"] == stats["misses"] == 1
    assert stats["hits"] == 9 and stats["fallbacks"] == 1
    policy.scene.clear_cuda_graphs()
    policy.scene._cuda_graphs.replay_only = False
    fresh = run_pair(chars, atol=0.01)
    torch.testing.assert_close(after, fresh, atol=0, rtol=0)


@pytest.mark.parametrize("order", [(1, 2), (2, 0), (2, 0, 1)])
def test_frozen_expert_selection_preserves_active_order(order: tuple[int, ...]) -> None:
    slices = [(str(i), j*j, (j+1)**2) for j, i in enumerate(order)]
    rows = slices[-1][2]
    plan = _prepare_grouped_slices(slices, torch.device("cpu"), {str(i): i for i in range(3)}, rows + 5)
    assert plan.expert_ids[plan.group_ids].tolist() == [
        int(name) for name, start, stop in slices for _ in range(start, stop)
    ] + [order[-1]] * 5
    assert plan.group_ids.untyped_storage().data_ptr() == plan.expert_ids.untyped_storage().data_ptr()


def test_permanent_seal() -> None:
    from autospire.torch_model.actor_graph import ActorGraphs
    from autospire.torch_model.static_buckets import default_actor_bucket

    cache = _CudaGraphCache(max_entries=1)
    a = ActorGraphs(_whole_policy("cpu"))._graph_key(default_actor_bucket(4))
    cache.put(a, "ready")
    cache.seal()
    assert cache.replay_only
    assert cache.get(a) == "ready"
    cache.clear()
    assert cache.get(a) is None and cache.replay_only
    assert cache.stats()["captures"] == 1


def _whole_policy(device: str) -> RecipePolicy:
    from autospire.representation.scene_schema import OPERATIONS, ROLES

    policy = RecipePolicy(
        32, 64, operations=OPERATIONS,
        roles=ROLES, compute_dtype=torch.bfloat16, heads=4, schedule="AB",
        character_experts=CharacterExpertsConfig(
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
    graphs = ActorGraphs(model, host_slots=2)
    items = [model.prepare_decision(_make_decision(list(range(i + 2))), character=char)
             for i, char in enumerate(("SILENT", "IRONCLAD", "SILENT"))]
    root = model.prepare_root_batch(items, [42, 43, 44], resident=True)
    first = graphs.prepare(root)
    assert first is not None
    saved = first.host.inputs.clone()
    second = graphs.prepare(root)
    assert second is not None and second.host is not first.host
    torch.testing.assert_close(first.host.inputs, saved)
    columns = saved.split([size for size, _ in first.layout])
    np.testing.assert_array_equal(columns[first.backbone_end + 3].view(torch.float32)[:3].numpy(), root.sampling.uniforms)
    # Canonical character order places IRONCLAD (item 1, len 4) before SILENT (items 0 & 2, lens 3 & 5).
    assert root.plan.output_spans == ((4, 7), (0, 4), (7, 12))
    graphs.release(first)
    third = graphs.prepare(root)
    assert third is not None and third.host is first.host
    assert graphs.prepare(root) is None


@torch.inference_mode()
def test_static_actor_gathers_bf16_tokens_and_keeps_fp32_context(cpu_actor_host: None, monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import Mock

    from autospire.representation.scene_schema import OPERATIONS, ROLES
    from autospire.torch_model import actor_graph

    model = RecipePolicy(16, 16, operations=OPERATIONS, roles=ROLES, compute_dtype=torch.bfloat16, heads=2).eval()
    model.enable_frozen_cache()
    items = [model.prepare_decision(_make_decision(ids)) for ids in ([1, 3], [4, 5, 6])]
    root = model.prepare_root_batch(items, [1, 2], resident=True)
    static = actor_graph.ActorGraphs(model).prepare(root)
    assert static is not None
    eager, _, _ = model._scene_pack_encoded(items, None)
    backbone = Mock(wraps=actor_graph.run_backbone)
    monkeypatch.setattr(actor_graph, "run_backbone", backbone)
    # Only the final sampling kernel requires Triton here.
    monkeypatch.setattr(actor_graph, "sample_actions", lambda *_: torch.empty(2, static.batch))
    _, visible = static.forward(model, static.host.inputs)
    tokens = backbone.call_args.args[1]
    torch.testing.assert_close(tokens[:root.plan.starts[-1]], eager.tokens[:root.plan.starts[-1]].bfloat16(), atol=0, rtol=0)
    assert visible.dtype == torch.float32


def test_whole_actor_resident_csr(cpu_actor_host: None, monkeypatch: pytest.MonkeyPatch) -> None:

    from autospire.torch_model import sampling_policy
    from autospire.torch_model.actor_graph import ActorGraphs
    from tests.autospire.conftest import native_decision

    model = _whole_policy("cpu")
    graphs = ActorGraphs(model)
    frame = _make_decision([4, 7])
    mixed = native_decision(
        "mixed", [[], [1, 2, 6]], coefficients=[0.5, 1.0, -1.0],
        actions=(RecipeAction("end_turn", 0, ()), RecipeAction("play_card", 1, ())),
    )
    items = [model.prepare_decision(f, character="SILENT") for f in (mixed, frame, mixed)]
    keys = [0, 1, 2]
    eager = model.prepare_root_batch(items, keys)
    with monkeypatch.context() as patch:
        patch.setattr(sampling_policy, "concat_prepared_recipe_batches", lambda _: pytest.fail("intermediate CSR"))
        root = model.prepare_root_batch(items, keys, resident=True)
        static = graphs.prepare(root)
    assert static is not None
    cols = static.host.inputs.split([size for size, _ in static.layout])
    assert cols[0][:8].tolist() == [1, 2, 6, 4, 7, 1, 2, 6]
    assert cols[1][:6].tolist() == [0, 0, 3, 4, 5, 5]
    assert cols[1][6:].eq(8).all()
    assert cols[2].view(torch.float32)[:8].tolist() == [0.5, 1, -1, 1, 1, 0.5, 1, -1]
    torch.testing.assert_close(model._encoded_entities(items, root), model._encoded_entities(items, eager))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_whole_actor_capture_replay_seal_selection_and_refresh() -> None:
    from autospire.torch_model.actor_graph import ActorGraphs

    torch.manual_seed(214)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        model = _whole_policy("cuda")
        graphs = ActorGraphs(model)
        from tests.autospire.conftest import native_decision

        frame = native_decision(
            "choice",
            [[1], [2]],
            actions=(
                RecipeAction("select_one", 0, ()),
                RecipeAction("finish_selection", 1, ()),
                RecipeAction("cancel", 2, ()),
            ),
        )
        choice = model.prepare_decision(frame, character="SILENT")
        ordinary = model.prepare_decision(_make_decision([2, 5, 7]), character="IRONCLAD")
        for i, items in enumerate(([choice], [ordinary, choice, ordinary], [ordinary] * 4)):
            keys = list(range(len(items)))
            root = model.prepare_root_batch(items, keys, resident=True)
            static = graphs.prepare(root)
            assert static is not None
            reference = model.decisions(items)
            expected, logps = model.sample_roots_arrays(reference, keys)
            samples = graphs.sample(static, items)
            assert samples is not None
            assert [s[0] for s in samples] == expected.tolist()
            torch.testing.assert_close(torch.tensor([s[1] for s in samples]), logps.cpu(), atol=.005, rtol=0)
            assert [s[2] for s in samples] == items
            if i == 0:
                model.scene.seal_cuda_graphs()
                model.operation_embeddings.weight.mul_(0.1)
                model.entities.embedding.weight.add_(0.1)
                model.publish_compute_weights("all")
        root = model.prepare_root_batch([ordinary] * 5, list(range(5)), resident=True)
        assert graphs.prepare(root) is None
        stats = model.scene.cuda_graph_stats()
        assert stats["captures"] == 1 and stats["hits"] == 2 and stats["fallbacks"] == 1

        # A second replay may overwrite the device slab before the host
        # reads the first draw. Both results and captured context must survive.
        first = model.prepare_root_batch([choice], [0], resident=True)
        second = model.prepare_root_batch([ordinary], [1], resident=True)
        a = graphs.prepare(first)
        b = graphs.prepare(second)
        assert a is not None and b is not None and a.host is not b.host
        first_flight = graphs.launch(a, [choice], capture_context=True)
        assert first_flight is not None and first_flight.context is not None
        expected_draw = first_flight.entry.outputs[0][:, 0].clone()
        expected_rows = first_flight.entry.outputs[1][:1 + choice.scene.token_count].clone()
        second_flight = graphs.launch(b, [ordinary], capture_context=True)
        assert second_flight is not None and second_flight.entry is first_flight.entry
        saved = graphs.finish(first_flight)[0]
        assert graphs.finish(second_flight)[0][2] is ordinary
        assert saved[2] is choice and saved[:2] == tuple(expected_draw.tolist())
        torch.testing.assert_close(first_flight.context, expected_rows)
        assert not a.host.busy and not b.host.busy


def test_actor_graphs_prepare_skips_busy_host_slot(cpu_actor_host: None, monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire.torch_model.actor_graph import ActorGraphs

    monkeypatch.setenv("AUTOSPIRE_CUDA_GRAPH", "1")
    model = _whole_policy("cpu")
    graphs = ActorGraphs(model, host_slots=2)
    item = model.prepare_decision(_make_decision([1, 2]), character="IRONCLAD")
    root = model.prepare_root_batch([item], [0], resident=True)

    first = graphs.prepare(root)
    assert first is not None and first.slot_index == 0 and first.host.busy

    # Slot 0 is claimed by prepare(); next prepare() must claim slot 1.
    second = graphs.prepare(root)
    assert second is not None and second.slot_index == 1 and second.host.busy

    # If both slots are busy, prepare safely falls back to None.
    assert graphs.prepare(root) is None

    # Once slot 0 is released, it becomes available again.
    graphs.release(first)
    third = graphs.prepare(root)
    assert third is not None and third.slot_index == 0
    graphs.release(second)
    graphs.release(third)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@torch.inference_mode()
def test_greedy_ragged_eager_and_graph_share_first_max_and_replay() -> None:
    from autospire.torch_model.actor_graph import ActorGraphs

    with torch.cuda.stream(torch.cuda.Stream()):
        model = _whole_policy("cuda")
        graphs = ActorGraphs(model)
        items = [model.prepare_decision(_make_decision([i, i + 1], i + 1), character="IRONCLAD") for i in range(3)]
        slots = [0, 1, 2]
        eager = model.prepare_root_batch(items, slots).bind(model.device)
        states = model.decisions(items, root=eager)
        indices, logps = model.sample_roots_arrays(states, slots, prepared=eager.sampling, greedy=True)
        assert indices.tolist() == [int(state.root_log_probs.argmax()) for state in states]
        root = model.prepare_root_batch(items, slots, resident=True)
        sampled = graphs.prepare(root)
        assert sampled is not None
        assert graphs.sample(sampled, items) is not None
        model.scene.seal_cuda_graphs()
        root.sampling.uniforms.fill(-1)
        greedy = graphs.prepare(root)
        assert greedy is not None
        result = graphs.sample(greedy, items)
        assert result is not None
        assert [ordinal for ordinal, _, _ in result] == indices.tolist()
        torch.testing.assert_close(torch.tensor([p for _, p, _ in result]), logps.cpu(), atol=0.005, rtol=0)
        assert model.scene.cuda_graph_stats()["captures"] == 1


@pytest.mark.parametrize("split", [False, True])
def test_static_backbone_action_layout_and_hierarchical_action_head_static_parity(
    cpu_actor_host: None, monkeypatch: pytest.MonkeyPatch, split: bool,
) -> None:
    from autospire.config import SceneExpertsConfig
    from autospire.representation.scene_schema import OPERATIONS, ROLES, SCENE_KINDS
    from autospire.torch_model import actor_graph as ag
    from autospire.torch_model.static_actions import fill_static_action_scene_kinds, static_actions_layout
    from autospire.torch_model.static_buckets import default_action_bucket
    from tests.autospire.conftest import native_decision

    assert default_action_bucket(8).operand_cap == 8 * 64

    monkeypatch.setenv("AUTOSPIRE_CUDA_GRAPH", "1")

    torch.manual_seed(202)
    chars = ("Ironclad", "Silent")
    model = RecipePolicy(
        32, 32,
        operations=OPERATIONS, roles=ROLES,
        compute_dtype=torch.bfloat16, heads=2, schedule="AB",
        character_experts=CharacterExpertsConfig(
            layers="A" if split else "AB", shared_width=64 if split else 16, expert_width=32 if split else 16, characters=chars,
        ),
        scene_experts=SceneExpertsConfig(
            layers="B" if split else "AB", shared_width=80 if split else None, expert_width=16, scenes=SCENE_KINDS,
        ),
    )
    model.enable_frozen_cache()

    b_layout = ag.static_backbone_layout(model, batch=4, capacity=256)
    assert b_layout == (
        (5, torch.int32),
        (256, torch.int32), (2, torch.int32),
        (256, torch.int32), (4, torch.int32),
    )
    a_layout = static_actions_layout(4)
    assert a_layout[4:] == (
        (4 * 16, torch.int32), (4 * 16, torch.int32), (5, torch.int32),
        (4 * 16, torch.int32), (4 * 16, torch.int32),
    )

    from autospire.recipes import RecipeOperand

    d_combat = native_decision(
        "c0", [[1], [2]],
        actions=(RecipeAction("end_turn", 0, ()), RecipeAction("play_card", 1, ())),
        sections=(("combat", 1), ("hand", 1)),
    )
    d_map = native_decision(
        "m0", [[3], [4], [5]],
        actions=(
            RecipeAction("travel", 0, (
                RecipeOperand("map_node", "row", 0),
                RecipeOperand("row", "scalar", 1),
                RecipeOperand("col", "scalar", 0),
            )),
            RecipeAction("travel", 1, (
                RecipeOperand("map_node", "row", 1),
                RecipeOperand("row", "scalar", 1),
                RecipeOperand("col", "scalar", 1),
            )),
            RecipeAction("travel", 2, (
                RecipeOperand("map_node", "row", 2),
                RecipeOperand("row", "scalar", 1),
                RecipeOperand("col", "scalar", 2),
            )),
        ),
        sections=(("map_nodes", 3),),
    )
    items = [
        model.prepare_decision(d_combat, character="Ironclad"),
        model.prepare_decision(d_map, character="Silent"),
    ]
    graphs = ag.ActorGraphs(model, host_slots=2)
    root = model.prepare_root_batch(items, [11, 22], resident=True)
    static_root = graphs.prepare(root)
    assert static_root is not None
    # The two expert tables follow the same token order even when used in different layers.
    cu_seq, char_groups, char_ids, scene_groups, scene_ids = static_root.host.views[7:static_root.backbone_end]
    assert cu_seq[:3].tolist() == [0, 3, 7]
    assert char_ids[char_groups[:7]].tolist() == [0] * 3 + [1] * 4
    assert scene_ids[scene_groups[:7]].tolist() == [0] * 3 + [2] * 4
    # Verify per-action scene_kind column matches (combat: 2 actions, map: 3 actions, tail: -1 sentinel).
    act_scene_kinds = static_root.host.views[static_root.backbone_end + 4]
    assert act_scene_kinds[:5].tolist() == [0, 0, 2, 2, 2]
    assert all(v == -1 for v in act_scene_kinds[5:].tolist())
    graphs.release(static_root)

    # Verify shared ActionHead.score_static matches ActionHead.score across mixed scenes and -1 padding.
    with torch.no_grad():
        model.action_head.scorer_out_w.normal_(std=0.25)
        model.action_head.scene_film.weight.normal_(std=0.1)
        model.action_head.cross_attn.out.weight.normal_(std=0.1)
        model.action_head.cross_attn.ffn_out.weight.normal_(std=0.1)
    inputs = torch.randn(7, 64, dtype=torch.float32)
    starts = torch.tensor([0, 2, 5, 5, 5], dtype=torch.int32)
    sk_np = np.zeros(7, dtype=np.int32)
    fill_static_action_scene_kinds(starts.numpy(), [0, 2], sk_np)
    assert sk_np.tolist() == [0, 0, 2, 2, 2, -1, -1]
    groups = torch.tensor([0, 1, 2, 3, 2, -1, -1], dtype=torch.int32)
    static_scores = model.action_head.score_static(
        inputs, starts, torch.from_numpy(sk_np),
        action_groups=groups, group_starts=torch.tensor([0, 2, 4, 4, 4], dtype=torch.int32),
        max_choices=4, compute_dtype=torch.float32,
    )
    act_vecs, summaries = inputs[:5].split(32, dim=-1)
    ref_mixed = model.action_head.score(
        act_vecs, summaries, torch.tensor([0, 0, 2, 2, 2], dtype=torch.long),
        root_starts=(0, 2, 5), action_groups=groups[:5], group_starts=(0, 2, 4), compute_dtype=torch.float32,
    )
    torch.testing.assert_close(static_scores[:5], ref_mixed, atol=1e-5, rtol=1e-5)
    assert model.scalar_weight.shape == (len(ROLES), 32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("split", [False, True])
def test_cuda_graph_mixed_scenes_and_weight_update_parity(monkeypatch: pytest.MonkeyPatch, split: bool) -> None:
    """Real CUDA Graph capture/replay parity with co-located or separate character and scene experts."""
    monkeypatch.setenv("AUTOSPIRE_CUDA_GRAPH", "1")
    monkeypatch.setenv("AUTOSPIRE_CUDA_TRITON_KERNELS", "1")
    with torch.cuda.stream(torch.cuda.Stream()), torch.inference_mode():
        _check_mixed_scene_graph_replay(split)


def _check_mixed_scene_graph_replay(split: bool) -> None:
    from autospire.config import CriticConfig, SceneExpertsConfig
    from autospire.recipes import RecipeOperand
    from autospire.representation.scene_schema import OPERATIONS, ROLES, SCENE_KINDS
    from autospire.torch_model.actor_graph import ActorGraphs
    from tests.autospire.conftest import native_decision

    torch.manual_seed(404)
    device = torch.device("cuda")
    chars = ("Ironclad", "Silent", "Defect")
    policy = RecipePolicy(
        32, 64,
        operations=OPERATIONS, roles=ROLES,
        compute_dtype=torch.bfloat16, heads=4, schedule="AB",
        critic=CriticConfig(layers=1, readout_layers=1),
        character_experts=CharacterExpertsConfig(
            layers="A" if split else "AB", shared_width=128 if split else 32, expert_width=64 if split else 32, characters=chars,
        ),
        scene_experts=SceneExpertsConfig(
            layers="B" if split else "AB", shared_width=160 if split else None, expert_width=32, scenes=SCENE_KINDS,
        ),
    ).to(device).eval()
    assert policy.scalar_weight.shape == (len(ROLES), 64)
    with torch.no_grad():
        for block in policy.scene.blocks:
            if block.character_experts is not None:
                block.character_experts.w_out.normal_(std=0.15)
            if block.scene_experts is not None:
                block.scene_experts.w_out.normal_(std=0.15)
        policy.action_head.scorer_out_w.normal_(std=0.25)
        policy.action_head.scene_film.weight.normal_(std=0.1)
    policy.enable_frozen_cache()

    d_combat = native_decision(
        "c0", [[1], [2], [3]],
        actions=(
            RecipeAction("end_turn", 0, (
                RecipeOperand("incoming_total_damage", "scalar", 16),
                RecipeOperand("incoming_unblocked_hp_loss", "scalar", 1),
                RecipeOperand("hp_after_end_turn", "scalar", 15),
                RecipeOperand("lethal_if_end_turn", "scalar", 0),
            )),
            RecipeAction("end_turn", 1, (
                RecipeOperand("incoming_total_damage", "scalar", 16),
                RecipeOperand("incoming_unblocked_hp_loss", "scalar", 15),
                RecipeOperand("hp_after_end_turn", "scalar", 1),
                RecipeOperand("lethal_if_end_turn", "scalar", 0),
            )),
        ),
        sections=(("combat", 1), ("hand", 2)),
    )
    d_card = native_decision(
        "s0", [[4], [5]],
        actions=(
            RecipeAction("select_one", 0, (RecipeOperand("target", "row", 0),)),
            RecipeAction("select_one", 1, (RecipeOperand("target", "row", 1),)),
        ),
        sections=(("selection", 2),),
    )
    d_map = native_decision(
        "m0", [[6], [7], [8]],
        actions=(
            RecipeAction("travel", 0, (
                RecipeOperand("map_node", "row", 0),
                RecipeOperand("row", "scalar", 1),
                RecipeOperand("col", "scalar", 0),
            )),
            RecipeAction("travel", 1, (
                RecipeOperand("map_node", "row", 1),
                RecipeOperand("row", "scalar", 1),
                RecipeOperand("col", "scalar", 1),
            )),
        ),
        sections=(("map_nodes", 3),),
    )
    d_meta = native_decision(
        "r0", [[9], [10]],
        actions=(
            RecipeAction("choose_event_option", 0, (RecipeOperand("target", "row", 0),)),
            RecipeAction("choose_event_option", 1, (RecipeOperand("target", "row", 1),)),
        ),
        sections=(("event", 2),),
    )
    scene_frames = (d_combat, d_card, d_map, d_meta)
    graphs = ActorGraphs(policy)

    def run_mixed(pairs: Sequence[tuple[str, int]], *, atol: float = 0.008) -> torch.Tensor:
        items = [policy.prepare_decision(scene_frames[sk], character=ch) for ch, sk in pairs]
        keys = [100 + i * 7 for i in range(len(items))]
        eager = policy.decisions(items)
        actions, expected = policy.sample_roots_arrays(eager, keys)
        root = policy.prepare_root_batch(items, keys, resident=True)
        plan = graphs.prepare(root)
        assert plan is not None
        samples = graphs.sample(plan, items)
        assert samples is not None
        assert [s[0] for s in samples] == actions.tolist()
        actual = torch.tensor([s[1] for s in samples])
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected.cpu(), atol=atol, rtol=0)
        return actual

    # Capture once on mixed 4-scene batch, then replay different scene/character permutations.
    before = run_mixed((("Ironclad", 0), ("Silent", 1), ("Defect", 2), ("Ironclad", 3)))
    assert policy.scene.cuda_graph_stats()["captures"] == 1
    run_mixed((("Defect", 3), ("Ironclad", 2), ("Silent", 0), ("Defect", 1)))
    run_mixed((("Silent", 2), ("Silent", 0)))
    policy.scene.seal_cuda_graphs()
    run_mixed((("Ironclad", 1), ("Defect", 0), ("Silent", 3), ("Ironclad", 2)))

    # Refresh weights in-place and confirm replay tracks updated parameters bit-for-bit.
    policy.disable_frozen_cache()
    for param in policy.parameters():
        param.mul_(0.8).add_(0.02)
    policy.enable_frozen_cache()
    after = run_mixed((("Ironclad", 0), ("Silent", 1), ("Defect", 2), ("Ironclad", 3)), atol=0.04)
    assert not torch.allclose(before, after)
    stats = policy.scene.cuda_graph_stats()
    assert stats["captures"] == 1 and stats["hits"] == 4
    policy.scene.clear_cuda_graphs()
    policy.scene._cuda_graphs.replay_only = False
    fresh = run_mixed((("Ironclad", 0), ("Silent", 1), ("Defect", 2), ("Ironclad", 3)), atol=0.04)
    torch.testing.assert_close(after, fresh, atol=0, rtol=0)
