"""Unit tests for Actor Triton kernels, SceneEncoder masked scatter,
shared conditioned ActionHead static path, and ActorGraph Rust handoff / D2H ordering.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Callable, Iterator
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
import torch

from autospire.config import CharacterExpertsConfig, SceneExpertsConfig
from autospire.recipes import RecipeRelation
from autospire.representation.scene_layout import SceneEncoding
from autospire.representation.scene_schema import OPERATIONS, ROLES, SCENE_KINDS
from autospire.torch_model.action_head import ActionHead
from autospire.torch_model.actor_graph import ActorGraphs, StaticRoot, _Captured
from autospire.torch_model.sampling_policy import SamplingPolicy
from autospire.torch_model.scene_encoder import PreparedScene, SceneEncoder
from autospire.torch_model.static_actions import fill_static_action_scene_kinds
from autospire.torch_model.static_buckets import ACTOR_GRAPH_BUCKETS

_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture
def load_triton_module(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str], Any]]:
    triton_missing = importlib.util.find_spec("triton") is None
    before = {name for name in sys.modules if name.startswith("kernels._triton_")}

    def _load(module_name: str) -> Any:
        if triton_missing and "triton" not in sys.modules:
            triton_stub: Any = ModuleType("triton")
            tl_stub: Any = ModuleType("triton.language")
            triton_stub.jit = lambda fn: fn
            triton_stub.next_power_of_2 = lambda n: 1 if n <= 1 else 1 << (n - 1).bit_length()
            triton_stub.cdiv = lambda a, b: (a + b - 1) // b

            class _Constexpr:
                def __init__(self, value: Any = None) -> None:
                    self.value = value

            tl_stub.constexpr = _Constexpr
            triton_stub.language = tl_stub
            monkeypatch.setitem(sys.modules, "triton", triton_stub)
            monkeypatch.setitem(sys.modules, "triton.language", tl_stub)
        return importlib.import_module(module_name)

    yield _load
    if triton_missing:
        for name in list(sys.modules):
            if name.startswith("kernels._triton_") and name not in before:
                sys.modules.pop(name, None)


# ---------------------------------------------------------------------------
# 1. Triton grouped linear deduplication contract
# ---------------------------------------------------------------------------


@_CUDA
@torch.inference_mode()
def test_cuda_grouped_linear_deduplicates_repeated_experts() -> None:
    from kernels._triton_cuda import (
        swiglu,
        triton_grouped_linear,
        triton_grouped_linear_swiglu,
    )

    torch.manual_seed(101)
    rows, k, d = 131, 64, 96
    x = torch.randn((rows, k), device="cuda", dtype=torch.bfloat16) * 0.25
    w = torch.randn((4, 2 * d, k), device="cuda", dtype=torch.bfloat16) * 0.1

    # Repeated experts within a single 64-row tile (A-B-A-C-B pattern).
    bounds = (0, 10, 22, 35, 48, 60, 90, rows)
    experts_order = (0, 2, 0, 1, 2, 3, 0)
    groups = torch.empty(rows, device="cuda", dtype=torch.int32)
    ref_lin = torch.empty((rows, 2 * d), device="cuda", dtype=torch.bfloat16)
    for g, exp in enumerate(experts_order):
        sl = slice(bounds[g], bounds[g + 1])
        groups[sl] = g
        ref_lin[sl] = (x[sl].float() @ w[exp].float().T).to(torch.bfloat16)
    ref_swi = swiglu(ref_lin)
    exp_t = torch.tensor(experts_order, device="cuda", dtype=torch.int32)

    torch.testing.assert_close(triton_grouped_linear(x, w.mT, groups, exp_t), ref_lin, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(triton_grouped_linear_swiglu(x, w.mT, groups, exp_t), ref_swi, atol=2e-2, rtol=2e-2)


# ---------------------------------------------------------------------------
# 2. _triton_actor masked scatter & BF16 root_pairs contracts
# ---------------------------------------------------------------------------


def test_triton_actor_helpers_cpu_contracts(
    load_triton_module: Callable[[str], Any], monkeypatch: pytest.MonkeyPatch,
) -> None:
    actor = load_triton_module("kernels._triton_actor")
    launches: list[tuple[str, Any, tuple[Any, ...], dict[str, Any]]] = []

    def _make_stub(name: str) -> Any:
        class _Stub:
            def __getitem__(self, grid: Any) -> Callable[..., None]:
                def _launch(*args: Any, **kwargs: Any) -> None:
                    launches.append((name, grid, args, kwargs))

                return _launch

        return _Stub()

    monkeypatch.setattr(actor, "_owner_scatter_add_inplace", _make_stub("owner"))
    monkeypatch.setattr(actor, "_root_pairs", _make_stub("root_pairs"))

    with torch.no_grad():
        # 0-row fast paths skip kernel launches
        out = torch.zeros((4, 32), dtype=torch.float32)
        actor.owner_scatter_add_inplace(
            out,
            torch.empty((0,), dtype=torch.int32),
            torch.empty((0,), dtype=torch.int32),
            torch.empty((0,), dtype=torch.int32),
            torch.empty((0,), dtype=torch.float32),
            torch.arange(128),
            torch.zeros((128, 32)),
            torch.zeros((32,)),
            torch.zeros((8, 32)),
            torch.zeros((8, 32)),
            torch.zeros((32,)),
            skip_row=3,
        )
        assert not launches

        # Non-empty launches pass skip_row and contiguous tensors
        actor.owner_scatter_add_inplace(
            out,
            torch.tensor([0, 3], dtype=torch.int32),
            torch.tensor([1, 2], dtype=torch.int32),
            torch.tensor([0, 1], dtype=torch.int32),
            torch.tensor([0.5, 0.0], dtype=torch.float32),
            torch.arange(128),
            torch.zeros((128, 32)),
            torch.zeros((32,)),
            torch.zeros((8, 32)),
            torch.zeros((8, 32)),
            torch.zeros((32,)),
            skip_row=3,
        )
        assert launches[-1][0] == "owner"
        assert launches[-1][2][11] == 3  # skip_row

        # root_pairs supports out_dtype=bfloat16 directly without an FP32 intermediate copy
        rp = actor.root_pairs(
            torch.zeros((6, 32), dtype=torch.float32),
            torch.zeros((8, 32), dtype=torch.float32),
            torch.zeros((8, 32), dtype=torch.float32),
            torch.zeros((4, 32), dtype=torch.float32),
            torch.zeros((4, 32), dtype=torch.float32),
            torch.zeros((32,), dtype=torch.float32),
            torch.zeros((4, 4), dtype=torch.int32),
            torch.zeros((0, 3), dtype=torch.int32),
            out_dtype=torch.bfloat16,
        )
        assert rp.shape == (4, 64) and rp.dtype == torch.bfloat16
        assert launches[-1][0] == "root_pairs"


# ---------------------------------------------------------------------------
# 3. Shared Conditioned ActionHead: FiLM identity, frozen refresh, static parity
# ---------------------------------------------------------------------------


def test_shared_action_head_frozen_refresh_and_cold_start_identity() -> None:
    torch.manual_seed(303)
    policy = SamplingPolicy(
        table_size=32,
        width=32,
        operations=OPERATIONS,
        roles=ROLES,
        compute_dtype=torch.bfloat16,
        heads=2,
        logit_softcap=30.0,
    )
    head = policy.action_head
    assert head.scene_embed.weight.shape == (4, 32)
    assert head.scene_film.weight.shape == (64, 32)
    assert torch.count_nonzero(head.scene_film.weight) == 0
    assert head.scorer_out_w.shape == (4, 32)
    assert head.scorer_out_b.shape == (4,)

    # Publish frozen compute weights and verify in-place pointer stability across refresh.
    head.publish_compute_weights(torch.bfloat16)
    layers = (
        head.scorer_in,
        head.scene_film,
        head.cross_attn.qkv,
        head.cross_attn.out,
        head.cross_attn.ffn_in,
        head.cross_attn.ffn_out,
        head.group_attn.qkv,
        head.group_attn.out,
        head.group_attn.ffn_in,
        head.group_attn.ffn_out,
    )
    assert all(layer.frozen and layer.frozen_weight is not None for layer in layers)
    ptrs_before = tuple(layer.frozen_weight.data_ptr() for layer in layers if layer.frozen_weight is not None)

    with torch.no_grad():
        head.cross_attn.out.weight.fill_(0.25)
        head.scene_film.weight.fill_(0.1)

    policy.clear_compute_weights("all", release=False)
    assert all(not layer.frozen for layer in layers)

    head.publish_compute_weights(torch.bfloat16)
    ptrs_after = tuple(layer.frozen_weight.data_ptr() for layer in layers if layer.frozen_weight is not None)
    assert ptrs_after == ptrs_before
    assert head.cross_attn.out.frozen_weight is not None
    torch.testing.assert_close(
        head.cross_attn.out.frozen_weight[0, 0].float(), torch.tensor(0.25),
    )

    policy.clear_compute_weights("all", release=True)
    assert all(layer.frozen_weight is None for layer in layers)


@pytest.mark.parametrize("softcap", [None, 25.0])
def test_shared_action_head_static_matches_dynamic_and_handles_negative_tail_sentinel(
    softcap: float | None,
) -> None:
    torch.manual_seed(404)
    width, n_heads = 32, 2
    head = ActionHead(width, n_heads, logit_softcap=softcap)
    with torch.no_grad():
        head.scene_film.weight.normal_(0.0, 0.1)
        head.cross_attn.out.weight.normal_(0.0, 0.1)
        head.cross_attn.ffn_out.weight.normal_(0.0, 0.1)
        head.group_attn.out.weight.normal_(0.0, 0.1)
        head.group_scorer_out_w.normal_(0.0, 0.2)
        head.action_norm.weight.uniform_(0.5, 1.5)
        head.cross_attn.norm.weight.uniform_(0.5, 1.5)
        head.cross_attn.ffn_norm.weight.uniform_(0.5, 1.5)
        head.cross_attn.q_norm.weight.uniform_(0.5, 1.5)
        head.cross_attn.k_norm.weight.uniform_(0.5, 1.5)
        head.scorer_out_w.normal_(0.0, 0.2)
        head.scorer_out_b.normal_(0.0, 0.2)

    # 4 active decisions of different scene kinds + 3 inactive padded tail actions filled with -1.
    starts_np = np.array([0, 3, 8, 10, 15, 18], dtype=np.int32)
    scene_per_dec = (0, 2, 1, 3)
    kinds_np = np.empty(18, dtype=np.int32)
    fill_static_action_scene_kinds(starts_np, scene_per_dec, kinds_np)
    assert list(kinds_np[:15]) == [0, 0, 0, 2, 2, 2, 2, 2, 1, 1, 3, 3, 3, 3, 3]
    assert list(kinds_np[15:]) == [-1, -1, -1]

    starts = torch.from_numpy(starts_np)
    groups = torch.tensor([0, 1, 0, 2, 2, 3, 3, 4, 5, 5, 6, 7, 8, 9, 10, -1, -1, -1], dtype=torch.int32)
    group_starts = torch.tensor([0, 2, 5, 6, 11, 11], dtype=torch.int32)
    action_scene_kinds = torch.from_numpy(kinds_np)
    inputs = torch.randn((18, 2 * width), dtype=torch.float32)

    with torch.no_grad():
        actual = head.score_static(
            inputs, starts, action_scene_kinds, max_choices=8, compute_dtype=torch.float32,
            action_groups=groups, group_starts=group_starts,
        )
        # Dynamic reference on active prefix only.
        active_starts = starts[:5]
        active_kinds = action_scene_kinds[:15]
        ref = head.score(
            inputs[:15, :width],
            inputs[:15, width:],
            root_starts=active_starts.tolist(), action_groups=groups[:15], group_starts=group_starts[:5].tolist(),
            action_scene_kinds=active_kinds,
            compute_dtype=torch.float32,
        )
    torch.testing.assert_close(actual[:15], ref, atol=1e-5, rtol=1e-5)
    assert torch.isfinite(actual).all()


@_CUDA
@pytest.mark.parametrize("softcap", [None, 25.0])
@torch.inference_mode()
def test_cuda_shared_action_head_static_matches_dynamic(softcap: float | None) -> None:
    torch.manual_seed(405)
    width, n_heads = 64, 4
    head = ActionHead(width, n_heads, logit_softcap=softcap).cuda()
    head.scene_film.weight.normal_(0.0, 0.1)
    head.cross_attn.out.weight.normal_(0.0, 0.1)
    head.cross_attn.ffn_out.weight.normal_(0.0, 0.1)
    head.group_attn.out.weight.normal_(0.0, 0.1)
    head.group_scorer_out_w.normal_(0.0, 0.2)
    head.action_norm.weight.uniform_(0.5, 1.5)
    head.cross_attn.norm.weight.uniform_(0.5, 1.5)
    head.cross_attn.ffn_norm.weight.uniform_(0.5, 1.5)
    head.cross_attn.q_norm.weight.uniform_(0.5, 1.5)
    head.cross_attn.k_norm.weight.uniform_(0.5, 1.5)
    head.scorer_out_w.normal_(0.0, 0.2)
    head.scorer_out_b.normal_(0.0, 0.2)

    starts_np = np.array([0, 7, 19, 25, 40, 52, 56], dtype=np.int32)
    scene_per_dec = (0, 3, 1, 2, 0)
    kinds_np = np.empty(56, dtype=np.int32)
    fill_static_action_scene_kinds(starts_np, scene_per_dec, kinds_np)

    starts = torch.from_numpy(starts_np).cuda()
    groups = torch.tensor([
        *(2 * i + j % 2 for i, n in enumerate(np.diff(starts_np[:6])) for j in range(n)), -1, -1, -1, -1,
    ], dtype=torch.int32, device="cuda")
    group_starts = torch.tensor([0, 2, 4, 6, 8, 10, 10], dtype=torch.int32, device="cuda")
    kinds = torch.from_numpy(kinds_np).cuda()
    inputs = torch.randn((56, 2 * width), device="cuda", dtype=torch.bfloat16)

    actual = head.score_static(
        inputs, starts, kinds, max_choices=16, compute_dtype=torch.bfloat16,
        action_groups=groups, group_starts=group_starts,
    )
    ref = head.score(
        inputs[:52, :width],
        inputs[:52, width:],
        root_starts=starts_np[:6].tolist(), action_groups=groups[:52], group_starts=(0, 2, 4, 6, 8, 10),
        cu_seqlens=starts[:6], cu_groups=group_starts[:6],
        action_scene_kinds=kinds[:52],
        compute_dtype=torch.bfloat16,
    )
    torch.testing.assert_close(actual[:52], ref, atol=2e-2, rtol=2e-2)
    assert torch.isfinite(actual).all()


# ---------------------------------------------------------------------------
# 4. SceneEncoder static_pad_sentinel & no-grad in-place equivalence
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("device", [
    torch.device("cpu"),
    pytest.param(torch.device("cuda"), marks=_CUDA),
])
def test_scene_encoder_static_pad_sentinel_and_nograd_immutability(device: torch.device) -> None:
    torch.manual_seed(505)
    width = 32
    encoder = SceneEncoder(width).to(device)
    with torch.no_grad():
        encoder.fold_kind_scale.weight.normal_(0.0, 0.2)
        encoder.fold_kind_bias.weight.normal_(0.0, 0.2)
        encoder.owner_rel_scale.weight.normal_(0.0, 0.2)
        encoder.owner_rel_bias.weight.normal_(0.0, 0.2)
        encoder.owner_pos_weight.normal_(0.0, 0.2)

    # Real rows: 0..4; sentinel padding row: 5 (total_rows = 6).
    real_layout = SceneEncoding(
        row_count=5,
        input_rows=None,
        output_rows=None,
        _folds=(RecipeRelation(0, 3, "intent", 0), RecipeRelation(1, 4, "parameter", 2)),
        _owner_tags=((0, 0, 12, -1), (1, 1, 13, 0), (2, 0, 18, 1)),
    )
    # Padded layout mimicking static_pack.rs: extra row 5 is dummy sentinel with padding owner tags pointing to row 5.
    padded_layout = SceneEncoding(
        row_count=6,
        input_rows=None,
        output_rows=None,
        _folds=(RecipeRelation(0, 3, "intent", 0), RecipeRelation(1, 4, "parameter", 2)),
        _owner_tags=(
            (0, 0, 12, -1), (1, 1, 13, 0), (2, 0, 18, 1),
            (5, 0, 0, 0), (5, 0, 0, 0), (5, 0, 0, 0),
        ),
    )

    real_entities = torch.randn((5, width), device=device, dtype=torch.float32)
    padded_entities = torch.cat((real_entities, torch.zeros((1, width), device=device)), dim=0)
    padded_snapshot = padded_entities.clone()

    prep_real = encoder.prepare([real_layout])
    prep_padded = encoder.prepare([padded_layout])

    # 1. With grad enabled on real layout (reference)
    ref_out, _ = encoder.encode_prepared(prep_real, real_entities)

    # 2. Under no_grad with static_pad_sentinel=True:
    #    - Real rows 0..4 MUST match ref_out!
    #    - Sentinel row 5 MUST stay untouched (zero -> RMSNorm(0) = 0)!
    #    - Caller's FP32 padded_entities MUST NOT be mutated!
    with torch.no_grad():
        sent_out, _ = encoder.encode_prepared(
            prep_padded, padded_entities, static_pad_sentinel=True,
        )
    torch.testing.assert_close(sent_out[:5], ref_out, atol=1e-5, rtol=1e-5)
    assert torch.all(sent_out[5] == 0.0).item()
    assert torch.equal(padded_entities, padded_snapshot)

    # 3. Under static_pad_sentinel=False (dynamic Learner path), row 5 IS a real row and MUST be updated!
    dyn_out, _ = encoder.encode_prepared(
        prep_padded, padded_entities, static_pad_sentinel=False,
    )
    torch.testing.assert_close(dyn_out[:5], ref_out, atol=1e-5, rtol=1e-5)
    assert not torch.all(dyn_out[5] == 0.0).item()


# ---------------------------------------------------------------------------
# 5. ActorGraphs.prepare_native_batch: scene_span precheck & Rust scene_index handoff
# ---------------------------------------------------------------------------


def test_prepare_native_batch_span_precheck_and_rust_scene_index_handoff(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(606)
    policy = SamplingPolicy(
        table_size=32,
        width=32,
        operations=OPERATIONS,
        roles=ROLES,
        compute_dtype=torch.bfloat16,
        heads=2,
        character_experts=CharacterExpertsConfig(
            layers="A", characters=("ironclad", "silent"), shared_width=16, expert_width=16,
        ),
        scene_experts=SceneExpertsConfig(
            layers="A", scenes=SCENE_KINDS, expert_width=16,
        ),
    )
    policy.publish_compute_weights("all")
    graphs = ActorGraphs(policy, host_slots=2)

    monkeypatch.setattr("autospire.torch_model.actor_graph.cuda_graph_enabled", lambda: True)
    monkeypatch.setattr("autospire.torch_model.actor_graph._cuda_grouped_mm_enabled", lambda: True)

    # Avoid pinned CUDA memory allocation on CPU-only machines
    class _CpuHost:
        def __init__(self, layout: tuple[tuple[int, torch.dtype], ...], batch: int) -> None:
            words = sum(n for n, _ in layout)
            self.inputs = torch.empty(words, dtype=torch.int32)
            self.results = torch.empty((2, batch), dtype=torch.float32)
            self.done = SimpleNamespace(record=lambda: None, synchronize=lambda: None)
            raw = self.inputs.numpy()
            views: list[np.ndarray] = []
            offset = 0
            for length, dtype in layout:
                part = raw[offset:offset + length]
                views.append(part.view(np.float32) if dtype == torch.float32 else part)
                offset += length
            self.views = tuple(views)
            self.busy = False

    monkeypatch.setattr("autospire.torch_model.actor_graph._Host.allocate", _CpuHost)

    first_bucket = ACTOR_GRAPH_BUCKETS[0]
    second_bucket = ACTOR_GRAPH_BUCKETS[1]
    assert first_bucket.batch >= 4 and second_bucket.backbone_cap > first_bucket.backbone_cap

    attempted_buckets: list[int] = []
    received_char_index: list[Any] = []
    received_scene_index: list[Any] = []

    class _FakeBatchObj:
        slots = [0, 1, 2, 3]
        total_terms = 10
        total_rows = 10
        scene_span = first_bucket.backbone_cap - 1
        max_scene_len = 32
        characters = ["silent", "ironclad", "ironclad", "silent"]
        scene_kinds = [2, 3, 0, 0]

        def pack_static_into(
            self,
            batch: int,
            _entity_offset: int,
            scene_shape: tuple[int, int, int, int],
            _action_caps: Any,
            char_index: Any,
            _greedy: bool,
            views: list[np.ndarray],
            backbone_end: int,
            scene_index: Any = None,
        ) -> bool:
            attempted_buckets.append(batch)
            received_char_index.append(char_index)
            received_scene_index.append(scene_index)
            rows, folds, owners, _ = scene_shape
            assert rows == second_bucket.scene_rows
            assert views[3].size == 3 * folds + 3 * owners
            assert views[4].size == 2 * folds + owners
            # Fill action starts (views[backbone_end + 2]) and scene kinds (views[backbone_end + 4]).
            act_starts = views[backbone_end + 2]
            act_starts[:5] = [0, 2, 5, 7, 10]
            act_starts[5:] = 10
            act_kinds = views[backbone_end + 4]
            act_kinds.fill(-1)
            for idx, kind in enumerate(self.scene_kinds):
                act_kinds[int(act_starts[idx]):int(act_starts[idx + 1])] = kind
            return True

    plan = graphs.prepare_native_batch(_FakeBatchObj())
    assert plan is not None
    # First bucket skipped by pre-check because scene_span + n_items > first_bucket.backbone_cap.
    assert attempted_buckets == [second_bucket.batch]
    assert plan.spec == second_bucket
    # V4 passes fixed-list/dict char_index and 4-element scene_index directly to Rust (zero Python re-sort!).
    assert received_scene_index == [[0, 1, 2, 3]]
    assert received_char_index[0] is not None
    # Verify Rust pack_static_into populated active action scene kinds and filled inactive tail with -1.
    action_scene_kinds = plan.host.views[plan.backbone_end + 4]
    assert list(action_scene_kinds[:10]) == [2, 2, 3, 3, 3, 0, 0, 0, 0, 0]
    assert np.all(action_scene_kinds[10:] == -1)
    graphs.release(plan)

    # Scenes longer than 256 tokens must bail before allocating larger bucket slabs.
    oversized = _FakeBatchObj()
    oversized.max_scene_len = 257
    allocated_before = set(graphs._hosts)
    assert graphs.prepare_native_batch(oversized) is None
    assert set(graphs._hosts) == allocated_before


# ---------------------------------------------------------------------------
# 6. ActorGraphs._replay_plan D2H & done.record() BEFORE on_visible(visible)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("read_logps", [True, False])
def test_replay_plan_copies_results_and_records_done_before_on_visible(read_logps: bool) -> None:
    policy = SamplingPolicy(
        table_size=16,
        width=8,
        operations=OPERATIONS,
        roles=ROLES,
        compute_dtype=torch.float32,
        heads=1,
    )
    graphs = ActorGraphs(policy, host_slots=2)
    bucket = ACTOR_GRAPH_BUCKETS[0]

    events: list[str] = []

    class _TrackedTensor:
        def __init__(self, data: torch.Tensor, name: str) -> None:
            self.data = data
            self._name = name

        def copy_(self, src: Any, non_blocking: bool = False) -> _TrackedTensor:
            events.append(f"copy:{self._name}")
            src_t = src.data if isinstance(src, _TrackedTensor) else src
            self.data.copy_(src_t)
            return self

        def __getitem__(self, item: Any) -> _TrackedTensor:
            return _TrackedTensor(self.data[item], f"{self._name}[{item}]")

    class _TrackedEvent:
        def record(self) -> None:
            events.append("done.record")

    class _TrackedGraph:
        def replay(self) -> None:
            events.append("graph.replay")

    draws = torch.tensor([[1.0, 2.0, 0.0, 0.0], [-0.5, -0.25, 0.0, 0.0]], dtype=torch.float32)
    visible_out = torch.arange(48, dtype=torch.float32).reshape(6, 8)
    entry = _Captured(
        graph=cast(Any, _TrackedGraph()),
        inputs=cast(Any, _TrackedTensor(torch.zeros(4, dtype=torch.int32), "entry.inputs")),
        outputs=(draws, visible_out),
    )
    key = graphs._graph_key(bucket)
    policy.scene._cuda_graphs.put(key, entry)

    host = SimpleNamespace(
        inputs=torch.tensor([1, 2, 3, 4], dtype=torch.int32),
        results=_TrackedTensor(torch.zeros((2, 4), dtype=torch.float32), "host.results"),
        done=_TrackedEvent(),
        views=(),
        busy=True,
    )
    plan = StaticRoot(
        spec=bucket,
        scene=PreparedScene((0, 4), None, [], None, [], None, None),
        host=cast(Any, host),
        layout=(),
        backbone_end=7,
    )

    replayed = graphs._replay_plan(plan, capture_rows=5, read_logps=read_logps)
    assert replayed is not None
    result_entry, captured_ctx, captured_ready = replayed
    assert result_entry is entry
    assert captured_ready is None

    expected_copy = "copy:host.results" if read_logps else "copy:host.results[0]"
    assert events == ["copy:entry.inputs", "graph.replay", expected_copy, "done.record"]

    # Verify both results and captured context received the exact data.
    torch.testing.assert_close(host.results.data[0], draws[0])
    if read_logps:
        torch.testing.assert_close(host.results.data[1], draws[1])
    else:
        assert torch.all(host.results.data[1] == 0.0).item()
    assert captured_ctx is not None and captured_ctx.shape == (5, 8)
    torch.testing.assert_close(captured_ctx, visible_out[:5])
    # Verify capture_rows=0 returns None context (eval / play isolation).
    replayed_no_ctx = graphs._replay_plan(plan, capture_rows=0, read_logps=read_logps)
    assert replayed_no_ctx is not None and replayed_no_ctx[1] is None
