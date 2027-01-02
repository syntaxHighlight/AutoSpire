"""End-to-end V8 static packing parity (Rust pack_static_v8_into & pack_v8_batch vs eager SamplingPolicy)."""

from __future__ import annotations

import asyncio
import shutil
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from autospire.config import CharacterExpertsConfig, CriticConfig, ModelConfig
from autospire.engine.native import default_extension_path, load_native_extension
from autospire.engine.rollout import NativeRollout
from autospire.engine.training_vocabulary import InstalledVocabulary, numeric_symbol_ids
from autospire.representation.packing import pack_v8_decisions
from autospire.representation.scene_layout import unpack_native_eager_batch
from autospire.representation.scene_schema import (
    V8_ACTION_REF_SLOTS,
    V8_ACTION_SCALAR_DIM,
    V8_CAT_SLOTS,
    V8_NUM_SLOTS,
    V8_TAG_SLOTS,
)
from autospire.torch_model.actor_graph import (
    ActorGraphs,
    StaticRoot,
    StaticV8Fields,
    StaticV8HostViews,
    _v8_bucket_layout,
)
from autospire.torch_model.recipe_runtime import recipe_policy
from autospire.torch_model.static_buckets import StaticActorBucketSpec, default_actor_bucket

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor/spire-sim"


def _require_native() -> InstalledVocabulary:
    if not default_extension_path(FORK).is_file():
        pytest.skip("compiled Rust simulator not present")
    return InstalledVocabulary.load(load_native_extension(FORK), ROOT, FORK)


def _alloc_views(
    layout: StaticV8Fields,
) -> tuple[torch.Tensor, tuple[np.ndarray, ...], StaticV8HostViews]:
    buf = torch.empty(layout.total_int32_elements, dtype=torch.int32)
    views, named = layout.bind_host_views(buf.numpy())
    return buf, views, named


@pytest.mark.parametrize("use_char_experts", [False, True])
@pytest.mark.parametrize("greedy", [False, True])
def test_rust_pack_static_v8_forward_matches_eager_and_dynamic_v8(
    use_char_experts: bool, greedy: bool,
) -> None:
    vocab = _require_native()
    torch.manual_seed(20260801)
    chars = ("Ironclad", "Silent", "Defect", "Fool")
    cfg = ModelConfig(
        width=32,
        heads=4,
        scene_schedule="AB",
        precision="float32",
        critic=CriticConfig(layers=1),
        character_experts=(
            CharacterExpertsConfig("B", 16, 16, chars) if use_char_experts else None
        ),
    )
    model = recipe_policy(
        vocab.table_size,
        cfg,
        critic_move_count=len(vocab.moves),
        device="cpu",
        numeric_symbol_ids=numeric_symbol_ids(vocab),
    ).eval()
    with torch.no_grad():
        for blk in model.scene.blocks:
            if blk.character_experts is not None:
                blk.character_experts.w_out.normal_(std=0.1)
        model.action_head.scorer_out_w.normal_(std=0.2)
        model.action_head.group_scorer_out_w.normal_(std=0.2)

    starts = [
        ("Ironclad", "v8-parity-ic", 0, "r0", 0, 101, True, False),
        ("Silent", "v8-parity-si", 5, "r1", 1, 202, True, False),
        ("Fool", "v8-parity-fl", 10, "r2", 2, 303, True, False),
        ("Defect", "v8-parity-df", 2, "r3", 3, 404, True, False),
    ]
    run = NativeRollout.new_batched(
        vocab, starts, workers=1, capacity=4, privileged=False, max_steps=16, timeout_ms=5000, scene_depth=5,
    )
    with closing(run):
        batch_obj, _, _ = run.take_batch(4, 4, 65536, 5000)
        assert batch_obj is not None and len(batch_obj) == 4
        eager_items = unpack_native_eager_batch(batch_obj, scene_depth=5)
        prepared = [
            model.prepare_decision(it.decision, layout=it.layout, character=it.character)
            for it in eager_items
        ]
        draw_keys = [it.draw_key for it in eager_items]

        # 1) Eager dynamic V8 decisions + sampling.
        with torch.inference_mode():
            eager_decs = model.decisions(prepared, online=False)
            eager_ords, eager_lps = model.sample_roots_arrays(eager_decs, draw_keys, greedy=greedy)
            eager_ctx = torch.cat([d.context_tokens for d in eager_decs], dim=0)

        # 2) Rust direct pack_static_v8_into + StaticRoot.forward on CPU.
        with model.frozen_weights():
            spec = StaticActorBucketSpec(batch=8, backbone_cap=512, action_k_cap=32)
            layout = _v8_bucket_layout(model, spec)
            assert layout is not None
            buf, views, named = _alloc_views(layout)
            char_index = (
                {c: i for i, c in enumerate(chars)}
                if use_char_experts
                else None
            )
            ok = bool(batch_obj.pack_static_v8_into(
                spec.batch, spec.backbone_cap, spec.action_k_cap, char_index, greedy, list(views),
            ))
            assert ok

            from types import SimpleNamespace

            static_root = StaticRoot(spec, SimpleNamespace(views=views, named=named), layout)  # type: ignore[arg-type]
            assert static_root.valid_rows == eager_ctx.shape[0]
            with torch.inference_mode():
                packed_draws, visible_ctx = static_root.forward(model, buf)

        static_ords = packed_draws[0, :4].long()
        static_lps = packed_draws[1, :4]
        assert static_ords.tolist() == eager_ords.tolist()
        torch.testing.assert_close(static_lps, eager_lps, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(visible_ctx[: eager_ctx.shape[0]], eager_ctx, atol=1e-5, rtol=1e-5)

        # 3) Verify Rust pack_v8_batch shapes & fixed widths.
        packed, _ = pack_v8_decisions(
            prepared,
            [True] * 4,
            characters=[it.character for it in eager_items] if use_char_experts else None,
            character_order={c: i for i, c in enumerate(chars)} if use_char_experts else None,
            noncombat_map_depth=5,
            numeric_symbol_set=frozenset(numeric_symbol_ids(vocab)),
        )
        assert packed.cat_ids.shape[1] == V8_CAT_SLOTS
        assert packed.num_ids.shape[1] == V8_NUM_SLOTS
        assert packed.owner_tags.shape[1] == V8_TAG_SLOTS
        assert packed.action_refs.shape[2] == V8_ACTION_REF_SLOTS
        assert packed.action_scalars.shape[2] == V8_ACTION_SCALAR_DIM
        assert packed.total_tokens == eager_ctx.shape[0]


def test_actor_graphs_cache_seal_and_host_slot_ring() -> None:
    cfg = ModelConfig(width=16, heads=2, scene_schedule="A", precision="bfloat16")
    model = recipe_policy(16, cfg, critic_move_count=2, device="cpu")
    graphs = ActorGraphs(model, host_slots=2)
    spec = default_actor_bucket(4)
    key = graphs._graph_key(spec)
    assert key not in model.scene._cuda_graphs
    model.scene._cuda_graphs.put(key, object())  # type: ignore[arg-type]
    assert key in model.scene._cuda_graphs
    assert not model.scene.graph_replay_only
    model.scene.seal_cuda_graphs()
    assert model.scene.graph_replay_only


def test_evaluate_checkpoint_rejects_missing_character_expert_override(tmp_path: Path) -> None:
    from autospire.training.checkpoint import CheckpointMetadata
    from autospire.training.checkpoint_store import RestoredCheckpoint
    from autospire.training.evaluate import evaluate_checkpoint

    store_dir = tmp_path / "store"
    store_dir.mkdir()
    shutil.copy(Path(__file__).resolve().parent / "fixtures" / "rloo.json", store_dir / "training.json")
    model_cfg = ModelConfig(
        16, 2, "A",
        character_experts=CharacterExpertsConfig(
            layers="A",
            shared_width=8,
            expert_width=8,
            characters=("Ironclad", "Silent"),
        ),
    )
    metadata = CheckpointMetadata(
        directory=store_dir,
        completed_rounds=1,
        model_configuration=model_cfg.to_json(),
        vocabulary={},
        optimizer_configuration={},
        optimizer_updates=1,
        online_policy_id="round-1",
    )
    restored = RestoredCheckpoint(metadata, store_dir)
    out_dir = tmp_path / "eval_out"
    with pytest.raises(ValueError, match="missing rollout characters: Defect"):
        asyncio.run(evaluate_checkpoint(
            restored,
            out_dir,
            characters=["Defect"],
            ascension=0,
            seed_prefix="eval",
            count=1,
            emit=lambda _event: None,
        ))
    assert not out_dir.exists()
    # Ensure patch import is referenced cleanly if needed.
    assert patch is not None


def test_v8_rows_stay_within_32_slots_across_all_characters() -> None:
    """Guard against V8 32-slot silent truncation on Fool, Regent, Necrobinder, and base characters."""
    from autospire.engine import EngineOptions, load_catalog, probe_start
    from autospire.engine.rollout import NativeRollout
    from autospire.engine.training_vocabulary import numeric_symbol_ids

    fork = Path("vendor/spire-sim")
    catalog = load_catalog(fork)
    num_ids = set(numeric_symbol_ids(catalog) or ())
    for character in ("Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool"):
        start = probe_start(EngineOptions(fork=fork, character=character, ascension=10), f"slot-test-{character}")
        eng = NativeRollout.new_batched(
            catalog,
            [(start.character, start.seed, 10, "r0", 0, 101, True, True)],
            workers=1,
            privileged=True,
            timeout_ms=10_000,
            max_steps=80,
            retries=0,
            capacity=1,
        )
        try:
            while True:
                batch, ended, done = eng.take_batch(1, 1, 1 << 20, 5000)
                if batch is not None:
                    eng.submit_batch(
                        batch.slots, [0] * len(batch.slots), [-0.5] * len(batch.slots), [None] * len(batch.slots),
                    )
                for slot in ended:
                    prev_after = None
                    for step_i, rec in enumerate(slot.materialize_steps()):
                        frame = rec[0] if rec[0] is not None else prev_after
                        prev_after = rec[1]
                        assert frame is not None
                        offsets = frame.column(0)
                        indices = frame.column(1)
                        weights = frame.column(2)
                        for r in range(len(offsets) - 1):
                            lo, hi = int(offsets[r]), int(offsets[r + 1])
                            cats: set[int] = set()
                            nums: set[int] = set()
                            for sym, weight in zip(indices[lo:hi], weights[lo:hi], strict=True):
                                si = int(sym)
                                if si == 0:
                                    continue
                                if si in num_ids:
                                    if float(weight) != 0.0:
                                        nums.add(si)
                                else:
                                    cats.add(si)
                            assert len(nums) <= 32, f"{character} step {step_i} row {r} overflowed num slots: {len(nums)}"
                            assert len(cats) <= 32, f"{character} step {step_i} row {r} overflowed cat slots: {len(cats)}"
                if done:
                    break
        finally:
            eng.close()


@pytest.mark.parametrize("greedy", [False, True])
@pytest.mark.parametrize("as_2d", [False, True])
def test_pack_static_v8_multi_branch_draws_parity_and_independence(greedy: bool, as_2d: bool) -> None:
    vocab = _require_native()
    cfg = ModelConfig(width=32, heads=4, scene_schedule="AB", precision="float32")
    model = recipe_policy(
        vocab.table_size,
        cfg,
        critic_move_count=len(vocab.moves),
        device="cpu",
        numeric_symbol_ids=numeric_symbol_ids(vocab),
    ).eval()

    starts = [
        ("Ironclad", "v8-draw-0", 0, "r0", 0, 101, True, False),
        ("Silent", "v8-draw-1", 0, "r1", 1, 202, True, False),
        ("Defect", "v8-draw-2", 0, "r2", 2, 303, True, False),
    ]
    run = NativeRollout.new_batched(
        vocab, starts, workers=1, capacity=3, privileged=False, max_steps=8, timeout_ms=5000, scene_depth=5,
    )
    with closing(run):
        batch_obj, _, _ = run.take_batch(3, 3, 65536, 5000)
        assert batch_obj is not None and len(batch_obj) == 3

        spec = StaticActorBucketSpec(batch=8, backbone_cap=512, action_k_cap=32)
        layout = _v8_bucket_layout(model, spec)
        assert layout is not None

        # 1) Single-column reference packing.
        _, views_1, named_1 = _alloc_views(layout)
        named_1.draws_u.fill(99.0)
        ok_1 = bool(batch_obj.pack_static_v8_into(
            spec.batch, spec.backbone_cap, spec.action_k_cap, None, greedy, list(views_1),
        ))
        assert ok_1
        assert np.all(named_1.draws_u[3:] == 0.0)

        # 2) Multi-branch packing (max_branches = 4), testing both flat 1D and 2D draws views.
        max_branches = 4
        _, views_k_base, _ = _alloc_views(layout)
        draws_k = np.full(
            (spec.batch, max_branches) if as_2d else (spec.batch * max_branches,),
            99.0,
            dtype=np.float32,
        )
        views_k = list(views_k_base[:-1]) + [draws_k]
        ok_k = bool(batch_obj.pack_static_v8_into(
            spec.batch, spec.backbone_cap, spec.action_k_cap, None, greedy, views_k,
        ))
        assert ok_k

        mat = draws_k.reshape(spec.batch, max_branches)
        # Column 0 must match single-column draws bit-for-bit.
        assert np.array_equal(mat[:3, 0].view(np.uint32), named_1.draws_u[:3].view(np.uint32))
        # Trailing dummy slots [n..batch) must be 0.0.
        assert np.all(mat[3:, :] == 0.0)

        if greedy:
            assert np.all(mat[:3, :] == -1.0)
        else:
            # All active draws in [-0.5, 0.5] and all 4 branches strictly distinct per item.
            assert np.all((mat[:3, :] >= -0.5) & (mat[:3, :] <= 0.5))
            for row in range(3):
                bits = [int(x) for x in mat[row].view(np.uint32)]
                assert len(set(bits)) == max_branches
            # Deterministic repeat call produces identical bits.
            draws_k2 = np.empty_like(draws_k)
            views_k2 = list(views_k_base[:-1]) + [draws_k2]
            assert bool(batch_obj.pack_static_v8_into(
                spec.batch, spec.backbone_cap, spec.action_k_cap, None, greedy, views_k2,
            ))
            assert np.array_equal(draws_k.view(np.uint32), draws_k2.view(np.uint32))

        # 3) Non-divisible draws length raises ValueError.
        bad_draws = np.zeros(spec.batch * max_branches + 1, dtype=np.float32)
        with pytest.raises(ValueError, match="draws"):
            batch_obj.pack_static_v8_into(
                spec.batch, spec.backbone_cap, spec.action_k_cap, None, greedy,
                list(views_k_base[:-1]) + [bad_draws],
            )


@pytest.mark.parametrize("max_branches", [1, 2, 3, 4])
@pytest.mark.parametrize("greedy", [False, True])
def test_static_root_kway_forward_and_branch_uniforms_match_eager_parity(
    max_branches: int, greedy: bool,
) -> None:
    from types import SimpleNamespace

    from autospire.torch_model.action_head import branch_draw_uniforms
    from autospire.torch_model.actor_graph import _unpack_packed_draws
    from autospire.torch_model.recipe_runtime import RecipeActor

    vocab = _require_native()
    torch.manual_seed(20270102)
    cfg = ModelConfig(width=32, heads=4, scene_schedule="AB", precision="float32", critic=CriticConfig(layers=1))
    model = recipe_policy(
        vocab.table_size,
        cfg,
        critic_move_count=len(vocab.moves),
        device="cpu",
        numeric_symbol_ids=numeric_symbol_ids(vocab),
    ).eval()
    with torch.no_grad():
        model.action_head.scorer_out_w.normal_(std=0.25)
        model.action_head.group_scorer_out_w.normal_(std=0.25)

    starts = [
        ("Ironclad", "kway-parity-0", 0, "r0", 0, 101, True, False),
        ("Silent", "kway-parity-1", 3, "r1", 1, 202, True, False),
        ("Defect", "kway-parity-2", 6, "r2", 2, 303, True, False),
        ("Fool", "kway-parity-3", 9, "r3", 3, 404, True, False),
    ]
    min_action_prob = 0.1
    run = NativeRollout.new_batched(
        vocab, starts, workers=1, capacity=4, privileged=False, max_steps=12, timeout_ms=5000, scene_depth=5,
    )
    with closing(run):
        batch_obj, _, _ = run.take_batch(4, 4, 65536, 5000)
        assert batch_obj is not None and len(batch_obj) == 4

        # 1) Python branch_draw_uniforms matches Rust pack_static_v8_into bit-for-bit.
        spec = StaticActorBucketSpec(batch=8, backbone_cap=512, action_k_cap=32)
        with model.frozen_weights():
            layout = _v8_bucket_layout(model, spec, max_branches=max_branches)
            assert layout is not None
            assert layout.packed_draw_rows == (2 if max_branches == 1 else 2 * max_branches + 3)
            buf, views, named = _alloc_views(layout)
            ok = bool(batch_obj.pack_static_v8_into(
                spec.batch, spec.backbone_cap, spec.action_k_cap, None, greedy, list(views),
            ))
            assert ok

            py_uniforms = branch_draw_uniforms(batch_obj.draw_keys, max_branches, greedy=greedy)
            rust_uniforms = named.draws_u.reshape(spec.batch, max_branches)[:4]
            assert np.array_equal(py_uniforms.view(np.uint32), rust_uniforms.view(np.uint32))

            static_root = StaticRoot(
                spec,
                SimpleNamespace(views=views, named=named),  # type: ignore[arg-type]
                layout,
                min_action_prob=min_action_prob,
            )
            with torch.inference_mode():
                packed_draws, _ = static_root.forward(model, buf)

        assert packed_draws.shape == (layout.packed_draw_rows, spec.batch)
        st_ords, st_lps, st_kway = _unpack_packed_draws(
            packed_draws[:, :4].tolist(), max_branches, read_logps=True,
        )

        # 2) Eager RecipeActor._sample_native_eager_kway produces identical draws & stats.
        async def run_eager() -> tuple[list[int], list[float] | None, object]:
            async with RecipeActor(model, width=4, wait_seconds=0.0, work_limit=65536, greedy=greedy) as actor:
                ords, lps, _, kway = await actor.run(
                    lambda: actor._sample_native_eager_kway(
                        batch_obj, 5, True, max_branches, min_action_prob, None,
                    ),
                )
                return ords, lps, kway

        eg_ords, eg_lps, eg_kway = asyncio.run(run_eager())
        assert st_ords == eg_ords
        assert st_lps is not None and eg_lps is not None
        np.testing.assert_allclose(st_lps, eg_lps, atol=1e-5, rtol=1e-5)

        if max_branches == 1:
            assert st_kway is None and eg_kway is None
        else:
            assert st_kway is not None and eg_kway is not None
            assert st_kway.ordinals == eg_kway.ordinals  # type: ignore[attr-defined]
            np.testing.assert_allclose(st_kway.base_logps, eg_kway.base_logps, atol=1e-5, rtol=1e-5)  # type: ignore[attr-defined]
            np.testing.assert_allclose(st_kway.top1_probs, eg_kway.top1_probs, atol=1e-5, rtol=1e-5)  # type: ignore[attr-defined]
            np.testing.assert_allclose(st_kway.entropies, eg_kway.entropies, atol=1e-5, rtol=1e-5)  # type: ignore[attr-defined]
            assert st_kway.eligible_counts == eg_kway.eligible_counts  # type: ignore[attr-defined]
            for row_ords in st_kway.ordinals:
                valid = [o for o in row_ords if o >= 0]
                assert len(valid) == len(set(valid))


def test_actor_graphs_graph_key_isolates_max_branches_and_min_action_prob() -> None:
    cfg = ModelConfig(width=16, heads=2, scene_schedule="A", precision="bfloat16")
    model = recipe_policy(16, cfg, critic_move_count=2, device="cpu")
    graphs = ActorGraphs(model, host_slots=2)
    spec = default_actor_bucket(4)

    k1_a = graphs._graph_key(spec, max_branches=1, min_action_prob=0.0)
    k1_b = graphs._graph_key(spec, max_branches=1, min_action_prob=0.25)
    k2_a = graphs._graph_key(spec, max_branches=2, min_action_prob=0.0)
    k2_b = graphs._graph_key(spec, max_branches=2, min_action_prob=0.05)
    k3_b = graphs._graph_key(spec, max_branches=3, min_action_prob=0.05)

    # max_branches=1 ignores min_action_prob (zero overhead single-way graph).
    assert k1_a == k1_b
    assert len({k1_a, k2_a, k2_b, k3_b}) == 4
