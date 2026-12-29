"""Native Actor inputs must agree with the CPU reference after the rollout closes."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch

from autospire.config import ModelConfig
from autospire.engine.native import default_extension_path, load_native_extension
from autospire.engine.rollout import NativeRollout
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.representation.recipe_steps import RecipeStep, decode_settled
from autospire.representation.scene_layout import unpack_native_eager_batch
from autospire.torch_model.recipe_runtime import recipe_policy
from autospire.torch_model.scene_encoder import _scene_bucket
from autospire.torch_model.static_actions import prepare_actions_direct, static_actions_layout

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor" / "spire-sim"
LIBRARY = default_extension_path(FORK)
pytestmark = pytest.mark.skipif(not LIBRARY.is_file(), reason="compiled libspire_native not present")


def _out(layout: tuple[tuple[int, torch.dtype], ...]) -> tuple[np.ndarray, ...]:
    return tuple(torch.empty(size, dtype=dtype, device="cpu").numpy() for size, dtype in layout)


def test_native_actor_columns_match_eager_for_travel_and_combat() -> None:
    vocab = InstalledVocabulary.load(load_native_extension(FORK), ROOT, FORK)
    model = recipe_policy(vocab.plan.table_size, ModelConfig(16, 2, "A"), device="cpu")
    run = NativeRollout.new_batched(
        vocab, [("Ironclad", "batch009-1212-fixed", 0, "r0", 0, 101, True, False)],
        workers=1, capacity=1, privileged=False, max_steps=10, timeout_ms=5000,
        scene_depth=model.noncombat_map_depth,
    )
    items = []
    steps: list[RecipeStep] = []
    try:
        batch_obj, ended, done = run.take_batch(1, 1, 65536, 5000)
        assert batch_obj is not None and not ended and not done
        (eager,) = unpack_native_eager_batch(batch_obj, scene_depth=model.noncombat_map_depth)
        current = eager.decision
        layout = None
        for _ in range(3):
            item = model.prepare_decision(current, layout=layout)
            items.append(item)
            raw_enc, routes = item.encoding._native, item.actions._native
            assert raw_enc is not None and routes is not None
            # Both opening and settled scenes already own the root columns.
            # Reusing either layout must not allocate another native CSR.
            live = run.stats()["live_frame_bytes"]
            again = model.prepare_decision(current, layout=item.scene)
            assert run.stats()["live_frame_bytes"] == live
            assert again.actions is item.actions
            assert again.entities.indices is item.entities.indices
            assert again.entities.offsets is item.entities.offsets
            assert again.entities.coefficients is item.entities.coefficients
            ops = routes.operations
            assert ops.dtype == np.int32
            assert not ops.flags.writeable and ops.flags.c_contiguous
            assert np.shares_memory(item.actions.operations, ops)
            assert np.shares_memory(item.actions.group_ids, routes.group_ids)
            edges = item.encoding._compiled_edges
            assert edges is not None and any(
                c is not None and not c.flags.writeable and c.flags.c_contiguous
                for c in (edges.fold[0] if edges.fold is not None else None, edges.tag_rows)
            )
            before = current
            run.submit_batch(batch_obj, [0], [-0.5], None)
            batch_obj, ended, done = run.take_batch(1, 1, 65536, 5000)
            assert batch_obj is not None and not ended and not done
            (eager,) = unpack_native_eager_batch(batch_obj, scene_depth=model.noncombat_map_depth)
            current = eager.decision
            fused = (
                decode_settled(eager.settled, eager.frame, model.noncombat_map_depth)
                if eager.settled is not None
                else None
            )
            steps.append(RecipeStep(
                before, 0, item, after=current, _fused=fused,
            ))
            layout = fused[0] if fused is not None else None
    finally:
        run.close()

    assert len(items[1].actions.position.values) and len(items[2].actions.preview.values)
    assert items[2].encoding.input_rows is not None
    resident = model.prepare_root_batch(items, [11, 12, 13], resident=True)
    batch = 4
    rows = batch * 96
    shape = _scene_bucket(rows)
    out = np.empty(sum(shape.lengths), np.int32), np.empty(sum(shape.sizes), np.float32)
    layouts = [item.encoding for item in items]
    with patch("autospire.torch_model.scene_encoder._compile_scene_edges", side_effect=AssertionError):
        for layout in layouts:
            model.scene_encoder.precompile(layout)
        scene = model.scene_encoder.prepare_static_into(layouts, rows, out)
    assert scene is not None
    assert scene.indices is not None and scene.weights is not None
    assert model.scene_encoder.prepare_static_into(layouts, resident.scene.starts[-1], out) is None
    actions = prepare_actions_direct(
        items, resident.scene.starts, resident.plan.output_spans, model._entity_offset,
        resident.sampling.uniforms, resident.sampling.width, batch, out=_out(static_actions_layout(batch)),
    )
    assert actions is not None
    dynamic = model.prepare_root_batch(items, [11, 12, 13]).actions
    assert dynamic is not None
    assert dynamic.group_starts[1] == 1  # Neow choices
    assert dynamic.group_starts[3] - dynamic.group_starts[2] >= 2  # Play card vs end turn
    n = dynamic.root_starts[-1]
    np.testing.assert_array_equal(actions[5][:n], dynamic.action_groups)
    assert actions[6].tolist() == [*dynamic.group_starts, dynamic.group_starts[-1] + 1]
    assert actions[5][n] == dynamic.group_starts[-1]
    assert (actions[5][n + 1:] == -1).all()


def test_travel_burst_packs_cleanly_into_static_scene_buckets() -> None:
    vocab = InstalledVocabulary.load(load_native_extension(FORK), ROOT, FORK)
    model = recipe_policy(vocab.plan.table_size, ModelConfig(16, 2, "A"), device="cpu")
    run = NativeRollout.new_batched(
        vocab, [("Ironclad", "batch009-1212-fixed", 0, "r0", 0, 101, False, False)],
        workers=1, capacity=1, privileged=False, max_steps=3, timeout_ms=5000,
        scene_depth=model.noncombat_map_depth,
    )
    try:
        opening, ended, done = run.take_batch(1, 1, 65536, 5000)
        assert opening is not None and not ended and not done
        run.submit_batch(opening, [0], None, None)
        travel, ended, done = run.take_batch(1, 1, 65536, 5000)
        assert travel is not None and not ended and not done
        (eager,) = unpack_native_eager_batch(travel, scene_depth=model.noncombat_map_depth)
        item = model.prepare_decision(eager.decision)
    finally:
        run.close()

    rows = 64 * 96
    shape = _scene_bucket(rows)
    out = np.empty(sum(shape.lengths), np.int32), np.empty(sum(shape.sizes), np.float32)
    # Without static map-edge GNN columns, 32 travel scenes now pack cleanly into the static bucket.
    assert model.scene_encoder.prepare_static_into([item.encoding] * 32, rows, out) is not None
    dense = _scene_bucket(128 * 96)
    dense_out = np.empty(sum(dense.lengths), np.int32), np.empty(sum(dense.sizes), np.float32)
    assert model.scene_encoder.prepare_static_into([item.encoding] * 32, 128 * 96, dense_out) is not None


def test_native_actor_batch_pack_static_into_invariants() -> None:
    from autospire.torch_model.scene_encoder import default_scene_bucket
    from autospire.torch_model.static_actions import default_action_bucket

    vocab = InstalledVocabulary.load(load_native_extension(FORK), ROOT, FORK)
    model = recipe_policy(vocab.plan.table_size, ModelConfig(16, 2, "A"), device="cpu")
    run = NativeRollout.new_batched(
        vocab,
        [
            ("Ironclad", "batch009-1212-fixed", 0, "r0", 0, 101, False, False),
            ("Silent", "batch009-1212-fixed", 1, "r1", 1, 202, False, False),
        ],
        workers=1, capacity=2, privileged=False, max_steps=6, timeout_ms=5000,
        scene_depth=model.noncombat_map_depth,
    )
    try:
        batch_obj, completed, done = run.take_batch(2, 65536, 5000, 50)
        assert batch_obj is not None and not completed and not done
        assert len(batch_obj) == 2
        assert batch_obj.acts == [1, 1]
        assert dict(zip(batch_obj.run_ids, batch_obj.ascensions, strict=True)) == {"r0": 0, "r1": 1}
        b = 4
        rows = b * 96
        scene_spec = default_scene_bucket(rows)
        scene_shape = (scene_spec.rows, scene_spec.fold_cap, scene_spec.owner_cap, scene_spec.owner_tags)
        act_spec = default_action_bucket(b)
        # Layout: 7 entity/scene/gather/visible + 3 backbone (cu_seq, groups, experts) + 7 actions
        views = [
            np.empty(b * 1536, np.int32),                    # 0: entity indices
            np.empty(rows + 1, np.int32),                    # 1: entity offsets
            np.empty(b * 1536, np.float32),                  # 2: entity weights
            np.empty(sum(_scene_bucket(rows).lengths), np.int32),   # 3: scene edges
            np.empty(sum(_scene_bucket(rows).sizes), np.float32),   # 4: scene weights
            np.empty(b * 64, np.int32),                      # 5: gather
            np.empty(b * 64, np.int32),                      # 6: visible
            np.empty(b + 1, np.int32),                       # 7: cu_seq
            np.empty(b * 64, np.int32),                      # 8: groups
            np.empty(6, np.int32),                           # 9: experts
            *[t.numpy() for t in (torch.empty(s, dtype=d) for s, d in static_actions_layout(b))],  # 10..16
        ]
        char_index = {"IRONCLAD": 2, "SILENT": 4}
        ok = batch_obj.pack_static_into(
            b, model._entity_offset,
            scene_shape,
            (act_spec.action_cap, act_spec.operand_cap),
            char_index, False, views, 10,
        )
        assert ok is True
        # Opening choices and each inactive decision have one independent group.
        assert views[16].tolist() == [0, 1, 2, 3, 4]
        assert views[15][:views[12][-1]].tolist() == np.repeat(np.arange(b), np.diff(views[12])).tolist()
        assert (views[15][views[12][-1]:] == -1).all()
        # Expert routing: dense 0-based group IDs in groups, expert indices in experts[:2]
        groups, experts = views[8], views[9]
        assert int(groups.min()) == 0 and int(groups.max()) == 1
        assert list(experts[:2]) == [2, 4]
        # Gather offsets start with summary token 0 and entity_offset_base == 1
        cu_seq = views[7]
        total_tok = int(cu_seq[2])
        gather = views[5][:total_tok]
        assert int(gather[0]) == 0  # summary token
        assert int(gather[1]) == 1  # first entity row

        # A truncated grouping buffer must cause bucket fallback before any writes.
        for column in (15, 16):
            too_short = [np.full_like(view, -77) for view in views]
            too_short[column] = too_short[column][:-1]
            assert not batch_obj.pack_static_into(
                b, model._entity_offset, scene_shape, (act_spec.action_cap, act_spec.operand_cap),
                char_index, False, too_short, 10,
            )
            assert all((view == -77).all() for view in too_short)

        # Submit opening batch and verify next batch packs cleanly
        run.submit_batch(batch_obj.slots, [0, 0], [-0.5, -0.5], None)
        batch2, completed2, done2 = run.take_batch(2, 65536, 5000, 50)
        assert batch2 is not None and not completed2 and not done2
        ok2 = batch2.pack_static_into(
            b, model._entity_offset,
            scene_shape,
            (act_spec.action_cap, act_spec.operand_cap),
            char_index, False, views, 10,
        )
        assert ok2 is True

        # Missing character expert must raise ValueError without mutating output buffers.
        views[8].fill(-77)
        views[9].fill(-88)
        with pytest.raises(ValueError, match="Unknown character expert"):
            batch2.pack_static_into(
                b, model._entity_offset,
                scene_shape,
                (act_spec.action_cap, act_spec.operand_cap),
                {"IRONCLAD": 2}, False, views, 10,
            )
        assert int(views[8][0]) == -77 and int(views[9][0]) == -88

        # Non-expert path (char_index=None) remains valid.
        plain_views = [
            *views[:8],
            *[t.numpy() for t in (torch.empty(s, dtype=d) for s, d in static_actions_layout(b))],
        ]
        ok_plain = batch2.pack_static_into(
            b, model._entity_offset,
            scene_shape,
            (act_spec.action_cap, act_spec.operand_cap),
            None, False, plain_views, 8,
        )
        assert ok_plain is True

        # Compact gather sub-bucket (views[5].len() < batch * 64) rejects overflow BEFORE packing scene/actions.
        compact_views = [v.copy() for v in views]
        compact_views[5] = np.empty(8, np.int32)
        compact_views[6] = np.empty(8, np.int32)
        compact_views[8] = np.empty(8, np.int32)
        compact_views[3].fill(-77)
        compact_views[10].fill(-88)
        ok_compact = batch2.pack_static_into(
            b, model._entity_offset,
            scene_shape,
            (act_spec.action_cap, act_spec.operand_cap),
            char_index, False, compact_views, 10,
        )
        assert ok_compact is False
        assert int(compact_views[3][0]) == -77 and int(compact_views[10][0]) == -88
    finally:
        run.close()


def test_pack_static_into_secondary_sorts_by_character_and_scene_kind() -> None:
    from autospire.torch_model.scene_encoder import default_scene_bucket
    from autospire.torch_model.static_actions import default_action_bucket

    vocab = InstalledVocabulary.load(load_native_extension(FORK), ROOT, FORK)
    model = recipe_policy(vocab.plan.table_size, ModelConfig(16, 2, "A"), device="cpu")
    run = NativeRollout.new_batched(
        vocab,
        [
            ("Ironclad", "sort-scene-0", 0, "r0", 0, 101, False, False),
            ("Ironclad", "sort-scene-1", 0, "r1", 1, 202, False, False),
            ("Ironclad", "sort-scene-2", 0, "r2", 2, 303, False, False),
            ("Ironclad", "sort-scene-3", 0, "r3", 3, 404, False, False),
        ],
        workers=2, capacity=4, privileged=False, max_steps=10, timeout_ms=5000,
        scene_depth=model.noncombat_map_depth,
    )
    try:
        # Advance all 4 from Neow (scene_kind=3), then advance slots 1 & 3 one extra step into combat (scene_kind=0)
        # while slots 0 & 2 arrive at map (scene_kind=2), producing an unsorted same-character scene_kinds vector.
        b0, _, _ = run.take_batch(4, 4, 65536, 500)
        assert b0 is not None and len(b0) == 4
        s0 = list(b0.slots)
        k0 = list(b0.visible_keys)
        odd_idx = [i for i in range(4) if i % 2 == 1]
        even_idx = [i for i in range(4) if i % 2 == 0]
        run._raw.submit_batch(
            b0.rollout_id,
            [s0[i] for i in odd_idx],
            [k0[i] for i in odd_idx],
            [0, 0],
            None,
            [None, None],
        )
        b_odd, _, _ = run.take_batch(2, 2, 65536, 500)
        assert b_odd is not None and len(b_odd) == 2
        run.submit_batch(b_odd, [0, 0], None, None)
        run._raw.submit_batch(
            b0.rollout_id,
            [s0[i] for i in even_idx],
            [k0[i] for i in even_idx],
            [0, 0],
            None,
            [None, None],
        )
        mixed, _, _ = run.take_batch(4, 4, 65536, 500)
        assert mixed is not None and len(mixed) == 4
        scene_kinds = list(mixed.scene_kinds)
        assert len(set(scene_kinds)) >= 2, f"expected mixed scene kinds, got {scene_kinds}"
        # Ensure the raw order is not already sorted by scene_kind.
        if scene_kinds == sorted(scene_kinds):
            # Step the first half once more to invert if worker completion order happened to align.
            s1 = list(mixed.slots)
            k1 = list(mixed.visible_keys)
            run._raw.submit_batch(mixed.rollout_id, s1[:2], k1[:2], [0, 0], None, [None, None])
            b_half, _, _ = run.take_batch(2, 2, 65536, 500)
            assert b_half is not None
            run.submit_batch(b_half, [0, 0], None, None)
            run._raw.submit_batch(mixed.rollout_id, s1[2:], k1[2:], [0, 0], None, [None, None])
            mixed, _, _ = run.take_batch(4, 4, 65536, 500)
            assert mixed is not None and len(mixed) == 4
            scene_kinds = list(mixed.scene_kinds)

        b = 4
        rows = b * 96
        scene_spec = default_scene_bucket(rows)
        scene_shape = (scene_spec.rows, scene_spec.fold_cap, scene_spec.owner_cap, scene_spec.owner_tags)
        act_spec = default_action_bucket(b)
        views = [
            np.empty(b * 1536, np.int32),
            np.empty(rows + 1, np.int32),
            np.empty(b * 1536, np.float32),
            np.empty(sum(_scene_bucket(rows).lengths), np.int32),
            np.empty(sum(_scene_bucket(rows).sizes), np.float32),
            np.empty(b * 64, np.int32),
            np.empty(b * 64, np.int32),
            np.empty(b + 1, np.int32),
            np.empty(b * 64, np.int32),
            np.empty(6, np.int32),
            *[t.numpy() for t in (torch.empty(s, dtype=d) for s, d in static_actions_layout(b))],
        ]
        ok = mixed.pack_static_into(
            b, model._entity_offset,
            scene_shape,
            (act_spec.action_cap, act_spec.operand_cap),
            {"IRONCLAD": 0}, False, views, 10,
        )
        assert ok is True

        token_counts = list(mixed.token_counts)
        expected_order = sorted(range(4), key=lambda i: (0, scene_kinds[i]))
        cu_seq = views[7]
        assert np.diff(cu_seq[:5]).tolist() == [token_counts[i] + 1 for i in expected_order]

        # Action starts remain in original slot order 0..4, NOT reordered.
        action_starts = views[12]
        assert np.diff(action_starts[:5]).tolist() == list(mixed.action_counts)
        eager = unpack_native_eager_batch(mixed, scene_depth=model.noncombat_map_depth)
        items = [model.prepare_decision(entry.decision, character=entry.character) for entry in eager]
        packed = model.prepare_root_batch(items, mixed.draw_keys).actions
        assert packed is not None
        np.testing.assert_array_equal(views[15][:action_starts[-1]], packed.action_groups)
        assert views[16].tolist() == list(packed.group_starts)

        # Visible map stays in original slot order and points to each slot's packed span.
        packed_spans: dict[int, tuple[int, int]] = {}
        for packed_pos, orig_idx in enumerate(expected_order):
            packed_spans[orig_idx] = (int(cu_seq[packed_pos]), int(cu_seq[packed_pos + 1]))
        expected_visible: list[int] = []
        for orig_idx in range(4):
            st, sp = packed_spans[orig_idx]
            expected_visible.extend(range(st, sp))
        total_tok = int(cu_seq[4])
        assert views[6][:total_tok].tolist() == expected_visible
    finally:
        run.close()


def test_evaluate_checkpoint_rejects_missing_character_expert_override(tmp_path: Path) -> None:
    import asyncio
    import shutil

    from autospire.config import CharacterExpertsConfig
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
