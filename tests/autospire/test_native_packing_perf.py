"""Native Actor inputs must agree with the CPU reference after the rollout closes."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from autospire.config import ModelConfig
from autospire.engine.native import default_extension_path, load_native_extension
from autospire.engine.rollout import NativeRollout
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.representation.recipe_steps import RecipeStep, RecipeTargets
from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy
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
    model = recipe_policy(vocab.plan.table_size, ModelConfig(16, 2, "A | B"), device="cpu")
    run = NativeRollout(
        vocab, [("Ironclad", "batch009-1212-fixed", 0)], workers=1, capacity=1,
        privileged=False, max_steps=10, timeout_ms=5000,
    )
    items = []
    steps: list[RecipeStep] = []
    try:
        root, = run.take(1, 5000)
        current = root.decision()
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
            edges = item.encoding._compiled_edges
            assert edges is not None and any(
                c is not None and not c.flags.writeable and c.flags.c_contiguous
                for c in (edges.fold[0] if edges.fold is not None else None, edges.tag_rows)
            )
            before = current
            before_frame = before.native_frame
            assert before_frame is not None
            run.submit([root], [(0, -0.5)])
            root, = run.take(1, 5000)
            current = root.decision()
            fused = root.take_settled(before_frame, current.entities, model.noncombat_map_depth)
            assert current.native_frame is not None
            proof = current.native_frame.continuity(before.revision, current.revision)
            targets = RecipeTargets(
                tuple(i for i, _ in proof.pairs), current.entities, tuple(j for _, j in proof.pairs),
                proof.removed_rows, _from_native=True,
            )
            steps.append(RecipeStep(
                before, 0, targets, item, after=current, _fused=fused,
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


def test_resident_actor_splits_travel_burst_to_fit_static_map_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    vocab = InstalledVocabulary.load(load_native_extension(FORK), ROOT, FORK)
    model = recipe_policy(vocab.plan.table_size, ModelConfig(16, 2, "A | B"), device="cpu")
    run = NativeRollout(
        vocab, [("Ironclad", "batch009-1212-fixed", 0)], workers=1, capacity=1,
        privileged=False, max_steps=3, timeout_ms=5000,
    )
    try:
        opening, = run.take(1, 5000)
        run.submit([opening], [(0, -0.5)])
        travel, = run.take(1, 5000)
        item = model.prepare_decision(travel.decision())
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

    async def exercise() -> None:
        async with asyncio.timeout(5), RecipeActor(
            model, width=64, concurrency=32, wait_seconds=0, work_limit=65536,
        ) as actor:
            actor.set_producers(32)
            # Exercise the real scheduler and Rust packer without allocating a CUDA graph.
            def prepare(plan):
                columns = np.empty_like(out[0]), np.empty_like(out[1])
                assert model.scene_encoder.prepare_static_into(plan.raw_scene_layouts, rows, columns) is not None
                return list(range(len(plan.sampling.uniforms)))

            graphs = SimpleNamespace(
                prepare=prepare, launch=lambda slots, items, visible: (slots, items),
                finish=lambda flight: [(0, float(-slot), root) for slot, root in zip(*flight, strict=True)],
            )
            monkeypatch.setattr(actor, "graphs", graphs)
            with actor._cond:
                pending = [actor._enqueue_root(str(i), item.decision, (), i, None, (item, 0.0)) for i in range(32)]
            draws = await asyncio.gather(*pending)
            assert [draw.logp for draw in draws] == [-i for i in range(32)]
            assert actor.metrics()["batches"] == 1
            assert actor.metrics()["resident_eager_batches"] == 0

    asyncio.run(exercise())


def test_native_actor_batch_pack_static_into_invariants() -> None:
    from autospire.torch_model.scene_encoder import default_scene_bucket
    from autospire.torch_model.static_actions import default_action_bucket

    vocab = InstalledVocabulary.load(load_native_extension(FORK), ROOT, FORK)
    model = recipe_policy(vocab.plan.table_size, ModelConfig(16, 2, "A | B"), device="cpu")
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
        b = 4
        rows = b * 96
        scene_spec = default_scene_bucket(rows)
        act_spec = default_action_bucket(b)
        # Layout: 7 entity/scene/gather/visible + 3 backbone (cu_seq, groups, experts) + 4 actions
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
            *[t.numpy() for t in (torch.empty(s, dtype=d) for s, d in static_actions_layout(b))],  # 10..13
        ]
        char_index = {"IRONCLAD": 2, "SILENT": 4}
        ok = batch_obj.pack_static_into(
            b, model._entity_offset,
            (
                scene_spec.rows, scene_spec.fold_cap, scene_spec.owner_cap,
                scene_spec.owner_tags, scene_spec.cold_group_cap, scene_spec.cold_member_cap,
            ),
            (act_spec.action_cap, act_spec.operand_cap),
            char_index, False, views, 10,
        )
        assert ok is True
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

        # Submit opening batch and verify next batch packs cleanly
        run.submit_batch(batch_obj.slots, [0, 0], [-0.5, -0.5], None)
        batch2, completed2, done2 = run.take_batch(2, 65536, 5000, 50)
        assert batch2 is not None and not completed2 and not done2
        ok2 = batch2.pack_static_into(
            b, model._entity_offset,
            (
                scene_spec.rows, scene_spec.fold_cap, scene_spec.owner_cap,
                scene_spec.owner_tags, scene_spec.cold_group_cap, scene_spec.cold_member_cap,
            ),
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
                (
                    scene_spec.rows, scene_spec.fold_cap, scene_spec.owner_cap,
                    scene_spec.owner_tags, scene_spec.cold_group_cap, scene_spec.cold_member_cap,
                ),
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
            (
                scene_spec.rows, scene_spec.fold_cap, scene_spec.owner_cap,
                scene_spec.owner_tags, scene_spec.cold_group_cap, scene_spec.cold_member_cap,
            ),
            (act_spec.action_cap, act_spec.operand_cap),
            None, False, plain_views, 8,
        )
        assert ok_plain is True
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
        16, 2, "A | B",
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
