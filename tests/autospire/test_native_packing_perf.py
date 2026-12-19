"""Native Actor inputs must agree with the CPU reference after the rollout closes."""

import asyncio
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from autospire.config import ModelConfig
from autospire.engine.native_rollout import NativeRollout
from autospire.engine.rust_session import _library_filename, _load_rust_library
from autospire.engine.session import EngineOptions
from autospire.engine.training_vocabulary import InstalledVocabulary
from autospire.representation.packing import pack_settled_steps
from autospire.representation.recipe_steps import OperandRoutes
from autospire.representation.symbols import CATEGORIES, OPERATIONS, ROLES, validate_symbols
from autospire.rollouts import recipe_collection
from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy
from autospire.torch_model.scene_encoder import _scene_bucket, pad_scene
from autospire.torch_model.static_actions import prepare_actions, prepare_actions_direct, static_actions_layout
from autospire.torch_model.static_history import prepare_static_history, prepare_static_history_direct, static_history_layout

ROOT = Path(__file__).resolve().parents[2]
FORK = ROOT / "vendor" / "spire-sim"
LIBRARY = FORK / "target" / "campaign" / "release" / _library_filename()
pytestmark = pytest.mark.skipif(not LIBRARY.is_file(), reason="compiled libspire_native not present")


def _out(layout: tuple[tuple[int, torch.dtype], ...]) -> tuple[np.ndarray, ...]:
    return tuple(torch.empty(size, dtype=dtype, device="cpu").numpy() for size, dtype in layout)


def test_native_actor_columns_match_eager_for_travel_and_combat() -> None:
    vocab = InstalledVocabulary.load(_load_rust_library(str(LIBRARY)), ROOT, FORK)
    model = recipe_policy(vocab.plan.table_size, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
    run = NativeRollout(
        vocab, [("Ironclad", "batch009-1212-fixed", 0)], workers=1, capacity=1,
        privileged=False, max_steps=10, timeout_ms=5000,
    )
    items = []
    try:
        root, = run.take(1, 5000)
        ledger = recipe_collection._Ledger(root.decision(), native_opening=root.successor())
        for i in range(3):
            layout = ledger.steps[-1].after_scene if i else None
            item = model.prepare_decision(ledger.current, layout=layout)
            items.append(item)
            graph, routes = item.encoding._native_graph, item.actions._native
            assert graph is not None and routes is not None
            # Both opening and settled scenes already own the root columns.
            # Reusing either layout must not allocate another native CSR.
            live = run.stats()["live_frame_bytes"]
            again = model.prepare_decision(ledger.current, layout=item.scene)
            assert run.stats()["live_frame_bytes"] == live
            assert again.actions is item.actions
            assert again.entities.indices is item.entities.indices
            assert again.entities.offsets is item.entities.offsets
            assert again.entities.coefficients is item.entities.coefficients
            assert graph[1].dtype == routes.dtype == np.int32
            assert all(not col.flags.writeable and col.flags.c_contiguous for col in (*graph[1:], routes))
            assert np.shares_memory(item.actions.operations, routes)
            edges = item.encoding._compiled_edges
            assert edges is not None and any(
                c is not None and np.shares_memory(c, graph[1])
                for c in (edges.fold[0] if edges.fold is not None else None, edges.map_src, edges.tag_rows)
            )
            run.submit([root], [(0, -0.5)])
            root, = run.take(1, 5000)
            receipt = root.successor()
            assert receipt._direct is not None
            _, after, proof = receipt._direct
            ledger.commit(after, receipt, proof, (0, -0.5, item), root.position)
    finally:
        run.close()

    assert len(items[1].actions.position.values) and len(items[2].actions.preview.values)
    assert items[2].encoding.input_rows is not None
    reference = [model.prepare_decision(replace(item.decision, native_frame=None)) for item in items]
    for item, other in zip(items, reference, strict=True):
        assert item.entities.row_counts == other.entities.row_counts
        for field in ("indices", "offsets", "coefficients"):
            actual, target = getattr(item.entities, field), getattr(other.entities, field)
            assert not actual.flags.writeable
            np.testing.assert_array_equal(actual, target, strict=True)
    expected = model.prepare_root_batch(reference, [11, 12, 13], None)
    resident = model.prepare_root_batch(items, [11, 12, 13], None, resident=True)
    batch = 4
    rows = batch * 96
    shape = _scene_bucket(rows)
    out = np.empty(sum(shape.lengths), np.int32), np.empty(sum(shape.sizes), np.float32)
    layouts = [item.encoding for item in items]
    with patch("autospire.torch_model.scene_encoder._compile_scene_edges", side_effect=AssertionError):
        for layout in layouts:
            model.scene_encoder.precompile(layout)
        scene = model.scene_encoder.prepare_static_into(layouts, rows, out)
    padded = pad_scene(expected.scene, rows)
    assert scene is not None and padded is not None
    assert scene.weights is not None and padded.weights is not None
    np.testing.assert_array_equal(scene.indices, padded.indices, strict=True)
    np.testing.assert_allclose(scene.weights, padded.weights, atol=1e-7)
    assert model.scene_encoder.prepare_static_into(layouts, resident.scene.starts[-1], out) is None
    actions = prepare_actions_direct(
        items, resident.scene.starts, resident.plan.output_spans, model._entity_offset,
        resident.sampling.uniforms, resident.sampling.width, batch, out=_out(static_actions_layout(batch)),
    )
    expected_actions = prepare_actions(expected, batch)
    assert actions is not None and expected_actions is not None
    for actual, target in zip(actions, expected_actions, strict=True):
        np.testing.assert_array_equal(actual, target, strict=True)

    settled = pack_settled_steps(
        ledger.steps, operation_ids=validate_symbols(OPERATIONS), role_ids=validate_symbols(ROLES),
        category_ids=validate_symbols(CATEGORIES),
    )
    active, lengths = [0, 2, 3], [1, 1, 1]
    history = prepare_static_history_direct((active, lengths, ledger.steps), batch, out=_out(static_history_layout(batch)))
    expected_history = prepare_static_history((active, lengths, settled), batch)
    assert history is not None and expected_history is not None
    for actual, target in zip(history, expected_history, strict=True):
        if target.dtype == np.float32:
            np.testing.assert_allclose(actual, target, atol=1e-6)
        else:
            np.testing.assert_array_equal(actual, target, strict=True)

    # Standalone routes may still contain signed 64-bit literals. Never wrap them into the graph.
    too_large = replace(reference[0].actions, scalar=OperandRoutes((0,), (0,), (2**31,)))
    assert prepare_actions_direct(
        [replace(reference[0], actions=too_large)], (0, 10), ((0, 10),), 1,
        np.array([0.5], np.float32), 3, batch, out=_out(static_actions_layout(batch)),
    ) is None


def test_native_actor_validates_samples_only_in_debug_and_checks_external_policies() -> None:
    async def invalid(*args, **kwargs):
        return 0, float("nan")

    async def exercise() -> None:
        async with recipe_collection.RecipeCollector(EngineOptions(repository=ROOT, fork=FORK), 1) as collector:
            catalog = await collector.load_catalog()
            vocab = recipe_collection.recipe_vocabulary(catalog)
            model = recipe_policy(catalog.plan.table_size, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
            async with RecipeActor(model, width=1, wait_seconds=0, work_limit=1024) as actor:
                for i, (choose, debug) in enumerate(((actor, False), (actor, True), (invalid, False))):
                    with patch.object(recipe_collection, "_validate_sample", wraps=recipe_collection._validate_sample) as check:
                        result = await collector._capture_recipe(
                            vocabulary=vocab, seed=f"native-pack-{i}", run_id=str(i), policy_id="cpu",
                            choose=choose, finish=actor.finish, seed_for=lambda _: 11, budget=1,
                            plan=None, debug_validation=debug,
                        )
                    assert check.call_count == int(debug or choose is invalid)
                    if choose is invalid:
                        assert result.row["stop"] == "policy_failure"
                        assert result.row["failure"] == "Invalid behavior log probability"
                    else:
                        assert result.row["stop"] == "budget"

    asyncio.run(exercise())


def test_resident_actor_splits_travel_burst_to_fit_static_map_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    vocab = InstalledVocabulary.load(_load_rust_library(str(LIBRARY)), ROOT, FORK)
    model = recipe_policy(vocab.plan.table_size, ModelConfig(16, 2, 2, 1, "A | B"), device="cpu")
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
    assert model.scene_encoder.prepare_static_into([item.encoding] * 32, rows, out) is None
    dense = _scene_bucket(128 * 96)
    dense_out = np.empty(sum(dense.lengths), np.int32), np.empty(sum(dense.sizes), np.float32)
    assert model.scene_encoder.prepare_static_into([item.encoding] * 32, 128 * 96, dense_out) is not None

    async def exercise() -> None:
        async with asyncio.timeout(5), RecipeActor(
            model, width=64, concurrency=32, wait_seconds=0, work_limit=65536,
        ) as actor:
            actor.set_producers(32)
            # Exercise the real scheduler and Rust packer without allocating a CUDA graph.
            def prepare(plan, slots):
                columns = np.empty_like(out[0]), np.empty_like(out[1])
                assert model.scene_encoder.prepare_static_into(plan.raw_scene_layouts, rows, columns) is not None
                return slots

            graphs = SimpleNamespace(
                prepare=prepare, launch=lambda slots, items, visible: (slots, items),
                finish=lambda flight: [(0, float(-slot), root) for slot, root in zip(*flight, strict=True)],
            )
            monkeypatch.setattr(actor, "graphs", graphs)
            with actor._cond:
                pending = [actor._enqueue_root(str(i), item.decision, (), i, None, (item, 0.0)) for i in range(32)]
            draws = await asyncio.gather(*pending)
            assert [draw.logp for draw in draws] == [-i for i in range(32)]
            assert actor.metrics()["batches"] == 2
            assert actor.metrics()["resident_eager_batches"] == 0

    asyncio.run(exercise())
