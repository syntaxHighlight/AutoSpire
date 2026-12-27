"""Resource accounting and real root replay, independent of cloud credentials."""


import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from autospire.bench.frozen import distribution, entity_bytes
from autospire.config import ModelConfig
from autospire.engine.native import default_extension_path
from autospire.recipes import RecipeRows
from autospire.representation.packing import prepare_recipe_batch


def test_borrowed_columns_are_not_charged_as_copies() -> None:
    rows = RecipeRows(1, np.array([0, 2], dtype=np.uint32), np.array([0, 1], dtype=np.uint32), None)
    assert entity_bytes(prepare_recipe_batch([rows]), [rows]) == (16, 0)
    packed = prepare_recipe_batch([rows, rows])
    size, allocated = entity_bytes(packed, [rows])
    assert allocated == size == 28
    assert distribution([]) == {"count": 0}


def test_native_probe_keeps_only_selected_roots_but_counts_every_decision() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    from autospire.bench.frozen import ProbeActor

    actor = object.__new__(ProbeActor)
    actor.begin(capacity=2, seed=12)
    actor.random = Mock()
    actor.random.randrange.side_effect = [2, 0, 4]
    first = SimpleNamespace(workload_shapes=[(4, 2, 10)] * 2, to_eager_inputs=Mock(return_value=["a", "b"]))
    second = SimpleNamespace(workload_shapes=[(3, 5, 12)] * 2, to_eager_inputs=Mock(return_value=["c", "d"]))
    ignored = SimpleNamespace(workload_shapes=[(1, 2, 3)], to_eager_inputs=Mock())
    for batch in (first, second, ignored):
        actor._record_native_samples(batch)
    assert actor.seen == len(actor.shapes) == 5
    assert actor._native_samples == ["d", "b"] and not actor.samples
    first.to_eager_inputs.assert_called_once()
    second.to_eager_inputs.assert_called_once()
    ignored.to_eager_inputs.assert_not_called()


@pytest.mark.slow
def test_frozen_replay_preserves_decisions_and_distinguishes_missing_width(tmp_path: Path) -> None:
    if not default_extension_path().exists():
        pytest.skip("requires compiled Rust simulator")
    # Exercise the actual CLI without installing its native batch library in the test runner.
    model = tmp_path / "model.json"
    model.write_text(json.dumps(ModelConfig(16, 2, "A | B").to_json()))
    output = tmp_path / "frozen"
    subprocess.run(
        [
            sys.executable, "-m", "autospire.bench", "frozen", str(output),
            "--model", str(model), "--seed", "120301", "--games", "1", "--concurrency", "1",
            "--batch", "1", "--widths", "2", "4096", "--repeats", "2",
        ],
        env=dict(os.environ, AUTOSPIRE_DEVICE="cpu", OMP_NUM_THREADS="1"),
        check=True,
    )
    result = json.loads((output / "benchmark.json").read_text())
    assert result["episodes"][0]["stop"] == "terminal"
    decisions = result["decisions"]
    assert decisions == result["episodes"][0]["counts"]["substantive"] == result["replay_sampling"]["roots_seen"]
    assert decisions == result["actors"]["requests"] == result["phases"]["tail"]["requests"]
    assert {k: d["count"] for k, d in result["shapes"].items()} == dict.fromkeys(
        ("entities", "actions", "terms", "decision_index"), decisions,
    )
    assert "history" not in result["shapes"]
    assert result["shapes"]["decision_index"]["max"] == decisions - 1
    assert result["phases"]["tail"]["queue_wait_ms"] == {"count": 0}
    measured, missing = result["replay"]
    complete_pairs = result["replay_sampling"]["roots_retained"] // 2
    assert measured["sample_ms"]["count"] == max(2, complete_pairs)
    assert measured["distinct_measured_roots"] == 2 * complete_pairs
    assert measured["roots_per_second"] > 0
    assert "history_widths" not in measured
    assert "settled_pack_ms" not in measured
    assert measured["root_pack_ms"]["count"] == measured["sample_ms"]["count"]
    assert measured["root_entity_payload_bytes"]["min"] > 0
    assert measured["root_entity_new_storage_bytes"]["min"] > 0
    assert missing["status"] == "insufficient_roots" and "roots_per_second" not in missing
    assert result["actors"]["host_prepare_service_ms"] > 0
    assert result["actors"]["native_take_ms"] > 0
    assert result["native_pool"]["peak_frame_bytes"] > 0


def test_probe_replays_real_sampler_via_native_drive_without_scheduler_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from autospire.bench.frozen import ProbeActor
    from autospire.recipes import RecipeAction
    from autospire.torch_model.recipe_runtime import sampling_policy
    from autospire.torch_model.sampling_policy import draw_key
    from tests.autospire.conftest import native_decision

    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")
    model = sampling_policy(8, ModelConfig(16, 2, "A | B"))
    after = native_decision(
        "next", [[1], [2]],
        actions=(
            RecipeAction("select_one", 0, ()),
            RecipeAction("finish_selection", 1, ()),
        ),
    )
    frame = after.native_frame
    assert frame is not None
    raw = frame._raw
    depth = model.noncombat_map_depth
    raw_item = (0, "a", None, 0, draw_key(1), 7, False, raw, raw.scene(depth), None, None)

    class _StubBatch:
        def __init__(self, slots: list[int], shapes: list[tuple[int, int, int]], items: list[tuple[object, ...]]) -> None:
            self.slots = slots
            self.workload_shapes = shapes
            self._items = items

        def __len__(self) -> int:
            return len(self.slots)

        def to_eager_inputs(self) -> list[tuple[object, ...]]:
            return self._items

    pulls = iter([
        _StubBatch([0], [(2, 2, 2)], [raw_item]),
        None,
    ])
    submitted: list[tuple[list[int], list[int], list[float] | None]] = []

    class _StubEngine:
        def take_batch(self, *_args: object) -> tuple[object | None, list[object], bool]:
            batch = next(pulls)
            return batch, [], batch is None

        def submit_batch(
            self, slots: list[int], ordinals: list[int], logps: list[float] | None, _errors: object = None,
        ) -> None:
            submitted.append((slots, ordinals, logps))

    async def exercise() -> None:
        async with ProbeActor(model, width=1, wait_seconds=0, work_limit=128) as actor:
            assert actor._scheduler_thread is None
            assert actor._ready is None
            actor.begin(4096, 12)
            assert actor.capacity == 256
            actor.exhaust(0)
            actor.drive_native_rollout(_StubEngine(), on_ended=lambda _: None, scene_depth=depth)
            assert actor._scheduler_thread is None
            assert len(submitted) == 1
            await actor.run(actor.prepare_replay)
            phases = actor.phases(0, 1)
            assert phases["steady"]["status"] == "no_window"
            assert phases["steady"]["decisions_per_second"] is None
            assert phases["tail"]["batch_widths"] == {"1": 1}
            assert phases["tail"]["decisions_per_second"] == 1
            assert phases["tail"]["queue_wait_ms"] == {"count": 0}
            assert actor.replay(8, 1)["status"] == "insufficient_roots"
            # Expand only this synthetic fixture to check each device batch shape.
            actor.samples *= 256
            for width in (8, 16, 32, 64, 128, 256):
                root = await actor.run(lambda w=width: actor.replay(w, 1))
                assert set(root["stages"]) == {"root", "root_sample", "root_readback"}
                assert root["roots_per_second"] > 0
                assert root["stages"]["root_sample"]["host_ms"]["count"] == 256 // width
                assert root["distinct_measured_roots"] == 256
                assert root["cuda_stream_ms"] == {"count": 0}
                assert "history_widths" not in root
                assert root["root_pack_ms"]["count"] == 256 // width
                assert root["root_entity_payload_bytes"]["min"] > 0
                assert root["root_entity_new_storage_bytes"]["min"] > 0
            assert actor.seen == 1
            assert actor.metrics()["batches"] == 1
            assert actor._scheduler_thread is None

    asyncio.run(exercise())


def test_probe_separates_dispatch_and_decision_at_exhaustion(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from autospire.bench.frozen import ProbeActor
    from autospire.recipes import RecipeAction
    from autospire.torch_model.recipe_runtime import sampling_policy
    from autospire.torch_model.sampling_policy import draw_key
    from tests.autospire.conftest import native_decision

    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")
    model = sampling_policy(8, ModelConfig(16, 2, "A | B"))
    decision = native_decision(
        "probe", [[1]], actions=(RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ())),
    )
    frame = decision.native_frame
    assert frame is not None
    raw = frame._raw
    depth = model.noncombat_map_depth

    class _StubBatch:
        def __init__(self, idx: int) -> None:
            self.slots = [idx]
            self.workload_shapes = [(1, 2, 1)]
            self._idx = idx

        def __len__(self) -> int:
            return len(self.slots)

        def to_eager_inputs(self) -> list[tuple[object, ...]]:
            idx = self._idx
            return [(idx, f"run-{idx}", None, 0, draw_key(idx), idx, False, raw, raw.scene(depth), None, None)]

    pulls = iter([*(_StubBatch(i) for i in (1, 2, 3, 4)), None])

    async def exercise() -> None:
        async with ProbeActor(model, width=2, wait_seconds=0, work_limit=128) as actor:
            actor.begin(8, 1)

            class _StubEngine:
                def take_batch(self, *_args: object) -> tuple[object | None, list[object], bool]:
                    batch = next(pulls)
                    return batch, [], batch is None

                def submit_batch(
                    self, slots: list[int], _ordinals: list[int], _logps: list[float] | None, _errors: object = None,
                ) -> None:
                    if slots == [3]:
                        actor.exhaust(5)

            monkeypatch.setattr("autospire.bench.frozen.perf_counter", lambda: 2)
            actor.drive_native_rollout(_StubEngine(), on_ended=lambda _: None, scene_depth=depth)
            phases = actor.phases(1, 9)
            assert phases["warmup"]["seconds"] == 1
            assert phases["warmup"]["decisions"] == 1
            assert phases["steady"]["seconds"] == 3
            assert phases["steady"]["decisions_per_second"] == pytest.approx(1 / 3)
            assert phases["tail"]["seconds"] == 4
            assert phases["tail"]["decisions_per_second"] == 0.5
            assert actor._scheduler_thread is None

    asyncio.run(exercise())


def test_frozen_replay_consumes_final_native_draw_key_without_rederiving(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    from types import SimpleNamespace

    import torch

    from autospire.bench.frozen import ProbeActor
    from autospire.recipes import RecipeAction
    from autospire.torch_model.recipe_runtime import RecipeActor, sampling_policy
    from autospire.torch_model.sampling_policy import draw_key, uniform_from_key
    from tests.autospire.conftest import native_decision

    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")
    final_key = draw_key(0)
    # Prove that re-deriving final_key flips the draw across the 0.5 equal-probability boundary.
    assert uniform_from_key(final_key) < 0.5 < uniform_from_key(draw_key(final_key))

    torch.manual_seed(0)
    model = sampling_policy(8, ModelConfig(16, 2, "A | B"))
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()

    decision = native_decision(
        "equal-two-actions",
        [[1], [2]],
        actions=(
            RecipeAction("select_one", 0, ()),
            RecipeAction("finish_selection", 1, ()),
        ),
    )
    frame = decision.native_frame
    assert frame is not None
    raw = frame._raw
    depth = model.noncombat_map_depth
    raw_item = (0, "run-1", None, 0, final_key, 11, False, raw, raw.scene(depth), None, None)
    native_batch = SimpleNamespace(workload_shapes=[(2, 2, 2)], to_eager_inputs=lambda: [raw_item])

    async def exercise() -> None:
        async with ProbeActor(model, width=1, wait_seconds=0, work_limit=128) as actor:
            actor.begin(8, 1)
            online_ordinals, online_logps = await actor.run(
                lambda: actor._sample_native_eager(native_batch, depth, read_logps=True),
            )
            assert online_logps is not None
            assert online_ordinals == [0]
            assert online_logps[0] == pytest.approx(float(np.log(0.5)), abs=1e-6)

            actor._record_native_samples(native_batch)
            await actor.run(actor.prepare_replay)

            captured_draws = []
            orig_sample = RecipeActor._sample

            def spy_sample(self, batch, prepared, *, mark=None):
                draws = orig_sample(self, batch, prepared, mark=mark)
                captured_draws.append(draws)
                return draws

            monkeypatch.setattr(RecipeActor, "_sample", spy_sample)
            report = await actor.run(lambda: actor.replay(width=1, repeats=1))
            assert report["status"] == "measured"
            assert report["root_entity_payload_bytes"]["min"] > 0
            assert "history_widths" not in report
            assert len(captured_draws) == 2  # 1 warmup + 1 measured
            for draws in captured_draws:
                assert len(draws) == 1
                assert draws[0].ordinal == online_ordinals[0]
                assert draws[0].logp == pytest.approx(online_logps[0], abs=1e-6)
            assert actor._scheduler_thread is None

    asyncio.run(exercise())


def test_unpack_native_eager_item_validates_tuple_length_and_owns_borrowed_frame() -> None:
    from autospire.recipes import RecipeAction, RecipeError
    from autospire.representation.scene_layout import unpack_native_eager_item
    from autospire.torch_model.sampling_policy import draw_key
    from tests.autospire.conftest import native_decision

    decision = native_decision(
        "unpack-check", [[1]], actions=(RecipeAction("end_turn", 0, ()), RecipeAction("leave_room", 1, ())),
    )
    frame = decision.native_frame
    assert frame is not None
    raw = frame._raw
    raw_item = (3, "run-xyz", "Ironclad", 42, draw_key(9), 17, True, raw, raw.scene(2), None, 0)
    unpacked = unpack_native_eager_item(raw_item, scene_depth=2)
    assert unpacked.slot == 3
    assert unpacked.run_id == "run-xyz"
    assert unpacked.character == "Ironclad"
    assert unpacked.policy_seed == 42
    assert unpacked.draw_key == draw_key(9)
    assert unpacked.visible_key == 17
    assert unpacked.reset_flag is True
    assert unpacked.decision.revision == "native:3:17"
    assert unpacked.layout.noncombat_map_depth == 2
    assert unpacked.prev_action_ordinal == 0

    with pytest.raises(RecipeError, match="11-tuple"):
        unpack_native_eager_item(raw_item[:-1], scene_depth=2)
