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
        ("entities", "actions", "terms", "history"), decisions,
    )
    assert result["shapes"]["history"]["max"] == decisions - 1
    assert result["phases"]["tail"]["queue_wait_ms"] == {"count": 0}
    measured, missing = result["replay"]
    complete_pairs = result["replay_sampling"]["roots_retained"] // 2
    assert measured["sample_ms"]["count"] == max(2, complete_pairs)
    assert measured["distinct_measured_roots"] == 2 * complete_pairs
    assert measured["roots_per_second"] > 0
    assert missing["status"] == "insufficient_roots" and "roots_per_second" not in missing
    assert result["actors"]["host_prepare_service_ms"] > 0
    assert result["actors"]["native_take_ms"] > 0
    assert result["native_pool"]["peak_frame_bytes"] > 0


def test_probe_replays_real_sampler_with_synthetic_history_and_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from autospire.bench.frozen import ProbeActor
    from autospire.recipes import RecipeAction
    from autospire.torch_model.recipe_runtime import sampling_policy
    from tests.autospire.conftest import native_decision, native_step

    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")
    model = sampling_policy(8, ModelConfig(16, 2, "A | B"))
    before = native_decision(
        "first", [[1], [2]],
        actions=(RecipeAction("leave_room", 0, ()),),
    )
    after = native_decision(
        "next", [[1], [2]],
        actions=(
            RecipeAction("select_one", 0, ()),
            RecipeAction("finish_selection", 1, ()),
        ),
        previous=before,
        pairs=((0, 0), (1, 1)),
    )
    step = native_step(before, after, 0)

    async def exercise() -> None:
        async with ProbeActor(model, width=1, wait_seconds=0, work_limit=128) as actor:
            actor.begin(4096, 12)
            assert actor.capacity == 256
            actor.exhaust(0)
            await actor("a", after, (step,), 1)
            phases = actor.phases(0, 1)
            assert phases["steady"]["status"] == "no_window"
            assert phases["steady"]["decisions_per_second"] is None
            assert phases["tail"]["batch_widths"] == {"1": 1}
            assert phases["tail"]["decisions_per_second"] == 1
            assert phases["tail"]["queue_wait_ms"]["count"] == 1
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
            assert actor.seen == 1
            assert actor.metrics()["batches"] == 1

    asyncio.run(exercise())


def test_probe_separates_dispatch_and_decision_at_exhaustion(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from autospire.bench.frozen import ProbeActor
    from autospire.torch_model.recipe_runtime import RecipeActor, sampling_policy

    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")
    model = sampling_policy(8, ModelConfig(16, 2, "A | B"))

    async def exercise() -> None:
        async with ProbeActor(model, width=2, wait_seconds=0, work_limit=128) as actor:
            actor.begin(8, 1)

            async def choose(self: RecipeActor, index: int) -> int:
                if index == 3:
                    actor.exhaust(5)
                return index

            monkeypatch.setattr(RecipeActor, "__call__", choose)
            monkeypatch.setattr("autospire.bench.frozen.perf_counter", lambda: 2)
            for i in (1, 2, 3, 4):
                await actor(i)
            phases = actor.phases(1, 9)
            assert phases["warmup"]["seconds"] == 1
            assert phases["warmup"]["decisions"] == 1
            assert phases["steady"]["seconds"] == 3
            assert phases["steady"]["decisions_per_second"] == pytest.approx(1 / 3)
            assert phases["tail"]["seconds"] == 4
            assert phases["tail"]["decisions_per_second"] == 0.5

    asyncio.run(exercise())
