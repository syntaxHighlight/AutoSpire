"""Resource accounting and real root replay, independent of cloud credentials."""


import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from autospire.bench_frozen import distribution, entity_bytes
from autospire.config import ModelConfig
from autospire.engine.rust_session import _library_filename
from autospire.recipes import RecipeRows
from autospire.representation.packing import prepare_recipe_batch

pytestmark = pytest.mark.slow


def test_borrowed_columns_are_not_charged_as_copies() -> None:
    rows = RecipeRows(1, np.array([0, 2], dtype=np.uint32), np.array([0, 1], dtype=np.uint32), None)
    assert entity_bytes(prepare_recipe_batch([rows]), [rows]) == (16, 0)
    packed = prepare_recipe_batch([rows, rows])
    size, allocated = entity_bytes(packed, [rows])
    assert allocated == size == 28
    assert distribution([]) == {"count": 0}


def test_frozen_replay_preserves_decisions_and_distinguishes_missing_width(tmp_path: Path) -> None:
    if not (Path("vendor/spire-sim/target/campaign/release") / _library_filename()).exists():
        pytest.skip("requires compiled Rust simulator")
    # Exercise the actual CLI without installing its native batch library in the test runner.
    model = tmp_path / "model.json"
    model.write_text(json.dumps(ModelConfig(16, 2, 2, 1, "A | B").to_json()))
    output = tmp_path / "frozen"
    subprocess.run(
        [
            sys.executable, "-m", "autospire.benchmark", "frozen", str(output),
            "--model", str(model), "--seed", "120301", "--games", "1", "--concurrency", "1",
            "--batch", "1", "--widths", "2", "4096", "--repeats", "2",
        ],
        env=dict(os.environ, AUTOSPIRE_DEVICE="cpu", OMP_NUM_THREADS="1"),
        check=True,
    )
    result = json.loads((output / "benchmark.json").read_text())
    assert result["episodes"][0]["stop"] == "terminal"
    assert result["decisions"] == len(result["workload"]) == result["episodes"][0]["counts"]["substantive"]
    measured, missing = result["replay"]
    complete_pairs = result["replay_sampling"]["roots_retained"] // 2
    assert measured["sample_ms"]["count"] == max(2, complete_pairs)
    assert measured["distinct_measured_roots"] == 2 * complete_pairs
    assert measured["roots_per_second"] > 0
    assert missing["status"] == "insufficient_roots" and "roots_per_second" not in missing
    assert result["native_and_host_totals"]["native_recipe_encode_ms"] > 0


def test_probe_replays_real_sampler_with_synthetic_history_and_prefix(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    from struct import pack

    from autospire import public_decision_pb as wire
    from autospire.bench_frozen import ProbeActor
    from autospire.engine.session import RecipeChoicePrefix
    from autospire.recipes import DecisionRecipes
    from autospire.representation.recipe_steps import RecipeStep, RecipeTargets
    from autospire.torch_model.recipe_runtime import recipe_policy

    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"))
    rows = wire.RecipeRows(row_count=2, offsets_u32=pack("<III", 0, 1, 2), indices_u32=pack("<II", 1, 2))
    initial = wire.DecisionRecipes(
        vocabulary_id="test", revision="first", entities=rows,
        routes=wire.RecipeRouteDomain(actions=[wire.RecipeActionRoute(operation="leave", command_ordinal=0)]),
    )
    choice = wire.DecisionRecipes(
        vocabulary_id="test", revision="next", entities=rows,
        routes=wire.RecipeRouteDomain(choice=wire.RecipeChoiceRoute(rows=[0, 1], minimum=1, maximum=1, ordered=True)),
    )
    before = DecisionRecipes.from_wire(initial, revision="first", table_size=8)
    after = DecisionRecipes.from_wire(choice, revision="next", table_size=8)
    step = RecipeStep(before, 0, None, RecipeTargets((0, 1), after.entities, (0, 1)), after=after)

    async def publish(route: int, picks: tuple[int, ...], target: int | None) -> RecipeChoicePrefix:
        return RecipeChoicePrefix((), (0, 1)) if target is None else RecipeChoicePrefix((target,), ("submit",))

    async def exercise() -> None:
        async with ProbeActor(model, width=1, wait_seconds=0, work_limit=128) as actor:
            actor.begin(4096, 12)
            assert actor.capacity == 256
            actor.exhaust(0)
            await actor("a", after, (step,), 1, publish)
            phases = actor.phases(0, 1)
            assert phases["steady"]["status"] == "no_window"
            assert phases["steady"]["decisions_per_second"] is None
            assert phases["tail"]["batch_widths"] == {"1": 2}
            assert phases["tail"]["decisions_per_second"] == 1
            assert phases["tail"]["queue_wait_ms"]["count"] == 2
            assert actor.prefix_seen == 1  # forced submit bypasses sampling
            unused = asyncio.get_running_loop().create_future()
            assert actor.replay(8, 1, unused, prefix=True)["status"] == "insufficient_prefixes"
            # Expand only this synthetic fixture to check each device batch shape.
            actor.samples *= 256
            actor.prefixes *= 256
            for width in (8, 16, 32, 64, 128, 256):
                root = await actor.run(lambda w=width: actor.replay(w, 1, unused))
                prefix = await actor.run(lambda w=width: actor.replay(w, 1, unused, prefix=True))
                assert root["history_widths"]["min"] == width
                assert set(root["stages"]) == {"root", "root_sample", "root_readback", "history"}
                assert set(prefix["stages"]) == {"prefix_sample_with_probability_readback"}
                assert root["roots_per_second"] > 0 and prefix["prefixes_per_second"] > 0
                assert prefix["stages"]["prefix_sample_with_probability_readback"]["host_ms"]["count"] == 256 // width
                assert root["distinct_measured_roots"] == prefix["distinct_measured_prefixes"] == 256
                assert root["cuda_stream_ms"] == {"count": 0}
            assert actor.seen == actor.prefix_seen == 1
            assert actor.metrics()["batches"] == 2

    asyncio.run(exercise())


def test_probe_separates_dispatch_and_decision_at_exhaustion(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from autospire.bench_frozen import ProbeActor
    from autospire.torch_model.recipe_runtime import RecipeActor, recipe_policy

    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")
    model = recipe_policy(8, ModelConfig(16, 2, 2, 1, "A | B"))

    async def exercise() -> None:
        async with ProbeActor(model, width=2, wait_seconds=0, work_limit=128) as actor:
            actor.begin(8, 1)

            async def choose(self: RecipeActor, index: int) -> int:
                if index == 3:
                    actor.exhaust(5)
                return index

            monkeypatch.setattr(RecipeActor, "__call__", choose)
            monkeypatch.setattr("autospire.bench_frozen.perf_counter", lambda: 2)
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
