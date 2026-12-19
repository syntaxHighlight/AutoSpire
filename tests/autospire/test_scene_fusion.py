from dataclasses import replace

import pytest

from autospire.training.batching import RecipeDecisionWork, RecipeTrainingMemory

pytestmark = pytest.mark.slow


def test_memory_calibrator_adapts_weights_and_brakes_on_alloc_retries() -> None:
    m = RecipeTrainingMemory(1 << 20, 1 << 20, 256, 8, 8, 672, 2, 4, 2, False, triton_attention=True)
    cal = m.make_calibrator()
    s = RecipeDecisionWork(10, 10, 500, 0, successor_rows=600, root_score_bytes=10 * 32 * m.width)
    before = m.plan_scenes([s] * 100, resident_bytes=0, budget_bytes=1 << 60)
    assert before is not None and len(before) == 1
    prior_ws = before[0].peak_bytes - (m.active_bytes + 2 * m.gradient_bytes)

    # Simulate true CUDA allocations running at 65% of the analytical prior.
    features = (50_000.0, 60_000.0, 0.0, 100 * s.root_score_bytes, 0.0, 0.0, 0.0)
    for _ in range(8):
        cal.observe("actor", features, base_bytes=0, peak_bytes=int(prior_ws * 0.65))
    calibrated = replace(m, calibrator=cal)
    after = calibrated.plan_scenes([s] * 100, resident_bytes=0, budget_bytes=1 << 60)
    assert after is not None and after[0].peak_bytes < before[0].peak_bytes
    assert after[0].peak_bytes >= int(prior_ws * 0.65)

    # Allocator retry pressure immediately brakes safety margins across all stages.
    margin_before = cal.actor.margin
    cal.observe("actor", features, base_bytes=0, peak_bytes=int(prior_ws * 0.65), retries_delta=1)
    assert cal.alloc_retries == 1 and cal.pressure_events == 1
    assert cal.actor.margin > margin_before
