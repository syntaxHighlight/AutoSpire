"""Exercise the L4 experiment design without booking a runtime."""


import runpy
from collections import Counter
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow


@pytest.mark.parametrize("winner", [("round", 1), ("streaming", 2)])
def test_matrix_uses_pooled_rates_and_reuses_the_winning_baseline(tmp_path: Path, winner: tuple[str, int]) -> None:
    matrix = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/bench_rollout_matrix.py"))
    calls = []

    def trial(output, point, groups, seed, rounds=10):
        calls.append((point, groups, seed, rounds))
        # A fast but very short measurement must not dominate pooled throughput.
        decisions, seconds = (100, 10) if point == winner else ((30, 1) if seed == matrix["SEEDS"][0] else (10, 10))
        return {"opening_sha256": str(seed), "committed_policy_decisions": decisions, "commit_interval_seconds": seconds}

    run = matrix["run"]
    run.__globals__["trial"] = trial
    run(tmp_path / "matrix")
    assert len(calls) == len(set(calls)) == 18
    assert Counter((p, g) for p, g, _, n in calls if n == 10) == {
        (("round", 1), 16): 3, (("streaming", 1), 16): 3, (("streaming", 2), 16): 3,
        (winner, 24): 3, (winner, 32): 3,
    }
    assert [p for p, _, _, n in calls if n == 50] == [("round", 0), ("round", 1), winner if winner[0] == "streaming" else ("streaming", 1)]
    with pytest.raises(ValueError, match="opening"):
        matrix["check_openings"]([{"opening_sha256": "one"}, {"opening_sha256": "two"}])
