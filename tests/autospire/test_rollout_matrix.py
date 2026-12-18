"""Exercise the L4 experiment design without booking a runtime."""


import runpy
from collections import Counter
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow


def test_matrix_reports_each_batch_width_for_the_same_openings(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    matrix = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/bench_rollout_matrix.py"))
    calls = []

    def trial(output, point, groups, seed, rounds=10):
        calls.append((point, groups, seed, rounds))
        decisions, seconds = (30, 1) if seed == matrix["SEEDS"][0] else (90, 10)
        return {
            "opening_sha256": str(seed), "committed_policy_decisions": decisions,
            "commit_interval_seconds": seconds,
        }

    run = matrix["run"]
    run.__globals__["trial"] = trial
    run(tmp_path / "matrix")
    assert len(calls) == len(set(calls)) == 12
    assert Counter((p, g) for p, g, _, n in calls if n == 10) == {
        (16, 32): 3, (32, 32): 3, (64, 32): 3,
    }
    assert [p for p, _, _, n in calls if n == 50] == list(matrix["WIDTHS"])
    assert capsys.readouterr().out.splitlines() == ["batch=16 10.0 dec/s", "batch=32 10.0 dec/s", "batch=64 10.0 dec/s"]

    run.__globals__["trial"] = lambda output, width, groups, seed: {"opening_sha256": str(width)}
    with pytest.raises(ValueError, match="different openings"):
        run(tmp_path / "mismatch")
