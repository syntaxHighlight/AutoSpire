"""Exercise the L4 experiment design without booking a runtime."""


import runpy
from collections import Counter
from pathlib import Path

import pytest

pytestmark = pytest.mark.slow


def test_matrix_reports_each_schedule_without_pairing_different_openings(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    matrix = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/bench_rollout_matrix.py"))
    calls = []

    def trial(output, point, groups, seed, rounds=10):
        calls.append((point, groups, seed, rounds))
        decisions, seconds = (30, 1) if seed == matrix["SEEDS"][0] else (90, 10)
        return {
            "opening_sha256": str((point, seed)), "committed_policy_decisions": decisions,
            "commit_interval_seconds": seconds,
        }

    run = matrix["run"]
    run.__globals__["trial"] = trial
    run(tmp_path / "matrix")
    assert len(calls) == len(set(calls)) == 12
    assert Counter((p, g) for p, g, _, n in calls if n == 10) == {
        (("rloo", 1), 16): 3, (("gae", 0), 16): 3, (("hybrid", 8), 16): 3,
    }
    assert [p for p, _, _, n in calls if n == 50] == list(matrix["POINTS"])
    assert capsys.readouterr().out.splitlines() == ["rloo 10.0 dec/s", "gae 10.0 dec/s", "hybrid 10.0 dec/s"]
