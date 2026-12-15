import pytest

from autospire.bench_gpu import analyze, coverage, utilization

pytestmark = pytest.mark.slow


def test_samples_overlap_once_and_preserve_unavailable_metrics():
    gpu = dict(fields=["busy", "power"], samples=[[1, 20, None], [2, 60, None], [3, 99, None]])
    assert utilization(gpu, [(1, 3), (2, 3)]) == {"samples": 2, "busy": 40, "power": None}
    assert utilization(gpu, [(4, 5)])["busy"] is None


def test_steady_window_uses_commits_and_excludes_drain():
    data = dict(
        rounds=[
            [kind, r, 10 * r + t] for r in range(3) for kind, t in [("rloo_round_started", 0), ("rloo_round_committed", 9)]
        ],
        updates=[(4, 8), (14, 18), (24, 28)],
        gpu=dict(fields=["busy"], samples=[[8, 90], [11, 15], [15, 60], [19, 10], [25, 80]]),
    )
    stats = analyze(data, dict(warmup_rounds=1, drain_rounds=1, rounds=[1, 2, 3], configuration={"max_policy_lag": 0}))
    assert stats["window"]["busy"] == 37.5
    assert stats["collection"]["busy"] == 15
    assert stats["updates"]["busy"] == 60
    data["updates"] = []
    for lag in (0, 1, 2):
        plain = analyze(data, dict(warmup_rounds=1, drain_rounds=1, rounds=[1, 2, 3], configuration={"max_policy_lag": lag}))
        assert plain == {"window": stats["window"]}


def test_promotion_cannot_use_measurement_or_drain_keys():
    a, b, c = ([size, 16] for size in (32, 64, 128))
    data = dict(batches=[0, 2, 5, 9], keys=[a, a, b, b, b, a, b, b, c, c, c, c, c, c])
    stats = coverage(data, 2, 1, capacity=1)
    assert stats["queries"] == 4
    assert stats["first"]["hits"] == 1
    assert stats["longer"]["hits"] == stats["frequent"]["hits"] == 2
