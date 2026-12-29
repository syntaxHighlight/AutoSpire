import json
from pathlib import Path

import pytest

from autospire.bench import scale_report


def _case(root: Path, name: str, rate: float, *, opening: str = "same", inputs: str = "fixed",
          kl: bool = False, steps: int = 4, latency: float = 4.0) -> None:
    online = root / name / "online"
    micro = root / name / "micro"
    online.mkdir(parents=True)
    micro.mkdir()
    window = dict(warmup_rounds=1, measured_rounds=2, drain_rounds=1)
    model = dict(sceneLayers="ABCD", width=384, heads=6)
    setup = dict(model=model, training={"groupsPerRound": 8}, environment={"accelerator": "NVIDIA L4", "cpus": 16})
    measured = dict(kl_early_stop=kl, optimizer_steps_performed=steps, actor_steps_performed=steps,
                    cpu_utilization=60, qualification_seconds=0.3)
    outside = dict(measured, kl_early_stop=True, optimizer_steps_performed=1, cpu_utilization=10)
    bench = dict(
        **window, opening_sha256=opening,
        configuration=dict(parameter_count=1000, active_parameter_count=600, groups_per_round=8,
                           group_size=4, completed_rounds=0, rounds=4, ppo_epochs=1, update_minibatches=4),
        rounds=[outside, measured, dict(measured, cpu_utilization=80), outside],
        committed_policy_decisions_per_second=rate, update_decisions_per_second=500, capture_decisions_per_second=700,
        commit_interval_seconds=10, update_seconds=3, capture_seconds=6,
        memory={"round_peak_active_bytes": 4 << 30}, process_peak_rss_bytes=2 << 30,
        actor=dict(batches=100, graph_replays=90, graph_fill_fraction=0.75, mean_batch_width=20, resident_eager_batches=10),
    )
    gpu = {"measurement": window, "window": {"utilization.gpu": 82, "memory.used": 6789},
           "updates": {"utilization.gpu": 91}, "collection": {"utilization.gpu": 79}}
    fixed = dict(input_sha256=inputs, seed=1, device="cuda", model=model, repeats=30, warmup=4, timer="cuda_events",
                 parameter_count=1000, active_parameter_count=600,
                 batches=[dict(batch=32, actor_ms=latency, critic_ms=2, learner_ms=8)])
    for path, data in ((online / "benchmark.json", bench), (online / "setup.json", setup),
                       (online / "gpu-summary.json", gpu), (micro / "micro.json", fixed)):
        path.write_text(json.dumps(data))


def test_profiles_require_matched_inputs_and_full_updates_only_in_measurement_window(tmp_path: Path) -> None:
    _case(tmp_path, "B", 90)
    assert scale_report.select_profiles(tmp_path, ["A", "B"]) == []
    _case(tmp_path, "A", 100)
    _case(tmp_path, "C", 180, opening="other")
    _case(tmp_path, "D", 190, inputs="different")
    _case(tmp_path, "E", 200, kl=True)
    _case(tmp_path, "F", 210, steps=3)
    assert scale_report.select_profiles(tmp_path, list("ACDEF")) == ["A"]
    _case(tmp_path, "G", 95)
    assert scale_report.select_profiles(tmp_path, list("GFEDCBA")) == ["A", "G"]


def test_report_compares_rates_and_latency_separately_and_reports_telemetry(tmp_path: Path) -> None:
    _case(tmp_path, "B", 125, latency=5)
    _case(tmp_path, "A", 100)
    _case(tmp_path, "C", 200, opening="different")
    (tmp_path / "B/profile/torch").mkdir(parents=True)
    scale_report.write_report(tmp_path, ["C", "B", "A"])
    result = json.loads((tmp_path / "summary.json").read_bytes())
    assert result["profile_cases"] == ["A", "B"]
    b = result["cases"]["B"]
    assert b["vs_a"]["committed_policy_decisions_per_second"] == pytest.approx(1.25)
    assert b["micro"]["batches"][0]["actor_decisions_per_second"] == pytest.approx(6400)
    assert b["vs_a"]["batches"][0]["actor_decisions_per_second"] == pytest.approx(0.8)
    assert b["online"]["cpu_utilization"] == 70
    assert b["online"]["graph_replay_fraction"] == 0.9
    assert "vs_a" not in result["cases"]["C"]
    text = (tmp_path / "summary.md").read_text()
    assert "NVIDIA L4" in text and "G4" not in text
    for term in ("1.25×", "0.80×", "75.0%", "82.0%", "4.00", "B/profile/torch", "opening_sha256", "不可比"):
        assert term in text


def test_partial_runs_retain_valid_parts_without_claiming_speedup(tmp_path: Path) -> None:
    _case(tmp_path, "A", 100)
    _case(tmp_path, "C", 130)
    (tmp_path / "A/online/gpu-summary.json").unlink()
    (tmp_path / "C/micro/micro.json").write_text("{")
    scale_report.write_report(tmp_path, list("ABC"))
    result = json.loads((tmp_path / "summary.json").read_bytes())
    assert result["profile_cases"] == []
    assert all(row["status"] == "incomplete" for row in result["cases"].values())
    assert result["cases"]["A"]["micro"]["batches"][0]["batch"] == 32
    assert result["cases"]["C"]["online"]["parameter_count"] == 1000
    assert "不完整" in (tmp_path / "summary.md").read_text()


def test_fixed_input_only_never_selects_profiles_or_compares_changed_inputs(tmp_path: Path) -> None:
    for name in "ABC":
        _case(tmp_path, name, 100, latency=2 if name == "B" else 4, inputs="other" if name == "C" else "fixed")
        (tmp_path / name / "online").rename(tmp_path / name / "pending")
    scale_report.write_report(tmp_path, list("ABC"))
    result = json.loads((tmp_path / "summary.json").read_bytes())
    assert result["profile_cases"] == []
    assert result["cases"]["B"]["vs_a"]["batches"][0]["actor_decisions_per_second"] == 2
    assert "vs_a" not in result["cases"]["C"]
    text = (tmp_path / "summary.md").read_text()
    assert "1,000" in text and "L4 D384 H6" in text and "2.00×" in text
    assert "input_sha256" in text
    assert "仅固定输入" in text and "在线数据不完整" not in text


def test_failed_online_a_is_marked_incomplete_not_micro_only(tmp_path: Path) -> None:
    for name in "AB":
        _case(tmp_path, name, 100, latency=2 if name == "B" else 4)
        (tmp_path / name / "online").rename(tmp_path / name / ".online-failed")
    scale_report.write_report(tmp_path, ["A", "B"], micro_only=False, failed={"A": "online"})
    result = json.loads((tmp_path / "summary.json").read_bytes())
    assert result["profile_cases"] == []
    assert result["cases"]["A"]["status"] == "incomplete"
    assert "online 失败" in result["cases"]["A"]["issues"]
    assert "vs_a" not in result["cases"]["B"]
    text = (tmp_path / "summary.md").read_text()
    assert "不完整 · online 失败" in text
    assert "仅固定输入" not in text


@pytest.mark.parametrize("key", ["training", "environment"])
def test_different_settings_disqualify_candidate_but_model_change_is_expected(tmp_path: Path, key: str) -> None:
    _case(tmp_path, "A", 100)
    _case(tmp_path, "B", 200)
    for path in (tmp_path / "B/online/setup.json", tmp_path / "B/micro/micro.json"):
        data = json.loads(path.read_bytes())
        data["model"]["width"] = 256
        path.write_text(json.dumps(data))
    assert scale_report.select_profiles(tmp_path, ["A", "B"]) == ["A", "B"]
    setup = tmp_path / "B/online/setup.json"
    data = json.loads(setup.read_bytes())
    data[key].update({"cpus": 8} if key == "environment" else {"groupsPerRound": 32})
    setup.write_text(json.dumps(data))
    assert scale_report.select_profiles(tmp_path, ["A", "B"]) == ["A"]
