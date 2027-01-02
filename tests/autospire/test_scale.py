import json
import subprocess
from pathlib import Path

import pytest

from autospire import cli, launcher
from autospire.bench import scale
from autospire.config import ModelConfig, TrainingConfig, read_config
from autospire.json_types import JSONObject


def test_scale_dispatch_borrows_only(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []

    def execute(session, ref, command, **kwargs):
        calls.append((session, ref, command, kwargs["dashboard_storage"]))
        return 42

    monkeypatch.setattr(launcher, "execute_colab", execute)
    monkeypatch.setattr(launcher, "acquire", lambda *a, **kw: pytest.fail("acquired"))
    argv = ["bench", "scale", "g4-01"]
    assert cli.main([*argv, "--session=vm", "--ref", "candidate", "--micro-only"]) == 42
    assert calls == [("vm", "candidate", [*argv, "--micro-only"], "none")]
    for extra in (["--session", " "], ["--gpu", "G4"], ["--session", "vm", "--dry-run"],
                  ["--ref", "bad"], ["../bad"], ["--rounds", "4"], ["--cases", "B"]):
        with pytest.raises(SystemExit):
            cli.main([*argv, *extra])
    assert len(calls) == 1


def test_scale_plan(capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scale, "_machine", lambda: pytest.fail("queried GPU"))
    assert cli.main(["bench", "scale", "g4", "--dry-run", "--storage", "s3://unused"]) == 0
    output = capsys.readouterr().out
    base = ModelConfig.from_json(read_config(Path("configs/models/scene-l12-d512-v8.yaml")))
    models = scale.models()
    assert models["A"] == base
    assert [(m.scene_layers, m.width) for m in models.values()] == [
        (12, 512), (8, 384), (12, 256), (8, 256), (12, 512), (8, 512),
    ]
    for name, model in models.items():
        assert f"{name} L{model.scene_layers} D{model.width}" in output
        assert model.width // model.heads == 64
        assert model.critic == base.critic
        assert ModelConfig.from_json(model.to_json()) == model
        ch = model.character_experts
        if name == "E":
            assert ch is None
        else:
            assert ch is not None
            assert ch.shared_width + ch.expert_width == 4 * model.width


def test_resume_only_successful_steps_and_protect_results(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scale, "ROOT", tmp_path / "runs")
    monkeypatch.setattr(scale, "_machine", lambda: {"uuid": "test"})
    monkeypatch.setattr(scale.shutil, "which", lambda tool: tool)
    monkeypatch.setattr(scale, "write_report", lambda root, cases, **_: (root / "summary.md").write_text("test"))
    monkeypatch.setattr(scale, "select_profiles", lambda root, cases: ["A", "C"])
    calls = []

    def run(cmd, **kwargs):
        is_micro = "autospire.bench.scale_micro" in cmd
        target = Path(cmd[cmd.index("--output" if is_micro else "online") + 1])
        model = Path(cmd[cmd.index("--model") + 1])
        name = model.parent.name
        stage = "micro" if is_micro else "torch" if "--profile-update" in cmd else "online"
        calls.append((name, stage))
        assert kwargs["env"]["PYTHON_GIL"] == "0"
        assert kwargs["env"]["TRITON_DEFAULT_FP_FUSION"] == "1"
        assert kwargs["env"]["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:True"
        assert "AWS_SECRET_ACCESS_KEY" not in kwargs["env"]
        target.mkdir(parents=True)
        if (name, stage) == ("C", "micro") and calls.count((name, stage)) == 1:
            raise subprocess.CalledProcessError(1, cmd)
        for file in scale.ARTIFACTS[stage]:
            (target / file).write_text("{}")
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(scale, "_execute", run)
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "not-for-children")
    argv = ["bench", "scale", "sample", "--storage", str(tmp_path / "archive"), "--cases", "A", "C"]
    assert cli.main([*argv, "--micro-only"]) == 1
    assert calls == [("A", "micro"), ("C", "micro")]
    assert cli.main(argv) == 0
    assert calls[2:] == [("C", "micro"), ("A", "online"), ("C", "online"), ("A", "torch"), ("C", "torch")]
    root = scale.ROOT / "sample"
    training = TrainingConfig.from_json(json.loads((root / "training.json").read_text()))
    assert training.curriculum is training.evaluation is None
    assert (tmp_path / "archive/bench/scale/sample/summary.md").read_text() == "test"
    assert cli.main(argv) == 0
    assert cli.main([*argv, "--rounds", "10"]) == 1
    monkeypatch.setattr(scale, "_machine", lambda: {"uuid": "other"})
    assert cli.main(argv) == 1
    assert len(calls) == 7


@pytest.mark.parametrize("tool", ["torch", "nsys", "ncu"])
def test_profile_commands_use_original_configs_and_separate_window(tmp_path: Path, tool: str) -> None:
    from autospire.bench import cuda_profile

    args = cli.build_parser().parse_args(["bench", "scale", "trial", "--warmup", "2", "--profiles", tool])
    case = tmp_path / "D"
    command = scale._command(args, tool, case, case / "trace")
    if tool == "torch":
        parsed = cli.build_parser().parse_args(["bench", *command[3:]])
        assert parsed.profile_update and parsed.cpu_profile and parsed.diagnostics and parsed.gpu_telemetry
    else:
        capture = cuda_profile.build_parser().parse_args(command[3:])
        assert capture.range == ("round" if tool == "nsys" else "update")
        nested = cuda_profile._bench_cmd(capture, case / "trace/run")
        parsed = cli.build_parser().parse_args(nested[3:])
        assert parsed.nvtx and not parsed.storage and parsed.dashboard_storage == "none"
    assert (parsed.rounds, parsed.warmup, parsed.drain) == (4, 2, 1)
    assert parsed.model == case / "model.json"
    assert parsed.training == tmp_path / "training.json"


def test_scale_does_not_overwrite_another_vm_archive(tmp_path: Path) -> None:
    ctx = scale.resolve_storage_backends(str(tmp_path / "archive"), "none")
    plan: JSONObject = {"models": {}, "training": {}}
    first = tmp_path / "first" / "trial"
    second = tmp_path / "second" / "trial"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    scale._prepare(ctx, first, plan)
    with pytest.raises(ValueError, match="another experiment"):
        scale._prepare(ctx, second, plan)
    assert (tmp_path / "archive/bench/scale/trial/plan.json").read_bytes() == (first / "plan.json").read_bytes()


def test_interrupted_child_stops_the_sweep(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    attempted = []

    def interrupt(args, case, stage):
        attempted.append((case.name, stage))
        raise subprocess.CalledProcessError(130, ["bench"])

    monkeypatch.setattr(scale, "_step", interrupt)
    args = cli.build_parser().parse_args(["bench", "scale", "trial"])
    with pytest.raises(KeyboardInterrupt):
        scale._sweep(args, scale.resolve_storage_backends(None, "none"), tmp_path)
    assert attempted == [("A", "micro")]


def test_scale_report_accepts_group_size_one_and_uses_v8_heading(tmp_path: Path) -> None:
    from autospire.bench.scale_report import _online, write_report

    case_dir = tmp_path / "A"
    (case_dir / "online").mkdir(parents=True)
    (case_dir / "micro").mkdir(parents=True)

    model_cfg = {"sceneLayers": "AB", "width": 128, "heads": 2}
    (case_dir / "online" / "setup.json").write_text(json.dumps({
        "model": model_cfg,
        "training": {"rounds": 3, "groupSize": 1},
        "environment": {"accelerator": "RTX 4090"},
    }))
    (case_dir / "online" / "benchmark.json").write_text(json.dumps({
        "opening_sha256": "deadbeef",
        "warmup_rounds": 1,
        "measured_rounds": 1,
        "drain_rounds": 1,
        "configuration": {
            "completed_rounds": 0,
            "rounds": 3,
            "groups_per_round": 4,
            "group_size": 1,
            "ppo_epochs": 1,
            "update_minibatches": 1,
            "parameter_count": 1000,
            "active_parameter_count": 1000,
        },
        "rounds": [
            {"kl_early_stop": False, "optimizer_steps_performed": 1, "actor_steps_performed": 1, "qualification_seconds": 0.1},
            {"kl_early_stop": False, "optimizer_steps_performed": 1, "actor_steps_performed": 1, "qualification_seconds": 0.2},
            {"kl_early_stop": False, "optimizer_steps_performed": 1, "actor_steps_performed": 1, "qualification_seconds": 0.1},
        ],
        "committed_policy_decisions_per_second": 500.0,
        "capture_decisions_per_second": 600.0,
        "update_decisions_per_second": 700.0,
        "commit_interval_seconds": 2.0,
        "capture_seconds": 1.0,
        "update_seconds": 1.0,
        "memory": {"round_peak_active_bytes": 1024},
        "process_peak_rss_bytes": 2048,
        "actor": {
            "batches": 4,
            "graph_replays": 4,
            "graph_fill_fraction": 0.75,
            "resident_eager_batches": 0,
            "mean_batch_width": 8.0,
        },
    }))
    (case_dir / "online" / "gpu-summary.json").write_text(json.dumps({
        "measurement": {"warmup_rounds": 1, "measured_rounds": 1, "drain_rounds": 1},
        "window": {"utilization.gpu": 80.0, "memory.used": 1024.0},
    }))
    (case_dir / "micro" / "micro.json").write_text(json.dumps({
        "model": model_cfg,
        "parameter_count": 1000,
        "active_parameter_count": 1000,
        "input_sha256": "cafebabe",
        "device": "cuda",
        "seed": 123,
        "warmup": 2,
        "repeats": 5,
        "timer": "cuda",
        "batches": [{"batch": 16, "actor_ms": 1.0, "critic_ms": 2.0, "learner_ms": 4.0}],
    }))

    parsed = _online(case_dir / "online")
    assert parsed["group_size"] == 1
    write_report(tmp_path, ["A"], micro_only=False)
    md = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert "# V8 架构对照" in md
    assert "V5" not in md
