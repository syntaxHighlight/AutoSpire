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
    base = ModelConfig.from_json(read_config(Path("configs/models/scene-l12-d384-v5.yaml")))
    models = scale.models()
    assert models["A"] == base
    assert [(m.scene_layers, m.width) for m in models.values()] == [
        (12, 384), (8, 384), (12, 256), (8, 256), (12, 384), (8, 512),
    ]
    for name, model in models.items():
        assert f"{name} L{model.scene_layers} D{model.width}" in output
        assert model.width // model.heads == 64
        assert model.critic == base.critic
        assert ModelConfig.from_json(model.to_json()) == model
        ch, sc = model.character_experts, model.scene_experts
        if name == "E":
            assert ch is sc is None
        else:
            assert ch and sc and set(ch.layers).isdisjoint(sc.layers)
            assert ch.shared_width + ch.expert_width == 3 * model.width
            assert sc.shared_width and sc.shared_width + sc.expert_width == 3 * model.width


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

    args = cli.bench.parse_scale(["trial", "--warmup", "2", "--profiles", tool])[1]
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
    args = cli.bench.parse_scale(["trial"])[1]
    with pytest.raises(KeyboardInterrupt):
        scale._sweep(args, scale.resolve_storage_backends(None, "none"), tmp_path)
    assert attempted == [("A", "micro")]
