import argparse
import asyncio
import json
import signal
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType

import pytest

from autospire.cli import _run_directory, main
from autospire.engine import EngineOptions
from autospire.json_types import JSONObject, JSONValue
from autospire.rollouts import recipe_collection
from autospire.training import dashboard
from autospire.training.checkpoint import CheckpointMetadata


@pytest.mark.parametrize("category", ["train", "collect"])
def test_run_names_use_category_and_preserve_explicit_paths(category: str, tmp_path: Path) -> None:
    assert _run_directory(category, "sample") == Path(".local/runs") / category / "sample"
    for value in ("./sample", "runs/sample", "sample/", str(tmp_path / "sample"), ".", ".."):
        assert _run_directory(category, value) == Path(value)


def _write_collect_project(tmp_path: Path) -> tuple[Path, Path, Path]:
    fork = tmp_path / "fork"
    fields: JSONObject = {
        "rounds": 4,
        "groupsPerRound": 1,
        "groupSize": 4,
        "rolloutConcurrency": 2,
        "trainingSeed": 20261121,
        "learningRate": 0.0003,
        "engine": {
            "fork": str(fork), "character": "Silent", "ascension": 7,
            "decisionBudget": 37, "timeoutSeconds": 45,
        },
    }
    (tmp_path / "training.json").write_text(json.dumps(fields))
    project = tmp_path / "autospire.yaml"
    project.write_text("model: missing-model.yaml\ntraining: training.json\n")
    return project, tmp_path / "archive", fork


def test_collect_uses_the_training_engine_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    project, archive, fork = _write_collect_project(tmp_path)

    for key in ("AUTOSPIRE_CHARACTER", "AUTOSPIRE_ASCENSION"):
        monkeypatch.delenv(key, raising=False)

    async def collect(
        options: EngineOptions, *, output: Path, seeds: Sequence[str], lanes: int, decision_budget: int,
        debug_validation: bool,
    ) -> JSONObject:
        assert options.fork == fork
        assert options.character == "Silent"
        assert options.ascension == 7
        assert options.timeout == 45
        assert output == archive
        assert list(seeds) == ["CASE01", "CASE02"]
        assert lanes == 1
        assert decision_budget == 37
        assert not debug_validation
        return {"failed_episodes": 0, "completed_episodes": 2}

    monkeypatch.setattr(recipe_collection, "collect_recipe_diagnostic", collect)
    assert main(["collect", str(archive), "CASE01", "CASE02", "--config", str(project)]) == 0
    assert json.loads(capsys.readouterr().out)["completed_episodes"] == 2


def test_collect_applies_env_overrides_and_returns_nonzero_on_failed_episodes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    project, archive, _ = _write_collect_project(tmp_path)
    monkeypatch.setenv("AUTOSPIRE_CHARACTER", "Defect")
    monkeypatch.setenv("AUTOSPIRE_ASCENSION", "5")

    async def collect(
        options: EngineOptions, *, output: Path, seeds: Sequence[str], lanes: int, decision_budget: int,
        debug_validation: bool,
    ) -> JSONObject:
        assert options.character == "Defect"
        assert options.ascension == 5
        return {"failed_episodes": 2, "completed_episodes": 0}

    monkeypatch.setattr(recipe_collection, "collect_recipe_diagnostic", collect)
    assert main(["collect", str(archive), "CASE01", "--config", str(project)]) == 1
    assert json.loads(capsys.readouterr().out)["failed_episodes"] == 2

    monkeypatch.setenv("AUTOSPIRE_ASCENSION", "not-an-int")
    assert main(["collect", str(archive), "CASE01", "--config", str(project)]) == 1
    assert "AUTOSPIRE_ASCENSION must be an integer" in capsys.readouterr().err


def test_dashboard_dispatches_default_and_explicit_arguments(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[Path | None, str, int, bool]] = []

    def serve(
        root: Path | None = None, *, host: str = "127.0.0.1", port: int = 7860, open_browser: bool = False,
    ) -> None:
        calls.append((root, host, port, open_browser))

    monkeypatch.setattr(dashboard, "serve_dashboard", serve)
    assert main(["dashboard"]) == 0
    runs_dir = tmp_path / "runs"
    assert main(["dashboard", "--dir", str(runs_dir), "--host", "0.0.0.0", "--port", "8899", "--open"]) == 0
    assert calls == [
        (None, "127.0.0.1", 7860, False),
        (runs_dir, "0.0.0.0", 8899, True),
    ]


def test_train_sends_progress_only_to_console(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from autospire.training.console import TrainingConsole

    rollout: JSONObject = {"type": "rloo_rollout_progress", "round": 1, "completed_runs": 2, "planned_runs": 3}
    evaluation: JSONObject = {"type": "rloo_evaluation_progress", "round": 1, "completed_runs": 1, "attempts": 2}
    result: JSONObject = {"type": "rloo_evaluation", "round": 1, "verified_terminal_runs": 1}
    displayed: list[JSONValue] = []

    async def train_online(
        model: Path, training: Path, experiment: Path, *, emit: Callable[[JSONValue], None], debug_validation: bool,
        checkpoint_store: Path | None, restored: CheckpointMetadata | None,
        checkpoint_every_rounds: int | None = None,
        checkpoint_archive_every_rounds: int | None = None,
        run_id: str | None = None,
        mode: str | None = None,
        commit: str | None = None,
        adjustment_note: str | None = None,
    ) -> None:
        assert checkpoint_store is None and restored is None
        assert mode == "train" and run_id is not None
        emit(rollout)
        emit(evaluation)
        emit(result)

    online = ModuleType("autospire.training.online")
    monkeypatch.setattr(online, "train_online", train_online, raising=False)
    monkeypatch.setitem(sys.modules, online.__name__, online)
    monkeypatch.setattr(TrainingConsole, "handle", lambda self, event: displayed.append(event))
    assert main(["train", str(tmp_path / "experiment"), "--model", "model.yaml", "--training", "training.yaml"]) == 0
    assert displayed == [rollout, evaluation, result]
    assert [json.loads(line) for line in capsys.readouterr().out.splitlines()] == [result]


def test_train_handles_sigint_and_exits_after_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    cleaned_up = False

    async def train_online(
        model: Path, training: Path, experiment: Path, *, emit: Callable[[JSONValue], None], debug_validation: bool,
        checkpoint_store: Path | None, restored: CheckpointMetadata | None,
        checkpoint_every_rounds: int | None = None,
        checkpoint_archive_every_rounds: int | None = None,
        run_id: str | None = None,
        mode: str | None = None,
        commit: str | None = None,
        adjustment_note: str | None = None,
    ) -> None:
        nonlocal cleaned_up
        assert checkpoint_store is None and restored is None
        asyncio.get_running_loop().call_soon(signal.raise_signal, signal.SIGINT)
        try:
            await asyncio.Event().wait()
        finally:
            cleaned_up = True

    online = ModuleType("autospire.training.online")
    monkeypatch.setattr(online, "train_online", train_online, raising=False)
    monkeypatch.setitem(sys.modules, online.__name__, online)

    assert main(["train", str(tmp_path / "experiment"), "--model", "model.yaml", "--training", "training.yaml"]) == 130
    assert cleaned_up
    output = capsys.readouterr()
    assert not output.out
    assert "training interrupted" in output.err


def test_model_info_uses_project_model_without_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    config = tmp_path / "configs"
    config.mkdir()
    (config / "autospire.yaml").write_text("model: model.yaml\ntraining: missing.yaml\n")
    (config / "model.yaml").write_text(
        "width: 16\nheads: 2\nsceneLayers: A | B\ncritic: {}\n"
        "noncombatMapDepth: 3\n"
    )
    monkeypatch.chdir(tmp_path)
    before = set(tmp_path.rglob("*"))

    assert main(["model-info"]) == 0
    output = capsys.readouterr().out
    for field in ("Model", "known parameters", "float32", "Scene encoding", "Critic"):
        assert field in output
    assert "Visibility · scene-scoped · noncombatMapDepth 3 · norm rmsnorm" in output
    assert set(tmp_path.rglob("*")) == before


def test_model_info_model_override_and_checkpoint_vocabulary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    project = tmp_path / "project.yaml"
    project.write_text("model: missing.yaml\ntraining: missing.yaml\n")
    model = tmp_path / "model.yaml"
    model.write_text("width: 16\nheads: 2\nsceneLayers: A | B\ncritic: {}\n")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "checkpoint.json").write_text(
        json.dumps({"vocabulary": {"tableSize": 128, "criticMoveCount": 17}}), encoding="utf-8",
    )

    assert main(["model-info", "--config", str(project), "--model", str(model),
                 "--vocabulary-from", str(checkpoint)]) == 0
    output = capsys.readouterr().out
    assert "parameters" in output
    assert "known parameters" not in output
    assert "%" in output
    assert "128 entity rows" in output
    assert "17 enemy moves" in output


def test_local_train_with_remote_dashboard_storage_decouples_checkpoints_and_panel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire import storage as storage_mod
    from autospire.training import dashboard_publish as publish_mod

    monkeypatch.delenv("AUTOSPIRE_STORAGE", raising=False)
    monkeypatch.delenv("AUTOSPIRE_DASHBOARD_STORAGE", raising=False)
    events: list[str] = []
    created: list[dict[str, object]] = []

    class FakeBackend:
        def __init__(self, location: storage_mod.StorageLocation) -> None:
            self.location = location

    class FakePublisher:
        def __init__(
            self, backend: FakeBackend, experiment: str, run_id: str, directory: Path, *,
            display_path: str | None = None, every_rounds: int = 32, seed_existing: bool = True,
        ) -> None:
            created.append({
                "bucket": backend.location.bucket,
                "experiment": experiment,
                "directory": directory,
                "display_path": display_path,
                "every_rounds": every_rounds,
                "seed_existing": seed_existing,
            })

        def start(self) -> None:
            events.append("start")

        def notify_event(self, event: dict[str, object]) -> None:
            events.append(f"event:{event.get('type')}")

        def close(self) -> None:
            events.append("close")

    seen_ckpt_every: list[int | None] = []

    async def train_online(
        model: Path, training: Path, experiment: Path, *, emit: Callable[[JSONValue], None], debug_validation: bool,
        checkpoint_store: Path | None, restored: CheckpointMetadata | None,
        checkpoint_every_rounds: int | None = None,
        checkpoint_archive_every_rounds: int | None = None,
        run_id: str | None = None,
        mode: str | None = None,
        commit: str | None = None,
        adjustment_note: str | None = None,
    ) -> None:
        assert checkpoint_store is None and restored is None
        seen_ckpt_every.append(checkpoint_every_rounds)
        emit({"type": "rloo_round_committed", "round": 1, "summary": {}})

    online = ModuleType("autospire.training.online")
    monkeypatch.setattr(online, "train_online", train_online, raising=False)
    monkeypatch.setitem(sys.modules, online.__name__, online)
    monkeypatch.setattr(storage_mod, "S3Backend", FakeBackend)
    monkeypatch.setattr(publish_mod, "DashboardPublisher", FakePublisher)

    exp_dir = tmp_path / "local-exp"
    assert main([
        "train", str(exp_dir), "--dashboard-storage", "s3://panel-bucket",
        "--model", "model.yaml", "--training", "training.yaml",
    ]) == 0
    assert created == [{
        "bucket": "panel-bucket",
        "experiment": "local-exp",
        "directory": exp_dir,
        "display_path": str(exp_dir),
        "every_rounds": 32,
        "seed_existing": False,
    }]
    assert seen_ckpt_every == [None]
    assert events == ["start", "event:rloo_round_committed", "close"]

    created.clear()
    seen_ckpt_every.clear()
    assert main([
        "train", str(exp_dir), "--dashboard-storage", "s3://panel-bucket",
        "--dashboard-every-rounds", "16", "--checkpoint-every-rounds", "32",
        "--model", "model.yaml", "--training", "training.yaml",
    ]) == 0
    assert created[0]["every_rounds"] == 16
    assert seen_ckpt_every == [32]


def test_bench_passes_decoupled_dashboard_remote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire import bench as benchmark
    from autospire import storage as storage_mod

    monkeypatch.delenv("AUTOSPIRE_STORAGE", raising=False)
    monkeypatch.delenv("AUTOSPIRE_DASHBOARD_STORAGE", raising=False)
    calls: list[dict[str, object]] = []

    class FakeBackend:
        def __init__(self, location: storage_mod.StorageLocation) -> None:
            self.location = location

    def fake_bench(
        args: object,
        *,
        parser: object,
        project_config: Path = Path("configs/autospire.yaml"),
        emit: Callable[[JSONValue], None] = lambda _: None,
        archive_root: Path | None = None,
        archive_remote: object = None,
        dashboard_remote: object = None,
    ) -> None:
        calls.append({
            "args": args,
            "archive_root": archive_root,
            "archive_remote": archive_remote,
            "dashboard_remote": dashboard_remote,
        })

    monkeypatch.setattr(storage_mod, "S3Backend", FakeBackend)
    monkeypatch.setattr(benchmark, "run_benchmark", fake_bench)

    local_root = tmp_path / "archive"
    assert main(["bench", "online", "b1", "--storage", str(local_root), "--dashboard-storage", "s3://panel-only"]) == 0
    parsed = calls[-1]["args"]
    assert isinstance(parsed, argparse.Namespace)
    assert parsed.mode == "online"
    assert parsed.output == Path("b1")
    assert calls[-1]["archive_root"] == local_root / "bench"
    assert calls[-1]["archive_remote"] is None
    assert isinstance(calls[-1]["dashboard_remote"], FakeBackend)
    assert calls[-1]["dashboard_remote"].location.bucket == "panel-only"

    assert main(["bench", "online", "b2", "--storage", "s3://ckpt-only", "--dashboard-storage", "none"]) == 0
    parsed2 = calls[-1]["args"]
    assert isinstance(parsed2, argparse.Namespace)
    assert parsed2.output == Path("b2")
    assert isinstance(calls[-1]["archive_remote"], FakeBackend)
    assert calls[-1]["archive_remote"].location.bucket == "ckpt-only"
    assert calls[-1]["dashboard_remote"] is None


def test_bench_help_runs_without_torch_installed() -> None:
    import os
    import subprocess

    repo = Path(__file__).resolve().parents[2]
    code = (
        "import sys; sys.modules['torch'] = None; "
        "from autospire.cli import main; "
        "raise SystemExit(main(['bench', '--help']))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo,
        env={**os.environ, "PYTHONPATH": str(repo / "src")},
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    for flag in ("--rounds", "--warmup", "--timeline"):
        assert flag in result.stdout


def test_python_module_cli_help() -> None:
    import os
    import subprocess

    repo = Path(__file__).resolve().parents[2]
    result = subprocess.run(
        [sys.executable, "-m", "autospire.cli", "--help"],
        cwd=repo,
        env={**os.environ, "PYTHONPATH": str(repo / "src")},
        text=True,
        capture_output=True,
    )
    assert result.returncode == 0, result.stderr
    assert "autospire" in result.stdout and "bench" in result.stdout


def test_root_parser_has_no_top_level_options_and_subcommands_own_device_and_scoped_flags(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from autospire.cli import build_parser

    root_help = build_parser().format_help()
    for flag in ("--gpu", "--session", "--storage", "--dashboard-storage", "--config"):
        assert flag not in root_help
    assert "acquire" in root_help

    def sub_help(*tokens: str) -> str:
        with pytest.raises(SystemExit) as exc:
            build_parser().parse_args([*tokens, "--help"])
        assert exc.value.code == 0
        return capsys.readouterr().out

    acquire_help = sub_help("acquire")
    assert "--gpu" in acquire_help and "--mount-drive" in acquire_help and "--session" not in acquire_help
    train_help = sub_help("train")
    assert "--gpu" in train_help and "--config" in train_help and "--storage" in train_help and "--dashboard-storage" in train_help
    resume_help = sub_help("resume")
    assert "--gpu" in resume_help and "--storage" in resume_help and "--dashboard-storage" in resume_help and "--config" not in resume_help
    eval_help = sub_help("eval")
    assert "--gpu" in eval_help and "--storage" in eval_help and "--config" not in eval_help and "--dashboard-storage" not in eval_help
    storage_ls_help = sub_help("storage", "ls")
    assert "--gpu" in storage_ls_help and "--storage" in storage_ls_help and "--config" not in storage_ls_help
    model_info_help = sub_help("model-info")
    assert "--gpu" in model_info_help and "--config" in model_info_help and "--storage" not in model_info_help
    dashboard_help = sub_help("dashboard")
    assert "--gpu" not in dashboard_help and "--config" not in dashboard_help and "--storage" not in dashboard_help

    for bad_argv in (["--storage", "s3://x", "train", "R1"], ["--gpu", "L4", "train", "R1"]):
        with pytest.raises(SystemExit) as exc:
            main(bad_argv)
        assert exc.value.code == 2


def test_strip_device_options_matches_registered_device_flags() -> None:
    from autospire.cli.common import _device_flag_sets, add_allocation_options, add_device_options, strip_device_options

    probe = argparse.ArgumentParser(add_help=False)
    add_device_options(probe)
    expected_value = {opt for a in probe._actions if a.nargs != 0 for opt in a.option_strings}
    expected_bool = {opt for a in probe._actions if a.nargs == 0 for opt in a.option_strings}
    value_flags, bool_flags = _device_flag_sets()
    assert value_flags == expected_value
    assert bool_flags == expected_bool

    alloc_probe = argparse.ArgumentParser(add_help=False)
    add_allocation_options(alloc_probe, use_defaults=True)
    alloc_flags = {opt for a in alloc_probe._actions for opt in a.option_strings}
    assert alloc_flags <= value_flags

    stripped = strip_device_options([
        "train", "R1", "--gpu", "L4", "--keep-session", "--ref=dev", "--max-retries", "3", "--storage", "s3://b",
    ])
    assert stripped == ["train", "R1", "--storage", "s3://b"]


def test_strip_device_options_handles_attached_short_session_and_double_dash() -> None:
    from autospire.cli.common import strip_device_options

    assert strip_device_options(["train", "exp1", "-sfoo", "--", "--gpu", "L4", "-sbar"]) == [
        "train", "exp1", "--", "--gpu", "L4", "-sbar",
    ]


def test_cli_parses_storage_watch_and_resume_rounds() -> None:
    from autospire.cli import build_parser

    parser = build_parser()
    watch_args = parser.parse_args([
        "storage", "watch", "exp1", "--storage", "s3://autospire",
        "--target-rounds", "4096", "--interval", "30", "--stall-timeout", "600", "--once", "--json",
    ])
    assert watch_args.command == "storage"
    assert watch_args.storage_action == "watch"
    assert watch_args.target == "exp1"
    assert watch_args.target_rounds == 4096
    assert watch_args.interval == 30.0
    assert watch_args.stall_timeout == 600.0
    assert watch_args.once is True
    assert watch_args.json is True

    resume_args = parser.parse_args([
        "resume", "exp1", "--rounds", "8192", "--training", "configs/training/rloo-48x4-g4-v2.yaml",
        "--note", "raise criticLambda", "--storage", "s3://autospire",
    ])
    assert resume_args.command == "resume"
    assert resume_args.experiment == "exp1"
    assert resume_args.rounds == 8192
    assert resume_args.training == Path("configs/training/rloo-48x4-g4-v2.yaml")
    assert resume_args.note == "raise criticLambda"


def _walk_parsers(parser: argparse.ArgumentParser) -> list[argparse.ArgumentParser]:
    found = [parser]
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for child in action.choices.values():
                found.extend(_walk_parsers(child))
    return found


def test_all_subparsers_disable_option_abbreviation() -> None:
    from autospire.cli import build_parser

    parser = build_parser()
    parsers = _walk_parsers(parser)
    assert len(parsers) >= 12
    assert all(p.allow_abbrev is False for p in parsers)

    for bad_argv in (
        ["train", "R", "--gp", "local"],
        ["resume", "R", "--sess", "mine"],
        ["eval", "R", "--keep-s"],
        ["bench", "online", "out", "--gp", "local"],
        ["collect", "out", "S1", "--gp", "local"],
        ["model-info", "--gp", "local"],
        ["storage", "ls", "--gp", "local"],
        ["play", "ckpt", "--dev", "cpu"],
    ):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(bad_argv)
        assert exc.value.code == 2


@pytest.mark.parametrize("argv", [
    ["train", "R", "--gpu", "local"],
    ["train", "R", "--gpu=L4", "--keep-session", "--ref=dev", "--max-retries", "3", "--retry-delay", "1.5", "--request-timeout", "30"],
    ["resume", "R", "-s", "mine", "--storage", "s3://b"],
    ["resume", "R", "-smine", "--note", "keep"],
    ["eval", "R", "--session=mine", "--greedy"],
    ["bench", "online", "out", "--gpu", "local", "--rounds", "2"],
    ["collect", "out", "--gpu", "local", "--", "--gpu", "seed1"],
    ["storage", "ls", "--gpu", "local", "--storage", "s3://b"],
])
def test_forwarded_command_reparse_has_no_device_dispatch_options(argv: list[str]) -> None:
    from autospire.cli import _dispatch_if_requested, build_parser
    from autospire.cli.common import strip_device_options

    parser = build_parser()
    original = parser.parse_args(argv)
    assert original.gpu is not None or original.session is not None

    stripped = strip_device_options(argv)
    reparsed = parser.parse_args(stripped)
    assert reparsed.gpu is None
    assert reparsed.session is None
    assert reparsed.keep_session is False
    assert reparsed.ref is None
    assert reparsed.max_retries is None
    assert reparsed.retry_delay is None
    assert reparsed.request_timeout is None
    assert _dispatch_if_requested(reparsed, stripped, parser) is None


def test_sync_runtime_revision_verifies_container_source_and_git_replacements(tmp_path: Path) -> None:
    import subprocess

    from autospire.cli.common import compute_source_tree_digest, sync_runtime_revision

    workspace = tmp_path / "AutoSpire"
    (workspace / "src/autospire").mkdir(parents=True)
    (workspace / "src/autospire/__init__.py").write_text("VALUE = 1\n", encoding="utf-8")
    (workspace / "pyproject.toml").write_text('name = "autospire"\n', encoding="utf-8")
    meta_path = tmp_path / "autospire-image-revision.json"
    old_commit = "1" * 40
    meta_path.write_text(
        json.dumps({
            "revision": old_commit,
            "workspace": str(workspace),
            "source_sha256": compute_source_tree_digest(workspace),
        }),
        encoding="utf-8",
    )

    # 1. Unmodified container image uses the verified image revision (ignoring __pycache__).
    (workspace / "src/autospire/__pycache__").mkdir()
    (workspace / "src/autospire/__pycache__/__init__.cpython-314.pyc").write_bytes(b"bytecode")
    env = {"AUTOSPIRE_IMAGE_REVISION": old_commit, "AUTOSPIRE_IMAGE_REVISION_FILE": str(meta_path)}
    assert sync_runtime_revision(env=env, project_root=workspace) == old_commit
    assert env["AUTOSPIRE_REVISION"] == old_commit

    # 2. In-place non-Git replacement (e.g., tarball overwrite) invalidates stale image commit.
    (workspace / "src/autospire/__init__.py").write_text("VALUE = 2\n", encoding="utf-8")
    assert sync_runtime_revision(env=env, project_root=workspace) is None
    assert "AUTOSPIRE_REVISION" not in env

    # 3. In-place Git checkout resolves actual current Git commit rather than stale image build commit.
    git_env = {
        **dict(subprocess.os.environ),
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init", "-q"], cwd=workspace, env=git_env, check=True)
    subprocess.run(["git", "add", "."], cwd=workspace, env=git_env, check=True)
    subprocess.run(["git", "commit", "-q", "-m", "initial"], cwd=workspace, env=git_env, check=True)
    new_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=workspace, text=True).strip()
    assert new_commit != old_commit

    env_with_stale = {
        "AUTOSPIRE_IMAGE_REVISION": old_commit,
        "AUTOSPIRE_IMAGE_REVISION_FILE": str(meta_path),
        "AUTOSPIRE_REVISION": old_commit,
    }
    assert sync_runtime_revision(env=env_with_stale, project_root=workspace) == new_commit
    assert env_with_stale["AUTOSPIRE_REVISION"] == new_commit

    # 4. Non-container explicit AUTOSPIRE_REVISION override is preserved untouched.
    explicit_env = {"AUTOSPIRE_REVISION": "explicit-sha"}
    assert sync_runtime_revision(env=explicit_env, project_root=workspace, metadata_path=tmp_path / "absent.json") == "explicit-sha"
    assert explicit_env["AUTOSPIRE_REVISION"] == "explicit-sha"

    # 5. Dockerfile does not bake sticky AUTOSPIRE_REVISION into runtime ENV,
    # and writes .autospire-container so bootstrap.sh --update recognizes container installs.
    repo_root = Path(__file__).resolve().parents[2]
    dockerfile = (repo_root / "Dockerfile").read_text(encoding="utf-8")
    assert 'AUTOSPIRE_REVISION="${AUTOSPIRE_REVISION}"' not in dockerfile
    assert 'AUTOSPIRE_IMAGE_REVISION="${AUTOSPIRE_REVISION}"' in dockerfile
    assert "AUTOSPIRE_IMAGE_REVISION_FILE=" in dockerfile
    assert ".autospire-container" in dockerfile

    bootstrap_script = repo_root / "scripts/bootstrap.sh"
    container_dir = tmp_path / "container-install"
    (container_dir / "src/autospire").mkdir(parents=True)
    (container_dir / "pyproject.toml").write_text('name = "autospire"\n', encoding="utf-8")
    sentinel = container_dir / "src/autospire/sentinel.py"
    sentinel.write_text("SENTINEL = 'untouched'\n", encoding="utf-8")
    native_hash = container_dir / "vendor/spire-sim/target/campaign/release/.autospire-native-hash"
    native_hash.parent.mkdir(parents=True)
    native_hash.write_text("deadbeef\n", encoding="utf-8")

    # Source bootstrap.sh directly (main is guarded by BASH_SOURCE check, so no top-level installs run).
    def run_bootstrap_fn(snippet: str, env: dict[str, str]) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["bash", "-c", f'source "$BOOTSTRAP_SCRIPT"\n{snippet}'],
            env={**env, "BOOTSTRAP_SCRIPT": str(bootstrap_script)},
            capture_output=True,
            text=True,
        )

    # Even with container revision env vars and a valid native build hash, an unmarked directory must be rejected.
    container_env = {
        **dict(subprocess.os.environ),
        "PROBE_DIR": str(container_dir),
        "AUTOSPIRE_IMAGE_REVISION": old_commit,
        "AUTOSPIRE_IMAGE_REVISION_FILE": str(meta_path),
        "AUTOSPIRE_REVISION": old_commit,
    }
    rejected_fn = run_bootstrap_fn('is_container_install_dir "$PROBE_DIR"', container_env)
    assert rejected_fn.returncode == 1, rejected_fn.stderr

    rejected_update = run_bootstrap_fn('update_existing_install "$PROBE_DIR" main', container_env)
    assert rejected_update.returncode == 1, rejected_update.stderr
    assert "refusing to overwrite" in rejected_update.stderr
    assert sentinel.read_text(encoding="utf-8") == "SENTINEL = 'untouched'\n"

    # A symlinked marker must also be rejected.
    outside_marker = tmp_path / "outside-marker"
    outside_marker.write_text("docker\n", encoding="utf-8")
    (container_dir / ".autospire-container").symlink_to(outside_marker)
    rejected_symlink = run_bootstrap_fn('is_container_install_dir "$PROBE_DIR"', container_env)
    assert rejected_symlink.returncode == 1, rejected_symlink.stderr
    (container_dir / ".autospire-container").unlink()

    # With a regular .autospire-container file in the target directory, it is accepted even without env vars.
    clean_env = {**dict(subprocess.os.environ), "PROBE_DIR": str(container_dir)}
    clean_env.pop("AUTOSPIRE_REVISION", None)
    clean_env.pop("AUTOSPIRE_IMAGE_REVISION", None)
    clean_env.pop("AUTOSPIRE_IMAGE_REVISION_FILE", None)
    (container_dir / ".autospire-container").write_text("docker\n", encoding="utf-8")
    accepted = run_bootstrap_fn('is_container_install_dir "$PROBE_DIR"', clean_env)
    assert accepted.returncode == 0, accepted.stderr


def _write_dummy_readonly_checkpoint(directory: Path, completed_rounds: int = 4) -> Path:
    from autospire.training.checkpoint import save_checkpoint

    meta = save_checkpoint(
        directory,
        completed_rounds,
        model_configuration={"width": 16, "heads": 2, "sceneLayers": "A", "critic": {"layers": 1}},
        vocabulary={"recipeVocabularyID": "v", "tableSize": 4},
        optimizer_configuration={"learningRate": 0.001, "weightDecay": 0.01},
        weights={},
        optimizer_state={},
        optimizer_updates=completed_rounds,
        online_policy_id=f"src:{completed_rounds}",
    )
    (meta.directory / "optimizer.pt").unlink()
    return meta.directory


def test_distill_cli_forwards_teacher_and_overrides_locally(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    teacher_dir = _write_dummy_readonly_checkpoint(tmp_path / "teacher" / "checkpoints", completed_rounds=6)
    training_cfg = tmp_path / "distill.json"
    training_cfg.write_text(json.dumps({
        "rounds": 10,
        "groupsPerRound": 1,
        "groupSize": 2,
        "trainingSeed": 1,
        "learningRate": 0.001,
        "engine": {
            "fork": "vendor/spire-sim", "character": "Ironclad", "ascension": 0,
            "decisionBudget": 100, "timeoutSeconds": 30,
        },
    }))
    model_cfg = tmp_path / "model.yaml"
    model_cfg.write_text("width: 16\nheads: 2\nsceneLayers: A\ncritic: {layers: 1}\n")

    captured: dict[str, object] = {}

    async def distill_online(
        model: Path, training: Path, experiment: Path, *,
        teacher: CheckpointMetadata,
        teacher_source: str | None = None,
        teacher_rollout_rounds: int = 32,
        emit: Callable[[JSONValue], None],
        debug_validation: bool = False,
        checkpoint_store: Path | None = None,
        checkpoint_every_rounds: int | None = None,
        checkpoint_archive_every_rounds: int | None = None,
        run_id: str | None = None,
        mode: str | None = None,
        commit: str | None = None,
        adjustment_note: str | None = None,
    ) -> None:
        del emit, debug_validation, checkpoint_store, checkpoint_every_rounds, checkpoint_archive_every_rounds, commit
        captured.update({
            "model": model,
            "training": training,
            "training_rounds": json.loads(training.read_text())["rounds"],
            "experiment": experiment,
            "teacher_round": teacher.completed_rounds,
            "teacher_source": teacher_source,
            "teacher_rollout_rounds": teacher_rollout_rounds,
            "run_id": run_id,
            "mode": mode,
            "note": adjustment_note,
        })

    distill_mod = ModuleType("autospire.training.distill")
    monkeypatch.setattr(distill_mod, "distill_online", distill_online, raising=False)
    monkeypatch.setitem(sys.modules, distill_mod.__name__, distill_mod)

    exp = tmp_path / "distill-exp"
    rc = main([
        "distill", str(exp),
        "--teacher", str(teacher_dir),
        "--model", str(model_cfg),
        "--training", str(training_cfg),
        "--rounds", "5",
        "--teacher-rollout-rounds", "2",
        "--note", "smoke distill",
    ])
    assert rc == 0
    assert captured["teacher_round"] == 6
    assert captured["teacher_source"] == str(teacher_dir)
    assert captured["teacher_rollout_rounds"] == 2
    assert captured["training_rounds"] == 5
    assert captured["mode"] == "distill"
    assert captured["note"] == "smoke distill"

    # Negative --teacher-rollout-rounds and non-positive --rounds are rejected cleanly.
    assert main([
        "distill", str(tmp_path / "bad-1"),
        "--teacher", str(teacher_dir),
        "--model", str(model_cfg),
        "--training", str(training_cfg),
        "--teacher-rollout-rounds", "-1",
    ]) == 1
    assert "--teacher-rollout-rounds" in capsys.readouterr().err

    assert main([
        "distill", str(tmp_path / "bad-2"),
        "--teacher", str(teacher_dir),
        "--model", str(model_cfg),
        "--training", str(training_cfg),
        "--rounds", "0",
    ]) == 1
    assert "--rounds" in capsys.readouterr().err


def test_distill_cli_dispatches_to_gpu_launcher(monkeypatch: pytest.MonkeyPatch) -> None:
    from autospire import launcher

    dispatched: dict[str, object] = {}

    def fake_dispatch(**kwargs: object) -> int:
        dispatched.update(kwargs)
        return 0

    monkeypatch.setattr(launcher, "dispatch", fake_dispatch)
    rc = main([
        "distill", "v3-distill-exp",
        "--teacher", "v2-teacher-exp",
        "--rounds", "192",
        "--teacher-rollout-rounds", "32",
        "--storage", "s3://autospire",
        "--gpu", "G4",
    ])
    assert rc == 0
    assert dispatched["gpu"] == ("g4",)
    assert dispatched["storage"] == "s3://autospire"
    assert dispatched["command"] == [
        "distill", "v3-distill-exp",
        "--teacher", "v2-teacher-exp",
        "--rounds", "192",
        "--teacher-rollout-rounds", "32",
        "--storage", "s3://autospire",
    ]


def test_train_init_from_cli_and_resume_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    source_dir = _write_dummy_readonly_checkpoint(tmp_path / "distilled" / "checkpoints", completed_rounds=16)
    captured: dict[str, object] = {}

    async def train_online(
        model: Path, training: Path, experiment: Path, *,
        emit: Callable[[JSONValue], None],
        debug_validation: bool = False,
        checkpoint_store: Path | None = None,
        restored: CheckpointMetadata | None = None,
        init_from: CheckpointMetadata | None = None,
        init_from_source: str | None = None,
        checkpoint_every_rounds: int | None = None,
        checkpoint_archive_every_rounds: int | None = None,
        run_id: str | None = None,
        mode: str | None = None,
        commit: str | None = None,
        adjustment_note: str | None = None,
    ) -> None:
        del model, training, emit, debug_validation, checkpoint_store, checkpoint_every_rounds
        del checkpoint_archive_every_rounds, run_id, commit, adjustment_note
        captured.update({
            "experiment": experiment,
            "restored": restored,
            "init_from_round": None if init_from is None else init_from.completed_rounds,
            "init_from_source": init_from_source,
            "mode": mode,
        })

    online = ModuleType("autospire.training.online")
    monkeypatch.setattr(online, "train_online", train_online, raising=False)
    monkeypatch.setitem(sys.modules, online.__name__, online)

    exp = tmp_path / "rl-exp"
    rc = main([
        "train", str(exp),
        "--model", "model.yaml",
        "--training", "training.yaml",
        "--init-from", str(source_dir),
    ])
    assert rc == 0
    assert captured["restored"] is None
    assert captured["init_from_round"] == 16
    assert captured["init_from_source"] == str(source_dir)
    assert captured["mode"] == "train"

    # Existing experiment refuses train --init-from cleanly.
    (exp / "checkpoints").mkdir(parents=True)
    assert main([
        "train", str(exp),
        "--model", "model.yaml",
        "--training", "training.yaml",
        "--init-from", str(source_dir),
    ]) == 1
    assert "Experiment already exists" in capsys.readouterr().err

    # Resume explicitly rejects --init-from at CLI parse time.
    with pytest.raises(SystemExit) as exc:
        main(["resume", str(exp), "--init-from", str(source_dir)])
    assert exc.value.code == 2
    assert "unrecognized arguments: --init-from" in capsys.readouterr().err
