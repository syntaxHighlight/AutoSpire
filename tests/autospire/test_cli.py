import asyncio
import json
import signal
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType

import pytest

from autospire.cli import _run_directory, main
from autospire.config import read_config
from autospire.engine.session import EngineOptions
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
    fields = read_config(Path(__file__).with_name("fixtures") / "rloo.json")
    fork = tmp_path / "fork"
    engine = {
        "fork": str(fork), "character": "Silent", "ascension": 7,
        "decisionBudget": 37, "timeoutSeconds": 45,
    }
    (tmp_path / "training.json").write_text(json.dumps({**fields, "engine": engine}))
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
        assert options.act_pool == "standard_unlocked"
        assert options.timeout == 45
        assert output == archive
        assert list(seeds) == ["CASE01", "CASE02"]
        assert lanes == 1
        assert decision_budget == 37
        assert not debug_validation
        return {"failed_episodes": 0, "completed_episodes": 2}

    monkeypatch.setattr(recipe_collection, "collect_recipe_diagnostic", collect)
    assert main(["--config", str(project), "collect", str(archive), "CASE01", "CASE02"]) == 0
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
    assert main(["--config", str(project), "collect", str(archive), "CASE01"]) == 1
    assert json.loads(capsys.readouterr().out)["failed_episodes"] == 2

    monkeypatch.setenv("AUTOSPIRE_ASCENSION", "not-an-int")
    assert main(["--config", str(project), "collect", str(archive), "CASE01"]) == 1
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
    ) -> None:
        assert checkpoint_store is None and restored is None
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
        "width: 16\nheads: 2\nhistorySlots: 1\nhistoryLayers: 1\nsceneLayers: A | B\ncritic: {}\n"
        "noncombatMapDepth: 3\n"
    )
    monkeypatch.chdir(tmp_path)
    before = set(tmp_path.rglob("*"))

    assert main(["model-info"]) == 0
    output = capsys.readouterr().out
    for field in ("Model", "known parameters", "float32", "Scene encoding", "MinGRU", "Critic"):
        assert field in output
    assert "Visibility · scene-scoped · noncombatMapDepth 3 · norm rmsnorm" in output
    assert set(tmp_path.rglob("*")) == before


def test_model_info_model_override_and_checkpoint_vocabulary(
    tmp_path: Path, capsys: pytest.CaptureFixture[str],
) -> None:
    project = tmp_path / "project.yaml"
    project.write_text("model: missing.yaml\ntraining: missing.yaml\n")
    model = tmp_path / "model.yaml"
    model.write_text("width: 16\nheads: 2\nhistorySlots: 1\nhistoryLayers: 1\nsceneLayers: A | B\ncritic: {}\n")
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    header = json.dumps({"entities.embedding.weight": {"shape": [128, 72]},
                         "critic.enemy_move.weight": {"shape": [17, 72]}}).encode()
    (checkpoint / "model.safetensors").write_bytes(len(header).to_bytes(8, "little") + header)

    assert main(["--config", str(project), "model-info", "--model", str(model),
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

    monkeypatch.delenv("AUTOSPIRE_STORAGE", raising=False)
    monkeypatch.delenv("AUTOSPIRE_DASHBOARD_STORAGE", raising=False)
    events: list[str] = []
    created: list[dict[str, object]] = []

    class FakeBackend:
        def __init__(self, location: storage_mod.StorageLocation) -> None:
            self.location = location

    class FakePublisher:
        def __init__(
            self, backend: FakeBackend, experiment: str, run_id: str, directory: Path, *, display_path: str | None = None,
        ) -> None:
            created.append({
                "bucket": backend.location.bucket,
                "experiment": experiment,
                "directory": directory,
                "display_path": display_path,
            })

        def start(self) -> None:
            events.append("start")

        def notify(self, *, force: bool = False) -> None:
            events.append(f"notify:{force}")

        def close(self) -> None:
            events.append("close")

    async def train_online(
        model: Path, training: Path, experiment: Path, *, emit: Callable[[JSONValue], None], debug_validation: bool,
        checkpoint_store: Path | None, restored: CheckpointMetadata | None,
    ) -> None:
        assert checkpoint_store is None and restored is None
        emit({"type": "rloo_round_committed", "round": 1, "summary": {}})

    online = ModuleType("autospire.training.online")
    monkeypatch.setattr(online, "train_online", train_online, raising=False)
    monkeypatch.setitem(sys.modules, online.__name__, online)
    monkeypatch.setattr(storage_mod, "S3Backend", FakeBackend)
    monkeypatch.setattr(storage_mod, "DashboardPublisher", FakePublisher)

    exp_dir = tmp_path / "local-exp"
    assert main([
        "--dashboard-storage", "s3://panel-bucket",
        "train", str(exp_dir), "--model", "model.yaml", "--training", "training.yaml",
    ]) == 0
    assert created == [{
        "bucket": "panel-bucket",
        "experiment": "local-exp",
        "directory": exp_dir,
        "display_path": str(exp_dir),
    }]
    assert events == ["start", "notify:False", "close"]


def test_bench_passes_decoupled_dashboard_remote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from autospire import benchmark
    from autospire import storage as storage_mod

    monkeypatch.delenv("AUTOSPIRE_STORAGE", raising=False)
    monkeypatch.delenv("AUTOSPIRE_DASHBOARD_STORAGE", raising=False)
    calls: list[dict[str, object]] = []

    class FakeBackend:
        def __init__(self, location: storage_mod.StorageLocation) -> None:
            self.location = location

    def fake_bench(
        argv: Sequence[str] | None = None,
        *,
        project_config: Path = Path("configs/autospire.yaml"),
        emit: Callable[[JSONValue], None] = lambda _: None,
        archive_root: Path | None = None,
        archive_remote: object = None,
        dashboard_remote: object = None,
    ) -> None:
        calls.append({
            "archive_root": archive_root,
            "archive_remote": archive_remote,
            "dashboard_remote": dashboard_remote,
        })

    monkeypatch.setattr(storage_mod, "S3Backend", FakeBackend)
    monkeypatch.setattr(benchmark, "main", fake_bench)

    local_root = tmp_path / "archive"
    assert main(["--storage", str(local_root), "--dashboard-storage", "s3://panel-only", "bench", "online", "b1"]) == 0
    assert calls[-1]["archive_root"] == local_root / "bench"
    assert calls[-1]["archive_remote"] is None
    assert isinstance(calls[-1]["dashboard_remote"], FakeBackend)
    assert calls[-1]["dashboard_remote"].location.bucket == "panel-only"

    assert main(["--storage", "s3://ckpt-only", "--dashboard-storage", "none", "bench", "online", "b2"]) == 0
    assert isinstance(calls[-1]["archive_remote"], FakeBackend)
    assert calls[-1]["archive_remote"].location.bucket == "ckpt-only"
    assert calls[-1]["dashboard_remote"] is None
