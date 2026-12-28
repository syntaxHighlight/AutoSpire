"""CLI parsing, event wiring, and end-to-end handoff tests for `autospire bootstrap`."""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import pytest
import torch

from autospire.cli import build_parser, main
from autospire.cli.common import strip_device_options
from autospire.config import (
    DEFAULT_CHARACTER_EXPERT_CHARACTERS,
    CriticConfig,
    EngineConfig,
    ModelConfig,
    OptimizerConfig,
    TrainingConfig,
)
from autospire.engine import EngineOptions, critic_move_vocabulary
from autospire.engine.training_vocabulary import numeric_symbol_ids, vocabulary_symbols
from autospire.json_types import JSONValue
from autospire.rollouts import recipe_collection
from autospire.torch_model.recipe_runtime import recipe_policy
from autospire.training import DASHBOARD_EVENT_TYPES, TRANSIENT_TRAINING_EVENT_TYPES
from autospire.training.bootstrap import BootstrapConfig
from autospire.training.bootstrap_export import export_bootstrap_dataset
from autospire.training.checkpoint import (
    CheckpointMetadata,
    load_checkpoint_weights,
    save_checkpoint,
    verify_checkpoint_compatibility,
    verify_checkpoint_tensors,
)
from autospire.training.online_runtime import _initial_training_state
from autospire.training.optimizing import make_optimizer
from autospire.training.publication import PolicyVersion


def _export_mini_dataset(tmp_path: Path, *, seed_prefix: str, subdir: str) -> tuple[Path, ModelConfig]:
    engine = EngineOptions.from_config(EngineConfig(
        fork="vendor/spire-sim",
        character="Ironclad",
        decision_budget=250,
        timeout_seconds=30.0,
    ))
    model_cfg = ModelConfig(
        width=32,
        heads=2,
        scene_schedule="A",
        precision="float32",
        critic=CriticConfig(layers=1, readout_layers=1),
    )

    async def _run() -> Path:
        async with recipe_collection.RecipeCollector(engine, concurrency=2) as collector:
            vocab = recipe_collection.recipe_vocabulary(await collector.load_catalog())

        move_id, move_count = critic_move_vocabulary(vocab)
        torch.manual_seed(17)
        teacher = recipe_policy(
            vocab.table_size,
            model_cfg,
            critic_move_count=move_count,
            device=torch.device("cpu"),
            numeric_symbol_ids=numeric_symbol_ids(vocab.message),
        )
        opt_cfg = OptimizerConfig(learning_rate=1e-3, weight_decay=0.0)
        opt = make_optimizer(teacher, opt_cfg)
        meta = save_checkpoint(
            tmp_path / f"{subdir}-teacher",
            0,
            model_configuration=model_cfg.to_json(),
            vocabulary={
                "recipeVocabularyID": vocab.message.vocabulary_id,
                "tableSize": vocab.table_size,
                "criticMoveVocabularyID": move_id,
                "criticMoveCount": move_count,
                "symbols": list(vocabulary_symbols(vocab.message)),
                "moves": list(vocab.message.moves),
            },
            optimizer_configuration=opt_cfg.to_json(),
            weights=teacher.state_dict(),
            optimizer_state=opt.state_views(),
            online_policy_id=f"teacher-{subdir}",
        )
        out_dir = tmp_path / subdir
        await export_bootstrap_dataset(
            meta,
            out_dir,
            dataset_name=subdir,
            teacher_source="local-mini-teacher",
            characters=("IRONCLAD",),
            ascensions=(0,),
            episodes_per_pair=1,
            shard_size=4,
            concurrency=2,
            batch_width=2,
            score_batch_size=32,
            seed_prefix=seed_prefix,
            decision_budget=250,
            timeout_seconds=30.0,
            verify_first_shard=True,
            device=torch.device("cpu"),
        )
        return out_dir

    return asyncio.run(_run()), model_cfg


def test_bootstrap_cli_parser_and_dashboard_event_wiring() -> None:
    parser = build_parser()
    args = parser.parse_args(["bootstrap", "v4-bs", "--dataset", "ds1", "--dataset", "ds2", "--epochs", "2"])
    assert args.command == "bootstrap"
    assert args.experiment == "v4-bs"
    assert args.dataset == ["ds1", "ds2"]
    assert args.model == Path("configs/models/scene-l8-d256-v4.yaml")
    assert args.epochs == 2
    assert args.lr == pytest.approx(0.001)
    assert args.combat_policy_share == pytest.approx(0.65)
    assert args.microbatch_decisions == 512
    assert args.batch_decisions == 4096
    assert args.report_every_shards == 5
    assert args.init_curriculum_ascension is None
    assert args.debug_validation is False
    assert args.note is None

    full_argv = [
        "bootstrap", "v4-bs-full",
        "--dataset", "v2-r8192-a0a9-2400",
        "--dataset", "v2-r8192-a0a9-9600",
        "--model", "configs/models/scene-l8-d256-v4.yaml",
        "--epochs", "3",
        "--lr", "0.0005",
        "--combat-policy-share", "0.7",
        "--microbatch-decisions", "256",
        "--batch-decisions", "2048",
        "--report-every-shards", "10",
        "--init-curriculum-ascension", "5",
        "--debug-validation",
        "--note", "multi-corpus warmup",
        "--storage", "s3://autospire",
        "--dashboard-storage", "s3://dash",
        "--gpu", "L4",
    ]
    full = parser.parse_args(full_argv)
    assert full.epochs == 3
    assert full.lr == pytest.approx(0.0005)
    assert full.combat_policy_share == pytest.approx(0.7)
    assert full.microbatch_decisions == 256
    assert full.batch_decisions == 2048
    assert full.report_every_shards == 10
    assert full.init_curriculum_ascension == 5
    assert full.debug_validation is True
    assert full.note == "multi-corpus warmup"
    assert full.storage == "s3://autospire"
    assert full.dashboard_storage == "s3://dash"
    assert full.gpu is not None

    stripped = strip_device_options(full_argv)
    reparsed = parser.parse_args(stripped)
    assert reparsed.gpu is None
    assert reparsed.dataset == ["v2-r8192-a0a9-2400", "v2-r8192-a0a9-9600"]

    # Missing required --dataset or abbreviated option fails cleanly.
    for bad in (["bootstrap", "v4-bs"], ["bootstrap", "v4-bs", "--dataset", "ds1", "--ep", "2"]):
        with pytest.raises(SystemExit) as exc:
            parser.parse_args(bad)
        assert exc.value.code == 2

    # Bootstrap lifecycle events must be persistent dashboard events and never transient.
    for event_type in ("bootstrap_started", "bootstrap_epoch_committed", "bootstrap_completed"):
        assert event_type in DASHBOARD_EVENT_TYPES
        assert event_type not in TRANSIENT_TRAINING_EVENT_TYPES


def test_bootstrap_cli_end_to_end_export_bootstrap_and_train_init_from(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("AUTOSPIRE_STORAGE", raising=False)
    monkeypatch.delenv("AUTOSPIRE_DASHBOARD_STORAGE", raising=False)
    monkeypatch.delenv("AUTOSPIRE_REVISION", raising=False)

    ds1, model_cfg = _export_mini_dataset(tmp_path, seed_prefix="BS-CLI-1", subdir="ds1")
    ds2, _ = _export_mini_dataset(tmp_path, seed_prefix="BS-CLI-2", subdir="ds2")

    model_path = tmp_path / "model.json"
    model_path.write_text(json.dumps(model_cfg.to_json()), encoding="utf-8")
    training_cfg_json = {
        "rounds": 4,
        "groupsPerRound": 1,
        "groupSize": 2,
        "rolloutConcurrency": 2,
        "trainingSeed": 1,
        "learningRate": 0.0005,
        "rolloutCharacters": list(DEFAULT_CHARACTER_EXPERT_CHARACTERS),
        "curriculum": {
            "maxAscension": 10,
            "promotionWinRate": 0.5,
            "consecutivePasses": 2,
        },
        "engine": {
            "fork": "vendor/spire-sim",
            "character": "Ironclad",
            "ascension": 0,
            "decisionBudget": 250,
            "timeoutSeconds": 30,
        },
        "evaluation": {
            "everyRounds": 2,
            "greedy": True,
            "seeds": {"prefix": "eval", "count": 4},
        },
    }
    training_path = tmp_path / "training.json"
    training_path.write_text(json.dumps(training_cfg_json), encoding="utf-8")

    # Force CPU device inside bootstrap_online and keep run dirs inside tmp_path.
    import autospire.cli.experiment as experiment_mod
    import autospire.training.bootstrap as bootstrap_mod

    monkeypatch.setattr(bootstrap_mod, "default_device", lambda: torch.device("cpu"))
    monkeypatch.setattr(
        experiment_mod, "_run_directory",
        lambda category, value: tmp_path / "runs" / category / value if Path(value).name == value else Path(value),
    )

    storage_root = tmp_path / "persistent-store"
    rc = main([
        "bootstrap", "v4-bs",
        "--dataset", str(ds1),
        "--dataset", str(ds2),
        "--model", str(model_path),
        "--epochs", "2",
        "--lr", "0.003",
        "--combat-policy-share", "0.65",
        "--microbatch-decisions", "32",
        "--batch-decisions", "64",
        "--init-curriculum-ascension", "4",
        "--debug-validation",
        "--note", "e2e-cli",
        "--storage", str(storage_root),
    ])
    assert rc == 0
    out_events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert [ev["type"] for ev in out_events] == [
        "bootstrap_started",
        "bootstrap_epoch_committed",
        "bootstrap_epoch_committed",
        "bootstrap_completed",
    ]
    assert out_events[0]["datasets"] == [str(ds1), str(ds2)]
    assert out_events[0]["episodes"] == 2

    # Mirrored v6 checkpoint exists under persistent storage with experimentKind="bootstrap" and curriculum.
    ckpt_round = storage_root / "v4-bs" / "checkpoints" / "round-2"
    manifest = json.loads((ckpt_round / "checkpoint.json").read_text(encoding="utf-8"))
    assert manifest["format"] == "autospire-checkpoint-v6"
    assert manifest["experimentKind"] == "bootstrap"
    assert manifest["archived"] is True
    assert set(manifest["curriculum_state"]["progress"].keys()) == set(DEFAULT_CHARACTER_EXPERT_CHARACTERS)
    assert all(entry["ascension"] == 4 for entry in manifest["curriculum_state"]["progress"].values())

    # Archived run directory retains version.json (including note) and events.jsonl.
    archived_runs = list((storage_root / "v4-bs" / "runs").iterdir())
    assert len(archived_runs) == 1
    assert json.loads((archived_runs[0] / "version.json").read_text(encoding="utf-8"))["note"] == "e2e-cli"
    assert (archived_runs[0] / "events.jsonl").is_file()

    # Duplicate bootstrap experiment name is refused cleanly.
    assert main([
        "bootstrap", "v4-bs",
        "--dataset", str(ds1),
        "--model", str(model_path),
        "--storage", str(storage_root),
    ]) == 1
    assert "Experiment already exists" in capsys.readouterr().err

    # Hand off to `autospire train v4-rl --init-from v4-bs --storage <storage_root>`.
    captured: dict[str, object] = {}

    async def fake_train_online(
        model: Path, training: Path, experiment: Path, *,
        emit: Callable[[JSONValue], None],
        debug_validation: bool = False,
        checkpoint_store: object = None,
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
        del emit, debug_validation, checkpoint_store, checkpoint_every_rounds
        del checkpoint_archive_every_rounds, run_id, commit, adjustment_note
        captured.update({
            "model": model,
            "training": training,
            "experiment": experiment,
            "restored": restored,
            "init_from": init_from,
            "init_from_source": init_from_source,
            "mode": mode,
        })

    online_mod = ModuleType("autospire.training.online")
    monkeypatch.setattr(online_mod, "train_online", fake_train_online, raising=False)
    monkeypatch.setitem(sys.modules, online_mod.__name__, online_mod)

    rc_train = main([
        "train", "v4-rl",
        "--model", str(model_path),
        "--training", str(training_path),
        "--init-from", "v4-bs",
        "--storage", str(storage_root),
    ])
    assert rc_train == 0
    init_meta = captured["init_from"]
    assert isinstance(init_meta, CheckpointMetadata)
    assert captured["restored"] is None
    assert captured["init_from_source"] == "v4-bs"
    assert init_meta.format == "autospire-checkpoint-v6"
    assert init_meta.experiment_kind == "bootstrap"
    assert init_meta.completed_rounds == 2

    # Verify full V4 weight + curriculum inheritance from the bootstrap checkpoint.
    verify_checkpoint_compatibility(init_meta, model_configuration=model_cfg.to_json())
    weights = load_checkpoint_weights(init_meta)
    table_size = int(init_meta.vocabulary["tableSize"])  # ty: ignore[invalid-argument-type]
    move_count = int(init_meta.vocabulary["criticMoveCount"])  # ty: ignore[invalid-argument-type]
    student = recipe_policy(table_size, model_cfg, critic_move_count=move_count, device=torch.device("cpu"))
    verify_checkpoint_tensors(weights, student.state_dict())
    student.load_weights(weights)

    training_cfg = TrainingConfig.from_json(training_cfg_json)
    rl_state = _initial_training_state(PolicyVersion(0, 0, "p0"), None, training_cfg, None, init_from=init_meta)
    assert rl_state.curriculum is not None
    inherited_progress = rl_state.curriculum.to_json()["progress"]
    assert isinstance(inherited_progress, dict)
    assert set(inherited_progress.keys()) == set(DEFAULT_CHARACTER_EXPERT_CHARACTERS)
    assert all(
        isinstance(entry, dict) and entry.get("ascension") == 4
        for entry in inherited_progress.values()
    )


def test_bootstrap_cli_wires_s3_mirror_dashboard_publisher_and_live_events(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from autospire import storage as storage_mod
    from autospire import storage_watch as storage_watch_mod
    from autospire.training import bootstrap as bootstrap_mod
    from autospire.training import checkpoint_store as store_mod
    from autospire.training import dashboard_publish as publish_mod

    monkeypatch.setenv("AUTOSPIRE_REVISION", "deadbeef")
    monkeypatch.chdir(tmp_path)

    notified: list[str] = []
    archived: list[tuple[str, str]] = []
    seen_call: dict[str, object] = {}

    class FakeS3Backend:
        def __init__(self, location: storage_mod.StorageLocation) -> None:
            self.location = location

        def target(self, relpath: str = "") -> str:
            return f"s3://autospire/{relpath}"

    class FakeS3CheckpointStore:
        def __init__(
            self, backend: FakeS3Backend, experiment: str, training: dict[str, object], *, archive_every_rounds: int = 0,
        ) -> None:
            self.backend = backend
            self.experiment = experiment
            self.training = training
            self.archive_every_rounds = archive_every_rounds

    class FakePublisher:
        def __init__(
            self, backend: FakeS3Backend, experiment: str, run_id: str, directory: Path, *,
            display_path: str | None = None, every_rounds: int = 1, seed_existing: bool = False,
        ) -> None:
            self.started = False
            self.closed = False
            seen_call["publisher"] = self
            seen_call["publisher_experiment"] = experiment
            seen_call["publisher_seed_existing"] = seed_existing

        def start(self) -> None:
            self.started = True

        def notify_event(self, event: dict[str, object]) -> None:
            notified.append(str(event.get("type")))

        def close(self) -> None:
            self.closed = True

    def fake_bootstrap_online(
        model_source: Path, datasets: list[str], experiment: Path, *,
        config: BootstrapConfig, emit: Callable[[JSONValue], None],
        s3_store: object, checkpoint_mirror: object,
        curriculum_state: object, debug_validation: bool,
    ) -> None:
        seen_call.update({
            "model_source": model_source,
            "datasets": list(datasets),
            "experiment": experiment,
            "config": config,
            "s3_store": s3_store,
            "checkpoint_mirror": checkpoint_mirror,
            "curriculum_state": curriculum_state,
            "debug_validation": debug_validation,
        })
        emit({"type": "bootstrap_started", "epochs": config.epochs})
        emit({"type": "bootstrap_epoch_committed", "epoch": 1, "bootstrap_policy_kl": 0.42})
        emit({"type": "bootstrap_completed", "epochs": config.epochs})

    monkeypatch.setattr(storage_mod, "S3Backend", FakeS3Backend)
    monkeypatch.setattr(storage_watch_mod, "archive_run_to_remote", lambda b, exp, rid, d: archived.append((exp, rid)))
    monkeypatch.setattr(store_mod, "remote_experiment_exists", lambda b, exp: False)
    monkeypatch.setattr(store_mod, "S3CheckpointStore", FakeS3CheckpointStore)
    monkeypatch.setattr(publish_mod, "DashboardPublisher", FakePublisher)
    monkeypatch.setattr(bootstrap_mod, "bootstrap_online", fake_bootstrap_online)

    rc = main([
        "bootstrap", "v4-s3-bs",
        "--dataset", "v2-r8192-a0a9-2400",
        "--dataset", "v2-r8192-a0a9-9600",
        "--epochs", "2",
        "--init-curriculum-ascension", "6",
        "--storage", "s3://autospire",
    ])
    assert rc == 0
    assert seen_call["datasets"] == ["v2-r8192-a0a9-2400", "v2-r8192-a0a9-9600"]
    assert isinstance(seen_call["s3_store"], FakeS3Backend)
    assert isinstance(seen_call["checkpoint_mirror"], FakeS3CheckpointStore)
    assert seen_call["publisher_experiment"] == "v4-s3-bs"
    assert seen_call["publisher_seed_existing"] is False
    publisher = seen_call["publisher"]
    assert isinstance(publisher, FakePublisher)
    assert publisher.started is True
    assert publisher.closed is True
    assert notified == ["bootstrap_started", "bootstrap_epoch_committed", "bootstrap_completed"]
    assert len(archived) == 1 and archived[0][0] == "v4-s3-bs"

    # Under AUTOSPIRE_REVISION, live_event still emits all bootstrap lifecycle events.
    emitted = [json.loads(line)["type"] for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert emitted == ["bootstrap_started", "bootstrap_epoch_committed", "bootstrap_completed"]


def test_resume_rejects_bootstrap_checkpoint_even_with_training_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from autospire.cli import experiment as exp_cli

    monkeypatch.setattr(exp_cli, "require_free_threaded_runtime", lambda: None)
    monkeypatch.setenv("AUTOSPIRE_DEVICE", "cpu")
    exp_dir = tmp_path / "bs-no-resume"
    ckpt_dir = exp_dir / "checkpoints"
    model_cfg = ModelConfig(width=16, heads=2, scene_schedule="A", precision="float32", critic=CriticConfig(layers=1))
    vocab_meta = {
        "recipeVocabularyID": "v",
        "tableSize": 8,
        "criticMoveVocabularyID": "m",
        "criticMoveCount": 1,
        "symbols": ["a"],
        "moves": ["m0"],
    }
    save_checkpoint(
        ckpt_dir, 2,
        model_configuration=model_cfg.to_json(),
        vocabulary=vocab_meta,
        optimizer_configuration=OptimizerConfig(learning_rate=1e-3, weight_decay=0.0).to_json(),
        weights={"w": torch.zeros(1)},
        optimizer_state={},
        online_policy_id="bootstrap:2:4",
        experiment_kind="bootstrap",
        training_configuration=BootstrapConfig(epochs=2).to_json(),
    )
    (ckpt_dir / "model.json").write_text(json.dumps(model_cfg.to_json()), encoding="utf-8")
    override_training = Path("configs/training/rloo-64x4-g4-v4.yaml")

    assert main(["resume", str(exp_dir)]) != 0
    err1 = capsys.readouterr().err
    assert "Cannot resume bootstrap experiment" in err1 and "--init-from" in err1

    assert main(["resume", str(exp_dir), "--training", str(override_training)]) != 0
    err2 = capsys.readouterr().err
    assert "Cannot resume bootstrap experiment" in err2 and "--init-from" in err2
