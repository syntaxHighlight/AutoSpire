"""Experiment lifecycle subcommands (`train`, `resume`, `distill`, `eval`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from contextlib import ExitStack
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from autospire.cli.common import (
    _run_directory,
    add_config_option,
    add_dashboard_storage_option,
    add_device_options,
    add_storage_option,
    add_upload_interval_options,
    emit,
    environment_integer,
    live_event,
    resolve_storage_backends,
)
from autospire.config import preset_paths
from autospire.json_types import JSONValue
from autospire.runtime import require_free_threaded_runtime
from autospire.training import TRANSIENT_TRAINING_EVENT_TYPES

if TYPE_CHECKING:
    from autospire.storage import S3Backend
    from autospire.training.checkpoint import CheckpointMetadata
    from autospire.training.checkpoint_store import RestoredCheckpoint
    from autospire.training.dashboard_publish import DashboardPublisher
    from autospire.training.publication import CheckpointMirror


def _restore(
    store: Path | S3Backend, name: str, directory: Path, *, purpose: Literal["resume", "eval"] = "resume",
) -> RestoredCheckpoint:
    from autospire.training.checkpoint_store import RestoredCheckpoint, restore_checkpoint, restore_remote_checkpoint

    if isinstance(store, Path):
        restored = RestoredCheckpoint(restore_checkpoint(store, directory), directory)
        source = str(store)
    else:
        restored = restore_remote_checkpoint(store, name, directory, purpose=purpose)
        source = store.target(f"experiments/{name}/checkpoints")
    print(f"Restored round {restored.metadata.completed_rounds} from {source}", file=sys.stderr)
    return restored


_DEFAULT_DISTILL_MODEL = Path("configs/models/scene-l8-d256-v3.yaml")
_DEFAULT_DISTILL_TRAINING = Path("configs/training/distill-v3.yaml")


def _train(
    model: Path, training: Path, directory: Path, mirror: Path | CheckpointMirror | None, debug: bool, *,
    publisher: DashboardPublisher | None = None,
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
    from autospire.training.console import TrainingConsole
    from autospire.training.online import train_online

    json_stdout = not (sys.stdout.isatty() and sys.stderr.isatty())
    send = live_event if os.environ.get("AUTOSPIRE_REVISION") else emit
    with TrainingConsole() as console:
        def report(event: JSONValue) -> None:
            console.handle(event)
            if isinstance(event, dict):
                kind = event.get("type")
                if json_stdout and kind not in TRANSIENT_TRAINING_EVENT_TYPES:
                    send(event)
                if publisher is not None:
                    publisher.notify_event(event)

        extra: dict[str, Any] = {}
        if init_from is not None:
            extra["init_from"] = init_from
            extra["init_from_source"] = init_from_source
        asyncio.run(train_online(
            model, training, directory, emit=report, debug_validation=debug,
            checkpoint_store=mirror, restored=restored,
            checkpoint_every_rounds=checkpoint_every_rounds,
            checkpoint_archive_every_rounds=checkpoint_archive_every_rounds,
            run_id=run_id, mode=mode, commit=commit, adjustment_note=adjustment_note,
            **extra,
        ))


def _distill(
    model: Path, training: Path, directory: Path, mirror: Path | CheckpointMirror | None, debug: bool, *,
    teacher: CheckpointMetadata,
    teacher_source: str | None = None,
    teacher_rollout_rounds: int = 32,
    publisher: DashboardPublisher | None = None,
    checkpoint_every_rounds: int | None = None,
    checkpoint_archive_every_rounds: int | None = None,
    run_id: str | None = None,
    mode: str | None = "distill",
    commit: str | None = None,
    adjustment_note: str | None = None,
) -> None:
    from autospire.training.console import TrainingConsole
    from autospire.training.distill import distill_online

    json_stdout = not (sys.stdout.isatty() and sys.stderr.isatty())
    send = live_event if os.environ.get("AUTOSPIRE_REVISION") else emit
    with TrainingConsole() as console:
        def report(event: JSONValue) -> None:
            console.handle(event)
            if isinstance(event, dict):
                kind = event.get("type")
                if json_stdout and kind not in TRANSIENT_TRAINING_EVENT_TYPES:
                    send(event)
                if publisher is not None:
                    publisher.notify_event(event)

        asyncio.run(distill_online(
            model, training, directory,
            teacher=teacher,
            teacher_source=teacher_source,
            teacher_rollout_rounds=teacher_rollout_rounds,
            emit=report,
            debug_validation=debug,
            checkpoint_store=mirror,
            checkpoint_every_rounds=checkpoint_every_rounds,
            checkpoint_archive_every_rounds=checkpoint_archive_every_rounds,
            run_id=run_id,
            mode=mode,
            commit=commit,
            adjustment_note=adjustment_note,
        ))


def _experiment(args: argparse.Namespace) -> None:
    from autospire.config import read_config
    from autospire.storage import archive_run_to_remote, validate_experiment_name
    from autospire.training.checkpoint import ExperimentLock
    from autospire.training.checkpoint_store import (
        CheckpointStore,
        S3CheckpointStore,
        latest_complete_checkpoint,
        open_readonly_checkpoint,
        remote_experiment_exists,
    )
    from autospire.training.dashboard_publish import DashboardPublisher

    name: str = args.experiment
    directory = _run_directory("train", name)
    mirror: Path | None = args.checkpoint_store
    run_id = f"{args.command}-{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    archive: Path | None = None
    ctx = resolve_storage_backends(args.storage, getattr(args, "dashboard_storage", None))
    storage = ctx.storage
    remote = ctx.archive_remote

    if storage is not None:
        name = validate_experiment_name(name)
        if mirror is not None:
            raise ValueError("--storage already provides a checkpoint store")
        directory = directory.with_name(f"{name}-{run_id}")
        if not storage.is_remote:
            assert ctx.local_root is not None
            base = ctx.local_root / name
            mirror = base / "checkpoints"
            archive = base / "runs" / run_id

    if args.command == "eval":
        from autospire.training.evaluate import evaluate_checkpoint

        # Panel writers use local hard links and directory fsync. Publish ordinary
        # files to mounted storage only once the evaluation is complete.
        output = args.output or (directory if storage else directory / "eval" / run_id)
        remote_output = f"experiments/{name}/eval/{run_id}"
        with ExitStack() as cleanup:
            if remote is not None:
                restored_dir = directory.with_name(f"{directory.name}-ckpt")
                source = _restore(remote, name, restored_dir, purpose="eval")
                cleanup.callback(shutil.rmtree, restored_dir)
                print(f"Evaluation: {remote.target(remote_output)}", file=sys.stderr)
            else:
                source = mirror or directory / "checkpoints"
                print(f"Evaluation: {archive or output}", file=sys.stderr)
            asyncio.run(evaluate_checkpoint(
                source, output, characters=args.character, ascension=args.ascension,
                seed_prefix=args.seed_prefix, count=args.count, emit=emit, greedy=args.greedy,
            ))
            if remote is not None:
                remote.upload_dir(output, remote_output)
            elif archive:
                shutil.copytree(output, archive, copy_function=shutil.copyfile)
        return

    raw_dash = getattr(args, "dashboard_every_rounds", None)
    if raw_dash is None:
        env_dash = environment_integer("AUTOSPIRE_DASHBOARD_EVERY_ROUNDS")
        dashboard_every_rounds = 32 if env_dash is None else env_dash
    else:
        dashboard_every_rounds = int(raw_dash)
    if dashboard_every_rounds < 0:
        raise ValueError("--dashboard-every-rounds must be >= 0")
    raw_ckpt = getattr(args, "checkpoint_every_rounds", None)
    checkpoint_every_rounds: int | None = None if raw_ckpt is None else int(raw_ckpt)
    if checkpoint_every_rounds is not None and checkpoint_every_rounds < 0:
        raise ValueError("--checkpoint-every-rounds must be >= 0")
    raw_archive = getattr(args, "checkpoint_archive_every_rounds", None)
    checkpoint_archive_every_rounds: int | None = None if raw_archive is None else int(raw_archive)
    if checkpoint_archive_every_rounds is not None and checkpoint_archive_every_rounds < 0:
        raise ValueError("--checkpoint-archive-every-rounds must be >= 0")

    metadata: CheckpointMetadata | None = None
    store: Path | None = None if remote is not None else (mirror or directory / "checkpoints")
    # Separate working directories may still refer to the same persistent store.
    if remote is not None:
        lock_key = sha256(remote.target(f"experiments/{name}/checkpoints").encode("utf-8")).hexdigest()
    else:
        assert store is not None
        lock_key = sha256(os.fsencode(store.resolve())).hexdigest()
    lock = ExperimentLock(Path(".local/runtime/locks") / lock_key)

    with ExitStack() as stack:
        stack.enter_context(lock)
        init_from_metadata: CheckpointMetadata | None = None
        init_from_source: str | None = None
        teacher_metadata: CheckpointMetadata | None = None
        teacher_source: str | None = None
        teacher_rollout_rounds = 32
        if args.command == "train":
            already_exists = (
                remote_experiment_exists(remote, name) if remote is not None else (store is not None and store.exists())
            )
            if already_exists or (directory / "checkpoints").exists():
                raise ValueError(f"Experiment already exists. Use resume {name} or choose a new name.")
            paths = preset_paths(args.config, model=args.model, training=args.training)
            model, training = paths["model"], paths["training"]
            raw_init_from = getattr(args, "init_from", None)
            if raw_init_from is not None:
                init_from_source = str(raw_init_from)
                init_from_metadata = stack.enter_context(open_readonly_checkpoint(
                    init_from_source, remote=remote, local_root=ctx.local_root,
                ))
        elif args.command == "distill":
            already_exists = (
                remote_experiment_exists(remote, name) if remote is not None else (store is not None and store.exists())
            )
            if already_exists or (directory / "checkpoints").exists():
                raise ValueError(f"Experiment already exists: {name}. Choose a new experiment name.")
            teacher_rollout_rounds = int(args.teacher_rollout_rounds)
            if teacher_rollout_rounds < 0:
                raise ValueError("--teacher-rollout-rounds must be >= 0")
            model = args.model
            training = args.training
            if args.rounds is not None:
                from autospire.config import TrainingConfig
                from autospire.json_types import write_json

                if int(args.rounds) < 1:
                    raise ValueError("--rounds must be >= 1")
                training_data = dict(read_config(training))
                training_data["rounds"] = int(args.rounds)
                TrainingConfig.from_json(training_data)
                directory.mkdir(parents=True, exist_ok=True)
                training = directory / "training.json"
                write_json(training, training_data, durable=True, overwrite=True, sort_keys=True)
            teacher_source = str(args.teacher)
            teacher_metadata = stack.enter_context(open_readonly_checkpoint(
                teacher_source, remote=remote, local_root=ctx.local_root,
            ))
        elif remote is not None or mirror is not None:
            if directory.exists():
                directory = directory.with_name(f"{directory.name}-{run_id}")
            if remote is not None:
                restored = _restore(remote, name, directory)
            else:
                assert store is not None
                restored = _restore(store, name, directory)
            model, training, metadata = restored.model_path, restored.training_path, restored.metadata
        else:
            assert store is not None
            metadata = latest_complete_checkpoint(store)
            model, training = store / "model.json", store / "training.json"

        if args.command == "resume" and metadata is not None and metadata.experiment_kind == "distill":
            raise ValueError(
                "Cannot resume a distillation experiment with 'autospire resume'; "
                "use 'autospire train <new-experiment> --init-from <source>' to launch RL from its weights."
            )

        sync_training = False
        override_training = getattr(args, "training", None) if args.command == "resume" else None
        override_rounds = getattr(args, "rounds", None) if args.command == "resume" else None
        if args.command == "resume" and (override_training is not None or override_rounds is not None):
            from autospire.config import TrainingConfig
            from autospire.json_types import write_json

            assert metadata is not None
            completed = metadata.completed_rounds
            training_data = dict(read_config(override_training if override_training is not None else training))
            if override_rounds is not None:
                training_data["rounds"] = int(override_rounds)
            validated = TrainingConfig.from_json(training_data)
            if validated.rounds <= completed:
                raise ValueError(
                    f"Target rounds ({validated.rounds}) must be greater than completed rounds ({completed})"
                )
            directory.mkdir(parents=True, exist_ok=True)
            training = directory / "training.json"
            write_json(training, training_data, durable=True, overwrite=True, sort_keys=True)
            sync_training = True

        version = {"commit": os.environ.get("AUTOSPIRE_REVISION"), "mode": args.command, "run": name, "run_id": run_id}
        if remote is not None:
            from autospire.config import integer

            training_fields = read_config(training)
            effective_archive_every = (
                checkpoint_archive_every_rounds
                if checkpoint_archive_every_rounds is not None
                else integer(training_fields, "checkpointArchiveEveryRounds", 512, minimum=0)
            )
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "version.json").write_text(json.dumps(version), encoding="utf-8")
            train_mirror: Path | CheckpointMirror | None = S3CheckpointStore(
                remote, name, training_fields, restored=metadata, sync_training=sync_training,
                archive_every_rounds=effective_archive_every,
            )
        else:
            if archive:
                archive.mkdir(parents=True)
                (archive / "version.json").write_text(json.dumps(version), encoding="utf-8")
            if mirror is not None and sync_training:
                from autospire.config import integer

                training_fields = read_config(training)
                effective_archive_every = (
                    checkpoint_archive_every_rounds
                    if checkpoint_archive_every_rounds is not None
                    else integer(training_fields, "checkpointArchiveEveryRounds", 512, minimum=0)
                )
                train_mirror = CheckpointStore(
                    mirror, directory, training_fields,
                    sync_training=sync_training, archive_every_rounds=effective_archive_every,
                )
            else:
                train_mirror = mirror

        publisher: DashboardPublisher | None = None
        if ctx.dashboard_remote is not None:
            directory.mkdir(parents=True, exist_ok=True)
            exp_label = name if (remote is not None or storage is not None) else (Path(name).name or "train")
            display_path = None if remote is not None else str(archive or directory)
            publisher = DashboardPublisher(
                ctx.dashboard_remote, exp_label, run_id, directory,
                display_path=display_path,
                every_rounds=dashboard_every_rounds,
                seed_existing=(args.command == "resume"),
            )
            publisher.start()
        raw_note = getattr(args, "note", None)
        adjustment_note = raw_note.strip() if isinstance(raw_note, str) and raw_note.strip() else None
        try:
            if args.command == "distill":
                assert teacher_metadata is not None
                _distill(
                    model, training, directory, train_mirror, args.debug_validation,
                    teacher=teacher_metadata,
                    teacher_source=teacher_source,
                    teacher_rollout_rounds=teacher_rollout_rounds,
                    publisher=publisher,
                    checkpoint_every_rounds=checkpoint_every_rounds,
                    checkpoint_archive_every_rounds=checkpoint_archive_every_rounds,
                    run_id=run_id, mode=args.command, commit=os.environ.get("AUTOSPIRE_REVISION"),
                    adjustment_note=adjustment_note,
                )
            else:
                _train(
                    model, training, directory, train_mirror, args.debug_validation,
                    publisher=publisher, restored=metadata,
                    init_from=init_from_metadata, init_from_source=init_from_source,
                    checkpoint_every_rounds=checkpoint_every_rounds,
                    checkpoint_archive_every_rounds=checkpoint_archive_every_rounds,
                    run_id=run_id, mode=args.command, commit=os.environ.get("AUTOSPIRE_REVISION"),
                    adjustment_note=adjustment_note,
                )
        finally:
            if publisher is not None:
                publisher.close()
            if remote is not None:
                archive_run_to_remote(remote, name, run_id, directory)
            elif archive:
                for filename in ("events.jsonl", "gpu-summary.json"):
                    if (directory / filename).is_file():
                        shutil.copyfile(directory / filename, archive / filename)


def _run_export_bootstrap(args: argparse.Namespace) -> int:
    from autospire.training.bootstrap_export import export_bootstrap_dataset
    from autospire.training.checkpoint_store import open_readonly_checkpoint

    require_free_threaded_runtime()
    with ExitStack() as stack:
        ctx = resolve_storage_backends(args.storage, None)
        remote = ctx.archive_remote
        teacher_source = str(args.teacher)
        teacher_meta = stack.enter_context(open_readonly_checkpoint(
            teacher_source,
            remote=remote,
            local_root=ctx.local_root,
        ))
        output_dir = (
            args.output
            if args.output is not None
            else Path(".local/runs/bootstrap") / args.name
        )
        ascensions = tuple(range(args.min_ascension, args.max_ascension + 1))

        def _report_progress(row: dict[str, Any]) -> None:
            print(
                f"[bootstrap] shard {row['shard']}/{row['total_shards']}: "
                f"episodes={row['episodes']} (wins={row['victories']}), "
                f"decisions={row['decisions']}, bytes={row['bytes']:,}, "
                f"total_decisions={row['total_decisions']:,}",
                file=sys.stderr,
                flush=True,
            )

        result = asyncio.run(export_bootstrap_dataset(
            teacher_meta,
            output_dir,
            dataset_name=args.name,
            teacher_source=teacher_source,
            characters=tuple(args.character) if args.character else (
                "Ironclad", "Silent", "Defect", "Regent", "Necrobinder", "Fool",
            ),
            ascensions=ascensions,
            episodes_per_pair=args.episodes_per_pair,
            shard_size=args.shard_size,
            concurrency=args.concurrency,
            batch_width=args.batch_width,
            score_batch_size=args.score_batch_size,
            seed_prefix=args.seed_prefix,
            greedy=args.greedy,
            s3_store=remote,
            verify_first_shard=not args.no_verify,
            progress_cb=_report_progress,
        ))
        emit({
            "type": "bootstrap_exported",
            "name": args.name,
            "output_dir": str(result.output_dir),
            "remote_target": result.remote_target,
            "episodes": result.manifest.episodes,
            "decisions": result.manifest.decisions,
            "victories": result.victories,
            "skipped_episodes": result.skipped_episodes,
            "shards": len(result.manifest.shards),
            "bytes": sum(s.bytes for s in result.manifest.shards),
        })
    return 0


def _run_experiment(args: argparse.Namespace) -> int:
    require_free_threaded_runtime()
    _experiment(args)
    return 0


def register(subparsers: Any) -> None:
    train = subparsers.add_parser("train", help="start a new online training experiment", allow_abbrev=False)
    resume = subparsers.add_parser(
        "resume", help="continue the latest checkpoint with its saved configuration", allow_abbrev=False,
    )
    distill = subparsers.add_parser(
        "distill", help="distill a frozen teacher checkpoint into a new student experiment", allow_abbrev=False,
    )
    evaluate = subparsers.add_parser(
        "eval", help="evaluate the latest complete checkpoint on fixed openings", allow_abbrev=False,
    )
    for subcommand in (train, resume, distill, evaluate):
        subcommand.add_argument("experiment", help="experiment name or local directory")
        subcommand.add_argument("--checkpoint-store", type=Path, help="external checkpoint directory for cross-machine runs")
        add_storage_option(subcommand)
        add_device_options(subcommand)
        subcommand.set_defaults(handler=_run_experiment)
    for subcommand in (train, resume, distill):
        subcommand.add_argument("--debug-validation", action="store_true", help="enable deep consistency and behavior logP checks")
        subcommand.add_argument("--note", type=str, help="adjustment note recorded in training events and dashboard changelog")
        add_dashboard_storage_option(subcommand)
        add_upload_interval_options(subcommand)
    add_config_option(train)
    train.add_argument("--model", type=Path, help="override the project model configuration")
    train.add_argument("--training", type=Path, help="override the project training configuration")
    train.add_argument(
        "--init-from", type=str,
        help="initialize model weights and curriculum from a local or S3 checkpoint (starts fresh RL at round 0)",
    )
    resume.add_argument("--training", type=Path, help="override the saved training configuration when resuming")
    resume.add_argument(
        "--rounds", type=int,
        help="override target total rounds when resuming (must exceed completed rounds)",
    )
    distill.add_argument(
        "--teacher", type=str, required=True,
        help="frozen teacher checkpoint path, round-N directory, or experiment name (resolved via --storage)",
    )
    distill.add_argument(
        "--model", type=Path, default=_DEFAULT_DISTILL_MODEL,
        help=f"student model configuration (default: {_DEFAULT_DISTILL_MODEL})",
    )
    distill.add_argument(
        "--training", type=Path, default=_DEFAULT_DISTILL_TRAINING,
        help=f"distillation training configuration (default: {_DEFAULT_DISTILL_TRAINING})",
    )
    distill.add_argument("--rounds", type=int, help="override total distillation rounds")
    distill.add_argument(
        "--teacher-rollout-rounds", type=int, default=32,
        help="number of initial rounds collected by the frozen teacher before switching to student DAgger (default: 32)",
    )
    evaluate.add_argument("--output", type=Path, help="new results directory, defaults to a fresh evaluation run")
    evaluate.add_argument("--character", action="append", help="repeat for multiple characters (default: training roster)")
    evaluate.add_argument("--ascension", type=int, choices=range(11), default=0)
    evaluate.add_argument("--seed-prefix", default="AUTOSPIRE-EVAL-", help="held-out seed prefix (default: AUTOSPIRE-EVAL-)")
    evaluate.add_argument("--count", type=int, default=32, help="seeds per character (default: 32)")
    evaluate.add_argument("--greedy", action="store_true", help="choose the highest-probability action at each decision")

    export_bs = subparsers.add_parser(
        "export-bootstrap",
        help="export architecture-agnostic offline soft-label bootstrap shards from a frozen teacher",
        allow_abbrev=False,
    )
    export_bs.add_argument("name", help="bootstrap dataset name (written to .local/runs/bootstrap/<name> and s3 bootstrap/<name>)")
    export_bs.add_argument("--teacher", type=str, required=True, help="frozen teacher path, round-N dir, or S3 experiment name")
    export_bs.add_argument("--output", type=Path, help="override local output directory")
    export_bs.add_argument("--character", action="append", help="repeat for specific characters (default: all 6)")
    export_bs.add_argument("--min-ascension", type=int, choices=range(11), default=0)
    export_bs.add_argument("--max-ascension", type=int, choices=range(10), default=9)
    export_bs.add_argument("--episodes-per-pair", type=int, default=60, help="episodes per (character, ascension) pair (default: 60)")
    export_bs.add_argument("--shard-size", type=int, default=256, help="episodes per shard (default: 256)")
    export_bs.add_argument("--concurrency", type=int, default=128, help="concurrent Rust episodes (default: 128)")
    export_bs.add_argument("--batch-width", type=int, default=64, help="teacher sampling batch width (default: 64)")
    export_bs.add_argument("--score-batch-size", type=int, default=2048, help="decisions per teacher scoring batch (default: 2048)")
    export_bs.add_argument("--seed-prefix", default="bootstrap-v1", help="deterministic seed prefix (default: bootstrap-v1)")
    export_bs.add_argument("--greedy", action="store_true", help="sample teacher greedily instead of stochastically")
    export_bs.add_argument("--no-verify", action="store_true", help="skip deterministic replay check on shard 0")
    add_storage_option(export_bs)
    add_device_options(export_bs)
    export_bs.set_defaults(handler=_run_export_bootstrap)
