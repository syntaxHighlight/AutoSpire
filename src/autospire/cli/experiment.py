"""Experiment lifecycle subcommands (`train`, `resume`, `eval`, `export-bootstrap`, `bootstrap`)."""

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


def _train(
    model: Path, training: Path, directory: Path, mirror: Path | CheckpointMirror | None, debug: bool, *,
    publisher: DashboardPublisher | None = None,
    restored: CheckpointMetadata | None = None,
    init_from: CheckpointMetadata | None = None,
    init_from_source: str | None = None,
    init_curriculum_ascension: int | None = None,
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
        if init_curriculum_ascension is not None:
            extra["init_curriculum_ascension"] = init_curriculum_ascension
        asyncio.run(train_online(
            model, training, directory, emit=report, debug_validation=debug,
            checkpoint_store=mirror, restored=restored,
            checkpoint_every_rounds=checkpoint_every_rounds,
            checkpoint_archive_every_rounds=checkpoint_archive_every_rounds,
            run_id=run_id, mode=mode, commit=commit, adjustment_note=adjustment_note,
            **extra,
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
            raw_critic_warmup = getattr(args, "critic_warmup_rounds", None)
            if raw_critic_warmup is not None or (raw_init_from is not None and training.is_file()):
                from autospire.config import TrainingConfig
                from autospire.json_types import write_json

                training_data = dict(read_config(training))
                if raw_critic_warmup is not None:
                    training_data["criticWarmupRounds"] = int(raw_critic_warmup)
                elif "criticWarmupRounds" not in training_data:
                    training_data["criticWarmupRounds"] = 8
                TrainingConfig.from_json(training_data)
                directory.mkdir(parents=True, exist_ok=True)
                training = directory / "training.json"
                write_json(training, training_data, durable=True, overwrite=True, sort_keys=True)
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

        if args.command == "resume" and metadata is not None and metadata.experiment_kind == "bootstrap":
            raise ValueError(
                f"Cannot resume bootstrap experiment '{name}'. "
                "Start RL from this checkpoint with `autospire train <new-experiment> --init-from <source>`."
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
                else integer(training_fields, "checkpointArchiveEveryRounds", 1024, minimum=0)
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
                    else integer(training_fields, "checkpointArchiveEveryRounds", 1024, minimum=0)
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
        raw_init_asc = getattr(args, "init_curriculum_ascension", None) if args.command == "train" else None
        try:
            _train(
                model, training, directory, train_mirror, args.debug_validation,
                publisher=publisher, restored=metadata,
                init_from=init_from_metadata, init_from_source=init_from_source,
                init_curriculum_ascension=raw_init_asc,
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


def _bootstrap(args: argparse.Namespace) -> None:
    from autospire.config import DEFAULT_CHARACTER_EXPERT_CHARACTERS
    from autospire.storage import archive_run_to_remote, validate_experiment_name
    from autospire.training.bootstrap import BootstrapConfig, bootstrap_online, initial_curriculum_state
    from autospire.training.checkpoint import ExperimentLock
    from autospire.training.checkpoint_store import (
        CheckpointStore,
        S3CheckpointStore,
        remote_experiment_exists,
    )
    from autospire.training.console import TrainingConsole
    from autospire.training.dashboard_publish import DashboardPublisher

    name: str = args.experiment
    directory = _run_directory("train", name)
    run_id = f"bootstrap-{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    archive: Path | None = None
    mirror_dir: Path | None = None
    ctx = resolve_storage_backends(args.storage, getattr(args, "dashboard_storage", None))
    storage = ctx.storage
    remote = ctx.archive_remote

    if storage is not None:
        name = validate_experiment_name(name)
        directory = directory.with_name(f"{name}-{run_id}")
        if not storage.is_remote:
            assert ctx.local_root is not None
            base = ctx.local_root / name
            mirror_dir = base / "checkpoints"
            archive = base / "runs" / run_id

    store: Path | None = None if remote is not None else (mirror_dir or directory / "checkpoints")
    if remote is not None:
        lock_key = sha256(remote.target(f"experiments/{name}/checkpoints").encode("utf-8")).hexdigest()
    else:
        assert store is not None
        lock_key = sha256(os.fsencode(store.resolve())).hexdigest()
    lock = ExperimentLock(Path(".local/runtime/locks") / lock_key)

    config = BootstrapConfig(
        epochs=args.epochs,
        learning_rate=args.lr,
        combat_policy_share=args.combat_policy_share,
        microbatch_decisions=args.microbatch_decisions,
        batch_decisions=args.batch_decisions,
        report_every_shards=args.report_every_shards,
    )
    curriculum_state = (
        initial_curriculum_state({ch: args.init_curriculum_ascension for ch in DEFAULT_CHARACTER_EXPERT_CHARACTERS})
        if args.init_curriculum_ascension is not None
        else None
    )
    raw_note = getattr(args, "note", None)
    adjustment_note = raw_note.strip() if isinstance(raw_note, str) and raw_note.strip() else None

    with lock:
        already_exists = (
            remote_experiment_exists(remote, name) if remote is not None else (store is not None and store.exists())
        )
        if already_exists or (directory / "checkpoints").exists():
            raise ValueError(f"Experiment already exists: {name}. Choose a new name.")

        version: dict[str, Any] = {
            "commit": os.environ.get("AUTOSPIRE_REVISION"),
            "mode": "bootstrap",
            "run": name,
            "run_id": run_id,
            **({"note": adjustment_note} if adjustment_note is not None else {}),
        }
        checkpoint_mirror: CheckpointMirror | None = None
        if remote is not None:
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "version.json").write_text(json.dumps(version), encoding="utf-8")
            checkpoint_mirror = S3CheckpointStore(remote, name, config.to_json(), archive_every_rounds=0)
        else:
            if archive is not None:
                archive.mkdir(parents=True)
                (archive / "version.json").write_text(json.dumps(version), encoding="utf-8")
            if mirror_dir is not None:
                checkpoint_mirror = CheckpointStore(mirror_dir, directory, config.to_json())
            elif adjustment_note is not None:
                directory.mkdir(parents=True, exist_ok=True)
                (directory / "version.json").write_text(json.dumps(version), encoding="utf-8")

        publisher: DashboardPublisher | None = None
        if ctx.dashboard_remote is not None:
            directory.mkdir(parents=True, exist_ok=True)
            exp_label = name if (remote is not None or storage is not None) else (Path(name).name or "bootstrap")
            display_path = None if remote is not None else str(archive or directory)
            publisher = DashboardPublisher(
                ctx.dashboard_remote, exp_label, run_id, directory,
                display_path=display_path,
                every_rounds=1,
                seed_existing=False,
            )
            publisher.start()

        json_stdout = not (sys.stdout.isatty() and sys.stderr.isatty())
        send = live_event if os.environ.get("AUTOSPIRE_REVISION") else emit
        try:
            with TrainingConsole() as console:
                def report(event: JSONValue) -> None:
                    console.handle(event)
                    if isinstance(event, dict):
                        kind = event.get("type")
                        if json_stdout and kind not in TRANSIENT_TRAINING_EVENT_TYPES:
                            send(event)
                        if publisher is not None:
                            publisher.notify_event(event)

                bootstrap_online(
                    args.model,
                    args.dataset,
                    directory,
                    config=config,
                    emit=report,
                    s3_store=remote,
                    checkpoint_mirror=checkpoint_mirror,
                    curriculum_state=curriculum_state,
                    debug_validation=args.debug_validation,
                )
        finally:
            if publisher is not None:
                publisher.close()
            if remote is not None:
                archive_run_to_remote(remote, name, run_id, directory)
            elif archive is not None:
                for filename in ("events.jsonl", "gpu-summary.json"):
                    if (directory / filename).is_file():
                        shutil.copyfile(directory / filename, archive / filename)


def _run_bootstrap(args: argparse.Namespace) -> int:
    require_free_threaded_runtime()
    _bootstrap(args)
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
    evaluate = subparsers.add_parser(
        "eval", help="evaluate the latest complete checkpoint on fixed openings", allow_abbrev=False,
    )
    for subcommand in (train, resume, evaluate):
        subcommand.add_argument("experiment", help="experiment name or local directory")
        subcommand.add_argument("--checkpoint-store", type=Path, help="external checkpoint directory for cross-machine runs")
        add_storage_option(subcommand)
        add_device_options(subcommand)
        subcommand.set_defaults(handler=_run_experiment)
    for subcommand in (train, resume):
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
    train.add_argument(
        "--critic-warmup-rounds", type=int, default=None,
        help="initial Critic-only calibration rounds with frozen Actor and detached trunk (default: 8 with --init-from, else 0)",
    )
    train.add_argument(
        "--init-curriculum-ascension", type=int, choices=range(11), default=None,
        help="override initial frontier ascension for all rollout characters while preserving A0..(N-1) retention",
    )
    resume.add_argument("--training", type=Path, help="override the saved training configuration when resuming")
    resume.add_argument(
        "--rounds", type=int,
        help="override target total rounds when resuming (must exceed completed rounds)",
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
    export_bs.add_argument("--max-ascension", type=int, choices=range(11), default=9)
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

    bootstrap = subparsers.add_parser(
        "bootstrap",
        help="pretrain a V4 policy and 4-head critic from offline autospire-bootstrap-v1 datasets",
        allow_abbrev=False,
    )
    bootstrap.add_argument("experiment", help="experiment name or local directory")
    bootstrap.add_argument(
        "--dataset", action="append", required=True,
        help="bootstrap dataset name (in S3 bootstrap/<name>) or local directory; repeat to merge multiple datasets",
    )
    bootstrap.add_argument(
        "--model", type=Path, default=Path("configs/models/scene-l8-d256-v4.yaml"),
        help="model configuration (default: configs/models/scene-l8-d256-v4.yaml)",
    )
    bootstrap.add_argument("--epochs", type=int, default=2, help="training epochs over the dataset (default: 2)")
    bootstrap.add_argument("--lr", type=float, default=0.001, help="peak learning rate (default: 0.001)")
    bootstrap.add_argument(
        "--combat-policy-share", type=float, default=0.65,
        help="combat policy loss share in (0, 1) (default: 0.65)",
    )
    bootstrap.add_argument(
        "--microbatch-decisions", type=int, default=512,
        help="decisions per forward/backward microbatch (default: 512)",
    )
    bootstrap.add_argument(
        "--batch-decisions", type=int, default=4096,
        help="decisions per optimizer update step (default: 4096)",
    )
    bootstrap.add_argument(
        "--report-every-shards", type=int, default=5,
        help="emit intermediate dashboard/console progress every N shards (0 = epoch-end only, default: 5)",
    )
    bootstrap.add_argument(
        "--init-curriculum-ascension", type=int, choices=range(11), default=None,
        help="initial curriculum ascension (0-10) for all 6 characters, inherited by train --init-from",
    )
    bootstrap.add_argument(
        "--debug-validation", action="store_true",
        help="enable finite-loss and extra validation checks",
    )
    bootstrap.add_argument("--note", type=str, help="adjustment note recorded in bootstrap metadata")
    add_storage_option(bootstrap)
    add_dashboard_storage_option(bootstrap)
    add_device_options(bootstrap)
    bootstrap.set_defaults(handler=_run_bootstrap)
