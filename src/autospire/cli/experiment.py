"""Experiment lifecycle subcommands (`train`, `resume`, `eval`, `export-bootstrap`, `bootstrap`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import sys
from collections.abc import Callable, Generator, Mapping
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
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
    nonnegative,
    positive,
    resolve_storage_backends,
)
from autospire.config import preset_paths
from autospire.json_types import JSONObject, JSONValue
from autospire.runtime import require_free_threaded_runtime
from autospire.storage_layout import (
    experiment_checkpoints_prefix,
    experiment_eval_prefix,
    validate_experiment_name,
)
from autospire.training import TRANSIENT_TRAINING_EVENT_TYPES

if TYPE_CHECKING:
    from autospire.storage import S3Backend, StorageLocation
    from autospire.training.checkpoint import CheckpointMetadata, ExperimentLock
    from autospire.training.checkpoint_store import RestoredCheckpoint
    from autospire.training.dashboard_publish import DashboardPublisher
    from autospire.training.publication import CheckpointMirror


@dataclass(slots=True)
class _ExperimentRunContext:
    name: str
    directory: Path
    run_id: str
    storage: StorageLocation | None
    remote: S3Backend | None
    dashboard_remote: S3Backend | None
    local_root: Path | None
    mirror_dir: Path | None
    archive: Path | None
    store: Path | None

    def experiment_lock(self) -> ExperimentLock:
        from autospire.training.checkpoint import ExperimentLock

        # Separate working directories may still refer to the same persistent store.
        if self.remote is not None:
            lock_key = sha256(self.remote.target(experiment_checkpoints_prefix(self.name)).encode("utf-8")).hexdigest()
        else:
            assert self.store is not None
            lock_key = sha256(os.fsencode(self.store.resolve())).hexdigest()
        return ExperimentLock(Path(".local/runtime/locks") / lock_key)

    def already_exists(self) -> bool:
        from autospire.training.checkpoint_store import remote_experiment_exists

        store_exists = (
            remote_experiment_exists(self.remote, self.name)
            if self.remote is not None
            else (self.store is not None and self.store.exists())
        )
        return store_exists or (self.directory / "checkpoints").exists()


def _resolve_run_context(
    args: argparse.Namespace,
    *,
    mode: str,
    explicit_mirror: Path | None = None,
) -> _ExperimentRunContext:
    name: str = args.experiment
    directory = _run_directory("train", name)
    mirror_dir = explicit_mirror
    run_id = f"{mode}-{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    archive: Path | None = None
    ctx = resolve_storage_backends(args.storage, getattr(args, "dashboard_storage", None))
    storage = ctx.storage
    remote = ctx.archive_remote

    if storage is not None:
        name = validate_experiment_name(name)
        if mirror_dir is not None:
            raise ValueError("--storage already provides a checkpoint store")
        directory = directory.with_name(f"{name}-{run_id}")
        if not storage.is_remote:
            assert ctx.local_root is not None
            base = ctx.local_root / name
            mirror_dir = base / "checkpoints"
            archive = base / "runs" / run_id

    store: Path | None = None if remote is not None else (mirror_dir or directory / "checkpoints")
    return _ExperimentRunContext(
        name=name,
        directory=directory,
        run_id=run_id,
        storage=storage,
        remote=remote,
        dashboard_remote=ctx.dashboard_remote,
        local_root=ctx.local_root,
        mirror_dir=mirror_dir,
        archive=archive,
        store=store,
    )


@contextmanager
def _training_event_sink(
    publisher: DashboardPublisher | None,
) -> Generator[Callable[[JSONValue], None]]:
    from autospire.training.console import TrainingConsole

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

        yield report


@contextmanager
def _experiment_session(
    run_ctx: _ExperimentRunContext,
    *,
    mode: str,
    training_fields: Callable[[], JSONObject],
    restored: CheckpointMetadata | None = None,
    sync_training: bool = False,
    wrap_local_mirror: bool = False,
    dashboard_every_rounds: int,
    seed_existing: bool,
    fallback_label: str,
    note_in_version: str | None = None,
) -> Generator[tuple[Path | CheckpointMirror | None, DashboardPublisher | None]]:
    from autospire.storage_watch import archive_run_to_remote
    from autospire.training.checkpoint_store import CheckpointStore, S3CheckpointStore
    from autospire.training.dashboard_publish import DashboardPublisher

    version: dict[str, Any] = {
        "commit": os.environ.get("AUTOSPIRE_REVISION"),
        "mode": mode,
        "run": run_ctx.name,
        "run_id": run_ctx.run_id,
        **({"note": note_in_version} if note_in_version is not None else {}),
    }
    mirror: Path | CheckpointMirror | None
    if run_ctx.remote is not None:
        fields = training_fields()
        run_ctx.directory.mkdir(parents=True, exist_ok=True)
        (run_ctx.directory / "version.json").write_text(json.dumps(version), encoding="utf-8")
        if restored is not None or sync_training:
            mirror = S3CheckpointStore(
                run_ctx.remote, run_ctx.name, fields, restored=restored, sync_training=sync_training,
            )
        else:
            mirror = S3CheckpointStore(run_ctx.remote, run_ctx.name, fields)
    else:
        if run_ctx.archive is not None:
            run_ctx.archive.mkdir(parents=True)
            (run_ctx.archive / "version.json").write_text(json.dumps(version), encoding="utf-8")
        if run_ctx.mirror_dir is not None and (wrap_local_mirror or sync_training):
            fields = training_fields()
            mirror = (
                CheckpointStore(run_ctx.mirror_dir, run_ctx.directory, fields, sync_training=sync_training)
                if sync_training
                else CheckpointStore(run_ctx.mirror_dir, run_ctx.directory, fields)
            )
        else:
            mirror = run_ctx.mirror_dir
            if run_ctx.archive is None and note_in_version is not None:
                run_ctx.directory.mkdir(parents=True, exist_ok=True)
                (run_ctx.directory / "version.json").write_text(json.dumps(version), encoding="utf-8")

    publisher: DashboardPublisher | None = None
    if run_ctx.dashboard_remote is not None:
        run_ctx.directory.mkdir(parents=True, exist_ok=True)
        exp_label = (
            run_ctx.name
            if (run_ctx.remote is not None or run_ctx.storage is not None)
            else (Path(run_ctx.name).name or fallback_label)
        )
        display_path = None if run_ctx.remote is not None else str(run_ctx.archive or run_ctx.directory)
        publisher = DashboardPublisher(
            run_ctx.dashboard_remote, exp_label, run_ctx.run_id, run_ctx.directory,
            display_path=display_path,
            every_rounds=dashboard_every_rounds,
            seed_existing=seed_existing,
        )
        publisher.start()

    try:
        yield mirror, publisher
    finally:
        if publisher is not None:
            publisher.close()
        if run_ctx.remote is not None:
            archive_run_to_remote(run_ctx.remote, run_ctx.name, run_ctx.run_id, run_ctx.directory)
        elif run_ctx.archive is not None:
            for filename in ("events.jsonl", "gpu-summary.json"):
                if (run_ctx.directory / filename).is_file():
                    shutil.copyfile(run_ctx.directory / filename, run_ctx.archive / filename)


def _restore(
    store: Path | S3Backend, name: str, directory: Path, *, purpose: Literal["resume", "eval"] = "resume",
) -> RestoredCheckpoint:
    from autospire.training.checkpoint_store import RestoredCheckpoint, restore_checkpoint, restore_remote_checkpoint

    if isinstance(store, Path):
        restored = RestoredCheckpoint(restore_checkpoint(store, directory), directory)
        source = str(store)
    else:
        restored = restore_remote_checkpoint(store, name, directory, purpose=purpose)
        source = store.target(experiment_checkpoints_prefix(name))
    print(f"Restored round {restored.metadata.completed_rounds} from {source}", file=sys.stderr)
    return restored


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
    from autospire.training.online import train_online

    with _training_event_sink(publisher) as report:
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


def _resolve_upload_intervals(args: argparse.Namespace) -> tuple[int, int | None, int | None]:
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
    return dashboard_every_rounds, checkpoint_every_rounds, checkpoint_archive_every_rounds


def _adjustment_note(args: argparse.Namespace) -> str | None:
    raw_note = getattr(args, "note", None)
    return raw_note.strip() if isinstance(raw_note, str) and raw_note.strip() else None


def _write_overridden_training_config(
    directory: Path,
    base_path: Path,
    overrides: Mapping[str, Any],
    *,
    min_rounds_exclusive: int | None = None,
) -> Path:
    from autospire.config import TrainingConfig, read_config
    from autospire.json_types import write_json

    training_data = dict(read_config(base_path))
    for key, value in overrides.items():
        training_data[key] = value
    validated = TrainingConfig.from_json(training_data)
    if min_rounds_exclusive is not None and validated.rounds <= min_rounds_exclusive:
        raise ValueError(
            f"Target rounds ({validated.rounds}) must be greater than completed rounds ({min_rounds_exclusive})"
        )
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "training.json"
    write_json(target, training_data, durable=True, overwrite=True, sort_keys=True)
    return target


def _run_eval(args: argparse.Namespace) -> int:
    from autospire.training.evaluate import evaluate_checkpoint

    require_free_threaded_runtime()
    run_ctx = _resolve_run_context(args, mode="eval", explicit_mirror=args.checkpoint_store)
    # Panel writers use local hard links and directory fsync. Publish ordinary
    # files to mounted storage only once the evaluation is complete.
    output = args.output or (run_ctx.directory if run_ctx.storage else run_ctx.directory / "eval" / run_ctx.run_id)
    remote_output = experiment_eval_prefix(run_ctx.name, run_ctx.run_id)
    with ExitStack() as cleanup:
        if run_ctx.remote is not None:
            restored_dir = run_ctx.directory.with_name(f"{run_ctx.directory.name}-ckpt")
            source: RestoredCheckpoint | Path = _restore(run_ctx.remote, run_ctx.name, restored_dir, purpose="eval")
            cleanup.callback(shutil.rmtree, restored_dir)
            print(f"Evaluation: {run_ctx.remote.target(remote_output)}", file=sys.stderr)
        else:
            source = run_ctx.mirror_dir or run_ctx.directory / "checkpoints"
            print(f"Evaluation: {run_ctx.archive or output}", file=sys.stderr)
        asyncio.run(evaluate_checkpoint(
            source, output, characters=args.character, ascension=args.ascension,
            seed_prefix=args.seed_prefix, count=args.count, emit=emit, greedy=args.greedy,
        ))
        if run_ctx.remote is not None:
            run_ctx.remote.upload_dir(output, remote_output)
        elif run_ctx.archive:
            shutil.copytree(output, run_ctx.archive, copy_function=shutil.copyfile)
    return 0


def _run_train(args: argparse.Namespace) -> int:
    from autospire.config import read_config
    from autospire.training.checkpoint_store import open_readonly_checkpoint

    require_free_threaded_runtime()
    run_ctx = _resolve_run_context(args, mode="train", explicit_mirror=args.checkpoint_store)
    dashboard_every_rounds, checkpoint_every_rounds, checkpoint_archive_every_rounds = _resolve_upload_intervals(args)

    with ExitStack() as stack:
        stack.enter_context(run_ctx.experiment_lock())
        if run_ctx.already_exists():
            raise ValueError(f"Experiment already exists. Use resume {run_ctx.name} or choose a new name.")
        paths = preset_paths(args.config, model=args.model, training=args.training)
        model, training = paths["model"], paths["training"]
        init_from_metadata: CheckpointMetadata | None = None
        init_from_source: str | None = None
        raw_init_from = getattr(args, "init_from", None)
        if raw_init_from is not None:
            init_from_source = str(raw_init_from)
            init_from_metadata = stack.enter_context(open_readonly_checkpoint(
                init_from_source, remote=run_ctx.remote, local_root=run_ctx.local_root,
            ))
        raw_critic_warmup = getattr(args, "critic_warmup_rounds", None)
        if raw_critic_warmup is not None or (raw_init_from is not None and training.is_file()):
            overrides: dict[str, Any] = {}
            if raw_critic_warmup is not None:
                overrides["criticWarmupRounds"] = int(raw_critic_warmup)
            elif "criticWarmupRounds" not in read_config(training):
                overrides["criticWarmupRounds"] = 8
            training = _write_overridden_training_config(run_ctx.directory, training, overrides)

        with _experiment_session(
            run_ctx,
            mode="train",
            training_fields=lambda: read_config(training),
            restored=None,
            sync_training=False,
            dashboard_every_rounds=dashboard_every_rounds,
            seed_existing=False,
            fallback_label="train",
        ) as (train_mirror, publisher):
            _train(
                model, training, run_ctx.directory, train_mirror, args.debug_validation,
                publisher=publisher, restored=None,
                init_from=init_from_metadata, init_from_source=init_from_source,
                checkpoint_every_rounds=checkpoint_every_rounds,
                checkpoint_archive_every_rounds=checkpoint_archive_every_rounds,
                run_id=run_ctx.run_id, mode="train", commit=os.environ.get("AUTOSPIRE_REVISION"),
                adjustment_note=_adjustment_note(args),
            )
    return 0


def _run_resume(args: argparse.Namespace) -> int:
    from autospire.config import read_config
    from autospire.training.checkpoint_store import latest_complete_checkpoint

    require_free_threaded_runtime()
    run_ctx = _resolve_run_context(args, mode="resume", explicit_mirror=args.checkpoint_store)
    dashboard_every_rounds, checkpoint_every_rounds, checkpoint_archive_every_rounds = _resolve_upload_intervals(args)

    with run_ctx.experiment_lock():
        if run_ctx.remote is not None or run_ctx.mirror_dir is not None:
            if run_ctx.directory.exists():
                run_ctx.directory = run_ctx.directory.with_name(f"{run_ctx.directory.name}-{run_ctx.run_id}")
            if run_ctx.remote is not None:
                restored = _restore(run_ctx.remote, run_ctx.name, run_ctx.directory)
            else:
                assert run_ctx.store is not None
                restored = _restore(run_ctx.store, run_ctx.name, run_ctx.directory)
            model, training, metadata = restored.model_path, restored.training_path, restored.metadata
        else:
            assert run_ctx.store is not None
            metadata = latest_complete_checkpoint(run_ctx.store)
            model, training = run_ctx.store / "model.json", run_ctx.store / "training.json"

        if metadata.experiment_kind == "bootstrap":
            raise ValueError(
                f"Cannot resume bootstrap experiment '{run_ctx.name}'. "
                "Start RL from this checkpoint with `autospire train <new-experiment> --init-from <source>`."
            )

        sync_training = False
        override_training = getattr(args, "training", None)
        override_rounds = getattr(args, "rounds", None)
        if override_training is not None or override_rounds is not None:
            base_training = override_training if override_training is not None else training
            overrides = {"rounds": int(override_rounds)} if override_rounds is not None else {}
            training = _write_overridden_training_config(
                run_ctx.directory, base_training, overrides, min_rounds_exclusive=metadata.completed_rounds,
            )
            sync_training = True

        with _experiment_session(
            run_ctx,
            mode="resume",
            training_fields=lambda: read_config(training),
            restored=metadata,
            sync_training=sync_training,
            dashboard_every_rounds=dashboard_every_rounds,
            seed_existing=True,
            fallback_label="train",
        ) as (train_mirror, publisher):
            _train(
                model, training, run_ctx.directory, train_mirror, args.debug_validation,
                publisher=publisher, restored=metadata,
                checkpoint_every_rounds=checkpoint_every_rounds,
                checkpoint_archive_every_rounds=checkpoint_archive_every_rounds,
                run_id=run_ctx.run_id, mode="resume", commit=os.environ.get("AUTOSPIRE_REVISION"),
                adjustment_note=_adjustment_note(args),
            )
    return 0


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
    from autospire.training.bootstrap import BootstrapConfig, bootstrap_online

    run_ctx = _resolve_run_context(args, mode="bootstrap")
    model_path = preset_paths(args.config, model=args.model)["model"]
    config = BootstrapConfig(
        epochs=args.epochs,
        learning_rate=args.lr,
        combat_policy_share=args.combat_policy_share,
        microbatch_decisions=args.microbatch_decisions,
        batch_decisions=args.batch_decisions,
        report_every_shards=args.report_every_shards,
    )
    adjustment_note = _adjustment_note(args)

    with run_ctx.experiment_lock():
        if run_ctx.already_exists():
            raise ValueError(f"Experiment already exists: {run_ctx.name}. Choose a new name.")
        with (
            _experiment_session(
                run_ctx,
                mode="bootstrap",
                training_fields=config.to_json,
                wrap_local_mirror=True,
                dashboard_every_rounds=1,
                seed_existing=False,
                fallback_label="bootstrap",
                note_in_version=adjustment_note,
            ) as (checkpoint_mirror, publisher),
            _training_event_sink(publisher) as report,
        ):
            assert not isinstance(checkpoint_mirror, Path)
            bootstrap_online(
                model_path,
                args.dataset,
                run_ctx.directory,
                config=config,
                emit=report,
                s3_store=run_ctx.remote,
                checkpoint_mirror=checkpoint_mirror,
                debug_validation=args.debug_validation,
            )


def _run_bootstrap(args: argparse.Namespace) -> int:
    require_free_threaded_runtime()
    _bootstrap(args)
    return 0


def register(subparsers: Any) -> None:
    train = subparsers.add_parser("train", help="start a new online training experiment", allow_abbrev=False)
    resume = subparsers.add_parser(
        "resume", help="continue the latest checkpoint with its saved configuration", allow_abbrev=False,
    )
    evaluate = subparsers.add_parser(
        "eval", help="evaluate the latest complete checkpoint on fixed openings", allow_abbrev=False,
    )
    for subcommand, handler in ((train, _run_train), (resume, _run_resume), (evaluate, _run_eval)):
        subcommand.add_argument("experiment", help="experiment name or local directory")
        subcommand.add_argument("--checkpoint-store", type=Path, help="external checkpoint directory for cross-machine runs")
        add_storage_option(subcommand)
        add_device_options(subcommand)
        subcommand.set_defaults(handler=handler)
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
        help="initialize model weights from a local or S3 checkpoint (starts fresh RL at round 0)",
    )
    train.add_argument(
        "--critic-warmup-rounds", type=nonnegative, default=None,
        help="override the number of initial Critic-only calibration rounds with frozen Actor",
    )
    resume.add_argument("--training", type=Path, help="override the saved training configuration when resuming")
    resume.add_argument(
        "--rounds", type=positive,
        help="override target total rounds when resuming (must exceed completed rounds)",
    )
    evaluate.add_argument("--output", type=Path, help="new results directory, defaults to a fresh evaluation run")
    evaluate.add_argument("--character", action="append", help="repeat for multiple characters (default: training roster)")
    evaluate.add_argument("--ascension", type=int, choices=range(11), help="override the fixed per-character evaluation difficulty (independent of curriculum progress)")
    evaluate.add_argument("--seed-prefix", default="AUTOSPIRE-EVAL-", help="held-out seed prefix (default: AUTOSPIRE-EVAL-)")
    evaluate.add_argument("--count", type=positive, default=32, help="seeds per character (default: 32)")
    evaluate.add_argument("--greedy", action=argparse.BooleanOptionalAction, default=True, help="choose the highest-probability action at each decision")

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
    export_bs.add_argument("--episodes-per-pair", type=positive, default=60, help="episodes per (character, ascension) pair (default: 60)")
    export_bs.add_argument("--shard-size", type=positive, default=256, help="episodes per shard (default: 256)")
    export_bs.add_argument("--concurrency", type=positive, default=128, help="concurrent Rust episodes (default: 128)")
    export_bs.add_argument("--batch-width", type=positive, default=64, help="teacher sampling batch width (default: 64)")
    export_bs.add_argument("--score-batch-size", type=positive, default=2048, help="decisions per teacher scoring batch (default: 2048)")
    export_bs.add_argument("--seed-prefix", default="bootstrap-v2", help="deterministic seed prefix (default: bootstrap-v2)")
    export_bs.add_argument("--greedy", action="store_true", help="sample teacher greedily instead of stochastically")
    export_bs.add_argument("--no-verify", action="store_true", help="skip deterministic replay check on shard 0")
    add_storage_option(export_bs)
    add_device_options(export_bs)
    export_bs.set_defaults(handler=_run_export_bootstrap)

    bootstrap = subparsers.add_parser(
        "bootstrap",
        help="distill an Actor and pretrain its privileged Critic from autospire-bootstrap-v2 datasets",
        allow_abbrev=False,
    )
    bootstrap.add_argument("experiment", help="experiment name or local directory")
    bootstrap.add_argument(
        "--dataset", action="append", required=True,
        help="bootstrap dataset name (in S3 bootstrap/<name>) or local directory; repeat to merge multiple datasets",
    )
    add_config_option(bootstrap)
    bootstrap.add_argument(
        "--model", type=Path, default=None,
        help="override the project model configuration (default: from --config)",
    )
    bootstrap.add_argument("--epochs", type=positive, default=2, help="training epochs over the dataset (default: 2)")
    bootstrap.add_argument("--lr", type=float, default=0.001, help="peak learning rate (default: 0.001)")
    bootstrap.add_argument(
        "--combat-policy-share", type=float, default=0.65,
        help="combat policy loss share in (0, 1) (default: 0.65)",
    )
    bootstrap.add_argument(
        "--microbatch-decisions", type=positive, default=512,
        help="decisions per forward/backward microbatch (default: 512)",
    )
    bootstrap.add_argument(
        "--batch-decisions", type=positive, default=4096,
        help="decisions per optimizer update step (default: 4096)",
    )
    bootstrap.add_argument(
        "--report-every-shards", type=nonnegative, default=5,
        help="emit intermediate dashboard/console progress every N shards (0 = epoch-end only, default: 5)",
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
