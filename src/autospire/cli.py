"""Command-line entry points for training, diagnostics, dashboard, and model inspection."""

import argparse
import asyncio
import json
import os
import re
import shutil
import sys
from collections.abc import Sequence
from contextlib import ExitStack, nullcontext
from datetime import UTC, datetime
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from autospire.json_types import JSONValue
from autospire.presets import PROJECT_CONFIG, preset_paths
from autospire.runtime import require_free_threaded_runtime
from autospire.training import DASHBOARD_EVENT_TYPES, TRANSIENT_TRAINING_EVENT_TYPES

if TYPE_CHECKING:
    from autospire.storage import DashboardPublisher, RestoredCheckpoint, S3Backend
    from autospire.training.checkpoint import CheckpointMetadata
    from autospire.training.publication import CheckpointMirror


def emit(event: JSONValue) -> None:
    line = json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    sys.stdout.buffer.write(line + b"\n")
    sys.stdout.buffer.flush()


def _environment_integer(name: str) -> int | None:
    value = os.environ.get(name)
    if value is None:
        return None
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(f"{name} must be an integer") from error


def _run_directory(category: str, value: str) -> Path:
    path = Path(value)
    # Compare with the original argument so that a leading ./ still selects an explicit path.
    if path.name == value and value not in {"", ".."}:
        return Path(".local/runs") / category / path
    return path


def _collect(args: argparse.Namespace) -> int:
    from autospire.config import TrainingConfig, integer, read_config
    from autospire.engine.session import EngineOptions
    from autospire.json_types import json_object
    from autospire.rollouts.recipe_collection import collect_recipe_diagnostic

    path = preset_paths(args.config, training=args.training)["training"]
    engine = dict(TrainingConfig.from_json(read_config(path)).engine)
    if (character := os.environ.get("AUTOSPIRE_CHARACTER")) is not None:
        engine["character"] = character
    if "AUTOSPIRE_ASCENSION" in os.environ:
        engine["ascension"] = _environment_integer("AUTOSPIRE_ASCENSION")
    options = EngineOptions.from_config(engine, command_timing=args.debug_validation)
    budget = args.budget if args.budget is not None else integer(engine, "decisionBudget")
    summary = asyncio.run(collect_recipe_diagnostic(
        options, output=args.output, seeds=args.seeds, lanes=args.lanes, decision_budget=budget,
        debug_validation=args.debug_validation,
    ))
    output = json_object(summary, "collection summary")
    emit(output)
    return int(output.get("failed_episodes", 0) != 0)


def _live_event(event: JSONValue) -> None:
    if isinstance(event, dict) and event.get("type") in DASHBOARD_EVENT_TYPES:
        emit(event)


def _restore(store: Path | S3Backend, name: str, directory: Path) -> RestoredCheckpoint:
    from autospire.storage import RestoredCheckpoint, restore_remote_checkpoint
    from autospire.training.checkpoint_store import restore_checkpoint

    if isinstance(store, Path):
        restored = RestoredCheckpoint(restore_checkpoint(store, directory), directory)
        source = str(store)
    else:
        restored = restore_remote_checkpoint(store, name, directory)
        source = store.target(f"experiments/{name}/checkpoints")
    print(f"Restored round {restored.metadata.completed_rounds} from {source}", file=sys.stderr)
    return restored


def _experiment(args: argparse.Namespace) -> None:
    from autospire.config import read_config
    from autospire.storage import (
        DashboardPublisher,
        S3Backend,
        S3CheckpointStore,
        archive_run_to_remote,
        parse_storage,
        remote_experiment_exists,
        resolve_dashboard_storage,
    )
    from autospire.training.checkpoint import ExperimentLock
    from autospire.training.checkpoint_store import latest_complete_checkpoint

    name: str = args.experiment
    directory = _run_directory("train", name)
    mirror: Path | None = args.checkpoint_store
    run_id = f"{args.command}-{datetime.now(UTC):%Y%m%d-%H%M%S}-{uuid4().hex[:6]}"
    archive: Path | None = None
    storage = parse_storage(args.storage)
    dashboard_location = resolve_dashboard_storage(args.dashboard_storage, storage)
    remote: S3Backend | None = None

    if storage is not None:
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", name) or name in ("bench", "colab-cache", "dashboard"):
            raise ValueError("Use a simple experiment name with --storage")
        if mirror is not None:
            raise ValueError("--storage already provides a checkpoint store")
        directory = directory.with_name(f"{name}-{run_id}")
        if storage.is_remote:
            remote = S3Backend(storage)
        else:
            assert storage.path is not None
            base = storage.path / name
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
                source = _restore(remote, name, restored_dir)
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

    metadata: CheckpointMetadata | None = None
    if remote is not None:
        key = sha256(remote.target(f"experiments/{name}/checkpoints").encode("utf-8")).hexdigest()
        lock = ExperimentLock(Path(".local/runtime/locks") / key)
        with lock:
            if args.command == "train":
                if remote_experiment_exists(remote, name) or (directory / "checkpoints").exists():
                    raise ValueError(f"Experiment already exists. Use resume {name} or choose a new name.")
                paths = preset_paths(args.config, model=args.model, training=args.training)
                model, training = paths["model"], paths["training"]
            else:
                if directory.exists():
                    directory = directory.with_name(f"{directory.name}-{run_id}")
                restored = _restore(remote, name, directory)
                model, training, metadata = restored.model_path, restored.training_path, restored.metadata
            directory.mkdir(parents=True, exist_ok=True)
            version = {"commit": os.environ.get("AUTOSPIRE_REVISION"), "mode": args.command, "run": name, "run_id": run_id}
            (directory / "version.json").write_text(json.dumps(version), encoding="utf-8")
            remote_store = S3CheckpointStore(remote, name, read_config(training), restored=metadata)
            publisher: DashboardPublisher | None = None
            if dashboard_location is not None:
                dashboard_backend = remote if dashboard_location == storage else S3Backend(dashboard_location)
                publisher = DashboardPublisher(dashboard_backend, name, run_id, directory)
                publisher.start()
            try:
                _train(model, training, directory, remote_store, args.debug_validation, publisher=publisher, restored=metadata)
            finally:
                if publisher is not None:
                    publisher.close()
                archive_run_to_remote(remote, name, run_id, directory)
        return

    store = mirror or directory / "checkpoints"
    # Separate working directories may still refer to the same persistent store.
    lock = nullcontext()
    if mirror is not None:
        key = sha256(os.fsencode(store.resolve())).hexdigest()
        lock = ExperimentLock(Path(".local/runtime/locks") / key)
    with lock:
        if args.command == "train":
            if store.exists() or (directory / "checkpoints").exists():
                raise ValueError(f"Experiment already exists. Use resume {name} or choose a new name.")
            paths = preset_paths(args.config, model=args.model, training=args.training)
            model, training = paths["model"], paths["training"]
        else:
            if mirror is not None:
                if directory.exists():
                    directory = directory.with_name(f"{directory.name}-{run_id}")
                restored = _restore(store, name, directory)
                model, training, metadata = restored.model_path, restored.training_path, restored.metadata
            else:
                latest_complete_checkpoint(store)
                model, training = store / "model.json", store / "training.json"
        if archive:
            archive.mkdir(parents=True)
            version = {"commit": os.environ.get("AUTOSPIRE_REVISION"), "mode": args.command, "run": name, "run_id": run_id}
            (archive / "version.json").write_text(json.dumps(version), encoding="utf-8")
        publisher = None
        if dashboard_location is not None:
            directory.mkdir(parents=True, exist_ok=True)
            exp_label = name if storage is not None else (Path(name).name or "train")
            publisher = DashboardPublisher(
                S3Backend(dashboard_location), exp_label, run_id, directory,
                display_path=str(archive or directory),
            )
            publisher.start()
        try:
            if publisher is not None:
                _train(model, training, directory, mirror, args.debug_validation, publisher=publisher, restored=metadata)
            else:
                _train(model, training, directory, mirror, args.debug_validation, restored=metadata)
        finally:
            if publisher is not None:
                publisher.close()
            if archive:
                for filename in ("events.jsonl", "gpu-summary.json"):
                    if (directory / filename).is_file():
                        shutil.copyfile(directory / filename, archive / filename)


def _train(
    model: Path, training: Path, directory: Path, mirror: Path | CheckpointMirror | None, debug: bool, *, publisher: DashboardPublisher | None = None,
    restored: CheckpointMetadata | None = None,
) -> None:
    from autospire.training.console import TrainingConsole
    from autospire.training.online import train_online

    json_stdout = not (sys.stdout.isatty() and sys.stderr.isatty())
    send = _live_event if os.environ.get("AUTOSPIRE_REVISION") else emit
    with TrainingConsole() as console:
        def report(event: JSONValue) -> None:
            console.handle(event)
            if isinstance(event, dict):
                kind = event.get("type")
                if json_stdout and kind not in TRANSIENT_TRAINING_EVENT_TYPES:
                    send(event)
                if publisher is not None and kind in DASHBOARD_EVENT_TYPES:
                    publisher.notify(force=kind != "rloo_round_committed")

        asyncio.run(train_online(
            model, training, directory, emit=report, debug_validation=debug,
            checkpoint_store=mirror, restored=restored,
        ))


def _try_launcher(argv: list[str]) -> int | None:
    """Handle top-level --gpu / --session dispatch before importing any training modules."""
    from autospire.launcher import dispatch, parse_gpu_targets

    launcher_flags = {"--gpu", "-s", "--session", "--keep-session", "--ref", "--max-retries", "--retry-delay", "--request-timeout"}
    if not any(tok == flag or tok.startswith(flag + "=") for tok in argv for flag in launcher_flags):
        return None
    if argv and argv[0] in ("-h", "--help"):
        return None

    # Split leading launcher options from the forwarded autospire command (optional '--' separator).
    prefix: list[str] = []
    command: list[str] = []
    i = 0
    project_options = {"--storage", "--dashboard-storage", "--config"}
    takes_value = project_options | {"--gpu", "-s", "--session", "--ref", "--max-retries", "--retry-delay", "--request-timeout"}
    while i < len(argv):
        tok = argv[i]
        if tok == "--":
            # The effective storage also controls mounting and credential delivery.
            takes_value = project_options
            i += 1
            continue
        if tok in takes_value:
            prefix.append(tok)
            if i + 1 < len(argv):
                prefix.append(argv[i + 1])
                i += 2
                continue
            i += 1
            continue
        if any(tok.startswith(f + "=") for f in takes_value) or tok == "--keep-session":
            prefix.append(tok)
            i += 1
            continue
        command = argv[i:]
        break

    lp = argparse.ArgumentParser(prog="autospire", add_help=False, allow_abbrev=False)
    device = lp.add_mutually_exclusive_group()
    device.add_argument("--gpu", type=parse_gpu_targets)
    device.add_argument("-s", "--session")
    lp.add_argument("--keep-session", action="store_true")
    lp.add_argument("--ref", default="main")
    lp.add_argument("--max-retries", type=int, default=15)
    lp.add_argument("--retry-delay", type=float, default=5.0)
    lp.add_argument("--request-timeout", type=float)
    lp.add_argument("--storage", default=os.environ.get("AUTOSPIRE_STORAGE") or None)
    lp.add_argument("--dashboard-storage", default=os.environ.get("AUTOSPIRE_DASHBOARD_STORAGE") or None)
    lp.add_argument("--config")
    largs = lp.parse_args(prefix)
    if largs.gpu is None and largs.session is None:
        lp.error("launcher options (--keep-session, --ref, --max-retries, --retry-delay, --request-timeout) require --gpu or --session")
    if command and largs.config is not None:
        command = ["--config", largs.config, *command]
    try:
        return dispatch(
            gpu=largs.gpu,
            session=largs.session,
            keep_session=largs.keep_session,
            ref=largs.ref,
            max_retries=largs.max_retries,
            retry_delay=largs.retry_delay,
            request_timeout=largs.request_timeout,
            storage=largs.storage,
            dashboard_storage=largs.dashboard_storage,
            command=command,
        )
    except ValueError as error:
        lp.error(str(error))


def _storage_command(args: argparse.Namespace) -> int:
    from autospire.storage import (
        list_storage,
        parse_storage,
        remove_benchmark,
        remove_experiment,
        remove_panel_entry,
    )

    location = parse_storage(args.storage)
    if location is None:
        raise ValueError("Specify --storage or set AUTOSPIRE_STORAGE (e.g. s3://autospire)")
    action = args.storage_action
    if action == "ls":
        summary = list_storage(location)
        if args.json:
            emit(summary)
            return 0
        print(f"Storage: {summary['storage']}")
        exps = summary["experiments"]
        print(f"Experiments ({len(exps)}):")
        for item in exps:
            rnd = f"round-{item['latest_round']}" if item["latest_round"] is not None else "no complete checkpoint"
            print(f"  - {item['name']} ({rnd})")
        benches = summary["benchmarks"]
        print(f"Benchmarks ({len(benches)}):")
        for name in benches:
            print(f"  - {name}")
        panel = summary["panel"]
        if location.is_remote:
            print(f"Dashboard panel ({len(panel)}):")
            for key in panel:
                print(f"  - {key}")
        return 0
    if action == "rm-panel":
        remove_panel_entry(location, args.target)
        print(f"Removed panel entry: {args.target}")
        return 0
    if action == "rm":
        if not args.yes:
            raise ValueError(f"Refusing to delete experiment {args.target!r} without --yes")
        removed = remove_experiment(location, args.target)
        for item in removed:
            print(f"Removed: {item}")
        return 0
    if action == "rm-bench":
        if not args.yes:
            raise ValueError(f"Refusing to delete benchmark {args.target!r} without --yes")
        removed = remove_benchmark(location, args.target)
        for item in removed:
            print(f"Removed: {item}")
        return 0
    raise ValueError(f"Unknown storage action: {action}")


def main(arguments: Sequence[str] | None = None) -> int:
    from autospire.launcher import load_dotenv

    load_dotenv(Path(".env"))
    raw_argv = list(sys.argv[1:] if arguments is None else arguments)
    if (dispatched := _try_launcher(raw_argv)) is not None:
        return dispatched
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    parser = argparse.ArgumentParser(prog="autospire", allow_abbrev=False)
    device_group = parser.add_argument_group("device dispatch (optional, place before subcommand)")
    device_group.add_argument("--gpu", help="local or ordered Colab GPUs (e.g. G4,A100,L4)")
    device_group.add_argument("-s", "--session", help="reuse an existing Colab session without stopping it")
    device_group.add_argument("--keep-session", action="store_true", help="keep a newly allocated Colab session running")
    device_group.add_argument("--ref", default="main", help="pushed Git ref for Colab (default: main)")
    device_group.add_argument("--max-retries", type=int, default=15, help="total Colab GPU request limit (default: 15)")
    device_group.add_argument("--retry-delay", type=float, default=5.0, help="seconds between failed GPU rounds (default: 5)")
    device_group.add_argument("--request-timeout", type=float, help="seconds per Colab allocation request (default: 180)")
    parser.add_argument(
        "--storage",
        default=os.environ.get("AUTOSPIRE_STORAGE") or None,
        help="persistent local directory or S3 URI (e.g. s3://autospire)",
    )
    parser.add_argument(
        "--dashboard-storage",
        default=os.environ.get("AUTOSPIRE_DASHBOARD_STORAGE") or None,
        help="S3 URI for live online dashboard snapshots (defaults to --storage if S3; use 'none' to disable)",
    )
    parser.add_argument("--config", type=Path, default=PROJECT_CONFIG,
                        help=f"project defaults file (default: {PROJECT_CONFIG})")
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("collect", help="run a diagnostic random-policy engine smoke collection")
    collect.add_argument("output", type=partial(_run_directory, "collect"),
                         help="output path or name under .local/runs/collect")
    collect.add_argument("seeds", nargs="+")
    collect.add_argument("--lanes", type=int, default=1, help="parallel collection lanes (default: 1)")
    collect.add_argument("--budget", type=int, help="decision budget (default: engine.decisionBudget)")
    collect.add_argument("--debug-validation", action="store_true", help="enable deep trajectory consistency checks")
    model_info = commands.add_parser("model-info", help="show the configured training model and its parameter counts")
    preview = commands.add_parser("preview", help="export the configured network for Netron")
    preview.add_argument("--view", choices=("training", "sampling"), default="training", help="network path to export")
    preview.add_argument("--output", type=Path, help=".netron destination (default: .local/previews/<model>-<view>.netron)")
    preview.add_argument("--open", action="store_true", dest="open_browser", help="launch the local Netron viewer")
    dashboard = commands.add_parser("dashboard", help="serve the local web dashboard reading events.jsonl")
    dashboard.add_argument("--dir", type=Path, help="runs root or experiment directory (default: .local/runs/train)")
    dashboard.add_argument("--host", default="127.0.0.1", help="bind address (default: 127.0.0.1)")
    dashboard.add_argument("--port", type=int, default=7860, help="TCP port (default: 7860)")
    dashboard.add_argument("--open", action="store_true", dest="open_browser", help="open the dashboard in a browser")
    storage_cmd = commands.add_parser("storage", help="list or remove experiments, benchmarks, and panel entries")
    storage_sub = storage_cmd.add_subparsers(dest="storage_action", required=True)
    storage_ls = storage_sub.add_parser("ls", help="list stored experiments, benchmarks, and dashboard panel entries")
    storage_ls.add_argument("--json", action="store_true", help="output machine-readable JSON")
    storage_rm_panel = storage_sub.add_parser("rm-panel", help="remove one entry from the remote dashboard panel only")
    storage_rm_panel.add_argument("target", help="panel entry key shown by 'autospire storage ls'")
    storage_rm = storage_sub.add_parser("rm", help="permanently remove an experiment and its panel entries")
    storage_rm.add_argument("target", help="experiment name")
    storage_rm.add_argument("--yes", action="store_true", help="confirm permanent deletion")
    storage_rm_bench = storage_sub.add_parser("rm-bench", help="permanently remove a benchmark archive and its panel entry")
    storage_rm_bench.add_argument("target", help="benchmark output name")
    storage_rm_bench.add_argument("--yes", action="store_true", help="confirm permanent deletion")
    train = commands.add_parser("train", help="start a new online training experiment")
    resume = commands.add_parser("resume", help="continue the latest checkpoint with its saved configuration")
    evaluate = commands.add_parser("eval", help="evaluate the latest complete checkpoint on fixed openings")
    for subcommand in (train, resume, evaluate):
        subcommand.add_argument("experiment", help="experiment name or local directory")
        subcommand.add_argument("--checkpoint-store", type=Path, help="external checkpoint directory for cross-machine runs")
    for subcommand in (train, resume):
        subcommand.add_argument("--debug-validation", action="store_true", help="enable deep consistency and behavior logP checks")
    evaluate.add_argument("--output", type=Path, help="new results directory, defaults to a fresh evaluation run")
    evaluate.add_argument("--character", action="append", help="repeat for multiple characters (default: training roster)")
    evaluate.add_argument("--ascension", type=int, choices=range(11), default=0)
    evaluate.add_argument("--seed-prefix", default="AUTOSPIRE-EVAL-", help="held-out seed prefix (default: AUTOSPIRE-EVAL-)")
    evaluate.add_argument("--count", type=int, default=32, help="seeds per character (default: 32)")
    evaluate.add_argument("--greedy", action="store_true", help="choose the highest-probability action at each decision")
    commands.add_parser("bench", add_help=False, help="run or summarize online/frozen benchmarks")
    for command in (model_info, preview):
        command.add_argument("--vocabulary-from", type=Path, metavar="CHECKPOINT",
                             help="use vocabulary dimensions from a checkpoint directory for exact parameter counts")
    for command in (model_info, preview, train):
        command.add_argument("--model", type=Path, help="override the project model configuration")
    for command in (collect, train):
        command.add_argument("--training", type=Path, help="override the project training configuration")
    args, remaining = parser.parse_known_args(raw_argv)
    if args.command == "bench":
        from autospire import benchmark
        from autospire.storage import S3Backend, parse_storage, resolve_dashboard_storage

        if not {"-h", "--help"}.intersection(remaining):
            require_free_threaded_runtime()
        storage = parse_storage(args.storage)
        dashboard_location = resolve_dashboard_storage(args.dashboard_storage, storage)
        archive_remote = S3Backend(storage) if (storage is not None and storage.is_remote) else None
        archive_root = (
            storage.path / "bench"
            if (storage is not None and not storage.is_remote and storage.path is not None)
            else None
        )
        if archive_remote is not None and dashboard_location == storage:
            dashboard_remote = archive_remote
        elif dashboard_location is not None:
            dashboard_remote = S3Backend(dashboard_location)
        else:
            dashboard_remote = None
        if storage is None and dashboard_remote is None:
            benchmark.main(remaining, project_config=args.config, dashboard_remote=None)
        else:
            benchmark.main(
                remaining,
                project_config=args.config,
                emit=_live_event,
                archive_root=archive_root,
                archive_remote=archive_remote,
                dashboard_remote=dashboard_remote,
            )
        return 0
    if remaining:
        parser.error(f"unrecognized arguments: {' '.join(remaining)}")
    try:
        if args.command == "model-info":
            from autospire.model_console import print_model_info

            model = preset_paths(args.config, model=args.model)["model"]
            print_model_info(model, args.vocabulary_from)
            return 0
        if args.command == "preview":
            from autospire.config import ModelConfig, read_config
            from autospire.representation.preview import (
                open_model_preview,
                preview_vocabulary_sizes,
                render_model_preview,
            )

            model = preset_paths(args.config, model=args.model)["model"]
            output = (args.output or Path(".local/previews") / f"{model.stem}-{args.view}.netron").resolve()
            if output == model.resolve():
                raise ValueError("Preview output must differ from the model configuration")
            if output.suffix.lower() != ".netron":
                raise ValueError("Preview output must have a .netron extension")
            config = ModelConfig.from_json(read_config(model))
            training = args.view == "training"
            sizes = (preview_vocabulary_sizes(args.vocabulary_from, include_critic=training)
                     if args.vocabulary_from is not None else None)
            document = render_model_preview(config, model.name, training=training, vocabulary_sizes=sizes)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(document, encoding="utf-8")
            print(output, flush=True)
            if args.open_browser:
                open_model_preview(document)
            return 0
        if args.command == "dashboard":
            from autospire.training.dashboard import serve_dashboard

            serve_dashboard(args.dir, host=args.host, port=args.port, open_browser=args.open_browser)
            return 0
        if args.command == "storage":
            return _storage_command(args)
        require_free_threaded_runtime()
        if args.command == "collect":
            return _collect(args)
        _experiment(args)
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        print(f"autospire: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        if args.command in ("train", "resume"):
            print("autospire: training interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
