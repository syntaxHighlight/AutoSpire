"""Storage management subcommands (`autospire storage ...`)."""

from __future__ import annotations

import argparse
import sys
from typing import Any

from autospire.cli.common import add_device_options, add_storage_option, emit


def _run_storage(args: argparse.Namespace) -> int:
    from autospire.storage import (
        list_storage,
        parse_storage,
        remove_benchmark,
        remove_experiment,
        remove_panel_entry,
    )
    from autospire.storage_watch import watch_remote_experiment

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
        bootstraps = summary.get("bootstrap") or []
        print(f"Bootstrap datasets ({len(bootstraps)}):")
        for name in bootstraps:
            print(f"  - {name}")
        panel = summary["panel"]
        if location.is_remote:
            print(f"Dashboard panel ({len(panel)}):")
            for key in panel:
                print(f"  - {key}")
        return 0
    if action == "rm-panel":
        key = args.target.strip()
        remove_panel_entry(location, key)
        print(f"Removed panel entry: {key}")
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
    if action == "watch":
        def _on_poll(event: dict[str, Any]) -> None:
            if args.once:
                return
            if event.get("event") == "error":
                print(
                    f"[watch] S3 error ({event.get('consecutive_errors')}): {event.get('error')}",
                    file=sys.stderr,
                    flush=True,
                )
                return
            raw_kpi = event.get("kpi")
            kpi: dict[str, Any] = raw_kpi if isinstance(raw_kpi, dict) else {}
            rnd = event.get("latest_round")
            goal = event.get("target_rounds")
            ckpt = event.get("latest_checkpoint_round")
            parts = [f"[watch] round={rnd}/{goal}", f"ckpt={ckpt}"]
            if isinstance(kpi.get("mean_floors"), (int, float)):
                parts.append(f"floors={kpi['mean_floors']:.2f}")
            if isinstance(kpi.get("win_rate"), (int, float)):
                parts.append(f"win={kpi['win_rate'] * 100:.1f}%")
            if isinstance(kpi.get("throughput_dec_s"), (int, float)):
                parts.append(f"dec/s={kpi['throughput_dec_s']:.0f}")
            print(" ".join(parts), file=sys.stderr, flush=True)

        result = watch_remote_experiment(
            location,
            args.target,
            target_rounds=args.target_rounds,
            interval_seconds=args.interval,
            stall_timeout_seconds=args.stall_timeout,
            once=args.once,
            on_poll=_on_poll,
        )
        if args.json:
            emit(result)
        else:
            print(
                f"{result['experiment']}: {result['status']} "
                f"(round={result.get('latest_round')}/{result.get('target_rounds')}, "
                f"ckpt={result.get('latest_checkpoint_round')}, "
                f"archived={result.get('run_archived')}) - {result['reason']}"
            )
        return int(result["exit_code"])
    raise ValueError(f"Unknown storage action: {action}")


def register(subparsers: Any) -> None:
    storage_cmd = subparsers.add_parser("storage", help="list or remove experiments, benchmarks, and panel entries")
    storage_sub = storage_cmd.add_subparsers(dest="storage_action", required=True)
    storage_ls = storage_sub.add_parser("ls", help="list stored experiments, benchmarks, and dashboard panel entries")
    storage_ls.add_argument("--json", action="store_true", help="output machine-readable JSON")
    storage_rm_panel = storage_sub.add_parser("rm-panel", help="remove one entry from the remote dashboard panel only")
    storage_rm_panel.add_argument("target", help="exact panel entry key shown by 'autospire storage ls' (passed verbatim)")
    storage_rm = storage_sub.add_parser("rm", help="permanently remove an experiment and its panel entries")
    storage_rm.add_argument("target", help="experiment name")
    storage_rm.add_argument("--yes", action="store_true", help="confirm permanent deletion")
    storage_rm_bench = storage_sub.add_parser("rm-bench", help="permanently remove a benchmark archive and its panel entry")
    storage_rm_bench.add_argument("target", help="benchmark output name")
    storage_rm_bench.add_argument("--yes", action="store_true", help="confirm permanent deletion")
    storage_watch = storage_sub.add_parser("watch", help="watch a remote experiment in S3 until completion or anomaly")
    storage_watch.add_argument("target", help="experiment name")
    storage_watch.add_argument("--target-rounds", type=int, help="override target total rounds (default: from S3 metadata)")
    storage_watch.add_argument("--interval", type=float, default=60.0, help="polling interval in seconds (default: 60)")
    storage_watch.add_argument("--stall-timeout", type=float, default=900.0, help="stall timeout in seconds (default: 900)")
    storage_watch.add_argument("--once", action="store_true", help="inspect once and exit immediately")
    storage_watch.add_argument("--json", action="store_true", help="output machine-readable JSON")
    add_storage_option(storage_watch)
    for leaf in (storage_ls, storage_rm_panel, storage_rm, storage_rm_bench):
        add_storage_option(leaf)
        add_device_options(leaf)
    storage_cmd.set_defaults(handler=_run_storage)
