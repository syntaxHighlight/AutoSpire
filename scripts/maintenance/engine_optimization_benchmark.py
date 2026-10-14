"""Bounded optimization measurements using existing batch and IR replay entry points.

Run from the project root. PYTHONPATH selects the frozen Python implementation;
--engine selects its already built engine. No training or full trace is captured.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import resource
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any


def measurement(started: float) -> dict[str, float | str]:
    own = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return {
        "wall_seconds": time.perf_counter() - started,
        "self_user_cpu_seconds": own.ru_utime,
        "self_system_cpu_seconds": own.ru_stime,
        "children_user_cpu_seconds": children.ru_utime,
        "children_system_cpu_seconds": children.ru_stime,
        "self_maxrss_bytes": own.ru_maxrss,
        "children_maxrss_bytes": children.ru_maxrss,
        "memory_scope": "macOS process high-water RSS; children maximum, never a sum",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "audit", "repeat", "protocol"))
    parser.add_argument(
        "--config", type=Path, default=Path("configs/replays/engine-optimization.yaml")
    )
    parser.add_argument("--engine", type=Path)
    parser.add_argument(
        "--run", type=Path, default=Path(".local/data/engine-optimization/baseline")
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--package", type=Path, action="append", default=[])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--reuse-completed-run", action="store_true",
                        help="protocol: explicitly enable versioned healthy-terminal reuse")
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("at least two repeats are required")
    if args.reuse_completed_run and args.command != "protocol":
        parser.error("--reuse-completed-run is only available for protocol")
    from autospire.replay.config import load_config
    from autospire.replay_next.artifacts import atomic_json, read_package

    root = Path.cwd()
    config = load_config(args.config, {"engine": args.engine, "output": args.run}, root=root)
    os.environ["AUTOSPIRE_DOTNET"] = config["dotnet"]
    started = time.perf_counter()
    report: dict[str, Any] = {
        "command": args.command,
        "config": config,
        "pythonpath": os.environ.get("PYTHONPATH"),
    }
    if args.command == "run":
        from autospire.replay_next.batch import run_batch

        result = run_batch(config, root)
        report["summary"] = result["summary"]
    elif args.command == "audit":
        from autospire.replay_next.audit import audit

        result = audit(
            argparse.Namespace(
                run=args.run.resolve(),
                initial=None,
                baseline=None,
                manifest=None,
                output=args.run.resolve() / "regression.json",
                workers=config["workers"],
                timeout=config["worker_timeout"],
            )
        )
        report.update({k: v for k, v in result.items() if k not in {"rows", "conditions"}})
    elif args.command == "repeat":
        from autospire.replay_next.audit_playback import run_isolated_replay

        run = json.loads((args.run / "run.json").read_text())
        if not args.package:
            parser.error("repeat requires fixed --package inputs")
        rows: list[dict[str, Any]] = []
        walls: list[float] = []
        # Repetitions are sequential rounds; sources within each round use fixed concurrency.
        for iteration in range(args.repeats):
            round_started = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(config["workers"]) as pool:
                futures = {
                    pool.submit(
                        run_isolated_replay,
                        package.resolve(),
                        Path(run["snapshot"]),
                        dotnet=config["dotnet"],
                        timeout=config["worker_timeout"],
                    ): package
                    for package in args.package
                }
                current = []
                for future in concurrent.futures.as_completed(futures):
                    result = future.result()
                    result.pop("actions", None)
                    result.pop("boundaries", None)
                    current.append({"package": str(futures[future]), **result})
            wall = time.perf_counter() - round_started
            walls.append(wall)
            rows.append({"iteration": iteration, "wall_seconds": wall, "rows": current})
        report.update(
            rounds=rows,
            replay_errors=sum(r["status"] != "passed" for round_ in rows for r in round_["rows"]),
            wall_mean=statistics.mean(walls),
            wall_stdev=statistics.stdev(walls),
            cache_condition="first observed round and later OS-warm rounds; fresh native processes; no OS cache flush",
        )
    else:
        from autospire.game.engine import EngineClient, EngineError
        from autospire.replay_next.runtime import action_guard

        if len(args.package) != 1:
            parser.error("protocol requires one healthy terminal package without restore")
        package = read_package(args.package[0])
        program = package["program"]
        if program["end"]["kind"] not in {"victory", "death"} or any(
            i["op"] == "restore" for i in program["instructions"]
        ):
            parser.error("protocol requires healthy terminal IR without restore")
        command = {
            k: v
            for k, v in program["start"].items()
            if k not in {"replay_checkpoints", "replay_reconstruction", "replay_evidence",
                         "replay_reward_checkpoints"}
        }
        rows = []
        # Each repeat launches a fresh process, executes the legal IR path to terminal,
        # then measures a second start in that same healthy process. It is not training.
        for iteration in range(args.repeats):
            launch = time.perf_counter()
            client = (EngineClient(Path(config["engine"]), allow_run_reuse=True)
                      if args.reuse_completed_run else EngineClient(Path(config["engine"])))
            ready_seconds = time.perf_counter() - launch
            try:
                begin = time.perf_counter()
                frame = client.request(command)
                first_start = time.perf_counter() - begin
                requests = 0
                automatic_actions = 0
                external_actions = 0
                transport_seconds = 0.0
                path_started = time.perf_counter()
                for instruction in program["instructions"]:
                    if instruction["op"] == "action":
                        action = {
                            "cmd": "action", "action": instruction["action"],
                            "args": instruction["args"],
                        }
                        if (action_guard(frame, action, program["start"]["ascension"])
                                != instruction["guard"]):
                            raise ValueError("protocol path guard differs from verified IR")
                        before = time.perf_counter()
                        frame = client.request(action)
                        transport_seconds += time.perf_counter() - before
                        requests += 1
                        external_actions += 1
                    for receipt in instruction.get("automatic", []):
                        # Conditional imports preserve the frozen v3 reproduction path.
                        from autospire.game.automatic import advance
                        from autospire.replay_next.projection import boundary_projection
                        from autospire.replay_next.runtime import visible

                        action = dict(cmd="action", action=receipt["action"], args=receipt["args"])
                        if (action_guard(frame, action, program["start"]["ascension"])
                                != receipt["guard"]):
                            raise ValueError("protocol automatic action guard mismatch")
                        before = time.perf_counter()
                        automatic_result = advance(client, frame, max_steps=1)
                        transport_seconds += time.perf_counter() - before
                        if (len(automatic_result.steps) != 1
                                or automatic_result.steps[0].command != action
                                or automatic_result.steps[0].executed != receipt["executed"]
                                or automatic_result.steps[0].completed != receipt["completed"]
                                or automatic_result.stop != receipt["stop"]
                                or boundary_projection(visible(automatic_result.state),
                                                       ascension=program["start"]["ascension"])
                                != receipt["boundary"]):
                            raise ValueError("protocol automatic receipt mismatch")
                        frame = automatic_result.state
                        requests += 1
                        automatic_actions += 1
                path_seconds = time.perf_counter() - path_started
                if frame["decision"] != "game_over":
                    raise ValueError("protocol path did not reach healthy terminal")
                if bool(frame.get("victory")) != (program["end"]["kind"] == "victory"):
                    raise ValueError("protocol terminal result differs from verified IR")
                before = time.perf_counter()
                restart_error = None
                try:
                    restarted = client.request(command | ({"reuse_completed_run": True}
                                                          if args.reuse_completed_run else {}))
                except EngineError as exc:
                    restart_error = str(exc)
                restart_seconds = time.perf_counter() - before
                first_action = next(i if i["op"] == "action" else i["automatic"][0]
                                    for i in program["instructions"]
                                    if i["op"] in {"action", "advance"})
                restart_command = {
                    "cmd": "action",
                    "action": first_action["action"],
                    "args": first_action["args"],
                }
                if restart_error is None and (
                    action_guard(restarted, restart_command, command["ascension"])
                    != first_action["guard"]
                ):
                    raise ValueError("healthy restart did not reproduce the initial decision guard")
                rows.append(
                    {
                        "iteration": iteration,
                        "ready_seconds": ready_seconds,
                        "first_start_seconds": first_start,
                        "healthy_restart_attempt_seconds": restart_seconds,
                        "healthy_restart_seconds": restart_seconds
                        if restart_error is None
                        else None,
                        "restart_status": "passed" if restart_error is None else "failed",
                        "restart_error": restart_error,
                        "restart_initial_guard_matches": True if restart_error is None else None,
                        "terminal": frame["decision"],
                        "native_victory": frame.get("victory"),
                        "restart_decision": restarted["decision"]
                        if restart_error is None
                        else None,
                        "action_requests": requests,
                        "external_actions": external_actions,
                        "automatic_actions": automatic_actions,
                        "path_wall_seconds": path_seconds,
                        "request_roundtrip_seconds": transport_seconds,
                        "python_guard_and_loop_seconds": path_seconds - transport_seconds,
                    }
                )
            finally:
                client.close()
        report.update(
            rows=rows,
            protocol_errors=sum(r["restart_status"] == "failed" for r in rows),
            package=str(args.package[0]),
            reuse_completed_run=args.reuse_completed_run,
            segmentation="request roundtrip combines native advance/wait, native snapshot/serialization, pipe and Python parse/validation; not separately identifiable without native instrumentation",
            counters=dict(Counter(i["op"] for i in program["instructions"])),
        )
    report["measurement"] = measurement(started)
    atomic_json(args.output, report)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in {"rounds", "rows", "config"}}, indent=2
        )
    )
    return int(
        bool(
            report.get("audit_errors")
            or report.get("replay_errors")
            or report.get("protocol_errors")
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
