"""Native P0 and training encoding supply benchmark. Build the release engine first with vendor/spire-sim/tools/build_campaign.py."""

import argparse
import ctypes
import json
import os
import platform
import subprocess
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
FORK = ROOT / "vendor/spire-sim"
RELEASE = FORK / "target/campaign/release"


def vocabulary(path: Path) -> str:
    from autospire.engine.mechanism_review import reviewed_effects
    from autospire.engine.training_vocabulary import compile_vocabulary, native_catalog
    from autospire.engine.vocab_policy import load_vocab_policy

    lib = ctypes.CDLL(str(RELEASE / ("libspire_native.dylib" if platform.system() == "Darwin" else "libspire_native.so")))
    plan = compile_vocabulary(native_catalog(lib, FORK), reviewed_effects(ROOT), load_vocab_policy(ROOT))
    path.write_bytes(plan.payload)
    return plan.vocabulary_id


def compile_driver(binary: Path) -> None:
    native = RELEASE / "libspire_native.rlib"
    if not native.exists():
        raise SystemExit(__doc__)
    # Cargo places dependencies under deps or in per-crate build directories.
    paths = {lib.parent for lib in RELEASE.rglob("lib*") if lib.is_file()}
    command = [
        "rustc",
        "--edition=2021",
        "-O",
        str(Path(__file__).with_suffix(".rs")),
        "-o",
        str(binary),
        "--extern",
        f"spire_native={native}",
        "--extern",
        "serde_json",
    ]
    for path in sorted(paths):
        command.extend(("-L", str(path)))
    subprocess.run(command, check=True)


def summarize(batch: dict) -> bool:
    runs = batch["runs"]
    counts = Counter(run["status"] for run in runs)
    batch.update({key: counts[key] for key in ("victory", "death", "failed", "truncated")})
    batch["terminal"] = counts["victory"] + counts["death"]
    for key in ("native_steps", "actions", "substantive"):
        batch[key] = sum(run[key] for run in runs)
        batch[key + "_per_s"] = batch[key] / batch["wall_s"]
    batch["forced"] = batch["actions"] - batch["substantive"]
    batch["terminal_per_s"] = batch["terminal"] / batch["wall_s"]
    steady = batch["steady_wall_s"]
    batch["tail_wall_s"] = batch["wall_s"] - steady
    batch["tail_substantive"] = batch["substantive"] - batch["steady_substantive"]
    for window in ("steady", "tail"):
        elapsed = batch[window + "_wall_s"]
        batch[window + "_substantive_per_s"] = batch[window + "_substantive"] / elapsed if elapsed else None
    return batch["terminal"] == len(runs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", nargs="+", type=int, default=[1, 2, 4])
    parser.add_argument("--instances", nargs="+", type=int, help="Active games per setting, default one per worker")
    parser.add_argument("--modes", nargs="+", choices=("raw", "encoded"), default=["raw"])
    parser.add_argument("--games", type=int, default=32, help="Measured games per thread setting")
    parser.add_argument("--warmup", type=int, default=4, help="Separate cold games per thread setting")
    parser.add_argument("--max-steps", type=int, default=4096, help="Native step limit per game")
    parser.add_argument("--seed", type=int, required=True, help="First game ID. Each warmup and measured game consumes one ID")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.games, args.max_steps, *args.threads) <= 0 or args.warmup < 0 or max(args.threads) > args.games:
        parser.error("Require positive steps, games >= threads >= 1 and warmup >= 0")
    if args.instances and (min(args.instances) < max(args.threads) or max(args.instances) > args.games):
        parser.error("Require games >= instances >= threads for the full grid")
    if args.output and args.output.exists():
        parser.error("Output already exists. Choose a new path or reuse the prior measurement.")
    stride = args.games + args.warmup
    settings = [(mode, t, n) for mode in args.modes for t in args.threads for n in (args.instances or [t])]
    if args.seed < 0 or args.seed + stride * len(settings) > 2**64:
        parser.error("Game IDs must fit in u64")
    results = []
    complete = True
    with TemporaryDirectory() as tmp:
        binary = Path(tmp) / "bench_native"
        compile_driver(binary)
        plan = Path(tmp) / "vocabulary.json"
        vocabulary_id = vocabulary(plan) if "encoded" in args.modes else None
        for i, (mode, threads, instances) in enumerate(settings):
            params = (args.seed + i * stride, args.games, threads, args.warmup, args.max_steps, instances)
            cmd = [str(binary), *map(str, params)]
            if mode == "encoded":
                cmd.append(str(plan))
            result = json.loads(subprocess.check_output(cmd))
            result["mode"] = mode
            result["complete"] = True
            for label, expected in (("warmup", args.warmup), ("measured", args.games)):
                batch = result[label]
                result["complete"] &= summarize(batch) and len(batch["runs"]) == expected
            complete &= result["complete"]
            results.append(result)
    report = {
        "phase": "P0" if not args.instances and args.modes == ["raw"] else "2.5",
        "vocabulary_id": vocabulary_id,
        "machine": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "device": "cpu",
        "precision": None,
        "policy": "seeded LCG candidate index",
        "character": "IRONCLAD",
        "ascension": 0,
        "privileged_frame": True,
        "first_seed": args.seed,
        "games": args.games,
        "warmup_games": args.warmup,
        "max_steps": args.max_steps,
        "measured_includes_cold_start": not args.warmup,
        "effective_training_decisions": None,
        "wall_scope": "Worker creation through join including resets and split observations, excluding build and process startup",
        "service_scope": "Overlapping worker totals. Observation breakdown is partial. Encoded mode includes forced settlement and training columns, excludes trajectory retention and cross-game packing.",
        "steady_scope": "Until final game slot assigned. Workers rotate their own instances, refilling from one shared counter.",
        "complete": complete,
        "results": results,
    }
    data = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x") as stream:
            stream.write(data + "\n")
    else:
        print(data)
    if not complete:
        raise SystemExit("Incomplete benchmark. See failed and truncated runs in JSON.")


if __name__ == "__main__":
    main()
