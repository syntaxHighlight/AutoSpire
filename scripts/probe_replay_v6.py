"""Test cached v6 journals against the converter without exporting training data."""

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

from autospire.replay_compatibility import game_version_matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("data/replay-manifest-v1.json"))
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-hash")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = json.loads(args.manifest.read_text())["runs"]
    if args.run_hash:
        row = next(r for r in rows if r["run_hash"] == args.run_hash)
        raw = gzip.decompress(Path(row["path"]).read_bytes())
        if hashlib.sha256(raw).hexdigest() != row["sha256"]:
            raise ValueError("Source checksum mismatch")
        logs = [json.loads(line) for line in raw.splitlines() if line.strip()]
        header = logs[0]
        if header.get("replay_version") != 6 or not game_version_matches(
            header, row.get("build_id")
        ):
            raise ValueError("Probe requires a v0.111.0 v6 journal")
        spec = importlib.util.spec_from_file_location(
            "convert_replays", Path(__file__).with_name("convert_replays.py")
        )
        assert spec and spec.loader
        converter = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(converter)
        result, samples = converter.convert(logs, args.engine)
        result.pop("actions", None)
        result.update(
            run_hash=row["run_hash"],
            character=header["character"],
            source_sha256=row["sha256"],
            source_build_id_full=header.get("build_id_full"),
            source_replay_version=6,
            experiment_only=True,
            training_eligible=False,
            candidate_samples=len(samples),
            missing_source_evidence=[k for k in ("mods", "full_console") if k not in header],
            engine_fingerprint=converter.engine_fingerprint(args.engine),
            converter_sha256=hashlib.sha256(Path(converter.__file__).read_bytes()).hexdigest(),
        )
        (args.output / f"{row['run_hash']}.json").write_text(json.dumps(result, indent=2) + "\n")
        return
    results = []
    for row in rows:
        with gzip.open(row["path"], "rt") as source:
            header = json.loads(source.readline())
        if header.get("replay_version") != 6:
            continue
        command = [
            sys.executable,
            __file__,
            "--manifest",
            str(args.manifest),
            "--engine",
            str(args.engine),
            "--output",
            str(args.output),
            "--run-hash",
            row["run_hash"],
        ]
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            _, stderr = process.communicate(timeout=90)
            if process.returncode:
                result = {
                    "run_hash": row["run_hash"],
                    "error": stderr[-1500:],
                    "experiment_only": True,
                    "training_eligible": False,
                }
            else:
                result = json.loads((args.output / f"{row['run_hash']}.json").read_text())
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            result = {
                "run_hash": row["run_hash"],
                "error": "probe_timeout",
                "experiment_only": True,
                "training_eligible": False,
            }
        results.append(result)
        print(
            len(results),
            row["run_hash"],
            result.get("completed_combats", 0),
            result.get("error", "complete"),
            flush=True,
        )
        (args.output / "summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
