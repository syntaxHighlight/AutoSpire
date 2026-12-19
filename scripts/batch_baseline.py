"""Verify and summarize the archived .local/batch-009 baseline."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / ".local/batch-009"


def summarize() -> None:
    manifest = (SAMPLE / "manifest.json").read_bytes()
    data = json.loads(manifest)
    print(hashlib.sha256(manifest).hexdigest(), data["config"], data["wall_ns"], data["victory"])
    counts = Counter()
    frames = data["frames"]
    for i, record in enumerate(frames):
        raw = (SAMPLE / f"{i:03}.json").read_bytes()
        if hashlib.sha256(raw).hexdigest() != record["sha256"]:
            raise ValueError(f"packet {i} digest mismatch")
        packet = json.loads(raw)
        public = packet.get("public") or {}
        counts[public.get("phase") or packet.get("boundary") or packet["type"]] += 1
        record.update(entities=len(public.get("entities") or ()), size=len(raw))
    print(counts)
    for key in ("entities", "rows", "size", "ffi", "parse", "encode"):
        values = [frame[key] for frame in frames]
        print(key, "reset", values[0], "total", sum(values), "step mean/median", mean(values[1:]), median(values[1:]))


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    summarize()
