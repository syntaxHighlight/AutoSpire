"""Validate a complete conversion batch and produce its versioned acceptance report."""

import argparse
import collections
import gzip
import hashlib
import json
from pathlib import Path


def stop_category(row):
    if row.get("success"):
        return "complete"
    error = row.get("error", "")
    if error.startswith("excluded_"):
        return "excluded"
    if error in {
        "unsupported_version",
        "declared_gameplay_mod",
        "multiplayer",
        "unsupported_run_modifiers",
    }:
        return "unsupported_environment"
    if "crystal sphere" in error:
        return "unsupported_crystal_sphere"
    if error in {"not terminal", "missing terminal", "incomplete_capture"}:
        return "nonterminal_recording"
    if error == "unsupported reload/gap":
        return "unsupported_reload"
    if error.startswith(("worker_", "engine")):
        return "execution_error"
    return "state_or_adapter_mismatch"


def build_report(dataset):
    manifest = json.loads((dataset / "manifest.json").read_text())
    rows = json.loads((dataset / "conversion-summary.json").read_text())
    expected = {r["run_hash"]: r for r in manifest["runs"] if "path" in r}
    if len(rows) != len(expected) or {r["run_hash"] for r in rows} != set(expected):
        raise ValueError("Incomplete or duplicate conversion results")
    converters, engines = set(), set()
    records = []
    noncombat_total = 0
    noncombat_partial = 0
    decisions = collections.Counter()
    for row in rows:
        key = row["run_hash"]
        raw = gzip.decompress(Path(expected[key]["path"]).read_bytes())
        digest = hashlib.sha256(raw).hexdigest()
        if digest != expected[key]["sha256"] or digest != row.get("source_sha256"):
            raise ValueError(f"Source evidence missing or changed: {key}")
        if row.get("replay_eligibility_version") != 1:
            raise ValueError(f"Unscreened result: {key}")
        converters.add(row["converter_sha256"])
        engines.add(json.dumps(row["engine_fingerprint"], sort_keys=True))
        sample_path = dataset / "converted" / f"{key}.samples.jsonl.gz"
        samples = gzip.decompress(sample_path.read_bytes())
        lines = samples.splitlines()
        if len(lines) != row["samples"] or (row.get("excluded") and lines):
            raise ValueError(f"Invalid sample count: {key}")
        noncombat_count = 0
        for line in lines:
            sample = json.loads(line)
            if sample.get("replay_profile") != row["replay_profile"]:
                raise ValueError(f"Sample profile mismatch: {key}")
            if "replay_evidence" in sample["observation"]:
                raise ValueError(f"Replay evidence leaked: {key}")
            if sample.get("sample_scope") == "noncombat":
                scope = sample.get("validation_scope")
                if (
                    scope not in {"following_checked_combat", "full_run"}
                    or (scope == "full_run" and not row.get("success"))
                    or not sample["sequence"] <= sample.get("validated_at_sequence", -1)
                    <= row["last_sequence"]
                ):
                    raise ValueError(f"Invalid noncombat validation boundary: {key}")
                noncombat_count += 1
            if sample.get("action"):
                decisions[sample["observation"]["decision"]] += 1
        if noncombat_count != row.get("noncombat_samples", 0):
            raise ValueError(f"Noncombat sample count mismatch: {key}")
        noncombat_total += noncombat_count
        if not row.get("success"):
            noncombat_partial += noncombat_count
        records.append(
            {
                **{
                    k: v
                    for k, v in row.items()
                    if k not in {"actions", "seed_hash", "player_group", "engine_fingerprint"}
                },
                "category": stop_category(row),
                "samples_sha256": hashlib.sha256(samples).hexdigest(),
            }
        )
    if len(converters) != 1 or len(engines) != 1:
        raise ValueError("Mixed converter or engine versions")
    return {
        "dataset_version": manifest.get("dataset_version", dataset.name),
        "converter_sha256": next(iter(converters)),
        "engine_fingerprint": json.loads(next(iter(engines))),
        "counts": {
            "input_runs": len(rows),
            "usable_runs": sum(r["samples"] > 0 for r in rows),
            "completed_combats": sum(r["completed_combats"] for r in rows),
            "samples": sum(r["samples"] for r in rows),
            "noncombat_samples": noncombat_total,
            "noncombat_samples_from_partial_runs": noncombat_partial,
            "full_runs": sum(bool(r.get("success")) for r in rows),
            "full_victory_runs": sum(bool(r.get("success") and r.get("victory")) for r in rows),
            "configured_full_runs": sum(
                bool(r.get("success") and r["replay_profile"]["origin"] == "inferred") for r in rows
            ),
        },
        "categories": dict(collections.Counter(r["category"] for r in records)),
        "samples_by_decision": dict(decisions),
        "stop_reasons": dict(collections.Counter(r.get("error", "complete") for r in rows)),
        "runs": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    report = build_report(args.dataset)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: report[k] for k in ("counts", "categories")}))


if __name__ == "__main__":
    main()
