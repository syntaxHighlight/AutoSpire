"""Accept complete conversion batches before exposing their report statistics."""

import collections
import json

from autospire.replay.validation.evidence import validate_samples, validate_source
from autospire.replay.validation.fingerprints import BatchVersions
from autospire.replay.validation.recovery import validate_recovery
from autospire.replay.validation.statistics import stop_category, summarize


def build_report(dataset, *, allow_unknown_environment=False):
    manifest = json.loads((dataset / "manifest.json").read_text())
    rows = json.loads((dataset / "conversion-summary.json").read_text())
    expected = {r["run_hash"]: r for r in manifest["runs"] if "path" in r}
    if len(rows) != len(expected) or {r["run_hash"] for r in rows} != set(expected):
        raise ValueError("Incomplete or duplicate conversion results")
    versions = BatchVersions()
    records = []
    decisions = collections.Counter()
    noncombat_total = 0
    noncombat_partial = 0
    for row in rows:
        exit_proof = validate_source(
            row,
            expected[row["run_hash"]],
            allow_unknown_environment=allow_unknown_environment,
        )
        validate_recovery(row)
        versions.include(row)
        samples_sha256, noncombat_count, sample_decisions = validate_samples(
            dataset, row, exit_proof
        )
        decisions.update(sample_decisions)
        noncombat_total += noncombat_count
        if not row.get("success"):
            noncombat_partial += noncombat_count
        records.append(
            {
                **{
                    key: value
                    for key, value in row.items()
                    if key not in {"actions", "seed_hash", "player_group", "engine_fingerprint"}
                },
                "category": stop_category(row),
                "samples_sha256": samples_sha256,
            }
        )
    return {
        "dataset_version": manifest.get("dataset_version", dataset.name),
        **versions.checked(),
        "contains_unknown_environment_candidates": any(
            row.get("replay_eligibility_version") == 2 for row in rows
        ),
        **summarize(rows, records, decisions, noncombat_total, noncombat_partial),
    }
