"""Validate each source, completion proof and sample before batch acceptance."""

import collections
import gzip
import hashlib
import json
from pathlib import Path


def validate_worker_failure(row, source):
    """Recognize only the supervisor's zero-evidence failure, never a conversion."""
    error = row.get("error", "")
    if not (
        set(row) == {"run_hash", "samples", "error"}
        and type(row["samples"]) is int
        and row["samples"] == 0
        and (error == "worker_timeout" or error.startswith(("worker_error: ", "worker_output_error: ")))
    ):
        return False
    raw = gzip.decompress(Path(source["path"]).read_bytes())
    if hashlib.sha256(raw).hexdigest() != source["sha256"]:
        raise ValueError(f"Source evidence missing or changed: {row['run_hash']}")
    return True


def validate_source(row, source, *, allow_unknown_environment=False):
    key = row["run_hash"]
    raw = gzip.decompress(Path(source["path"]).read_bytes())
    digest = hashlib.sha256(raw).hexdigest()
    if digest != source["sha256"] or digest != row.get("source_sha256"):
        raise ValueError(f"Source evidence missing or changed: {key}")
    exit_proof = row.get("recording_end")
    if exit_proof is not None:
        if (
            exit_proof.get("origin") != "checked_recording_exit_v1"
            or exit_proof.get("decision") not in {"map_select", "reward_screen"}
            or exit_proof.get("sequence") != row.get("last_sequence")
            or row.get("error") != "not terminal"
            or row.get("success")
        ):
            raise ValueError(f"Invalid recording-end evidence: {key}")
    if row.get("recording_complete") and not row.get("success"):
        source_end = json.loads(raw.splitlines()[-1])
        if (
            not exit_proof
            or row.get("restart_error")
            or not row.get("samples")
            or source_end.get("t") != "end"
            or source_end.get("s") != row.get("last_sequence")
            or source_end.get("terminal_reason") != "left_run"
            or source_end.get("capture_status") != "complete"
            or source_end.get("is_game_over") is not False
        ):
            raise ValueError(f"Recording completion does not cover source: {key}")
    eligibility = row.get("replay_eligibility_version")
    source_admission = row.get("source_admission", {})
    isolated_candidate = (
        eligibility == 2
        and allow_unknown_environment
        and source_admission.get("environment") == "unknown"
        and source_admission.get("unknown_environment_headers")
    )
    if eligibility != 1 and not isolated_candidate:
        raise ValueError(f"Unscreened result: {key}")
    return exit_proof


def validate_samples(dataset, row, exit_proof):
    key = row["run_hash"]
    source_admission = row.get("source_admission", {})
    decisions = collections.Counter()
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
        if "source_admission" in row and sample.get("source_admission") != source_admission:
            raise ValueError(f"Sample source admission mismatch: {key}")
        if "replay_evidence" in sample["observation"]:
            raise ValueError(f"Replay evidence leaked: {key}")
        if sample.get("sample_scope") == "noncombat":
            scope = sample.get("validation_scope")
            if (
                scope not in {"following_checked_combat", "full_run", "recording_end"}
                or (scope == "full_run" and not row.get("success"))
                or (scope == "recording_end" and not exit_proof)
                or not sample["sequence"]
                <= sample.get("validated_at_sequence", -1)
                <= row["last_sequence"]
            ):
                raise ValueError(f"Invalid noncombat validation boundary: {key}")
            noncombat_count += 1
        if sample.get("action"):
            decisions[sample["observation"]["decision"]] += 1
    if noncombat_count != row.get("noncombat_samples", 0):
        raise ValueError(f"Noncombat sample count mismatch: {key}")
    return hashlib.sha256(samples).hexdigest(), noncombat_count, decisions
