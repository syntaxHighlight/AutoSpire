"""Final reports must reject stale or inconsistent dataset artifacts."""

import gzip
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "report_replays", Path(__file__).parents[1] / "scripts/replays/report_replays.py"
)
assert spec and spec.loader
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize(
    "fault", [None, "source", "duplicate", "excluded", "profile", "noncombat_count", "boundary"]
)
def test_report_validates_source_and_samples(tmp_path, fault):
    raw = b'{"t":"header"}\n'
    source = tmp_path / "raw.gz"
    source.write_bytes(gzip.compress(raw))
    digest = hashlib.sha256(raw).hexdigest()
    (tmp_path / "manifest.json").write_text(
        json.dumps({"runs": [{"run_hash": "a", "path": str(source), "sha256": digest}]})
    )
    profile = {"unlock_profile": "all", "origin": "default"}
    row = {
        "run_hash": "a",
        "source_sha256": digest,
        "replay_eligibility_version": 1,
        "converter_sha256": "v1",
        "engine_fingerprint": {"engine": "a"},
        "samples": 1,
        "completed_combats": 1,
        "replay_profile": profile,
        "success": True,
        "victory": False,
    }
    sample = {"observation": {}, "replay_profile": profile}
    if fault == "source":
        row["source_sha256"] = "wrong"
    if fault == "excluded":
        row["excluded"] = True
    if fault == "profile":
        sample["replay_profile"] = {"unlock_profile": "other"}
    if fault in {"noncombat_count", "boundary"}:
        row.update(noncombat_samples=1, last_sequence=10)
        if fault == "boundary":
            sample.update(
                sample_scope="noncombat", validation_scope="following_checked_combat",
                sequence=5, validated_at_sequence=11,
            )
    (tmp_path / "converted").mkdir()
    (tmp_path / "converted/a.samples.jsonl.gz").write_bytes(
        gzip.compress((json.dumps(sample) + "\n").encode())
    )
    (tmp_path / "conversion-summary.json").write_text(
        json.dumps([row, row] if fault == "duplicate" else [row])
    )
    if fault:
        with pytest.raises(ValueError):
            module.build_report(tmp_path)
    else:
        report = module.build_report(tmp_path)
        assert report["counts"]["full_runs"] == 1
        assert report["counts"]["full_victory_runs"] == 0
        assert report["categories"] == {"complete": 1}
