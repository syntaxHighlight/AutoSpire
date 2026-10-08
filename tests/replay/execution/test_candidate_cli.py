"""Candidate CLI keeps admission boundaries through export and cache reuse."""

import gzip
import hashlib
import json
import sys

import pytest

import autospire.replay.execution.artifacts as execution_artifacts
import autospire.replay.execution.command as execution_command
import autospire.replay.execution.workers as execution_workers
from autospire.replay.execution import converter


@pytest.mark.parametrize("version,allow,expected", [(6, False, 0), (6, True, 1), (7, False, 1)])
def test_candidate_cli_admission_and_sample_provenance(tmp_path, monkeypatch, version, allow, expected):
    header = dict(t="header", replay_version=version, build_id_full="v0.111.0+41cef1ea",
                  player_count=1, character="IRONCLAD", game_mode="standard", modifiers=[],
                  floor=0, ascension=0, seed="fixture")
    if version == 7:
        header["mods"] = []
    raw = "\n".join(json.dumps(e) for e in [header, dict(t="end", capture_status="complete")]).encode()
    path = tmp_path / "source.gz"
    path.write_bytes(gzip.compress(raw))
    (tmp_path / "manifest.json").write_text(json.dumps({"runs": [dict(
        run_hash="test", path=str(path), sha256=hashlib.sha256(raw).hexdigest(), win=False,
    )]}))
    monkeypatch.setattr(execution_artifacts, "engine_fingerprint", lambda _: {"engine": "test"})
    calls = []

    def convert(*args, **kwargs):
        calls.append(args)
        return {"samples": 1, "completed_combats": 1, "success": True}, [{"observation": {}}]

    monkeypatch.setattr(converter, "convert", convert)
    argv = ["convert", "--dataset", str(tmp_path), "--engine", "unused", "--run-hash", "test"]
    if allow:
        argv.append("--allow-unknown-environment")
    monkeypatch.setattr(sys, "argv", argv)
    execution_command.main()
    result = json.loads((tmp_path / "converted/test.result.json").read_text())
    samples = [json.loads(line) for line in gzip.decompress(
        (tmp_path / "converted/test.samples.jsonl.gz").read_bytes()).splitlines()]
    assert len(calls) == len(samples) == result["samples"] == expected
    assert result["replay_eligibility_version"] == (2 if version == 6 else 1)
    assert result["allow_unknown_environment"] == allow
    if samples:
        assert samples[0]["source_admission"] == result["source_admission"]
        assert "source_admission" not in samples[0]["observation"]
    if allow:
        # A previously allowed candidate may not be reused without the opt-in.
        spawned = []

        class Worker:
            returncode = 1

            def __init__(self, command, **kwargs):
                spawned.append(command)

            def communicate(self, **kwargs):
                return "", "test worker"

        monkeypatch.setattr(execution_workers.subprocess, "Popen", Worker)
        monkeypatch.setattr(sys, "argv", ["convert", "--dataset", str(tmp_path),
                                        "--engine", "unused", "--reuse"])
        execution_command.main()
        assert len(spawned) == 1
        assert "--allow-unknown-environment" not in spawned[0]
        # Same opt-in, but an old HP adapter must also invalidate cached output.
        result["legacy_hp_adapter_sha256"] = "old-adapter"
        (tmp_path / "converted/test.result.json").write_text(json.dumps(result))
        monkeypatch.setattr(sys, "argv", ["convert", "--dataset", str(tmp_path),
                                        "--engine", "unused", "--reuse",
                                        "--allow-unknown-environment"])
        execution_command.main()
        assert len(spawned) == 2
        assert "--allow-unknown-environment" in spawned[1]
