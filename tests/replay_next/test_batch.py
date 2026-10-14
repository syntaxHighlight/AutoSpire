"""Public batch, cache, standalone playback and publication contracts."""

import fcntl
import gzip
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from autospire.replay.config import load_config
from autospire.replay_next.artifacts import (
    atomic_json,
    compile_identity,
    export_identity,
    read_package,
    replay_package,
    verification_key,
)
from autospire.replay_next.batch import run_batch


@pytest.mark.integration
def test_batch_isolates_rejection_reuses_verified_ir_and_replays_without_sources(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[2]
    manifest = root / ".local/data/replay-regression-victories-v2/manifest.json"
    engine, dotnet = os.environ.get("AUTOSPIRE_ENGINE"), os.environ.get("AUTOSPIRE_DOTNET")
    if not engine or not dotnet or not manifest.exists():
        pytest.skip("requires pinned real sources and engine")
    source = next(row for row in json.loads(manifest.read_text())["runs"]
                  if row["run_hash"] == "6f7d841fbdf0bb23")
    logs = [json.loads(line) for line in gzip.decompress(Path(source["path"]).read_bytes()).splitlines()]
    logs[0]["replay_version"] = 6
    raw = b"\n".join(json.dumps(row).encode() for row in logs) + b"\n"
    rejected_path = tmp_path / "v6.jsonl.gz"
    rejected_path.write_bytes(gzip.compress(raw))
    rejected = dict(source, run_hash="unsupported_v6", path=str(rejected_path),
                    sha256=hashlib.sha256(raw).hexdigest())
    logs[0]["replay_version"] = 7
    next(row for row in logs if row["t"] == "acquire")["id"] = "CURSE_RUNE"
    raw = b"\n".join(json.dumps(row).encode() for row in logs) + b"\n"
    rune_path = tmp_path / "rune.jsonl.gz"
    rune_path.write_bytes(gzip.compress(raw))
    rune = dict(source, run_hash="unsupported_rune", path=str(rune_path),
                sha256=hashlib.sha256(raw).hexdigest())
    cohort = tmp_path / "manifest.json"
    cohort.write_text(json.dumps({"runs": [source, rejected, rune]}))
    config_path = tmp_path / "run.yaml"
    config_path.write_text(yaml.safe_dump(dict(
        engine=engine, dotnet=dotnet, output=str(tmp_path / "run"), workers=2,
        worker_timeout=60, search_limit=64, sources=[dict(name="fixed", manifest=str(cohort))])))
    config = load_config(config_path, {}, root=root)
    progress = []
    def observe(event):
        if event['phase'] in {'running', 'complete'}:
            committed = json.loads((Path(config['output']) / 'status.json').read_text())
            assert event['completed'] == len(committed['rows'])
            assert event['combats'] == committed['summary']['completed_combats']
        progress.append(event)
    first = run_batch(config, root, on_progress=observe)
    saved_run = json.loads((Path(config['output']) / 'run.json').read_text())
    assert saved_run['options']['time_budget'] == config['worker_timeout'] * 0.75
    assert [e['completed'] for e in progress if e['phase'] == 'running'] == [0, 1, 2, 3]
    assert progress[-1]['phase'] == 'complete'
    assert progress[-1]['verified'] == 1
    assert progress[-1]['unpublished'] == 2
    rows = {row["run_hash"]: row for row in first["rows"]}
    good = rows[source["run_hash"]]
    assert good["verification_status"] == "passed"
    assert good["source_win_label"] == 1
    assert good["native_result"] == "victory"
    assert rows["unsupported_v6"]["compile_status"] == "rejected"
    assert "v7 required" in rows["unsupported_v6"]["error"]
    assert rows["unsupported_rune"]["compile_status"] == "rejected"
    assert "_RUNE" in rows["unsupported_rune"]["error"]
    snapshot = Path(json.loads((Path(config["output"]) / "run.json").read_text())["snapshot"])
    assert not (snapshot / "snapshot/src/autospire/training").exists()
    # Every imported project module must resolve inside the frozen worker files;
    # an editable installation must not silently fill a missing dependency.
    script = '''
import sys
from pathlib import Path
import autospire.replay_next.worker
import autospire.replay_next.compiler
assert all(Path(module.__file__).is_relative_to(sys.argv[1])
           for name, module in sys.modules.items()
           if name.startswith("autospire") and getattr(module, "__file__", None))
'''
    subprocess.run([sys.executable, "-c", script, str(snapshot)], cwd=tmp_path, check=True,
                   env=dict(os.environ, PYTHONPATH=str(snapshot / "snapshot/src")), timeout=30)
    second = run_batch(dict(config, diagnostics="off" if config["diagnostics"] != "off" else "failures"),
                       root, on_progress=observe)
    assert progress[-1]['reused'] == 1
    cached = next(row for row in second["rows"] if row["run_hash"] == source["run_hash"])
    assert cached["reused"]
    assert cached.keys() == good.keys()
    assert cached["search_attempts"] == good["search_attempts"]
    assert json.loads((Path(config["output"]) / "run.json").read_text())["snapshot"] == str(snapshot)
    with (Path(config["output"]) / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(ValueError, match="运行中的任务"):
            run_batch(config, root)
    package_path = Path(good["package"])
    package = read_package(package_path)
    def forbidden(*args, **kwargs):
        raise AssertionError("standalone replay read the raw source")
    with monkeypatch.context() as offline:
        offline.setattr(gzip, "decompress", forbidden)
        replayed = replay_package(package_path, Path(engine))
    assert replayed["digest"] == package["verification"]["digest"]
    corrupt = json.loads(package_path.read_text())
    corrupt["program"]["instructions"][0]["args"]["option_index"] = 999
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(corrupt))
    with pytest.raises(ValueError, match="content hash"):
        read_package(broken)
    timed_out = run_batch(dict(config, output=str(tmp_path / "timed-out"), worker_timeout=0.01), root)
    assert all(row["verification_status"] == "not_run" and "package" not in row
               and row["worker_error"] == "worker_timeout" for row in timed_out["rows"])
    (snapshot / "snapshot/src/autospire/replay_next/compiler.py").write_text("# corrupted frozen code\n")
    with pytest.raises(ValueError, match="frozen runtime files changed"):
        run_batch(config, root)


def test_interrupted_atomic_publication_preserves_the_previous_bundle(tmp_path, monkeypatch):
    path = tmp_path / "package.json"
    atomic_json(path, {"generation": "verified-old"})
    def interrupted(*args, **kwargs):
        raise OSError("injected publication interruption")
    monkeypatch.setattr(os, "replace", interrupted)
    with pytest.raises(OSError, match="interruption"):
        atomic_json(path, {"generation": "unpublished-new"})
    assert json.loads(path.read_text()) == {"generation": "verified-old"}


def test_compiler_verifier_and_exporter_caches_have_distinct_dependencies():
    source = dict(run_hash="source", sha256="source-hash", replay_profile={"unlock_profile": "all"})
    versions = dict(compiler="compiler-1", executor="executor-1", policy="policy-1",
                    engine="engine-1", protocol="protocol-1", environment="environment-1")
    program = dict(start={"seed": "fixed"}, instructions=[])
    compiled = compile_identity(source, versions, {"search_limit": 32})
    verified = verification_key(program, versions)
    assert compile_identity(source, versions, {"search_limit": 0}) != compiled
    assert compile_identity(dict(source, replay_profile={"unlock_profile": "changed"}), versions,
                            {"search_limit": 32}) != compiled
    assert verification_key(program, dict(versions, compiler="compiler-2")) == verified
    for field in ("executor", "policy", "engine", "protocol", "environment"):
        assert verification_key(program, dict(versions, **{field: "changed"})) != verified
    assert verification_key(dict(program, start={"seed": "changed"}), versions) != verified
    package = {"verification": {"key": verified}}
    assert export_identity(package, "exporter-1", {}) != export_identity(package, "exporter-2", {})
