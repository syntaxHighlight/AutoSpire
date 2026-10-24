"""Public batch, cache, standalone playback and publication contracts."""

import fcntl
import gzip
import hashlib
import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
import yaml

from replay.artifacts import DATABASE_NAME, exists, read_json, write_json
from replay.config import load_config
from replay.jobs.batch import run_batch
from replay.package import read_package
from replay.playback.package import replay_package
from replay.runtime import compile_identity, export_identity, verification_key
from replay.snapshot import atomic_json
from tests.fixtures.replay_inputs import external_source


def test_five_persistent_lanes_run_concurrently_and_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from replay.jobs import batch
    from replay.jobs.report import source_report

    sources = [dict(run_hash=str(index), sha256=str(index)) for index in range(10)]
    monkeypatch.setattr(batch, 'check_batch', lambda *args: dict(
        source_count=len(sources), manifests={'test': dict(runs=sources)}))
    monkeypatch.setattr(batch, 'identities', lambda *args, **kwargs: {'compiler': 'fixed'})
    monkeypatch.setattr(batch, 'prepare_snapshot', lambda *args: tmp_path / 'snapshot')
    barrier = threading.Barrier(5, timeout=10)
    lanes: list['Lane'] = []

    class Lane:
        def __init__(self, *args: object) -> None:
            self.jobs = 0
            self.closed = False
            lanes.append(self)

        def run(self, path: Path, job_id: str, *, timeout: float) -> dict[str, Any]:
            self.jobs += 1
            barrier.wait()
            job = json.loads(path.read_text())
            atomic_json(path.parent / 'result.json', source_report(
                job['source'], job_id=job_id, error='fixture_no_package'))
            return {}

        def close(self) -> None:
            self.closed = True

        def cancel(self) -> None:
            barrier.abort()
            self.closed = True

    monkeypatch.setattr(batch, 'WorkerLane', Lane)
    config = dict(output=str(tmp_path / 'output'), engine=str(tmp_path / 'engine'),
                  dotnet='dotnet', workers=5, worker_timeout=30, search_limit=32,
                  backtrack_limit=256, recovery='auto', reload_limit=8,
                  initialization='infer', initialization_history='off',
                  reuse=False, session_reuse=True)
    report = run_batch(config, tmp_path)
    assert len(lanes) == 5
    assert all(lane.jobs == 2 and lane.closed for lane in lanes)
    assert len(report['rows']) == 10
    assert all(row['error'] == 'fixture_no_package' for row in report['rows'])


@pytest.mark.integration
def test_persistent_batch_publishes_executed_ir_without_extra_verification(tmp_path):
    root = Path(__file__).resolve().parents[3]
    engine, dotnet = os.environ.get('AUTOSPIRE_ENGINE'), os.environ.get('AUTOSPIRE_DOTNET')
    if not engine or not dotnet:
        pytest.skip('requires pinned sources and native engine')
    sources = [external_source(run_hash)
               for run_hash in ("ab86d673b028db0f", "6f7d841fbdf0bb23")]
    assert len(sources) == 2
    cohort = tmp_path/'sources.json'
    atomic_json(cohort, {'runs': sources})
    config_path = tmp_path/'run.yaml'
    config_path.write_text(yaml.safe_dump(dict(engine=engine, dotnet=dotnet, output=str(tmp_path/'output'),
        workers=1, worker_timeout=90, session_reuse=True, reuse=False,
        sources=[dict(name='fixed', manifest=str(cohort))])))
    config = load_config(config_path, {}, root=root)
    report = run_batch(config, root)
    assert all('verification_status' not in row and 'package' in row for row in report['rows'])
    assert len({row['worker_pid'] for row in report['rows']}) == 1
    assert max(row['process_reuse']['hits'] for row in report['rows']) > 0
    assert sum(row['native_launches'] for row in report['rows']) == 1
    assert not (tmp_path/'output/.candidates').exists()



@pytest.mark.integration
def test_batch_isolates_rejection_reuses_verified_ir_and_replays_without_sources(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[3]
    engine, dotnet = os.environ.get("AUTOSPIRE_ENGINE"), os.environ.get("AUTOSPIRE_DOTNET")
    if not engine or not dotnet:
        pytest.skip("requires pinned real sources and engine")
    source = external_source("6f7d841fbdf0bb23")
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
            committed = read_json(Path(config['output']) / 'status.json')
            assert event['completed'] == len(committed['rows'])
            assert event['combats'] == committed['summary']['completed_combats']
        progress.append(event)
    first = run_batch(config, root, on_progress=observe)
    saved_run = read_json(Path(config['output']) / 'run.json')
    assert saved_run['options']['time_budget'] == config['worker_timeout'] * 0.75
    assert [e['completed'] for e in progress if e['phase'] == 'running'] == [0, 1, 2, 3]
    assert progress[-1]['phase'] == 'complete'
    assert 'verified' not in progress[-1]
    assert progress[-1]['unpublished'] == 2
    rows = {row["run_hash"]: row for row in first["rows"]}
    good = rows[source["run_hash"]]
    assert "verification_status" not in good
    assert good["source_win_label"] == 1
    assert good["native_result"] == "victory"
    assert rows["unsupported_v6"]["compile_status"] == "rejected"
    assert "v7 required" in rows["unsupported_v6"]["error"]
    assert rows["unsupported_rune"]["compile_status"] == "rejected"
    assert "_RUNE" in rows["unsupported_rune"]["error"]
    snapshot = Path(read_json(Path(config["output"]) / "run.json")["snapshot"])
    assert not (snapshot / "snapshot/src/training").exists()
    # Every imported project module must resolve inside the frozen worker files;
    # an editable installation must not silently fill a missing dependency.
    script = '''
import sys
from pathlib import Path
import replay.jobs.worker
import replay.compilation.compiler
assert all(Path(module.__file__).is_relative_to(sys.argv[1])
           for name, module in sys.modules.items()
           if name.split(".")[0] in {"replay", "game"} and getattr(module, "__file__", None))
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
    assert read_json(Path(config["output"]) / "run.json")["snapshot"] == str(snapshot)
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
    assert replayed['verification_status'] == 'not_run'
    assert replayed['actions'] == package['verification']['actions']
    corrupt = read_json(package_path)
    corrupt["program"]["instructions"][0]["args"]["option_index"] = 999
    broken = tmp_path / "broken.json"
    broken.write_text(json.dumps(corrupt))
    with pytest.raises(ValueError, match="content hash"):
        read_package(broken)
    timed_out = run_batch(dict(config, output=str(tmp_path / "timed-out"), worker_timeout=0.01), root)
    assert all("verification_status" not in row and "package" not in row
               and row["worker_error"] == "worker_timeout" for row in timed_out["rows"])
    (snapshot / "snapshot/src/replay/compilation/compiler.py").write_text("# corrupted frozen code\n")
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


def test_frozen_compiler_includes_candidate_scheduler(tmp_path: Path, runtime_engine: Path) -> None:
    from replay.runtime import CODE, prepare_snapshot

    engine = runtime_engine
    snapshot = prepare_snapshot(tmp_path / 'output', engine)
    assert 'replay/compilation/scheduling.py' in CODE['compiler']
    assert 'replay/compilation/crystal.py' in CODE['compiler']
    script = '''
from pathlib import Path
import sys
from replay.compilation.compiler import compile_replay
from replay.compilation import scheduling
from replay import runtime
from replay.jobs import worker
from replay.playback import package
for module in (scheduling, runtime, worker, package):
    assert Path(module.__file__).is_relative_to(Path(sys.argv[1]) / 'snapshot/src')
'''
    subprocess.run([sys.executable, '-c', script, str(snapshot)], cwd=tmp_path,
                   env=dict(os.environ, PYTHONPATH=str(snapshot / 'snapshot/src')),
                   check=True, timeout=30)


def test_solver_version_is_provenance_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runtime_engine: Path,
) -> None:
    from replay import runtime

    dotnet = tmp_path / 'dotnet'
    dotnet.write_bytes(b'fixed runtime')
    original = runtime.identities(runtime_engine, dotnet=dotnet)
    version = runtime.importlib.metadata.version
    monkeypatch.setattr(runtime.importlib.metadata, 'version',
                        lambda name: 'another-solver' if name == 'z3-solver' else version(name))
    assert runtime.identities(runtime_engine, dotnet=dotnet) == original
    assert runtime.provenance()['z3-solver'] == 'another-solver'


@pytest.mark.parametrize('mode', ['auto', 'off', 'fixed'])
def test_batch_learns_only_for_subsequently_started_jobs(tmp_path, monkeypatch, mode):
    from replay.jobs import batch
    from replay.package import PACKAGE_FORMAT
    from replay.playback.verification import digest

    versions = dict(compiler='compiler', engine='engine')
    sources = [dict(run_hash=name, sha256=name) for name in ('a', 'b', 'c')]
    monkeypatch.setattr(batch, 'check_batch', lambda *args: dict(
        source_count=3, manifests={'test': dict(runs=sources)}))
    monkeypatch.setattr(batch, 'identities', lambda *args, **kwargs: versions)
    monkeypatch.setattr(batch, 'prepare_snapshot', lambda *args: tmp_path / 'snapshot')
    fixture = Path(__file__).parents[2] / 'fixtures/replay/ir-v5-nested.json'
    jobs = []

    class Worker:
        def __init__(self, command, **kwargs):
            self.path = Path(command[-1])

        def wait(self, **kwargs):
            job = json.loads(self.path.read_text())
            jobs.append(job)
            program = json.loads(fixture.read_text())
            program['start']['replay_locked_epochs'] = ['IRONCLAD5_EPOCH']
            program.setdefault('metadata', {}).update(
                source=dict(sha256=job['source']['sha256']), initialization=dict(origin='inferred'))
            identity = dict(engine='engine')
            package = dict(format=PACKAGE_FORMAT, program=program, ir_sha256=digest(program),
                           compile_key=job['compile_key'], compilation=dict(status='executed_complete'),
                           verification=dict(identity=identity,
                           key=digest(dict(ir=digest(program), verification=identity)),
                           guarantees=dict(structure=True, native_actions=True, independent_replay=False)))
            atomic_json(self.path.parent / 'package.json', package)
            atomic_json(self.path.parent / 'result.json', dict(run_hash=job['source']['run_hash'],
                        compile_status='complete', verification_status='not_run', replay_status='not_run'))
            return 0

    monkeypatch.setattr(batch.subprocess, 'Popen', Worker)
    fixed = tmp_path / 'fixed'
    fixed.mkdir()
    write_json(fixed / 'status.json', dict(rows=[]))
    config = dict(output=str(tmp_path / 'output'), engine=str(tmp_path / 'engine'), dotnet='dotnet',
                  workers=1, worker_timeout=60, search_limit=32, backtrack_limit=256,
                  recovery='auto', reload_limit=8, initialization='infer', reuse=False)
    if mode != 'auto':  # Exercise omission, not just the explicit auto spelling.
        config['initialization_history'] = str(fixed) if mode == 'fixed' else 'off'
    report = run_batch(config, tmp_path)
    assert len(report['rows']) == 3
    histories = [job['options'].get('initialization_history', []) for job in jobs]
    assert [[r['source_sha256'] for r in history] for history in histories] == (
        [[], ['a'], ['a', 'b']] if mode == 'auto' else [[], [], []])
    for job, history in zip(jobs, histories):
        assert job['compile_key'] == compile_identity(job['source'], versions, job['options'])
        if mode != 'off':
            history_hash = hashlib.sha256(json.dumps(history, sort_keys=True).encode()).hexdigest()
            assert read_json(Path(config['output']) / 'initialization-history' /
                             (history_hash + '.json')) == history


@pytest.mark.parametrize("trigger", ["completion", "submission"])
def test_batch_interruption_cancels_queued_sources(tmp_path, monkeypatch, trigger):
    from replay.jobs import batch
    from replay.jobs.lane import WorkerLane

    sources = [dict(run_hash=str(i), sha256=str(i)) for i in range(12)]
    monkeypatch.setattr(batch, 'check_batch', lambda *args: dict(
        source_count=len(sources), manifests={'test': dict(runs=sources)}))
    monkeypatch.setattr(batch, 'identities', lambda *args, **kwargs: {'compiler': 'fixed'})
    monkeypatch.setattr(batch, 'prepare_snapshot', lambda *args: tmp_path/'snapshot')
    if trigger == 'submission':
        submit = batch.concurrent.futures.ThreadPoolExecutor.submit
        submitted = []
        def interrupted_submit(pool, *args, **kwargs):
            if submitted:
                raise KeyboardInterrupt('cancel while submitting')
            submitted.append(True)
            return submit(pool, *args, **kwargs)
        monkeypatch.setattr(batch.concurrent.futures.ThreadPoolExecutor, 'submit', interrupted_submit)
    marker = tmp_path/'started.jsonl'
    worker = '''
import json, pathlib, sys, time
for line in sys.stdin:
    task = json.loads(line)
    path = pathlib.Path(task['job_path'])
    job = json.loads(path.read_text())
    with open(sys.argv[1], 'a') as stream: stream.write(job['source']['run_hash']+'\\n')
    time.sleep(.1)
    row=dict(job_id=task['job_id'],run_hash=job['source']['run_hash'],compile_status='failed',
             verification_status='not_run',replay_status='not_run',actions=0,completed_combats=0)
    (path.parent/'result.json').write_text(json.dumps(row))
    print(json.dumps(task),flush=True)
'''
    monkeypatch.setattr(batch, 'WorkerLane', lambda command, environment, log: WorkerLane(
        [sys.executable, '-u', '-c', worker, str(marker)], environment, log))
    config = dict(output=str(tmp_path/'output'), engine=str(tmp_path/'engine'), dotnet='dotnet',
                  workers=1, worker_timeout=10, search_limit=32, backtrack_limit=256,
                  recovery='auto', reload_limit=8, initialization='off', reuse=False,
                  session_reuse=True)
    def interrupt(event):
        if event.get('completed') == 1:
            raise KeyboardInterrupt('cancel after first source')
    with pytest.raises(KeyboardInterrupt):
        run_batch(config, tmp_path, on_progress=interrupt)
    # The next source may already be in flight when completion is delivered;
    # queued sources cannot launch after cancellation.
    assert len(marker.read_text().splitlines() if marker.exists() else []) <= 2
    assert not list((tmp_path/'output').glob('packages/**/*.json'))


@pytest.fixture
def sql_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> tuple[dict[str, object], list[str]]:
    """Exercise batch publication and actual package validation without a native engine."""
    from replay.jobs import batch
    from replay.jobs.report import source_report
    from replay.package import make_package
    from replay.playback.verification import digest

    sources = [dict(run_hash=name, sha256=name) for name in ('a', 'b')]
    versions = dict(compiler='compiler', engine='engine')
    monkeypatch.setattr(batch, 'check_inputs', lambda *args: dict(
        source_count=2, manifests={'test': dict(runs=sources)}))
    monkeypatch.setattr(batch, 'identities', lambda *args, **kwargs: versions)
    monkeypatch.setattr(batch, 'prepare_snapshot', lambda *args: tmp_path / 'snapshot')
    monkeypatch.setattr(batch, 'validate_snapshot', lambda path: path.name)
    launched: list[str] = []
    fixture = Path(__file__).parents[2] / 'fixtures/replay/ir-v5-nested.json'

    class Worker:
        def __init__(self, command: list[str], **kwargs: object) -> None:
            self.path = Path(command[-1])
            assert self.path.is_file()  # IPC is still materialized on disk.

        def wait(self, **kwargs: object) -> int:
            job = json.loads(self.path.read_text())
            launched.append(job['source']['run_hash'])
            program = json.loads(fixture.read_text())
            program.setdefault('metadata', {})['end'] = dict(kind='recording_exit', at={})
            program['metadata']['source'] = dict(
                id=job['source']['run_hash'], sha256=job['source']['sha256'])
            package = make_package(dict(program=program, digest=digest(program),
                validation=dict(structure=True, native_actions=True, independent_replay=False),
                operation_completed=True, status='executed_complete', error='source_eof',
                failure_at=None, search_attempts=0, timings=dict(compile=0, verification=0),
                completed_combats=0, actions=0, native_result='victory', external_actions=0,
                automatic_actions=0), versions, job['compile_key'])
            atomic_json(self.path.parent / 'package.json', package)
            atomic_json(self.path.parent / 'result.json', source_report(job['source'], package))
            return 0

    monkeypatch.setattr(batch.subprocess, 'Popen', Worker)
    config: dict[str, object] = dict(output=str(tmp_path / 'output'), engine=str(tmp_path / 'engine'),
        dotnet='dotnet', workers=2, worker_timeout=30, search_limit=32, backtrack_limit=256,
        recovery='auto', reload_limit=8, initialization='off', reuse=True,
        include_noncombat=True, diagnostics='off', sources=[])
    return config, launched


def test_sql_batch_reuses_packages_and_resumes_without_json_copies(
    tmp_path: Path, sql_batch: tuple[dict[str, object], list[str]],
) -> None:
    config, launched = sql_batch
    output = Path(str(config['output']))
    first = run_batch(config, tmp_path)
    assert sorted(launched) == ['a', 'b']
    assert (output / DATABASE_NAME).is_file()
    assert read_json(output / 'status.json')['rows'] == first['rows']
    assert not list(output.rglob('*.json'))
    for row in first['rows']:
        assert exists(Path(row['package']))
        assert read_package(Path(row['package']))['compile_key']
    launched.clear()
    second = run_batch(config, tmp_path)
    assert all(row['reused'] for row in second['rows'])
    assert not launched
    resumed = run_batch(config, tmp_path, resume=True)
    assert resumed['rows'] == second['rows']
    assert not launched
    assert not list(output.rglob('*.json'))


def test_resume_keeps_completed_rows_and_only_builds_unfinished_sources(
    tmp_path: Path, sql_batch: tuple[dict[str, object], list[str]],
) -> None:
    config, launched = sql_batch
    config['reuse'] = False
    output = Path(str(config['output']))
    first = run_batch(config, tmp_path)
    metadata = read_json(output / 'run.json')
    package_path = Path(first['rows'][0]['package'])
    package = read_package(package_path)
    # Interrupt after one published source; resume must only rebuild source b.
    write_json(output / 'status.json', dict(rows=first['rows'][:1], elapsed_seconds=10))
    launched.clear()
    resumed = run_batch(config, tmp_path, resume=True)
    assert launched == ['b']
    assert resumed['rows'][0] == first['rows'][0]
    assert resumed['elapsed_seconds'] >= 10
    assert read_json(output / 'run.json') == metadata
    assert not list(output.rglob('*.json'))
    assert read_json(output / 'status.json')['rows'] == resumed['rows']
    assert read_package(package_path) == package
    assert (output / DATABASE_NAME).is_file()
    # The next fresh batch can reuse both packages from SQL.
    launched.clear()
    reused = run_batch(dict(config, reuse=True), tmp_path)
    assert all(row['reused'] for row in reused['rows'])
    assert not launched


def test_output_checks_use_sql_identity_over_stale_legacy_marker(
    tmp_path: Path, sql_batch: tuple[dict[str, object], list[str]],
) -> None:
    from replay.jobs import batch

    config, _ = sql_batch
    output = Path(str(config['output']))
    run_batch(config, tmp_path)
    (output / 'run.json').write_text('{"format": "stale legacy runner"}')
    batch.check_batch(config, tmp_path)
    write_json(output / 'run.json', {'format': 'unsupported'})
    with pytest.raises(ValueError, match='isolated from the legacy'):
        batch.check_batch(config, tmp_path)


@pytest.mark.parametrize('resume', [False, True])
def test_batch_rejects_old_nonempty_output(
    tmp_path: Path, sql_batch: tuple[dict[str, object], list[str]], resume: bool,
) -> None:
    config, launched = sql_batch
    output = Path(str(config['output']))
    output.mkdir()
    atomic_json(output / 'run.json', {'format': 'autospire-ir-batch-v1'})
    atomic_json(output / 'status.json', {'rows': []})
    with pytest.raises(ValueError, match='nonempty output has no IR batch identity'):
        run_batch(config, tmp_path, resume=resume)
    assert not launched
    assert not (output / DATABASE_NAME).exists()


def test_read_package_validates_sql_content(
    tmp_path: Path, sql_batch: tuple[dict[str, object], list[str]],
) -> None:
    config, _ = sql_batch
    report = run_batch(config, tmp_path)
    path = Path(report['rows'][0]['package'])
    package = read_package(path)
    package['ir_sha256'] = 'wrong'
    write_json(path, package)
    with pytest.raises(ValueError, match='IR content hash mismatch'):
        read_package(path)


@pytest.mark.parametrize(('output_relative', 'first_source'), [
    ('packages/batch', 'a'),
    ('batch', 'packages'),
    ('packages', 'packages'),
])
def test_batch_reserved_path_names_publish_and_reuse_in_one_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
    sql_batch: tuple[dict[str, object], list[str]],
    output_relative: str, first_source: str,
) -> None:
    from replay.jobs import batch

    config, launched = sql_batch
    output = tmp_path / output_relative
    config = dict(config, output=str(output))
    sources = [dict(run_hash=name, sha256=name) for name in (first_source, 'b')]
    monkeypatch.setattr(batch, 'check_inputs', lambda *args: dict(
        source_count=2, manifests={'test': dict(runs=sources)}))
    report = run_batch(config, tmp_path)
    assert sorted(launched) == sorted([first_source, 'b'])
    assert all(row['compile_status'] == 'complete' and 'package' in row for row in report['rows'])
    assert read_json(output / 'status.json')['rows'] == report['rows']
    for row in report['rows']:
        path = Path(row['package'])
        assert path.parent == output / 'packages' / row['run_hash']
        assert read_package(path)['program']['metadata']['source']['id'] == row['run_hash']
        assert not path.exists()
    assert list(tmp_path.rglob(DATABASE_NAME)) == [output / DATABASE_NAME]
    assert not list(output.rglob('*.json'))
    launched.clear()
    reused = run_batch(config, tmp_path)
    assert all(row['reused'] for row in reused['rows'])
    assert not launched
    assert list(tmp_path.rglob(DATABASE_NAME)) == [output / DATABASE_NAME]


@pytest.mark.parametrize('key,value', [('workers', 1), ('worker_timeout', 60),
                                      ('diagnostics', 'failures'), ('reuse', False)])
def test_resume_accepts_operational_configuration_changes(
    tmp_path: Path, sql_batch: tuple[dict[str, object], list[str]], key: str, value: object,
) -> None:
    config, launched = sql_batch
    first = run_batch(config, tmp_path)
    output = Path(str(config['output']))
    write_json(output / 'status.json', dict(rows=first['rows'][:1], elapsed_seconds=0))
    launched.clear()
    resumed = run_batch(dict(config, **{key: value}), tmp_path, resume=True)
    expected_launches = ['b'] if key in {'worker_timeout', 'reuse'} else []
    assert launched == expected_launches
    assert resumed['rows'][0] == first['rows'][0]
    old = read_package(Path(first['rows'][1]['package']))
    new = read_package(Path(resumed['rows'][1]['package']))
    assert (old['compile_key'] != new['compile_key']) == (key == 'worker_timeout')


def test_resume_rejects_changed_replay_semantics(
    tmp_path: Path, sql_batch: tuple[dict[str, object], list[str]],
) -> None:
    config, _ = sql_batch
    run_batch(config, tmp_path)
    with pytest.raises(ValueError, match='replay semantics'):
        run_batch(dict(config, recovery='off'), tmp_path, resume=True)
