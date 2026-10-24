"""Runtime assertions preserve replay snapshots; digest audits require explicit opt-in."""

import json
import socket
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from game.runtime import OUTPUT_DIRECTORY, REQUIRED_RUNTIME_FILES
from replay.artifacts import read_json, write_json
from replay.playback.verification import verify_program
from replay.runtime import identities, prepare_snapshot, verification_identity, verification_key
from tests.training.preprocessing.test_core import make_cohort
from training.preprocessing.runtime import export_runtime, freeze_export_runtime
from training.preprocessing.worker import file_hash, run_worker, validate_publication


@pytest.fixture
def engine(tmp_path: Path) -> Path:
    directory = tmp_path / 'engine'
    for relative in REQUIRED_RUNTIME_FILES:
        path = directory / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{}' if path.suffix == '.json' else 'fixture')
    return directory


def test_default_runtime_is_reused_unchanged(tmp_path: Path) -> None:
    config = make_cohort(tmp_path).config
    original = dict(snapshot='original-snapshot', identities=dict(engine='frozen'))
    assert export_runtime(config, original) is original
    freeze_export_runtime(original)
    assert original == dict(snapshot='original-snapshot', identities=dict(engine='frozen'))
    assert not config.output.exists()


@pytest.mark.parametrize('explicit_dotnet', [False, True])
def test_matching_local_runtime_is_an_assertion_only(
    tmp_path: Path, engine: Path, explicit_dotnet: bool,
) -> None:
    dotnet = Path(sys.executable).resolve()
    versions = identities(engine, dotnet=dotnet)
    # Local Python edits must not replace the frozen replay Python implementation.
    versions.update(compiler='frozen-compiler', executor='frozen-executor', policy='frozen-policy')
    original = dict(snapshot='original-snapshot', identities=versions, dotnet=str(dotnet))
    config = replace(make_cohort(tmp_path).config, engine=engine,
                     dotnet=dotnet if explicit_dotnet else None)
    assert export_runtime(config, original) is original
    freeze_export_runtime(original)
    assert not config.output.exists()
    assert original['identities'] == versions


def test_matching_engine_and_dotnet_accept_legacy_environment_provenance(
    tmp_path: Path, engine: Path,
) -> None:
    dotnet = Path(sys.executable).resolve()
    versions = dict(identities(engine, dotnet=dotnet), environment='a' * 64)
    original = dict(snapshot='original-snapshot', identities=versions, dotnet=str(dotnet),
                    dotnet_sha256=file_hash(dotnet))
    config = replace(make_cohort(tmp_path).config, engine=engine, dotnet=dotnet)
    assert export_runtime(config, original) is original


@pytest.mark.parametrize('damage', ['engine', 'environment', 'both'])
def test_different_local_runtime_requires_rebuilding_replay(
    tmp_path: Path, engine: Path, damage: str,
) -> None:
    dotnet = Path(sys.executable).resolve()
    versions = identities(engine, dotnet=dotnet)
    original = dict(snapshot='original-snapshot', identities=versions, dotnet=str(dotnet))
    if damage in ('engine', 'both'):
        (engine / OUTPUT_DIRECTORY / 'Sts2Headless.dll').write_text('modified engine')
    selected_dotnet = dotnet
    if damage in ('environment', 'both'):
        selected_dotnet = tmp_path / 'dotnet'
        selected_dotnet.write_text('#!/bin/sh\nexit 0\n')
        selected_dotnet.chmod(0o755)
    config = replace(make_cohort(tmp_path).config, engine=engine, dotnet=selected_dotnet)
    changed = 'engine, environment' if damage == 'both' else damage
    with pytest.raises(ValueError, match=changed + ' identity.*rebuild replay'):
        export_runtime(config, original)
    assert original == dict(snapshot='original-snapshot', identities=versions, dotnet=str(dotnet))
    assert not config.output.exists()


@pytest.mark.parametrize('missing', [False, True])
def test_asserted_dotnet_must_be_executable(
    tmp_path: Path, engine: Path, missing: bool,
) -> None:
    dotnet = tmp_path / 'dotnet'
    if not missing:
        dotnet.write_text('not executable')
    config = replace(make_cohort(tmp_path).config, engine=engine, dotnet=dotnet)
    with pytest.raises(ValueError, match='dotnet executable is unavailable'):
        export_runtime(config, {})
    assert not config.output.exists()


@pytest.mark.parametrize('mode', ['frozen', 'export'])
@pytest.mark.parametrize('digest', [None, 'different-from-source'])
def test_execution_publication_does_not_check_digests(mode: str, digest: str | None) -> None:
    package = dict(verification=dict(key='source-key', digest='source-digest'))
    runtime = dict(mode=mode, identities=dict(engine='selected', compiler='unused'))
    proof: dict[str, Any] = dict(mode=mode, source_key='source-key',
        runtime_identity=dict(engine='selected'), passes=1,
        replay_status='completed', verification_status='not_run')
    result: dict[str, Any] = dict(replay_status='completed', verification_status='not_run')
    if digest is not None:
        result['digest'] = digest
    payload = dict(status='passed', result=result, verification=proof)
    assert validate_publication(payload, package, runtime) == proof
    assert 'digest' not in proof


@pytest.mark.parametrize('damage', ['missing', 'runtime', 'source', 'passes', 'status', 'audit'])
def test_execution_publication_requires_bound_single_execution(damage: str) -> None:
    package = dict(verification=dict(key='source-key'))
    runtime = dict(identities=dict(engine='selected'))
    proof: dict[str, Any] = dict(mode='frozen', source_key='source-key',
        runtime_identity=dict(engine='selected'), passes=1,
        replay_status='completed', verification_status='not_run')
    payload: dict[str, Any] = dict(status='passed', result=dict(
        replay_status='completed', verification_status='not_run'), verification=proof)
    if damage == 'missing':
        payload.pop('verification')
    elif damage == 'runtime':
        proof['runtime_identity'] = dict(engine='other')
    elif damage == 'source':
        proof['source_key'] = 'other'
    elif damage == 'passes':
        proof['passes'] = 2
    elif damage == 'status':
        payload['result']['replay_status'] = 'failed'
    else:
        payload['result']['verification_status'] = 'passed'
    with pytest.raises(ValueError, match='verification|playback'):
        validate_publication(payload, package, runtime)


@pytest.mark.parametrize('damage', ['missing', 'runtime', 'source', 'passes', 'outcome'])
def test_reverification_requires_runtime_bound_proof(damage: str) -> None:
    package = dict(verification=dict(key='old-key', digest='old-digest', actions=3))
    runtime = dict(mode='reverify', identities=dict(engine='new', compiler='unused'))
    proof: dict[str, Any] = dict(mode='reverify', source_key='old-key',
        runtime_identity=dict(engine='new'), digest='new-digest', passes=2)
    payload: dict[str, Any] = dict(status='passed', result=dict(digest='new-digest', actions=3),
                                   verification=proof)
    assert validate_publication(payload, package, runtime) == proof
    if damage == 'missing':
        payload.pop('verification')
    elif damage == 'runtime':
        proof['runtime_identity'] = dict(engine='old')
    elif damage == 'source':
        proof['source_key'] = 'another-package'
    elif damage == 'passes':
        proof['passes'] = 1
    else:
        payload['result']['actions'] = 4
    with pytest.raises(ValueError, match='verification|outcome'):
        validate_publication(payload, package, runtime)


@pytest.mark.parametrize('unstable', [False, True])
@pytest.mark.parametrize('audit', [False, True])
def test_replay_frozen_engine_executes_once_unless_explicitly_audited(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, engine: Path, unstable: bool, audit: bool,
) -> None:
    cohort = make_cohort(tmp_path)
    frame = json.loads((cohort.inputs.directory / 'a.records.json').read_bytes())[0]['observation']
    frame['autospire']['state'] = {key: value for key, value in frame.items() if key != 'autospire'}
    launches = tmp_path / 'engine-launches.txt'
    script = '''import json, sys
from pathlib import Path
with Path(LAUNCHES).open('a') as stream: stream.write('launch' + chr(10))
frame = json.loads(FRAME)
frame['replay_operation'] = dict(executed=True, completed=True, finished_combats=0)
print(json.dumps(dict(type='ready', replay_execution_version=1)), flush=True)
for line in sys.stdin:
    if json.loads(line)['cmd'] == 'quit': break
    print(json.dumps(frame), flush=True)
'''.replace('FRAME', repr(json.dumps(frame))).replace('LAUNCHES', repr(str(launches)))
    if unstable:
        script = script.replace("frame['replay_operation']",
            "import uuid\nframe['autospire']['state']['fixture_nonce'] = uuid.uuid4().hex\n"
            "frame['replay_operation']")
    executable = engine / OUTPUT_DIRECTORY / 'Sts2Headless.dll'
    executable.write_text(script)
    dotnet = Path(sys.executable).resolve()
    monkeypatch.setenv('AUTOSPIRE_DOTNET', str(dotnet))
    original_versions = identities(engine, dotnet=dotnet)
    original_snapshot = prepare_snapshot(tmp_path / 'original', engine)
    package_path = cohort.inputs.directory / cohort.inputs.rows[0]['package']
    package = read_json(package_path)
    native = verify_program(package['program'], engine)
    package['verification'].update(identity=verification_identity(original_versions),
        key=verification_key(package['program'], original_versions), digest=native['digest'],
        **{key: native[key] for key in ('actions', 'external_actions', 'automatic_actions',
                                        'completed_combats', 'native_result')})
    write_json(package_path, package)
    original_package = json.dumps(package, sort_keys=True)
    config = replace(cohort.config, engine=engine, dotnet=dotnet)
    original = dict(identities=original_versions, dotnet=str(dotnet),
                    dotnet_sha256=file_hash(dotnet), snapshot=str(original_snapshot),
                    snapshot_identity=original_snapshot.name)
    runtime = export_runtime(config, original)
    assert runtime is original
    freeze_export_runtime(runtime)
    if audit:
        runtime = dict(runtime, mode='reverify')
    assert not config.output.exists()  # check/plan never publishes a snapshot.
    assert runtime['snapshot'] == str(original_snapshot)
    # Playback must use the frozen engine even after the local build changes.
    executable.write_text('raise RuntimeError("local engine must not be used")')
    ipc = tmp_path / 'ipc'
    ipc.mkdir()
    pinned_package = ipc / 'package.json'
    pinned_package.write_text(original_package)
    job = ipc / 'job.json'
    job.write_text(json.dumps(dict(runtime, package=str(pinned_package),
        package_sha256=file_hash(pinned_package), timeout=15)))
    launches.unlink()  # Exclude the source-package audit from export execution counts.

    def read_messages(reader: socket.socket) -> list[dict[str, Any]]:
        with reader.makefile('rb') as incoming:
            return [json.loads(line) for line in incoming]

    sender, reader = socket.socketpair()
    with sender, reader, ThreadPoolExecutor(max_workers=1) as pool:
        incoming = pool.submit(read_messages, reader)
        if unstable and audit:
            with pytest.raises(ValueError, match='worker exited 1'):
                run_worker(job, timeout=15, stopping=threading.Event(), stream=sender)
        else:
            run_worker(job, timeout=15, stopping=threading.Event(), stream=sender)
        messages = incoming.result(timeout=5)
    payload = messages[-1]['payload']
    assert messages[-1]['type'] == 'result'
    if unstable and audit:
        assert payload['status'] == 'failed'
        assert 'not independently reproducible' in payload['error']
    else:
        proof = validate_publication(payload, package, runtime)
        assert proof['passes'] == (2 if audit else 1)
        assert proof['mode'] == ('reverify' if audit else 'frozen')
        if not audit:
            assert 'digest' not in proof and 'digest' not in payload['result']
            assert proof['replay_status'] == 'completed'
            assert proof['verification_status'] == 'not_run'
        assert payload['result']['operation_completed']
        records = [message['record'] for message in messages[:-1]]
        assert len(records) == payload['result']['actions']
        assert all('observation' in record and 'after' in record for record in records)
        assert 'records' not in payload['result']
    assert not (ipc / 'result.json').exists()
    assert launches.read_text().splitlines() == ['launch'] * (2 if audit else 1)
    assert json.dumps(read_json(package_path), sort_keys=True) == original_package
