"""Declared runtime boundaries used by input validation and frozen playback."""

from pathlib import Path

import pytest

from replay.runtime import identities, prepare_snapshot, validate_snapshot


def test_logs_do_not_change_runtime_identity_or_snapshot(tmp_path: Path, runtime_engine: Path) -> None:
    engine = runtime_engine
    dotnet = tmp_path / 'dotnet'
    dotnet.write_bytes(b'runtime')
    before = identities(engine, dotnet=dotnet)
    snapshot = prepare_snapshot(tmp_path / 'snapshots', engine)
    logs = engine / 'logs'
    logs.mkdir()
    (logs / 'run.log').write_text('new historical output')
    assert identities(engine, dotnet=dotnet) == before
    assert prepare_snapshot(tmp_path / 'snapshots', engine) == snapshot
    assert not (snapshot / 'engine/logs').exists()
    frozen_logs = snapshot / 'engine/logs'
    frozen_logs.mkdir()
    (frozen_logs / 'native.log').write_text('generated native output')
    assert validate_snapshot(snapshot) == snapshot.name
    assert prepare_snapshot(tmp_path / 'snapshots', engine) == snapshot


@pytest.mark.parametrize('relative', [
    'lib/SmartFormat.dll', 'lib/System.IO.Hashing.dll',
    'src/Sts2Headless/bin/Debug/net9.0/GodotSharp.dll',
    'src/Sts2Headless/bin/Debug/net9.0/Sts2Headless.runtimeconfig.json',
    'localization_eng/cards.json', 'localization_zhs/ancients.json',
])
def test_missing_runtime_dependency_fails_before_freezing(
    tmp_path: Path, runtime_engine: Path, relative: str,
) -> None:
    (runtime_engine / relative).unlink()
    with pytest.raises(ValueError, match='missing runtime dependency'):
        prepare_snapshot(tmp_path / 'snapshots', runtime_engine)


@pytest.mark.parametrize('relative', ['lib/Extra.dll', 'localization_eng/new_table.json',
                                     'src/Sts2Headless/bin/Debug/net9.0/locale/Extra.resources.dll'])
def test_dynamic_runtime_additions_are_fingerprinted(
    tmp_path: Path, runtime_engine: Path, relative: str,
) -> None:
    dotnet = tmp_path / 'dotnet'
    dotnet.write_bytes(b'runtime')
    before = identities(runtime_engine, dotnet=dotnet)
    extra = runtime_engine / relative
    extra.parent.mkdir(parents=True, exist_ok=True)
    extra.write_text('{}' if extra.suffix == '.json' else 'additional assembly')
    after = identities(runtime_engine, dotnet=dotnet)
    assert after['engine'] != before['engine']
    extra.write_text('{"changed": "value"}' if extra.suffix == '.json' else 'changed assembly')
    assert identities(runtime_engine, dotnet=dotnet)['engine'] != after['engine']
    extra.unlink()
    assert identities(runtime_engine, dotnet=dotnet) == before


def test_runtime_cannot_escape_snapshot_by_symlink(tmp_path: Path, runtime_engine: Path) -> None:
    external = tmp_path / 'external.dll'
    external.write_bytes(b'external assembly')
    (runtime_engine / 'lib/Extra.dll').symlink_to(external)
    with pytest.raises(ValueError, match='outside engine'):
        prepare_snapshot(tmp_path / 'snapshots', runtime_engine)


def test_native_launch_uses_only_its_own_library_directory(
    tmp_path: Path, runtime_engine: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import sys

    from game.engine import EngineClient

    capture = tmp_path / 'environment.json'
    launcher = tmp_path / 'dotnet'
    launcher.write_text(
        f'#!{sys.executable}\nimport json, os, sys\n'
        f'with open({str(capture)!r}, "w") as stream: json.dump(dict(os.environ), stream)\n'
        'print(json.dumps({"type": "ready"}), flush=True)\n'
        'sys.stdin.read()\n'
    )
    launcher.chmod(0o755)
    monkeypatch.setenv('AUTOSPIRE_DOTNET', str(launcher))
    monkeypatch.setenv('STS2_LIB', str(tmp_path / 'external-lib'))
    monkeypatch.setenv('STS2_GAME_DIR', str(tmp_path / 'external-game'))
    with EngineClient(runtime_engine):
        environment = json.loads(capture.read_text())
    assert environment['STS2_LIB'] == str(runtime_engine.resolve() / 'lib')
    assert 'STS2_GAME_DIR' not in environment


def test_corrupt_resource_fails_before_freezing(tmp_path: Path, runtime_engine: Path) -> None:
    (runtime_engine / 'localization_eng/cards.json').write_text('{broken')
    with pytest.raises(ValueError, match='invalid runtime JSON'):
        prepare_snapshot(tmp_path / 'snapshots', runtime_engine)


def test_added_dependency_in_existing_snapshot_is_rejected(
    tmp_path: Path, runtime_engine: Path,
) -> None:
    snapshot = prepare_snapshot(tmp_path / 'snapshots', runtime_engine)
    (snapshot / 'engine/lib/Extra.dll').write_bytes(b'unexpected effective dependency')
    with pytest.raises(ValueError, match='frozen runtime files changed'):
        prepare_snapshot(tmp_path / 'snapshots', runtime_engine)


def test_source_edits_change_snapshot_without_invalidating_semantics(
    tmp_path: Path, runtime_engine: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from replay import runtime

    dotnet = tmp_path / 'dotnet'
    dotnet.write_bytes(b'fixed dotnet')
    source = tmp_path / 'worker.py'
    source.write_text('# original implementation\n')
    monkeypatch.setattr(runtime, 'source_files', lambda paths: {'worker.py': source})
    before = identities(runtime_engine, dotnet=dotnet)
    first = prepare_snapshot(tmp_path / 'output', runtime_engine)
    source.write_text('# compatible worker/report edit\n')
    second = prepare_snapshot(tmp_path / 'output', runtime_engine)
    assert second != first
    assert identities(runtime_engine, dotnet=dotnet) == before
    monkeypatch.setattr(runtime, 'COMPILER_VERSION', 'autospire-replay-compiler-v2')
    after = identities(runtime_engine, dotnet=dotnet)
    assert after['compiler'] != before['compiler']
    assert runtime.verification_identity(after) == runtime.verification_identity(before)


@pytest.mark.parametrize('change', ['source', 'addition', 'manifest'])
def test_manual_version_does_not_hide_frozen_snapshot_corruption(
    tmp_path: Path, runtime_engine: Path, change: str,
) -> None:
    snapshot = prepare_snapshot(tmp_path / 'output', runtime_engine)
    assert validate_snapshot(snapshot) == snapshot.name
    if change == 'source':
        (snapshot / 'snapshot/src/replay/jobs/worker.py').write_text('# altered frozen code')
    elif change == 'addition':
        (snapshot / 'snapshot/src/replay/extra.py').write_text('# unexpected module')
    else:
        (snapshot / 'snapshot.json').write_text('{}')
    with pytest.raises(ValueError, match='frozen'):
        validate_snapshot(snapshot)


def test_worker_rejects_modified_snapshot_before_running_compiler(
    tmp_path: Path, runtime_engine: Path,
) -> None:
    import json

    from replay.jobs.worker import execute_job
    from replay.snapshot import atomic_json

    snapshot = prepare_snapshot(tmp_path / 'output', runtime_engine)
    (snapshot / 'snapshot/src/replay/compilation/compiler.py').write_text('# corrupt code')
    job = tmp_path / 'job.json'
    atomic_json(job, dict(source=dict(run_hash='source'), engine=str(snapshot / 'engine'),
                          snapshot_identity=snapshot.name))
    assert execute_job(job) == 0
    report = json.loads((tmp_path / 'result.json').read_text())
    assert report['failure_kind'] == 'infrastructure'
    assert 'frozen runtime files changed' in report['error']
