"""Versioned package publication accepts native traces, without source state proof."""
import json
import os
from pathlib import Path

import pytest

from replay.package import make_package, read_package
from replay.playback.package import audit_package, replay_package
from replay.playback.verification import verify_program
from replay.runtime import identities
from replay.snapshot import atomic_json


@pytest.mark.integration
def test_new_package_replays_without_source_or_training(tmp_path):
    engine = os.environ.get('AUTOSPIRE_ENGINE')
    if not engine:
        pytest.skip('requires pinned engine')
    program = json.loads((Path(__file__).parents[2] / 'fixtures/replay/ir-v5-nested.json').read_text())
    result = verify_program(program, Path(engine))
    result.update(program=program, validation=dict(structure=True, native_actions=True, independent_replay=True),
                  error='source_eof', status='verified_complete', failure_at=None, search_attempts=0,
                  timings=dict(compile=0, verification=0))
    package = make_package(result, identities(Path(engine)), 'test')
    path = tmp_path / 'package.json'
    atomic_json(path, package)
    assert read_package(path)['format'] == 'autospire-executed-ir-v3'
    replayed = replay_package(path, Path(engine), retain_observations=False)
    assert 'digest' not in replayed
    assert replayed['verification_status'] == 'not_run'
    assert audit_package(path, Path(engine))['digest'] == result['digest']
    assert replayed['actions'] == result['actions']
    assert not any('supervised' in r for r in replayed['records'])
    package['format'] = 'autospire-verified-ir-v1'
    atomic_json(path, package)
    with pytest.raises(ValueError, match='unsupported IR package'):
        read_package(path)


def test_incomplete_native_operation_cannot_be_published():
    result = dict(operation_completed=False,
                  validation=dict(structure=True, native_actions=True, independent_replay=True))
    with pytest.raises(ValueError, match='incomplete native operation'):
        make_package(result, {}, 'test')
