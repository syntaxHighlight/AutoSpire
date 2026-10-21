"""Admitted source bytes are reusable; newly produced records remain checked."""

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from replay.artifacts import read_json, write_json
from replay.playback.verification import digest
from replay.runtime import verification_key
from replay.source.storage import read_source
from tests.training.data.test_replay_sql import make_inputs
from training.data import replay


def save_package(path: Path, package: dict[str, Any]) -> None:
    package['ir_sha256'] = digest(package['program'])
    package['verification']['key'] = verification_key(package['program'], {})
    write_json(path, package)


@pytest.mark.parametrize('player', ['missing', None, ''])
def test_single_trace_without_player_is_loaded_for_training(tmp_path: Path, player: str | None) -> None:
    inputs = make_inputs(tmp_path)
    inputs.rows = inputs.rows[:1]
    row = inputs.rows[0]
    package_path = tmp_path / row['package']
    package = read_json(package_path)
    source = package['program']['metadata']['source']
    if player == 'missing':
        source.pop('player')
    else:
        source['player'] = row['source']['player_token'] = player
    row['player_group'] = None
    save_package(package_path, package)
    inputs.save_manifest()
    dataset = replay.prepare_trace_inputs(tmp_path)
    assert dataset.train == (0,) and dataset.validation == ()
    assert len(dataset.trajectories[dataset.train[0]]) == 1


@pytest.mark.parametrize('change', ['group', 'missing_group', 'listed_player', 'forged_package',
                                    'missing_package_player'])
def test_known_player_bindings_cannot_be_forged_or_erased(tmp_path: Path, change: str) -> None:
    inputs = make_inputs(tmp_path)
    row = inputs.rows[0]
    row['source']['player_token'] = 'a'
    package_path = tmp_path / row['package']
    package = read_json(package_path)
    if change == 'group':
        row['player_group'] = hashlib.sha256(b'foreign').hexdigest()
    elif change == 'missing_group':
        row['player_group'] = None
    elif change == 'listed_player':
        row['source']['player_token'] = 'foreign'
    elif change == 'forged_package':
        package['program']['metadata']['source']['player'] = 'foreign'
        row['player_group'] = hashlib.sha256(b'foreign').hexdigest()
    else:
        package['program']['metadata']['source'].pop('player')
        row['player_group'] = None
    save_package(package_path, package)
    with pytest.raises(ValueError, match='source grouping'):
        replay.validate_trace_admission(tmp_path, row, None)


@pytest.mark.parametrize('location', ['package', 'binding'])
@pytest.mark.parametrize('player', [0, False, [], {}])
def test_invalid_player_types_are_rejected(tmp_path: Path, location: str, player: object) -> None:
    inputs = make_inputs(tmp_path)
    row = inputs.rows[0]
    package_path = tmp_path / row['package']
    package = read_json(package_path)
    if location == 'package':
        package['program']['metadata']['source']['player'] = player
    else:
        row['source']['player_token'] = player
    save_package(package_path, package)
    with pytest.raises(ValueError, match='invalid source player'):
        replay.validate_trace_admission(tmp_path, row, None)


@pytest.mark.parametrize('field,value', [('id', 'other'), ('character', 'SILENT'),
                                       ('seed', 'other'), ('ascension', 1), ('sha256', 'f' * 64)])
def test_source_identity_stays_bound_to_journal(tmp_path: Path, field: str, value: object) -> None:
    inputs = make_inputs(tmp_path)
    row = inputs.rows[0]
    package_path = tmp_path / row['package']
    package = read_json(package_path)
    package['program']['metadata']['source'][field] = value
    save_package(package_path, package)
    with pytest.raises(ValueError, match='identity mismatch|source grouping|content hash mismatch'):
        replay.validate_trace_admission(tmp_path, row, None)


def test_admission_reuses_source_bytes_and_rejects_wrong_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    inputs = make_inputs(tmp_path)
    row = inputs.rows[0]
    binding = dict(row['source'], path=str(inputs.database))
    raw = read_source(binding)
    expected = replay.validate_trace_admission(tmp_path, row, None)

    def unexpected_read(*args: Any, **kwargs: Any) -> bytes:
        raise AssertionError('already read source must not be read again')

    monkeypatch.setattr(replay, 'read_source', unexpected_read)
    assert replay.validate_trace_admission(tmp_path, row, None, raw_source=raw) == expected
    with pytest.raises(ValueError, match='content hash mismatch'):
        replay.validate_trace_admission(tmp_path, row, None, raw_source=raw + b' ')


@pytest.mark.parametrize('change', ['count', 'kind', 'command', 'metadata'])
def test_record_binding_remains_independent_of_source_admission(tmp_path: Path, change: str) -> None:
    inputs = make_inputs(tmp_path)
    row = inputs.rows[0]
    program = read_json(tmp_path / row['package'])['program']
    records = json.loads((tmp_path / row['records']).read_bytes())
    replay.validate_trace_records(program, records)
    if change == 'count':
        records.clear()
    elif change == 'kind':
        records[0]['kind'] = 'restore'
    elif change == 'command':
        records[0]['command']['action'] = 'end_turn'
    else:
        records[0]['metadata'] = {'origin': 'automatic'}
    with pytest.raises(ValueError, match='complete retained IR|differs from retained IR'):
        replay.validate_trace_records(program, records)


@pytest.mark.parametrize('operation', ['capture', 'restore'])
def test_record_binding_checks_control_names(operation: str) -> None:
    program = {'instructions': [{'op': operation, 'name': 'saved'}]}
    replay.validate_trace_records(program, [{'kind': operation, 'name': 'saved'}])
    with pytest.raises(ValueError, match='control'):
        replay.validate_trace_records(program, [{'kind': operation, 'name': 'other'}])
