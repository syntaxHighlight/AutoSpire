"""Focused tests for one-time migration integrity and missing legacy semantics."""

import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from migrate_action_ir import (
    archive_metadata,
    digest,
    encode,
    iter_sidecar,
    migrate_structure,
    native_command,
    rewrite_archive,
    verify_archive,
)

from game.action_structure import ActionStructure


@pytest.mark.parametrize('selected', [[], ['b', 'a']])
def test_unknown_selection_retains_wire_order_and_cancellation(selected: list[str]) -> None:
    old: dict[str, Any] = dict(schema='autospire-action-structure-v1', revision='r', terminal=False,
        nodes=[], commands=[], selection=dict(candidates=[dict(ref='a', index=0),
        dict(ref='b', index=1)], min_select=1, max_select=2, cancelable=True))
    action = ['select_cards', *selected, 'finish']
    new = migrate_structure(old, {})
    parsed = ActionStructure.from_dict(new)
    assert parsed.selection_order == 'unknown'
    assert parsed.complete_command(parsed.cursor(tuple(action)), revision='r') == native_command(old, action)
    assert parsed.complete_command(parsed.cursor(tuple(action)), revision='r')['args']['indices'] == (
        '1,0' if selected else '')


def test_crystal_ir_keeps_exact_choice_tool_coordinate_pair() -> None:
    old: dict[str, Any] = dict(schema='autospire-action-structure-v1', revision='r', terminal=False,
        nodes=[dict(edges=[['choose_option', 1]], command=None),
        dict(edges=[['opaque', 2]], command=None), dict(edges=[], command=0)],
        commands=[dict(tokens=['choose_option', 'opaque'], command=dict(cmd='action',
        action='choose_option', args=dict(option_index=17)))], selection=None)
    new = migrate_structure(old, {'opaque': ('big', 3, 7)})
    parsed = ActionStructure.from_dict(new)
    assert new['commands'][0]['parameters'] == [dict(role='choice', ref='opaque'),
        dict(role='tool', value='big'), dict(role='x', value=3), dict(role='y', value=7)]
    assert parsed.complete_command(parsed.cursor(('choose_option', 'opaque')), revision='r') == (
        old['commands'][0]['command'])


def test_archive_changes_only_metadata_and_stream_accepts_trailing_checksum(tmp_path: Path) -> None:
    original = io.BytesIO()
    np.savez(original, metadata=np.frombuffer(encode(dict(version=1)), dtype=np.uint8),
             integers=np.arange(32, dtype=np.int64))
    changed, preserved = rewrite_archive(original.getvalue(), dict(version=2), compressed=True)
    assert preserved > 32 * 8
    assert archive_metadata(changed) == dict(version=2)
    records = [dict(run_hash='first'), dict(run_hash='second')]
    path = tmp_path / 'sidecar.json'
    path.write_bytes(b'{"format":"test","trajectories":' + encode(records) +
                     b',"sha256":' + encode(digest(records)) + b'}')
    header, iterator = iter_sidecar(path)
    assert list(iterator) == records
    assert header == dict(format='test', sha256=digest(records))


def test_resume_archive_guard_rejects_changed_arrays_and_metadata() -> None:
    source = io.BytesIO()
    np.savez(source, metadata=np.frombuffer(encode(dict(version=1)), dtype=np.uint8),
             values=np.arange(8))
    migrated, size = rewrite_archive(source.getvalue(), dict(version=2), compressed=True)
    assert verify_archive(source.getvalue(), migrated, dict(version=2)) == size
    with pytest.raises(AssertionError):
        verify_archive(source.getvalue(), migrated, dict(version=3))
    damaged = io.BytesIO()
    np.savez(damaged, metadata=np.frombuffer(encode(dict(version=2)), dtype=np.uint8),
             values=np.arange(8) + 1)
    with pytest.raises(AssertionError):
        verify_archive(source.getvalue(), damaged.getvalue(), dict(version=2))
