"""Independent full read-back for Ticket 17 before publishing the staged directory."""

import argparse
import hashlib
import io
import json
import sqlite3
import time
import zlib
from collections import Counter
from pathlib import Path
from typing import Any
from zipfile import ZipFile

import numpy as np
from migrate_action_ir import (
    OLD_DERIVED_ALGORITHM,
    OLD_DERIVED_SCHEMA,
    archive_metadata,
    digest,
    encode,
    iter_sidecar,
    old_derived_path,
)

from game.action_structure import ACTION_STRUCTURE_SCHEMA
from training.data.derived_cache import _binding, derived_path
from training.data.splitting import partition_runs
from training.preprocessing import store
from training.preprocessing.loading import load_dataset_metadata


def file_metadata(path: Path) -> dict[str, Any]:
    with ZipFile(path) as archive:
        value = json.loads(np.lib.format.read_array(io.BytesIO(archive.read('metadata.npy')),
                                                    allow_pickle=False).tobytes())
    assert isinstance(value, dict)
    return value


def published_item(connection: sqlite3.Connection, run_hash: str, *, follow: bool) -> dict[str, Any]:
    deadline = time.monotonic() + 120
    while True:
        row = connection.execute('SELECT run_hash,identity,row,provenance,state,entry,error,reused '
                                 'FROM trajectories WHERE run_hash=?', (run_hash,)).fetchone()
        if row is not None:
            key, identity, source, provenance, state, entry, error, reused = row
            return dict(run_hash=key, identity=identity, row=json.loads(source),
                provenance=json.loads(provenance), state=state,
                entry=None if entry is None else json.loads(entry), error=error, reused=bool(reused))
        assert follow and time.monotonic() < deadline, f'unpublished source: {run_hash}'
        time.sleep(.5)


def verify(source: Path, destination: Path, report_path: Path, *,
           migration_report: Path | None = None) -> None:
    started = time.monotonic()
    original = sqlite3.connect((source / store.DATABASE_NAME).as_uri() + '?mode=ro', uri=True)
    updated = sqlite3.connect((destination / store.DATABASE_NAME).as_uri() + '?mode=ro', uri=True)
    old_items = store.records(original)
    old_rows = [item['row'] for item in old_items if item['state'] == 'succeeded']
    old_split = partition_runs(old_rows, validation_fraction=.05, seed=42)
    counts: Counter[str] = Counter()
    operations: Counter[str] = Counter()
    old_entries = {}
    new_entries = {}
    for before in old_items:
        after = published_item(updated, before['run_hash'], follow=migration_report is not None)
        assert {key: value for key, value in before.items() if key != 'entry'} == {
            key: value for key, value in after.items() if key != 'entry'}
        if before['state'] != 'succeeded':
            assert before == after
            continue
        old_entry, new_entry = store.entry_from_item(before), store.entry_from_item(after)
        old_entries[old_entry.run_hash] = old_entry
        new_entries[new_entry.run_hash] = new_entry
        for field in ('run_hash', 'steps', 'categories', 'relations', 'vocabulary_fingerprint',
                      'storage', 'payload_format'):
            assert getattr(old_entry, field) == getattr(new_entry, field)
        old_blob = original.execute('SELECT content FROM trajectory_blobs WHERE identity=?',
                                    (old_entry.identity,)).fetchone()[0]
        new_blob = updated.execute('SELECT content FROM trajectory_blobs WHERE identity=?',
                                   (new_entry.identity,)).fetchone()[0]
        old_raw, new_raw = zlib.decompress(old_blob), zlib.decompress(new_blob)
        assert hashlib.sha256(new_raw).hexdigest() == new_entry.sha256
        assert len(new_raw) == new_entry.uncompressed_bytes and len(new_blob) == new_entry.compressed_bytes
        old_data, new_data = archive_metadata(old_raw), archive_metadata(new_raw)
        old_derived = file_metadata(old_derived_path(source, old_entry))
        new_derived = file_metadata(derived_path(destination, new_entry))
        assert old_derived['binding'] == dict(schema=OLD_DERIVED_SCHEMA, source=old_entry.identity,
            sha256=old_entry.sha256, steps=old_entry.steps,
            vocabulary=old_entry.vocabulary_fingerprint, algorithm=OLD_DERIVED_ALGORITHM)
        assert new_derived['binding'] == _binding(new_entry)
        for old_step, new_step, old_cached, new_cached in zip(old_data['steps'], new_data['steps'],
                old_derived['steps'], new_derived['steps'], strict=True):
            new_structure = new_step['structure']
            assert new_structure['schema'] == ACTION_STRUCTURE_SCHEMA
            assert new_cached[3] == new_step['action']
            assert new_cached[1][0] == new_structure['revision']
            assert new_cached[1][1] == [[node['edges'], node['command']]
                                      for node in new_structure['nodes']]
            assert new_cached[1][2] == [[command['tokens'], encode(command['command']).decode()]
                                      for command in new_structure['commands']]
            selection = new_structure['selection']
            assert new_cached[1][3] == new_structure['terminal']
            assert new_cached[1][4] == (None if selection is None else
                [[item['ref'], item['index']] for item in selection['candidates']])
            assert new_cached[1][5:8] == ([0, 0, False] if selection is None else
                [selection['min_select'], selection['max_select'], selection['cancelable']])
            assert new_cached[1][8] == ('unknown' if selection is None else selection['selection_order'])
            assert new_cached[1][9] == [command['parameters'] for command in new_structure['commands']]
            assert new_cached[1][:8] == old_cached[1]
            del new_cached[1][8:]
            if new_step['action'] is None:
                counts['terminals'] += 1
            else:
                counts['decisions'] += 1
                operations[new_step['action'][0]] += 1
            # Compare every unchanged raw metadata field, including scene arrays'
            # descriptors, source orders, maps, references and terminal outcomes.
            old_structure = old_step.pop('structure')
            new_step.pop('structure')
            assert old_step == new_step
            new_structure['schema'] = old_structure['schema']
            for command in new_structure['commands']:
                del command['parameters']
            if selection is not None:
                del selection['parameter_role']
                if 'selection_order' not in old_structure['selection']:
                    del selection['selection_order']
                    del selection['selection_order_schema']
            assert old_structure == new_structure
        del old_data['steps'], new_data['steps']
        assert old_data == new_data
        del old_derived['binding'], new_derived['binding']
        assert old_derived == new_derived
        counts['trajectories'] += 1
        if counts['trajectories'] % 200 == 0:
            print(json.dumps(dict(verified=dict(counts), seconds=round(time.monotonic() - started, 1))),
                  flush=True)
    if migration_report is not None:
        deadline = time.monotonic() + 120
        while not migration_report.exists():
            assert time.monotonic() < deadline, 'migration completion report not published'
            time.sleep(.5)
    new_items = store.records(updated)
    new_rows = [item['row'] for item in new_items if item['state'] == 'succeeded']
    assert old_rows == new_rows and len(old_items) == len(new_items)
    new_split = partition_runs(new_rows, validation_fraction=.05, seed=42)
    assert old_split == new_split
    prepared = load_dataset_metadata(destination)
    assert [entry.run_hash for entry in prepared.entries] == [row['run_hash'] for row in old_rows]
    assert len(prepared.entries) == counts['trajectories']
    for name in ('scene-action-index.json', 'fused-decision-index.json',
                 'interleaved-training-index.json'):
        before = json.loads((source / name).read_bytes())
        after = json.loads((destination / name).read_bytes())
        for payload in (before, after):
            checksum = payload.pop('sha256')
            assert hashlib.sha256(encode(payload) + b'\n').hexdigest() == checksum
        assert after.pop('source_index') == prepared.metadata['index_fingerprint']
        before.pop('source_index')
        assert after.pop('source_validation') == store.source_validation_version()
        before.pop('source_validation')
        assert before == after
    old_header, old_records = iter_sidecar(source / 'transitions-v1.json')
    new_header, new_records = iter_sidecar(destination / 'transitions-v1.json')
    assert new_header['dataset_fingerprint'] == prepared.fingerprint
    old_hash, new_hash = hashlib.sha256(), hashlib.sha256()
    for header, value in ((old_header, old_hash), (new_header, new_hash)):
        value.update(encode(dict(dataset_fingerprint=header['dataset_fingerprint'],
                                 format=header['format']))[:-1] + b',"trajectories":[')
    certificate_count = transition_count = 0
    for before, after in zip(old_records, new_records, strict=True):
        if certificate_count:
            old_hash.update(b',')
            new_hash.update(b',')
        old_hash.update(encode(before))
        new_hash.update(encode(after))
        run_hash = before['run_hash']
        assert before['metadata'].pop('entry_sha256') == old_entries[run_hash].sha256
        assert after['metadata'].pop('entry_sha256') == new_entries[run_hash].sha256
        assert before == after  # all actions, rewards, terminal, MC, intervals and order
        certificate_count += 1
        transition_count += len(before['transitions'])
    old_hash.update(b']}')
    new_hash.update(b']}')
    assert old_hash.hexdigest() == old_header['sha256']
    assert new_hash.hexdigest() == new_header['sha256']
    assert certificate_count == counts['trajectories'] and transition_count == counts['decisions']
    original.close()
    updated.close()
    result = dict(format='autospire-ticket17-action-ir-readback-v1', source=str(source),
        destination=str(destination), counts=dict(counts), operations=dict(operations),
        split=dict(train=len(new_split[0]), validation=len(new_split[1]),
                   membership_sha256=digest(new_split)),
        dataset_fingerprint=prepared.fingerprint, transition_checksum=new_hash.hexdigest(),
        checks=['full destination SQL source/admission identities and order',
                'full raw metadata equality except action IR additions',
                'full derived metadata equality except new binding and action IR additions',
                'every derived action structure equals authoritative migrated raw IR',
                'every certificate and action/reward/terminal/MC/order unchanged except entry SHA',
                'source and destination certificate content checksums',
                'all three length sidecars preserved and rebound with valid checksums',
                'normal production load_dataset_metadata entry point'],
        seconds=time.monotonic() - started, failures=[])
    report_path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--migration-report', type=Path,
                        help='Follow committed rows, then wait for this completion report')
    args = parser.parse_args()
    verify(args.source.resolve(), args.destination.resolve(), args.report.resolve(),
           migration_report=None if args.migration_report is None else args.migration_report.resolve())


if __name__ == '__main__':
    main()
