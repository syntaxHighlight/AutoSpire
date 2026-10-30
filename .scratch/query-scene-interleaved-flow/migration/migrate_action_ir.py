"""One-time, source-preserving Ticket 17 migration; never imported by runtime.

Run from the repository with uv run --project . python <this-file> --help.
JSON dictionaries are the serialized boundary; arrays and original source bytes
are retained verbatim. Memory is bounded by one trajectory, including sidecars.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sqlite3
import time
import zlib
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO, Protocol
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np

from game.action_ir import ActionParameter, action_parameters
from game.action_structure import ACTION_STRUCTURE_SCHEMA, ActionStructure
from game.selection_order import SELECTION_ORDER_SCHEMA
from training.data.binary_cache import _mappings, _Reader, _scene, _vocabulary
from training.data.cache import CacheEntry
from training.data.derived_cache import _binding, derived_path
from training.data.splitting import partition_runs
from training.preprocessing import store
from training.preprocessing.loading import index_fingerprint

Json = dict[str, Any]
OLD_DERIVED_SCHEMA = 'autospire-training-derived-v2'
OLD_DERIVED_ALGORITHM = 'autospire-training-inputs-v1'


class HashWriter(Protocol):
    def update(self, data: bytes) -> None: ...


def encode(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def digest(value: object) -> str:
    return hashlib.sha256(encode(value)).hexdigest()


def archive_metadata(raw: bytes) -> Json:
    with ZipFile(io.BytesIO(raw)) as archive:
        value = json.loads(np.lib.format.read_array(
            io.BytesIO(archive.read('metadata.npy')), allow_pickle=False).tobytes())
        assert isinstance(value, dict)
        return value


def verify_archive(original: bytes, updated: bytes, metadata: Json) -> int:
    """Read back a previously committed archive before allowing it to be reused."""
    assert archive_metadata(updated) == metadata
    preserved = 0
    with ZipFile(io.BytesIO(original)) as before, ZipFile(io.BytesIO(updated)) as after:
        assert before.namelist() == after.namelist()
        for name in before.namelist():
            if name != 'metadata.npy':
                content = before.read(name)
                assert content == after.read(name)
                preserved += len(content)
    return preserved


def rewrite_archive(raw: bytes, metadata: Json, *, compressed: bool) -> tuple[bytes, int]:
    """Verify every nonmetadata NPY byte survives the metadata-only conversion."""
    output = io.BytesIO()
    preserved = 0
    with ZipFile(io.BytesIO(raw)) as original, ZipFile(
            output, 'w', compression=ZIP_DEFLATED if compressed else ZIP_STORED,
            compresslevel=1 if compressed else None) as updated:
        for member in original.infolist():
            content = original.read(member.filename)
            if member.filename == 'metadata.npy':
                array = io.BytesIO()
                np.lib.format.write_array(array, np.frombuffer(encode(metadata), dtype=np.uint8),
                                          allow_pickle=False)
                content = array.getvalue()
            else:
                preserved += len(content)
            updated.writestr(member.filename, content)
    result = output.getvalue()
    with ZipFile(io.BytesIO(raw)) as original, ZipFile(io.BytesIO(result)) as updated:
        assert original.namelist() == updated.namelist()
        for name in original.namelist():
            if name != 'metadata.npy':
                assert original.read(name) == updated.read(name)
    return result, preserved


def legacy_crystal_parameters(scene: object, vocabulary: object) -> dict[str, tuple[str, int, int]]:
    """Frozen legacy extraction, confined to this one-time migration.

    The old IR omitted coordinates; exact public integer attachments are the
    evidence. No reference spelling, option index, or guessed board order is used.
    """
    from encoding.arrays import ArrayDecimal, ArraySceneInput
    from encoding.vocabulary import Vocabulary

    assert isinstance(scene, ArraySceneInput) and isinstance(vocabulary, Vocabulary)
    if scene.scene_type != 'event_choice' or 'choice' not in scene.groups:
        return {}
    tools = ('crystal_sphere_small', 'crystal_sphere_big')
    decoders = {field: {index: value for value, index in vocabulary.category_indices[field].items()}
                for field in ('choice:kind', 'choice:context', 'attribute:kind')
                if field in vocabulary.category_indices}
    choices = scene.groups['choice']
    board = {int(location): tools.index(decoders['choice:kind'][int(categories[0])])
             for location, categories in zip(choices.locations, choices.categories, strict=True)
             if decoders['choice:kind'][int(categories[0])] in tools
             and decoders['choice:context'][int(categories[2])] == 'EVENT.CRYSTAL_SPHERE:minigame'}
    if not board:
        return {}
    attributes = scene.groups['attribute']
    amount = attributes.numbers['amount']
    assert isinstance(amount, ArrayDecimal)
    values = {}
    for row, location in enumerate(attributes.locations):
        name = decoders['attribute:kind'][int(attributes.categories[row, 0])]
        value = None
        if int(amount.status[row]) == 0:
            low, high = amount.coefficient[row]
            coefficient = int(high) * 10**15 + int(low)
            divisor = 10**int(amount.scale[row])
            if coefficient % divisor == 0:
                value = coefficient // divisor * (int(amount.sign[row]) - 1)
        values[int(location)] = name, value
    fields: dict[int, dict[str, int | None]] = {location: {} for location in board}
    relation = vocabulary.relations.index('attribute_of')
    for source, edge, target in scene.relations:
        if int(edge) == relation and int(target) in fields:
            name, value = values[int(source)]
            assert name not in fields[int(target)]
            fields[int(target)][name] = value
    clicks = {}
    dimensions = set()
    for location, tool in board.items():
        values_by_name = fields[location]
        coordinates = [values_by_name[name] for name in
                       ('grid_x', 'grid_y', 'grid_width', 'grid_height')]
        assert all(type(value) is int for value in coordinates)
        x, y, width, height = (int(value) for value in coordinates if value is not None)
        assert 0 <= x < width and 0 <= y < height
        dimensions.add((width, height))
        clicks[scene.references[location]] = ('small' if tool == 0 else 'big', x, y)
    assert len(dimensions) == 1 and len(set(clicks.values())) == len(clicks)
    return clicks


def native_command(structure: Json, action: list[str]) -> Json:
    selection = structure['selection']
    if selection is not None:
        assert action[0] == 'select_cards' and action[-1] == 'finish'
        selected = action[1:-1]
        indices = {entry['ref']: entry['index'] for entry in selection['candidates']}
        if selection.get('selection_order', 'unknown') == 'unordered':
            selected = sorted(selected, key=indices.__getitem__)
        return dict(cmd='action', action='select_cards',
                    args=dict(indices=','.join(str(indices[ref]) for ref in selected)))
    matches = [entry['command'] for entry in structure['commands'] if entry['tokens'] == action]
    assert len(matches) == 1
    result = matches[0]
    assert isinstance(result, dict)
    return result


def migrate_structure(original: Json, clicks: dict[str, tuple[str, int, int]]) -> Json:
    result = json.loads(encode(original))
    assert isinstance(result, dict)
    assert result['schema'] in ('autospire-action-structure-v1', 'autospire-action-structure-v2')
    result['schema'] = ACTION_STRUCTURE_SCHEMA
    for command in result['commands']:
        operation, *refs = command['tokens']
        parameters = list(action_parameters(operation, tuple(refs)))
        if operation == 'choose_option' and refs[0] in clicks:
            tool, x, y = clicks[refs[0]]
            parameters.extend((ActionParameter('tool', value=tool), ActionParameter('x', value=x),
                               ActionParameter('y', value=y)))
        command['parameters'] = [parameter.to_dict() for parameter in parameters]
    selection = result['selection']
    if selection is not None:
        selection['parameter_role'] = 'selected'
        selection.setdefault('selection_order_schema', SELECTION_ORDER_SCHEMA)
        selection.setdefault('selection_order', 'unknown')
    return result


def old_derived_path(directory: Path, entry: CacheEntry) -> Path:
    binding = dict(schema=OLD_DERIVED_SCHEMA, source=entry.identity, sha256=entry.sha256,
                   steps=entry.steps, vocabulary=entry.vocabulary_fingerprint,
                   algorithm=OLD_DERIVED_ALGORITHM)
    # Existing cache identity deliberately includes the JSON newline.
    return directory / 'derived' / f'{hashlib.sha256(encode(binding) + bytes([10])).hexdigest()}.npz'


def iter_sidecar(path: Path) -> tuple[Json, Iterator[Json]]:
    """Read one JSON trajectory at a time from the canonical certificate sidecar."""
    stream = path.open('r')
    prefix = ''
    marker = '"trajectories":['
    while marker not in prefix:
        chunk = stream.read(65536)
        if not chunk:
            stream.close()
            raise ValueError('missing sidecar trajectories')
        prefix += chunk
    head, buffer = prefix.split(marker, 1)
    header = json.loads(head + '"trajectories":[]}')
    del header['trajectories']

    def records() -> Iterator[Json]:
        nonlocal buffer
        decoder = json.JSONDecoder()
        with stream:
            while True:
                buffer = buffer.lstrip(' \t\r\n,')
                if buffer.startswith(']'):
                    suffix = (buffer[1:] + stream.read()).strip()
                    if suffix != '}':
                        assert suffix.startswith(',')
                        footer = json.loads('{' + suffix[1:])
                        assert set(footer) == {'sha256'} and 'sha256' not in header
                        header.update(footer)
                    return
                try:
                    value, end = decoder.raw_decode(buffer)
                except json.JSONDecodeError:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        raise ValueError('truncated certificate sidecar') from None
                    buffer += chunk
                    continue
                assert isinstance(value, dict)
                buffer = buffer[end:]
                yield value
    return header, records()


def write_part(stream: BinaryIO, hashes: list[HashWriter], content: bytes) -> None:
    stream.write(content)
    for value in hashes:
        value.update(content)


def migrate_transitions(source: Path, destination: Path, old_fingerprint: str,
                        new_fingerprint: str, entries: dict[str, tuple[CacheEntry, CacheEntry]],
                        action_digests: dict[str, str]) -> Json:
    header, records = iter_sidecar(source)
    assert header['dataset_fingerprint'] == old_fingerprint
    old_hash, new_hash = hashlib.sha256(), hashlib.sha256()
    old_header = dict(dataset_fingerprint=old_fingerprint, format=header['format'])
    new_header = dict(dataset_fingerprint=new_fingerprint, format=header['format'])
    old_hash.update(encode(old_header)[:-1] + b',"trajectories":[')
    prefix = encode(new_header)[:-1] + b',"trajectories":['
    seen: set[str] = set()
    transitions = 0
    rewards = hashlib.sha256()
    with destination.open('wb') as output:
        write_part(output, [new_hash], prefix)
        for record in records:
            if seen:
                old_hash.update(b',')
                write_part(output, [new_hash], b',')
            run_hash = record['run_hash']
            assert run_hash not in seen
            old_entry, new_entry = entries[run_hash]
            assert record['metadata']['entry_sha256'] == old_entry.sha256
            assert digest([item['action'] for item in record['transitions']]) == action_digests[run_hash]
            old_hash.update(encode(record))
            rewards.update(encode(record))
            record['metadata']['entry_sha256'] = new_entry.sha256
            write_part(output, [new_hash], encode(record))
            seen.add(run_hash)
            transitions += len(record['transitions'])
        old_hash.update(b']}')
        assert old_hash.hexdigest() == header['sha256'], 'original transition checksum mismatch'
        # The final sha256 key is excluded from the canonical content checksum.
        new_hash.update(b']}')
        output.write(b'],"sha256":' + encode(new_hash.hexdigest()) + b'}')
    assert seen == set(entries)
    return dict(trajectories=len(seen), decisions=transitions,
                original_reward_terminal_order_sha256=rewards.hexdigest(),
                sha256=new_hash.hexdigest())


def migrate(source: Path, destination: Path, report_path: Path, *, resume: bool = False) -> None:
    started = time.monotonic()
    assert source != destination
    if resume:
        assert destination.is_dir() and (destination / 'derived').is_dir()
    else:
        assert not destination.exists()
        destination.mkdir()
        (destination / 'derived').mkdir()
    original = sqlite3.connect((source / store.DATABASE_NAME).resolve().as_uri() + '?mode=ro', uri=True)
    original.execute('BEGIN')
    metadata, items = store.metadata(original), store.records(original)
    old_metadata = json.loads(encode(metadata))
    old_entries = [store.entry_from_item(item) for item in items if item['state'] == 'succeeded']
    old_fingerprint = digest(dict(identity=metadata['identity'],
                                  entries=[entry.to_dict() for entry in old_entries],
                                  vocabulary=metadata['vocabulary']))
    rows = [item['row'] for item in items if item['state'] == 'succeeded']
    split = partition_runs(rows, validation_fraction=.05, seed=42)
    counters: dict[str, Counter[str]] = {key: Counter() for key in
        ('operations', 'selection_order', 'selection_count', 'crystal_tools', 'states')}
    decisions = terminals = array_bytes = 0
    native_digest = hashlib.sha256()
    entries: dict[str, tuple[CacheEntry, CacheEntry]] = {}
    action_digests: dict[str, str] = {}
    output = sqlite3.connect(destination / store.DATABASE_NAME)
    resumed = {item['run_hash']: item for item in store.records(output)} if resume else {}
    assert set(resumed) <= {item['run_hash'] for item in items}
    if not resume:
        for (sql,) in original.execute("SELECT sql FROM sqlite_master WHERE type='table'"):
            output.execute(sql)
        output.execute(f'PRAGMA user_version={original.execute("PRAGMA user_version").fetchone()[0]}')
        output.executemany('INSERT INTO trajectory_vocabularies VALUES (?,?)',
                           original.execute('SELECT * FROM trajectory_vocabularies'))
    else:
        assert list(output.execute('SELECT * FROM trajectory_vocabularies ORDER BY fingerprint')) == (
            list(original.execute('SELECT * FROM trajectory_vocabularies ORDER BY fingerprint')))
    reused_trajectories = 0
    for item in items:
        saved = resumed.get(item['run_hash'])
        if saved is not None:
            assert {key: value for key, value in saved.items() if key != 'entry'} == {
                key: value for key, value in item.items() if key != 'entry'}
        counters['states'][item['state']] += 1
        if item['state'] != 'succeeded':
            store.put(output, item)
            continue
        old_entry = store.entry_from_item(item)
        row = original.execute('SELECT run_hash,sha256,bytes,uncompressed_bytes,steps,codec,content '
                               'FROM trajectory_blobs WHERE identity=?', (old_entry.identity,)).fetchone()
        assert row[:6] == (old_entry.run_hash, old_entry.sha256, old_entry.compressed_bytes,
                           old_entry.uncompressed_bytes, old_entry.steps, 'zlib')
        raw = zlib.decompress(row[6])
        assert len(raw) == old_entry.uncompressed_bytes and hashlib.sha256(raw).hexdigest() == old_entry.sha256
        data = archive_metadata(raw)
        assert len(data['steps']) == old_entry.steps
        vocabulary = None
        reader = None
        mappings = None
        relations = None
        structures = []
        actions: list[list[str]] = []
        with np.load(io.BytesIO(raw), allow_pickle=False) as arrays:
            for step in data['steps']:
                old_structure = step['structure']
                clicks: dict[str, tuple[str, int, int]] = {}
                if step['scene']['scene_type'] == 'event_choice' and 'choice' in step['scene']['groups']:
                    if vocabulary is None:
                        vocabulary = _vocabulary(data['vocabulary'])
                        mappings, relations = _mappings(vocabulary, vocabulary)
                        reader = _Reader({key: arrays[key] for key in arrays.files if key != 'metadata'},
                                         tuple(data['references']))
                    assert reader is not None and mappings is not None and relations is not None
                    scene = _scene(step['scene'], reader, mappings, relations, vocabulary.fingerprint())
                    clicks = legacy_crystal_parameters(scene, vocabulary)
                structure = migrate_structure(old_structure, clicks)
                parsed = ActionStructure.from_dict(structure)
                assert parsed.to_dict() == structure
                action = step['action']
                if action is None:
                    assert structure['terminal']
                    terminals += 1
                else:
                    expected = native_command(old_structure, action)
                    actual = parsed.complete_command(parsed.cursor(tuple(action)), revision=parsed.revision)
                    assert actual == expected
                    native_digest.update(encode([old_entry.run_hash, len(actions), expected]))
                    actions.append(action)
                    counters['operations'][action[0]] += 1
                    selection = structure['selection']
                    if selection is not None:
                        counters['selection_order'][selection['selection_order']] += 1
                        counters['selection_count'][str(len(action) - 2)] += 1
                    if action[0] == 'choose_option' and action[1] in clicks:
                        counters['crystal_tools'][clicks[action[1]][0]] += 1
                    decisions += 1
                step['structure'] = structure
                structures.append(structure)
        action_digests[old_entry.run_hash] = digest(actions)
        new_data = dict(item['entry'], identity=digest(dict(original=old_entry.identity,
            action_schema=ACTION_STRUCTURE_SCHEMA)), trace_layout='interleaved-training-v1',
            trace_tokens=2 * len(actions) - 1)
        if saved is None:
            changed, preserved = rewrite_archive(raw, data, compressed=False)
            compressed = zlib.compress(changed, level=1)
            new_data.update(sha256=hashlib.sha256(changed).hexdigest(),
                compressed_bytes=len(compressed), uncompressed_bytes=len(changed))
            entry = CacheEntry.from_dict(new_data)
            output.execute('INSERT INTO trajectory_blobs VALUES (?,?,?,?,?,?,?,?)',
                           (entry.identity, entry.run_hash, entry.sha256, entry.compressed_bytes,
                            entry.uncompressed_bytes, entry.steps, 'zlib', compressed))
        else:
            for field in ('sha256', 'compressed_bytes', 'uncompressed_bytes'):
                new_data[field] = saved['entry'][field]
            assert new_data == saved['entry']
            entry = CacheEntry.from_dict(new_data)
            committed = output.execute('SELECT content FROM trajectory_blobs WHERE identity=?',
                                       (entry.identity,)).fetchone()[0]
            changed = zlib.decompress(committed)
            assert len(committed) == entry.compressed_bytes
            assert len(changed) == entry.uncompressed_bytes
            assert hashlib.sha256(changed).hexdigest() == entry.sha256
            preserved = verify_archive(raw, changed, data)
            reused_trajectories += 1
        array_bytes += preserved
        item['entry'] = new_data
        store.put(output, item)
        entries[entry.run_hash] = old_entry, entry
        derived_raw = old_derived_path(source, old_entry).read_bytes()
        derived = archive_metadata(derived_raw)
        assert derived['binding'] == dict(schema=OLD_DERIVED_SCHEMA, source=old_entry.identity,
            sha256=old_entry.sha256, steps=old_entry.steps,
            vocabulary=old_entry.vocabulary_fingerprint, algorithm=OLD_DERIVED_ALGORITHM)
        assert len(derived['steps']) == len(structures)
        for record, structure, step in zip(derived['steps'], structures, data['steps'], strict=True):
            assert record[3] == step['action']
            compact = record[1]
            assert len(compact) == 8
            assert compact[0] == structure['revision']
            assert compact[2] == [[command['tokens'], json.dumps(command['command'], sort_keys=True,
                separators=(',', ':'))] for command in structure['commands']]
            compact.append('unknown' if structure['selection'] is None else
                           structure['selection']['selection_order'])
            compact.append([command['parameters'] for command in structure['commands']])
        derived['binding'] = _binding(entry)
        if saved is None:
            converted_derived, preserved = rewrite_archive(derived_raw, derived, compressed=True)
            derived_path(destination, entry).write_bytes(converted_derived)
        else:
            preserved = verify_archive(derived_raw, derived_path(destination, entry).read_bytes(), derived)
        array_bytes += preserved
        output.commit()
        if len(entries) % 100 == 0:
            print(json.dumps(dict(trajectories=len(entries), total=len(old_entries), decisions=decisions,
                                  seconds=round(time.monotonic() - started, 1))), flush=True)
    assert len(entries) == len(old_entries)
    metadata['versions'] = store.versions()
    metadata['identity'] = digest(dict(original=old_metadata['identity'], action_schema=ACTION_STRUCTURE_SCHEMA))
    metadata['output'] = str(source)
    metadata['index_fingerprint'] = index_fingerprint(items)
    metadata['action_ir_migration'] = dict(original_identity=old_metadata['identity'],
        original_index=old_metadata['index_fingerprint'], action_schema=ACTION_STRUCTURE_SCHEMA,
        original_directory=str(source), method='source-preserving-metadata-only-v1')
    store.set_metadata(output, metadata)
    output.commit()
    output.close()
    new_fingerprint = digest(dict(identity=metadata['identity'],
        entries=[new.to_dict() for _, new in entries.values()], vocabulary=metadata['vocabulary']))
    for name in ('scene-action-index.json', 'fused-decision-index.json', 'interleaved-training-index.json'):
        payload = json.loads((source / name).read_bytes())
        checksum = payload.pop('sha256')
        assert hashlib.sha256(encode(payload) + b'\n').hexdigest() == checksum
        assert payload['source_index'] == old_metadata['index_fingerprint']
        payload['source_index'] = metadata['index_fingerprint']
        payload['source_validation'] = store.source_validation_version()
        (destination / name).write_bytes(encode(dict(payload,
            sha256=hashlib.sha256(encode(payload) + b'\n').hexdigest())) + b'\n')
    transitions = migrate_transitions(source / 'transitions-v1.json', destination / 'transitions-v1.json',
        old_fingerprint, new_fingerprint, entries, action_digests)
    assert transitions['decisions'] == decisions
    with store.connect(destination) as checked:
        published_items = store.records(checked)
    published_rows = [item['row'] for item in published_items if item['state'] == 'succeeded']
    assert rows == published_rows
    assert split == partition_runs(published_rows, validation_fraction=.05, seed=42)
    original.close()
    result = dict(format='autospire-ticket17-action-ir-migration-v1', source=str(source),
        destination=str(destination), original_dataset_fingerprint=old_fingerprint,
        dataset_fingerprint=new_fingerprint, original_index=old_metadata['index_fingerprint'],
        index=metadata['index_fingerprint'], trajectories=len(entries), decisions=decisions,
        terminals=terminals, split=dict(train=len(split[0]), validation=len(split[1]), seed=42,
            validation_fraction=.05, membership_sha256=digest(split)),
        statistics={key: dict(value) for key, value in counters.items()},
        preserved_npy_bytes=array_bytes, native_commands_sha256=native_digest.hexdigest(),
        transitions=transitions, seconds=time.monotonic() - started,
        source_bytes=sum(path.stat().st_size for path in source.rglob('*') if path.is_file()),
        destination_bytes=sum(path.stat().st_size for path in destination.rglob('*') if path.is_file()),
        reused_trajectories=reused_trajectories,
        failures=[])
    report_path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--destination', type=Path, required=True)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--resume', action='store_true',
                        help='Verify and reuse committed rows from an interrupted staging run')
    arguments = parser.parse_args()
    migrate(arguments.source.resolve(), arguments.destination.resolve(), arguments.report.resolve(),
            resume=arguments.resume)


if __name__ == '__main__':
    main()
