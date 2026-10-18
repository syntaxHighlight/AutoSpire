"""Bind history training to admitted sources and complete native IR exports."""

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

from replay.package import read_package
from replay.playback.projection import boundary_projection
from replay.source.admission import admit_replay
from training.data.cache import code_version
from training.data.dataset import TraceDataset


def prepare_trace_inputs(directory: Path, *, split_seed: int = 42,
                         validation_fraction: float = 0.2) -> TraceDataset:
    def admission(row: dict[str, Any], records: list[dict[str, Any]]) -> bytes:
        if row.get('excluded'):
            raise ValueError('excluded source cannot enter history training')
        if 'source' not in row or 'package' not in row:
            raise ValueError('source screening and native package bindings are required')
        package_path = directory / row['package']
        package = read_package(package_path)
        program = package['program']
        source = program['metadata']['source']
        content = (directory / row['source']).read_bytes()
        raw = gzip.decompress(content) if content.startswith(b'\x1f\x8b') else content
        if hashlib.sha256(raw).hexdigest() != source['sha256']:
            raise ValueError('source screening content hash mismatch')
        logs = [json.loads(line) for line in raw.splitlines() if line.strip()]
        admitted = admit_replay(logs, row.get('build_id'))
        if admitted.reason or admitted.eligibility_version != 1:
            raise ValueError('source screening rejected: ' + str(admitted.reason))
        header = logs[0]
        for key in ('character', 'seed', 'ascension'):
            if source[key] != header[key] or str(program['start'][key]).lower() != str(header[key]).lower():
                raise ValueError('source and native start identity mismatch')
        if (row['run_hash'] != source['id'] or row['ascension'] != source['ascension']
                or not source.get('player')
                or row['player_group'] != hashlib.sha256(source['player'].encode()).hexdigest()
                or row['seed_hash'] != hashlib.sha256(source['seed'].encode()).hexdigest()):
            raise ValueError('source grouping does not match native package')
        instructions = program['instructions']
        if len(records) != len(instructions):
            raise ValueError('records must cover the complete retained IR from run start')
        for record, instruction in zip(records, instructions, strict=True):
            if record.get('kind') != instruction['op']:
                raise ValueError('native export differs from retained IR')
            if instruction['op'] == 'action':
                expected = dict(cmd='replay_action', action=instruction['action'], args=instruction['args'])
                if (record.get('command') != expected
                        or record.get('metadata', {}) != instruction.get('metadata', {})):
                    raise ValueError('native export differs from retained IR action')
            elif record.get('name') != instruction['name']:
                raise ValueError('native export differs from retained IR control')
        return hashlib.sha256(package_path.read_bytes() + raw).digest()

    return TraceDataset.prepare(directory,
        boundary=lambda raw, ascension: boundary_projection(raw, ascension=ascension),
        admission=admission, split_seed=split_seed, validation_fraction=validation_fraction,
        validation_version=code_version((
            'training/data/replay.py', 'replay/source/admission.py', 'replay/ir.py',
            'replay/package.py', 'replay/playback/projection.py', 'replay/runtime.py')))
