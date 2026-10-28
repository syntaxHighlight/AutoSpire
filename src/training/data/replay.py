"""Bind history training to admitted sources and complete native IR exports."""

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

from policy.scene_trace import TraceStep
from replay.artifacts import content_hash
from replay.package import read_package
from replay.playback.projection import boundary_projection
from replay.source.admission import admit_replay
from replay.source.storage import is_database, read_source
from training.data.dataset import TraceDataset, _TraceStepBuilder


def validate_trace_admission(directory: Path, row: dict[str, Any],
                             records: list[dict[str, Any]] | None, *,
                             package: dict[str, Any] | None = None,
                             package_sha256: str | None = None,
                             raw_source: bytes | None = None) -> bytes:
    """Shared source admission and retained-IR binding for both training inputs.

    With no records, validate source identity before starting native playback.
    """
    if row.get('excluded'):
        raise ValueError('excluded source cannot enter history training')
    if 'source' not in row or 'package' not in row:
        raise ValueError('source screening and native package bindings are required')
    package_path = directory / row['package']
    package = read_package(package_path) if package is None else package
    program = package['program']
    source = program['metadata']['source']
    binding = row['source']
    if isinstance(binding, str):
        binding = dict(path=binding)
    if not isinstance(binding, dict) or not isinstance(binding.get('path'), str):
        raise ValueError('source screening requires a path or source mapping')
    source_path = directory / binding['path']
    if binding.get('run_hash', row['run_hash']) != row['run_hash']:
        raise ValueError('source screening run identity mismatch')
    if binding.get('sha256', source['sha256']) != source['sha256']:
        raise ValueError('source screening content hash mismatch')
    raw = raw_source if raw_source is not None else read_source(
        dict(binding, path=str(source_path), run_hash=row['run_hash'], sha256=source['sha256']))
    if raw_source is not None and hashlib.sha256(raw).hexdigest() != source['sha256']:
        raise ValueError('source screening content hash mismatch')
    logs = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if any(not isinstance(event, dict) for event in logs):
        raise ValueError('invalid source event')
    admitted = admit_replay(logs, row.get('build_id'))
    if admitted.reason or admitted.eligibility_version != 1:
        raise ValueError('source screening rejected: ' + str(admitted.reason))
    if is_database(source_path) and admitted.recorder_versions != (7,):
        raise ValueError('source screening rejected: v7 required')
    header = logs[0]
    for key in ('character', 'seed', 'ascension'):
        if source[key] != header[key] or str(program['start'][key]).lower() != str(header[key]).lower():
            raise ValueError('source and native start identity mismatch')
    player, listed_player = source.get('player'), binding.get('player_token')
    if any(value is not None and not isinstance(value, str) for value in (player, listed_player)):
        raise ValueError('invalid source player identity')
    player_group = hashlib.sha256(player.encode()).hexdigest() if player else None
    seed = source['seed']
    if not isinstance(seed, str) or not seed:
        raise ValueError('invalid source seed identity')
    if (row['run_hash'] != source['id'] or row['ascension'] != source['ascension']
            or row.get('player_group') != player_group
            or (listed_player and listed_player != player)
            or row['seed_hash'] != hashlib.sha256(seed.encode()).hexdigest()):
        raise ValueError('source grouping does not match native package')
    evidence = hashlib.sha256((package_sha256 or content_hash(package_path)).encode() + raw).digest()
    if records is None:
        return evidence
    validate_trace_records(program, records)
    return evidence


def validate_trace_records(program: dict[str, Any], records: list[dict[str, Any]]) -> None:
    """Bind newly executed records to an already admitted, content-pinned IR."""
    instructions = program['instructions']
    if len(records) != len(instructions):
        raise ValueError('records must cover the complete retained IR from run start')
    for record, instruction in zip(records, instructions, strict=True):
        _validate_trace_record(instruction, record)


def _validate_trace_record(instruction: dict[str, Any], record: dict[str, Any], *,
                           control_metadata: bool = False) -> None:
    if record.get('kind') != instruction['op']:
        raise ValueError('native export differs from retained IR')
    if instruction['op'] == 'action':
        expected = dict(cmd='replay_action', action=instruction['action'], args=instruction['args'])
        if (record.get('command') != expected
                or record.get('metadata', {}) != instruction.get('metadata', {})):
            raise ValueError('native export differs from retained IR action')
    elif (record.get('name') != instruction['name']
          or (control_metadata
              and record.get('metadata', {}) != instruction.get('metadata', {}))):
        raise ValueError('native export differs from retained IR control')


def _abandoned_intervals(instructions: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Compute Executor's final discarded intervals before any observations arrive."""
    defined: set[str] = set()
    live: dict[str, int] = {}
    intervals: list[tuple[int, int]] = []
    for order, instruction in enumerate(instructions):
        if instruction['op'] == 'capture':
            name = instruction['name']
            if name in defined:
                raise ValueError('duplicate logical save')
            defined.add(name)
            live[name] = order
        elif instruction['op'] == 'restore':
            name = instruction['name']
            if name not in live:
                raise ValueError('missing or abandoned logical save')
            start = live[name]
            # Dict insertion order is capture order; the restored save stays live.
            while next(reversed(live.values())) > start:
                live.popitem()
            # Restore ends increase monotonically, including repeated restores.
            while intervals and intervals[-1][1] >= start:
                start = min(start, intervals.pop()[0])
            intervals.append((start, order))
    return intervals


class TraceRecordStream:
    """Convert ordered native records without retaining a raw-record collection.

    The pinned IR determines final abandonment, even when live records have not
    yet been marked by a future restore. Every record is still bound to that IR.
    Only a complete, successful stream may return steps to its publisher.
    """

    def __init__(self, row: dict[str, Any], program: dict[str, Any]) -> None:
        self._row = row
        self._instructions: list[dict[str, Any]] = program['instructions']
        self._abandoned = _abandoned_intervals(self._instructions)
        self._interval = 0
        self._order = 0
        self._failed = False
        self._finished = False
        # Pinned IR is a determined artifact; export converts its observations.
        self._builder = _TraceStepBuilder(row, None)

    def _require_open(self) -> None:
        if self._failed or self._finished:
            raise ValueError('trace record stream is failed or already finished')

    def feed(self, record: dict[str, Any]) -> None:
        self._require_open()
        self._failed = True
        order = self._order
        try:
            if order >= len(self._instructions):
                raise ValueError('records must cover the complete retained IR from run start')
            if type(record.get('order')) is not int or record['order'] != order:
                raise ValueError('native record order is incomplete')
            _validate_trace_record(self._instructions[order], record, control_metadata=True)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f'trajectory {self._row["run_hash"]}, record {order}: {error}') from error
        while (self._interval < len(self._abandoned)
               and self._abandoned[self._interval][1] <= order):
            self._interval += 1
        if (self._interval == len(self._abandoned)
                or order < self._abandoned[self._interval][0]):
            self._builder.feed(record, order)
        self._order += 1
        self._failed = False

    def finish(self) -> tuple[list[TraceStep], list[int]]:
        self._require_open()
        self._failed = True
        if self._order != len(self._instructions):
            raise ValueError(f'trajectory {self._row["run_hash"]}: '
                             'records must cover the complete retained IR from run start')
        result = self._builder.finish(self._order)
        self._finished = True
        self._failed = False
        return result


def prepare_trace_inputs(directory: Path, *, validation_fraction: float = 0.0,
                         split_seed: int = 42,
                         on_progress: Callable[[int, int], None] | None = None) -> TraceDataset:
    from training.preprocessing.loading import load_dataset
    from training.preprocessing.store import DATABASE_NAME

    if (directory / DATABASE_NAME).exists():
        return load_dataset(directory, validation_fraction=validation_fraction, split_seed=split_seed,
                            on_progress=on_progress)

    from training.preprocessing.store import source_validation_version

    return TraceDataset.prepare(directory,
        boundary=lambda raw, ascension: boundary_projection(raw, ascension=ascension),
        admission=lambda row, records: validate_trace_admission(directory, row, records),
        validation_version=source_validation_version(),
        validation_fraction=validation_fraction, split_seed=split_seed, on_progress=on_progress)


def validated_trace_steps(row: dict[str, Any], records: list[dict[str, Any]]) -> tuple[
    list[TraceStep], list[int]
]:
    """Validate the effective retained path, preserving original record positions.

    Callers first bind ALL records to the independently replayed IR. Native restore
    marks only its discarded intervals abandoned; those actions are not labels.
    Continuity and action validation still run on every retained action.
    """
    if any(record.get('order') != order for order, record in enumerate(records)):
        raise ValueError('native record order is incomplete')
    builder = _TraceStepBuilder(row,
        lambda raw, ascension: boundary_projection(raw, ascension=ascension))
    for record in records:
        if record.get('abandoned') is not True:
            builder.feed(record, record['order'])
    return builder.finish(len(records))
