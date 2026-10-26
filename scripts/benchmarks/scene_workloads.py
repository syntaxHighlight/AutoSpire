"""Read-only, bounded real Scene workload manifests; never initializes a model.

PYTHONPATH=src uv run --project . python scripts/benchmarks/scene_workloads.py

Reuses finalized trajectory arrays and current map/layout/grouping code. The
primary sample is pinned by a prior shape report. A disjoint second sample tests
whether its main shape frequencies are peculiar to those trajectories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from encoding.arrays import ArraySceneInput
from encoding.owner_layout import prepare_owner_layout
from encoding.tensors import Vocabulary
from policy.crystal import prepare_crystal
from policy.scene_trace import (
    ArrayTraceStep,
    _scene_batch_width,
    _scene_batches,
    prepare_array_trajectory,
)
from training.batching import plan_epoch, trajectory_length
from training.data.cache import CacheEntry, read_trajectory
from training.preprocessing import store
from training.preprocessing.loading import _read, _vocabulary


@dataclass(frozen=True)
class Group:
    kind: str
    batch: int
    tokens: int
    valid_lengths: tuple[int, ...]
    microbatch: int

    @property
    def padding_fraction(self) -> float:
        return 1 - sum(self.valid_lengths) / (self.batch * self.tokens)

    @property
    def cells(self) -> int:
        return self.batch * self.tokens * self.tokens


@dataclass(frozen=True)
class Settings:
    summary: int = 4
    channels: int = 4
    heads: int = 4
    scene_batch: int = 32
    entity_slots: int = 8192
    attention_cells: int = 4194304
    trajectory_batch: int = 16
    trace_tokens: int = 8192
    bucket: int = 128
    accumulation_tokens: int = 8192


@dataclass(frozen=True)
class Trajectory:
    trace_tokens: int
    ordinary: tuple[tuple[ArraySceneInput, int], ...]
    crystal: tuple[tuple[int, int, int], ...]


def _read_sample(directory: Path, entries: list[CacheEntry], vocabulary: Vocabulary,
                 settings: Settings) -> tuple[list[Group], int]:
    trajectories = []
    for entry in entries:
        raw = read_trajectory(directory, entry)
        arrays = tuple(step for step in raw if isinstance(step, ArrayTraceStep))
        if len(arrays) != len(raw):
            raise ValueError('sample lacks ready array inputs; refusing a cache rebuild')
        steps = prepare_array_trajectory(arrays, vocabulary)
        ordinary = []
        crystals = []
        for step in steps:
            if step.space.terminal:
                continue
            item = step.prepared_map.scene if step.prepared_map is not None else step.array_scene
            crystal = prepare_crystal(item, vocabulary, step.space)
            if crystal is None:
                layout = prepare_owner_layout(item, vocabulary,
                                              referenced_refs=step.structure.references)
                ordinary.append((item, layout.interaction_count))
            else:
                crystals.append((crystal.width, crystal.height,
                                 crystal.interaction_count(settings.channels) + settings.summary))
        trajectories.append(Trajectory(trajectory_length(steps), tuple(ordinary), tuple(crystals)))
    lengths = {index: trajectory.trace_tokens for index, trajectory in enumerate(trajectories)}
    plan = plan_epoch(list(lengths), lengths, seed=42, batch_size=settings.trajectory_batch,
                      bucket_size=settings.bucket, batch_tokens=settings.trace_tokens,
                      accumulation_steps=1, accumulation_tokens=settings.accumulation_tokens)
    groups: list[Group] = []
    microbatch_count = 0
    for update in plan:
        for indices in update:
            ordinary = [pair for index in indices for pair in trajectories[index].ordinary]
            inputs = [pair[0] for pair in ordinary]
            counts = [pair[1] for pair in ordinary]
            batches = _scene_batches(inputs, summary_tokens=settings.summary, heads=settings.heads,
                                     max_scenes=settings.scene_batch,
                                     entity_slots=settings.entity_slots,
                                     attention_cells=settings.attention_cells, counts=counts)
            for batch in batches:
                width = _scene_batch_width(max(counts[i] for i in batch), len(batch),
                                           summary_tokens=settings.summary, heads=settings.heads,
                                           entity_slots=settings.entity_slots,
                                           attention_cells=settings.attention_cells)
                groups.append(Group('ordinary', len(batch), width + settings.summary,
                                    tuple(counts[i] + settings.summary for i in batch),
                                    microbatch_count))
            crystals = [shape for index in indices for shape in trajectories[index].crystal]
            # Mirrors SceneTracePolicy.encode crystal chunks then the compatible
            # width/height/resource-count groups in CrystalEncoder.forward_batch.
            for start in range(0, len(crystals), settings.scene_batch):
                compatible = Counter(crystals[start:start + settings.scene_batch])
                for (_, _, tokens), batch_count in compatible.items():
                    groups.append(Group('crystal', batch_count, tokens, (tokens,) * batch_count,
                                        microbatch_count))
            microbatch_count += 1
    return groups, microbatch_count


def _summary(groups: list[Group]) -> dict[str, object]:
    ordinary = [group for group in groups if group.kind == 'ordinary']
    total = sum(group.batch for group in ordinary)
    slots = sum(group.batch * group.tokens for group in ordinary)
    real = sum(sum(group.valid_lengths) for group in ordinary)
    cells = sum(group.cells for group in ordinary)
    real_cells = sum(sum(n*n for n in group.valid_lengths) for group in ordinary)
    histogram = Counter(f'{group.batch}x{group.tokens}' for group in ordinary)
    scene_counts = Counter({key: sum(group.batch for group in ordinary
                                    if f'{group.batch}x{group.tokens}' == key)
                            for key in histogram})
    return {
        'ordinary_groups': len(ordinary), 'ordinary_scenes': total,
        'group_counts': dict(sorted(histogram.items())),
        'scene_fraction_by_shape': {key: count/total for key, count in sorted(scene_counts.items())},
        'call_fraction_by_shape': {key: count/len(ordinary)
                                   for key, count in sorted(histogram.items())},
        'token_padding_fraction': 1-real/slots,
        'attention_padding_fraction': 1-real_cells/cells,
        'full_batch_call_fraction': sum(group.batch == 32 for group in ordinary)/len(ordinary),
        'crystal_groups': sum(group.kind == 'crystal' for group in groups),
        'crystal_scenes': sum(group.batch for group in groups if group.kind == 'crystal'),
    }


def _representatives(groups: list[Group]) -> list[dict[str, object]]:
    total = len(groups)
    cells = sum(group.cells for group in groups)
    by_shape: dict[tuple[str, int, int], list[Group]] = defaultdict(list)
    for group in groups:
        by_shape[group.kind, group.batch, group.tokens].append(group)
    result: list[dict[str, object]] = []
    for (kind, batch, tokens), matching in sorted(by_shape.items()):
        ordered = sorted(matching, key=lambda group: group.padding_fraction)
        strata = 3 if kind == 'ordinary' and batch == 32 and tokens in (64, 96) else 1
        for i in range(strata):
            support = ordered[len(ordered)*i//strata:len(ordered)*(i+1)//strata]
            representative = support[len(support)//2]
            label = ('low', 'medium', 'high')[i] if strata == 3 else 'median'
            result.append({
                'id': f'{kind}-b{batch}-n{tokens}-{label}',
                **asdict(representative),
                'padding_fraction': representative.padding_fraction,
                'support_groups': len(support), 'call_weight': len(support)/total,
                'attention_cell_weight': sum(group.cells for group in support)/cells,
                'selection': f'median actual group within {label} padding stratum',
            })
    if not any(row['kind'] == 'crystal' and row['batch'] == 1 for row in result):
        crystal = next((group for group in groups if group.kind == 'crystal'), None)
        if crystal is not None:
            result.append({
                'id': f'crystal-singleton-probe-n{crystal.tokens}', 'kind': 'crystal_probe',
                'batch': 1, 'tokens': crystal.tokens, 'valid_lengths': [crystal.tokens],
                'padding_fraction': 0, 'support_groups': 0,
                'call_weight': 0, 'attention_cell_weight': 0,
                'selection': 'singleton probe using an actual crystal row; not an observed group',
            })
    return result


def _strings(value: object) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ValueError('expected string list')
    return [str(item) for item in value]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path,
                        default=Path('docs/validation/evidence/scene-training-shapes-2026-10-24.json'))
    parser.add_argument('--output', type=Path, default=Path('/tmp/scene-real-workloads.json'))
    parser.add_argument('--validation-seed', type=int, default=20261025)
    args = parser.parse_args()
    torch.set_num_threads(1)
    started = time.monotonic()
    source = json.loads(args.source.read_text())
    directory = Path(source['dataset'])
    meta, records = _read(directory)
    if meta['index_fingerprint'] != source['source_index']:
        raise ValueError('dataset differs from pinned shape evidence')
    vocabulary = _vocabulary(meta['vocabulary'])
    entries = [store.entry_from_item(item) for item in records if item['state'] == 'succeeded']
    by_hash = {entry.run_hash: entry for entry in entries}
    primary = [by_hash[name] for name in _strings(source['run_hashes'])]
    excluded = {entry.run_hash for entry in primary}
    candidates = [entry for entry in entries if entry.run_hash not in excluded]
    random.Random(args.validation_seed).shuffle(candidates)
    validation = candidates[:32]
    if max(sum(entry.steps for entry in sample) for sample in (primary, validation)) > 20000:
        raise ValueError('sample exceeds 20000 source steps; refusing expansion')
    settings = Settings()
    if (source['summary_tokens'] != settings.summary or source['heads'] != settings.heads
            or source['scene_batching'] != {
                'max_scenes': settings.scene_batch, 'max_entity_slots': settings.entity_slots,
                'max_attention_cells': settings.attention_cells}
            or source['training_batching'] != {
                'max_trajectories': settings.trajectory_batch,
                'max_padded_tokens': settings.trace_tokens, 'length_bucket_size': settings.bucket}):
        raise ValueError('pinned shape report uses different grouping settings')
    groups, microbatches = _read_sample(directory, primary, vocabulary, settings)
    print(f'primary: {len(groups)} groups, {time.monotonic()-started:.2f}s', flush=True)
    check_groups, check_microbatches = _read_sample(directory, validation, vocabulary, settings)
    paths = ('src/encoding/owner_layout.py', 'src/encoding/subject_relations.py',
             'src/policy/scene_trace.py', 'src/policy/crystal.py')
    report = {
        'schema': 'autospire-real-scene-workloads-v1', 'source_report': str(args.source),
        'dataset': str(directory), 'source_index': meta['index_fingerprint'],
        'vocabulary': vocabulary.fingerprint(), 'settings': asdict(settings),
        'primary_run_hashes': [entry.run_hash for entry in primary],
        'microbatch_count': microbatches, 'summary': _summary(groups),
        'mask_contract': 'Ordinary: prefix valid [summary tokens, subjects, padding]; '
                         'valid[b,i] = i < valid_lengths[b]. Crystal compatible groups have '
                         'no padding, so all positions are valid.',
        'representatives': _representatives(groups),
        'all_groups': [asdict(group) for group in groups],
        'validation_sample': {
            'seed': args.validation_seed, 'disjoint': True,
            'run_hashes': [entry.run_hash for entry in validation],
            'trajectory_count': len(validation), 'microbatch_count': check_microbatches,
            'summary': _summary(check_groups),
        },
        'limits': 'Random trajectory sample, not uniform scene sampling; plan_epoch rebuilt '
                  'within each 32-trajectory sample, not extracted from a whole epoch. '
                  'Does not represent online inference ready-queue batch sizes.',
        'source_sha256': {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in paths},
        'elapsed_seconds': time.monotonic()-started,
    }
    args.output.write_text(json.dumps(report, separators=(',', ':'), allow_nan=False)+'\n')
    print(json.dumps({'output': str(args.output), 'primary': report['summary'],
                      'validation': report['validation_sample'],
                      'elapsed_seconds': report['elapsed_seconds']}), flush=True)


if __name__ == '__main__':
    main()
