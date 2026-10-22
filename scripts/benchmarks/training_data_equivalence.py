"""Compare one planned update's exact decoded data with a baseline checkout.

Both processes use public dataset loading and the production planner. The baseline
checkout supplies Python sources only; both read the same existing dataset. No
replay, data rebuild, model forward or complete epoch is performed.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import asdict, fields
from pathlib import Path
from typing import Protocol

import torch
from torch import Tensor

from encoding.arrays import ArraySceneInput
from policy.scene_trace import ArrayTraceStep
from training.batching import plan_epoch, trajectory_length
from training.config import parse_args
from training.preprocessing.loading import load_dataset


class _Digest(Protocol):
    def update(self, data: bytes, /) -> None: ...


def _json(digest: _Digest, value: object) -> None:
    encoded = json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    digest.update(len(encoded).to_bytes(8, 'little'))
    digest.update(encoded)


def _tensor(digest: _Digest, value: object) -> None:
    if not isinstance(value, Tensor) or value.device.type != 'cpu':
        raise TypeError('decoded arrays must contain CPU tensors')
    _json(digest, [str(value.dtype), list(value.shape)])
    content = value.detach().contiguous().numpy().tobytes()
    digest.update(len(content).to_bytes(8, 'little'))
    digest.update(content)


def _scene(digest: _Digest, scene: ArraySceneInput) -> None:
    _json(digest, [scene.vocabulary_fingerprint, scene.references, scene.scene_type])
    for name in ('relations', 'block_states', 'block_ids', 'record_indices',
                 'map_indices', 'attachment_indices'):
        _json(digest, name)
        _tensor(digest, getattr(scene, name))
    _json(digest, sorted(scene.groups))
    for kind, group in sorted(scene.groups.items()):
        _json(digest, kind)
        _tensor(digest, group.locations)
        _tensor(digest, group.categories)
        _json(digest, sorted(group.numbers))
        for name, number in sorted(group.numbers.items()):
            _json(digest, [name, type(number).__name__])
            for member in fields(number):
                _json(digest, member.name)
                _tensor(digest, getattr(number, member.name))


def _step(digest: _Digest, step: ArrayTraceStep) -> None:
    demonstration = step.demonstration
    if step.space.structure is not step.structure or (
        demonstration is not None and demonstration.structure is not step.structure
    ):
        raise ValueError('decoded action structure binding mismatch')
    _json(digest, dict(action=step.action, structure=step.structure.to_dict(),
                       references=step.reference_table, map_version=step.map_version,
                       terminal_outcome=step.terminal_outcome,
                       demonstration=None if demonstration is None else (
                           demonstration.tokens, demonstration.branching_positions)))
    _scene(digest, step.array_scene)
    prepared = step.prepared_map
    _json(digest, prepared is not None)
    if prepared is not None:
        _scene(digest, prepared.source)
        _scene(digest, prepared.scene)
        _json(digest, dict(required_refs=prepared.required_refs,
                           previous=None if prepared.previous is None else asdict(prepared.previous),
                           version=None if prepared.version is None else asdict(prepared.version)))


def snapshot(config_path: Path, update_index: int) -> dict[str, object]:
    config = parse_args(['--config', str(config_path)])
    torch.set_num_threads(config.threads)
    data = load_dataset(config.dataset)
    if data.trace_lengths is None:
        raise ValueError('existing trajectory length metadata is required')
    lengths = dict(enumerate(data.trace_lengths))
    plan = plan_epoch(data.train, lengths, seed=config.seed, batch_size=config.batch_size,
                      bucket_size=config.bucket_size, batch_tokens=config.batch_tokens,
                      accumulation_steps=config.accumulation_steps,
                      accumulation_tokens=config.accumulation_tokens)
    batches = plan[update_index]
    records: list[dict[str, object]] = []
    for index in (index for batch in batches for index in batch):
        trajectory = data.trajectories[index]
        if trajectory_length(trajectory) != lengths[index]:
            raise ValueError(f'trajectory {index} disagrees with its length metadata')
        digest = hashlib.sha256()
        for step in trajectory:
            if not isinstance(step, ArrayTraceStep):
                raise TypeError('benchmark requires existing array trajectories')
            _step(digest, step)
        records.append(dict(index=index, steps=len(trajectory), trace_length=lengths[index],
                            terminals=sum(step.space.terminal for step in trajectory),
                            all_fields_sha256=digest.hexdigest()))
        del trajectory
        gc.collect()
    return dict(dataset_fingerprint=data.fingerprint, update=update_index,
                batches=batches, trajectories=records)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/train/scene-trace.yaml'))
    parser.add_argument('--baseline-root', type=Path,
                        help='checkout containing the baseline src/ directory')
    parser.add_argument('--update', type=int, default=0)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--snapshot', action='store_true', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.update < 0:
        parser.error('--update must be nonnegative')
    if args.snapshot:
        print(json.dumps(snapshot(args.config.resolve(), args.update), sort_keys=True))
        return
    if args.baseline_root is None:
        parser.error('--baseline-root is required')
    baseline_src = args.baseline_root.resolve() / 'src'
    if not (baseline_src / 'training/data/binary_cache.py').is_file():
        parser.error('--baseline-root must contain src/training/data/binary_cache.py')
    environment = dict(os.environ, PYTHONPATH=str(baseline_src))
    baseline = json.loads(subprocess.check_output([
        sys.executable, str(Path(__file__).resolve()), '--config', str(args.config.resolve()),
        '--update', str(args.update), '--snapshot',
    ], env=environment, text=True))
    # JSON-normalize tuples before comparing the child process's representation.
    candidate = json.loads(json.dumps(snapshot(args.config.resolve(), args.update)))
    if candidate != baseline:
        raise AssertionError('decoded data differ; compare per-trajectory all_fields_sha256 values')
    result = dict(equal=True, baseline_root=str(args.baseline_root.resolve()), snapshot=candidate)
    content = json.dumps(result, indent=2) + '\n'
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content)
    else:
        print(content, end='')


if __name__ == '__main__':
    main()
