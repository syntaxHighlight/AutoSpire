"""Bounded, from-scratch alternating-V / fused-V comparison.

Run this file in separate processes with PYTHONPATH pointing at the source under
test. Only the baseline process installs a local V-only loss adapter; production
code and prepared data are never changed. `prepare` freezes the grouped split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import shutil
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Any

os.environ.setdefault('PYTORCH_MPS_PREFER_METAL', '1')
os.environ.setdefault('PYTORCH_MPS_FAST_MATH', '0')
os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '0')

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import Tensor  # noqa: E402

import policy.scene_trace as policy  # noqa: E402
from policy.returns import trajectory_returns  # noqa: E402
from policy.value import ValueHead  # noqa: E402
from policy.value_buckets import ValueBucket  # noqa: E402
from training.data.cache import read_trajectory  # noqa: E402
from training.data.splitting import split_runs  # noqa: E402
from training.evaluation import EvaluationConfig, evaluate_games  # noqa: E402
from training.preprocessing import store  # noqa: E402
from training.preprocessing.loading import _read, _vocabulary  # noqa: E402
from training.process_memory import current_process_memory  # noqa: E402


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def target_digest(returns: Sequence[float] | None) -> str:
    """Hash the actual FP32 supervision, independent of Python float roundoff."""
    if returns is None:
        raise ValueError('selected trajectory has no valid return targets')
    return hashlib.sha256(np.asarray(returns, dtype='<f4').tobytes()).hexdigest()


def source_digest(directory: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(directory.rglob('*.py')):
        digest.update(path.relative_to(directory).as_posix().encode() + b'\0')
        digest.update(path.read_bytes() + b'\0')
    return digest.hexdigest()


class AlternatingVOnlyBucket(ValueBucket):
    """Experiment-only adapter: keep alternating history, supervise Scene V only."""

    @classmethod
    def evaluate(cls, head: ValueHead, hidden: Tensor, batches: Sequence[int],
                 returns: Sequence[Sequence[float]]) -> AlternatingVOnlyBucket:
        lengths = tuple(2 * len(row) for row in returns)
        width = max(lengths) // 2
        positions = torch.arange(width, device=hidden.device) * 2
        batch_indices = torch.tensor(batches, device=hidden.device)
        inputs = hidden[batch_indices[:, None], positions[None, :]]
        targets = hidden.new_zeros((len(batches), width), dtype=torch.float32)
        valid = torch.zeros_like(targets, dtype=torch.bool)
        for index, row in enumerate(returns):
            targets[index, :len(row)] = torch.tensor(row, device=hidden.device)
            valid[index, :len(row)] = True
        return cls(head(inputs).float(), targets, valid, tuple(batches), lengths)

    def public_rows(self) -> tuple[tuple[Tensor, ...], tuple[Tensor, ...]]:
        return (tuple(self.predictions[i, :length // 2] for i, length in enumerate(self.lengths)),
                tuple(self.targets[i, :length // 2] for i, length in enumerate(self.lengths)))

    def action_weights(self, *, strength: float, temperature: float,
                       minimum: float, maximum: float) -> Tensor:
        advantage = (self.targets - self.predictions.detach()) / temperature
        clipped = advantage.clamp(math.log(minimum), math.log(maximum)).exp()
        return (1 + strength * (clipped - 1)).detach()


def prepare(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise ValueError('manifest output must name a new file')
    meta, items = _read(args.dataset)
    succeeded = [item for item in items if item['state'] == 'succeeded']
    validation, groups = split_runs([item['row'] for item in succeeded], seed=args.split_seed)
    vocabulary = _vocabulary(meta['vocabulary'])
    selected: dict[str, list[dict[str, object]]] = {'train': [], 'validation': []}
    inspected = 0
    for item in sorted(succeeded, key=lambda row: (row['entry']['steps'], row['run_hash'])):
        if not 2 <= item['entry']['steps'] <= args.max_actions + 1:
            continue
        split = 'validation' if item['run_hash'] in validation else 'train'
        if len(selected[split]) >= args.trajectories:
            continue
        inspected += 1
        steps = read_trajectory(args.dataset, store.entry_from_item(item))
        returns = trajectory_returns(steps, vocabulary)
        if returns is None:
            continue
        selected[split].append(dict(run_hash=item['run_hash'], actions=len(returns),
                                    character=item['row']['character'],
                                    seed_hash=item['row']['seed_hash'],
                                    player_group=item['row'].get('player_group'),
                                    target_fp32_sha256=target_digest(returns)))
        if all(len(rows) == args.trajectories for rows in selected.values()):
            break
    if any(len(rows) != args.trajectories for rows in selected.values()):
        raise ValueError(f'insufficient eligible complete trajectories: {selected}')
    write_json(args.output, dict(dataset_identity=meta['identity'],
                                index_fingerprint=meta['index_fingerprint'],
                                vocabulary_fingerprint=meta['vocabulary_fingerprint'],
                                split_seed=args.split_seed, independent_groups=groups,
                                inspected=inspected, max_actions=args.max_actions,
                                selection='shortest eligible complete trajectories after grouped split',
                                selected=selected))
    print(json.dumps(selected), flush=True)


def synchronize(device: str) -> None:
    if device == 'mps':
        torch.mps.synchronize()


class MemoryPeak:
    """Sample allocator/physical footprint separately; RSS high-water mark is native."""

    def __init__(self, device: str) -> None:
        self.device = device
        self.peaks: dict[str, int] = {}
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self) -> None:
        while not self.stop.is_set():
            values = current_process_memory()
            if self.device == 'mps':
                values.update(mps_allocated_bytes=torch.mps.current_allocated_memory(),
                              mps_driver_bytes=torch.mps.driver_allocated_memory())
            for key, value in values.items():
                self.peaks[key] = max(self.peaks.get(key, 0), value)
            self.stop.wait(.01)

    def finish(self) -> dict[str, int | float]:
        self.stop.set()
        self.thread.join()
        return dict(self.peaks, process_lifetime_peak_rss_bytes=resource.getrusage(
            resource.RUSAGE_SELF).ru_maxrss, sampling_interval_seconds=.01)


def evaluate(model: policy.SceneTracePolicy, rows: list[tuple[policy.PolicyStep, ...]],
             constant: float, args: argparse.Namespace) -> dict[str, object]:
    model.eval()
    mse, mae, baseline_mse, baseline_mae = [], [], [], []
    ce_sum = 0.0
    actions = 0
    counts = np.zeros(4, dtype=np.int64)
    with torch.no_grad(), torch.autocast(args.device, dtype=torch.bfloat16,
                                        enabled=args.precision == 'bf16'):
        for steps in rows:
            result = model.supervise(model.encode([steps]))
            prediction = result.value_predictions[0].float()
            target = result.return_targets[0].float()
            if len(prediction) != sum(not step.space.terminal for step in steps):
                raise AssertionError('V must have exactly one value per decision')
            difference = prediction - target
            mse.append(float(difference.square().mean()))
            mae.append(float(difference.abs().mean()))
            baseline_mse.append(float((constant - target).square().mean()))
            baseline_mae.append(float((constant - target).abs().mean()))
            ce_sum += float(result.unweighted_loss_sum)
            actions += result.action_count
            counts += result.teacher_forced_accuracy_counts.cpu().numpy()
    model.train()
    return dict(v_mse=float(np.mean(mse)), v_mae=float(np.mean(mae)),
                constant_prediction=constant, constant_mse=float(np.mean(baseline_mse)),
                constant_mae=float(np.mean(baseline_mae)),
                unweighted_action_ce=ce_sum / actions,
                choice_accuracy=float(counts[0] / counts[1]),
                complete_action_accuracy=float(counts[2] / counts[3]),
                branching_choices=int(counts[1]), branching_actions=int(counts[3]),
                value_reduction='equal trajectory means',
                action_reduction='sum choice CE / complete actions containing a choice')


def run(args: argparse.Namespace) -> None:
    if args.output.exists():
        raise ValueError('output must name a new directory')
    args.output.mkdir(parents=True)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    if args.arm == 'alternating-v':
        setattr(policy, 'ValueBucket', AlternatingVOnlyBucket)
    manifest = json.loads(args.manifest.read_text())
    meta, items = _read(args.dataset)
    if meta['index_fingerprint'] != manifest['index_fingerprint']:
        raise ValueError('dataset changed since manifest preparation')
    lookup = {item['run_hash']: item for item in items}
    vocabulary = _vocabulary(meta['vocabulary']).with_catalog(json.loads(args.catalog.read_text()))
    splits = {split: [read_trajectory(args.dataset, store.entry_from_item(lookup[row['run_hash']]))
                      for row in rows] for split, rows in manifest['selected'].items()}
    for split, rows in splits.items():
        for steps, selected in zip(rows, manifest['selected'][split], strict=True):
            returns = trajectory_returns(steps, vocabulary)
            if target_digest(returns) != selected['target_fp32_sha256']:
                raise ValueError('return targets changed since manifest preparation')
    train = splits['train']
    targets = [trajectory_returns(steps, vocabulary) for steps in train]
    if any(row is None for row in targets):
        raise ValueError('selected training target unavailable')
    constant = float(np.mean([np.mean(row) for row in targets if row is not None]))
    config = policy.SceneTraceConfig(
        vocabulary, dimension=32, heads=4, scene_layers=1, trace_layers=1,
        summary_tokens=2, trace_width=64, scene_loops=1, trace_loops=2,
        trace_backend='gdn2', gdn2_heads=4, gdn2_key_dimension=16,
        gdn2_value_dimension=16, gdn2_chunk_size=32, action_head_dimension=32,
        action_heads=4, value_head_dimension=32)
    model = policy.SceneTracePolicy(config).to(args.device)
    model.set_activation_checkpointing(True)
    model.set_compilation_targets([])
    model.set_scene_batching(16, 4096, 4194304)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.01)
    result: dict[str, Any] = dict(
        arm=args.arm, seed=args.seed, source=str(Path(policy.__file__).resolve()),
        source_python_tree_sha256=source_digest(Path(policy.__file__).resolve().parent.parent),
        torch=torch.__version__, device=args.device, precision=args.precision,
        config={key: value for key, value in config.to_dict().items() if key != 'vocabulary'},
        parameters=sum(parameter.numel() for parameter in model.parameters()),
        manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        optimizer=dict(name='AdamW', lr=args.lr, weight_decay=.01, clip=1.0),
        budget=dict(passes=args.passes, training_actions_per_pass=sum(
            row['actions'] for row in manifest['selected']['train']),
                    train_trajectories=len(train), validation_trajectories=len(splits['validation'])),
        initial={split: evaluate(model, rows, constant, args) for split, rows in splits.items()},
        passes=[])
    update_seconds = []
    for pass_index in range(args.passes):
        strength = min(1., max(0., (pass_index - 1) / 1.))
        objectives = []
        for index, steps in enumerate(train):
            synchronize(args.device)
            started = time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(args.device, dtype=torch.bfloat16,
                                enabled=args.precision == 'bf16'):
                supervision = model.supervise(model.encode([steps]), advantage_strength=strength)
                objective = supervision.loss + supervision.value_loss
            if not torch.isfinite(objective):
                raise ValueError('nonfinite full objective')
            torch.autograd.backward(objective)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            synchronize(args.device)
            elapsed = time.monotonic() - started
            update_seconds.append(elapsed)
            objectives.append(float(objective.detach()))
            print(json.dumps(dict(stage='update', arm=args.arm, seed=args.seed,
                                  pass_index=pass_index + 1, trajectory=index,
                                  seconds=elapsed, grad_norm=float(norm))), flush=True)
        row = dict(pass_index=pass_index + 1, advantage_strength=strength,
                   objective=float(np.mean(objectives)),
                   evaluation={split: evaluate(model, rows, constant, args)
                               for split, rows in splits.items()})
        result['passes'].append(row)
        write_json(args.output / 'result.json', result)
    result['training_memory'] = dict(process_lifetime_peak_rss_bytes=resource.getrusage(
        resource.RUSAGE_SELF).ru_maxrss)
    decisions = result['budget']['training_actions_per_pass'] * args.passes
    total_seconds = sum(update_seconds)
    result['performance'] = dict(full_update_seconds=update_seconds,
                                 total_update_seconds=total_seconds,
                                 actions_per_second=decisions / total_seconds,
                                 updates_per_second=len(update_seconds) / total_seconds,
                                 trace_positions_per_pass=result['budget'][
                                     'training_actions_per_pass'] * (2 if args.arm == 'alternating-v' else 1),
                                 measured_scope='encode + policy/value loss + backward + clip + AdamW + synchronize',
                                 compilation='torch.compile disabled; first backward kernel use included in first update',
                                 excludes='data disk reads, evaluation and engine I/O')
    write_json(args.output / 'result.json', result)
    if args.engine is not None:
        os.environ['AUTOSPIRE_DOTNET'] = str(args.dotnet)
        config_eval = EvaluationConfig(characters=('IRONCLAD', 'DEFECT'),
                                       games_per_character=1, seed=args.seed,
                                       workers=2, batch_size=2, precision=args.precision,
                                       max_actions=args.engine_actions,
                                       max_seconds=args.engine_seconds, engine_timeout=10.)
        all_rows = [item['row'] for item in items if item['state'] == 'succeeded']
        report = evaluate_games(
            model, config_eval, engine=args.engine, output_dir=args.output / 'engine',
            checkpoint_identity=f'{args.arm}:{args.seed}:{args.manifest.name}:{args.passes}',
            training_seed_hashes=frozenset(row['seed_hash'] for row in all_rows),
            training_player_groups=frozenset(row['player_group'] for row in all_rows
                                            if row.get('player_group') is not None))
        journal = json.loads((args.output / 'engine/evaluation.json').read_text())
        result['engine'] = dict(config=asdict(config_eval), metrics=report.metrics(),
                                identity=report.identity,
                                engine_identity=journal['binding']['engine'],
                                results=[asdict(row) for row in report.results])
        write_json(args.output / 'result.json', result)
        # The report retains the necessary bounded results and runtime identity;
        # discard the journal's duplicate all-dataset admission hashes.
        shutil.rmtree(args.output / 'engine')
    # A separate, discarded full update samples memory without perturbing timed
    # training or evaluated weights. It is not part of the fixed fit budget.
    model.train()
    peak = MemoryPeak(args.device)
    peak.thread.start()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.precision == 'bf16'):
        probe = model.supervise(model.encode([train[-1]]), advantage_strength=1.)
        probe_objective = probe.loss + probe.value_loss
    torch.autograd.backward(probe_objective)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    optimizer.step()
    synchronize(args.device)
    result['memory_probe'] = dict(peak.finish(),
                                 scope='one separate discarded full update after evaluation',
                                 actions=len(train[-1]) - 1)
    write_json(args.output / 'result.json', result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('operation', choices=('prepare', 'run'))
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--catalog', type=Path, default=Path('data/catalog-24724944.json'))
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--split-seed', type=int, default=61026)
    parser.add_argument('--trajectories', type=int, default=4)
    parser.add_argument('--max-actions', type=int, default=160)
    parser.add_argument('--arm', choices=('alternating-v', 'fused-v'))
    parser.add_argument('--seed', type=int, default=20261026)
    parser.add_argument('--passes', type=int, default=3)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--device', choices=('cpu', 'mps'), default='mps')
    parser.add_argument('--precision', choices=('fp32', 'bf16'), default='bf16')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--engine', type=Path)
    parser.add_argument('--dotnet', type=Path)
    parser.add_argument('--engine-actions', type=int, default=80)
    parser.add_argument('--engine-seconds', type=float, default=30.)
    args = parser.parse_args()
    if min(args.passes, args.threads, args.trajectories, args.max_actions,
           args.engine_actions, args.engine_seconds, args.lr) <= 0:
        parser.error('all budgets must be positive')
    if args.operation == 'run' and (args.arm is None or args.manifest is None):
        parser.error('run requires --arm and --manifest')
    if args.engine is not None and args.dotnet is None:
        parser.error('--engine requires --dotnet')
    if args.operation == 'prepare':
        prepare(args)
    else:
        run(args)


if __name__ == '__main__':
    main()
