"""Bounded fresh-initialization loop-depth comparison on identical real updates.

Run with ``uv run --project . --extra gdn2 --extra data-jit python -m
scripts.diagnostics.loop_depth --output .local/experiments/loop-depth-20261026``.
Each configuration runs in a separate child process. No production checkpoint is read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from training.config import parse_args as training_args
from training.runtime import apply_mps_environment

BRANCHES = {'s2-t2': (2, 2), 's1-t2': (1, 2), 's2-t1': (2, 1)}
CHARACTERS = ('IRONCLAD', 'SILENT', 'REGENT', 'NECROBINDER', 'DEFECT')


def write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def worker(args: argparse.Namespace) -> None:
    config = training_args(['--config', str(args.config)])
    config.scene_loops, config.trace_loops = BRANCHES[args.branch]
    config.inference_cache_directory = None
    apply_mps_environment(config)

    import torch

    from encoding.array_kernels import data_jit_mode
    from policy.scene_trace import SceneTracePolicy
    from training.batching import plan_epoch
    from training.data.loading import load_microbatches
    from training.model_setup import configure_model_runtime, model_config
    from training.optimizers import build_optimizers, build_schedulers
    from training.preprocessing.loading import load_dataset, read_manifest
    from training.trainer import evaluate, update

    torch.set_num_threads(config.threads)
    random.seed(config.seed)
    torch.manual_seed(config.seed)
    started = time.perf_counter()
    destination = args.output / f'{args.branch}.json'
    report: dict[str, Any] = dict(status='initializing', branch=args.branch,
        scene_loops=config.scene_loops, trace_loops=config.trace_loops,
        seed=config.seed, updates=[], script_sha256=hashlib.sha256(
            Path(__file__).read_bytes()).hexdigest(), limitations=[
        'One initialization and twelve early warmup updates cannot rank final convergence or RL readiness.',
        'Scene residual scale follows configured effective depth; this compares deployable configurations.',
        'Held-out set is five complete medium-short trajectories, one per character; not population-representative.',
        'Decoded action accuracy follows demonstrated history and includes forced actions; not autonomous gameplay.',
        'No checkpoint is loaded or exported. Advantage strength is zero as in the first formal epoch.'])
    write_json(destination, report)
    inputs = load_dataset(config.dataset, validation_fraction=config.validation_fraction,
                          split_seed=config.split_seed)
    if inputs.trace_lengths is None:
        raise ValueError('precomputed complete Trace lengths required')
    lengths = dict(enumerate(inputs.trace_lengths))
    def epoch_plan(epoch: int) -> tuple[tuple[tuple[int, ...], ...], ...]:
        return plan_epoch(inputs.train, lengths, seed=config.seed + epoch,
            batch_size=config.batch_size, bucket_size=config.bucket_size,
            batch_tokens=config.batch_tokens, accumulation_steps=config.accumulation_steps,
            accumulation_tokens=config.accumulation_tokens)
    plan = epoch_plan(0)
    total_steps = sum(len(epoch_plan(epoch)) for epoch in range(config.epochs))
    rows = read_manifest(config.dataset)['runs']
    heldout = []
    for character in CHARACTERS:
        candidates = [i for i in inputs.validation
                      if rows[i]['source']['character'] == character and 200 <= lengths[i] <= 600]
        if not candidates:
            raise ValueError(f'no eligible heldout trajectory for {character}')
        heldout.append(min(candidates, key=lambda i: (abs(lengths[i] - 400), i)))
    selected_plan = plan[:args.updates]
    if len(selected_plan) != args.updates:
        raise ValueError('not enough optimizer updates')
    report.update(dataset_fingerprint=inputs.fingerprint, split=inputs.partition,
        selected_updates=selected_plan, selected_trace_tokens=[sum(lengths[i] for batch in group
            for i in batch) for group in selected_plan], full_schedule_steps=total_steps,
        epoch_update_count=len(plan), heldout=[dict(index=i, run_hash=rows[i]['run_hash'],
            character=rows[i]['source']['character'], trace_tokens=lengths[i]) for i in heldout])
    model = SceneTracePolicy(model_config(config, inputs.vocabulary))
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode())
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.contiguous().view(torch.uint8).numpy().tobytes())
    report.update(initial_state_sha256=digest.hexdigest(),
        parameters=sum(p.numel() for p in model.parameters()),
        scene_residual_scale=model.scene.interaction.layers[0].residual_scale)
    model.to(config.device)
    configure_model_runtime(model, config)
    optimizers = build_optimizers(model, config)
    schedulers = build_schedulers(optimizers, config, total_steps)
    def sync() -> None:
        if config.device == 'mps':
            torch.mps.synchronize()
    def validation() -> dict[str, Any]:
        before = time.perf_counter()
        with data_jit_mode(config.data_jit):
            result = evaluate(model, (inputs.trajectories[i] for i in heldout),
                use_cache=True, precision=config.precision, value_loss_weight=config.value_loss_weight)
        sync()
        result['seconds'] = time.perf_counter() - before
        scene_rows = list(result['by_scene'].values())
        actions = sum(row['actions'] for row in scene_rows)
        choices = sum(row['choices'] for row in scene_rows)
        result['decoded_action_accuracy'] = sum(row['correct'] for row in scene_rows) / max(actions, 1)
        result['teacher_forced_choice_accuracy'] = sum(row['correct_choices'] for row in scene_rows) / max(choices, 1)
        result['all_actions'] = actions
        result['nonbranching_action_fraction'] = 1 - result['effective_actions'] / max(actions, 1)
        return result
    report['status'] = 'initial_validation'
    write_json(destination, report)
    report['initial_validation'] = validation()
    write_json(destination, report)
    model.train()
    for number, group in enumerate(selected_plan):
        before_load = time.perf_counter()
        with load_microbatches(inputs.trajectories, group, workers=0,
            prefetch_factor=config.prefetch_factor, seed=config.seed,
            data_jit=config.data_jit) as stream:
            loaded = list(stream)
        load_seconds = time.perf_counter() - before_load
        sync()
        before = time.perf_counter()
        learning_rates = [optimizer.param_groups[0]['lr'] for optimizer in optimizers]
        details = update(model, optimizers, loaded, precision=config.precision,
            value_loss_weight=config.value_loss_weight, advantage_strength=0.0)
        sync()
        seconds = time.perf_counter() - before
        for scheduler in schedulers:
            scheduler.step()
        del loaded
        report['updates'].append(dict(update=number + 1, seconds=seconds,
            load_seconds=load_seconds, learning_rates=learning_rates, **details))
        report['status'] = 'training'
        write_json(destination, report)
        print(json.dumps(dict(branch=args.branch, update=number + 1, seconds=seconds,
            action_loss=details['action_loss'])), flush=True)
    report['status'] = 'final_validation'
    write_json(destination, report)
    report['final_validation'] = validation()
    report.update(status='complete', total_seconds=time.perf_counter() - started,
        warm_median_update_seconds=statistics.median(row['seconds'] for row in report['updates'][1:])
            if len(report['updates']) > 1 else None)
    write_json(destination, report)
    print(json.dumps(dict(branch=args.branch, status='complete', total_seconds=report['total_seconds'])), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/train/scene-trace-20m.yaml'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=12)
    parser.add_argument('--branch', choices=tuple(BRANCHES))
    args = parser.parse_args()
    if not 1 <= args.updates <= 12:
        parser.error('updates must be between 1 and 12')
    args.output.mkdir(parents=True, exist_ok=True)
    if args.branch:
        worker(args)
        return
    for branch in BRANCHES:
        if (args.output / f'{branch}.json').exists():
            raise FileExistsError(f'refusing to overwrite {branch} output')
        subprocess.run([sys.executable, '-m', 'scripts.diagnostics.loop_depth', '--config',
            str(args.config), '--output', str(args.output), '--updates', str(args.updates),
            '--branch', branch], check=True)
    reports = [json.loads((args.output / f'{branch}.json').read_bytes()) for branch in BRANCHES]
    if len({row['initial_state_sha256'] for row in reports}) != 1:
        raise ValueError('initial state mismatch')
    if any(row['selected_updates'] != reports[0]['selected_updates'] for row in reports):
        raise ValueError('data order mismatch')
    write_json(args.output / 'summary.json', dict(initial_state_equal=True,
        data_order_equal=True, branches=[dict(branch=row['branch'],
            initial_validation=row['initial_validation'], final_validation=row['final_validation'],
            warm_median_update_seconds=row['warm_median_update_seconds'],
            total_seconds=row['total_seconds']) for row in reports]))


if __name__ == '__main__':
    main()
