"""Controlled value-only fitting on a fixed bounded set of complete training trajectories."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

from training.config import parse_args as parse_training_args
from training.runtime import apply_mps_environment

# Match the production Metal precision environment before importing Torch.
_RUNTIME = parse_training_args(['--config', 'configs/train/scene-trace-20m.yaml'])
apply_mps_environment(_RUNTIME)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from torch import Tensor  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from policy.scene_trace import SceneTraceConfig, SceneTracePolicy  # noqa: E402
from scripts.diagnostics.value_learning import (  # noqa: E402
    Sample,
    build_sample,
    metrics,
)
from training.preprocessing.loading import _read, _vocabulary  # noqa: E402


def synchronize(device: str) -> None:
    if device == 'mps':
        torch.mps.synchronize()


def atomic_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def hidden_row(model: SceneTracePolicy, sample: Sample) -> Tensor:
    memory = model.encode([sample.steps])
    hidden, _ = model._sequence(memory, None)
    return hidden[0, :2 * len(sample.targets)]


def target_row(sample: Sample, device: str) -> Tensor:
    return torch.tensor(sample.targets, device=device, dtype=torch.float32).repeat_interleave(2)


def loss_value(predicted: Tensor, targets: Tensor, loss: str) -> Tensor:
    return F.huber_loss(predicted, targets) if loss == 'huber' else .5 * F.mse_loss(predicted, targets)


def summary(samples: list[Sample], predictions: list[NDArray[np.float64]]) -> dict[str, object]:
    def group(parity: int | None) -> dict[str, object]:
        rows = predictions if parity is None else [row[parity::2] for row in predictions]
        targets = [np.repeat(sample.targets, 2) if parity is None else np.asarray(sample.targets)
                   for sample in samples]
        flat_targets = np.concatenate(targets)
        weights = np.concatenate([np.full(len(row), 1 / len(row)) for row in rows])
        all_metrics = metrics(np.concatenate(rows), flat_targets, float(flat_targets.mean()), weights)
        return {key: all_metrics[key] for key in (
            'positions', 'trajectory_equal_huber', 'trajectory_equal_mse',
            'trajectory_equal_mae', 'trajectory_equal_r2', 'trajectory_equal_bias',
            'trajectory_equal_explained_variance', 'trajectory_equal_optimal_mean_huber')}
    return {'all': group(None), 'V': group(0), 'Q': group(1)}


def new_model(config: SceneTraceConfig, state: dict[str, Tensor], args: argparse.Namespace,
              frozen: bool) -> SceneTracePolicy:
    model = SceneTracePolicy(config).to(args.device)
    model.load_state_dict(state)
    model.set_activation_checkpointing(True)
    model.set_scene_batching(_RUNTIME.scene_batch_size, _RUNTIME.scene_entity_slots,
                             _RUNTIME.scene_attention_cells)
    # Compilation itself is excluded from this optimizer experiment. The same
    # Scene/Action/GDN2 kernels and real backward remain in use in both full branches.
    model.set_compilation_targets([])
    model.set_scene_attention_backend(_RUNTIME.scene_attention)
    if frozen:
        model.requires_grad_(False)
        model.value_head.requires_grad_(True)
    model.train()
    return model


def evaluate(model: SceneTracePolicy, samples: list[Sample], args: argparse.Namespace,
             features: list[Tensor] | None) -> dict[str, object]:
    predictions = []
    model.eval()
    with torch.no_grad(), torch.autocast(args.device, dtype=torch.bfloat16,
                                        enabled=args.precision == 'bf16'):
        for index, sample in enumerate(samples):
            hidden = hidden_row(model, sample) if features is None else features[index].to(args.device)
            predictions.append(model.value_head(hidden).float().cpu().numpy().astype(np.float64))
    model.train()
    return summary(samples, predictions)


def run_branch(config: SceneTraceConfig, state: dict[str, Tensor], samples: list[Sample],
               args: argparse.Namespace, *, frozen: bool, loss: str,
               features: list[Tensor] | None) -> dict[str, Any]:
    name = ('head' if frozen else 'full') + '-' + loss
    torch.manual_seed(args.seed)
    model = new_model(config, state, args, frozen)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=.01)
    result: dict[str, Any] = dict(name=name, parameters=sum(p.numel() for p in parameters),
                                 initial=evaluate(model, samples, args, features), passes=[])
    started = time.monotonic()
    passes = args.head_passes if frozen else args.passes
    for pass_index in range(passes):
        pass_started = time.monotonic()
        losses = []
        norms = []
        for offset in range(0, len(samples), args.accumulate):
            group = samples[offset:offset + args.accumulate]
            optimizer.zero_grad(set_to_none=True)
            for index, sample in enumerate(group, offset):
                with torch.autocast(args.device, dtype=torch.bfloat16,
                                    enabled=args.precision == 'bf16'):
                    hidden = (hidden_row(model, sample) if features is None
                              else features[index].to(args.device))
                    predicted = model.value_head(hidden).float()
                    objective = loss_value(predicted, target_row(sample, args.device), loss)
                if not torch.isfinite(objective):
                    raise RuntimeError(f'{name}: nonfinite objective')
                losses.append(float(objective.detach()))
                torch.autograd.backward(objective / len(group))
                del hidden, predicted, objective
            if not frozen:
                print(json.dumps(dict(branch=name, stage='training_group',
                                      pass_index=pass_index+1, completed=min(offset+len(group), len(samples)),
                                      total=len(samples))), flush=True)
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            norms.append(float(norm))
            optimizer.step()
        synchronize(args.device)
        row: dict[str, Any] = dict(pass_index=pass_index + 1, online_objective=float(np.mean(losses)),
                   grad_norm_mean=float(np.mean(norms)), grad_norm_max=max(norms),
                   clipped_fraction=sum(norm > 1 for norm in norms) / len(norms),
                   seconds=time.monotonic() - pass_started)
        result['passes'].append(row)
        if not frozen or pass_index + 1 in (1, args.passes, 20, 100, 200, 500, passes):
            row['evaluation'] = evaluate(model, samples, args, features)
        atomic_json(args.output / (name + '.json'), result)
        print(json.dumps(dict(branch=name, **row)), flush=True)
        if not frozen and time.monotonic() - started >= args.branch_seconds:
            result['budget_stopped_after_complete_pass'] = True
            break
    result['final'] = evaluate(model, samples, args, features)
    result['seconds'] = time.monotonic() - started
    result['updates'] = len(result['passes']) * ((len(samples) + args.accumulate - 1) // args.accumulate)
    atomic_json(args.output / (name + '.json'), result)
    del optimizer, model
    if args.device == 'mps':
        torch.mps.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('.local/data/replay-traces-all'))
    parser.add_argument('--checkpoint', type=Path, default=Path(
        '.local/training/scene-trace-20m-v15/checkpoints/trace-epoch-0004.pt'))
    parser.add_argument('--catalog', type=Path, default=Path('data/catalog-24724944.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'mps'), default='mps')
    parser.add_argument('--precision', choices=('fp32', 'bf16'), default='bf16')
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--candidates', type=int, default=100)
    parser.add_argument('--max-steps', type=int, default=1200)
    parser.add_argument('--seed', type=int, default=20261026)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--passes', type=int, default=3)
    parser.add_argument('--head-passes', type=int, default=20)
    parser.add_argument('--accumulate', type=int, default=4)
    parser.add_argument('--branch-seconds', type=float, default=300)
    parser.add_argument('--pilot', action='store_true')
    parser.add_argument('--scope', choices=('all', 'head', 'full'), default='all')
    args = parser.parse_args()
    if min(args.samples, args.candidates, args.max_steps, args.threads, args.passes,
           args.head_passes, args.accumulate) < 1:
        parser.error('sample and update bounds must be positive')
    if args.output.exists():
        parser.error('output directory must be new')
    args.output.mkdir(parents=True)
    torch.set_num_threads(args.threads)
    args.selection = 'stratified'
    meta, items = _read(args.dataset)
    vocabulary = _vocabulary(meta['vocabulary']).with_catalog(json.loads(args.catalog.read_text()))
    inspected, samples = build_sample(args, vocabulary, items)
    if len(samples) != args.samples:
        raise ValueError(f'expected {args.samples} complete trajectories, got {len(samples)}')
    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config_data = dict(payload['report']['config'])
    config_data['vocabulary'] = vocabulary
    config = SceneTraceConfig(**config_data)
    if payload['signature']['vocabulary'] != vocabulary.fingerprint():
        raise ValueError('checkpoint vocabulary mismatch')
    state = payload['model']
    result: dict[str, Any] = dict(
        interpretation='Fixed training-set fit only; not held-out generalization. Fresh AdamW in '
        'all arms isolates scope/loss, not the production Muon versus AdamW choice. '
        'No actor loss, no AWR weighting, no inference cache, no torch.compile.',
        checkpoint_sha256=hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
        arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        selected=[dict(run_hash=s.run_hash, character=s.character, outcome=s.outcome,
                       actions=len(s.targets), audit_error=s.audit_error) for s in samples],
        inspected_masks=dict(Counter(s.mask_reason for s in inspected)), branches=[])
    atomic_json(args.output / 'summary.json', result)
    model = new_model(config, state, args, False)
    if args.pilot:
        # The longest selected trajectory gives a conservative memory/cost probe.
        sample = max(samples, key=lambda s: len(s.targets))
        started = time.monotonic()
        with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.precision == 'bf16'):
            hidden = hidden_row(model, sample)
            objective = loss_value(model.value_head(hidden).float(), target_row(sample, args.device),
                                   'huber')
        forward_seconds = time.monotonic() - started
        torch.autograd.backward(objective)
        synchronize(args.device)
        result['pilot'] = dict(run_hash=sample.run_hash, actions=len(sample.targets),
                               forward_seconds=forward_seconds, total_seconds=time.monotonic()-started,
                               objective=float(objective.detach()),
                               parameters_with_gradient=sum(p.grad is not None for p in model.parameters()))
        atomic_json(args.output / 'summary.json', result)
        print(json.dumps(result['pilot']), flush=True)
        return
    features = []
    started = time.monotonic()
    model.eval()
    with torch.no_grad(), torch.autocast(args.device, dtype=torch.bfloat16,
                                        enabled=args.precision == 'bf16'):
        for index, sample in enumerate(samples):
            features.append(hidden_row(model, sample).detach().cpu())
            print(json.dumps(dict(stage='feature_cache', completed=index+1, total=len(samples))), flush=True)
    result['feature_cache_seconds'] = time.monotonic() - started
    result['feature_cache_bytes'] = sum(x.numel() * x.element_size() for x in features)
    del model
    if args.device == 'mps':
        torch.mps.empty_cache()
    scopes = (True, False) if args.scope == 'all' else (args.scope == 'head',)
    for frozen in scopes:
        for loss in ('huber', 'mse'):
            branch = run_branch(config, state, samples, args, frozen=frozen, loss=loss,
                                features=features if frozen else None)
            result['branches'].append(branch)
            atomic_json(args.output / 'summary.json', result)


if __name__ == '__main__':
    main()
