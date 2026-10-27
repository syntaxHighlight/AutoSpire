"""Compare shared and independent V/Q heads on identical frozen training features."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any

# This import establishes the same MPS environment as the preceding experiment.
from scripts.diagnostics import value_fit as fitting

_RUNTIME = fitting._RUNTIME

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import Tensor, nn  # noqa: E402

from policy.scene_trace import SceneTraceConfig  # noqa: E402
from policy.value import ValueHead  # noqa: E402
from scripts.diagnostics.value_fit import (  # noqa: E402
    atomic_json,
    hidden_row,
    loss_value,
    new_model,
    summary,
    synchronize,
    target_row,
)
from scripts.diagnostics.value_learning import Sample, build_sample  # noqa: E402
from training.preprocessing.loading import _read, _vocabulary  # noqa: E402


def predict(heads: nn.ModuleList, hidden: Tensor) -> Tensor:
    if len(heads) == 1:
        result: Tensor = heads[0](hidden).float()
        return result
    # Scene and complete-action positions are alternating pairs with one MC target.
    return torch.stack((heads[0](hidden[::2]).float(), heads[1](hidden[1::2]).float()),
                       dim=1).flatten()


def objective(heads: nn.ModuleList, hidden: Tensor, targets: Tensor, loss: str) -> Tensor:
    if len(heads) == 1:
        return loss_value(predict(heads, hidden), targets, loss)
    return .5 * (loss_value(heads[0](hidden[::2]).float(), targets[::2], loss)
                 + loss_value(heads[1](hidden[1::2]).float(), targets[1::2], loss))


def heads_from(initial: ValueHead, split: bool) -> nn.ModuleList:
    return nn.ModuleList([copy.deepcopy(initial) for _ in range(2 if split else 1)])


def smoke() -> dict[str, bool]:
    torch.manual_seed(741)
    initial = ValueHead(8, 16)
    hidden = torch.randn(12, 16)
    targets = torch.randn(6).repeat_interleave(2)
    shared, separate = heads_from(initial, False), heads_from(initial, True)
    torch.testing.assert_close(predict(shared, hidden), predict(separate, hidden))
    for loss in ('huber', 'mse'):
        torch.testing.assert_close(objective(shared, hidden, targets, loss),
                                   objective(separate, hidden, targets, loss))
    v_loss = loss_value(separate[0](hidden[::2]).float(), targets[::2], 'huber')
    q_parameters = tuple(separate[1].parameters())
    assert all(gradient is None for gradient in torch.autograd.grad(
        v_loss, q_parameters, allow_unused=True))
    q_loss = loss_value(separate[1](hidden[1::2]).float(), targets[1::2], 'huber')
    assert all(gradient is None for gradient in torch.autograd.grad(
        q_loss, tuple(separate[0].parameters()), allow_unused=True))
    assert not ({id(p) for p in separate[0].parameters()}
                & {id(p) for p in separate[1].parameters()})
    return dict(initial_predictions_equal=True, objective_reduction_equal=True,
                no_cross_head_gradients=True, independent_parameters=True)


def tensor_digest(rows: list[Tensor]) -> str:
    digest = hashlib.sha256()
    for row in rows:
        digest.update(str((tuple(row.shape), row.dtype)).encode())
        digest.update(row.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def evaluate(heads: nn.ModuleList, features: list[Tensor], samples: list[Sample],
             args: argparse.Namespace) -> dict[str, object]:
    heads.eval()
    with torch.no_grad(), torch.autocast(args.device, dtype=torch.bfloat16,
                                        enabled=args.precision == 'bf16'):
        predictions = [predict(heads, hidden).cpu().numpy().astype(np.float64)
                       for hidden in features]
    heads.train()
    return summary(samples, predictions)


def gradient_alignment(heads: nn.ModuleList, features: list[Tensor], targets: list[Tensor],
                       args: argparse.Namespace, loss: str) -> dict[str, float]:
    parameters = tuple(heads[0].parameters())
    vectors = []
    for parity in (0, 1):
        total = [torch.zeros_like(parameter, dtype=torch.float32) for parameter in parameters]
        for hidden, target in zip(features, targets, strict=True):
            with torch.autocast(args.device, dtype=torch.bfloat16,
                                enabled=args.precision == 'bf16'):
                prediction = heads[0](hidden[parity::2]).float()
                value = loss_value(prediction, target[parity::2], loss) / len(features)
            gradients = torch.autograd.grad(value, parameters)
            for accumulated, gradient in zip(total, gradients, strict=True):
                accumulated.add_(gradient.float())
        vectors.append(torch.cat([gradient.flatten() for gradient in total]))
    v_norm, q_norm = (float(vector.norm()) for vector in vectors)
    cosine = float(torch.dot(vectors[0], vectors[1])) / max(v_norm * q_norm, 1e-30)
    return dict(v_norm=v_norm, q_norm=q_norm, cosine=cosine)


def run_branch(initial: ValueHead, features: list[Tensor], targets: list[Tensor],
               samples: list[Sample], args: argparse.Namespace, *, split: bool,
               loss: str) -> dict[str, Any]:
    name = ('split' if split else 'shared') + '-' + loss
    torch.manual_seed(args.seed)
    heads = heads_from(initial, split).to(args.device)
    parameters = list(heads.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=.01)
    result: dict[str, Any] = dict(name=name, parameters=sum(p.numel() for p in parameters),
                                 initial=evaluate(heads, features, samples, args), passes=[])
    if not split:
        result['initial_gradient_alignment'] = gradient_alignment(heads, features, targets, args, loss)
    started = time.monotonic()
    for pass_index in range(1, args.passes + 1):
        norms = []
        losses = []
        for offset in range(0, len(samples), args.accumulate):
            end = min(offset + args.accumulate, len(samples))
            optimizer.zero_grad(set_to_none=True)
            for index in range(offset, end):
                with torch.autocast(args.device, dtype=torch.bfloat16,
                                    enabled=args.precision == 'bf16'):
                    value = objective(heads, features[index], targets[index], loss)
                if not torch.isfinite(value):
                    raise RuntimeError(f'{name}: nonfinite objective')
                losses.append(float(value.detach()))
                torch.autograd.backward(value / (end - offset))
            # Joint clipping includes both independent heads, as in the shared baseline.
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            norms.append(float(norm))
            optimizer.step()
        if pass_index in {1, 3, 20, 100, 200, 500, args.passes}:
            synchronize(args.device)
            row = dict(pass_index=pass_index, online_objective=float(np.mean(losses)),
                       grad_norm_mean=float(np.mean(norms)), grad_norm_max=max(norms),
                       clipped_fraction=sum(norm > 1 for norm in norms) / len(norms),
                       evaluation=evaluate(heads, features, samples, args),
                       elapsed_seconds=time.monotonic() - started)
            if not split and pass_index in (20, args.passes):
                row['gradient_alignment'] = gradient_alignment(heads, features, targets, args, loss)
            result['passes'].append(row)
            atomic_json(args.output / (name + '.json'), result)
            print(json.dumps(dict(branch=name, **row)), flush=True)
    result['final'] = result['passes'][-1]['evaluation']
    result['seconds'] = time.monotonic() - started
    result['updates'] = args.passes * ((len(samples) + args.accumulate - 1) // args.accumulate)
    atomic_json(args.output / (name + '.json'), result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('.local/data/replay-traces-all'))
    parser.add_argument('--checkpoint', type=Path, default=Path(
        '.local/training/scene-trace-20m-v15/checkpoints/trace-epoch-0004.pt'))
    parser.add_argument('--catalog', type=Path, default=Path('data/catalog-24724944.json'))
    parser.add_argument('--reference', type=Path, default=Path(
        '.local/diagnostics/value-fit-20261026/main/summary.json'))
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', choices=('cpu', 'mps'), default='mps')
    parser.add_argument('--precision', choices=('fp32', 'bf16'), default='bf16')
    parser.add_argument('--samples', type=int, default=32)
    parser.add_argument('--candidates', type=int, default=100)
    parser.add_argument('--max-steps', type=int, default=1200)
    parser.add_argument('--seed', type=int, default=20261026)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--passes', type=int, default=500)
    parser.add_argument('--accumulate', type=int, default=4)
    parser.add_argument('--smoke-only', action='store_true')
    args = parser.parse_args()
    checks = smoke()
    if args.smoke_only:
        print(json.dumps(checks))
        return
    if args.output is None or args.output.exists():
        parser.error('--output must name a new directory')
    if min(args.samples, args.candidates, args.max_steps, args.threads, args.passes,
           args.accumulate) < 1 or args.lr <= 0:
        parser.error('sample, optimizer and update bounds must be positive')
    args.output.mkdir(parents=True)
    torch.set_num_threads(args.threads)
    args.selection = 'stratified'
    meta, items = _read(args.dataset)
    vocabulary = _vocabulary(meta['vocabulary']).with_catalog(json.loads(args.catalog.read_text()))
    _, samples = build_sample(args, vocabulary, items)
    if len(samples) != args.samples:
        raise ValueError('sample count mismatch')
    selected = [dict(run_hash=s.run_hash, character=s.character, outcome=s.outcome,
                     actions=len(s.targets), audit_error=s.audit_error) for s in samples]
    reference = json.loads(args.reference.read_text())
    if selected != reference['selected']:
        raise ValueError('sample identities/order/targets differ from the preceding experiment')
    checkpoint_sha = hashlib.sha256(args.checkpoint.read_bytes()).hexdigest()
    if checkpoint_sha != reference['checkpoint_sha256']:
        raise ValueError('checkpoint differs from the preceding experiment')
    payload = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config_data = dict(payload['report']['config'])
    config_data['vocabulary'] = vocabulary
    config = SceneTraceConfig(**config_data)
    if payload['signature']['vocabulary'] != vocabulary.fingerprint():
        raise ValueError('checkpoint vocabulary mismatch')
    torch.manual_seed(args.seed)
    model = new_model(config, payload['model'], args, True)
    model.requires_grad_(False)
    model.eval()
    assert not any(parameter.requires_grad for parameter in model.parameters())
    initial = copy.deepcopy(model.value_head).cpu().requires_grad_(True)
    features = []
    started = time.monotonic()
    with torch.no_grad(), torch.autocast(args.device, dtype=torch.bfloat16,
                                        enabled=args.precision == 'bf16'):
        for index, sample in enumerate(samples):
            features.append(hidden_row(model, sample).detach().cpu())
            print(json.dumps(dict(stage='feature_cache', completed=index + 1,
                                  total=len(samples))), flush=True)
    feature_sha = tensor_digest(features)
    result: dict[str, Any] = dict(
        interpretation='Fixed training-subset fit with frozen epoch4 features; not a held-out '
        'or game-quality estimate. Split doubles head parameters. Same initial head weights, '
        'data/order, .5*(V-loss+Q-loss), AdamW and joint global clipping in all arms.',
        arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        checkpoint_sha256=checkpoint_sha, selected=selected, checks=checks,
        feature_cache_seconds=time.monotonic() - started, feature_sha256=feature_sha,
        feature_bytes=sum(x.numel() * x.element_size() for x in features), branches=[])
    del model, payload
    if args.device == 'mps':
        torch.mps.empty_cache()
    features = [row.to(args.device) for row in features]
    targets = [target_row(sample, args.device) for sample in samples]
    initial_state_sha = tensor_digest(list(initial.state_dict().values()))
    result['initial_head_sha256'] = initial_state_sha
    for loss in ('huber', 'mse'):
        for split in (False, True):
            branch = run_branch(initial, features, targets, samples, args, split=split, loss=loss)
            result['branches'].append(branch)
            atomic_json(args.output / 'summary.json', result)
    assert initial_state_sha == tensor_digest(list(initial.state_dict().values()))
    assert feature_sha == tensor_digest(features)
    result['checks'].update(initial_head_unchanged=True, cached_features_unchanged=True,
                            backbone_frozen=True, selection_matches_reference=True)
    atomic_json(args.output / 'summary.json', result)


if __name__ == '__main__':
    main()
