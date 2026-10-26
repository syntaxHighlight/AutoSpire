"""Bounded, deterministic training-distribution V/Q and return-mask diagnostics.

Writes a JSON report and bounded scalar-only NPZ predictions beside it.
It never trains, decodes actions, or changes inputs.
The source sample is deliberately bounded and is not a held-out generalization estimate.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from encoding.arrays import ArraySceneInput
from encoding.tensors import Vocabulary
from game.observation import Observation
from policy.contracts import schema_fingerprint
from policy.returns import BOSS_REWARD, FLOOR_REWARD, VICTORY_REWARD, _progress, trajectory_returns
from policy.scene_trace import ArrayTraceStep, PolicyStep, SceneTraceConfig, SceneTracePolicy
from policy.value import ValueHead, terminal_result
from policy.value_buckets import ValueBucket
from training.data.cache import read_trajectory
from training.preprocessing import store
from training.preprocessing.loading import _read, _vocabulary


@dataclass(frozen=True)
class Sample:
    run_hash: str
    character: str
    source_win: object
    steps: tuple[PolicyStep, ...]
    returns: tuple[float, ...] | None
    outcome: float | None
    mask_reason: str
    audit_error: float | None
    acts: tuple[int, ...]
    floors: tuple[int, ...]

    @property
    def targets(self) -> tuple[float, ...]:
        if self.returns is None:
            raise ValueError('masked sample has no return targets')
        return self.returns


def observation(step: PolicyStep) -> Observation | ArraySceneInput:
    return step.array_scene if isinstance(step, ArrayTraceStep) else step.observation


def inspect_sample(run_hash: str, character: str, source_win: object,
                   steps: tuple[PolicyStep, ...], vocabulary: Vocabulary) -> Sample:
    """Independently sum observed transition rewards; reuse only public progress parsing."""
    result = trajectory_returns(steps, vocabulary)
    outcome = terminal_result(observation(steps[-1]), vocabulary)
    progress = [_progress(observation(step), vocabulary) for step in steps]
    reason = 'valid'
    error = None
    if not steps[-1].space.terminal:
        reason = 'no_terminal_step'
    elif outcome is None:
        reason = 'no_terminal_evidence'
    elif any(row is None for row in progress):
        reason = 'missing_progress'
    else:
        rows = [row for row in progress if row is not None]
        if any(right.act < left.act or right.act > left.act + 1 or (
                right.act == left.act and right.floor < left.floor)
                for left, right in zip(rows, rows[1:])):
            reason = 'nonmonotonic_progress'
        else:
            # Compute transition increments first, then a suffix sum. This differs
            # from production's final cumulative score minus current score.
            floors: dict[int, int] = {}
            defeated: set[tuple[int, int]] = set()
            pending: tuple[int, int] | None = None
            increments = []
            for index, row in enumerate(rows):
                floor_increment = max(0, row.floor - floors.get(row.act, 0))
                floors[row.act] = max(row.floor, floors.get(row.act, 0))
                boss_increment = 0
                victory = index == len(rows) - 1 and outcome == 1
                location = row.act, row.floor
                if pending is not None and (victory or (
                        row.phase != 'game_over' and (
                            location != pending or row.phase == 'reward_screen'))):
                    boss_increment = int(pending not in defeated)
                    defeated.add(pending)
                    pending = None
                if row.room == 'Boss' and row.phase == 'combat_play':
                    pending = location
                increments.append(FLOOR_REWARD * floor_increment + BOSS_REWARD * boss_increment)
            independent = np.cumsum(np.asarray(increments[::-1], dtype=np.float64))[::-1]
            expected = independent[1:] + VICTORY_REWARD * outcome
            if result is None or len(result) != len(steps) - 1:
                raise AssertionError(f'{run_hash}: valid trajectory unexpectedly masked')
            error = float(np.max(np.abs(np.asarray(result) - expected)))
            if error > 1e-6:
                raise AssertionError(f'{run_hash}: transition return mismatch {error}')
    if (result is not None) != (reason == 'valid'):
        raise AssertionError(f'{run_hash}: mask mismatch {reason}')
    if result is not None:
        if len(result) != sum(not step.space.terminal for step in steps):
            raise AssertionError(f'{run_hash}: return/action count mismatch')
        if any(not math.isfinite(value) or value < -1e-6 for value in result):
            raise AssertionError(f'{run_hash}: invalid target')
        if trajectory_returns(steps[:-1], vocabulary) is not None:
            raise AssertionError(f'{run_hash}: removing terminal did not mask unknown suffix')
        if any(right > left + 1e-6 for left, right in zip(result, result[1:])):
            raise AssertionError(f'{run_hash}: remaining return increases')
    return Sample(run_hash, character, source_win, steps, result, outcome, reason, error,
                  tuple(row.act if row is not None else -1 for row in progress),
                  tuple(row.floor if row is not None else -1 for row in progress))


def distribution(values: NDArray[np.float64]) -> dict[str, object]:
    if not values.size:
        return dict(count=0)
    return dict(count=int(values.size), mean=float(values.mean()), std=float(values.std()),
                minimum=float(values.min()), maximum=float(values.max()),
                quantiles=dict(zip(('p01', 'p10', 'p25', 'p50', 'p75', 'p90', 'p99'),
                                   np.quantile(values, [.01, .1, .25, .5, .75, .9, .99]).tolist(),
                                   strict=True)))


def metrics(predicted: NDArray[np.float64], targets: NDArray[np.float64],
            baseline: float, weights: NDArray[np.float64]) -> dict[str, object]:
    error = predicted - targets
    variance = float(np.var(targets))
    baseline_error = baseline - targets
    mse = float(np.mean(error**2))
    huber = np.where(np.abs(error) <= 1, .5 * error**2, np.abs(error) - .5)
    trajectory_baseline = float(np.average(targets, weights=weights))
    weighted_variance = float(np.average((targets - trajectory_baseline)**2, weights=weights))
    weighted_bias = float(np.average(error, weights=weights))
    weighted_error_variance = float(np.average((error - weighted_bias)**2, weights=weights))
    trajectory_baseline_error = trajectory_baseline - targets
    baseline_huber = np.where(np.abs(baseline_error) <= 1, .5 * baseline_error**2,
                              np.abs(baseline_error) - .5)
    return dict(positions=int(targets.size), target=distribution(targets),
                predicted=distribution(predicted), bias=float(error.mean()),
                mae=float(np.mean(np.abs(error))), mse=mse,
                huber=float(np.mean(huber)), baseline_huber=float(np.mean(baseline_huber)),
                trajectory_equal_huber=float(np.average(huber, weights=weights)),
                trajectory_equal_baseline_huber=float(np.average(baseline_huber, weights=weights)),
                explained_variance=None if variance == 0 else 1 - float(np.var(error)) / variance,
                r2_vs_sample_mean=None if variance == 0 else 1 - mse / variance,
                baseline_mean=baseline, baseline_mae=float(np.mean(np.abs(baseline_error))),
                baseline_mse=float(np.mean(baseline_error**2)),
                trajectory_equal_bias=weighted_bias,
                trajectory_equal_explained_variance=None if weighted_variance == 0 else
                1 - weighted_error_variance / weighted_variance,
                trajectory_equal_r2=None if weighted_variance == 0 else
                1 - float(np.average(error**2, weights=weights)) / weighted_variance,
                trajectory_equal_mae=float(np.average(np.abs(error), weights=weights)),
                trajectory_equal_mse=float(np.average(error**2, weights=weights)),
                trajectory_equal_optimal_mean=trajectory_baseline,
                trajectory_equal_optimal_mean_mae=float(np.average(
                    np.abs(trajectory_baseline_error), weights=weights)),
                trajectory_equal_optimal_mean_mse=float(np.average(
                    trajectory_baseline_error**2, weights=weights)),
                trajectory_equal_optimal_mean_huber=float(np.average(np.where(
                    np.abs(trajectory_baseline_error) <= 1, .5 * trajectory_baseline_error**2,
                    np.abs(trajectory_baseline_error) - .5), weights=weights)),
                predicted_negative_fraction=float(np.mean(predicted < 0)),
                predicted_target_correlation=None if variance == 0 or np.var(predicted) == 0 else
                float(np.corrcoef(predicted, targets)[0, 1]))


def bucket_probe() -> dict[str, object]:
    """Catch V/Q duplication, terminal exclusion and capacity-padding loss leakage."""
    torch.manual_seed(42)
    head = ValueHead(4)
    hidden = torch.randn(3, 10, 4)
    bucket = ValueBucket.evaluate(head, hidden, [0, 2], [(1.0, .5, 0.0), (.4, .2)])
    rows, targets = bucket.public_rows()
    assert targets[0].tolist() == [1.0, 1.0, .5, .5, 0.0, 0.0]
    assert torch.allclose(targets[1], torch.tensor([.4, .4, .2, .2]))
    assert bucket.valid.sum().item() == 10
    expected = torch.stack([torch.nn.functional.huber_loss(row, target)
                            for row, target in zip(rows, targets, strict=True)]).sum()
    assert torch.allclose(bucket.loss_sum(), expected)
    return dict(valid_positions=10, padded_shape=list(bucket.valid.shape),
                target_pairing=True, padding_excluded=True,
                trajectory_mean_loss_error=float((bucket.loss_sum() - expected).detach()))


def build_sample(args: argparse.Namespace, vocabulary: Vocabulary,
                 items: list[dict[str, Any]]) -> tuple[list[Sample], list[Sample]]:
    candidates = [item for item in items if item['state'] == 'succeeded' and
                  2 <= item['entry']['steps'] <= args.max_steps]
    candidates.sort(key=lambda item: hashlib.sha256(
        f'{args.seed}:{item["run_hash"]}'.encode()).hexdigest())
    counts: Counter[str] = Counter()
    inspected = []
    per_character = max(1, args.candidates // 5)
    for item in candidates:
        character = item['row']['character']
        if counts[character] >= per_character:
            continue
        steps = read_trajectory(args.dataset, store.entry_from_item(item))
        inspected.append(inspect_sample(item['run_hash'], character,
                                        item['row'].get('source', {}).get('win'),
                                        steps, vocabulary))
        counts[character] += 1
        if len(inspected) >= args.candidates:
            break
    if args.selection == 'eligible':
        return inspected, [sample for sample in inspected if sample.returns is not None][:args.samples]
    groups: dict[tuple[str, float], list[Sample]] = defaultdict(list)
    for sample in inspected:
        if sample.returns is not None and sample.outcome is not None:
            groups[sample.character, sample.outcome].append(sample)
    selected: list[Sample] = []
    while len(selected) < args.samples and any(groups.values()):
        for key in sorted(groups):
            if groups[key] and len(selected) < args.samples:
                selected.append(groups[key].pop(0))
    return inspected, selected


def leave_trajectory_out_baseline(
    targets: NDArray[np.float64], weights: NDArray[np.float64],
    labels: list[str], trajectories: NDArray[np.int64],
) -> NDArray[np.float64]:
    """Fit weighted group means on other sampled trajectories, with global fallback."""
    predicted = np.empty_like(targets)
    categories = np.asarray(labels)
    total_sum, total_weight = float(np.dot(targets, weights)), float(weights.sum())
    for trajectory in np.unique(trajectories):
        current = trajectories == trajectory
        other_sum = total_sum - float(np.dot(targets[current], weights[current]))
        other_weight = total_weight - float(weights[current].sum())
        if other_weight <= 0:
            raise ValueError('LOO baselines require at least two selected trajectories')
        for category in np.unique(categories[current]):
            group = categories == category
            train = group & ~current
            weight = float(weights[train].sum())
            predicted[group & current] = (float(np.dot(targets[train], weights[train])) / weight
                                          if weight else other_sum / other_weight)
    return predicted


def summarize_predictions(samples: list[Sample], predictions: list[NDArray[np.float64]]) -> dict[str, object]:
    targets = np.concatenate([np.repeat(sample.targets, 2) for sample in samples])
    predicted = np.concatenate(predictions)
    baseline = float(targets.mean())
    weights = np.concatenate([np.full(len(row), 1 / len(row)) for row in predictions])
    labels: dict[str, list[str]] = defaultdict(list)
    trajectory = []
    remaining_counts: list[int] = []
    trajectory_ids = np.concatenate([np.full(len(row), index, dtype=np.int64)
                                     for index, row in enumerate(predictions)])
    for sample, row in zip(samples, predictions, strict=True):
        for step_index in range(len(row) // 2):
            labels['character'].extend([sample.character] * 2)
            labels['outcome'].extend(['victory' if sample.outcome == 1 else 'defeat'] * 2)
            labels['act'].extend([str(sample.acts[step_index])] * 2)
            labels['floor'].extend([f'{sample.floors[step_index] // 5 * 5:02d}-'
                                    f'{sample.floors[step_index] // 5 * 5 + 4:02d}'] * 2)
            labels['position'].extend(['V', 'Q'])
            remaining = len(row) // 2 - step_index
            remaining_counts.extend([remaining] * 2)
            fraction_bin = min(4, int((remaining - 1) / (len(row) // 2) * 5))
            labels['outcome_remaining_fraction'].extend([
                f'{sample.outcome:g}:{fraction_bin * 20:02d}-{fraction_bin * 20 + 20:02d}%'
            ] * 2)
        trajectory.append(dict(run_hash=sample.run_hash, character=sample.character,
                               outcome=sample.outcome,
                               **metrics(row, np.repeat(sample.targets, 2), baseline,
                                         np.ones(len(row)))))
    def subgroup_metrics(mask: NDArray[np.bool_]) -> dict[str, object]:
        ids = trajectory_ids[mask]
        _, inverse, counts = np.unique(ids, return_inverse=True, return_counts=True)
        subgroup_weights = 1.0 / counts[inverse]
        return metrics(predicted[mask], targets[mask], baseline, subgroup_weights)

    groups: dict[str, dict[str, object]] = {}
    for name, values in labels.items():
        array = np.asarray(values)
        groups[name] = {value: subgroup_metrics(array == value) for value in sorted(set(values))}
    terminal_groups: dict[str, object] = {}
    remaining_array = np.asarray(remaining_counts)
    outcomes = np.asarray(labels['outcome'])
    positions = np.asarray(labels['position'])
    for outcome in sorted(set(labels['outcome'])):
        for window in (1, 5, 20):
            for position in ('V', 'Q'):
                mask = (outcomes == outcome) & (remaining_array <= window) & (positions == position)
                terminal_groups[f'{outcome}_last_{window}_{position}'] = subgroup_metrics(mask)
    groups['terminal_windows'] = terminal_groups
    baseline_labels = {name: values for name, values in labels.items()
                       if name in ('character', 'act', 'floor', 'position')}
    baseline_labels['character_act_floor'] = [
        f'{character}:{act}:{floor}' for character, act, floor in zip(
            labels['character'], labels['act'], labels['floor'], strict=True)]
    baseline_labels['constant'] = ['all'] * len(targets)
    baselines = {name: metrics(leave_trajectory_out_baseline(
        targets, weights, values, trajectory_ids), targets, baseline, weights)
        for name, values in baseline_labels.items()} if len(samples) >= 2 else {}
    delta = np.concatenate([row[1::2] - row[::2] for row in predictions])
    return dict(all=metrics(predicted, targets, baseline, weights), by=groups,
                trajectory_equal_target_mean=float(np.mean([np.mean(sample.targets)
                                                             for sample in samples])),
                q_minus_v=distribution(delta), trajectories=trajectory,
                leave_trajectory_out_baselines=baselines,
                baseline_note='Group means fit to other sampled trajectories with equal trajectory '
                              'weights and global-other-trajectory fallback. These are diagnostics '
                              'on training inputs, not independently held-out model validation.')



def checkpoint_metadata(state: dict[str, Any]) -> dict[str, object]:
    """Match trainer evaluation semantics before and after epoch finalization."""
    epoch = state['epoch'] + int(state['phase'] != 'training' or state['position'] > 0)
    finalized = state['phase'] == 'training' and state['position'] == 0
    epochs = state['report'].get('epochs', [])
    if finalized and epochs:
        loss = epochs[-1]['value_loss']
        count = epochs[-1]['value_count']
        scope = 'finalized_epoch'
    else:
        count = state['value_count']
        loss = state['value_total'] / count if count else None
        scope = 'current_epoch_accumulator'
    return dict(epoch=epoch, completed_epochs=state['epoch'], phase=state['phase'],
                position=state['position'], round=state.get('evaluation_round'),
                global_updates=state['global_updates'], source_fingerprint=state['fingerprint'],
                training_value_loss=loss, training_value_count=count, training_loss_scope=scope)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=Path('.local/data/replay-traces-all'))
    parser.add_argument('--catalog', type=Path, default=Path('data/catalog-24724944.json'))
    parser.add_argument('--checkpoint', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'mps'), default='cpu')
    parser.add_argument('--precision', choices=('fp32', 'bf16'), default='fp32')
    parser.add_argument('--metadata-only', action='store_true')
    parser.add_argument('--selection', choices=('stratified', 'eligible'), default='stratified')
    parser.add_argument('--samples', type=int, default=20)
    parser.add_argument('--candidates', type=int, default=100)
    parser.add_argument('--max-steps', type=int, default=1200)
    parser.add_argument('--seed', type=int, default=20261026)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if min(args.samples, args.candidates, args.max_steps, args.threads) < 1:
        parser.error('sample bounds and threads must be positive')
    started = time.monotonic()
    torch.set_num_threads(args.threads)
    meta, items = _read(args.dataset)
    vocabulary = _vocabulary(meta['vocabulary'])
    dataset_fingerprint = hashlib.sha256(store.encode(dict(
        identity=meta['identity'],
        entries=[store.entry_from_item(item).to_dict() for item in items
                 if item['state'] == 'succeeded'],
        vocabulary=meta['vocabulary'])).encode()).hexdigest()
    vocabulary = vocabulary.with_catalog(json.loads(args.catalog.read_text()))
    if vocabulary.fingerprint() != meta['vocabulary_fingerprint']:
        raise ValueError('catalog vocabulary differs from prepared inputs')
    # Match cli.train's catalog binding even when catalog leaves vocabulary unchanged.
    checkpoint_fingerprint = hashlib.sha256(
        (dataset_fingerprint + vocabulary.fingerprint()).encode()).hexdigest()
    inspected, selected = build_sample(args, vocabulary, items)
    if not selected:
        raise ValueError('no completed return-supervised trajectories in bounded sample')
    result: dict[str, Any] = dict(
        format='autospire-value-diagnostic-v1', arguments={key: str(value) if isinstance(value, Path)
            else [str(path) for path in value] if key == 'checkpoint' else value
            for key, value in vars(args).items()},
        interpretation='Training-distribution fit only: all admitted trajectories were training data. '
                       'Character/outcome stratification is diagnostic, not representative of training frequencies. '
                       'No held-out generalization or autonomous-policy calibration claim.',
        source=dict(dataset_fingerprint=dataset_fingerprint,
                    checkpoint_fingerprint=checkpoint_fingerprint,
                    index_fingerprint=meta['index_fingerprint'],
                    vocabulary_fingerprint=vocabulary.fingerprint(),
                    states=dict(Counter(item['state'] for item in items)),
                    step_filter_counts=dict(
                        eligible=sum(item['state'] == 'succeeded' and
                                     2 <= item['entry']['steps'] <= args.max_steps for item in items),
                        fewer_than_two=sum(item['state'] == 'succeeded' and
                                           item['entry']['steps'] < 2 for item in items),
                        above_maximum=sum(item['state'] == 'succeeded' and
                                          item['entry']['steps'] > args.max_steps for item in items))),
        sampling=dict(method='SHA256(seed:run_hash), bounded per-character candidate pool; ' +
                             ('all eligible in hash order' if args.selection == 'eligible' else
                              'round-robin by actual character and retained terminal outcome'),
                      step_bounds=[2, args.max_steps], candidates=len(inspected),
                      inspected_masks=dict(Counter(sample.mask_reason for sample in inspected)),
                      selected=len(selected), selected_run_hashes=[sample.run_hash for sample in selected],
                      actions=sum(len(sample.returns or ()) for sample in selected),
                      source_win_without_terminal=sum(sample.source_win == 1 and sample.outcome is None
                                                       for sample in inspected),
                      candidates_by_character=dict(Counter(sample.character for sample in inspected))),
        audit=dict(bucket=bucket_probe(),
                   return_max_absolute_error=max(sample.audit_error or 0 for sample in inspected),
                   note='Independent transition/suffix accumulation reuses production progress parser; '
                        'it does not independently validate original engine observations.',
                   samples=[dict(run_hash=sample.run_hash, character=sample.character,
                                 steps=len(sample.steps), mask_reason=sample.mask_reason,
                                 actual_outcome=sample.outcome, source_win=sample.source_win,
                                 selected=sample in selected) for sample in inspected]),
        targets=dict(
            positions=distribution(np.concatenate([np.repeat(sample.targets, 2)
                                                   for sample in selected])),
            trajectory_equal_mean=float(np.mean([np.mean(sample.targets) for sample in selected]))),
        checkpoints=[])
    for path in args.checkpoint:
        checkpoint_start = time.monotonic()
        state = torch.load(path, map_location='cpu', weights_only=True)
        if (state['fingerprint'] != checkpoint_fingerprint or
                state['version'] != 'scene-trace-training-v9' or
                state['signature']['model_architecture'] != 'scene-trace-v15' or
                state['signature']['schema'] != schema_fingerprint()):
            raise ValueError('incompatible checkpoint or changed dataset/schema binding')
        if state['signature']['vocabulary'] != vocabulary.fingerprint():
            raise ValueError('checkpoint/dataset vocabulary mismatch')
        config_data = dict(state['report']['config'])
        config_data['vocabulary'] = vocabulary
        config = SceneTraceConfig(**config_data)
        with path.open('rb') as checkpoint_file:
            checkpoint_sha256 = hashlib.file_digest(checkpoint_file, 'sha256').hexdigest()
        report: dict[str, Any] = dict(path=str(path), sha256=checkpoint_sha256,
                                      **checkpoint_metadata(state))
        if not args.metadata_only:
            model = SceneTracePolicy(config).to(args.device)
            model.load_state_dict(state['model'])
            model.eval()
            predictions = []
            del state
            with torch.inference_mode(), torch.autocast(device_type=args.device, dtype=torch.bfloat16,
                                                        enabled=args.precision == 'bf16'):
                for index, sample in enumerate(selected):
                    memory = model.encode([sample.steps])
                    row = model.predict_values(memory)[0].values.float().cpu().numpy().astype(np.float64)
                    if len(row) != 2 * len(sample.returns or ()) or not np.isfinite(row).all():
                        raise AssertionError(f'{sample.run_hash}: invalid predictions')
                    predictions.append(row)
                    if (index + 1) % 10 == 0 or index + 1 == len(selected):
                        print(json.dumps(dict(checkpoint=path.name, completed=index + 1,
                                              total=len(selected),
                                              seconds=time.monotonic() - checkpoint_start)), flush=True)
            report.update(summarize_predictions(selected, predictions))
            scalar_path = args.output.with_name(
                f'{args.output.stem}-epoch{report["epoch"]}-scalars.npz')
            scalar_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(scalar_path, *predictions, allow_pickle=False)
            report['scalar_predictions'] = str(scalar_path)
            report['scalar_prediction_bytes'] = scalar_path.stat().st_size
            del model
            if args.device == 'mps':
                torch.mps.empty_cache()
        report['seconds'] = time.monotonic() - checkpoint_start
        result['checkpoints'].append(report)
        result['seconds'] = time.monotonic() - started
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(output=str(args.output), seconds=time.monotonic() - started,
                          selected=len(selected), masks=result['sampling']['inspected_masks'])), flush=True)


if __name__ == '__main__':
    main()
