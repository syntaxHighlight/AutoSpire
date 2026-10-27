"""Bounded production evaluate_games timing; no training or replay reconstruction.

Each invocation uses a fresh output directory and process. Compare trajectory
digests before interpreting throughput changes. Batch timers measure host-call
wall time (including existing readbacks), without adding per-batch GPU fences.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import statistics
import sys
import threading
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from concurrent.futures import ALL_COMPLETED, FIRST_COMPLETED, Future, wait
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

from training.config import parse_args, resolved_config
from training.runtime import apply_mps_environment

if TYPE_CHECKING:
    from game.actions import ActionSpace
    from game.observation import Observation
    from training.evaluation import OnlineSession


def digest(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def file_digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open('rb') as stream:
        while chunk := stream.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def distribution(values: Sequence[float]) -> dict[str, float | int]:
    ordered = sorted(values)
    if not ordered:
        return {'count': 0, 'total': 0.0}
    return dict(count=len(values), total=sum(values), median=statistics.median(values),
                p95=ordered[min(len(ordered) - 1, int(len(ordered) * .95))],
                maximum=ordered[-1])


def union_seconds(intervals: Sequence[tuple[float, float]]) -> float:
    end = total = 0.0
    for start, stop in sorted(intervals):
        total += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return total


class EngineMetrics:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.requests: list[tuple[str, float, float, bool]] = []
        self.launches: list[float] = []
        self.trajectories: dict[str, list[dict[str, Any]]] = {}


class MeasuredEngine:
    def __init__(self, engine: Path, timeout: float, metrics: EngineMetrics) -> None:
        from game.engine import EngineClient

        self.metrics = metrics
        self.key = ''
        self.commands: list[dict[str, Any]] = []
        started = time.perf_counter()
        self.client = EngineClient(engine, timeout=timeout)
        with metrics.lock:
            metrics.launches.append(time.perf_counter() - started)

    def request(self, command: dict[str, Any]) -> dict[str, Any]:
        operation = str(command.get('cmd'))
        started = time.perf_counter()
        success = False
        try:
            response = self.client.request(command)
            success = True
            if operation == 'start_run':
                self.key = f'{command["character"]}:{command["seed"]}'
                with self.metrics.lock:
                    self.metrics.trajectories[self.key] = self.commands
            # Revision is a transport guard, not a policy trajectory choice.
            self.commands.append({key: value for key, value in command.items()
                                  if key != 'revision'})
            return response
        finally:
            stopped = time.perf_counter()
            with self.metrics.lock:
                self.metrics.requests.append((operation, started, stopped, success))

    def close(self) -> None:
        self.client.close()


def main() -> None:
    process_started = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path('configs/train/scene-trace-20m.yaml'))
    parser.add_argument('--checkpoint', type=Path, default=Path(
        '.local/training/scene-trace-20m-v15/checkpoints/trace-epoch-0003.pt'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--games', type=int, default=8)
    parser.add_argument('--characters', nargs='+', default=['IRONCLAD'])
    parser.add_argument('--max-actions', type=int, default=100)
    parser.add_argument('--seed', type=int, default=20261018)
    parser.add_argument('--warmup-batches', type=int, default=16)
    parser.add_argument('--coalesce-ms', type=float, default=0.0,
                        help='bounded extra engine wait after FIRST_COMPLETED, in milliseconds')
    parser.add_argument('--validation-evidence', action='append', default=[],
                        help='record an already completed validation command/result as provenance')
    parser.add_argument('--set', dest='overrides', action='append', default=[])
    args = parser.parse_args()
    if (args.games < 1 or args.games % len(args.characters) or args.warmup_batches < 0
            or not 0 <= args.coalesce_ms <= 100):
        parser.error('games must be positive and divisible by characters; warmup must be >= 0')
    if args.output.exists():
        parser.error('output must be a new directory (never resume timing measurements)')
    overrides = [item for value in args.overrides for item in ('--set', value)]
    config = parse_args(['--config', str(args.config), *overrides])
    if args.coalesce_ms > 0 and config.eval_batch_wait_ms > 0:
        parser.error('experimental coalescing and production batch_wait_ms cannot both be active; '
                     'override production waiting explicitly with --set evaluation.batch_wait_ms=0')
    args.output.mkdir(parents=True)
    environment = apply_mps_environment(config)

    import torch
    from torch._dynamo.utils import compilation_time_metrics, counters

    from policy.scene_trace import SceneTracePolicy
    from training import evaluation
    from training.evaluation import EvaluationConfig, _native_batch, evaluate_games
    from training.model_setup import configure_model_runtime, model_config
    from training.preprocessing.loading import load_dataset, read_manifest
    from training.process_memory import current_process_memory

    if config.device != 'mps' or not torch.backends.mps.is_available():
        raise RuntimeError('this diagnostic requires real MPS execution')
    torch.set_num_threads(config.threads)
    torch.manual_seed(config.seed)
    os.environ['AUTOSPIRE_DOTNET'] = str(Path(config.eval_dotnet).resolve(strict=True))
    setup_started = time.perf_counter()
    inputs = load_dataset(config.dataset)
    catalog = json.loads(Path(config.catalog).read_text())
    vocabulary = inputs.vocabulary.with_catalog(catalog)
    if vocabulary.fingerprint() != inputs.vocabulary.fingerprint():
        raise ValueError('catalog differs from prepared vocabulary')
    state = torch.load(args.checkpoint, weights_only=True, map_location='cpu')
    fingerprint = hashlib.sha256(
        (inputs.fingerprint + vocabulary.fingerprint()).encode()).hexdigest()
    if state['fingerprint'] != fingerprint:
        raise ValueError('checkpoint differs from prepared dataset/catalog binding')
    policy_config = model_config(config, vocabulary)
    # Match production normalization without importing its trainer/runtime hooks.
    def normalized(value: dict[str, Any]) -> dict[str, Any]:
        result = dict(value)
        if result.get('action_heads', 0) in (0, result.get('trace_heads', 8)):
            result.pop('action_heads', None)
        return result

    if normalized(policy_config.to_dict()) != normalized(state['report']['config']):
        raise ValueError('configured model differs from checkpoint')
    model = SceneTracePolicy(policy_config).to(config.device).eval()
    configure_model_runtime(model, config)
    model.load_state_dict(state['model'])
    del state
    torch.mps.synchronize()
    setup_seconds = time.perf_counter() - setup_started
    manifest = read_manifest(config.dataset)
    source_seeds = frozenset(row['seed_hash'] for row in manifest['runs'])
    source_players = frozenset(row['player_group'] for row in manifest['runs']
                               if row.get('player_group') is not None)
    checkpoint_hash = file_digest(args.checkpoint)
    engine_identity = evaluation.evaluation_engine_identity(Path(config.eval_engine))
    benchmark = EvaluationConfig(
        characters=tuple(args.characters), games_per_character=args.games // len(args.characters),
        seed=args.seed, ascension=config.eval_ascension,
        workers=args.workers, batch_size=args.batch_size, batch_wait_ms=config.eval_batch_wait_ms,
        decision_mode=config.eval_decision_mode, precision=config.eval_precision,
        max_actions=args.max_actions, max_seconds=600, engine_timeout=config.eval_request_timeout)
    metrics = EngineMetrics()
    batches: list[dict[str, float | int]] = []
    waits: list[tuple[float, int, int]] = []
    coalescing: list[tuple[float, int]] = []

    def measured_wait[T](fs: Iterable[Future[T]], timeout: float | None = None,
                         return_when: str = FIRST_COMPLETED) -> tuple[set[Future[T]], set[Future[T]]]:
        pending = tuple(fs)
        started = time.perf_counter()
        result = wait(pending, timeout=timeout, return_when=return_when)
        done, not_done = result
        if args.coalesce_ms and done and not_done and return_when == FIRST_COMPLETED:
            coalesce_started = time.perf_counter()
            extra = wait(not_done, timeout=args.coalesce_ms / 1000, return_when=ALL_COMPLETED)
            coalescing.append((time.perf_counter() - coalesce_started, len(extra.done)))
            done, not_done = done | extra.done, extra.not_done
        waits.append((time.perf_counter() - started, len(pending), len(done)))
        return done, not_done

    def batch(sessions: Sequence[OnlineSession], observations: Sequence[Observation],
              spaces: Sequence[ActionSpace], sample: bool) -> Sequence[tuple[str, ...]]:
        started = time.perf_counter()
        compiled_before = len(compilation_time_metrics.get('_compile.compile_inner', []))
        actions = _native_batch(sessions, observations, spaces, sample)
        stopped = time.perf_counter()
        batches.append(dict(size=len(sessions), start=started - evaluation_started,
                            end=stopped - evaluation_started, seconds=stopped - started,
                            compilation_events=(len(compilation_time_metrics.get(
                                '_compile.compile_inner', [])) - compiled_before)))
        if len(batches) % 100 == 0:
            print(json.dumps(dict(batch_calls=len(batches),
                                  decisions=sum(int(row['size']) for row in batches),
                                  seconds=stopped - evaluation_started)), flush=True)
        return actions

    def memory() -> dict[str, int]:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return dict(current_process_memory(),
                    process_peak_rss_bytes=int(peak if sys.platform == 'darwin' else peak * 1024),
                    mps_allocated_bytes=torch.mps.current_allocated_memory(),
                    mps_driver_bytes=torch.mps.driver_allocated_memory())

    before_memory = memory()
    source_paths = sorted({*Path('src').rglob('*.py'), Path(__file__), args.config})
    source_hashes = {str(path): file_digest(path) for path in source_paths}
    evaluation_started = time.perf_counter()
    print(json.dumps(dict(stage='evaluation', config=asdict(benchmark),
                          setup_seconds=setup_seconds)), flush=True)
    with patch.object(evaluation, 'wait', measured_wait):
        report = evaluate_games(
            model, benchmark, engine=Path(config.eval_engine), output_dir=args.output / 'games',
            checkpoint_identity=checkpoint_hash, training_seed_hashes=source_seeds,
            training_player_groups=source_players, engine_identity=engine_identity,
            engine_factory=lambda engine, timeout: MeasuredEngine(engine, timeout, metrics),
            batch_decision=batch)
    torch.mps.synchronize()
    stopped = time.perf_counter()
    elapsed = stopped - evaluation_started
    actions = sum(row.actions for row in report.results)
    warmup = batches[:args.warmup_batches]
    steady = batches[args.warmup_batches:]
    cutoff = float(warmup[-1]['end']) if warmup else 0.0
    request_operations = sorted({row[0] for row in metrics.requests})
    last_compile_batch = max((index for index, row in enumerate(batches)
                              if row['compilation_events']), default=-1)
    without_compile = batches[last_compile_batch + 1:]
    compile_cutoff = float(batches[last_compile_batch]['end']) if last_compile_batch >= 0 else 0.0
    result = dict(
        schema='autospire-evaluation-performance-v1', platform=platform.platform(),
        torch_version=torch.__version__, checkpoint=str(args.checkpoint),
        source_sha256=source_hashes,
        source_changed_during_measurement=[str(path) for path in source_paths
                                           if file_digest(path) != source_hashes[str(path)]],
        validation_evidence=args.validation_evidence,
        torch_logs=os.environ.get('TORCH_LOGS'),
        checkpoint_sha256=checkpoint_hash, engine_identity=engine_identity,
        resolved_config=resolved_config(config), benchmark_config=asdict(benchmark),
        coalesce_ms=args.coalesce_ms,
        mps_environment=environment, complete=report.complete,
        setup_seconds=setup_seconds, evaluation_seconds=elapsed,
        process_seconds=stopped - process_started, complete_actions=actions,
        complete_actions_per_second=actions / elapsed,
        batch_histogram=dict(sorted(Counter(int(row['size']) for row in batches).items())),
        batch_mean=statistics.mean(int(row['size']) for row in batches) if batches else 0,
        inference_host_seconds=distribution([float(row['seconds']) for row in batches]),
        cold_first_batch_seconds=float(batches[0]['seconds']) if batches else None,
        warmup_batches=args.warmup_batches,
        warmup_inference_seconds=distribution([float(row['seconds']) for row in warmup]),
        after_warmup_inference_seconds=distribution([float(row['seconds']) for row in steady]),
        after_warmup_seconds=elapsed - cutoff,
        after_warmup_decisions=sum(int(row['size']) for row in steady),
        after_warmup_decisions_per_second=(sum(int(row['size']) for row in steady)
                                            / (elapsed - cutoff)),
        last_compilation_batch=last_compile_batch,
        after_last_compile_inference_seconds=distribution(
            [float(row['seconds']) for row in without_compile]),
        after_last_compile_decisions=sum(int(row['size']) for row in without_compile),
        after_last_compile_seconds=elapsed - compile_cutoff,
        after_last_compile_decisions_per_second=(sum(int(row['size']) for row in without_compile)
                                                 / (elapsed - compile_cutoff)),
        coordinator_wait_seconds=distribution([row[0] for row in waits]),
        coalesce_wait_seconds=distribution([row[0] for row in coalescing]),
        coalesce_additional_ready=sum(row[1] for row in coalescing),
        wait_ready_histogram=dict(sorted(Counter(row[2] for row in waits).items())),
        engine_launch_seconds=distribution(metrics.launches),
        engine_requests={operation: distribution([end - start for cmd, start, end, _
                                                 in metrics.requests if cmd == operation])
                         for operation in request_operations},
        engine_request_failures=sum(not success for _, _, _, success in metrics.requests),
        engine_busy_union_seconds=union_seconds([(start, end) for _, start, end, _
                                                 in metrics.requests]),
        trajectory_digests={key: dict(commands=len(commands), sha256=digest(commands))
                            for key, commands in sorted(metrics.trajectories.items())},
        trajectory_commands=dict(sorted(metrics.trajectories.items())),
        outcomes=[asdict(row) for row in sorted(report.results, key=lambda row: row.key)],
        memory_before=before_memory, memory_after=memory(),
        compile_seconds={name: distribution(values)
                         for name, values in compilation_time_metrics.items()},
        dynamo_counters={group: dict(values) for group, values in counters.items()},
        measurement_notes=[
            'Batch host-call timing preserves normal engine/GPU overlap; no per-batch fence.',
            'Cold first batch includes cache loading/compilation; existing disk caches retained.',
            'Warmup cutoff is descriptive, not proof that all dynamic shapes have compiled.',
            'Engine request totals overlap across workers; union measures elapsed occupied time.',
            'Complete actions are accepted policy decisions when request failures are zero.',
            'Main-process memory is sampled only before/after; RSS peak excludes engine children.',
            'Different trajectory digests invalidate direct same-work throughput comparisons.',
        ], batches=batches)
    (args.output / 'performance.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in (
        'evaluation_seconds', 'complete_actions', 'complete_actions_per_second',
        'batch_histogram', 'inference_host_seconds', 'coordinator_wait_seconds',
        'engine_request_failures', 'cold_first_batch_seconds')}, indent=2), flush=True)
    print(args.output / 'performance.json', flush=True)
    if not report.complete or any(row.outcome == 'engine_error' for row in report.results):
        raise RuntimeError('incomplete benchmark or engine errors; do not interpret as speedup')


if __name__ == '__main__':
    main()
