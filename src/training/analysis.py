"""Exact parameter accounting and an opt-in full-trajectory resource probe."""

import argparse
import time
from typing import Any

import torch

from monitoring.terminal import TrainingUI
from monitoring.tracking import atomic_json
from policy.scene_trace import SceneTracePolicy
from training.batching import trajectory_length
from training.data.cache import CachedTrajectories
from training.data.dataset import TraceDataset
from training.model_setup import model_config, parameter_report
from training.optimizers import build_optimizers
from training.trainer import _resources, update


def _synchronize(device: str) -> None:
    if device == 'mps':
        torch.mps.synchronize()
    elif device == 'cuda':
        torch.cuda.synchronize()


def analyze(args: argparse.Namespace, inputs: TraceDataset, ui: TrainingUI, *,
            measure: bool = False) -> int:
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model = SceneTracePolicy(model_config(args, inputs.vocabulary)).to(args.device if measure else 'cpu')
    model.set_activation_checkpointing(args.activation_checkpointing)
    model.set_query_compilation(args.compile_query_head)
    optimizers = build_optimizers(model, args)
    report: dict[str, Any] = parameter_report(model, optimizers)
    report.update(config=model.policy_config.to_dict(), fingerprint=inputs.fingerprint,
                  precision=args.precision, compile_query_head=args.compile_query_head,
                  vocabulary_scope='corpus_and_catalog' if inputs.train else 'protocol_and_catalog_only')
    ui.configure(experiment=args.output.name, device=args.device,
                 parameters=report['total_parameters'], scene_width=args.dimension,
                 trace_width=model.policy_config.trace_dimension)
    ui.summary({f'参数/{key}': f'{value:,}' for key, value in report['modules'].items()})
    for group in report['optimizers']:
        ui.summary({f'优化器/{group["name"]}':
                    f'{group["parameters"]:,} 参数；lr={group["learning_rates"]}'})
    if measure:
        # Index metadata avoids materializing the full corpus merely to choose a probe.
        if isinstance(inputs.trajectories, CachedTrajectories):
            entries = inputs.trajectories.entries
            index = max(inputs.train, key=lambda i: entries[i].steps)
        else:
            index = max(inputs.train, key=lambda i: len(inputs.trajectories[i]))
        trajectory = inputs.trajectories[index]
        ui.stage(f'完整轨迹资源测量 · {len(trajectory)} 场景')
        _synchronize(args.device)
        started = time.perf_counter()
        details = update(model, optimizers, [[trajectory]],
                         value_loss_weight=args.value_loss_weight, precision=args.precision)
        _synchronize(args.device)
        elapsed = time.perf_counter() - started
        decisions = sum(not step.space.terminal for step in trajectory)
        trace_tokens = trajectory_length(trajectory)
        report['measurement'] = dict(index=index, scenes=len(trajectory),
                                     seconds=elapsed, decisions=decisions,
                                     trace_tokens=trace_tokens,
                                     decisions_per_second=decisions / elapsed,
                                     trace_tokens_per_second=trace_tokens / elapsed,
                                     **details, **_resources(args.device))
        report['measurement_scope'] = (
            'One complete training trajectory selected by scene count; one optimizer update. '
            'Not a bound on all trajectories, accumulated batches, or learning quality.')
    destination = args.output / ('resource-measurement.json' if measure else 'parameters.json')
    atomic_json(destination, report)
    ui.log(f'报告：{destination}')
    ui.stage('测量完成' if measure else '参数分析完成')
    return 0
