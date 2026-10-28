"""Exact parameter accounting and an opt-in full-trajectory resource probe."""

import argparse
import statistics
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from encoding.array_kernels import data_jit_mode
from encoding.owner_layout import prepare_owner_layout
from monitoring.terminal import TrainingUI
from monitoring.tracking import atomic_json
from policy.crystal import prepare_crystal
from policy.scene_trace import (
    ArrayTraceStep,
    PolicyStep,
    SceneTracePolicy,
    _scene_batch_width,
    _scene_batches,
    array_trace_step,
    prepare_array_trajectory,
)
from training.batching import trajectory_length
from training.config import effective_compile_targets
from training.data.cache import CachedTrajectories
from training.data.dataset import TraceDataset
from training.model_setup import configure_model_runtime, model_config, parameter_report
from training.optimizers import build_optimizers
from training.resource_measurement import measure_memory, time_updates
from training.trainer import update


def _longest_trajectory(inputs: TraceDataset, *, on_progress: Callable[[int], None] | None = None
                        ) -> tuple[int, tuple[PolicyStep, ...], str]:
    """Retain only scalar lengths while scanning an unindexed corpus."""
    if not inputs.train:
        raise ValueError('resource measurement requires a training trajectory')
    lengths = inputs.trace_lengths
    if lengths is not None:
        if len(lengths) != len(inputs.trajectories):
            raise ValueError('Trace length index does not match corpus size')
        index = max(inputs.train, key=lambda i: lengths[i])
        source = 'current_trace_length_index'
    else:
        completed = 0

        def length(index: int) -> int:
            nonlocal completed
            result = trajectory_length(inputs.trajectories[index])
            completed += 1
            if on_progress is not None:
                on_progress(completed)
            return result

        index = max(inputs.train, key=length)
        source = 'bounded_streaming_trace_length_scan'
    trajectory = inputs.trajectories[index]
    actual = trajectory_length(trajectory)
    if actual < 1:
        raise ValueError('resource measurement needs a nonempty training Trace')
    if inputs.trace_lengths is not None and actual != inputs.trace_lengths[index]:
        raise ValueError('selected trajectory does not match current Trace length index')
    return index, trajectory, source


def _scene_batch_report(model: SceneTracePolicy,
                        trajectory: tuple[PolicyStep, ...]) -> dict[str, Any]:
    """Use the same map-prepared layouts and budgets as the learned encode path."""
    prepared = prepare_array_trajectory(
        [step if isinstance(step, ArrayTraceStep) else array_trace_step(step, model.vocabulary)
         for step in trajectory], model.vocabulary)
    arrays = [step.prepared_map.scene if step.prepared_map is not None else step.array_scene
              for step in prepared if not step.space.terminal]
    spaces = [step.space for step in prepared if not step.space.terminal]
    crystals = [prepare_crystal(item, model.vocabulary, space)
                for item, space in zip(arrays, spaces, strict=True)]
    ordinary = [(item, space) for item, space, crystal in zip(arrays, spaces, crystals, strict=True)
                if crystal is None]
    crystal_entities = [crystal.interaction_count(model.policy_config.crystal_channels)
                        for crystal in crystals if crystal is not None]
    raw_entities = sum(len(item.references) for item in arrays)
    arrays = [item for item, _ in ordinary]
    entities = [prepare_owner_layout(item, model.vocabulary,
                                    referenced_refs=space.structure.references).interaction_count
                for item, space in ordinary]
    batches = _scene_batches(arrays, counts=entities, summary_tokens=model.policy_config.summary_tokens,
                            heads=model.policy_config.heads, max_scenes=model.scene_batch_size,
                            entity_slots=model.scene_entity_slots,
                            attention_cells=model.scene_attention_cells)
    sizes = [len(batch) for batch in batches]
    widths = [_scene_batch_width(
        max(entities[i] for i in batch), len(batch),
        summary_tokens=model.policy_config.summary_tokens, heads=model.policy_config.heads,
        entity_slots=model.scene_entity_slots, attention_cells=model.scene_attention_cells,
    ) for batch in batches]
    padded_entities = [len(batch) * width for batch, width in zip(batches, widths, strict=True)]
    offset = model.policy_config.summary_tokens
    attention = [len(batch) * model.policy_config.heads
                 * (width + offset) ** 2 for batch, width in zip(batches, widths, strict=True)]
    # Each crystal currently executes one exact-sized injected-token group;
    # Scene adds summary queries but no ordinary block headers or token padding.
    sizes.extend([1] * len(crystal_entities))
    padded_entities.extend(crystal_entities)
    attention.extend(model.policy_config.heads * (count + model.policy_config.summary_tokens) ** 2
                     for count in crystal_entities)
    return dict(scene_count=len(spaces), ordinary_scene_count=len(arrays),
                crystal_scene_count=sum(crystal is not None for crystal in crystals),
                raw_entity_count=raw_entities, interaction_token_count=sum(entities) + sum(crystal_entities),
                crystal_interaction_token_count=sum(crystal_entities),
                crystal_channels=model.policy_config.crystal_channels,
                group_count=len(sizes),
                group_size_distribution=dict(sorted(Counter(sizes).items())),
                group_size_min=min(sizes, default=0), group_size_median=statistics.median(sizes) if sizes else 0,
                group_size_max=max(sizes, default=0), entity_count_max=max([*entities, *crystal_entities], default=0),
                padded_entity_slots_max=max(padded_entities, default=0), attention_cells_max=max(attention, default=0),
                budgets=dict(max_scenes=model.scene_batch_size, entity_slots=model.scene_entity_slots,
                             attention_cells=model.scene_attention_cells),
                scope='Selected trajectory after deterministic map preparation; same Scene batching '
                      'function and runtime budgets used by policy.encode for ordinary scenes. Crystal scenes '
                      'use one exact-sized channel/resource group each, without block headers or padding. '
                      'Oversized scenes remain '
                      'intact singletons, so configured budgets are not strict per-scene ceilings.')


def analyze(args: argparse.Namespace, inputs: TraceDataset, ui: TrainingUI, *,
            measure: bool = False) -> int:
    destination = args.output / ('resource-measurement.json' if measure else 'parameters.json')
    report: dict[str, Any] = {}
    if measure:
        report.update(status='running', phase='initializing')
        atomic_json(destination, report)
    try:
        with data_jit_mode(args.data_jit):
            return _analyze(args, inputs, ui, measure=measure, report=report, destination=destination)
    except BaseException as error:
        if measure:
            report.update(status='failed', error=f'{type(error).__name__}: {error}')
            try:
                atomic_json(destination, report)
            except (OSError, TypeError, ValueError) as report_error:
                error.add_note(f'Could not write failed measurement status: {report_error}')
        raise


def _analyze(args: argparse.Namespace, inputs: TraceDataset, ui: TrainingUI, *,
             measure: bool, report: dict[str, Any], destination: Path) -> int:
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    model = SceneTracePolicy(model_config(args, inputs.vocabulary)).to(args.device if measure else 'cpu')
    configure_model_runtime(model, args)
    compile_targets = effective_compile_targets(args)
    optimizers = build_optimizers(model, args)
    value_loss_kind = getattr(args, 'value_loss_kind', 'huber')
    report.update(parameter_report(model, optimizers))
    report.update(config=model.policy_config.to_dict(), fingerprint=inputs.fingerprint,
                  precision=args.precision, data_jit=args.data_jit,
                  value_loss_kind=value_loss_kind,
                  compile_query_head='query_head' in compile_targets,
                  compile_targets=compile_targets,
                  vocabulary_scope='corpus_and_catalog' if inputs.train else 'protocol_and_catalog_only')
    ui.configure(experiment=args.output.name, device=args.device,
                 parameters=report['total_parameters'], scene_width=args.dimension,
                 trace_width=model.policy_config.trace_dimension)
    ui.summary({f'参数/{key}': f'{value:,}' for key, value in report['modules'].items()})
    for group in report['optimizers']:
        ui.summary({f'优化器/{group["name"]}':
                    f'{group["parameters"]:,} 参数；lr={group["learning_rates"]}'})
    if measure:
        report['phase'] = 'selection'
        if inputs.trace_lengths is None:
            ui.stage('资源测量 · 筛选最长轨迹', len(inputs.train))
        index, trajectory, selection = _longest_trajectory(inputs, on_progress=ui.update)
        trace_tokens = trajectory_length(trajectory)
        if trace_tokens > args.max_trace_tokens:
            raise ValueError(f'selected Trace has {trace_tokens} tokens, exceeding '
                             f'max_trace_tokens={args.max_trace_tokens}')
        report['phase'] = 'scene_layout'
        grouping = _scene_batch_report(model, trajectory)
        ui.stage(f'完整轨迹资源测量 · {len(trajectory)} 场景 · 更新次数（含预热）',
                 args.measure_warmup + args.measure_steps)
        decisions = sum(not step.space.terminal for step in trajectory)
        ui.summary({'测量/Trace tokens': trace_tokens,
                    '测量/Scene 组': f'{grouping["group_count"]}；组大小分布 '
                                  f'{grouping["group_size_distribution"]}'})

        def run() -> dict[str, float | int]:
            details = update(model, optimizers, [[trajectory]],
                             value_loss_weight=args.value_loss_weight,
                             value_loss_kind=value_loss_kind, precision=args.precision)
            if details['updated'] != 1:
                raise ValueError('selected trajectory produced no optimizer update')
            return details

        report['phase'] = 'timing'
        timing, details = time_updates(run, device=args.device, warmup=args.measure_warmup,
                                       steps=args.measure_steps, on_progress=ui.update)
        ui.stage('独立内存诊断 · 一次完整更新', 1)
        report['phase'] = 'memory'
        memory = measure_memory(run, device=args.device, interval_ms=args.measure_memory_interval_ms)
        ui.update(completed=1)
        elapsed = timing['seconds_median']
        report['measurement'] = dict(index=index, scenes=len(trajectory),
                                     seconds=elapsed, decisions=decisions,
                                     trace_tokens=trace_tokens,
                                     decisions_per_second=decisions / elapsed,
                                     trace_tokens_per_second=trace_tokens / elapsed,
                                     selection=selection, timing=timing, memory=memory,
                                     scene_batches=grouping, **details)
        report['measurement']['runtime'] = dict(
            device=args.device, precision=args.precision, threads=args.threads, seed=args.seed,
            activation_checkpointing=args.activation_checkpointing,
            compile_query_head='query_head' in compile_targets, scene_batch_size=model.scene_batch_size,
            compile_targets=compile_targets, scene_attention=args.scene_attention,
            scene_entity_slots=model.scene_entity_slots,
            scene_attention_cells=model.scene_attention_cells,
            max_trace_tokens=args.max_trace_tokens)
        if isinstance(inputs.trajectories, CachedTrajectories):
            entry = inputs.trajectories.entries[index]
            report['measurement']['cached_trajectory'] = dict(run_hash=entry.run_hash,
                                                             identity=entry.identity)
        report['measurement']['resources/process_peak_rss_bytes'] = (
            memory['process_rss']['lifetime_peak_after_bytes'])
        final = memory['device'].get('final')
        if final is not None:
            kind = torch.device(args.device).type
            report['measurement'][f'resources/{kind}_allocated_bytes'] = final['allocated_bytes']
            if kind == 'mps':
                report['measurement']['resources/mps_driver_bytes'] = final['driver_bytes']
        report['measurement_scope'] = (
            'One complete training trajectory selected by current Trace token length. Cold, warmup '
            'and timed updates use a temporary model; one additional update diagnoses memory. '
            'No weights are saved. This is not a bound on all trajectories, accumulated batches, '
            'or learning quality. A process RSS high-water mark is not an isolated memory peak.')
        steady = timing['steady_seconds_median']
        report['measurement']['steady_trace_tokens_per_second'] = (
            trace_tokens / steady if steady is not None else None)
        ui.summary({'测量/冷启动': f'{timing["cold_seconds"]:.3f} 秒',
                    '测量/正式样本中位数': f'{elapsed:.3f} 秒 '
                                     f'[{timing["seconds_min"]:.3f}, {timing["seconds_max"]:.3f}]',
                    '测量/稳态中位数': f'{steady:.3f} 秒' if steady is not None else '无独立稳态样本',
                    '测量/吞吐': f'{trace_tokens / elapsed:.1f} Trace tokens/秒',
                    '测量/内存方法': memory['device']['method'],
                    '测量/进程 RSS 历史峰值':
                    f'{memory["process_rss"]["lifetime_peak_after_bytes"] / 2**30:.3f} GiB；'
                    '包含前序阶段，并非独立更新峰值'})
        device_memory = memory['device']
        if 'sampled_max_bytes' in device_memory:
            maximum = device_memory['sampled_max_bytes']
            maximum_text = (
                f'allocated={maximum["allocated_bytes"] / 2**30:.3f} GiB；'
                f'driver={maximum["driver_bytes"] / 2**30:.3f} GiB' if maximum else '无有效采样')
            ui.summary({'测量/MPS 采样峰值下界':
                        maximum_text,
                        '测量/MPS 采样': f'{device_memory["sample_count"]} 个成功样本；'
                        f'最大间隔={device_memory["actual_gap_seconds"]["maximum"]} 秒'})
        elif 'peak_allocated_bytes' in device_memory:
            ui.summary({'测量/CUDA 分配器峰值':
                        f'allocated={device_memory["peak_allocated_bytes"] / 2**30:.3f} GiB；'
                        f'reserved={device_memory["peak_reserved_bytes"] / 2**30:.3f} GiB'})
        if timing['cold_in_measured_samples']:
            ui.log('measure-warmup=0：冷启动计入正式第一个样本；稳态统计仅含后续样本。')
        if memory['device'].get('sampling_errors'):
            ui.log(f'MPS 内存采样出现错误：{memory["device"]["sampling_errors"]}')
        report.update(status='complete' if memory['status'] == 'complete' else 'partial',
                      phase='complete')
    atomic_json(destination, report)
    ui.log(f'报告：{destination}')
    ui.stage('测量完成' if measure else '参数分析完成')
    return 0
