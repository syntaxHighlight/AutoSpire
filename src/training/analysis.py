"""Shared MLX parameter accounting and an opt-in whole-trajectory BC resource probe."""

import argparse
import statistics
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import mlx.core as mx

from encoding.array_kernels import data_jit_mode
from monitoring.terminal import TrainingUI
from monitoring.tracking import atomic_json
from policy.flow_iql import FlowIQLModel
from policy.host_scene_inputs import prepare_scene_groups
from policy.mlx_crystal import crystal_actions
from policy.mlx_execution import execution_for
from policy.mlx_model import MLXPolicy
from policy.parameters import parameter_metadata
from policy.trace_input import PolicyStep
from training.batching import trajectory_length
from training.data.cache import CachedTrajectories
from training.data.dataset import TraceDataset
from training.mlx_learning import update_bc
from training.model_setup import configure_model_runtime, model_config, parameter_report
from training.optimizers import build_optimizers, optimizer_groups
from training.resource_measurement import measure_memory, time_updates
from training.runtime import initialize_runtime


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


def _scene_batch_report(model: MLXPolicy,
                        trajectory: tuple[PolicyStep, ...]) -> dict[str, Any]:
    """Report the actual packed Scene groups used by numerical execution."""
    prepared = model.prepare_trajectories([trajectory])[0]
    groups = prepare_scene_groups(
        [step.array_scene for step in prepared],
        [step.space.structure.references for step in prepared], model.vocabulary,
        max_scenes=model.scene_batch_size, entity_slots=model.scene_entity_slots)
    sizes = [len(group.metadata.scene_indices) for group in groups]
    counts = [stop - start for group in groups for start, stop in zip(
        group.metadata.object_offsets[:-1], group.metadata.object_offsets[1:], strict=True)]
    packed = [group.metadata.object_offsets[-1] for group in groups]
    allocated = [group.inputs[2].shape[0] for group in groups]
    config = model.policy_config
    actions = [model.action_layout(step) for step in prepared]
    cross = [cells * config.summary_queries * config.scene_heads for cells in packed]
    return dict(scene_count=len(prepared),
                scene_types=dict(sorted(Counter(step.array_scene.scene_type for step in prepared).items())),
                selection_orders=dict(sorted(Counter(layout.structure.selection_order for layout in actions
                                                      if layout.structure.candidates is not None).items())),
                flow_slots_max=max((len(layout.roles) for layout in actions), default=0),
                action_candidates_max=max((len(layout.candidate_references) for layout in actions), default=0),
                selection_capacity_max=max((layout.structure.maximum for layout in actions
                                            if layout.structure.candidates is not None), default=0),
                crystal_scene_count=sum(crystal_actions(step.space.structure) is not None
                                        for step in prepared),
                raw_entity_count=sum(len(step.array_scene.references) for step in prepared),
                interaction_token_count=sum(counts), entity_count_max=max(counts, default=0),
                group_count=len(sizes), group_size_distribution=dict(sorted(Counter(sizes).items())),
                group_size_min=min(sizes, default=0),
                group_size_median=statistics.median(sizes) if sizes else 0,
                group_size_max=max(sizes, default=0),
                packed_entities_max=max(packed, default=0),
                allocated_entity_slots_max=max(allocated, default=0),
                entity_padding_slots=sum(allocated) - sum(packed),
                cross_attention_cells_max=max(cross, default=0),
                budgets=dict(max_scenes=model.scene_batch_size, max_entities=model.scene_entity_slots),
                scope='CPU layout accounting after deterministic map preparation; query cross-attention '
                      'cells count packed_entities*heads*summary_queries per layer, not a materialized '
                      'attention matrix. Allocated slots include bucket padding and sentinel; entity '
                      'writeback evaluates these slots. Oversized scenes remain whole singletons. '
                      'This is layout accounting, not measured memory or kernel time.')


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
    runtime = initialize_runtime(args)
    model = FlowIQLModel(inputs.vocabulary, model_config(args), seed=args.seed)
    configure_model_runtime(model, args)
    policy = model.policy
    if measure:
        model.set_stage('bc')
        # The BC probe uses policy-relative optimizer filters. Account against
        # that same owner; wrapper-prefixed names would change Muon grouping.
        optimizers = build_optimizers(policy, args)
        for optimizer in optimizers:
            optimizer.init(policy.trainable_parameters())  # type: ignore[no-untyped-call]  # Native MLX tree API.
        report.update(parameter_metadata(model), optimizers=optimizer_groups(policy, optimizers),
                      measured_policy_parameters=parameter_metadata(policy)['total_parameters'],
                      optimizer_parameter_scope='online.policy')
    else:
        optimizers = build_optimizers(model, args)
        report.update(parameter_report(model, optimizers),
                      optimizer_parameter_scope='full_online_flow_iql')
    report.update(parameter_scope='full_online_flow_iql',
                  full_online_parameters=report['total_parameters'])
    report.update(config=asdict(policy.policy_config), fingerprint=inputs.fingerprint,
                  backend='mlx', runtime=runtime, precision=args.precision, data_jit=args.data_jit,
                  compile=dict(mode=args.compile_mode, modules=args.compile_modules.split(','),
                               scope='Selected array computation boundaries; optimizer commit outside graph.'),
                  vocabulary_scope='corpus_and_catalog' if inputs.train else 'protocol_and_catalog_only')
    ui.configure(experiment=args.output.name, device=args.device,
                 parameters=report['total_parameters'], scene_width=args.dimension,
                 trace_width=policy.policy_config.trace_dimension)
    ui.summary({f'参数/{key}': f'{value:,}' for key, value in report['modules'].items()})
    for group in report['optimizers']:
        ui.summary({f'优化器/{group["name"]}':
                    f'{group["parameters"]:,} 参数；lr={group["learning_rate"]}'})
    if measure:
        # Q/V is frozen during this BC probe, so its lazy parameters would
        # otherwise remain unallocated. Include the full online model in the
        # reported memory scope, outside cold/warm update timing.
        mx.eval(model.parameter_arrays())
        report['parameter_allocation_scope'] = 'full_online_materialized_before_timing'
        report['phase'] = 'selection'
        if inputs.trace_lengths is None:
            ui.stage('资源测量 · 筛选最长轨迹', len(inputs.train))
        index, trajectory, selection = _longest_trajectory(inputs, on_progress=ui.update)
        decisions = sum(not step.space.terminal for step in trajectory)
        if decisions > args.max_decisions:
            raise ValueError(f'selected trajectory has {decisions} decisions, exceeding '
                             f'max_decisions={args.max_decisions}; trajectory was not truncated')
        trace_tokens = trajectory_length(trajectory)
        report['phase'] = 'scene_layout'
        grouping = _scene_batch_report(policy, trajectory)
        ui.stage(f'完整轨迹资源测量 · {decisions} 决策 · 更新次数（含预热）',
                 args.measure_warmup + args.measure_steps)

        def run() -> dict[str, float | int]:
            return update_bc(policy, optimizers, [[trajectory]],
                             chunk_size=args.gdn_chunk_size, recompute=args.recompute)

        report['phase'] = 'timing'
        timing, details = time_updates(run, device=args.device, warmup=args.measure_warmup,
                                       steps=args.measure_steps, on_progress=ui.update)
        ui.stage('独立内存诊断 · 一次完整更新', 1)
        report['phase'] = 'memory'
        memory = measure_memory(run, device=args.device, interval_ms=args.measure_memory_interval_ms)
        ui.update(completed=1)
        elapsed = timing['seconds_median']
        measured = dict(index=index, scenes=decisions, records=len(trajectory), seconds=elapsed, decisions=decisions,
                        trace_tokens=trace_tokens, decisions_per_second=decisions / elapsed,
                        trace_tokens_per_second=trace_tokens / elapsed, selection=selection,
                        timing=timing, memory=memory, scene_batches=grouping, **details)
        report['measurement'] = measured
        execution = execution_for(policy)
        if execution is not None:
            report['compile'] = execution.report()
        measured['runtime'] = dict(device=args.device, precision=args.precision, seed=args.seed,
                                  gdn_chunk_size=args.gdn_chunk_size, recompute=args.recompute,
                                  compile_mode=args.compile_mode,
                                  compile_modules=args.compile_modules.split(','),
                                  scene_batch_size=policy.scene_batch_size,
                                  scene_entity_slots=policy.scene_entity_slots,
                                  max_decisions=args.max_decisions,
                                  gdn_kernel=runtime['gdn_kernel'])
        if isinstance(inputs.trajectories, CachedTrajectories):
            entry = inputs.trajectories.entries[index]
            measured['cached_trajectory'] = dict(run_hash=entry.run_hash, identity=entry.identity)
        measured['resources/process_peak_rss_bytes'] = memory['process_rss']['lifetime_peak_after_bytes']
        final = memory['device'].get('final')
        if final is not None:
            measured['resources/mlx_active_bytes'] = final['active_bytes']
            measured['resources/mlx_cache_bytes'] = final['cache_bytes']
            measured['resources/mlx_peak_active_bytes'] = memory['device']['peak_active_bytes']
        steady = timing['steady_seconds_median']
        measured['steady_trace_tokens_per_second'] = trace_tokens / steady if steady is not None else None
        report['measurement_scope'] = (
            'One whole training trajectory selected by current physical interleaved Trace length, '
            'including every nonterminal action label. The final Action event has no subsequent '
            'readout, so physical positions are 2*decisions-1. Cold/warmup/timed BC updates use a '
            'temporary full Flow/IQL online model with frozen Q/V; only online.policy is optimized. '
            'Memory includes full online parameter allocation; measured_policy_parameters '
            'separately identifies the BC policy. An additional update diagnoses memory. '
            'Corpus loading and layout '
            'accounting are outside update timing; deterministic preparation inside update is included. '
            'No weights are saved. This is not a bound on other trajectories, accumulated batches '
            'or learning quality. RSS is a process lifetime high-water mark.')
        ui.summary({'测量/冷启动': f'{timing["cold_seconds"]:.3f} 秒',
                    '测量/正式样本中位数': f'{elapsed:.3f} 秒',
                    '测量/稳态中位数': f'{steady:.3f} 秒' if steady is not None else '无独立稳态样本',
                    '测量/吞吐': f'{decisions / elapsed:.1f} 有效决策/秒',
                    '测量/Trace 位置': trace_tokens,
                    '测量/内存方法': memory['device']['method'],
                    '测量/进程 RSS 历史峰值':
                    f'{memory["process_rss"]["lifetime_peak_after_bytes"] / 2**30:.3f} GiB'})
        if timing['cold_in_measured_samples']:
            ui.log('measure-warmup=0：冷启动计入首个正式样本；稳态统计仅含后续样本。')
        if memory['device'].get('sampling_errors'):
            ui.log(f'MLX 内存采样出现错误：{memory["device"]["sampling_errors"]}')
        report.update(status='complete' if memory['status'] == 'complete' else 'partial', phase='complete')
    atomic_json(destination, report)
    ui.log(f'报告：{destination}')
    ui.stage('测量完成' if measure else '参数分析完成')
    return 0
