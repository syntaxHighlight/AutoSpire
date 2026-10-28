"""训练 Scene/Trace 模型，或查看已有实验结果。"""

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from monitoring.terminal import TrainingUI
from training.config import parse_args
from training.runtime import apply_mps_environment


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.status:
        from cli.status import report

        print(report(args.output))
        return 0
    if args.dashboard:
        from monitoring.tracking import launch_dashboard

        launch_dashboard(project=args.trackio_project, directory=args.trackio_directory,
                         host=args.dashboard_host, port=args.dashboard_port)
        return 0
    from training.memory_restart import CHILD_TOKEN_ENV, supervise

    if (args.workflow == 'flow-iql' and args.memory_guard_hard_gib
            and args.memory_guard_max_restarts and CHILD_TOKEN_ENV not in os.environ
            and not any((args.status, args.dashboard, args.analyze, args.measure,
                         args.evaluate, args.inspect, args.dry_run, args.smoke))):
        command = [sys.executable, '-m', 'cli.train',
                   *(sys.argv[1:] if argv is None else argv)]
        return supervise(command, max_restarts=args.memory_guard_max_restarts)
    apply_mps_environment(args)
    if args.inspect and not args.export_only:
        from monitoring.model_viewer import netron_backend

        netron_backend()  # Fail before preparing inputs if the optional extra is missing.
    with TrainingUI() as ui:
        from encoding.array_kernels import data_jit_mode
        from monitoring.tracking import training_dashboard

        live_dashboard = args.trackio and args.live_dashboard and not any((
            args.analyze, args.measure, args.evaluate, args.inspect, args.dry_run, args.smoke,
        ))
        with training_dashboard(enabled=live_dashboard, project=args.trackio_project,
                                directory=args.trackio_directory, host=args.dashboard_host,
                                port=args.dashboard_port,
                                message=ui.log):
            try:
                with data_jit_mode(args.data_jit):
                    result = run(args, ui)
            except KeyboardInterrupt:
                ui.log("已中断。未保存正在执行的操作；可从最近完整检查点恢复。")
                ui.stage("已停止")
                return 130
    if isinstance(result, Path):
        if not args.export_only:
            from monitoring.model_viewer import launch_model_viewer

            launch_model_viewer(result, port=args.inspect_port)
        return 0
    return result


def run(args: argparse.Namespace, ui: TrainingUI) -> int | Path:
    import hashlib
    import json
    from dataclasses import replace

    apply_mps_environment(args)

    import torch

    from training.data.replay import prepare_trace_inputs
    from training.trainer import train

    if args.workflow == 'flow-iql' and args.dry_run:
        from training.flow_iql import dry_run

        return dry_run(args, ui)
    inspect_only = args.analyze or args.inspect
    if not inspect_only and not args.dry_run and args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    if not inspect_only and not args.dry_run and args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    if inspect_only and not any((args.dataset / name).exists() for name in (
        'trace-manifest.json', 'preprocessing.sqlite3',
    )):
        from encoding.tensors import Vocabulary
        from training.data.dataset import TraceDataset

        vocabulary = Vocabulary.from_observations(())
        inputs = TraceDataset((), (), (), vocabulary, vocabulary.fingerprint())
        ui.log('尚无训练清单：使用协议和静态目录词表检查模型。')
    else:
        label = '准备并校验训练轨迹 · 轨迹'
        ui.stage(label)

        def preparation_progress(completed: int, total: int) -> None:
            if completed == 0:
                ui.stage(label, total)
            else:
                ui.update(completed=completed)

        inputs = (prepare_trace_inputs(args.dataset, validation_fraction=args.validation_fraction,
                                       split_seed=args.split_seed, on_progress=preparation_progress)
                  if args.validation_fraction else prepare_trace_inputs(
                      args.dataset, on_progress=preparation_progress))
    if args.catalog:
        catalog = json.loads(Path(args.catalog).read_text())
        vocabulary = inputs.vocabulary.with_catalog(catalog)
        if ((args.dataset / 'preprocessing.sqlite3').exists()
                and vocabulary.fingerprint() != inputs.vocabulary.fingerprint()):
            raise ValueError('预存输入的词表与训练 catalog 不一致，请使用相同 catalog 重新预处理')
        fingerprint = hashlib.sha256(
            (inputs.fingerprint + vocabulary.fingerprint()).encode()).hexdigest()
        if args.workflow == 'flow-iql' and vocabulary.fingerprint() == inputs.vocabulary.fingerprint():
            # Prepared transition certificates bind the unchanged dataset, not
            # a second hash caused by reapplying the same vocabulary catalog.
            fingerprint = inputs.fingerprint
        inputs = replace(inputs, vocabulary=vocabulary, fingerprint=fingerprint)
    if args.analyze or args.measure:
        from training.analysis import analyze

        return analyze(args, inputs, ui, measure=args.measure)
    if args.inspect:
        from policy.scene_trace import SceneTracePolicy
        from training.model_setup import model_config

        torch.set_num_threads(args.threads)
        torch.manual_seed(args.seed)
        model = SceneTracePolicy(model_config(args, inputs.vocabulary)).eval()
        if args.inspect_view == 'operators':
            from training.model_graph import export_model_graph

            ui.stage('导出详细算子图（CPU；不训练）')
            destination = export_model_graph(model, args.output / 'model-graph')
        elif args.inspect_view == 'modules':
            from training.model_overview import export_model_overview

            ui.stage('生成模型模块概览（不训练）')
            destination = export_model_overview(model, args.output / 'model-graph')
        else:
            from training.model_inspection import export_model_inspection

            ui.stage('聚合模块概览与详细算子图（CPU；不训练）')
            destination = export_model_inspection(model, args.output / 'model-graph')
        ui.log(f'模型图：{destination}')
        ui.stage('模型图导出完成')
        return destination
    if args.workflow == 'flow-iql':
        from training.flow_iql import evaluate_checkpoint as evaluate_flow
        from training.flow_iql import train as train_flow

        return evaluate_flow(args, inputs, ui) if args.evaluate else train_flow(args, inputs, ui)
    if args.evaluate:
        from training.trainer import evaluate_checkpoint

        return evaluate_checkpoint(args, inputs, ui)
    return train(args, inputs, ui)


if __name__ == "__main__":
    raise SystemExit(main())
