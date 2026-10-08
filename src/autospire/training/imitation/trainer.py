"""Own the lifecycle of imitation epochs and completed optimizer updates."""

import json
import math
import random
import tempfile
import time
from pathlib import Path

import torch

from autospire.policy.model import PolicyModel
from autospire.training.data.input import InputOptions, TrainingInput
from autospire.training.data.streams import sample_batches
from autospire.training.imitation import checkpoints
from autospire.training.imitation.config import model_config
from autospire.training.imitation.diagnostics import TrainingDiagnostics
from autospire.training.imitation.optimization import build_optimizers, build_schedulers, update


def initial_report(args, model, optimizers, inputs):
    return {
        "method": "mixed-outcome combat and noncombat behavior cloning; no reward shaping",
        "training_config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "optimizer_groups": [
            {"type": type(opt).__name__,
             "parameters": sum(p.numel() for g in opt.param_groups for p in g["params"])}
            for opt in optimizers
        ],
        "seed": args.seed, "device": args.device,
        "parameters": sum(p.numel() for p in model.parameters()),
        **inputs.report_metadata(), "epochs": [],
        "limitations": [
            "Partial replay checks, not full-state equivalence",
            "Offline imitation metrics do not establish win rate",
            "Missing player tokens cannot establish player independence",
        ],
    }


def train(args, writer, resume, ui, monitor=None):
    # The temporary store is removed on success, exceptions and safe interruption.
    with tempfile.TemporaryFile(dir=args.output) as sample_file:
        torch.set_num_threads(args.threads)
        torch.manual_seed(args.seed)
        random.seed(args.seed)
        ui.log(f"设备：{args.device}；输出：{args.output}")
        inputs = TrainingInput.prepare(
            InputOptions.from_args(args), ui, sample_file,
            resume["fingerprint"] if resume else None,
        )
        model = PolicyModel(model_config(args, inputs.vocabulary)).to(args.device)
        if args.compile:
            ui.log(f"torch.compile：{args.compile_backend}，首次执行包含编译开销；失败时可用 --no-compile。")
            model.compile_backbones(args.compile_backend)
        optimizers = build_optimizers(model, args)
        steps_per_epoch = math.ceil(inputs.counts["train"] / args.batch_size)
        schedulers = build_schedulers(optimizers, args, steps_per_epoch * args.epochs)
        telemetry = TrainingDiagnostics(args, model, optimizers, inputs, ui, writer, monitor)
        if resume:
            progress = checkpoints.restore(args, resume, model, optimizers, schedulers, inputs)
        else:
            progress = checkpoints.Progress(initial_report(args, model, optimizers, inputs))
            progress.report["initial_validation"] = telemetry.initial_validation()
        telemetry.prepare_probes(progress.step)

        for epoch in range(progress.epoch, args.epochs):
            started = time.perf_counter()
            epoch_samples = 0
            model.train()
            ui.stage(f"准备第 {epoch + 1}/{args.epochs} 轮数据")
            stream = inputs.samples("train", epoch, resume["stream"] if resume else None)
            resume = None
            ui.defer_interrupt = True
            ui.stage(f"训练 {epoch + 1}/{args.epochs}", steps_per_epoch,
                     progress.step - epoch * steps_per_epoch)
            for chunk in sample_batches(stream, args.batch_size):
                observations, spaces, actions = zip(*chunk)
                loss, grad_norm, details = update(
                    model, optimizers, observations, spaces, actions, args.device,
                    diagnostics=telemetry.needs_details(progress.step, progress.count),
                )
                first_batch = progress.count == 0
                tokens = sum(map(len, actions))
                epoch_samples += len(actions)
                progress.total += loss * tokens
                progress.count += tokens
                progress.step += 1
                telemetry.log_update(loss, grad_norm, details, len(actions), progress, first_batch)
                for scheduler in schedulers:
                    scheduler.step()
                if (telemetry.probes and progress.step % args.probe_every == 0
                        and not ui.stop_requested):
                    telemetry.log_probes(progress.step)
                ui.update(advance=1)
                if ui.stop_requested or (
                    args.checkpoint_every_steps and progress.step % args.checkpoint_every_steps == 0
                ):
                    path = checkpoints.save_checkpoint(
                        args, model, optimizers, schedulers, inputs.fingerprint, progress, stream,
                    )
                    ui.log(f"检查点已保存：{path.name}")
                    ui.summary({"最近检查点": path.name})
                if ui.stop_requested:
                    ui.defer_interrupt = False
                    ui.stage("已保存并停止")
                    return 130
            ui.defer_interrupt = False
            telemetry.epoch_completed(progress, time.perf_counter() - started, epoch_samples)
            progress.epoch += 1
            progress.total = progress.count = 0
            (args.output / "bootstrap-metrics.json").write_text(
                json.dumps(progress.report, indent=2) + "\n",
            )
            if args.checkpoint_every_epoch:
                path = checkpoints.save_checkpoint(
                    args, model, optimizers, schedulers, inputs.fingerprint, progress, None,
                )
                ui.summary({"最近检查点": path.name})
        ui.stage("保存最终模型")
        model.save_pretrained(args.output / "model")
        (args.output / "bootstrap-metrics.json").write_text(
            json.dumps(progress.report, indent=2) + "\n",
        )
        ui.stage("训练完成")
        ui.log("最终模型和指标已保存。")
        return 0
