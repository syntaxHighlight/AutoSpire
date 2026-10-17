"""Fit a configurable behavior-cloning baseline to checked replay segments."""

import time
from contextlib import ExitStack

import torch
import yaml
from torch.utils.tensorboard import SummaryWriter

from autospire.monitoring.metrics import LocalMonitor
from autospire.monitoring.terminal import TrainingUI
from autospire.training.imitation import checkpoints, trainer
from autospire.training.imitation.config import parse_args, resolved_config


def main(argv=None):
    args = parse_args(argv)
    with TrainingUI() as ui:
        try:
            return run(args, ui)
        except KeyboardInterrupt:
            ui.log("已中断。未保存正在执行的操作；可从最近完整检查点恢复。")
            ui.stage("已停止")
            return 130


def run(args, ui):
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    if args.architecture == 'scene-trace':
        from autospire.cli.trace_data import prepare_trace_inputs
        from autospire.training.imitation.trace_training import train

        inputs = prepare_trace_inputs(args.dataset,
            split_seed=args.split_seed, validation_fraction=args.validation_fraction)
        return train(args, inputs, ui)
    resume = checkpoints.load_resume(args)
    output = args.output
    for name in (() if resume else (
        "resolved-config.yaml", "bootstrap-metrics.json", "model", "tensorboard", "checkpoints",
    )):
        if (output / name).exists():
            raise ValueError(f"Output already contains training artifacts: {output}; choose --output")
    output.mkdir(parents=True, exist_ok=True)
    config = resolved_config(args)
    config_text = yaml.safe_dump(config, sort_keys=False)
    (output / "resolved-config.yaml").write_text(config_text)
    with ExitStack() as resources:
        writer = None
        if args.tensorboard:
            writer = resources.enter_context(SummaryWriter(str(output / "tensorboard" / (
                f"resume-{time.time_ns()}" if resume else "initial"
            )), flush_secs=10))
            writer.add_text("configuration", config_text, 0)
        monitor = LocalMonitor(output, config, bool(resume)) if args.trackio else None
        if monitor:
            resources.callback(monitor.close)
        return trainer.train(args, writer, resume, ui, monitor)


if __name__ == "__main__":
    raise SystemExit(main())
