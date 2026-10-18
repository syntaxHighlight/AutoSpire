"""Train the Scene/Trace policy from complete admitted replay histories."""

import argparse
from collections.abc import Sequence

import torch

from autospire.cli.trace_data import prepare_trace_inputs
from autospire.monitoring.terminal import TrainingUI
from autospire.training.imitation.config import parse_args
from autospire.training.imitation.trace_training import train


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    with TrainingUI() as ui:
        try:
            return run(args, ui)
        except KeyboardInterrupt:
            ui.log("已中断。未保存正在执行的操作；可从最近完整检查点恢复。")
            ui.stage("已停止")
            return 130


def run(args: argparse.Namespace, ui: TrainingUI) -> int:
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    inputs = prepare_trace_inputs(args.dataset, split_seed=args.split_seed,
                                  validation_fraction=args.validation_fraction)
    return train(args, inputs, ui)


if __name__ == "__main__":
    raise SystemExit(main())
