"""训练 Scene/Trace 模型，或查看已有实验结果。"""

import argparse
from collections.abc import Sequence

from monitoring.terminal import TrainingUI
from training.config import parse_args


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.status:
        from cli.status import report

        print(report(args.output))
        return 0
    with TrainingUI() as ui:
        try:
            return run(args, ui)
        except KeyboardInterrupt:
            ui.log("已中断。未保存正在执行的操作；可从最近完整检查点恢复。")
            ui.stage("已停止")
            return 130


def run(args: argparse.Namespace, ui: TrainingUI) -> int:
    import torch

    from training.data.replay import prepare_trace_inputs
    from training.trainer import train

    if args.device == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS is unavailable")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    inputs = prepare_trace_inputs(args.dataset, split_seed=args.split_seed,
                                  validation_fraction=args.validation_fraction)
    return train(args, inputs, ui)


if __name__ == "__main__":
    raise SystemExit(main())
