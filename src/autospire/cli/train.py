"""统一训练入口：分别启动模仿训练或 PPO，并查看已有实验状态。"""

import argparse
import sys
from pathlib import Path


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--stage", choices=("imitation", "ppo"), help="训练阶段（不会自动衔接）")
    parser.add_argument("--config", type=Path, help="阶段对应的 YAML，命令行参数覆盖配置")
    parser.add_argument("--output", type=Path, help="独立实验输出目录")
    parser.add_argument("--resume", nargs="?", const="latest",
                        help="恢复最近检查点；模仿训练也可指定检查点路径")
    parser.add_argument("--status", action="store_true", help="只读查看已有产物，不启动训练")
    parser.add_argument("-h", "--help", action="store_true", help="指定 stage 后查看该阶段参数")
    args, remaining = parser.parse_known_args(argv)
    if args.stage is None:
        if args.help:
            parser.print_help()
            return 0
        parser.error("请指定 --stage imitation 或 --stage ppo")
    if args.status:
        if remaining or args.resume:
            parser.error("--status 仅接受 --stage、--config 和 --output")
        from autospire.cli.status import report, resolve_output

        try:
            output = resolve_output(args.stage, args.config, args.output)
            if not output.is_dir():
                parser.error(f"实验目录不存在：{output}")
            print(report(args.stage, output))
        except (OSError, ValueError) as error:
            parser.error(str(error))
        return 0
    forwarded = remaining
    if args.config is not None:
        forwarded += ["--config", str(args.config)]
    if args.output is not None:
        forwarded += ["--output", str(args.output)]
    if args.help:
        forwarded.append("--help")
    if args.resume is not None:
        if args.stage == "ppo":
            if args.resume != "latest":
                parser.error("PPO 从 --output 中的完整检查点恢复，请使用 --resume，不指定路径")
            forwarded.append("--resume")
        else:
            forwarded += ["--resume", args.resume]
    if args.stage == "imitation":
        from autospire.cli.imitation import main as train

        # Match the maintained YAML unless an explicit data/config choice was supplied.
        if args.config is None and not any(
            flag == "--dataset" or flag.startswith("--dataset=") for flag in remaining
        ):
            forwarded += ["--config", "configs/train/muon.yaml"]
    else:
        from autospire.cli.rl import main as train
    return train(forwarded)


if __name__ == "__main__":
    raise SystemExit(main())
