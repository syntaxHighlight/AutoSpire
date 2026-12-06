# Colab 在线训练

Colab 的 C# 引擎、策略和 RLOO 更新在同一台 VM 运行。先在普通 CPU 会话验收原生采集，准备好 CUDA 输入再启动 GPU 会话。训练和引擎在 VM 本地盘运行。 [部署决定](adr/0009-colab-colocated-online-training.md)

用 Colab CLI 分配 CPU 会话时执行 `colab new -s autospire-cpu`，分配 L4 时执行 `colab new -s autospire-gpu --gpu L4`。用 `colab upload` 传入私有输入，再用 `colab exec` 在该会话运行准备和验收命令。 [Colab CLI 命令](https://github.com/googlecolab/google-colab-cli#command-reference)

## 准备源码与游戏文件

使用对应的主仓和 C# 子模块提交。私有部署可将两个提交的 `git archive` 分别解包到仓库与 `vendor/sts2-cli/`。这样也能部署尚未推送的子模块提交。记录两个提交 ID，在每个会话使用同一份源码。在 macOS 上用 `COPYFILE_DISABLE=1 tar` 重新打包时可排除 AppleDouble `._` 元数据文件，避免 Linux 构建把它们当成 C# 源码。 [子模块迁移](engine.md#子模块迁移)

从授权的私有位置把 Steam build `24724944` 的 Linux x86-64 游戏 DLL 复制到 VM 本地目录。对应分支、app、depot 和 manifest 分别是 `public-beta`、`2868840`、`2868843` 和 `1506251310063253032`。用 DepotDownloader 请求这个 manifest 时，显式传入 `-branch public-beta`。安装入口需要 Linux depot 中未打补丁的 `sts2.dll` 与它的托管依赖。 [Steam build](https://steamdb.info/patchnotes/24724944/) · [Linux depot](https://steamdb.info/depot/2868843/manifests/) · [DepotDownloader 参数](https://github.com/SteamRE/DepotDownloader#parameters) · [实际运行的游戏程序集](engine.md#实际运行的游戏程序集)

以下命令从 VM 本地的仓库根目录运行。准备脚本在仓库内安装 .NET 9.0.321 SDK、Rust 和 uv，复用引擎安装脚本并同步锁定的 CPython 3.14t 环境。引擎的原生卡牌组选择补丁要求 .NET 9，Colab 使用 SDK 附带的 .NET 9.0.23 运行时。这个运行时在 Colab 的 cgroup 挂载根目录探测内存时会崩溃。准备脚本据实际物理内存和可读的 cgroup 上限生成 `.local/runtime/colab-env.sh`，为子进程显式提供 `DOTNET_GCTotalPhysicalMemory`。每个新 shell 都要加载这份文件。验收时的 L4 镜像自带 uv 0.13.4，只提供到 CPython 3.14.8t 的下载，因此脚本固定使用 uv 0.13.13。 [Colab 上的 CoreCLR 探测故障](https://github.com/dotnet/runtime/issues/130092) · [CoreCLR GC 初始化](https://github.com/dotnet/runtime/blob/v9.0.23/src/coreclr/gc/gc.cpp#L49054-L49064) · [uv 0.13.13 发布](https://github.com/astral-sh/uv/releases/tag/0.13.13)

## CPU 验收

```sh
bash scripts/prepare_colab.sh cpu /content/game-dlls
source .local/runtime/colab-env.sh
uv run --no-sync autospire collect colab-cpu-preflight COLAB-CPU-01
```

查看采集清单的游戏 build、程序集、定义目录、配方词表和终局。此命令使用默认诊断策略。首次测试可以用一个可信终局核实真正的原生推进和回执。

## CUDA 训练

在有原生 BF16 的 NVIDIA GPU 会话中准备运行环境。`--no-sync` 复用准备脚本已安装的 CUDA 依赖。默认配置用于长训。可以从默认配置派生一轮、一个开局组的短跑，先验证行为 logP、实际更新和检查点。

CUDA 依赖同时固定了 12.9 runtime 头文件。L4 镜像上的系统 CUDA 13.0 头文件会使 MLX 自带的 CUDA 12.9 NVRTC 编译失败，MLX 优先查找 Python 环境中的匹配头文件。准备脚本用 BF16 矩阵乘法和需要 JIT 的 gather 验证两条路径。 [MLX CUDA 头文件选择](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/cuda/jit_module.cpp#L65-L105)

Linux 上的 `autospire` 入口在模型加载前关闭 MLX 的 TF32 快速路径，保留模型规定的 FP32 读出。直接从 Python 导入模型或运行 CUDA 算子测试时，在进程启动前设置 `MLX_ENABLE_TF32=0`。 [MLX 的 FP32 与 TF32 行为](https://github.com/ml-explore/mlx/issues/3860)

```sh
bash scripts/prepare_colab.sh cuda /content/game-dlls
source .local/runtime/colab-env.sh
uv run --no-sync python - <<'PY'
import json
from pathlib import Path

from autospire.config import read_config

config = read_config(Path("configs/training/rloo-all-characters.yaml"))
config.update(rounds=1, groupsPerRound=1, trainingSeed=20261206, rolloutConcurrency=4,
              onlineMaximumInFlight=4, maxPolicyLag=0, trainingMemoryBudgetMiB=8192, mlxCacheLimitMiB=1024)
Path("/content/colab-smoke.json").write_text(json.dumps(config))
PY
uv run --no-sync autospire train /content/runs/colab-smoke \
  --training /content/colab-smoke.json --debug-validation
```

短跑通过后，按实测 CPU 并发、主机内存及显存设置正式实验。正式实验用新的目录，从第 0 轮开始。

固定回放使用配对的冻结检查点与录制。在线吞吐使用 `autospire profile` 或训练事件。CUDA 内置注意力的实际形状与性能取舍见[计算后端提案](adr/0010-shared-mlx-training-backends.md)。 [录制与回放](engine.md#录制与回放) · [在线剖析](profiling.md#在线-rloo-吞吐)

## 持久化和续训

使用 Colab CLI 时，先执行 `colab drivemount -s SESSION /content/drive`。如果 Google 提示授权，在授权页完成确认。使用 Notebook 时，运行 `from google.colab import drive` 和 `drive.mount('/content/drive')`。一个实验使用一个持久目录和一个写入会话。部署用的源码快照、原生输入身份和准备方式记录在实验的持久目录旁，便于在新 VM 用同一批输入重建；快照目录由训练命令管理。

```sh
source .local/runtime/colab-env.sh
run=/content/runs/first-colab
store=/content/drive/MyDrive/AutoSpire/first-colab/checkpoints
uv run --no-sync autospire train "$run" --checkpoint-store "$store"
```

同步使用训练已有的保存时机。起始和结束都会保存，运行中每满 10 分钟后的首个已提交轮次保存。上传成功时会发出 `rloo_checkpoint_synced`，包含本次同步墙钟。存储保留上一份完整副本，读回校验通过后发布新副本。

换会话并重新准备同一运行环境后，挂载同一个持久位置，将检查点恢复到新的 VM 本地目录，再启动训练。恢复命令会在没有有效副本时报错。

```sh
source .local/runtime/colab-env.sh
run=/content/runs/resumed-colab
store=/content/drive/MyDrive/AutoSpire/first-colab/checkpoints
uv run --no-sync autospire restore-checkpoint "$store" "$run"
uv run --no-sync autospire train "$run" --model "$run/model.json" \
  --training "$run/training.json" --checkpoint-store "$store"
```
