# Colab 与跨机在线训练

Colab（或其他 Mac / Linux+NVIDIA 机器）上的 C# 引擎、策略和 RLOO 更新在同一台主机运行。先在普通 CPU 会话用 `autospire collect` 验收原生引擎与词表，准备好 CUDA 输入再启动 GPU 训练。训练和引擎在本地盘运行。 [部署决定](adr/0009-colab-colocated-online-training.md)

用 Colab CLI 分配 CPU 会话时执行 `colab new -s autospire-cpu`，分配 L4 时执行 `colab new -s autospire-gpu --gpu L4`。用 `colab upload` 传入私有输入，再用 `colab exec` 在该会话运行准备和验收命令。 [Colab CLI 命令](https://github.com/googlecolab/google-colab-cli#command-reference)

## 准备源码与游戏文件

使用对应的主仓和 C# 子模块提交。私有部署可将两个提交的 `git archive` 分别解包到仓库与 `vendor/sts2-cli/`。在 macOS 上用 `COPYFILE_DISABLE=1 tar` 重新打包时可排除 AppleDouble `._` 元数据文件，避免 Linux 构建把它们当成 C# 源码。 [子模块迁移](engine.md#子模块迁移)

从授权的私有位置把 Steam build `24724944` 的对应平台游戏 DLL 复制到本地目录（Linux x86-64 对应分支 `public-beta`、app `2868840`、depot `2868843`、manifest `1506251310063253032`）。安装入口需要原版 `sts2.dll` 与它的托管依赖。 [Steam build](https://steamdb.info/patchnotes/24724944/) · [Linux depot](https://steamdb.info/depot/2868843/manifests/) · [DepotDownloader 参数](https://github.com/SteamRE/DepotDownloader#parameters)

以下命令从 VM 本地的仓库根目录运行。准备脚本在缺少兼容版本时安装 .NET 9 SDK 和 uv（如本机已有 `.NET 9.0.x` 或 `uv` 则直接复用），调用引擎安装脚本并同步锁定的 CPython 3.14t 环境。由于 .NET 9 运行时在 Colab 的 cgroup 挂载根目录探测内存时会崩溃，准备脚本按实际物理内存与可读 cgroup 上限生成 `.local/runtime/colab-env.sh`，为子进程显式提供 `DOTNET_GCTotalPhysicalMemory`。每个新 shell 都要加载这份文件。 [Colab 上的 CoreCLR 探测故障](https://github.com/dotnet/runtime/issues/130092)

## CPU 冒烟验收

```sh
bash scripts/prepare_colab.sh cpu /content/game-dlls
source .local/runtime/colab-env.sh
uv run --no-sync autospire collect colab-cpu-preflight COLAB-CPU-01 --budget 120
```

此命令用均匀随机诊断策略跑通原生对局，核实 C# 引擎、词表、合法动作路由和真实终局，并输出 JSON 摘要。

## CUDA 训练

在有原生 BF16（SM 8.0+）的 NVIDIA GPU 会话中准备运行环境。`--no-sync` 复用准备脚本已安装的 CUDA 依赖。默认配置用于长训，可派生一轮、一个开局组的短跑先验证行为 logP、实际更新和检查点。

CUDA 依赖同时固定了 12.9 runtime 头文件，避免镜像自带的新版系统 CUDA 头文件导致 MLX NVRTC 编译失败。准备脚本用 BF16 矩阵乘法和需要 JIT 的 gather 验证两条路径。 [MLX CUDA 头文件选择](https://github.com/ml-explore/mlx/blob/v0.32.4/mlx/backend/cuda/jit_module.cpp#L65-L105)

Linux 上的 `autospire` 入口在模型加载前自动设置 `MLX_ENABLE_TF32=0`，保留模型规定的 FP32 读出。直接从 Python 导入模型或运行 CUDA 算子测试时，在进程启动前手动设置 `MLX_ENABLE_TF32=0`。 [MLX 的 FP32 与 TF32 行为](https://github.com/ml-explore/mlx/issues/3860)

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

短跑通过后，按实测 CPU 并发、主机内存及显存设置正式实验。CUDA 内置注意力的形状与后端取舍见 [计算后端提案](adr/0010-shared-mlx-training-backends.md)。

## 持久化与跨机续训

使用 Colab CLI 时，先执行 `colab drivemount -s SESSION /content/drive`；使用 Notebook 时运行 `from google.colab import drive; drive.mount('/content/drive')`。一个实验使用一个持久目录和一个写入会话。

```sh
source .local/runtime/colab-env.sh
run=/content/runs/first-colab
store=/content/drive/MyDrive/AutoSpire/first-colab/checkpoints
uv run --no-sync autospire train "$run" --checkpoint-store "$store"
```

每次本地检查点发布（起始、结束、运行中每满 10 分钟或评估触发课程晋升）后，训练将当前 `round-N/` 单向镜像到 `store/round-N/`（先写 `.safetensors`、最后写 `checkpoint.json`，同步成功后保留最近 2 份有效 `round-*`，忽略目录中的 `.DS_Store` 等无关文件），并在上传成功时发出 `rloo_checkpoint_synced`。

换会话或换电脑（例如朋友的 Mac / Linux 机器）后，只需准备同版本源码与游戏 DLL，再从持久目录恢复或直接复制 `round-N/` 即可续训。`engine.dotnet` 路径（也可省略以自动从 `PATH` 查找 `dotnet`）、`rounds` 与学习率调整不会阻断续训，仅在模型结构、优化器类型或词表不一致时报错并指出具体差异字段：

```sh
source .local/runtime/colab-env.sh
run=/content/runs/resumed-colab
store=/content/drive/MyDrive/AutoSpire/first-colab/checkpoints
uv run --no-sync autospire restore-checkpoint "$store" "$run"
uv run --no-sync autospire train "$run" --model "$run/model.json" \
  --training "$run/training.json" --checkpoint-store "$store"
```
