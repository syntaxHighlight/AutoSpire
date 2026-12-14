# Colab 与跨机在线训练

Colab（或其他 Mac / Linux+NVIDIA 机器）上的进程内 Rust 模拟器（`vendor/spire-sim`，STS2 v0.114.0）、PyTorch 策略与 RLOO 更新在同一台主机运行，不再需要 `.NET 9` 运行时或原版 `sts2.dll`。 [部署决定](adr/0009-colab-colocated-online-training.md)

用 Colab CLI 分配会话时执行 `colab start -s autospire-gpu --gpu L4`（或 `--gpu A100`）。用 `colab upload` 传入源码压缩包，再用 `colab exec` 在该会话运行准备与训练命令。

## 准备源码与环境

在 macOS 上打包源码时使用 `COPYFILE_DISABLE=1 tar --exclude='vendor/spire-sim/target' --exclude='._*'`，避免 AppleDouble `._*` 元数据文件混入 `vendor/spire-sim/versions/` 影响构建。

以下命令从 VM 本地的仓库根目录运行。准备脚本在缺少工具链时自动安装 Rust（`rustup` minimal）和 `uv`，编译 `vendor/spire-sim/target/campaign/release/libspire_native.so`，并同步锁定的 CPython 3.14t + PyTorch CUDA 环境，生成 `.local/runtime/colab-env.sh`。每个新 shell 都要先加载这份文件。

## CPU 冒烟验收

```sh
bash scripts/prepare_colab.sh cpu
source .local/runtime/colab-env.sh
uv run --no-sync autospire collect colab-cpu-preflight COLAB-CPU-01 --budget 120
```

## CUDA 训练

在支持原生 BF16（SM 8.0+，如 L4 / A100 / H100）的 NVIDIA GPU 会话中准备运行环境。`--no-sync` 复用准备脚本已安装的 CUDA 依赖。CUDA 在线推理默认启用 Triton 融合场景注意力、Triton 分组专家线性层与固定分桶 CUDA Graph（可通过 `AUTOSPIRE_CUDA_GRAPH=0` 关闭以做对照）。

```sh
bash scripts/prepare_colab.sh cuda
source .local/runtime/colab-env.sh
uv run --no-sync python - <<'PY'
import json
from pathlib import Path

from autospire.config import read_config

config = read_config(Path("configs/training/rloo-all-characters.yaml"))
config.update(rounds=2, groupsPerRound=8, groupSize=4, trainingSeed=20261212,
              rolloutConcurrency=32, rolloutBatchSize=32, onlineMaximumInFlight=32,
              maxPolicyLag=0, trainingMemoryBudgetMiB=18432)
Path("/content/colab-smoke.json").write_text(json.dumps(config))
PY
uv run --no-sync autospire train /content/runs/colab-smoke \
  --model configs/models/scene-52m-mingru-critic.yaml \
  --training /content/colab-smoke.json --debug-validation
```

### L4 固定开局推荐配置

在 12 vCPU L4 上使用 [20M BF16 的 50 轮配置](../configs/training/rloo-l4-50.yaml)，每轮 16×4，streaming、lag 上限 2，并发与在途上限 64，批宽 32。使用新目录并加载准备脚本生成的环境。

```sh
source .local/runtime/colab-env.sh
AUTOSPIRE_DEVICE=cuda OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --no-sync autospire train /content/runs/l4-50 \
  --model configs/models/scene-20m-mingru-critic.yaml --training configs/training/rloo-l4-50.yaml
```

该配置固定种子 76314850，关闭自适应角色采样和 Critic 预热，50 轮内不评估。需要长期课程训练时保留通用五角色配置。32×4 仅有短程吞吐证据。[同机吞吐与收敛对照](../reports/native-rollout-round4-20261214.md)

## 持久化与跨机续训

使用 Colab CLI 时，先执行 `colab drivemount -s SESSION /content/drive`；使用 Notebook 时运行 `from google.colab import drive; drive.mount('/content/drive')`。一个实验使用一个持久目录和一个写入会话。

```sh
source .local/runtime/colab-env.sh
run=/content/runs/first-colab
store=/content/drive/MyDrive/AutoSpire/first-colab/checkpoints
uv run --no-sync autospire train "$run" --checkpoint-store "$store"
```

每次本地检查点发布（起始、结束、运行中每满 10 分钟或评估触发课程晋升）后，训练将当前 `round-N/` 单向镜像到 `store/round-N/`（先写 `.safetensors`、最后写 `checkpoint.json`，同步成功后保留最近 2 份有效 `round-*`，忽略目录中的 `.DS_Store` 等无关文件），并在上传成功时发出 `rloo_checkpoint_synced`。

换会话或换电脑后，只需准备同版本源码，再从持久目录恢复或直接复制 `round-N/` 即可续训：

```sh
source .local/runtime/colab-env.sh
run=/content/runs/resumed-colab
store=/content/drive/MyDrive/AutoSpire/first-colab/checkpoints
uv run --no-sync autospire restore-checkpoint "$store" "$run"
uv run --no-sync autospire train "$run" --model "$run/model.json" \
  --training "$run/training.json" --checkpoint-store "$store"
```
