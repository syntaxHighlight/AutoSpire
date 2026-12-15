# Colab 与跨机在线训练

Colab（或其他 Mac / Linux+NVIDIA 机器）上的进程内 Rust 模拟器（`vendor/spire-sim`，STS2 v0.114.0）、PyTorch 策略与 RLOO 更新在同一台主机运行，不再需要 `.NET 9` 运行时或原版 `sts2.dll`。 [部署决定](adr/0009-colab-colocated-online-training.md)

用 Colab CLI 分配会话时执行 `colab new -s autospire-l4 --gpu L4`（或 `--gpu A100`），挂载 Google Drive 后通过 `colab ssh`（配合 `rsync` 增量同步）或 `scripts/colab_bench.py` 完成环境准备、测试与基准运行。

## 准备源码与环境（支持 Google Drive 缓存）

以下命令从 VM 本地的仓库根目录（建议固定为 `/content/autospire`）运行。`scripts/prepare_colab.sh` 支持以下参数：

```sh
bash scripts/prepare_colab.sh {cpu|cuda} [--with-dev] [--cache-dir DIR | --no-cache]
```

- 挂载 `/content/drive` 后，脚本默认将缓存目录设为 `/content/drive/MyDrive/AutoSpire/colab-cache`（也可用 `--cache-dir` 或 `AUTOSPIRE_COLAB_CACHE` 指定，或用 `--no-cache` 关闭）。
- **分层缓存**：
  - Python 运行环境（`.venv` + `UV_PYTHON_INSTALL_DIR` 内的 CPython 3.14t + `uv`）按路径、架构、`mode`、`--with-dev` 与 `.python-version`/`pyproject.toml`/`uv.lock` 哈希缓存；命中时顺序解压到本地 SSD，跳过 PyTorch 下载与 `uv sync`。
  - Rust 原生库（`libspire_native.so` + `_spire_native.so`）按 `vendor/spire-sim` 源码与 Python ABI 哈希缓存；仅修改 Python 代码时直接命中，跳过 `rustup` 安装与整套 Rust 编译。
  - 在同一台已准备好的 VM 上重跑时，通过本地哈希标记自动跳过未变更步骤。
- 每个新 shell 都应先加载生成的 `.local/runtime/colab-env.sh`。
- 手动在 macOS 上打包源码时使用 `COPYFILE_DISABLE=1 tar --exclude='vendor/spire-sim/target' --exclude='._*'`，避免 AppleDouble `._*` 元数据文件混入 `vendor/spire-sim/versions/` 影响构建。

## 一键 L4 测试与迭代流程

推荐使用 [colab_bench.py](../scripts/colab_bench.py) 驱动远程验证：默认通过 `colab ssh --proxy-mode` + `rsync` 做秒级增量同步（保留远端 `.venv` 与 Rust 编译产物），自动挂载 `/content/drive` 复用缓存，并把 `benchmark.json`、`gpu-summary.json`、`setup.json` 与日志同时下载到本地 `.local/colab/bench/` 和镜像到 `/content/drive/MyDrive/AutoSpire/bench/`。

```sh
# 1. 首次创建 L4 会话、写入 Drive 缓存、跑 CUDA 关键单测 + 10 轮流式基准，并保留会话供连续迭代
python3 scripts/colab_bench.py L4 --session autospire-l4 --suite smoke --keep

# 2. 修改本地 Python 代码后复用热会话（仅同步改动文件，跳过环境与 Rust 重建）
python3 scripts/colab_bench.py L4 --session autospire-l4 --suite smoke --keep

# 3. 同一台 L4 上做配对 A/B 吞吐对照（自动校验 opening_sha256 一致）
python3 scripts/colab_bench.py L4 --session autospire-l4 --suite ab --base-ref origin/main

# 4. 运行 50 轮标准 L4 基准并在完成后停止会话
python3 scripts/colab_bench.py L4 --session autospire-l4 --suite medium --stop

# 5. 如需通过本机 gdrive CLI 经 Google Drive 中转源码（替代 SSH rsync）
python3 scripts/colab_bench.py L4 --session autospire-l4 --sync drive --suite smoke --keep
```

使用 `--keep` 保留的会话在测试结束后务必执行 `colab stop -s autospire-l4` 释放算力配额。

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

在 12 vCPU L4 上使用 [20M BF16 的 50 轮配置](../configs/training/rloo-l4-50.yaml)：每轮 16×4，streaming、`maxPolicyLag: 4`、`streamMicrobatchGroups: 4`、并发与在途上限 96、批宽 32、`policyObjective: cispo` 与 V-trace（`vtraceMinLag: 2`）。使用新目录并加载准备脚本生成的环境。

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
