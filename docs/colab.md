# Colab 与跨机在线训练

Colab（或其他 Mac / Linux+NVIDIA 机器）上的进程内 Rust 模拟器（`vendor/spire-sim`，STS2 v0.114.0）、PyTorch 策略与 RLOO 更新在同一台主机运行，不再需要 `.NET 9` 运行时或原版 `sts2.dll`。 [部署决定](adr/0009-colab-colocated-online-training.md)

## 推荐工作流：Colab Notebook + `git pull` + Drive 缓存

推荐使用 [colab_l4.ipynb](../notebooks/colab_l4.ipynb) 在浏览器 Colab UI 直接运行 L4 验证、基准和长程训练（全部都在 Google 机房内执行，无需维护本地 SSH/WebSocket 隧道）：

1. **上传/更新 Notebook 到 Google Drive**（保留同一文件 ID 与 Colab 链接）：
   ```sh
   python3 scripts/colab_drive.py push-notebook
   ```
2. **在 Colab 打开 `MyDrive/AutoSpire/colab_l4.ipynb`**，将运行时设为 **L4 GPU**，按需运行对应单元格：
   - **Cell 1**：挂载 `/content/drive` 并从公开 GitHub 仓库 `git fetch` + `git checkout --force <分支或提交>`（默认 `main`，也支持切换为 `drive_tarball` 测未推送的本地改动；保留 `.venv/`、`.local/` 与 `vendor/spire-sim/target/`）。
   - **Cell 2**：运行 `bash scripts/prepare_colab.sh cuda --with-dev`，自动复用 `/content/drive/MyDrive/AutoSpire/colab-cache` 中的 `.venv` 与 `libspire_native.so`（冷启动 ~35–45 秒，热机切代码 ~2 秒）。
   - **Cell 3（可选）**：运行 CUDA 核心单测。
   - **Cell 4（基准）**：运行 `smoke`（10 轮）/ `medium`（50 轮）/ `custom`，实时流式输出并把 `benchmark.json`、`gpu-summary.json`、`setup.json`、`run.log`、`summary.txt` 自动归档至 `/content/drive/MyDrive/AutoSpire/bench/<run-id>/`。
   - **Cell 5（同机 A/B）**：在同一台 L4 上用 `git checkout` 依次跑 `BASE_REF` 与 `CAND_REF`，校验 `opening_sha256` 一致并输出对照表。
   - **Cell 6（长程训练）**：配合 `--checkpoint-store /content/drive/MyDrive/AutoSpire/<exp>/checkpoints` 自动断点续训。
   - **Cell 7（可选自动释放）**：勾选 `AUTO_UNASSIGN` 后配合 `Run all` 实现无人值守并跑完自动释放 GPU。
3. **本机离线查看或拉取 Drive 结果**（无需开着 Colab GPU）：
   ```sh
   python3 scripts/colab_drive.py list-runs
   python3 scripts/colab_drive.py pull-run <run-id>
   # 可选：测试未推送的本地改动时上传 1.9 MiB 源码包到 Drive
   python3 scripts/colab_drive.py push-src
   ```

## 准备源码与环境（Google Drive 分层缓存）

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
- 手动在 macOS 上打包源码时使用 `COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata --exclude='vendor/spire-sim/target' --exclude='._*'`，避免 AppleDouble `._*` 与扩展属性混入。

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

使用 Notebook 时运行 `from google.colab import drive; drive.mount('/content/drive')`（或 CLI 执行 `colab drivemount -s SESSION /content/drive`）。一个实验使用一个持久目录和一个写入会话。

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
