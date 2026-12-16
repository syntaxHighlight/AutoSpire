# Colab 与跨机在线训练

Colab（或其他 Mac / Linux+NVIDIA 机器）上的进程内 Rust 模拟器（`vendor/spire-sim`，STS2 v0.114.0）、PyTorch 策略与 RLOO 更新在同一台主机运行，不再需要 `.NET 9` 运行时或原版 `sts2.dll`。 [部署决定](adr/0009-colab-colocated-online-training.md)

## 本地 Colab CLI 一键运行（推荐）

基准入口已收口至 `autospire bench`（自动继承 `--training` YAML 的并发、批宽、延迟、microbatch 与目标默认值，内置 `--gpu-telemetry`、`--diagnostics`、`--archive` 与 `summarize-ab`）。本地驱动脚本 [colab.py](../scripts/colab.py) 仅调用原生 `colab` CLI（零第三方依赖、零 SSH 隧道），保留 GPU 超售指数退避重试，并在远端 VM 内直接从公开 GitHub 仓库 `git fetch` 拉取代码。

```sh
# 1. 申请 L4（超售自动重试）、挂 Drive 复用缓存、跑 CUDA 核心单测 + 10 轮基准，并保留热机供连续迭代
python3 scripts/colab.py smoke -s autospire-l4 --mount-drive --keep

# 2. 推送新提交后复用热机复测（跳过已挂载 Drive 与未变更环境/Rust 构建）
python3 scripts/colab.py smoke -s autospire-l4 --no-pytest --keep

# 3. 同一台 L4 上用 git 切版本做配对 A/B 吞吐对照（校验 opening_sha256 一致）
python3 scripts/colab.py ab --base 88717486 --ref main -s autospire-l4 --diagnostics --keep

# 4. 跑 50 轮标准 L4 基准并在完成后释放 GPU
python3 scripts/colab.py medium -s autospire-l4 --stop

# 5. 在已准备好的环境里运行任意远端命令
python3 scripts/colab.py exec -s autospire-l4 --cmd "uv run --no-sync autospire model-info"
```

- 默认未传 `--keep` 且新建会话时，脚本在 `finally` 中自动执行 `colab stop` 并打印 `colab usage`。
- 挂载 Drive 后，基准结果（`benchmark.json`、`gpu-summary.json`、`setup.json`、`summary.txt`）及 `events.jsonl`、`version.json` 自动归档至 `/content/drive/MyDrive/AutoSpire/bench/<run-id>/`。A/B 两侧分别放在 `base/` 与 `cand/`，另存 `ab-summary.txt`。
- 也可在任意 CUDA 机器上直接调用主 CLI 基准：
  ```sh
  source .local/runtime/colab-env.sh
  AUTOSPIRE_DEVICE=cuda OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    uv run --no-sync autospire bench online /content/runs/l4-smoke \
    --training configs/training/rloo-l4-50.yaml --rounds 10 --fixed-openings --gpu-telemetry
  ```

## 正式训练、续训与留出评估

`train`、`resume`、`eval` 共用 `--run` 指定的 Drive 实验目录。新会话加 `--mount-drive` 完成授权，已有挂载的会话可省略。三种模式都会先确认 Drive 已挂载。一个实验同时只运行一个写入会话。远端默认拉取 GitHub 的 `main`，本地未推送的改动不会生效。需要复现实验时用 `--ref` 指定已推送的提交。

```sh
# 正式训练使用项目默认的五角色课程配置。可用 --training、--model 指定仓库内的配置文件。
python3 scripts/colab.py train --run first-colab --mount-drive --dashboard

# 中断后从最近完整检查点继续，自动采用持久化的模型和训练配置。
python3 scripts/colab.py resume --run first-colab --mount-drive --dashboard

# 从最新完整检查点做独立评估。每个角色使用相同的 32 个留出种子。
python3 scripts/colab.py eval --run first-colab --mount-drive --dashboard \
  --seed-prefix AUTOSPIRE-EVAL- --count 32 --ascension 0 --character Ironclad --character Silent

# 仅在本机浏览已下载的实验，无需申请 GPU。
python3 scripts/colab.py dashboard
```

- `train` 遇到已有检查点目录会拒绝覆盖。`resume` 按原始总轮数继续。`eval` 省略 `--character` 时评估配置中的全部角色，独立保存 `summary.json`，不推进课程。各次对照应保持角色、种子前缀、数量、进阶等级一致。
- 持久检查点位于 `/content/drive/MyDrive/AutoSpire/<实验名>/checkpoints/`。每次执行在同级 `runs/<run-id>/` 记录实际 Git 提交，退出时归档事件、相关配置或评估摘要。若虚拟机被强制回收，最后一次归档可能来不及完成。连接中断后这些模式不会自动重发执行请求，先确认原会话已停止写入再续训。
- `smoke`、`medium` 和 `ab` 同样支持 `--dashboard`。基准关闭周期评估，适合比吞吐。实时面板复用本机 `.venv/bin/autospire`，通过执行输出增量接收事件，不开放远端端口。命令结束时实时服务退出，成功执行后会下载完整事件和摘要到 `.local/colab/bench/<run-id>/`，可用 `dashboard` 重新打开。仅有历史基准摘要的实验无法还原全部训练指标。

## 准备源码与环境（Google Drive 分层缓存）

以下命令从 VM 本地的仓库根目录（默认 `/content/autospire`）运行。`scripts/prepare_colab.sh` 支持以下参数：

```sh
bash scripts/prepare_colab.sh {cpu|cuda} [--with-dev] [--cache-dir DIR | --no-cache]
```

- 挂载 `/content/drive` 后，脚本默认将缓存目录设为 `/content/drive/MyDrive/AutoSpire/colab-cache`（也可用 `--cache-dir` 或 `AUTOSPIRE_COLAB_CACHE` 指定，或用 `--no-cache` 关闭）。
- **分层缓存**：
  - Python 运行环境（`.venv` + `UV_PYTHON_INSTALL_DIR` 内的 CPython 3.14t + `uv`）按路径、架构、`mode`、`--with-dev` 与 `.python-version`/`pyproject.toml`/`uv.lock` 哈希缓存；命中时顺序解压到本地 SSD，跳过 PyTorch 下载与 `uv sync`。
  - Rust 原生库（`libspire_native.so` + `_spire_native.so`）按 `vendor/spire-sim` 源码与 Python ABI 哈希缓存；仅修改 Python 代码时直接命中，跳过 `rustup` 安装与整套 Rust 编译。
  - 在同一台已准备好的 VM 上重跑时，通过本地哈希标记自动跳过未变更步骤。
- 每个新 shell 都应先加载生成的 `.local/runtime/colab-env.sh`。

## CPU 冒烟验收

```sh
bash scripts/prepare_colab.sh cpu
source .local/runtime/colab-env.sh
uv run --no-sync autospire collect colab-cpu-preflight COLAB-CPU-01 --budget 120
```

## CUDA 训练

在支持原生 BF16（SM 8.0+，如 L4 / A100 / H100）的 NVIDIA GPU 会话中准备运行环境。`--no-sync` 复用准备脚本已安装的 CUDA 依赖。CUDA 在线推理默认启用 Triton 融合场景注意力、Triton 分组专家线性层与固定分桶 CUDA Graph（可通过 `AUTOSPIRE_CUDA_GRAPH=0` 关闭以做对照）。

### L4 固定开局推荐配置

在 12 vCPU L4 上使用 [20M BF16 的 50 轮配置](../configs/training/rloo-l4-50.yaml)：每轮 16×4，streaming、`maxPolicyLag: 4`、`streamMicrobatchGroups: 4`、并发与在途上限 96、批宽 32、`policyObjective: cispo` 与 V-trace（`vtraceMinLag: 2`）。使用新目录并加载准备脚本生成的环境。

```sh
source .local/runtime/colab-env.sh
AUTOSPIRE_DEVICE=cuda OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 uv run --no-sync autospire train /content/runs/l4-50 \
  --model configs/models/scene-20m-mingru-critic.yaml --training configs/training/rloo-l4-50.yaml
```

该配置固定种子 76314850，关闭自适应角色采样和 Critic 预热，50 轮内不评估。需要长期课程训练时保留通用五角色配置。32×4 仅有短程吞吐证据。[同机吞吐与收敛对照](../reports/native-rollout-round4-20261214.md)

## 持久化与跨机续训

使用 Colab CLI 时，先执行 `colab drivemount -s SESSION /content/drive`；一个实验使用一个持久目录和一个写入会话。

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
