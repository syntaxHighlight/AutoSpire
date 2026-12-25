# 本机与 Colab 训练

在仓库根目录统一通过 `autospire` 选择设备并运行训练、续训、评估、基准和存储管理（设备调度由 [launcher.py](../src/autospire/launcher.py) 独立承担）。纯控制端使用 `uv run --no-default-groups autospire ...` 即可零 PyTorch 依赖启动。Rust 模拟器、PyTorch 采样和训练更新在选中的同一台机器上运行，参见[架构决策](adr/0001-rust-sim-and-thin-csharp-bridge.md)。

## 首次准备

- 本机安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)。云端控制端只运行[独立 Python 脚本](https://docs.astral.sh/uv/guides/scripts/#declaring-script-dependencies)，本机无需安装 PyTorch。
- 要在本机训练，还需要 Bash、Git、`curl`、`patch` 和系统编译工具。macOS 可安装 Xcode Command Line Tools。首次启动自动同步锁定依赖和构建 Rust 模拟器。找不到 Cargo 时，工具链只安装到仓库的 `.local/runtime/`。
- 要使用 Colab，在交互终端安装 [Google 官方 CLI](https://pypi.org/project/google-colab-cli/0.8.1/) 并按提示登录。后续需要重新授权时也可运行 `colab sessions`。

```sh
uv tool install google-colab-cli==0.8.1
colab sessions
```

## 选择训练设备

以下是独立示例。每条 `train` 都会启动正式训练并拒绝覆盖同名检查点。

```sh
# 只用本机，自动选 CUDA 或 CPU，也可设置 AUTOSPIRE_DEVICE
uv run autospire train local-demo --gpu local

# 只申请一台 Colab GPU 并保留会话（stdout 输出会话名，方便脚本复用）
uv run --no-default-groups autospire acquire --gpu G4,A100,L4 --max-retries 30 --retry-delay 10

# 申请 L4 并运行训练（未配置 R2 时按终端提示授权 Drive，命令结束自动释放）
uv run --no-default-groups autospire train R1 --gpu L4

# 高内存 A100、普通 A100、L4，最多循环两轮。六次申请均失败时退出
uv run --no-default-groups autospire train R2 --gpu A100:high-mem,A100,L4 --max-retries 6 --request-timeout 60

# 指定项目配置和单项覆盖
uv run --no-default-groups autospire train R3 --gpu G4 --config configs/autospire.yaml --model configs/models/scene-l12-d384-v2.yaml
```

- 本机训练须单独指定 `--gpu local`。`local` 与 Colab 显卡混用时，启动器会在发出请求前报错。
- Colab 按 `--gpu` 给定的顺序循环申请，`--max-retries` 是所有候选合计的申请次数，默认 15 次。同一轮内切换不同显卡不等待，整轮全部失败后等待 `--retry-delay` 秒（默认 5 秒，刚超时不额外等待，设 `0` 关闭等待）。缺少 `colab` 命令或用尽申请次数时直接退出。
- 支持 L4、A100、G4、H100。除 L4 外可加 `:high-mem` 请求更多主机 RAM，显存由显卡决定。可用规格取决于账号与服务端。常规 CUDA 训练要求原生 BF16（SM 8.0+）。[机器规格](https://github.com/googlecolab/google-colab-cli#usage-notes)
- `--request-timeout` 覆盖 `COLAB_CLI_REQUEST_TIMEOUT`，默认 180 秒，控制单次分配 HTTP 请求。每个 `colab new` 进程额外预留 15 秒。超时后用 `colab sessions` 核对分配结果，只接管本次请求的唯一会话名。若发现无名分配 `[?]` 且找不到本次会话，或无法确认状态，启动器会退出并保留现场。训练执行不使用分配超时。
- 只有申请设备阶段可以重试。挂载、准备或训练失败后不会重发任务。连接中断或停止会话失败时用 `colab sessions` 确认状态，必要时运行 `colab stop -s 会话名`。
- 远端从 GitHub 拉取已推送的 `main`，本地未推送的改动不会生效。可在分隔符前传 `--ref` 指定分支、标签或可拉取的提交。远端版本需支持当前 CLI 的 `--storage` 参数。只使用可信会话和经过核对的版本，最终运行的代码能访问选定的存储。

## 持久化与跨机续训

```sh
uv run autospire resume local-demo --gpu local
uv run --no-default-groups autospire resume R1 --gpu A100,L4
uv run --no-default-groups autospire eval R1 --gpu L4 --count 32 --character Ironclad --character Silent --greedy
```

| 存储位置 | 检查点 | 事件和评估 |
|---|---|---|
| 本机默认 | `.local/runs/train/<实验名>/checkpoints/` | 实验目录的 `events.jsonl` 和 `eval/` |
| Colab 默认 Drive | `MyDrive/AutoSpire/<实验名>/checkpoints/` | `MyDrive/AutoSpire/<实验名>/runs/<运行编号>/` |
| S3 或 R2 | `<存储根>/experiments/<实验名>/checkpoints/` | `<存储根>/experiments/<实验名>/runs/` 和 `eval/` |

本地默认原地加载最新检查点。Colab 使用 VM 本地磁盘训练，发布检查点时单向同步到所选存储，最后写入 `checkpoint.json`，保留最近两份完整副本。续训复制最新完整副本到新工作目录，自动加载保存的模型和训练配置。评估完成后整份结果复制到独立目录，不推进课程。训练事件结束时归档，强制回收 VM 可能丢失最后一段日志和最近一次检查点之后的进度。

本机和 Drive 的同名实验默认独立。跨机续训时确保只有一个写入会话，且上一台机器已经完成同步。在子命令上传入 `--storage` 可覆盖环境或 `.env` 中的 `AUTOSPIRE_STORAGE`。目录路径由实际执行命令的机器解析。新 VM 使用目录时会挂载 Drive，复用会话须先确认已挂载。训练、续训、评估和清理都使用同一个根目录，删除前可用 `storage ls` 核对。

```sh
uv run autospire resume R1 --gpu local --storage "/mnt/drive/MyDrive/AutoSpire"
uv run --no-default-groups autospire resume R1 --gpu L4 --storage "/content/drive/MyDrive/Team A"
uv run --no-default-groups autospire storage ls --session lab --storage "/content/drive/MyDrive/Team A"
uv run --no-default-groups autospire resume R1 --gpu L4 --storage s3://autospire/team/a
```

使用 [S3 或 R2](r2-dashboard.md) 时无需挂载 Drive。启动器通过 `colab upload` 传递本次任务的 S3 设置，控制端临时文件仅属主可读写，VM 在 `/content` 下单独建立属主私有目录，读取后立即清理。凭据仅注入最终的 `autospire` 进程，Colab 命令行、执行代码、Git 和准备脚本都不携带凭据。如果上传后失联且无法确认清理，请核对启动器提示的临时目录或停止该会话。

单独指定某个检查点目录时可改用 `autospire resume R1 --checkpoint-store PATH`，该选项与 `--storage` 互斥。详细的检查点和训练配置约定见[训练指南](training-guide.md)。

## 面板与临时实验

在另一个终端运行面板。远端训练和在线基准的主要事件通过官方 CLI 的输出流写入 `.local/runs/train/colab-*/events.jsonl`，面板也会发现本地训练日志。完整日志在实验所在机器或 Drive，启动器不批量下载文件。

```sh
# 纯控制端无需同步训练依赖
uv run --no-default-groups autospire dashboard --open

# 标准基准参数直接传给 autospire bench，摘要归档到 Drive 或 R2 的 bench/<输出名>/
uv run --no-default-groups autospire --gpu L4 bench online trial-01 --rounds 10 --fixed-openings --gpu-telemetry
```

在线基准、冻结策略基准和时间线诊断都按输出目录名归档。每次使用新名称，已有同名归档时会在测量前退出。归档包含配置、测量结果、事件以及按需生成的 GPU 摘要和性能分析表。权重和逐轮原始数据留在执行机。

需要连续运行多条命令时，可以给新申请的会话加上 `--keep-session`。存储就绪后启动器会保留会话，并打印复用和手动释放命令。如果挂载 Drive 失败，启动器仍会自动释放。用完后记得执行 `colab stop -s <会话名>`，避免空耗算力单元。

```sh
# 轮询申请并在基准结束后保留会话
uv run --no-default-groups autospire --gpu G4,A100 --keep-session bench online trial-02 --rounds 10 --fixed-openings --gpu-telemetry

# 使用终端打印的会话名继续复用，用完后手动释放
uv run --no-default-groups autospire --session <会话名> train R1
colab stop -s <会话名>
```

也可以直接用官方 CLI 手动管理长期会话。启动器只借用 `--session` 指定的会话，不申请替代实例，也不替你释放它。每次执行都会检出指定的 Git 版本。测试、任意命令和文件下载直接用 [Colab CLI](https://github.com/googlecolab/google-colab-cli#commands)。

```sh
colab new -s lab --gpu L4
colab drivemount -s lab /content/drive
uv run --no-default-groups autospire --session lab bench online trial-02 --rounds 10
colab download -s lab /content/autospire/trial-02/benchmark.json ./trial-02.json
colab stop -s lab
```

## 环境与缓存

[准备脚本](../scripts/prepare_colab.sh)可独立运行。`local` 只准备本机，`cpu` 和 `cuda` 用于 VM，并生成可供后续 shell 加载的 `.local/runtime/colab-env.sh`。正常启动时无需手工运行。

```sh
bash scripts/prepare_colab.sh cpu
source .local/runtime/colab-env.sh
uv run --no-sync autospire collect colab-cpu-preflight COLAB-CPU-01 --budget 120
```

挂载 Drive 后，VM 在 `MyDrive/AutoSpire/colab-cache/` 缓存 Python 环境、Rust 扩展与固定版本的引擎源码。可用 `AUTOSPIRE_COLAB_CACHE` 指定其他缓存目录，设为空字符串关闭。uv 每次按锁文件检查依赖，Rust 扩展按源码、资料和 Python ABI 校验并复用。CUDA 模式另做 BF16 运算检查。
