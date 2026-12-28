# AutoSpire

面向《杀戮尖塔 2》（*Slay the Spire 2*, `v0.115.0`）的高性能在线强化学习训练、离线软标签预热、评估与实机观战框架。

```mermaid
flowchart LR
    Sim["Rust 原生模拟器<br/>(vendor/spire-sim · 6 角色)"] -->|"零 JSON 稀疏张量"| Actor["BF16 CUDA Graph Actor<br/>(无状态纯马尔可夫策略 + 异步攒批 Critic 估值)"]
    Actor -->|"整轮轨迹 + logP + 4 头 q1..q4"| Learner["同步 RLOO + 战斗 GAE<br/>(统一 StaticMoEBranch · 4 头特权 Critic · Muon)"]
    Learner -->|"autospire-checkpoint-v6"| Store["本地 / R2 / S3 存储<br/>(Dashboard & 跨机续训)"]
    Bootstrap["离线软标签预热<br/>(autospire-bootstrap-v1)"] -->|"--init-from 热启"| Store
    Store -->|"最新权重"| Play["autospire play<br/>(实机推理与观战服务)"]
    Play <-->|"HTTP / JSONL"| Mod["tools/sts2-bridge<br/>(LiveMod & 无头对拍)"]
```

## 文档导航

| 文档 | 内容 |
| --- | --- |
| [系统架构](docs/architecture.md) | V4 统一 `StaticMoEBranch`、共享条件化 `ActionHead`、采样期异步 Critic 估值、Rust 零 JSON 边界与 CUDA BF16 Fail-Fast 单栈 |
| [训练与运维指南](docs/training-guide.md) | V4 默认档位、`export-bootstrap` / `bootstrap` 离线预热与 `--init-from` 接力、完整 CLI 速查、YAML 配置与诊断指标解读 |
| [长期训练实验记录](docs/experiments.md) | 主线长跑实验的版本边界（`v0.114.0 -> v0.115.0`）、阶段评估与续训记录 |
| [关键问题与工程教训](docs/lessons-learned.md) | 演进过程中沉淀的游戏边界、模型架构、CUDA 性能与运维教训 |
| [本机与 Colab 训练](docs/colab.md) | Colab GPU 抢占、跨机恢复与远端训练工作流 |
| [Docker 与服务器部署](docs/docker.md) | 独立 GPU 服务器容器化部署与环境配置 |
| [R2 存储与在线面板](docs/r2-dashboard.md) | S3/R2 检查点同步、实时监控与在线 Dashboard 部署 |
| [性能剖析](docs/profiling.md) | `bench online` 吞吐基准、NVTX、CUDA 显存快照与 CPU 采样 |
| [架构决策记录（ADR）](docs/adr/) | 关键算法与系统边界的长期设计决策（含 [ADR-0005 V4 简化架构](docs/adr/0005-v4-simplified-architecture.md)） |
| [领域术语表](GLOSSARY.md) | 场景观察、嵌入配方、`StaticMoEBranch`、`autospire-bootstrap-v1` 与采样期异步 Critic 估值术语 |
| [原版 DLL 桥接](tools/sts2-bridge/README.md) | 零 NuGet / 零 Protobuf 的 `sts2.dll` 静态目录导出、无头对拍与实机观战 Mod |

## 快速开始

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 后，从仓库根目录统一通过 `autospire` 执行所有操作。纯控制端可加 `--no-default-groups` 跳过 PyTorch 与开发依赖。

```sh
# 同步锁定依赖（锁定 CPython 3.14t）
uv sync --locked

# 查看 V4 模型参数量（scene-l8-d256-v4：不含词表总参 ~35.1M / 激活参 ~12.4M）与结构 JSON
uv run --project . --locked autospire model-info
uv run --project . --locked autospire preview

# 本机训练与续训（默认 V4 主力档位：scene-l8-d256-v4.yaml + rloo-64x4-g4-v4.yaml）
uv run autospire train R1 --gpu local
uv run autospire resume R1 --gpu local --rounds 8192

# 离线软标签预热（autospire-bootstrap-v1）并无缝接力在线 RL
uv run autospire export-bootstrap v4-corpus --teacher <ckpt-or-exp> --storage s3://autospire
uv run autospire bootstrap v4-bs --dataset v4-corpus --epochs 2 --init-curriculum-ascension 4 --storage s3://autospire
uv run autospire train v4-rl --init-from v4-bs --storage s3://autospire

# 申请 Colab GPU 训练（配置 .env 后自动走 S3/R2）
uv run --no-default-groups autospire train R1 --gpu G4,A100,L4 --max-retries 6 --request-timeout 60

# 评估、存储监控与本地面板
uv run --no-default-groups autospire eval R1 --count 32 --greedy
uv run --no-default-groups autospire storage ls
uv run --no-default-groups autospire storage watch R1 --storage s3://autospire
uv run --no-default-groups autospire dashboard --open

# 启动本地实机推理与人类观战服务（配合 tools/sts2-bridge/Sts2Bridge.LiveMod）
uv run --project . --locked autospire play R1 --host 127.0.0.1 --port 8765
```

## 开发与验证

```sh
# 1. 构建 Rust 原生扩展，并运行模拟器 Rust 单测
python3 vendor/spire-sim/tools/build_campaign.py --python "$PWD/.venv/bin/python"
python3 vendor/spire-sim/tools/build_campaign.py --test

# 2. 运行 Python 与算子测试、Lint 和类型检查
uv run --project . --locked python -m pytest -q tests/autospire tests/kernels
uv run --project . --locked ruff check
uv run --project . --locked ty check

# 3. 轻量诊断采集冒烟
uv run --project . --locked autospire collect smoke-01 EXAMPLE-SEED --budget 120

# 4. （可选，仅本地对拍/实机观战需要）构建 C# 桥接
tools/sts2-bridge/setup.sh
dotnet build -c Release tools/sts2-bridge/Sts2Bridge.sln
```

## 致谢（Acknowledgments）

AutoSpire 的构建离不开以下项目与社区的启发和支持：

- **[tfriedel/spire-mentor](https://github.com/tfriedel/spire-mentor)**：提供了高质量的 Rust《杀戮尖塔 2》模拟器上游内核，`vendor/spire-sim` 在其基础上通过补丁维护训练与观测契约。
- **历史 `sts2-cli` 项目**：在项目早期为无头对拍与 `GodotStubs` 宿主加载提供了重要思路参考；现已退役并由精简的 `tools/sts2-bridge/` 取代。
- **Mega Crit**：创作了《杀戮尖塔 2》（*Slay the Spire 2*）。
- **开源生态**：PyTorch、Triton、Liger-Kernel、PyO3、Rust、.NET、uv 与 ECharts。
