# AutoSpire

| 路径 | 内容 |
|---|---|
| [PyTorch 设备内核](src/kernels/) | 配方模型的打包注意力、SwiGLU、RMSNorm、加权分段嵌入及 MinGRU 扫描。 [数值检查](tests/kernels/) |
| [Python 在线采集与训练](src/autospire/) | [Rust 会话与词表](src/autospire/engine/)、[轨迹采集与资格判定](src/autospire/rollouts/)、[在线训练与本地面板](src/autospire/training/)。 [采集命令](docs/engine.md#在线策略与采集) |
| [Rust 模拟器](vendor/spire-sim/) | v0.114.0 六角色采集与训练。[设备无关的训练批次](specs/rust-training-batches-20261212.md) · [机制审核范围](reports/v114-mechanism-review.md) |
| [STS2 CLI](vendor/sts2-cli/) | 定制 C# 无头引擎与原生回归检查。 [构建与运行](docs/engine.md) |
| [场景与动作 schema](specs/scene-action-schema-20261117/schema.md) | 场景观察、动作与在线轨迹定义。 [领域术语](GLOSSARY.md) |
| [实验结论](reports/rebuild-evidence.md) | 原生行为、失败反例和历史测量的适用范围。 |

## 一条命令启动训练

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 后从仓库根目录统一通过 `autospire` 执行所有操作。纯控制端可加 `--no-default-groups` 跳过 PyTorch 与开发依赖。

```sh
# 本机准备环境并训练
uv run autospire --gpu local train R1

# 按顺序申请 Colab 显卡（配置 .env 后自动走 R2 并跳过 Drive 授权）
uv run --no-default-groups autospire --gpu G4,A100,L4 --max-retries 6 --request-timeout 60 train R1

# 续训、评估、基准、面板与存储管理均共用同一入口
uv run --no-default-groups autospire --gpu L4 resume R1
uv run --no-default-groups autospire storage ls
uv run --no-default-groups autospire dashboard --open
```

Colab 首次使用时运行 `uv tool install google-colab-cli==0.8.1`，再运行 `colab sessions` 登录。[设备选择与 Colab](docs/colab.md#选择训练设备) · [Docker、AutoDL 与一键服务器引导](docs/docker.md) · [R2 存储与在线面板](docs/r2-dashboard.md)

在线训练使用 `autospire train`，每轮采集同种子整局，局外决策用组内 RLOO，战斗决策用单场 GAE。策略、Critic 和后继预测共享同一次主干前向。模型形状和训练参数分别配置。 [训练与恢复](docs/engine.md#同步-rloo-与-gae-训练)

## 开发与验证

直接调用底层 CLI 前可用 `bash scripts/prepare_colab.sh local` 准备本机环境。单独重建模拟器时运行 `python3 vendor/spire-sim/tools/build_campaign.py`，已有完整构建缓存时可加 `--offline`。部署时先运行诊断采集核实原生引擎。 [设备验收与性能](reports/training-batch-validation-20261212.md)

从仓库根目录运行 `uv run --project . --locked python -m pytest -q tests/autospire tests/kernels`。训练与评估默认优先使用 CUDA，未检测到 CUDA 时使用 CPU。可将 `AUTOSPIRE_DEVICE` 设为 `cpu`、`cuda` 或带编号的设备（如 `cuda:1`）。

分层性能测量见 [P0～P6 复测命令与计量口径](reports/training-performance-20261212.md)、[Rust 采集池对照](reports/native-collection-pool-20261213.md)、[单卡规模实验](reports/training-scale-20261213.md)、[采样与历史准备对照](reports/actor-pipeline-20261213.md)、[CUDA 第一轮验收](reports/cuda-end-to-end-training-20261213.md)、[第二轮 L4 对照与跨设备恢复验证](reports/cuda-end-to-end-training-round2-20261213.md)、[第三轮 L4 同机对照与析构修复](reports/cuda-end-to-end-training-round3-20261213.md)和[第四轮 L4 同机对照与验收缺口](reports/cuda-end-to-end-training-round4-20261213.md)。12 vCPU L4 第四轮使用 `AUTOSPIRE_SETTLE_WORKERS=2`，保留通用默认配置。

Rust 原生测试使用 `python3 vendor/spire-sim/tools/build_campaign.py --test`。C# 引擎保留独立的规则对拍与 Protobuf 回执检查。 [原生检查](docs/engine.md#原生检查) · [原版审计](specs/scene-action-schema-20261117/native-audit/README.md)


## PyTorch 训练

构建 Rust 模拟器后，在仓库根目录运行以下命令。训练与基准共用 [项目默认配置](configs/autospire.yaml)。[scene-l12-d256](configs/models/scene-l12-d256.yaml) 是宽度 256 的 12 层六角色模型，按当前 4,909 行实体词表和 330 个敌招计算，训练参数约 27.03M，单角色激活约 16.67M。用 `autospire model-info --vocabulary-from <检查点目录>` 核对具体实验。 [Rust 训练边界](docs/engine.md#rust-训练边界) · [CLI 配置](docs/engine.md#命令配置)

```sh
uv sync --locked
uv run --project . --locked autospire model-info
uv run --project . --locked --extra preview autospire preview --open
uv run --project . --locked autospire train scene-l12-d256
```

项目锁定 CPython 3.14.10t。默认示例写入 `.local/runs/train/scene-l12-d256`。新训会保护已有检查点。原生词表身份、动作权重和优化器状态已更新，旧实验请保留在原目录，新训练使用新的运行名。续训请用 `uv run --locked autospire resume scene-l12-d256`，自动读取原实验的配置。 [运行目录](docs/engine.md#运行目录)

[六角色训练配置](configs/training/rloo-all-characters.yaml)每轮采集 32 个开局各 4 局，并发上限 128，目标批宽 64。默认按课程自适应分配角色，每 128 轮用相同的 64 个留出种子评估六个角色，共 384 局。Rich 终端显示轮次和进度，实验目录下的 `events.jsonl` 是权威事件日志，本地零依赖 Web 面板通过 `autospire dashboard` 增量直读。 [训练配置和本地面板](docs/engine.md#同步-rloo-与-gae-训练)

Rust 模拟器提供[设备无关的训练批次](specs/rust-training-batches-20261212.md)。在线采样与训练重算共享轨迹中的数值输入。PyTorch 根据 `trainingMemoryBudgetMiB` 规划历史批和场景批。 [训练配置](docs/engine.md#同步-rloo-与-gae-训练)

旧实验的历史测量口径与迁移验收见 [迁移验收记录](reports/python-mlx-migration-20261123.md) 与 [本地实验历史结论](reports/local-experiment-conclusions-20261201.md)。
