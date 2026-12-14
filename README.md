# AutoSpire

| 路径 | 内容 |
|---|---|
| [PyTorch 设备内核](src/kernels/) | 配方模型的打包注意力、SwiGLU、RMSNorm、加权分段嵌入及 MinGRU 扫描。 [数值检查](tests/kernels/) |
| [Python 在线采集与训练](src/autospire/) | [Rust 会话与词表](src/autospire/engine/)、[轨迹采集与资格判定](src/autospire/rollouts/)、[在线训练与本地面板](src/autospire/training/)。 [采集命令](docs/engine.md#在线策略与采集) |
| [Rust 模拟器](vendor/spire-sim/) | v0.114.0 六角色采集与训练。[设备无关的训练批次](specs/rust-training-batches-20261212.md) · [机制审核范围](reports/v114-mechanism-review.md) |
| [STS2 CLI](vendor/sts2-cli/) | 定制 C# 无头引擎与原生回归检查。 [构建与运行](docs/engine.md) |
| [场景与动作 schema](specs/scene-action-schema-20261117/schema.md) | 场景观察、动作与在线轨迹定义。 [领域术语](GLOSSARY.md) |
| [实验结论](reports/rebuild-evidence.md) | 原生行为、失败反例和历史测量的适用范围。 |

先运行 `python3 vendor/spire-sim/tools/build_campaign.py` 构建主线模拟器。更新模拟器或版本资料后重新构建。已有完整构建缓存时可加 `--offline`。本次词表和动作语义改变，旧检查点需要重新训练。[设备验收与性能](reports/training-batch-validation-20261212.md)

在线训练使用 Python 的 `autospire train`，以原生终局和分幕进度做整局 RLOO（HL-Gauss 特权 Critic、双时间尺度逐决策信用、分域熵正则与 PPO 裁剪，Moonlight Muon + 伴随 AdamW）。模型形状和训练参数分别配置。 [训练与恢复](docs/engine.md#整局-rloo-训练)

在 Colab 或其他机器部署时，先运行诊断采集核实原生引擎，随后启用 GPU 训练与跨会话检查点。 [Colab 与跨机训练](docs/colab.md)

在可使用 Metal 的 Apple Silicon 会话中，从仓库根目录运行 `uv run --project . --locked python -m pytest -q tests/kernels` 和 `uv run --project . --locked python -m pytest -q tests/autospire`。使用 `AUTOSPIRE_DEVICE=cpu`、`mps` 或 `cuda` 选择设备。

分层性能测量见 [P0～P6 复测命令与计量口径](reports/training-performance-20261212.md)、[Rust 采集池对照](reports/native-collection-pool-20261213.md)、[单卡规模实验](reports/training-scale-20261213.md)、[采样与历史准备对照](reports/actor-pipeline-20261213.md)、[CUDA 第一轮验收](reports/cuda-end-to-end-training-20261213.md)、[第二轮 L4 对照与 Metal 恢复验证](reports/cuda-end-to-end-training-round2-20261213.md)、[第三轮 L4 同机对照、析构修复与 Metal 回归](reports/cuda-end-to-end-training-round3-20261213.md)和[第四轮 L4 同机对照与验收缺口](reports/cuda-end-to-end-training-round4-20261213.md)。12 vCPU L4 第四轮使用 `AUTOSPIRE_SETTLE_WORKERS=2`，保留通用默认配置。

Rust 原生测试使用 `python3 vendor/spire-sim/tools/build_campaign.py --test`。C# 引擎保留独立的规则对拍与 Protobuf 回执检查。 [原生检查](docs/engine.md#原生检查) · [原版审计](specs/scene-action-schema-20261117/native-audit/README.md)


## Python MLX 训练

在仓库根目录运行。在线训练需要先构建 C# 引擎并准备本地 .NET 运行时，uv 使用用户级默认缓存。下面的命令从 [configs/autospire.yaml](configs/autospire.yaml) 读取默认配置（[scene-20m-mingru-critic.yaml](configs/models/scene-20m-mingru-critic.yaml) 与 [rloo-all-characters.yaml](configs/training/rloo-all-characters.yaml)）。 [引擎准备](docs/engine.md#构建与执行) · [CLI 配置](docs/engine.md#命令配置)

```sh
uv sync --locked
uv run --project . --locked autospire model-info
uv run --project . --locked --extra preview autospire preview --open
uv run --project . --locked autospire train py-rloo-all-characters
```

项目锁定 CPython 3.14.10t，本地训练使用 Apple Silicon 与 Metal。默认示例写入 `.local/runs/train/py-rloo-all-characters`。首次运行 RLOO 时使用独立实验目录，从新的优化器状态开始。用兼容的模型结构、优化器与词表重跑同一实验目录可从最近完整检查点恢复。 [运行目录](docs/engine.md#运行目录)

[五角色训练配置](configs/training/rloo-all-characters.yaml)每轮采集 16 个开局×4 局，使用 28 个 C# 引擎。Rich 终端显示轮次和进度，实验目录下的 `events.jsonl` 是权威事件日志，本地零依赖 Web 面板通过 `autospire dashboard` 增量直读。 [训练配置和本地面板](docs/engine.md#整局-rloo-训练)

引擎通过 `--protobuf --public-decisions` 向 Python 策略发布嵌入配方、合法动作路由、已确认回执与特权 Critic 输入。在线采样与训练共享轨迹持有的数值输入。 [配方契约](specs/typed-decision-embedding-20261129.md)

Python 模型使用编译的 SwiGLU 场景主干、Metal 加权分段嵌入和融合 FP32 MinGRU。训练按 `trainingMemoryBudgetMiB` 解算历史批和场景批，CUDA 默认取设备显存的 70%，上限 16 GiB，CPU 和 Metal 默认 12 GiB。 [训练配置](docs/engine.md#整局-rloo-训练)

旧实验的历史测量口径与迁移验收见 [迁移验收记录](reports/python-mlx-migration-20261123.md) 与 [本地实验历史结论](reports/local-experiment-conclusions-20261201.md)。
