# AutoSpire

| 路径 | 内容 |
|---|---|
| [MLX／Metal 内核](src/kernels/) | 自研算子、Metal 源码和数值参考。 [数值检查](tests/kernels/) |
| [Python 在线采集与训练](src/autospire/) | [C# 引擎连接](src/autospire/engine/)、[轨迹采集与归档](src/autospire/rollouts/)、[在线训练与离线回放](src/autospire/training/)。 [采集命令](docs/engine.md#在线策略与采集) |
| [STS2 CLI](vendor/sts2-cli/) | 定制 C# 源码与原生回归检查。 [构建与运行](docs/engine.md) |
| [场景与动作 schema](specs/scene-action-schema-20261117/schema.md) | [首版训练观察及覆盖结论](issues/schema-017.md)、完整动作、执行回执及在线轨迹定义。 [类型声明](specs/scene-action-schema-20261117/schema.d.ts) · [领域术语](GLOSSARY.md) |
| [实验结论](reports/rebuild-evidence.md) | 原生行为、失败反例和历史测量的适用范围。 |

在线训练统一使用 Python 的 `autospire-model train`，以原生终局和分幕进度做整局 RLOO。模型形状和训练参数分别配置。 [训练与恢复](docs/engine.md#整局-rloo-训练)

在 Apple Silicon 的 Python 环境中安装 MLX、NumPy 和 pytest 后，运行 `PYTHONPATH=src python -m pytest -q tests/kernels`。历史内核检查使用 MLX 0.32.4。

稀疏 attention 和布局参考分别用 `PYTHONPATH=src python tests/kernels/check_sparse_attention.py` 和同命令的 `--metadata-only` 检查。Packed causal attention 读取 MLX 0.32.4 随附的 Steel 头文件。

`tests/schema/` 中的 Node 脚本用于原生行为审计和迁移对照。 [场景策略与历史规格](specs/scene-policy-20261120.md)


## Python MLX 训练

在仓库根目录运行。先构建 C# 引擎并准备本地 .NET 运行时。首次同步依赖需要 Rust 工具链来构建 `orjson`，uv 使用用户级默认缓存。下面的命令使用当前的 RLOO + Critic 配置。 [引擎准备](docs/engine.md#构建与执行)

```sh
uv sync --locked
uv run --project . --locked --extra preview autospire-model preview configs/models/scene-20m-mingru-critic.yaml --open
uv run --project . --locked autospire-model train \
  configs/models/scene-20m-mingru-critic.yaml configs/training/rloo-critic.yaml \
  py-rloo-critic-scene-prefix
```

项目锁定 CPython 3.14.10t，训练使用 Apple Silicon 与 Metal。示例写入 `.local/runs/train/py-rloo-critic-scene-prefix`。首次运行 RLOO 时使用独立实验目录，从新的优化器状态开始。用相同配置重跑同一 RLOO 实验可恢复最近完整检查点。 [运行目录](docs/engine.md#运行目录)

[256 局配置](configs/training/rloo-local-256.yaml)每轮采集 16 个开局，使用最多 24 个 C# 引擎。Rich 终端显示轮次和进度，实验目录下的 `events.jsonl` 可供脚本读取，Trackio 0.28.0 在训练进程内默认写入 `.local/trackio` 下的 SQLite 数据库。 [训练配置和本地面板](docs/engine.md#整局-rloo-训练)

引擎向 Python 策略发布嵌入配方、合法动作路由和已确认回执。在线采样与训练共享轨迹持有的数值输入。显式采集由 C# 将精确公开观察、实际动作见证和策略配方写入归档。 [配方契约](specs/typed-decision-embedding-20261129.md)

Swift 与 Python 的历史实测与数值审计见 [迁移验收记录](reports/python-mlx-migration-20261123.md)。

旧实验的主要数字和测量口径见 [本地实验历史结论](reports/local-experiment-conclusions-20261201.md)。历史文档中的旧 `.local` 路径用于标识测量来源。

Python 模型使用编译的 SwiGLU 场景主干、Metal 加权分段嵌入和融合 FP32 MinGRU。训练按 `trainingMemoryBudgetMiB` 解算历史批和场景批。常用配置给估算 MLX 活跃峰值预留 12 GiB，在约 16 GiB 的总内存目标下给主机数据、缓存和引擎留出 4 GiB。 [训练配置](docs/engine.md#整局-rloo-训练)
