# AutoSpire

| 路径 | 内容 |
|---|---|
| [MLX／Metal 内核](src/kernels/) | 自研算子、Metal 源码和数值参考。 [数值检查](tests/kernels/) |
| [Swift 采集与训练](swift/) | 直接运行 C# 引擎，构造场景与合法动作、归档真实轨迹，并用 MLX Swift 训练。 [运行命令](docs/engine.md#在线策略与采集) |
| [结构差分](swift/Sources/AutoSpireCore/StructuralDiff.swift) · [记录嵌入](swift/Sources/AutoSpireModel/RecordEmbedding.swift) | 比较结构或按稳定键对齐的行。将有类型的稀疏记录批量转为 MLX 向量和字段掩码。 |
| [STS2 CLI](vendor/sts2-cli/) | 定制 C# 源码与原生回归检查。 [构建与运行](docs/engine.md) |
| [场景与动作 schema](specs/scene-action-schema-20261117/schema.md) | [首版训练观察及覆盖结论](issues/schema-017.md)、完整动作、执行回执及在线轨迹定义。 [类型声明](specs/scene-action-schema-20261117/schema.d.ts) · [领域术语](GLOSSARY.md) |
| [实验结论](reports/rebuild-evidence.md) | 原生行为、失败反例和历史测量的适用范围。 |

Swift 采集和模型的检验入口是 `swift test --package-path swift`。模型测试使用 Swift 6.3、Apple Silicon 和 Xcode 的 Metal 工具链。采集器 `autospire` 与 MLX 模型工具 `autospire-model` 是同一包里的两个可执行目标。

`autospire-model train` 用原生终局和分幕进度做在线整局 GRPO。模型形状和训练参数分别在 JSON 中配置。[训练命令和恢复方式](docs/engine.md#整局-grpo-训练)

在 Apple Silicon 的 Python 环境中安装 MLX、NumPy 和 pytest 后，运行 `PYTHONPATH=src python -m pytest -q tests/kernels`。历史内核检查使用 MLX 0.32.4。

稀疏 attention 和布局参考分别用 `PYTHONPATH=src python tests/kernels/check_sparse_attention.py` 和同命令的 `--metadata-only` 检查。Packed causal attention 读取 MLX 0.32.4 随附的 Steel 头文件。

`tests/schema/` 中的 Node 脚本用于原生行为审计和迁移对照。[Swift 迁移规格](specs/node-to-swift-20261120.md) · [场景策略与历史规格](specs/scene-policy-20261120.md)


## Python MLX 迁移验证

Python 入口已接通 C# 采集、归档回放、在线 GRPO 和原子检查点。切换验收进度见 [迁移规格](specs/python-mlx-migration-20261123.md)。

```sh
uv sync --locked
uv run --locked autospire --help
uv run --locked autospire-model --help
uv run --locked autospire-model train configs/models/scene-20m-gru.json configs/training/grpo-local-48.json .local/experiments/py-grpo
```

项目锁定 CPython 3.14.10t。训练和设备验证使用 Apple Silicon 与 Metal，引擎构建仍按 [原生引擎文档](docs/engine.md) 准备。

[256 局性能配置](configs/training/grpo-local-256.json)使用最多 32 个 C# 引擎和独立的局后准备队列，该单组规模尚未通过完整更新验收。正常 Python 训练只在来源/执行边界核对原生证据与资格，提交前检查数值状态；不做对象内存计费、全时间线重放或行为 logP 重评分审计。给 `train` 加上 `--debug-validation` 可启用历史/输入深校验与行为概率审计，结果另行标记。

[C# 二进制列配置](configs/training/grpo-local-48-native-columns.json)显式启用 `nativeModelColumns`：引擎从真实公开决策生成数值列，经现有 IPC 交给只读 NumPy 视图，不增加 Rust 中转或共享内存。已通过真实逐位对照、48 槽提交和恢复；本机整轮尚无净收益，日常配置继续使用 Python 准备。[实测范围与成本](reports/model-input-pipeline-20261124.md#c-源端二进制列生产接入2026-11-25)

现阶段保留 Swift 正式入口，实测差距与数值审计见 [迁移验收记录](reports/python-mlx-migration-20261123.md)。

Python 模型输入准备与数值执行的本轮优化见[实施规格](specs/model-input-pipeline-20261124.md)和[验收记录](reports/model-input-pipeline-20261124.md)。已提供 [8 GiB 实验配置](configs/training/grpo-local-48-8g-experimental.json)，常用配置继续采用已验证的 1.5 GiB 激活估算；主机准备、MLX 实际内存及完整进程占用分别计量。`sceneExecution` 可选择 eager 或紧桶编译，默认 eager；Numba 字段准备由 `cpu-jit` extra 显式启用。
