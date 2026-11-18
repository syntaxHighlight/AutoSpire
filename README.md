# AutoSpire

| 路径 | 内容 |
|---|---|
| [MLX／Metal 内核](src/kernels/) | 自研算子、Metal 源码和数值参考。 [数值检查](tests/kernels/) |
| [STS2 CLI](vendor/sts2-cli/) | 定制 C# 源码与原生回归检查。 [构建与运行](docs/engine.md) |
| [场景与动作 schema](specs/scene-action-schema-20261117/schema.md) | 公开观察、完整动作、执行回执及在线轨迹定义。 [类型声明](specs/scene-action-schema-20261117/schema.d.ts) · [领域术语](GLOSSARY.md) |
| [实验结论](reports/rebuild-evidence.md) | 原生行为、失败反例和历史测量的适用范围。 |

在 Apple Silicon 的 Python 环境中安装 MLX、NumPy 和 pytest 后，运行 `PYTHONPATH=src python -m pytest -q tests/kernels`。历史内核检查使用 MLX 0.32.4。动作前缀探针执行 `node tests/schema/action-prefix.mjs`。

稀疏 attention 和布局参考分别用 `PYTHONPATH=src python tests/kernels/check_sparse_attention.py` 和同命令的 `--metadata-only` 检查。Packed causal attention 读取 MLX 0.32.4 随附的 Steel 头文件。
