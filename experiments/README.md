# 实验脚本

`experiments/` 保存模型设计、回放重写和性能对照的实验。它们使用固定来源、冻结快照或当时的本地诊断结果，参数和路径可能绑定某次实验。运行前先读脚本及对应的 `.scratch/` 记录，确认输入仍在、源码布局与冻结快照一致，并为新结果选择独立目录。旧快照不会随源码目录调整自动迁移。

日常使用的工具放在 `scripts/`：`data/` 维护数据，`diagnostics/` 检查环境，`benchmarks/` 测量当前回放实现。训练和回放入口分别是 `scripts/train.py`、`scripts/replay.py`。

从仓库根目录通过 `uv run --project . python <脚本路径>` 运行。模型实验通过 `model-architecture/samples.py` 读取 `tests/fixtures/protocol/` 中的观察样例，拟合结果写入 `.local/experiments/model-architecture/`。它们衡量样例拟合和历史信息的使用情况，不能用来判断游戏水平。

历史实验的证据说明保留在 `.scratch/`，大型输入、冻结环境和运行输出留在 `.local/` 或原证据目录。不要用新结果覆盖已记录的基线。
