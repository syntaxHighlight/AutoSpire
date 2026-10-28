# 训练与验证

完成[环境准备](setup.md)和[预处理](preprocessing.md)后，在项目根运行。当前唯一配置是 [flow-iql.yaml](../../configs/train/flow-iql.yaml)，需要 Apple Silicon 上的 MLX 0.32.4。原生 GDN 训练使用 `runtime.device: gpu`；CPU 可用于数据处理和不执行 GDN 的诊断。

先设置数据、输出目录和原生引擎路径。新的模型从头训练，旧 Torch 检查点不能用于续训；已有回放、确定性数组和认证转移可继续复用。

```sh
# 查看当前完整模型参数；不训练
uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --analyze
# 检查配置、数据与阶段计划
uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --dry-run
# 启动 BC → MC → IQL
uv run --project . python -m cli.train --config configs/train/flow-iql.yaml
# 从最近成功提交的更新继续
uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --resume latest
# 同一检查点执行开发集与原生游戏验证
uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --evaluate --checkpoint latest
# 最长完整轨迹的实际更新资源测量；不保存训练权重
uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --measure
```

临时配置用 `--set canonical.path=value`，如 `--set runtime.precision=fp32`；未知字段会报错。配置结构和恢复约束见[参考](../reference/training.md)。可选的数据 JIT 使用 `uv sync --extra data-jit`；不需要该加速时设 `training.loader.jit: off`。

## 预算与精度

默认实体／Flow 宽 192，Trace 宽 768，4 个摘要 query，GDN 一层共享执行四次。历史预算按事件计数：T 个决策对应 2T−1 个训练位置，单轨迹超过微批预算仍保持完整。`model.limits.decisions` 限制决策数，不能拿 token 预算代替。

初始微批设为最多 4 条轨迹、2048 个事件位置；8192 位置尚未在 24 GiB 设备上验收。
`training.batching` 控制完整轨迹组批，`training.accumulation` 控制每次更新的数据量；`runtime.scene_batching` 控制一次场景编码的场景数和实体槽。减小微批不能保证最长单条轨迹也能容纳。实际资源限制与已测范围见[MLX 资源验收](../validation/mlx-resources.md)。

`runtime.precision` 可选 FP32 或 BF16，模型参数随设置转换。GDN 记忆保持 FP32；不要将 BF16 理解为保留一份 FP32 主权重的 autocast。`runtime.recompute` 与 GDN chunk 大小控制重算／分块。`runtime.compile.enabled` 只允许显式 `mx.compile`，不表示整个训练器已被编译。

## 指标、保存与两种验证

开发集按相同种子分组留出；游戏种子与训练来源隔离。每个训练阶段结束做开发集验证，全部阶段完成后按配置做游戏验证，也可独立运行 `--evaluate`。旧模仿训练器的每轮分段评估选项已移除。

Trackio 沿用同一个看板。BC/MC/IQL 的 loss、学习率、梯度、提交状态和有效数据计数分别记录。带噪 endpoint 准确率不等于真实完整动作准确率；集合指标只在有对应样本时出现。原生游戏单列胜率、进度、超时与引擎错误。参数统计区分完整在线模型、当前可训练部分和 EMA 目标。

检查点使用 `flow-iql-latest.safetensors`，包含优化器、完整目标、随机状态和已提交更新位置。内存保护、异常和中断只从成功提交边界恢复。新实验使用独立输出目录，勿覆盖历史产物。

## 查看模型

```sh
uv run --project . --extra inspect python -m cli.train --config configs/train/flow-iql.yaml --inspect
uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --inspect --export-only
```

Netron 的 `ArchitectureOverview` 是模块示意，`FixedMLXForward` 是固定样本的原生 MLX 延迟算子图。原生 DOT 同目录保存；ONNX JSON 仅用作查看容器，不是可执行 ONNX。融合内核内部、反向、优化器和在线提交不在该视图中。算子图需要 GPU 执行小样本；`--inspect-view modules` 只输出结构概览。
