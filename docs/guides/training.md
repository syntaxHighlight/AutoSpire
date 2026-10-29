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
# 从最近完整磁盘检查点继续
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
GPU 运行默认设置 `runtime.cache_limit_gib: 2`，限制 MLX 为后续复用保留的闲置缓冲区。可用 `--set runtime.cache_limit_gib=4` 调整，`0` 禁用闲置缓存；这不是模型活跃内存上限或编译内核缓存上限，也不替代进程内存保护。改变该预算可以继续使用原检查点。之前短基准同样使用 2 GiB，但旧训练入口未设置预算，不能直接用短基准的缓存占用代表旧训练配置。

2026-10-29 的[正常入口短对照](../validation/evidence/allocator-cache-budget.json)使用相同种子与前八次真实 BC 更新、BF16/global 编译，共 36,161 个决策。原生默认缓存预算约 22.8 GiB，改为 2 GiB 后，更新耗时合计 123.30→115.83 秒，采样进程 footprint 最高 20.36→5.67 GiB，内存保护清理 2→0 次；MLX 活跃分配峰值约 1.65 GiB，两组最终 Python traces 均为 296。单次顺序配对不能保证持续提速，不代表 joint 或完整 epoch；BF16 权重不逐位相同，最大参数绝对差 4.84e-5，逐更新 loss 最大绝对差 2.19e-5。
`training.batching` 控制完整轨迹组批，`training.accumulation` 控制每次更新的数据量；`runtime.scene_batching` 控制一次场景编码的场景数和实体槽。减小微批不能保证最长单条轨迹也能容纳。实际资源限制与已测范围见[MLX 资源验收](../validation/mlx-resources.md)。

`runtime.precision` 选择主体计算的 FP32 或 BF16，权重、优化器状态与 EMA 均保留 FP32。BF16 模式使用可微转换执行主要矩阵计算，Q/V 读出、GDN 记忆与门控、损失和梯度累积使用 FP32；它不是通用 autocast，也没有独立的失效缓存。`runtime.recompute` 与 GDN chunk 大小控制重算／分块。`runtime.compile.mode` 选择 `off`、`modules` 或 `global`，默认 `off`。模块模式通过 `runtime.compile.modules` 指定 `scene,trace,flow` 的子集。训练时，编译边界覆盖有界计算块及其原生自动微分，外层 Python 调度 Scene／Flow 分组和 GDN 事件块；`global` 启用全部这些边界，不把完整长轨迹展开为一张编译图。输入整理、指标读取与优化器／EMA 提交在图外。在线 `global` 先完成 Scene 编码，再编译历史与 Flow 的数值计算。编译函数复用 MLX 进程内缓存，不承诺重启后免编译。

Scene 的字段与关系使用一个原生 VJP 边界，复用 MLX 算子，仅将规则实体表示、query 与掩码送入 Scene 核心编译；稀疏字段长度的组合不进入编译缓存。Flow 的局部输入仍按形状分组，索引、掩码和噪声作为数组传入；局部形状或数据类型变化仍可能生成新图。完整轨迹不因编译而补到 2 的幂次，GDN 仅补齐尾块。同一局部形状下增加组数或事件块数，复用对应调用。反向按事件块倒序传递记忆与卷积状态梯度，保留完整历史学习；MC 冻结主干时跳过该部分反向。阶段切换或修改计算精度、GDN 分块／重算设置会清除当前模型的编译入口。资源测量报告中的 `traces` 是 Python 图追踪次数，`trace_seconds` 不包含 Metal 编译和执行时间。

编译训练保留块边界输入，反向用原生 VJP 重算块内运算；`recompute=false` 仅关闭 `off` 路径的 checkpoint 重算，不取消编译训练的块内重算。拼接、索引路由及损失汇总留在编译块之外，不依赖整条轨迹长度的编译缓存。

训练的块边界使用 MLX 原生异步求值，使 CPU 构图与 GPU 执行重叠；每个微批完成后及参数更新前仍同步求值，保留有限值检查和完整梯度。公开特征计算保留同步路径，以支持外层自动微分。异步提交不改变参数、随机流或 EMA 的提交时机。

同日的[跨轨迹对照](../validation/evidence/mixed-compile-optimization.json)依次输入 44、55、57、1,394 决策轨迹，重复三轮，共 12 次完整更新。相同初始权重、优化器和 EMA 下，异步调度相对有界同步版本的 BC／joint 总吞吐提高约 8.3%／5.4%；MLX 分配峰值从 1.34／1.42 GiB 增至 1.55／1.64 GiB。BF16 更新差异与同步重复运行的数值波动比较记录在证据中，不承诺逐字节一致。128 事件块在该样本上略快，但没有覆盖 32 决策以下的额外填充成本，默认仍为 64。扩大 Scene 小容量桶的形状模拟收益有限，本轮未改变 Scene／Flow 分桶。

2026-10-29 的[有界编译对照](../validation/evidence/bounded-compile-performance.json)在 M4 Pro、BF16、四次共享循环下重复同一条 1,394 决策轨迹：`global` 的 BC／joint 完整更新稳态中位耗时为 3.43／3.79 秒，关闭编译为 6.27／6.56 秒；MLX 分配峰值为 1.31／1.40 GiB，关闭时为 11.31／11.38 GiB。44 决策短轨迹收益较小，首次编译更慢，部分组合峰值内存更高。该结果不代表混合轨迹整轮训练的平均吞吐，也不包含游戏质量评估；默认仍关闭编译。

使用 `--set training.stages.mc_epochs=0` 可以跳过 MC；此时只要求认证 TD 转移，不要求完整 MC 回报轨迹。默认仍保留一轮 MC，短对照不足以证明其游戏质量收益。

更新失败时终止并保留最近完整磁盘检查点，不保存可能部分修改的内存状态。恢复会重跑上次保存后的更新；保存间隔由 `checkpoint.every_updates` 决定。正常安全边界上的中断、内存保护和更新后的日志失败仍可保存已完成进展。

## 指标、保存与两种验证

开发集按相同种子分组留出；游戏种子与训练来源隔离。每个训练阶段结束做开发集验证，全部阶段完成后按配置做游戏验证，也可独立运行 `--evaluate`。旧模仿训练器的每轮分段评估选项已移除。

Trackio 沿用同一个看板。BC/MC/IQL 的 loss、学习率、梯度、提交状态和有效数据计数分别记录。带噪 endpoint 准确率不等于真实完整动作准确率；集合指标只在有对应样本时出现。原生游戏单列胜率、进度、超时与引擎错误。参数统计区分完整在线模型、当前可训练部分和 EMA 目标。

每次成功更新在 System Metrics 的 `compile/` 下报告 `python_traces`、`new_python_traces`、`python_trace_seconds` 和 `new_python_trace_seconds`，同时提供总量与固定 `scene/trace/flow/global` 分组，共 20 项。它们合计在线模型与 EMA 目标已有 execution report 的计数；没有启用编译时为零。累计量只覆盖当前保留的编译入口，阶段切换、运行时设置失效或进程恢复后可能下降；每次更新在阶段准备完成后重新取前后差值，增量不包含更新外的开发验证。耗时只覆盖 Python 图追踪，不包含 Metal 编译和执行，计数也不代表实际 Metal library／pipeline 数。监控只读取 Host 元数据，不扫描数组、不额外同步 GPU 或重建编译对象。`resources/mlx_cache_bytes` 表示未使用但尚未归还系统分配器的 buffer 缓存，与编译内核缓存不同。

检查点使用 `flow-iql-latest.safetensors`，包含优化器、完整目标、随机状态和已提交更新位置。内存保护、异常和中断只从成功提交边界恢复。新实验使用独立输出目录，勿覆盖历史产物。

## 查看模型

```sh
uv run --project . --extra inspect python -m cli.train --config configs/train/flow-iql.yaml --inspect
uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --inspect --export-only
```

Netron 的 `ArchitectureOverview` 是模块示意，`FixedMLXForward` 是固定样本的原生 MLX 延迟算子图。原生 DOT 同目录保存；ONNX JSON 仅用作查看容器，不是可执行 ONNX。融合内核内部、反向、优化器和在线提交不在该视图中。算子图需要 GPU 执行小样本；`--inspect-view modules` 只输出结构概览。
