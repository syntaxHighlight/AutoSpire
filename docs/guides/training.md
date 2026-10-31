# 训练与验证

完成[环境准备](setup.md)和[预处理](preprocessing.md)后，在项目根运行下列命令。日常训练使用 [flow-iql.yaml](../../configs/train/flow-iql.yaml)，需要 Apple Silicon 上的 MLX 0.32.4。原生 GDN 训练使用 `runtime.device: gpu`；CPU 可用于数据处理和不执行 GDN 的诊断。

启动前先设置数据、独立输出目录和原生引擎路径，并运行配置检查。当前模型需从头训练，旧模型的权重和优化器状态不能续用；已有回放、确定性数组和认证转移可继续复用。实现和有界资源验证已完成，正式训练质量与长期编译增长仍需通过实际运行验证。

```sh
# 查看当前完整模型参数；不训练
uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --analyze
# 查看模块参数占比、共享循环和实体流向；不训练
uv run --project . --extra inspect python -m cli.train --inspect --inspect-view modules
# 检查配置、数据与阶段计划
uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --dry-run
# 启动 BC → MC → IQL
uv run --project . python -m cli.train --config configs/train/flow-iql.yaml
# 从最近完整磁盘检查点继续
uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --resume latest
# 仅执行离线开发集验证；不启动原生游戏
uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --evaluate --checkpoint latest
# 仅执行原生游戏验证；不运行离线开发集验证
uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --evaluate-games --checkpoint latest
# 最长完整轨迹的实际更新资源测量；不保存训练权重
uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --measure
```

临时覆盖配置用 `--set canonical.path=value`，如 `--set runtime.precision=fp32`；未知字段会报错。配置结构和恢复约束见[参考](../reference/training.md)。数据 JIT 依赖用 `uv sync --extra data-jit` 安装；不使用时设 `training.loader.jit: off`。

## 预算与精度

当前 YAML 的 Scene／Flow 宽 256，Trace 宽 512，使用 6 个摘要 query。Scene 的 `layers: 2` 表示两个独立 QueryBlock，`repeats: 2` 表示整组共享权重执行两次，包含首次，共经过四个 query 层；所有循环结束后只更新一次实体。Trace 的 `layers: 1`、`repeats: 2` 同样表示一层共享执行两次。Flow 的 `layers: 2` 是两个独立动作层，没有循环配置。

当前 Scene 分组设为 `max_scenes: 64`、`max_entities: 8192`。这来自当前 BF16、关闭编译配置下的短 BC／长 joint 完整更新对照；不是全数据集内存上限保证。资源分析报告区分有效 packed 实体数与补齐后分配槽数，不再用旧的矩形场景布局估算。

历史预算按事件计数：T 个决策对应 2T−1 个训练位置。微批最多 4 条完整轨迹，`training.batching.max_padded_events: 2048` 按 B×max(2T−1) 限制组批；超预算单轨迹仍完整执行。`length_sort_window: 128` 表示打乱后按长度排序的窗口包含 128 条轨迹，不是编译形状桶。`training.accumulation.mode: tokens` 的 `target: 8192` 按未填充的实际事件总数累积，在微批边界达到目标后更新；它与微批预算不同。`model.limits.decisions` 单独限制单轨迹决策数。

GPU 默认设置 `runtime.cache_limit_gib: 2`，限制 MLX 保留的闲置缓冲区。可用 `--set runtime.cache_limit_gib=4` 调整，`0` 禁用闲置缓存。该预算不限制活跃数组、编译内核缓存或进程内存，进程内存另有保护。改变该预算可以继续使用原检查点。历史短基准也使用 2 GiB，旧训练入口却未设置预算，两者的缓存占用不能直接比较。

`runtime.scene_batching.max_scenes` 和 `max_entities` 分别限制一组的场景数与交互实体总数（含 context）；实体按 offsets 连续打包，不使用场景数乘最大实体数作为预算。超实体预算的单场景仍完整执行。这些分组预算和长度排序窗口都不限制分配字节数。`runtime.memory_guard` 在安全边界检查进程 physical footprint，触发清理或停止／恢复；它是安全保护，不是批次内存预算，也不能保证拦住更新内部的瞬时峰值。减小微批不能保证最长单条轨迹适合设备。实际资源限制与已测范围见[MLX 资源验收](../validation/mlx-resources.md)。

`runtime.precision` 选择主体计算的 FP32 或 BF16，权重、优化器状态与 EMA 均保留 FP32。BF16 模式通过可微转换执行主要矩阵计算，Q/V 读出、GDN 记忆与门控、损失和梯度累积使用 FP32；未使用通用 autocast 或独立的计算权重缓存。`runtime.recompute` 与 GDN chunk 大小控制重算／分块。

## 编译与执行

`runtime.compile.mode` 可选 `off`、`modules` 或 `global`，默认 `off`。模块模式通过 `runtime.compile.modules` 指定 `scene,trace,flow` 的子集。训练时，Python 调度 Scene／Flow 分组和 GDN 事件块，编译各有界计算块及其原生自动微分；`global` 启用全部这些边界。输入整理、指标读取与优化器／EMA 提交留在图外。在线 `global` 先完成 Scene 编码，再按有界模块编译历史与 Flow 计算。编译函数复用 MLX 进程内缓存，进程重启后需重建编译入口。

Scene 的字段与关系共用一个原生 VJP 边界，核心 attention 按 offsets 读取连续存储的实体段。Flow 按动作槽与总候选预算打包，索引、掩码和噪声作为数组传入。局部形状或数据类型变化仍可能生成新图；同一局部形状下增加组数或事件块数，会复用对应调用。完整轨迹无需补到 2 的幂次，GDN 只补齐尾块。反向按事件块倒序传递记忆与卷积状态梯度，保留完整历史学习；MC 冻结主干时跳过该部分反向。阶段切换或修改计算精度、GDN 分块／重算设置会清除当前模型的编译入口。报告中的 `traces` 统计 Python 图追踪次数，`trace_seconds` 不包含 Metal 编译和执行时间。

编译训练保留块边界输入，反向用原生 VJP 重算块内运算；`recompute=false` 仅关闭 `off` 路径的 checkpoint 重算，不取消编译训练的块内重算。拼接、索引路由及损失汇总留在编译块之外，不依赖整条轨迹长度的编译缓存。

训练在块边界使用 MLX 原生异步求值，让 CPU 构图与 GPU 执行重叠；每个微批完成后及参数更新前同步求值，检查有限值并取得完整梯度。公开特征计算保持同步，以支持外层自动微分。参数、随机流和 EMA 的提交时机保持不变。

当前 YAML 使用 `training.stages.mc_epochs: 0` 跳过 MC；此时只要求认证 TD 转移，不要求完整 MC 回报轨迹。可设为 1 启用 MC，短对照不足以证明其游戏质量收益。

更新失败时终止并保留最近完整磁盘检查点，不保存可能部分修改的内存状态。恢复会重跑上次保存后的更新；保存间隔由 `checkpoint.every_updates` 决定。正常安全边界上的中断、内存保护和更新后的日志失败仍可保存已完成进展。

## 指标、保存与两种验证

开发集按游戏种子分组留出，原生游戏验证另用与训练来源隔离的种子。每个训练阶段结束后验证开发集，全部阶段完成后按配置验证原生游戏。独立入口 `--evaluate` 只运行离线开发集验证，要求存在开发集；`--evaluate-games` 只运行原生游戏验证。两者互斥，均支持 `--checkpoint latest` 或指定检查点路径，不会隐含串联另一种验证。`evaluation.enabled` 控制训练结束后的自动游戏验证，不影响这两个显式入口。旧模仿训练器的每轮分段评估选项已移除。

独立验证的身份与状态包含 `mode`（`development` 或 `games`）。各模式分别保存 `checkpoint-development-evaluation.json`／`checkpoint-games-evaluation.json` 和对应的 `development-evaluation-status.json`／`games-evaluation-status.json`；公共 `checkpoint-evaluation.json` 与 `evaluation-status.json` 指向最近一次独立验证。结果仅包含实际执行的验证阶段，独立验证不覆盖训练状态与检查点。

离线验证通过 `evaluation.inference_batch_size` 控制每批 Flow 决策数，按有界批量计算 endpoint 与完整动作生成；历史仍按完整轨迹处理。独立 `--evaluate` 对整个开发集解码，`evaluation.offline_action_limit` 仅限制训练期间的开发诊断预算。端点噪声与动作生成分别使用私有随机流，固定种子下输入不随批量大小改变；这更新了离线验证协议，新旧报告不保证逐项数值相同，报告身份已区分协议版本。批量大小只影响调度，不进入离线报告身份。

训练与验证通过 Trackio 记录指标，沿用同一个看板。默认训练时启动本地看板，也可用同一命令入口的 `--dashboard` 单独打开；`--status` 读取输出目录中已保存的状态。TensorBoard 支持已移除，旧配置需删除 `logging.tensorboard` 字段。日志选项不参与检查点身份，删除该字段后仍可恢复当前 MLX 检查点。

看板按 BC/MC/IQL 分别记录 loss、学习率、梯度、提交状态和有效数据计数。学习指标以成功更新数为横轴，System Metrics 记录耗时、工作量和资源。参数统计区分完整在线模型、当前可训练部分和 EMA 目标。

判断模型效果时需区分三种指标：

- 训练的带噪 endpoint 准确率复制已知字段，只预测 MASK 字段，统计布局内的全部字段（含 END/PAD，不含额外批次填充）。它来自单次训练前向，没有运行多轮 ReMDM；集合指标仅在存在对应样本时出现。
- 开发集的 `complete_action_match` 在示范历史条件下实际生成完整动作，再与示范比较；训练时受配置的解码样本数限制，独立 `--evaluate` 解码整个开发集。
- 原生游戏验证独立记录胜率、进度、超时与引擎错误，用于评估自主游戏表现。

每次成功更新后，System Metrics 的 `compile/` 记录 `python_traces`、`new_python_traces`、`python_trace_seconds` 和 `new_python_trace_seconds`。总量与固定 `scene/trace/flow/global` 分组共 20 项，合计在线模型与 EMA 目标已有 execution report 的计数；关闭编译时为零。累计量覆盖当前保留的编译入口，阶段切换、运行时设置失效或进程恢复后可能下降。增量在阶段准备后取当前更新的前后差值，不含更新外的开发验证。

这些计数和耗时只描述 Python 图追踪，不包含 Metal 编译、执行，也不能换算为实际 Metal library／pipeline 数。监控只读取 Host 元数据，不扫描数组、额外同步 GPU 或重建编译对象。`resources/mlx_cache_bytes` 是尚未归还系统分配器的闲置 buffer 缓存，与编译内核缓存不同。

检查点使用 `flow-iql-latest.safetensors`，包含优化器、完整目标、随机状态和已提交更新位置。内存保护、异常和中断只从成功提交边界恢复。新实验使用独立输出目录，勿覆盖历史产物。

## 查看模型

```sh
uv run --project . --extra inspect python -m cli.train --config configs/train/flow-iql.yaml --inspect
uv run --project . python -m cli.train --config configs/train/flow-iql.yaml --inspect --export-only
```

Netron 的 `ArchitectureOverview` 显示模块结构，`FixedMLXForward` 显示固定样本的原生 MLX 延迟算子图，原生 DOT 保存在同一目录。ONNX JSON 是查看容器，无法作为 ONNX 模型执行。视图不展开融合内核内部、反向、优化器或在线提交。算子图需要 GPU 执行小样本；`--inspect-view modules` 只输出结构概览。

## 历史资源对照

以下对照采集于 2026-10-29，早于当前分段 Scene 与 packed Flow 布局。数字用于说明当时的执行取舍，当前 v4 的有界验证范围见[分段 Scene 与 packed Flow 验收](../validation/packed-scene-flow.md)；正式训练质量和长期编译增长仍未验证。

[正常入口短对照](../validation/evidence/allocator-cache-budget.json)使用相同种子与前八次真实 BC 更新、BF16/global 编译，共 36,161 个决策。原生默认缓存预算约 22.8 GiB，改为 2 GiB 后，更新耗时合计 123.30→115.83 秒，采样进程 footprint 最高 20.36→5.67 GiB，内存保护清理 2→0 次；MLX 活跃分配峰值约 1.65 GiB，两组最终 Python traces 均为 296。这次顺序配对未覆盖 joint 或完整 epoch，不能保证持续提速；BF16 权重不逐位相同，最大参数绝对差 4.84e-5，逐更新 loss 最大绝对差 2.19e-5。

[跨轨迹对照](../validation/evidence/mixed-compile-optimization.json)依次输入 44、55、57、1,394 决策轨迹，重复三轮，共 12 次完整更新。相同初始权重、优化器和 EMA 下，异步调度相对有界同步版本的 BC／joint 总吞吐提高约 8.3%／5.4%；MLX 分配峰值从 1.34／1.42 GiB 增至 1.55／1.64 GiB。证据中记录了 BF16 更新差异与同步重复运行的数值波动，两者未保证逐字节一致。128 事件块在该样本上略快，但未覆盖 32 决策以下的额外填充成本，因此默认保持 64。当时扩大 Scene 小容量桶的形状模拟收益有限，未改变 Scene／Flow 分桶。

[有界编译对照](../validation/evidence/bounded-compile-performance.json)在 M4 Pro、BF16、四次共享循环下重复同一条 1,394 决策轨迹：`global` 的 BC／joint 完整更新稳态中位耗时为 3.43／3.79 秒，关闭编译为 6.27／6.56 秒；MLX 分配峰值为 1.31／1.40 GiB，关闭时为 11.31／11.38 GiB。44 决策短轨迹收益较小，首次编译更慢，部分组合峰值内存更高。该结果未覆盖混合轨迹整轮训练或游戏质量评估，默认编译模式仍为关闭。
