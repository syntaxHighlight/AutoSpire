# MLX 训练配置与恢复

日常命令见[训练指南](../guides/training.md)，默认值以 [flow-iql.yaml](../../configs/train/flow-iql.yaml) 为准。仅保留 query Scene、交替 GDN 和离散 Flow 架构。旧 YAML 字段、Torch/MPS 开关、TileLang 和旧动作头设置会报错。

## 命令行配置覆盖

操作入口用 `--analyze`、`--measure`、`--dry-run`、`--inspect`、`--evaluate`、`--resume` 和 `--checkpoint`。模型及训练设置通过 YAML 或重复的 `--set canonical.path=value` 指定，后者覆盖前者；重复覆盖取最后一项。值按 YAML 类型校验。

```sh
uv run --project . python -m cli.train --config configs/train/flow-iql.yaml \
  --set runtime.precision=fp32 \
  --set training.batching.max_trajectories=4 \
  --set 'output.directory=/tmp/my experiment'
```

`on/off/yes/no` 枚举保持字符串；数字样式的项目名需写成 YAML 字符串，例如 `--set 'logging.trackio_project="123"'`。未知路径、无效类型和越界值在训练前拒绝。

## 配置职责

| 配置 | 含义 |
| --- | --- |
| `model.scene` | 实体宽度、摘要 query 数、query 层数与 SDPA heads |
| `model.trace` | Trace 宽度、独立层数与共享循环次数；内部 GDN 固定 16×128 |
| `model.flow` | Flow 宽度、层数、heads、采样步数与有序合法投影 beam 宽度 |
| `model.limits.decisions` | 完整历史决策覆盖上限；超出明确失败，不截短 |
| `runtime.device` / `precision` | MLX cpu/gpu 与主体计算 fp32/bf16；主权重及长期累积为 FP32，原生 GDN 使用 gpu |
| `runtime.cache_limit_gib` | GPU 分配器空闲缓存预算，默认 2 GiB；有限非负数，0 禁用空闲缓存；CPU 不应用 |
| `runtime.scene_batching` | 单次 Scene 编码场景数和实体槽预算 |
| `runtime.gdn.chunk_size` / `recompute` | GDN 事件块大小；`recompute` 控制关闭编译时的 checkpoint，编译训练始终按块重算；不截断历史梯度 |
| `runtime.compile.mode` | `off`、`modules`、`global`；默认关闭，执行模式独立于模型权重 |
| `runtime.compile.modules` | 模块模式选择 `scene,trace,flow` 的逗号分隔子集；全局模式训练时启用各有界计算块的编译 |
| `runtime.memory_guard` | 进程内存软／硬阈值、清理间隔与恢复次数 |
| `training.stages` | BC/joint 为 1–4 轮，MC 为 0 或 1 轮；0 表示跳过 |
| `training.iql` | expectile tau、gamma 与完整目标 Q 的 EMA 速率 |
| `training.batching` | 完整轨迹微批数、事件预算与长度分桶窗口 |
| `training.accumulation` | 按微批数或真实事件数累积更新 |
| `training.loader` | `workers=0` 同步准备；正数启用有界保序线程预取，`prefetch_batches` 为每线程窗口；`jit` 选择 NumPy/Numba 数据处理 |
| `optimizer` / `lr_schedule` | MLX Muon＋AdamW 或 AdamW，warmup/cosine 等调度 |
| `evaluation` | 完整动作验证样本数、游戏模式、并发、难度、种子与时间预算 |

## Trace 长度分桶与梯度累积

T 次决策训练有 2T−1 个 Scene/Action 事件，终局标签不占位置。批次和累积预算按事件计数，进度同时记录决策、场景、候选状态、轨迹与事件数。超预算的单条轨迹保持完整，单独执行；这不保证它一定适合当前设备。

数据加载的长度分组用于组织批次，不要求将完整轨迹补到固定长度。编译训练按固定事件块调度 GDN，仅尾块补齐并掩码；轨迹长度改变调用次数。反向逐块传递全部记忆与卷积状态梯度，保持完整 BPTT，最后统一裁剪和更新。

改变批次、累积和划分会改变更新边界与学习率日程。恢复会检查身份和必要训练约束，不能将不兼容计划静默当作同一次实验。运行配置随产物保存。

## 检查点

新模型身份是 `query-scene-interleaved-flow-mlx-v2`，检查点为经验证的 MLX safetensors 与类型化元数据。v2 将 Q/V 改为 256 维 SiLU MLP，旧 v1 宽 SwiGLU 权重不能直接恢复。权重、优化器、完整 EMA、训练随机流、阶段、epoch 与更新位置一起恢复；失败更新不推进已提交计数。PyTorch pickle、旧模型和不匹配数据身份明确拒绝，不自动转换旧权重。

训练检查点版本为 `query-interleaved-flow-iql-mlx-training-v2`，绑定原生优化器、FP32 主权重／计算精度策略、调度与异常恢复规则，不静默续训 v1 优化器状态。Muon's weight decay 按原生 L2 语义执行，AdamW 使用 MLX 默认不做偏置校正；这不是旧优化器的数值等价重构。阶段入口补齐新解冻参数状态，保留原有动量，学习率沿全局更新数推进。

失败更新不回滚内存，也不覆盖磁盘检查点；重启恢复最近完整保存点。默认检查合成损失和全局梯度范数，不逐步扫描所有参数、矩状态及 EMA，因而不承诺捕获所有静默的优化器数值异常。细粒度数值与性能诊断在有界验收中执行。

预处理数组可复用，来源、词表、格式和认证证据仍须一致。新的交替训练索引独立标识事件布局；旧 fused 索引、原始 SQL 和历史日志保留。

## 测量资源用量

`--measure` 对最长完整轨迹执行实际更新并同步 MLX，不保存训练模型。报告输入供给、完整更新耗时、有效决策/秒、事件数、MLX 分配与进程内存。准备、编译预热和稳态不能合并解释；详细已测范围见[资源验收](../validation/mlx-resources.md)。

参数 bytes、MLX active/cache/peak 和进程 footprint 是不同口径。旧 Torch/MPS 测量保留作历史记录，不代表新模型或当前版本的速度。正式训练和完整游戏质量评估须单独启动。

GPU 初始化通过 `mx.set_cache_limit` 设置 `runtime.cache_limit_gib`，运行时元数据的 `cache_limit_bytes` 记录实际配置的字节预算（CPU 为 `null`）。超出预算的空闲缓存由 MLX 在后续分配时回收；它不限制活跃数组、进程内存或 Metal 编译缓存，也不会逐更新清空缓存。预算是执行资源设置，不参与检查点恢复身份；可在恢复时调整，旧检查点无需补充字段。

原生优化器与混合精度的短／长 BC、joint 实测，以及可选 MC 的有界对照，见[原生训练验收](../validation/mlx-native-training.md)。MLX 的 `set_memory_limit` 是求值指导值，不能当作峰值硬上限；更新边界上的进程内存检查也不能保证捕获更新内部瞬时峰值。

数据准备输出模型无关的 Host 数组批次与独立元数据，消费时统一转换为 MLX 数组。每个 epoch 按既定采样计划预取，退出时取消未开始的任务并等待已开始的准备完成；检查点只记录成功提交的更新，不保存队列。

旧配置中的 `training.loader.backend` 已删除，迁移时删除该字段。恢复匹配忽略加载线程数、预取窗口及旧 backend 字段，保留 JIT、数据和训练语义身份。`seconds` 包含等待当前更新输入的时间；`data_wait_seconds` 是消费等待，`host_prepare_seconds` 是相关批次的 CPU 准备耗时之和，可能与计算重叠，不能再加到总耗时上。
