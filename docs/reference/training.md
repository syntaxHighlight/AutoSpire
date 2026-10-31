# MLX 训练配置与恢复

日常命令见[训练指南](../guides/training.md)，默认值以 [flow-iql.yaml](../../configs/train/flow-iql.yaml) 为准。当前模型使用分段 query Scene、交替 GDN 和 packed 指针去噪。旧 YAML 字段、Torch/MPS 开关、TileLang 和旧动作头设置会报错。

## 命令行配置覆盖

同一命令入口支持 `--analyze`、`--measure`、`--dry-run`、`--inspect`、`--evaluate`、`--evaluate-games`、`--resume` 和 `--checkpoint`。`--evaluate` 仅执行离线开发集验证，`--evaluate-games` 仅执行原生游戏验证，两者互斥。模型及训练设置写在 YAML 中，也可重复传入 `--set canonical.path=value` 覆盖；同一路径取最后一项，值按 YAML 类型校验。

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
| `model.scene` | 实体宽度、摘要 query 数、独立 query 层数 `layers`、共享总执行次数 `repeats` 与 attention heads |
| `model.trace` | Trace 宽度、独立层数 `layers` 与共享总执行次数 `repeats`；内部 GDN 固定 16×128 |
| `model.flow` | Flow 宽度、层数、heads、采样步数与有序合法投影 beam 宽度 |
| `model.limits.decisions` | 完整历史决策覆盖上限；超出明确失败，不截短 |
| `runtime.device` / `precision` | MLX cpu/gpu 与主体计算 fp32/bf16；主权重及长期累积为 FP32，原生 GDN 使用 gpu |
| `runtime.cache_limit_gib` | GPU 分配器空闲缓存预算，默认 2 GiB；有限非负数，0 禁用空闲缓存；CPU 不应用 |
| `runtime.scene_batching` | 每组 `max_scenes` 个场景、`max_entities` 个交互实体（含 context）的分组预算；实体连续打包，超预算单场景保持完整 |
| `runtime.gdn.chunk_size` / `recompute` | GDN 事件块大小；`recompute` 控制关闭编译时的 checkpoint，编译训练始终按块重算；不截断历史梯度 |
| `runtime.compile.mode` | `off`、`modules`、`global`；默认关闭，执行模式独立于模型权重 |
| `runtime.compile.modules` | 模块模式选择 `scene,trace,flow` 的逗号分隔子集；全局模式训练时启用各有界计算块的编译 |
| `runtime.memory_guard` | 安全边界上的进程 physical footprint 软／硬阈值、清理间隔与恢复次数；不是批次预算或瞬时峰值上限 |
| `training.stages` | BC/joint 为 1–4 轮，MC 为 0 或 1 轮；0 表示跳过 |
| `training.iql` | expectile tau、gamma 与完整目标 Q 的 EMA 速率 |
| `training.batching` | `max_trajectories` 条完整轨迹、`max_padded_events` 个填充事件的微批预算，以及按轨迹数计的 `length_sort_window` |
| `training.accumulation` | `mode: microbatches` 按微批数、`mode: tokens` 按未填充事件数累积至 `target`，在微批边界提交 |
| `training.loader` | `workers=0` 同步准备；正数启用保序流水线，提前准备一个完整更新；`prefetch_batches` 为组内每线程微批提交窗口；`jit` 选择 NumPy/Numba 数据处理 |
| `optimizer` / `lr_schedule` | MLX Muon＋AdamW 或 AdamW，warmup/cosine 等调度 |
| `evaluation` | 完整动作验证样本数、游戏模式、并发、难度、种子与时间预算 |

## 层数与共享执行次数

Scene 与 Trace 的 `layers` 都是独立层数，`repeats` 都是包含首次的整组总执行次数：`layers: 2`、`repeats: 2` 表示两层共享执行两次，有效深度为四层，物理参数只计两层。Scene 每次延续 query 状态并读取同一局部实体表，所有循环结束后只执行一次实体更新。Flow 的 `layers` 是独立动作层数，没有 `repeats` 设置。

旧键需直接替换：`model.scene.query_layers` → `model.scene.layers`、`runtime.scene_batching.max_entity_slots` → `runtime.scene_batching.max_entities`、`training.batching.max_padded_tokens` → `training.batching.max_padded_events`、`training.batching.length_bucket_size` → `training.batching.length_sort_window`。旧键在 YAML 和 `--set` 中都会报错，不作为别名接受。

## Trace 长度排序与梯度累积

T 次决策训练有 2T−1 个 Scene/Action 事件，终局标签不占位置。`max_padded_events` 按 B×max(2T−1) 估算微批组批成本；它不要求将整条轨迹实际补齐到该长度，也不表示内存字节数。零表示关闭该预算。超预算的单条轨迹保持完整，单独执行；这不保证它一定适合当前设备。

`length_sort_window` 是打乱后每个局部长度排序窗口的轨迹数，零表示不排序；组批后会再次打乱微批，避免形成长度课程。它组织完整轨迹的组合，不定义编译形状桶。编译训练按固定事件块调度 GDN，仅尾块补齐并掩码；轨迹长度改变调用次数。反向逐块传递全部记忆与卷积状态梯度，保持完整 BPTT，最后统一裁剪和更新。

`training.accumulation.mode: tokens` 沿用事件计数命名：`target` 是所有微批未填充的真实事件数之和，达到目标的首个微批边界提交更新，最后不足目标的一组也提交。它与按填充长度估算的微批预算独立；进度同时记录决策、场景、候选状态、轨迹与事件数。

改变批次、累积和划分会改变更新边界与学习率日程。恢复会检查身份和必要训练约束，不能将不兼容计划静默当作同一次实验。运行配置随产物保存。

## 检查点

当前模型身份是 `query-scene-contextual-entities-mlx-v6`，检查点使用 MLX safetensors 与类型化元数据。当前 YAML 的 Scene 为 `layers: 2`、`repeats: 2`，Flow 和完整动作编码共享循环结束后更新一次的实体表；新增参数后，旧模型的权重和优化器状态不能直接恢复。Q/V 保持 256 维 SiLU MLP。恢复时同时读取权重、优化器、完整 EMA、训练随机流、阶段、epoch 与更新位置；失败更新不推进已提交计数。PyTorch pickle、旧模型和不匹配的数据身份会被拒绝。

训练检查点版本仍为 `query-interleaved-flow-iql-mlx-training-v2`，绑定原生优化器、FP32 主权重／计算精度策略、调度与异常恢复规则，不接受 v1 优化器状态。Muon's weight decay 使用原生 L2 语义，AdamW 沿用 MLX 默认设置，不做偏置校正；与旧优化器的数值行为不同。进入新阶段时补齐新解冻参数的状态，保留已有动量，学习率沿全局更新数推进。

失败更新后终止训练，保留磁盘检查点；内存状态不回滚，重启时恢复最近完整保存点。日常更新检查合成损失和全局梯度范数，不扫描所有参数、矩状态及 EMA，因此仍可能遗漏静默的优化器数值异常。细粒度数值与性能诊断见有界验收。

预处理数组可复用，来源、词表、格式和认证证据仍须一致。新的交替训练索引独立标识事件布局；旧 fused 索引、原始 SQL 和历史日志保留。

## 测量资源用量

`--measure` 对最长完整轨迹执行实际更新并同步 MLX，不保存训练模型。报告输入供给、完整更新耗时、有效决策/秒、事件数、MLX 分配与进程内存。准备、编译预热和稳态不能合并解释；详细已测范围见[资源验收](../validation/mlx-resources.md)。

参数 bytes、MLX active/cache/peak 和进程 footprint 衡量不同对象。旧 Torch/MPS 测量只作历史记录；正式训练和完整游戏质量评估须单独启动。

GPU 初始化通过 `mx.set_cache_limit` 设置 `runtime.cache_limit_gib`，运行时元数据的 `cache_limit_bytes` 记录实际配置的字节预算（CPU 为 `null`）。超出预算的空闲缓存由 MLX 在后续分配时回收；它不限制活跃数组、进程内存或 Metal 编译缓存，也不会逐更新清空缓存。预算是执行资源设置，不参与检查点恢复身份；可在恢复时调整，旧检查点无需补充字段。

原生优化器与混合精度的短／长 BC、joint 实测，以及可选 MC 的有界对照，见[原生训练验收](../validation/mlx-native-training.md)。MLX 的 `set_memory_limit` 是求值指导值，不能当作峰值硬上限；更新边界上的进程内存检查也不能保证捕获更新内部瞬时峰值。

数据准备输出模型无关的 Host 数组批次与独立元数据，消费时统一转换为 MLX 数组。后台按既定采样计划准备下一次完整更新，组内微批可并行，按计划顺序交付。训练线程执行当前更新时，后台继续准备下一组，直到整组就绪。内存中最多保留当前消费组和下一组 Host 数据，组内尚未取回的任务不超过 `workers × prefetch_batches`。容量按更新组数限制，长轨迹或较大的梯度累积组仍可能占用较多内存。

MLX 数组创建、Flow 训练噪声和模型更新由训练线程执行。退出时取消未开始的任务并等待已开始的准备完成；检查点只记录成功提交的更新，不保存队列，恢复时从已提交位置重新准备输入。

旧配置中的 `training.loader.backend` 已删除，迁移时删除该字段。恢复匹配忽略加载线程数、预取窗口及旧 backend 字段，保留 JIT、数据和训练语义身份。`seconds` 包含等待当前更新输入的时间；`data_wait_seconds` 是消费等待，`host_prepare_seconds` 是相关批次的 CPU 准备耗时之和，可能与计算重叠，不能再加到总耗时上。
