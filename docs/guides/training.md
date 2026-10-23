# 训练模型

先完成[环境准备](setup.md)和[训练输入预处理](preprocessing.md)，再在项目根目录运行以下命令。
训练可读取数据目录中已完成的 `preprocessing.sqlite3`（含压缩轨迹），也可读取显式导出的 `trace-manifest.json`。

所有合格轨迹都用于训练，不按玩家或种子划分验证集。每轮结束后，模型会运行真实游戏，
通过胜率、进度和异常数评估表现；不计算离线验证损失或示范动作准确率。

## 配置与启动

在 [scene-trace.yaml](../../configs/train/scene-trace.yaml) 中设置 `data.dataset`，并为每次实验指定独立的 `output.directory`。
模型、优化器和评估参数也在这份配置中。命令行参数会覆盖 YAML 中的对应设置。

```sh
# 参数量分析，无训练数据也可运行
uv run --project . python -m cli.train --config configs/train/scene-trace.yaml --analyze
# 开始训练
uv run --project . python -m cli.train --config configs/train/scene-trace.yaml
# 断点续训
uv run --project . python -m cli.train --config configs/train/scene-trace.yaml --resume latest
# 用最长完整轨迹测量更新速度和内存，不保存训练权重
uv run --project . python -m cli.train --config configs/train/scene-trace.yaml --measure
```

这份 YAML 使用 GDN2，Scene 宽度为 128，Trace 宽度为 256，优化器为 Muon＋AdamW。
参数量可用上面的分析命令查看。

训练按 Trace 长度分桶。每个微批最多包含 8 条完整轨迹，补齐后最多 4096 个 token；
单条轨迹超过预算时会单独运行。累计至少 16384 个真实 token 后更新一次，epoch 末尾不足目标也会更新。
分桶窗口、微批预算和累积目标均可配置，详见[训练配置](../reference/training.md#trace-长度分桶与梯度累积)。

Scene 内部如何组批由 `training.scene_batch_size`、`scene_entity_slots` 和
`scene_attention_cells` 控制。调大这些值之前，可用 `--measure` 比较速度和内存占用，
详见[资源测量](../reference/training.md#测量资源用量)。
检查点为 v7，不兼容旧权重。

### 内存与分片预算

这里的分片包括完整轨迹微批和 Scene 编码分组；不会切断轨迹历史。先固定执行后端、
精度和 checkpoint，再调整这些预算。MPS 后端开关见[运行环境配置](../reference/training.md)。

改造前的历史配置有 5,282,512 个唯一参数：FP32 参数和 dense 梯度各约 20.15 MiB。
按 Muon 一份动量、AdamW 两份 FP32 moment 估算，优化器状态约 20.85 MiB，三者约
61.1 MiB；当前 v7 参数量应重新运行 `--analyze`。这是历史状态预算，不含激活、输入、更新临时缓冲、驱动池或建图开销。

原 dense GDN2 一次调用保存的五类 FP32 WY 工作区为
`4 × B × H × [N×C×K + 2×N×C² + N×C×V + (N+1)×K×V]` 字节。
`N` 是实际分桶后的 chunk 数。当前 `H=8, C=K=V=32`，以 `B=8`、每条轨迹恰好
填满计划预算且落在整桶边界为例：

| `trace.batch_tokens` | 每条轨迹长度 | 单次五类 WY 工作区 |
| --- | ---: | ---: |
| 2048 | 256 | 10.25 MiB |
| 4096 | 512 | 20.25 MiB |
| 8192 | 1024 | 40.25 MiB |

这张表描述dense参考，不是当前packed训练分配；packed按总token、段数与chunk容量分桶，保存每chunk的两个边界状态，公式与实测见[本轮验收](../validation/model-input-compute.md)。这张表不是完整激活峰值。pack、投影、反向临时量、Scene 和动作编码都另占内存；
整层 checkpoint 下也不能直接将工作区乘以所有层数和共享循环数。分桶产生台阶，
计划的 `B×T` 不含 GDN2 再次补齐的额外长度。

2026-10-22 只读现有 `scene-action-index.json` 的 2957 条长度，固定 seed 42、
`batch_size=8 / bucket_size=128 / accumulation_tokens=16384` 复算计划：

| token 预算 | 微批数 | 单例微批数 | 超预算完整轨迹数 | padding 占补齐后 token | 参数更新数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2048 | 1369 | 795 | 88 | 1.83% | 125 |
| 4096 | 729 | 95 | 0 | 3.60% | 119 |
| 8192 | 451 | 0 | 0 | 7.99% | 111 |

总真实 Trace token 为 2,134,236，最长轨迹 3234。此表只统计计划，无训练或完整轨迹解码；
padding 尚不包含 GDN2 内部时间桶。它说明 2048 会产生很多单例，8192 则明显增加无效补齐。

Scene 分组同时受实体槽与注意力预算约束：实际完整长度为
`S = align32(实际交互token数 + 17)`，当前四个 heads，注意力单元数为 `场景数 × 4 × S²`。
4194304 个单元仅一份 FP32 矩阵就有 16 MiB；多个 bias、中间量和反向另计。
因此实体较大的场景，即便 Trace 较短，也可能成为内存热点。

| 设置 | 主要影响 |
| --- | --- |
| `batch_size` / `batch_tokens` | 单微批同时处理的轨迹与激活量；减小通常降低该部分峰值 |
| `scene_batch_size` / `scene_entity_slots` / `scene_attention_cells` | 单次 Scene 编码的物理尺寸与临时工作区；分组变小仍会保留整微批反向需要的输出 |
| `accumulation_tokens` | 每次参数更新的数据量；GPU 图逐微批释放，但当前加载器会同时持有这次更新的全部 CPU 输入 |
| `bucket_size` | 长度分组与 padding 浪费，不是内存容量限制 |
| `data_workers` / `prefetch_factor` | 额外 CPU 预取与进程开销；workers 为 0 时不启用 worker 预取 |

对本机 24 GiB M4 Pro，建议先沿用 `batch_size=8 / batch_tokens=4096`、
Scene `32 / 8192 / 4194304`、累计 16384 token，并启用配置中的 prefer Metal。
[已有五步实测](../validation/training-performance.md)中，该后端第五步结束 footprint
约 12.58 GiB，默认后端约 23.56 GiB；这些是更新结束值，不能当作峰值或长程保证。

若出现内存压力，可先试微批 `4 / 2048`；Scene 临时量仍高时再试
`16 / 4096 / 2097152`。8192 token 只作为下一档吞吐候选，不直接将当前内存乘二预测。
比较时固定每次更新的轨迹集合，记录真实 token/s、峰值 footprint 和连续新形状增长。
简单重跑 planner 会改变更新边界及调度步数，不能把不同更新的数据量直接比较为加速。

超预算完整轨迹和单个 Scene 仍会独立执行；调小预算无法拆开它们。
应单独检查最长轨迹／最大场景，MPS allocator 水位也不是整个进程的 footprint 上限。

## 训练前查看模型结构

用 Netron 查看当前配置对应的模型数据流图：

```sh
uv run --project . --extra inspect python -m cli.train \
  --config configs/train/scene-trace.yaml --inspect
```

该命令在 CPU 上构建未训练模型、导出图，然后打开本地 Netron 页面，不会启动训练。
默认地址为 `http://127.0.0.1:8081`，可用 `--inspect-port` 修改，Ctrl+C 关闭服务。
修改模型 YAML 后，重新运行命令即可更新图。

默认视图包含 Scene、摘要拼接、历史组装、Trace 和两类动作头。
点击模块节点旁的 `ƒ` 进入内部结构，用底部返回键回到整体图；也可用底部图选择器切换子图。
图中的层数、宽度和共享循环次数来自当前模型。这张概览图仅用于展示结构，不能作为 ONNX 模型执行。

嵌入参数各自显示为源节点，并连接到使用它们的模块。FieldTables（字段表集合）、
BlockTables（块类型/状态）、SummaryQueries、RelationTable 连到 Scene；
SymbolTable、PositionTable 连到 ActionInputs。参数节点标题带徽标：
`[E:T]` 可训练、`[E:F]` 冻结、`[E:M]` 部分冻结。

SummaryQueries 是可学习的初始汇总向量，`query_layout` 则是预测位置索引。
辅助布局索引只在模块内部显示，标为 `[index]`。这些节点表示运行时提供的元数据，
不代表权重或常量计算。Trace 和 PointerHead 的 QueryIndex 指向同一组查询记录。
`action_layout` 保留为输入，因为它包含示范动作的符号/对象及动作内位置。
非学习的位置编码显示 `[fixed]`。这些标记不需要打开侧栏或 Show Attributes。

在 Netron 菜单中打开 Show Attributes（macOS：⌘D），节点还会显示关键尺寸、层数、
循环次数和参数量。`embeddings` 标记为 `trainable`、`frozen` 或 `mixed`，以当前
`requires_grad` 为准；`trainable_embeddings` 是可训练嵌入的参数个数。
点击节点可在侧栏的 `embedding_inventory` 查看各张表的路径、形状和训练状态。
其中包含类别、数值桶/状态、关系、块类型/状态、动作符号/位置，以及可学习的 summary queries；
RoPE 和序列位置标为 `fixed`。这里只描述权重的形状和数量，不导出权重数值。
文件保存在输出目录的 `model-graph/scene-trace-overview.onnx.json`。

需要查看真实前向中的切片、矩阵乘法等底层算子时，切换到详细视图：

```sh
uv run --project . --extra inspect python -m cli.train --inspect --inspect-view operators
```

详细视图保存在 `model-graph/scene-trace.pt2`，旁边的 `scene-trace.json`
记录配置、示例输入和导出范围。自定义算子图示例目前仅支持普通场景；历史或当前场景含水晶球时会明确拒绝，避免展示与实际专用分支不符的计算图。可用 Cmd+F 搜索 `scene_interaction`、`trace_layers`、
`pointer_query` 或 `symbol_logits`，查看权重与张量尺寸。

只生成文件、不打开浏览器时添加 `--export-only`；该模式无需安装 Netron：

```sh
uv run --project . python -m cli.train \
  --config configs/train/scene-trace.yaml --inspect --export-only
```

详细算子图用小型示例输入展示 Scene、摘要拼接、Trace 与动作头之间的计算。
默认是两个包含 context、player 和 map node 的场景，保留历史动作及当前对象指针路径；
输出为合法动作过滤之前的符号与对象分数。
示例固定了场景布局和动作路径，不代表所有游戏场景、动态动作分支或完整训练循环，
也不是通用推理部署产物。没有训练数据时，词表使用协议与静态目录范围。

## 查看进度

训练进程会显示 Rich 状态。也可以在另一个终端打开本地 Trackio 看板，或查看状态快照：

```sh
uv run --project . python -m cli.train --config configs/train/scene-trace.yaml --dashboard
uv run --project . python -m cli.train --config configs/train/scene-trace.yaml --status
```

Trackio 数据保存在本地。`--status` 不加载模型，也不能单凭快照判断进程是否仍在运行。

## 中断与评估

按一次 Ctrl+C，训练会等当前累计更新完成并保存后退出；再按一次则立即停止。续训会使用最近的完整检查点。
如果评估中断，已完成的游戏会保留结果，未完成的游戏会按原角色和种子重跑。

默认每个 epoch 后评估五角色各十局 A0，四个引擎并发；通过 `evaluation.workers` 调整并发数。
单独评估已有检查点：

```sh
uv run --project . python -m cli.train --config configs/train/scene-trace.yaml --evaluate \
  --checkpoint .local/training/scene-trace/checkpoints/trace-epoch-0001.pt
```

每局结果保存在输出目录的 `evaluations/` 中。超时和引擎错误也计入胜率的分母，因此查看胜率时需要同时查看异常数。
目前尚未验证完整训练效果或正式 50 局胜率。配置细节、资源测量、输出文件和验证范围见[训练参考](../reference/training.md)。
