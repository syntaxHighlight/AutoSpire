# 训练模型

在项目根运行。先完成[环境准备](setup.md)及[训练输入预处理](preprocessing.md)。
数据目录可使用已完成的 `preprocessing.sqlite3`（包含压缩轨迹），或明确导出的 `trace-manifest.json`。
全部合格轨迹用于训练，不按玩家或种子留出验证集。每轮训练后直接进行真实游戏评估，
以胜率、进度和异常数观察模型表现，不再运行离线验证损失或示范动作准确率评估。

## 配置与启动

编辑 [scene-trace.yaml](../../configs/train/scene-trace.yaml)：设置 `data.dataset`，为每次实验指定独立的 `output.directory`。
模型、优化器和评估参数都在这份配置中，命令行参数可覆盖 YAML。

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

默认 Scene 宽度64、Trace 宽度128，约68.4万参数；使用 Muon＋AdamW。
训练按 Trace 长度分桶，每微批最多8条完整轨迹、4096个补齐后 token，
累计至少16384个真实 token 后更新（epoch 末尾不足目标也更新）。超过微批预算的单条轨迹单独运行。
分桶窗口、微批预算和累积目标均可配置，详见[训练配置](../reference/training.md#trace-长度分桶与梯度累积)。
Scene 内部组批另外由 `training.scene_batch_size`、`scene_entity_slots` 和
`scene_attention_cells` 控制；调大前可用 `--measure` 对比速度和内存，
详见[资源测量](../reference/training.md#测量资源用量)。
检查点为 v6，不兼容旧权重。

## 训练前查看模型结构

用 Netron 查看当前配置对应的模型数据流图：

```sh
uv run --project . --extra inspect python -m cli.train \
  --config configs/train/scene-trace.yaml --inspect
```

命令在 CPU 上构建未训练模型并导出图，随后打开本地 Netron 页面；不启动训练。
默认地址为 `http://127.0.0.1:8081`，可用 `--inspect-port` 修改，Ctrl+C 关闭服务。
修改模型 YAML 后重新运行即可更新图。
默认显示模块概览：Scene、摘要拼接、历史组装、Trace 和两类动作头。
点击模块节点旁的 `ƒ` 进入内部结构，用底部返回键回到整体图；也可用底部图选择器切换子图。
层数、宽度和共享循环次数来自当前模型；概览是结构示意，不是可执行的 ONNX 模型。
概览把嵌入参数作为独立源节点，直接连到使用它们的模块：FieldTables（字段表集合）、
BlockTables（块类型/状态）、SummaryQueries、RelationTable 连到 Scene；
SymbolTable、PositionTable 连到 ActionInputs。参数节点标题带徽标：
`[E:T]` 可训练、`[E:F]` 冻结、`[E:M]` 部分冻结。
SummaryQueries 是实际可学习的初始汇总向量，与预测位置索引 `query_layout` 不同。
辅助布局索引从顶层省略；进入模块后显示为 `[index]` 节点，表示运行时提供的元数据，
不是权重或常量计算。Trace 和 PointerHead 的 QueryIndex 指向同一组查询记录。
`action_layout` 保留为输入，因为它包含示范动作的符号/对象及动作内位置。
非学习的位置编码显示 `[fixed]`。这些标记不需要打开侧栏或 Show Attributes。
在 Netron 菜单中打开 **Show Attributes**（macOS：⌘D），节点还会显示关键尺寸、层数、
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
记录配置、示例输入和导出范围。可用 Cmd+F 搜索 `scene_interaction`、`trace_layers`、
`pointer_query` 或 `symbol_logits`，查看权重与张量尺寸。

只生成文件、不打开浏览器时添加 `--export-only`；该模式无需安装 Netron：

```sh
uv run --project . python -m cli.train \
  --config configs/train/scene-trace.yaml --inspect --export-only
```

详细算子图使用小型示例输入展示 Scene、摘要拼接、Trace 与动作头的神经计算连接。
默认是两个包含 context、player 和 map node 的场景，保留历史动作及当前对象指针路径；
输出为合法动作过滤之前的符号与对象分数。
示例固定了场景布局和动作路径，不代表所有游戏场景、动态动作分支或完整训练循环，
也不是通用推理部署产物。没有训练数据时，词表使用协议与静态目录范围。

## 查看进度

训练进程显示 Rich 状态；在另一终端打开本地 Trackio 看板或查看状态快照：

```sh
uv run --project . python -m cli.train --config configs/train/scene-trace.yaml --dashboard
uv run --project . python -m cli.train --config configs/train/scene-trace.yaml --status
```

Trackio 数据保存在本地。`--status` 不加载模型，也不能单凭快照判断进程是否仍在运行。

## 中断与评估

第一次 Ctrl+C 会等当前累计更新完成，保存后退出；第二次立即停止。续训使用最近完整检查点。
评估中断后，完成局会保留，未完成局按原角色和种子重跑。

默认每个 epoch 后评估五角色各十局 A0，四个引擎并发；通过 `evaluation.workers` 调整并发数。
单独评估已有检查点：

```sh
uv run --project . python -m cli.train --config configs/train/scene-trace.yaml --evaluate \
  --checkpoint .local/training/scene-trace/checkpoints/trace-epoch-0001.pt
```

逐局结果在输出目录的 `evaluations/`。胜率分母包含超时和引擎错误，读数时一起看异常数。
尚未验证完整训练效果或正式50局胜率；配置细节、资源测量、输出文件和验证范围见[训练参考](../reference/training.md)。
