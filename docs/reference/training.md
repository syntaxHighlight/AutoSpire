# 训练配置与恢复机制

日常命令见[训练指南](../guides/training.md)。

## 调整训练配置

配置按职责分组：`model` 定义模型结构，`runtime` 定义训练与推理共用的执行设置，
`training` 定义训练组批、累积、加载和损失；`evaluation` 定义评估调度和游戏预算。
学习率调度使用 `lr_schedule`，检查点保存周期使用 `checkpoint.every_updates`。

`model.scene`、`model.trace`、`model.action_head`、`model.value_head` 分别设置各模块，
单样本容量放在 `model.limits`。`width` 指特征宽度，`layers` 表示独立参数层数，
`repeats` 表示整组层重复执行的次数。派生宽度写 `auto`，无需用0表达跟随或自动计算。
Scene 编码批预算位于 `runtime.scene_batching`，与 `training.batching` 的完整轨迹微批独立。

旧 YAML 字段仍可读取，导出的 `run-config.json` 统一使用新结构。
同一文件不能同时用新旧别名重复设置同一参数。CLI 配置覆盖统一使用可重复的
`--set canonical.path=value`，只接受当前规范路径，旧配置 flags 已移除。
累积模式使用 `training.accumulation.mode` 和 `training.accumulation.target`。
迁移配置不改变模型权重和实际训练设置的兼容性；token 累积模式下未生效的微批累积次数
不作为恢复限制。`evaluation.fast_math` 不受支持，应使用 `runtime.mps.fast_math`。

### 命令行配置覆盖

`--help` 只列操作入口、`--config`、可重复的 `--set`、`--resume` 和 `--checkpoint`，
不再为每个配置字段单独提供 flag。日常使用 YAML 保存设置，临时覆盖使用规范路径：

```sh
uv run --project . python -m cli.train --help
uv run --project . python -m cli.train --config configs/train/scene-trace-20m.yaml \
  --set runtime.precision=fp32 \
  --set training.batching.max_trajectories=4 \
  --set 'output.directory=/tmp/my experiment'
```

`--set` 覆盖 YAML 中的同一字段；重复设置同一路径时，最后一项生效。
只接受当前规范路径，旧 YAML 别名不能用作覆盖路径。路径含空格或值包含列表时，
给整个 `path=value` 加 shell 引号。值按 YAML 解析，再依照字段类型校验：

| 字段类型 | 示例 | 写法 |
| --- | --- | --- |
| 字符串或枚举 | `--set training.loader.jit=off` | `on/off/yes/no` 保留字符串原文；数字、布尔或 `null` 样式的字符串需加 YAML 引号，如 `--set 'logging.trackio_project="123"'` |
| 整数或有限小数 | `--set optimizer.adamw_lr=0.0003` | 按 YAML 数值解析，整数和小数须满足字段约束 |
| 布尔值 | `--set logging.trackio=false` | 使用 `true` 或 `false`，无需 `--no-*` 形式 |
| 字符串列表 | `--set 'runtime.compile_targets=[scene, action_encoder]'` | 整体替换列表；`[]` 清空列表 |
| 可空 MPS 设置 | `--set runtime.mps.prefer_metal=null` | `null` 或空的等号右侧继承启动环境；YAML 字符串 `""` 不表示空值 |
| 自动派生整数 | `--set model.trace.width=auto` | 仅支持自动派生的宽度和动作头头数字段接受 `auto` |

未知路径、类型不匹配和无效取值会在启动训练前报错。
`--resume latest` 控制续训，`--evaluate --checkpoint /path/to/checkpoint.pt` 控制独立评估；
它们继续使用专用操作参数。

当前示例 YAML 的 Scene 宽度 d=128、摘要数 K=4，普通场景摘要拼成 D=512 的 Trace token。
Scene 为2层、4头、repeats=1；GDN-2 Trace 为1层、8个内部头、repeats=4。FFN 派生宽度分别为344和1368。
`model.scene.ffn_width`、`model.trace.ffn_width` 为 `auto` 时，程序按各自模型宽度的8/3计算中间宽度，
再向上取8的倍数；也可以填正整数直接指定。层数、头数、loop、摘要数及资源上限都在 YAML 中。
模型使用 scene-trace-v16、训练检查点使用 scene-trace-training-v10 格式。当前 Scene 与上一完整动作拼接投影为每决策一个 Trace 位置，仅监督动作前 V；示例输出目录带 v16 后缀，须从头训练。共享数值 Linear、合批数值请求与附件门控求和保持不变。

`model.action_head.width`、`model.value_head.width` 分别控制动作头和价值头的内部宽度，
默认 `auto` 表示跟随实际 Trace 宽度。例如 Trace 为512维时，可分别设为256和128；
每个分支在宽度不同时使用独立可学习线性投影，随后整个头部在指定宽度计算，等宽时直接传入。
动作头宽度必须能被 `model.action_head.heads` 整除；动作头头数独立于 SDPA Trace 与 GDN 头数。价值头宽度接受正整数或 `auto`。
例如 `--set model.action_head.width=256 --set model.value_head.width=128`。
这两个选项不改变 Trace 或完整动作历史 token 的宽度，也不对历史位置做池化。
配置随模型保存并纳入续训签名；改变宽度需要新建模型，不能直接续训不同形状的权重和优化器状态。

已完成的预处理数据按显式格式和语义版本检查兼容性。源码指纹保留用于追溯，
不作为训练加载的硬门槛；模型实现优化不要求重新生成训练输入。
索引完整性、来源和词表绑定仍会校验。改变数据解释或准入语义时，必须更新对应版本。

当前 YAML 的 Muon 学习率为0.01，momentum=0.95，adjust_lr_fn=original，负责更新隐藏矩阵；
embedding、归一化及输出头等其余参数由 AdamW 更新，默认学习率为0.0003。
优化器按模块职责分组，不能把所有二维参数都交给 Muon。全部优化器参数都可在 YAML 中配置。

`model.trace.width` 默认 `auto`，派生为 Scene 的 `width * summary_tokens`；显式宽度不同时经无 bias Linear，等宽时使用 Identity。完整 Action、输出头与缓存跟随实际宽度。`owner_slots` 已移除：普通 Scene 每主体一个位置，四类附件按直接归属分层聚合；附件直接动作引用不受支持。`model.scene.field_width` 默认 `auto`，表示主体字段输出宽度跟随 Scene 的 `width`。`model.scene.fields.identity_width/category_width/number_width/attribute_width` 默认分别为 8/8/8/32，控制身份、类别、共享数值和简单属性表示的宽度；均须为正整数。简单属性在自身宽度下门控求和，异宽时才投影到拥有者宽度；其他类型附件保留嵌套对象表示。水晶球自动从 Small 读取每格公开字段，两次 3×3 卷积按 `field_dimension → crystal_channels → crystal_channels` 生成多通道输出。每个通道将整张 11×11 棋盘展平为 121 维，通过共享线性映射和独立通道身份向量成为一个 Scene token，与公共资源 token 一起进入共享 Scene Transformer，不做区域平均。`model.scene.crystal_channels` 默认 4，可通过 `--set model.scene.crystal_channels=8` 调整。当前原生棋盘固定为 11×11，模型以此为输入契约。水晶场景最终仍生成一个 Trace 位置，公共资源目标使用 Scene 交互后的表示；实际通道和资源 token 计入 `max_entities` 和分析报告的 attention 成本。修改这些模型参数后重新创建 v16 模型，不迁移旧权重。参数由用户后续调整，本轮未扫描。

### 剩余回报与动作加权

当前示例输出到 `.local/training/scene-trace-progress`，旧实验保留在原目录。新结构和价值语义不能从旧 v8 训练检查点直接续训。

`training.advantage.enabled` 开启分阶段优势加权；示例先使用 `warmup_epochs: 1` 预热，再用 `ramp_epochs: 1` 逐步增加权重影响。`temperature` 控制指数权重强度，`min_weight` / `max_weight` 限制权重范围。默认示例分别为 1.0、0.2、5.0。阶段由已完成更新对应的 epoch 进度决定，恢复时继续原阶段；它是配置调度，不代表已自动确认价值预测可靠。

完整轨迹以 `0.01 × 新增层数 + 0.1 × 新击败 Boss 数 + 胜利奖励 1` 构造剩余回报。未结束或缺少可靠进度标签的轨迹仍参与普通动作模仿，不补失败标签。本轮不使用 EMA 自举。动作 CE 始终按未加权口径显示，加权策略损失另列；价值头记录回报回归误差，不再显示胜率概率或四头方差。

`training.loss.value_kind` 可选 `huber`（默认，delta=1）或 `mse`（逐位置损失为半均方误差）。
两者都按轨迹内位置取均值，再对完整轨迹等权；小误差的梯度一致，MSE 不截断大误差梯度。
MSE 的总体最优预测是条件平均回报，Huber 则提供稳健回归，两者不能仅比较训练损失数值。
损失种类写入恢复签名；旧检查点按 Huber 解释，不能直接改成 MSE 续训。
独立检查点评估保留检查点的损失种类。模型权重结构与数据缓存不受该选项影响。

验证的 `value_metrics` 使用 `decision_*` 记录每决策 V 的均值、标准差、偏差、
解释方差与 R²，以及 Huber、MAE、MSE。统计采用轨迹等权口径；R² 的中心是当前验证目标均值，
并非在训练集拟合的独立基线。目标方差为零时，解释方差／R² 的分子为零返回 1，否则返回 0；
没有价值标签时返回 0。优势加权不会根据这些指标自动开启，应先验证价值预测质量再启用。

### MPS 进程环境

`runtime.mps` 配置集中管理以下常用启动选项。它们只在实际使用 MPS 训练、测量或评估时应用，
CPU/CUDA、`--analyze` 与 `--inspect` 保持原环境。

| YAML 参数 | 默认训练配置 | 对应环境变量 |
| --- | --- | --- |
| `runtime.mps.prefer_metal` | `true` | `PYTORCH_MPS_PREFER_METAL` |
| `runtime.mps.fast_math` | `false` | `PYTORCH_MPS_FAST_MATH` |
| `runtime.mps.fallback` | `false` | `PYTORCH_ENABLE_MPS_FALLBACK` |
| `runtime.mps.high_watermark_ratio` | `null` | `PYTORCH_MPS_HIGH_WATERMARK_RATIO` |
| `runtime.mps.low_watermark_ratio` | `null` | `PYTORCH_MPS_LOW_WATERMARK_RATIO` |

优先级为 CLI > YAML > 启动环境 > PyTorch 默认值。省略字段或写 `null` 表示继承环境；
布尔字段明确设为 `false` 会删除对应环境变量，明确设为 `true` 则写入 `1`。
特别是当前 PyTorch 的 `prefer_metal` 按变量是否存在判断，外部设为 `0` 仍会启用；
使用 `--set runtime.mps.prefer_metal=false` 才能明确关闭。另两个布尔选项通过
`--set runtime.mps.fast_math=true` 或 `--set runtime.mps.fallback=true` 开启，设为 `false` 关闭。

`runtime.mps.fast_math` 是独立于 BF16 的进程级开关。当前配置为 `false`，训练与评估
均关闭快速数学计算，继续共享模型与编译缓存；不为此引入独立评估进程。
如果手动启用，它会同时影响训练和评估，不能只在评估阶段临时切换。

高低水位使用 `--set runtime.mps.high_watermark_ratio=1.7` 和
`--set runtime.mps.low_watermark_ratio=1.4` 覆盖。
比率必须有限且在 `[0, 2]`；非零高水位必须不小于低水位，检查包含继承的环境值和
PyTorch 默认高水位 `1.7`、统一内存低水位 `1.4`。高水位为 `0` 时关闭硬限制，
低水位为 `0` 时关闭相应的自适应提交与回收。水位按设备的推荐工作集大小计算，
只控制 MPS 分配器，不能作为整个进程 footprint 的上限。

训练入口在导入 PyTorch 前应用配置。直接从 Python 调用 `cli.train.run` 也执行同样检查；
若已导入 PyTorch，则不能再应用明确的 MPS 配置，需启动新进程，或先调用
`training.runtime.apply_mps_environment(args)` 再导入 PyTorch。已在导入前应用的相同配置
可以重复检查。`run-config.json` 保留用户配置（包括 `null`）；实际训练另外在
`runtime-environment.json` 记录五项环境变量的最终值，缺失变量记录为 `null`。
独立评估与 `--measure` 应用相同启动配置，但不额外写此训练环境文件。

`scripts/benchmarks/training_performance.py` 也在导入 PyTorch 前应用同一配置，支持以上
CLI 覆盖，并在原有报告的 `environment` 中记录生效值。比较原生默认矩阵后端时应使用
`--set runtime.mps.prefer_metal=false`，仅在 shell 中删除变量会被默认 YAML 的 `true` 覆盖。
当前默认选择来自[有界性能测量](../validation/training-performance.md)；fast math 会改变
数值行为，fallback 可能把不支持的算子转到 CPU，当前配置将两者都关闭。
环境变量语义见 [PyTorch 官方文档](https://docs.pytorch.org/docs/2.14/mps_environment_variables.html)；
`prefer_metal` 的存在性判断见
[当前版本实现](https://github.com/pytorch/pytorch/blob/v2.14.1/aten/src/ATen/native/mps/operations/LinearAlgebra.mm#L497)。

### Trace 长度分桶与梯度累积

默认配置先打乱训练轨迹，再在每128条轨迹的窗口内按真实 Trace token 长度排序、组合微批，
最后打乱微批顺序，避免从短到长的固定课程。长度包含场景摘要、地图版本变化时注入的地图
token 和示范动作 token。每条完整轨迹仍独占 batch 的一行，沿用 causal＋padding mask，
不截断历史、不将多条轨迹拼到同一行。

| YAML 参数 | 默认配置 | 含义 |
| --- | --- | --- |
| `training.batching.length_bucket_size` | 128 | 排序窗口内的轨迹数；不是微批大小，0关闭分桶 |
| `training.batching.max_padded_tokens` | 8192 | 每个微批的补齐后 token 预算，即轨迹数×批内最长 Trace 长度；0关闭预算 |
| `training.batching.max_trajectories` | 16 | 每个微批的完整轨迹条数上限 |
| `training.accumulation.mode` | `tokens` | `tokens` 按真实 token 累积；`microbatches` 按微批数量累积 |
| `training.accumulation.target` | 8192 | 当前模式的累积目标，须为正整数 |

以上参数通过 `--set` 加完整路径覆盖；例如按4个微批累积：
`--set training.accumulation.mode=microbatches --set training.accumulation.target=4`。
token 累积在完整微批结束时检查，
达到或超过目标即更新，因此可能超过目标一个微批以内；epoch 末尾不足目标的剩余部分也更新。
各微批先对损失求和并反向传播，更新前统一除以有效完整动作总数，再裁剪梯度并更新优化器；
不对微批均值取平均。token 目标控制处理规模，并不保证每次更新的有效动作数相同。

超过微批 token 预算的单条轨迹独立成批，但仍受 `model.limits.trace_tokens` 硬上限约束；
超过模型上限会报错。token 预算不是显存保证，注意力成本还取决于长度平方和 Scene 的大小。
这些默认值是可调起点，尚未经过真实长轨迹吞吐与显存验收。

启用上述任一动态选项后，新数组数据集从索引取得长度，不读取轨迹正文来统计；
旧的无长度索引数据仍逐条统计，只保留整数长度，不常驻完整语料。
每个 epoch 的组批计划由种子确定，学习率调度按计划更新次数计算。
分桶和预算设置进入续训签名，续训时不能改变；当前训练流程的固定批次检查点可使用原配置续训，
不能直接切到新的默认组批配置。无 `--config`、单独指定 `--set data.dataset=...` 时仍采用关闭动态选项的基础默认值。
Trackio／TensorBoard 的 `train/microbatches`、`train/trajectories` 记录每次更新的规模；
动态模式还记录 `train/trace_tokens`、`train/padded_trace_tokens` 和 `train/padding_fraction`，
可结合更新耗时与设备内存调整预算。

### 按模块启用编译

`training.loader.jit` 单独控制 CPU 数组处理，可选 `off`（默认）或 `numba`，
可用 `--set training.loader.jit=numba` 覆盖。Numba 仅用于地图保留掩码、索引重映射和关系筛选，
不编译 PyTorch 模型或 Python 对象恢复。使用前安装 `data-jit` 可选依赖；
使用 GDN2 的环境可执行 `uv sync --extra gdn2 --extra data-jit`。
选择 `numba` 但依赖不可用时明确报错，不静默退回参考路径。
该设置随 DataLoader 数据集传入 worker，并在读取作用域结束后恢复。
首次调用需要编译，Numba 缓存可复用；比较性能时应区分首次与预热后的耗时。
派生缓存已保存的地图布局不需要重复运行此内核，因此 JIT 主要作用于派生预处理、
原始缓存读取和需要重新计算布局的路径，不能将内核加速比例外推为训练加速。

`runtime.compile_targets` 是字符串列表，默认 `[]`，可选 `scene`、`action_encoder`、
`query_head`，分别控制 Scene 张量计算、完整动作历史编码与批量查询头的编译入口。
例如 `compile_targets: [scene, action_encoder]`。未知名称、重复名称和非字符串元素会报错；
保存时统一按上述顺序排列。此选项只改变运行方式，不进入模型权重配置。
编译首次调用有额外开销，实际收益需在目标设备与代表性输入上测量。
这些目标也用于在线推理：Scene、完整动作编码和动作解码的张量阶段分别捕获
`eval + no_grad` 图；训练的 AOT backward 配置不套用到推理图。在线查询包含水晶
tool/x/y 评分，批量解码按活跃样本推进。编译失败显式报告，不静默退回 eager。
查询头编译路径将非空对象、候选、请求和来源容量至少补齐到 2，并用原有效位掩码
排除补齐位置；批次容量仍可为 1，资源预算按补齐后的容量计算。
无对象上下文保留空张量及未参与计算参数的 `grad=None`，使用独立的编译入口。
这些容量轴在编译前显式标为动态，避免 0/1 特化与首次尺寸恰好相等导致的重编译。
动作阶段开关仍保留独立编译变体；不提高全局重编译上限，也不自动退回普通执行。
Scene 和 Action 共享区域禁用 AOT buffer donation，流式联合训练的保图反向也在局部作用域内
关闭 donation，以支持动作与价值梯度先后回传；相关作用域退出后恢复原设置。

CLI `--set 'runtime.compile_targets=[scene, action_encoder]'` 替换整个列表；
`--set 'runtime.compile_targets=[]'` 关闭所有编译。列表表达式需要 shell 引号。
旧 YAML 的 `training.compile_query_head: true` 仍会并入有效目标；显式使用
`--set runtime.compile_targets=...` 时以该列表为准，不再合并旧开关。

`run-config.json` 将旧开关合并到 `runtime.compile_targets`，只导出有效目标列表；
训练与分析报告的 `compile_targets` 同样记录有效目标。
报告中的 `compile_query_head` 同样记录查询头是否实际启用。
编译目标与 activation checkpointing 属于执行配置，可在续训时改变。
它们记录在运行配置和报告中，不参与训练检查点兼容性判断。

在线推理通过 `runtime.inference_cache_directory` 配置实验性的 AOT 函数磁盘缓存，
例如 `inference_cache_directory: .local/cache/inference-aot`；相对路径与其他运行路径一样
以项目工作目录为基准。默认 `null` 关闭，当前 `scene-trace-20m.yaml` 已启用。
CLI 可用 `--set runtime.inference_cache_directory=null` 临时关闭，或赋予另一目录。
该配置仅绑定当前模型，不修改进程环境；`null` 也会覆盖旧环境变量。直接通过 Python
创建模型、未应用运行配置时，仍支持 `AUTOSPIRE_INFERENCE_CACHE_DIR` 作为兼容入口。
它作用于已启用的推理编译入口，不改变训练编译路径；关闭时仍使用普通
`torch.compile`。首次遇到输入会构建缓存，后续进程尝试加载已有函数，模型权重
绑定当前实例。加载后仍检查 PyTorch guards，不匹配的形状不会强行执行旧图。
缓存按代码、模型结构和运行环境隔离，并限制每个入口的产物数量；旧版本 PyTorch
缺少所需 AOT API、缓存不可用或超出容量时，继续使用普通编译，不退回 eager。
该目录保存本机生成的可执行编译产物，不是检查点；TileLang 内核不包含在其中。
更新代码或 PyTorch 后需要重新生成对应缓存。首次填充包含编译和保存开销，收益来自
后续进程的复用；不以 FX graph 缓存命中数代替 AOT 函数命中数。

### GDN2 内核形状桶

dense参考中，MPS 上的 GDN2 按 `1、2、3、4、6、8、12…` 个 chunk 向上选择时间桶。
同一 batch 大小、模型维度、dtype 和时间桶复用 TileLang 内核，避免每个精确序列长度
都生成新版本。首次遇到新桶仍会编译；这与 `runtime.compile_targets` 和旧查询头开关无关。

分桶只作用于 GDN2 内部存储和计算，真实长度、损失计数和梯度累积目标不变。
新增位置按 padding 处理，输出和输入梯度裁回真实长度。batch 大小仍按实际值处理，
因此内核数量也取决于 batch 上限和使用的模型配置。

时间桶会增加计算和工作区内存，`training.batching.max_padded_tokens` 不包含这部分额外补齐。
它与组批时的长度排序窗口是两种不同设置：前者减少内核形状，后者减少微批 padding。
更新代码后需重新启动训练进程才能使用新的分桶实现。

### 模型内的容量交接

长度排序仍只决定哪些轨迹同批；模型内部按各阶段的容量计划执行：

- 普通 Scene 的对象输出保存在桶中，通过索引直接收集到查询桶的最终容量。
  完整动作的对象引用也从这些桶读取，不先生成每个 Scene 的变长对象张量。
- GDN2 输入从轨迹行直接写入 packed 容量，不再先构造 `[B, Tmax, D]` 输入再打包。
  Trace 输出仍在一次明确的布局交接中恢复查询位置，兼容现有查询与在线接口。
- 动作评分、交叉熵、准确率和坍缩监视共用 logits 桶。多选候选映射是一次显式二次分桶；
  只有调用公开逐行评分接口时才裁成真实长度。
- 价值头按轨迹数和时间容量运行，padding 不进入所选价值损失；仍先对每条有标签轨迹
  求均值，再汇总。AWR 的停止梯度、权重范围与完整动作归一化保持不变。

这些布局不包含可训练参数，不改变检查点格式、数据顺序或损失计数。
Crystal 专用编码和公开旧式对象行仍保留适配边界；字段编码、完整动作编码和 SDPA Trace
并非所有中间轴都固定，因此这不代表整个模型只有有限个执行图，也不保证长期内存已稳定。
此次没有引入 LightningDataModule；现有有界线程预取继续负责 CPU 数据加载。

### Scene 组批预算

Scene 编码在一个训练微批内部按实际交互 token 数排序、贪心组批，与完整轨迹的
`training.batching.max_trajectories` 分开控制。`runtime.scene_batching` 下可配置，训练和推理共用：

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| `max_scenes` | 32 | 一次 Scene 编码的场景数上限 |
| `max_entity_slots` | 8192 | 场景数 × 批内最大实体数的上限，包含实体 padding |
| `max_attention_cells` | 4194304 | 场景数 × Scene heads × 批内最大完整长度平方的上限 |

完整长度按当前 Scene 编码器的实际主体、地图及摘要 token 计算。使用
`--set runtime.scene_batching.max_scenes=32` 等完整路径覆盖，三项均须为正整数。
单个超预算场景保持完整、独立运行，仍受 `model.limits.scene_entities` 限制。
这些预算只约束 Scene 编码，不约束 Trace、动作查询或整个更新的峰值内存。
它们作为运行设置记录在 `run-config.json`，不改变权重格式，可以在续训时调整；
不同组批方式可能改变浮点归约顺序。

### 训练数据预取

`Dataset` 提供按索引读取。`training.loader.backend` 可选 `process`（默认）或
`thread`。进程模式使用 PyTorch `DataLoader` 和 spawn；线程模式直接交接已解码的
CPU 轨迹，避开跨进程序列化、反序列化和共享内存句柄传递。
`training.loader.workers` 默认0，保持同步加载；大于0时指定进程或线程数。
`training.loader.prefetch_batches` 默认1，控制每个 worker 预取的微批数；线程模式
最多保留 `workers × prefetch_batches` 个待交付微批，另有当前训练微批。
预取不改变已确定的微批顺序、梯度累积边界和断点位置，不提前创建 GPU 学习向量。
退出、异常或中断时取消尚未开始的线程任务，并等待正在读取的任务结束。
示例配置 `configs/train/scene-trace-20m.yaml` 使用1个线程、预取2个微批。
线程共享 Python GIL，增加线程数未必更快；预取仍会增加 CPU 内存占用。
修改加载器配置需要下次启动训练才生效，正在运行的进程不会热更新。

`data.catalog` 指定静态类别表文件。程序将静态词表与轨迹词表合并、冻结，续训时检查词表是否一致。
遇到未知类别时程序会报错，不会截断或替换成默认类别。静态目录也可能缺少未来新增机制的类别。

旧单步模型、PPO/ActorCritic 和旧模型迁移入口已退役，历史实验文件仍然保留。
当前没有强化学习训练入口。

全部合格轨迹参与训练，不再设置 `validation_fraction` 或 `split_seed`，
也不要求至少两个独立玩家/种子分组。缺少玩家标识的有效轨迹仍可训练。
每轮训练后的模型表现由自主游戏评估衡量，不计算留出集损失和动作准确率；
来源和引擎身份、动作合法性及词表契约仍保留；训练启动不扫描轨迹正文核对哈希。
含来源留出划分或离线验证阶段的旧训练状态不能直接续训；模型权重格式仍为 v8。

## 保存检查点和处理中断

训练更新期间第一次按 Ctrl+C，程序会完成当前累计更新，保存后退出；第二次按下会立即中断。
最近一次完整保存的检查点仍然可用，其中包含模型、两类优化器、调度器、数据位置、
全局更新步、Python／Torch／设备随机状态，以及当前阶段。

每次训练内的自主游戏评估开始前（包括 epoch 中点和结束位置），程序先保存完整检查点。
如果评估中断且评估配置不变，续训会先完成该检查点剩余的评估，再继续训练。
续训可以调整评估开关、频率、局数、超时或引擎；这些设置不影响模型和优化器恢复。
局数、难度、种子、停止预算或引擎改变时，当前轮评估使用独立结果目录重新开始，
不混用旧配置的部分结果，也不重复该轮已完成的训练更新。关闭评估或调整频率使该轮
无需评估时，直接完成该轮；已经完成、等待提交的评估保留原结果。
检查点格式和训练流程以代码中的人工版本维护；模型结构、优化器、批次计划及训练数据
仍需匹配，修改日志或执行方式不会自动改变这些版本。
完成局以原子写入保存；未完成局会用相同角色和种子从开局重跑，中断本身不计为死亡。
`checkpoint.every_updates` 控制常规保存间隔，默认每100次参数更新保存一次；
设为0可关闭按步保存。Ctrl+C和阶段切换仍会强制保存。
`every_epoch` 控制是否额外保留独立的 epoch 文件；`keep_last` 默认3，只保留最近3份
epoch快照，latest始终另外保留。新快照原子保存成功后才清理旧快照。
每个训练评估点还会保留独立的 `trace-eval-epoch-0001-round-0001-step-00000050.pt`
完整检查点，文件名记录 epoch、评估轮次和累计更新步；不受 `every_epoch` 或 `keep_last`
控制，也不会随 latest 更新而覆盖。恢复同一评估点时复用首次保存的文件；这些评估快照
不自动清理，磁盘占用随评估点数量增加。独立 `--evaluate` 不创建训练检查点。
例如 `--set checkpoint.every_updates=50 --set checkpoint.every_epoch=false
--set checkpoint.keep_last=2`。

## 查看训练状态

训练进程中的 Rich 界面显示实验、参数、阶段、进度、近期训练与自主游戏评估指标、吞吐、内存和检查点。
也可以从另一个终端查看状态，命令不会加载模型或启动引擎：

```sh
uv run --project . python -m cli.train --status --set output.directory=/path/to/experiment
```

输出目录中还会保存以下文件：

| 文件 | 内容 |
| --- | --- |
| `training-status.json` | 最近一次状态快照，不能单凭它判断进程是否仍在运行 |
| `run-config.json` | 完整训练配置 |
| `resolved-config.json` | 续训签名 |
| `parameters.json` | 参数分组统计 |
| `bootstrap-metrics.json` | 每个 epoch 的训练统计与自主游戏评估结果 |

Trackio 将日志保存在配置指定的本地目录，不上传至 Hub。`logging.dashboard_host`
配置监听地址，默认 `127.0.0.1`；`logging.dashboard_port` 配置端口，默认 `7860`。
示例配置使用 `0.0.0.0` 监听所有 IPv4 接口，其他设备通过训练机器的局域网地址访问。
独立看板和训练自动启动共用这两个设置，例如：

```sh
uv run --project . python -m cli.train --config configs/train/scene-trace-20m.yaml --dashboard \
  --set logging.dashboard_host=0.0.0.0 --set logging.dashboard_port=17860
```

看板不创建分享隧道；终端在监听所有接口时提供本机回环链接，并显示实际监听地址。
Trackio 按原生页面组织监控：Metrics 显示动作 CE、所选价值损失、教师强制准确率、
优化诊断与最终自主评估；System Metrics 显示性能、资源、批次规模与逐局评估进度；
Media & Tables 显示完整评估的逐局明细；Alerts & Reports 显示指标说明与评估摘要。
训练反馈随每次更新产生，评估进度随每局完成产生，不采集心跳或追加定时验证。

`train/teacher_forced_choice_accuracy` 只统计多候选选择；
`train/teacher_forced_action_accuracy` 要求一个完整动作内所有非强制选择均正确。
两者复用当前更新前的训练前向及真实前缀，不额外执行前向或自由解码；
没有适用选择时不记录准确率。这是训练批次拟合情况，不是独立验证或自主策略准确率。

`collapse/source/*` 与 `collapse/target/*` 每 20 次成功更新记录一次，沿用累计成功
更新步时钟；续训和跳过更新不会重置采样间隔。复用采样更新各 microbatch 的教师强制
logits，在设备上停止梯度并累计分子、分母，不额外前向，也不跨 microbatch 保留计算图。
只覆盖普通条件动作头中至少有两个合法候选的 source／target 选择，依据动作角色分类；
不包含操作、多选与专用 Crystal 选项头。各指标按选择点数量加权，而非平均 microbatch 均值：

- `count`：适用选择点数；没有适用选择时只记录此项为 0。
- `near_flat_fraction`：合法 logits 的最大值减最小值不超过绝对容差 `1e-5` 的比例，
  在 FP32 中统计；不把 padding 计入范围。
- `first_argmax_fraction`：argmax 落在第一个合法候选的比例；并列时采用 PyTorch 的首项规则。
- `accuracy_above_chance`：逐选择点的 `正确标记 - 1/N` 的均值，`N` 为该点合法候选数。
- `normalized_entropy`：逐选择点的 `H(p)/log(N)` 均值，均匀分布为 1、确定分布接近 0。

含非有限合法 logit 的行计入 `count`，并额外记录 `nonfinite_count`，但排除在其余指标
分母之外；全部行均非有限时省略其余指标。这些统计描述采样训练批次的分数形态，
需要结合候选数、准确率和真实游戏评估解读；它们不是表示坍缩的充分判据。

Trackio 的 `performance/update_seconds`（TensorBoard 中仍为 `train/update_seconds`）
包含本次累计更新的数据读取、前向、反向和优化器更新，
不含之后的日志、检查点保存和每轮自主游戏评估；不是整轮训练耗时。
续训沿用相同的 run_id，并按指标和全局更新步去重。Trackio 故障会显示在 Rich 中，
已完成的训练更新仍然有效。

当前 Trackio 0.25 本地看板从 SQLite 查询数据；SQLite 是看板的数据源，
也保留历史及续训的运行身份，不是额外启用的日志副本。保持本地看板时保留此存储。
`--set logging.trackio=false` 会关闭 Trackio 看板数据记录，训练检查点不依赖它。

Trackio 0.25.1 与 Hub 1.33.0 存在导入兼容问题，因此项目固定使用 huggingface-hub 1.31.0。
该版本也满足当前 Transformers 的依赖要求。

## 自主评估

默认评估全部五个角色，每个角色十局，难度为 A0；`evaluation.engine_workers` 默认为4。
20m 示例 YAML 设置 `evaluation.ascensions: [0, 5, 10]`，依次运行 A0、A5、A10，
每个难度五角色各十局，使用32个 worker、推理 batch 上限32，
并设置 `evaluation.rounds_per_epoch: 2`，
在选中的 epoch 中点和结束时分别评估。`every_epochs` 继续控制哪些 epoch 执行评估；
`rounds_per_epoch` 默认1，保持原来的 epoch 末评估。每轮都使用相同种子和局数。
可用 `--set evaluation.rounds_per_epoch=2` 覆盖。20m 示例每轮每个难度50局，
三个难度共150局，因此每个 epoch 共两轮、300局。
`evaluation.ascensions` 必须是非空、不重复、取值0到10的整数列表；布尔值不属于整数。
旧配置 `evaluation.ascension: 0` 仍表示单难度；两字段不能同时出现，包括 YAML 与
`--set` 的组合。列表模式的解析配置仅导出 `ascensions`，不会同时写入默认 `ascension`。
评估点按该 epoch 的更新计划均匀分布，只在完整更新边界触发；更新边界不足时合并重复点。
评估暂停训练、复用模型，完成后继续剩余训练；轮次和更新位置随检查点记录以支持恢复。
每个 worker 负责一个独立引擎的 I/O，主线程将已经就绪的决策合批调用共享模型。
`evaluation.inference_batch_size` 默认16，独立于引擎 worker 数。
`evaluation.batch_wait_ms` 默认0，立即处理就绪结果；可设为非负有限毫秒数，在首批引擎结果
就绪后，对仍在运行的请求最多追加一次有界等待，增加可合批的决策数。已有结果达到 batch
上限时跳过等待；窗口到期即推进，不要求凑满批次。
每局使用独立的 PolicySession：SDPA 保留 KV，GDN 保留 FP32 递归状态；不同历史长度
可以合批，padding 不进入有效历史。模型从开局自主决策，不读取示范动作或回放私有证据。
地图更新、动作语法、强制选择、完整历史和容量上限都沿用策略契约。

`evaluation.precision` 默认为 `inherit`，解析为训练运行时的有效精度；可显式设为
`fp32` 或 `bf16`。`evaluation.decision_mode` 默认为 `greedy`，可改为 `sample`。
例如 `--set evaluation.inference_batch_size=8 --set evaluation.precision=bf16
--set evaluation.decision_mode=sample`。
采样随机流绑定配置种子和游戏身份，不取决于临时 batch 行号或其他局的推进顺序。
精确同分的贪心动作按公开命令及候选编号稳定选择，不按随机对象引用决定；选牌时
`finish` 排在候选之后。此规则也用于训练准确率和离线贪心验证，不改变监督概率与梯度。
不同批量形状或对象排列的低精度舍入仍可能改变近似同分的贪心或采样动作，
不承诺跨执行模式逐动作完全相同，也不通过舍入分数合并近似同分候选。
`evaluation.json` 的 `execution` 记录有效精度、编译目标、批量容量、凑批窗口和决策模式。
贪心模式额外记录 `greedy_tie_break: public-command-v1` 并将它纳入评估身份；
旧随机引用平局规则的结果不会与修复后的评估混用。现有模型权重与预处理缓存仍可使用。
批量容量、worker 数和凑批窗口仅影响执行调度，修改后仍可恢复同一评估的已完成游戏。

Python 调用使用 `PolicySession(model, precision='bf16', seed=123)`；单局 `act` 返回
完整动作，`sample` 返回完整动作和 log-prob。`PolicySession.act_batch(sessions,
observations, spaces, sample=True)` 返回按请求排序的动作列表和 FP32 log-prob 张量。
同一批要求共享模型和有效精度，会话不能重复。强制选择的概率贡献为零，不消耗随机数；
推理失败会回滚整批会话本次新增的历史、地图/终止状态和随机状态。

原生自动确认使用与数据采集相同的自动推进规则。这些确认不会写入模型历史，也不计入模型动作数，
但会占用 `max_actions` 安全预算。每批自动推进最多32步，中间状态仍用于统计进度。

不同检查点复用固定种子组，程序会检查来源种子哈希，确保评估种子与训练来源隔离。
结果绑定模型权重、评估设置、有效引擎文件和训练来源组，只有兼容的结果才会进入同一份报告。
并发 worker 数、推理 batch 容量和编译目标不影响这项身份检查，中断后可以调整它们继续评估。
相同实际精度的 `inherit` 和显式配置属于同一方案。改变实际精度、决策模式、局数、难度、种子
或引擎会形成独立评估方案；目录和 Trackio 指标都带有方案身份，
因此新评估的日志不会被当作重复记录跳过。

每个难度继续使用独立身份及 `evaluations/epoch-.../evaluation.json`，分别记录胜利、死亡、
预算超时和引擎错误。加入其他难度不会改变已有单难度的目录与 journal 格式；中断后逐项复用
已完成结果。训练报告的多难度结果保留 `evaluations` 分项和带 `a0/`、`a5/`、`a10/` 前缀
的指标；终端、Trackio 实时计数、汇总及 `--status` 按难度展示，不计算跨难度混合胜率。
每个角色的胜率等于胜利数除以已完成尝试数，分母包含超时和引擎错误；每个难度的总指标为该难度各角色胜率的等权平均。
默认评估曲线只有角色等权胜率、平均累计到达层数、平均击败 Boss 数。
逐角色同类指标和局数放在评估文本汇总表中，不再展开为各角色曲线。
文本报告与逐局表按 epoch 和轮次分别保存；跳过参数更新导致多轮共享一个更新步时，
同一步的曲线点合并，但各轮报告仍独立保留。恢复同一轮不会重复写入。
完成局数、超时和引擎错误保留为运行状态；原始逐局结果继续保存。
查看胜率时，需要同时看局数和异常数。

引擎公开的 `floor` 是章内层数；累计到达层数由从第一章开始的连续公开观察，
累加各章实际观察到的最大章内层数得到，包含自动推进前后及终局观察，不假定固定章长。
原有 `act_reached`、`act_floor_reached` 仍分别表示章与章内层数。
旧记录缺少累计层数或观察不足时，该值保持缺失；层数与 Boss 均值只统计有值的记录。
评估期间不会更新模型，也不执行强化学习训练。

## 已验证的范围

历史配置使用协议和静态目录词表时共有684,255个参数：字段编码86,796、Scene主干100,608、
Scene结构与摘要1,856、Trace主干395,904、动作头及输入适配99,091。
其中566,352个由 Muon 管理，117,903个由 AdamW 管理。语料新增类别后，精确数量可能变化。
这些是旧配置记录，不代表当前 v8 实例。当前参数量使用 `--analyze`，本轮功能与资源验收见[模型输入改造](../validation/model-input-compute.md)。

模型测试覆盖了梯度、因果性、浮点关系mask、拼接顺序、缓存，以及在线会话隔离和回滚。
并发评估测试覆盖了进程清理、完成局持久化、种子隔离和中断续跑。
原生引擎的短烟测使用两个角色、两个worker，每局预算为四个原生动作；两局都正常达到预算上限，
没有引擎错误。尚未开展正式50局评估或完整训练，旧v4及更早版本的资源和拟合数字不作为v5的验收证据。

本机 MPS 已使用小夹具完成默认模型的一次 Muon＋AdamW 更新：2个有效动作，loss 4.501929，
裁剪前梯度范数9.341519，梯度和更新后参数均为有限值。这次运行验证了设备与优化器兼容，
尚未验证长局容量。真实本地 Trackio 已通过写入、恢复同一run_id、SQLite持久化和HTTP看板查询验证，
验证结束后已关闭服务。

## 测量资源用量

```sh
uv run --project . python -m cli.train --config configs/train/scene-trace-20m.yaml --measure
```

程序按真实 Trace token 数选择训练集中最长的一条完整轨迹，使用当前模型、精度、
优化器和 Scene 预算测试完整前向、反向及参数更新，不保存训练权重。
长度索引可用时不读取其他轨迹正文；无索引时逐条统计，不常驻全语料。

默认先预热一次，再计时三次，另做一次独立的内存诊断更新。可用
`--measure-warmup`（默认1）、`--measure-steps`（默认3）和
`--measure-memory-interval-ms`（默认10）调整。首次更新耗时单独记录；
预热次数为0时，首次更新也计入正式样本。内存采样不混入速度测量。
报告保存在输出目录的 `resource-measurement.json`，包含所选轨迹、Scene 拆组规模、
各次耗时、吞吐和内存诊断。MPS 报告采样峰值下界及实际采样间隔，
CUDA 报告 allocator 峰值；进程 RSS 是生命周期高水位。
MPS 当前分配、driver 内存与进程 RSS 有重叠，不能相加作为硬件峰值。

例如，临时将 Scene 三项预算翻倍后测量，不改默认 YAML：

```sh
uv run --project . python -m cli.train --config configs/train/scene-trace-20m.yaml --measure \
  --set runtime.scene_batching.max_scenes=64 \
  --set runtime.scene_batching.max_entity_slots=16384 \
  --set runtime.scene_batching.max_attention_cells=8388608 \
  --set output.directory=/tmp/autospire-resource-probe
```

最长 Trace 不一定包含最大的单个 Scene。测量只覆盖单轨迹微批，
不能保证所有场景布局、多轨迹微批和梯度累积组合都能运行。
训练入口不要求先通过小样本拟合，学习效果由训练曲线和评估结果判断。

无参数启动会读取默认 YAML；无 `--config`、单独使用 `--set data.dataset=...` 时采用基础默认值，
不会自动开启自主评估或 Trackio。日常运行建议显式提供 `--config`。

当前v8训练使用packed GDN-2，总有效token、段数与chunk数分别分桶；不再每层还原矩形。原dense公式用于参考接口，实际工作区与有界测量见[模型输入与计算验收](../validation/model-input-compute.md)。
