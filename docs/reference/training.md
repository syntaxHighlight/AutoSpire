# 训练配置与恢复机制

日常命令见[训练指南](../guides/training.md)。

## 调整训练配置

默认 Scene 宽度 d=64、摘要数 K=2，两个摘要按固定顺序拼成一个 D=128 的 Trace token。
Scene 和 Trace 各有两层、四个注意力头，loop=1，SwiGLU 中间宽度分别为176和344。
`scene_ffn_dimension`、`trace_ffn_dimension` 为0时，程序按各自模型宽度的8/3计算中间宽度，
再向上取8的倍数；也可以填正整数直接指定。层数、头数、loop、摘要数及资源上限都在 YAML 中。
模型和训练检查点使用 v6 格式，旧权重及优化器状态不会自动迁移。

已完成的预处理数据按显式格式和语义版本检查兼容性。源码指纹保留用于追溯，
不作为训练加载的硬门槛；模型实现优化不要求重新生成训练输入。
索引完整性、来源和词表绑定仍会校验。改变数据解释或准入语义时，必须更新对应版本。

Muon 默认学习率为0.02，momentum=0.95，adjust_lr_fn=original，负责更新隐藏矩阵；
embedding、归一化及输出头等其余参数由 AdamW 更新，默认学习率为0.0003。
优化器按模块职责分组，不能把所有二维参数都交给 Muon。全部优化器参数都可在 YAML 中配置。

### Trace 长度分桶与梯度累积

默认配置先打乱训练轨迹，再在每128条轨迹的窗口内按真实 Trace token 长度排序、组合微批，
最后打乱微批顺序，避免从短到长的固定课程。长度包含场景摘要、地图版本变化时注入的地图
token 和示范动作 token。每条完整轨迹仍独占 batch 的一行，沿用 causal＋padding mask，
不截断历史、不将多条轨迹拼到同一行。

| YAML 参数 | 默认配置 | 含义 |
| --- | --- | --- |
| `trace.bucket_size` | 128 | 排序窗口内的轨迹数；不是微批大小，0关闭分桶 |
| `trace.batch_tokens` | 4096 | 每个微批的补齐后 token 预算，即轨迹数×批内最长 Trace 长度；0关闭预算 |
| `training.batch_size` | 8 | 每个微批的完整轨迹条数上限 |
| `trace.accumulation_tokens` | 16384 | 一次更新累计的真实 Trace token 目标，不计 padding；0改用固定微批次数 |
| `trace.accumulation_steps` | 4 | 仅在 `accumulation_tokens=0` 时生效，累计多少个微批后更新 |

对应命令行参数为 `--bucket-size`、`--batch-tokens`、`--batch-size`、
`--accumulation-tokens` 和 `--accumulation-steps`。token 累积在完整微批结束时检查，
达到或超过目标即更新，因此可能超过目标一个微批以内；epoch 末尾不足目标的剩余部分也更新。
各微批先对损失求和并反向传播，更新前统一除以有效完整动作总数，再裁剪梯度并更新优化器；
不对微批均值取平均。token 目标控制处理规模，并不保证每次更新的有效动作数相同。

超过微批 token 预算的单条轨迹独立成批，但仍受 `model.max_trace_tokens` 硬上限约束；
超过模型上限会报错。token 预算不是显存保证，注意力成本还取决于长度平方和 Scene 的大小。
这些默认值是可调起点，尚未经过真实长轨迹吞吐与显存验收。

启用上述任一动态选项后，新数组数据集从索引取得长度，不读取轨迹正文来统计；
旧的无长度索引数据仍逐条统计，只保留整数长度，不常驻完整语料。
每个 epoch 的组批计划由种子确定，学习率调度按计划更新次数计算。
分桶和预算设置进入续训签名，续训时不能改变；当前训练流程的固定批次检查点可使用原配置续训，
不能直接切到新的默认组批配置。单独指定 `--dataset` 时仍采用关闭动态选项的解析器默认值。
Trackio／TensorBoard 的 `train/microbatches`、`train/trajectories` 记录每次更新的规模；
动态模式还记录 `train/trace_tokens`、`train/padded_trace_tokens` 和 `train/padding_fraction`，
可结合更新耗时与设备内存调整预算。

### GDN2 内核形状桶

MPS 上的 GDN2 按 `1、2、3、4、6、8、12…` 个 chunk 向上选择时间桶。
同一 batch 大小、模型维度、dtype 和时间桶复用 TileLang 内核，避免每个精确序列长度
都生成新版本。首次遇到新桶仍会编译；这与 `training.compile_query_head` 无关。

分桶只作用于 GDN2 内部存储和计算，真实长度、损失计数和梯度累积目标不变。
新增位置按 padding 处理，输出和输入梯度裁回真实长度。batch 大小仍按实际值处理，
因此内核数量也取决于 batch 上限和使用的模型配置。

时间桶会增加计算和工作区内存，`trace.batch_tokens` 不包含这部分额外补齐。
它与组批时的长度排序窗口是两种不同设置：前者减少内核形状，后者减少微批 padding。
更新代码后需重新启动训练进程才能使用新的分桶实现。

### Scene 组批预算

Scene 编码在一个训练微批内部按真实实体数排序、贪心组批，与完整轨迹的
`training.batch_size` 分开控制。`training` 下可配置：

| 参数 | 默认值 | 含义 |
| --- | ---: | --- |
| `scene_batch_size` | 32 | 一次 Scene 编码的场景数上限 |
| `scene_entity_slots` | 8192 | 场景数 × 批内最大实体数的上限，包含实体 padding |
| `scene_attention_cells` | 4194304 | 场景数 × Scene heads × 批内最大完整长度平方的上限 |

完整长度包含实体、所有区块头（含地图头）与摘要 token。对应 CLI 参数是
`--scene-batch-size`、`--scene-entity-slots`、`--scene-attention-cells`，均须为正整数。
单个超预算场景保持完整、独立运行，仍受 `model.max_entities` 限制。
这些预算只约束 Scene 编码，不约束 Trace、动作查询或整个更新的峰值内存。
它们作为运行设置记录在 `run-config.json`，不改变权重格式，可以在续训时调整；
不同组批方式可能改变浮点归约顺序。

### 训练数据预取

`Dataset` 提供按索引读取，预取由 PyTorch `DataLoader` 执行。
`training.data_workers` 默认0，保持同步加载；设为1可启用单个 CPU worker。
`training.prefetch_factor` 默认1，控制每个 worker 最多预取多少个微批，
对应CLI参数为 `--data-workers` 和 `--prefetch-factor`。预取不改变已确定的
微批顺序、梯度累积边界和断点位置，也不把学习向量放入 worker。
worker 使用 spawn，退出、异常或中断时会清理。预取会增加 CPU／共享内存占用，
建议先使用1个 worker、预取1个微批；它不是额外预载整个梯度累积更新。

`data.catalog` 指定静态类别表文件。程序将静态词表与轨迹词表合并、冻结，续训时检查词表是否一致。
遇到未知类别时程序会报错，不会截断或替换成默认类别。静态目录也可能缺少未来新增机制的类别。

旧单步模型、PPO/ActorCritic 和旧模型迁移入口已退役，历史实验文件仍然保留。
当前没有强化学习训练入口。

全部合格轨迹参与训练，不再设置 `validation_fraction` 或 `split_seed`，
也不要求至少两个独立玩家/种子分组。缺少玩家标识的有效轨迹仍可训练。
每轮训练后的模型表现由自主游戏评估衡量，不计算留出集损失和动作准确率；
来源和引擎身份、动作合法性及词表契约仍保留；训练启动不扫描轨迹正文核对哈希。
含来源留出划分或离线验证阶段的旧训练状态不能直接续训；模型权重格式仍为 v6。

## 保存检查点和处理中断

训练更新期间第一次按 Ctrl+C，程序会完成当前累计更新，保存后退出；第二次按下会立即中断。
最近一次完整保存的检查点仍然可用，其中包含模型、两类优化器、调度器、数据位置、
全局更新步、Python／Torch／设备随机状态，以及当前阶段。

每个 epoch 的训练更新完成后，程序先保存检查点，再执行自主游戏评估。
如果评估中断，续训会先完成该检查点剩余的评估，再进入下一个 epoch。
完成局以原子写入保存；未完成局会用相同角色和种子从开局重跑，中断本身不计为死亡。
`checkpoint.every_steps` 控制常规保存间隔，默认每100次参数更新保存一次；
设为0可关闭按步保存。Ctrl+C和阶段切换仍会强制保存。
`every_epoch` 控制是否额外保留独立的 epoch 文件；`keep_last` 默认3，只保留最近3份
epoch快照，latest始终另外保留。新快照原子保存成功后才清理旧快照。
对应CLI参数为 `--checkpoint-every-steps`、`--checkpoint-every-epoch`／
`--no-checkpoint-every-epoch` 和 `--checkpoint-keep-last`。

## 查看训练状态

训练进程中的 Rich 界面显示实验、参数、阶段、进度、近期训练与自主游戏评估指标、吞吐、内存和检查点。
也可以从另一个终端查看状态，命令不会加载模型或启动引擎：

```sh
uv run --project . python -m cli.train --status --output /path/to/experiment
```

输出目录中还会保存以下文件：

| 文件 | 内容 |
| --- | --- |
| `training-status.json` | 最近一次状态快照，不能单凭它判断进程是否仍在运行 |
| `run-config.json` | 完整训练配置 |
| `resolved-config.json` | 续训签名 |
| `parameters.json` | 参数分组统计 |
| `bootstrap-metrics.json` | 每个 epoch 的训练统计与自主游戏评估结果 |

Trackio 将日志保存在配置指定的本地目录，不上传至 Hub；看板绑定127.0.0.1。
`train/update_seconds` 包含本次累计更新的数据读取、前向、反向和优化器更新，
不含之后的日志、检查点保存和每轮自主游戏评估；不是整轮训练耗时。
续训沿用相同的 run_id，并按指标和全局更新步去重。Trackio 故障会显示在 Rich 中，
已完成的训练更新仍然有效。

Trackio 0.25.1 与 Hub 1.33.0 存在导入兼容问题，因此项目固定使用 huggingface-hub 1.31.0。
该版本也满足当前 Transformers 的依赖要求。

## 自主评估

默认评估全部五个角色，每个角色十局，难度为 A0；`evaluation.workers` 默认为4。
每个 worker 负责一个独立引擎的 I/O，主线程串行调用共享模型，每局使用独立的 PolicySession KV缓存。
当前尚未实现跨局模型合批。模型从开局自主决策，不读取示范动作或回放私有证据。
地图更新、动作语法、强制选择、完整历史和容量上限都沿用策略契约。

原生自动确认使用与数据采集相同的自动推进规则。这些确认不会写入模型历史，也不计入模型动作数，
但会占用 `max_actions` 安全预算。每批自动推进最多32步，中间状态仍用于统计进度。

不同检查点复用固定种子组，程序会检查来源种子哈希，确保评估种子与训练来源隔离。
结果绑定模型权重、评估设置、有效引擎文件和训练来源组，只有兼容的结果才会进入同一份报告。
并发 worker 数不影响这项身份检查，中断后可以调整并发数继续评估。
改变局数、难度、种子或引擎会形成独立评估方案；目录和 Trackio 指标都带有方案身份，
因此新评估的日志不会被当作重复记录跳过。

逐局结果保存在 `evaluations/epoch-.../evaluation.json`，分别记录胜利、死亡、预算超时和引擎错误。
每个角色的胜率等于胜利数除以已完成尝试数，分母包含超时和引擎错误；总指标为各角色胜率的等权平均。
查看胜率时，需要同时看局数和异常数。进度中的 act 与楼层表示当前章和章内楼层，不是累计总楼层。
评估期间不会更新模型，也不执行强化学习训练。

## 已验证的范围

使用协议和静态目录词表时，默认配置共有684,255个参数：字段编码86,796、Scene主干100,608、
Scene结构与摘要1,856、Trace主干395,904、动作头及输入适配99,091。
其中566,352个由 Muon 管理，117,903个由 AdamW 管理。语料新增类别后，精确数量可能变化。
这些数字描述当前模型实例，不能用来判断学习效果或长轨迹资源是否够用。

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
uv run --project . python -m cli.train --config configs/train/scene-trace.yaml --measure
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
uv run --project . python -m cli.train --config configs/train/scene-trace.yaml --measure \
  --scene-batch-size 64 --scene-entity-slots 16384 --scene-attention-cells 8388608 \
  --output /tmp/autospire-resource-probe
```

最长 Trace 不一定包含最大的单个 Scene。测量只覆盖单轨迹微批，
不能保证所有场景布局、多轨迹微批和梯度累积组合都能运行。
训练入口不要求先通过小样本拟合，学习效果由训练曲线和评估结果判断。

无参数启动会读取默认 YAML；单独使用 `--dataset` 时采用解析器基础默认值，
不会自动开启自主评估或 Trackio。日常运行建议显式提供 `--config`。
