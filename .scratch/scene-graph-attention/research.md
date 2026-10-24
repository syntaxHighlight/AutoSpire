# Scene 全图结构表达与 attention bias：官方方案对照

核对日期：2026-10-23。本文只做架构选型，不改模型。论文/源码版本分别注明；仓库 `main` 链接是本次浏览时的上游当前源码入口，不是不可变 commit。

## 当前约束与结论

[ADR 0006](../../docs/adr/0006-unified-scene-transformer.md) 要求所有当前可见实体、地图节点、区块状态和摘要 token 进入统一双向 Scene Transformer；以带方向的类型关系 bias 表达归属/跨对象连接。当前实现的 `relation_bias` 将类型 embedding 映射为两个方向各 `heads` 个标量，再写入 dense `[batch, heads, tokens, tokens]` mask；现阶段偏置只表达已观察到的直接 typed edge。Scene 为 128 维、4 heads、默认两层并共享循环；全图只在首次可见或静态地图更新时进入 Scene，平常每步保留当前节点和合法目的节点，两个 128 维摘要（拼接为 256 维）进入 Trace 历史。[ADR 0008](../../docs/adr/0008-complete-action-policy.md) 明确这些边界。

**优先顺序建议：先做低成本有向入/出度基线，并与有向可达/最短距离 bias 做小范围对照；不要默认采用 RWSE/LapPE。若实际 token 数和 MPS dense mask 成本成为瓶颈，再评估稀疏注意力。** 前两类是关系/结构表达选择，稀疏路线才会改变注意力连接与 kernel。GraphGPS 是可组合配方，不是单一 bias。上述方案本身都不会解决跨决策步只保留两个 Scene 摘要所造成的地图信息压缩：它们只能让全图在被编码的那一步更有结构地交互。若后续需要任意非当前地图节点信息，需另行设计按 map-version 持久化的表示/可查询记忆；这属于跨步状态设计，不应误归因于 attention bias。

## 本次数据抽样

[候选和 Scene 布局统计](candidate-stats.json) 来自 finalized 数据集 `.local/data/replay-traces-all`：2957 条成功轨迹中固定随机种子 20261023 无放回抽 128 条（4.33%），逐轨迹只读扫描，无模型前向、训练或 replay。在这个抽样子集上按当前 seed42、batch_size8、bucket_size128、batch_tokens4096 规则模拟得到 32 个 microbatch，**并非完整训练 epoch 的实际 microbatch 重放**。数据身份/指纹和范围保存在 JSON；抽样扫描约 50 秒，未做全量统计。

103508 条条件查询的候选 C 为 p50=3/p90=5/p99=9/max194；其中强制选择 22178 条。少数 event_choice/choose_option 行最大194，794条该类条件查询中27条至少32候选、25条至少128候选。对上述模拟 microbatch 求和，当前全局补齐 `Σ(Q*Cmax)=6143813`，有效 `ΣC=325464`，加权膨胀18.88倍；逐 microbatch 膨胀中位8.24倍。按各行 C 的2次幂分桶、暂不对桶内行数额外补齐，候选槽位共379600（有效槽位的1.17倍）；这是容量估算，不是实测速度。只计算 branching 行的对应值为4827801、303286、357422。最大单 microbatch 全局矩阵803742元素；按BF16估算1.53MiB，branching CE输入626426元素按FP32估算2.39MiB。**dtype是容量假设，未运行模型确认实际dtype；这些单张量大小也不是训练峰值内存，不能解释既有数GiB峰值差。**

多选头按每次selection action去重后的候选全集（含finish）中位7/p90=17/p99=27/max44，共2568次决策。原始ArrayScene计47674个：实体中位173/p90=258/max1950；map node中位59/p90=66/max77。关系边均值193/p90=268/max1962。**这些Scene统计在模型map剪枝之前，不能当作实际attention长度或密度**；JSON中的operations/scene_types直方图按查询行计数，不是按完整动作/Scene去重计数。目前没有Scene稀疏注意力的MPS速度证据。

候选建议：内部训练/评估保持按候选宽度分桶的logits，在桶内计算CE、argmax、已选log-prob并按原动作分母归约，避免随后再次全局 `_pad_rows`；强制选择不进入CE，完整public `ActionScores` 仅在调用方需要时显式物化。只给CE加分桶、却仍强制创建全局dense `ActionScores`，不能去掉主要的padding分配。本次只确定方案，没有实现或速度验证。

## 三条最相关路线

### 1950实体异常值追查（同一抽样，补充）

[具体场景证据](scene-outliers.json)：轨迹 `bef25c255a63112c` 的零基 step529，`EVENT.CRYSTAL_SPHERE:minigame`。原始1950实体由1607 attribute、242 choice、39 card、49 map_node、10 relic、各1 potion/context/player构成。按policy顺序复现 `prepare_map_input` 后只留1个地图节点，实体1902，加15 headers和2 summaries，实际singleton长度1919；预算允许合法超大singleton，且不额外做32对齐。原始关系1962条，剪枝后1899条。其关系修正位置包括正反方向，约占token对0.10%；padding mask是另一项。

这242个choice不是242个独立事件：协议将11×11棋盘的每格各复制为Small/Big两种工具动作，全部记录可见格状态，仅未揭格合法，见[engine.md](../../docs/engine.md)与[原生契约测试](../../tests/game/engine/test_crystal_sphere.py)。坐标、棋盘尺寸、剩余次数、hidden等stats继续逐项展开为attribute，导致token数放大。尚未设计去重方案，不能直接丢弃已揭格（可见奖励仍有上下文价值）或改掉动作引用。

当前该singleton的4-head稠密bias有14730244元素，按BF16/FP32分别为28.10/56.19MiB（dtype容量假设，不含其他attention中间量）。**关系修正稀疏，不意味着全局attention权重稀疏**：非边位置仍有QK内容分数。应区分三条路线：保留完整attention且在kernel内按边加入bias（减少物化内存）；改变attention连接为稀疏图（改变数学）；减少重复token/分层表达（改变输入架构）。当前标准调用先构造dense mask，并未提供按边直接计算的接口；sparse bias若转回dense，不能省掉该分配。按边融合的前后向尚未实现或验证。

| 路线 | 增加的表达与代价 | 对本需求的适配/丢失 | 复用判断 |
|---|---|---|---|
| **Graphormer：最短路径/多跳边 attention bias** | 节点侧编码入/出度；每头把节点对 shortest-path distance 编成 bias，并可聚合多跳路径上的边特征。比当前直接边 bias 多了非邻接节点间的拓扑距离与路径类型。官方实现显式构造 `[B,H,N,N]` bias，Transformer 仍是全连接，注意力及 bias 空间/计算仍为 `O(N²)`。超长/不可达路径需要截断或专门桶；原实现分子任务的多跳边输入并不自动等于任意有向游戏地图路径语义。 | 最贴近“保留统一全局注意力、加强原生边关系之外的拓扑”的增量实验。为地图边定义有向距离/路径方向时能表达方向；若直接借无向 shortest path 或只按距离聚合，会丢掉方向、边类型顺序及同距不同路径的信息。shortest-path bias 只给每一对节点一个距离及至多选中的最短路径边特征，不表示全部分叉、汇合或替代路径；它是拓扑辅助信号，不是全图结构/节点内容无损摘要。全图仍需完整在场，压缩到 Trace 后不能凭 bias 恢复节点内容。 | **借 bias 设计，需按本项目有向关系重写/适配，不直接移植数据预处理或整层。** [论文 v5](https://arxiv.org/abs/2106.05234)；[Microsoft 官方实现 `GraphAttnBias`](https://github.com/microsoft/Graphormer/blob/main/graphormer/modules/graphormer_layers.py) 对 spatial_pos 与 edge_input 生成 per-head dense bias。论文首次提交 2021-06-09，v5 修订 2021-11-24。 |
| **GraphGPS：PE/SE + 局部消息传递 + 全局注意力** | 组合三项：位置/结构编码、带边局部 message passing、global attention。其论文提出线性 `O(N+E)` 复杂度是通过将局部真实边聚合与全连接 Transformer 解耦并选用线性全局机制；**使用标准 global Transformer 时仍是 `O(N²)`**。可只借用节点级 PE/SE 加到 token 表示，不必换掉 AutoSpire 的 Scene 堆栈；但具体编码要审查有向图适用性（见下方限制）。 | PE/SE 可让实体/地图 token 带全图结构身份，避免每一对节点都物化新的 dense bias；结构到 token 的注入并不等价于给每个有向实体对显式编码关系，移除 pair bias 会损失关系对的类型/方向可控性。局部 MPNN 可直接聚合 typed/directed 边，但会改变 ADR 0006 的统一交互架构且可能弱化一步内远距离直接交互。PE 可由静态地图预先算，但不替代跨步保存节点内容/摘要。对有向图应避免把默认无向化的 LapPE 当作有向位置编码。 | **首选只借 PE/SE 模块思想；GraphGPS 整套是重构，不是 Drop-in。** 官方 repo README 当前列 LapPE/RWSE/SignNet/EquivStableLapPE、GatedGCN/GINE/PNA 与 Transformer/Performer/BigBird，基于 PyG/GraphGym；其安装指引明确使用 `pytorch-cuda=11.7`、PyG 2.2，故此实现不能视为 M4 Pro MPS 可直接用。论文 v4（2023-01-15 修订，NeurIPS 2022）：[论文](https://arxiv.org/abs/2205.12454)；[官方源码/README](https://github.com/rampasek/GraphGPS)。 |
| **Exphormer：稀疏图注意力 + 虚拟全局节点** | 保留输入图边作为局部注意力边，叠加常度 expander 边与少量连到所有节点的 virtual nodes；常度和固定数量 global nodes 时论文给出线性于节点/边数的稀疏注意力复杂度。无需 `[N,N]` dense pair bias。 | 稀疏连接可保留原生有向 typed 边（实现时须保留两个方向/边型），virtual nodes 提供全局汇聚/广播；但普通实体对不再每层直接互相注意，expander 是额外归纳偏置且不等价于任意真实关系。跨步仍只保存 virtual/summary 的低维内容；不能保证恢复先前地图节点特征。 | **仅作后续稀疏架构设计参考，不建议现在作为 MPS Drop-in。** 作者官方 repo 依托 GraphGPS/PyG 系列；GraphGPS 自身环境列 CUDA 11.7 与 `pyg-lib` CUDA wheel。该证据说明原配方不是本项目 MPS 运行时的现成验证路径，不能据此断言理论上无法移植；MPS/CPU 稀疏算子性能与可微覆盖均未知，需项目内验证。论文 2023-03-10：[论文](https://arxiv.org/abs/2303.06147)；[作者官方代码](https://github.com/hamed1375/Exphormer)；论文/Google Research 对其三类连接和线性边数的说明：[Google Research 概览](https://research.google/blog/exphormer-scaling-transformers-for-graph-structured-data/)。 |

## 更接近跨步地图需求的例子：编码一次，再按状态查询

Kool 等人的 ICLR 2019 [Attention, Learn to Solve Routing Problems!](https://wouterkool.github.io/publication/attention-learn-to-route/) 将整张图编码成每节点向量，再根据不断变化的路径状态选择下一节点。[作者实现](https://github.com/wouterkool/attention-learn-to-route/blob/master/nets/attention_model.py) 的 `AttentionModelFixed` 保留所有节点 embeddings；`_precompute` 一次计算节点 key/value/logit-key，`_get_log_p` 用当前状态构造 query 并更新合法动作 mask。它保留图级摘要，也保留可逐节点查询的记忆，而不是只留下图级摘要。

对 AutoSpire 的借鉴是按已观测 `MapVersion` 编码静态节点/边，再让当前 Scene/Trace 状态查询地图节点记忆；visited/current 等动态状态应进入查询或单独的动态融合。该例子的几何路由任务并不直接解决本项目有向 typed edges、地图逐步揭示或战斗对象交互，因此这是架构参考，不能直接移植整个模型。训练时若复用可训练节点向量，应在同一次前向计算图内共享并累计各步梯度；不能跨优化器更新长期复用旧权重生成的向量，也不能以 detach 静默切断训练。拓扑距离等确定性特征可按静态版本缓存；在线固定权重推理的 learned cache 则需在地图或模型版本变化时失效。此路线需要改变 ADR 0008 的地图输入/历史读取边界，尚未实施或测量。

## 有向拓扑编码注意事项

GraphGPS 当前 `main` 的 [`posenc_stats.py`](https://raw.githubusercontent.com/rampasek/GraphGPS/main/graphgps/transform/posenc_stats.py) 将 RWSE 定义为随机游走矩阵 `P^k` 的对角 landing probability；其 `get_rw_landing_probs` 用源点 out-degree 行归一化构造 `P=D_out^-1 A`，再取 `diag(P^k)`（源码 L168-L209）。因此，若 Scene 地图确实是无自环有向 DAG，则任意正步数都不可能回到起点，所有这些 RWSE 特征为零；对带自环或环的图则不一定为零。另该实现先按 `is_undirected` 决定 Laplacian 输入，若为有向图就调用 PyG `to_undirected`（L42-L54），故该分支的 LapPE 会丢方向。Graphormer 的 GraphGPS 预处理使用 NetworkX `DiGraph` 求 shortest paths，但每对只存一个 shortest path 及其边类型（[`graphormer_encoder.py`](https://raw.githubusercontent.com/rampasek/GraphGPS/main/graphgps/encoder/graphormer_encoder.py)，L13-L26、L53-L82）；同样不是所有分叉/汇合路径的完整表示。这里是对上游 `main` 当前源码的核对，不固定 commit；迁移前需锁定具体版本并复核。

## 最小对照实验

1. 固定 ADR 0006 的 Scene 架构、参数规模、样本/初始化/训练步数及 MPS 路径，比较当前 direct typed-directed bias、仅加有向 in/out-degree token 特征、以及有向可达/最短距离 per-head bias（后二者分开消融）。不要默认用 RWSE 或无向 LapPE；单独报告图结构相关验证切片与完整验证指标，避免因位置维度参数而混淆容量。
2. Graphormer 消融先只加有向最短距离 per-head bias；其后才测距离+路径 edge type。报告最大真实 Scene token 数下 bias 峰值内存、MPS 前向/反向时间和可变长度行为。不要把纸面 `N²` 或 CUDA/GPU 论文 benchmark 当作 M4 Pro 预测。
3. 单独验证跨步问题：构造地图静态版本首次注入后若干步，查询目标是非当前且非合法候选的地图信息时，当前 Trace 的两个 summaries 是否仍含有策略所需信号；再与显式 map-version memory/cache 的小实验比较。此测试验证跨步状态，不能由同一次 Scene 消融替代。
4. 只有在真实地图规模使 dense bias/attention 成为瓶颈时，建立 Exphormer 风格 prototype；记录实际 attention edge 数、跨节点层数/可达性、MPS 是否支持所需 sparse autograd 与端到端吞吐。其注意力稀疏化属于 kernel/连接图改变，应与 bias 表达实验分开。

## 适用限制

以上论文主要在图基准/分子数据上报告结果，不给 AutoSpire 的游戏地图语义或 128D、4-head、4 个有效层（2 独立层循环 2 次）、M4 Pro MPS 的直接质量/速度保证。GraphGPS 的 linear-complexity 取决于具体 global-attention 选择，而不是“混合架构”自动保证；Exphormer 的稀疏复杂度也不证明当前 MPS runtime 有高效 kernel。节点 PE 若从完整静态地图预计算，训练/推理输入只能使用该时刻已观测地图，不能通过 PE 引入地图静态更新之前未知的未来节点/边。

## 普通 Scene 附件检查（2026-10-23，只读）

[统计证据](ordinary-scene-stats.json)独立以 seed20261023 从2957条成功轨迹无放回抽32条（1.08%，不是前述128条样本的完整复查），按轨迹原序调用 `scene_map_input(..., required_refs=step.structure.references)`；即使排除水晶球，也推进其地图版本。只排除精确 `EVENT.CRYSTAL_SPHERE:minigame` 上下文，普通事件及奖励/战斗内选牌仍保留。计12218个非终局普通Scene，其中8796个combat_play。本样本未出现bundle_select，不宣称全库覆盖。无模型前向、反向、训练或引擎执行。

地图裁剪后N的p50/p90/p99/max为116/204/263/307，加15 headers和2 summaries后的逻辑L为133/221/280/324。这里是有效token长度，**不是实际混合batch的padding长度或缓存签名**。属性占所有实体53.30%，所有附件（再含power/intent/card_effect）合计59.14%；属性中87.35%直接归属于card，11.16%归属于relic。常见字段为damage、block、cards及Exhaust等关键词；instance/keyword/preview/visible分别保留来源。

示例最大战斗：`4a11c1bf302f9055` 的零基step768，裁剪后307实体，包括195 attribute、84 card、6 power、2 intent、2 card_effect、13 relic及其余对象。84是不同区域的卡牌记录，不是84张手牌；不能按牌名或相同种类去重。总逻辑L=324，若仅收拢attribute，该帧L=129。样本中属性及其它附件与全部合法动作引用、示范动作引用的交集均为0，未发现附件的非归属跨边；此结论也与当前原生动作适配器的目标类型限制一致，但不代表未来协议永远不能选择附件。`ActionStructure.references`是全部合法命令与多选候选的引用并集，不是只查示范路径。

保留power/intent/card_effect节点、仅移除attribute全局位置的理想容量对照：L的p50/p90/p99/max为71/112/133/163；ΣL²由285545255变为76871590，减少73.08%。combat_play占原ΣL²的86.29%。这是**逻辑attention面积**，不含batch补齐、局部聚合开销、FFN或kernel效率，不是端到端速度/峰值内存收益。主代理核对了场景数、各type计数、属性父节点计数、N与L恒等式以及分场景面积之和，均一致。

建议下一步只做一个小范围架构对照：将attribute作为所属对象的内部字段，保留每条kind/source/availability/数值特征及实例归属，power/intent/card_effect继续独立进入全局Scene。实现须批量编码并按owner组织，避免每对象Python调用或串行GRU抵消收益。不能直接将同名amount相加，也不能把learned聚合称为数值等价或质量无损；被移除的是每个属性独立的全局attention K/V及summary直接读取它的能力。该试验改变ADR0006的全附件token选择，需要显式设计与对照验证，当前尚未实施。验收入口可复用scene input/encoder、协议actions及complete actions测试，并用同一数据划分、训练步数评估held-out完整动作NLL/准确率与实测成本。
