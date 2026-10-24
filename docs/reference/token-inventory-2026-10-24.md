# 当前 token 设计盘点

2026-10-24，AutoSpire 当前工作区，模型格式 `scene-trace-v8`。

当前普通 Scene 已把可折叠的 `attribute` 聚合进直接所属对象。Power、Intent、CardEffect 仍各占一个位置。关系本身不占 token，而是给对象对的 attention 分数添加偏置。普通场景还固定包含 15 个区块头和 4 个摘要位置。

200 条轨迹的抽样覆盖 78,543 个非终局 Scene。有效 Scene 长度的中位数为 75，P99 为 145，样本最大值为 205。剩余关系中，`owned_by` 占 85.37%；当前适配器固定把五类对象连接到唯一玩家，包括尚未选择的 offer 卡。它提供对象到玩家的结构提示，但没有增加可由当前对象类型和玩家根推导之外的信息。

本轮只记录现状和待讨论问题。模型实现、输入协议与已接受的架构决策保持原状。

## 1. token 在各层的含义

| 所在位置 | 一个位置代表什么 | 当前宽度 | 数量如何变化 |
| --- | --- | ---: | --- |
| 原始观察实体 | 一个对象、属性或附属记录；保留精确原始字段 | 结构化数据 | 随场景变化，尚未决定 attention 位置 |
| 普通 Scene | 一个保留对象、区块头、摘要，或可选 owner 属性槽 | 128 | 对象位置数加 19；当前没有额外 owner 属性槽 |
| 水晶 Scene | 整张棋盘的一个卷积通道、公共资源或摘要 | 128 | 4 个通道、资源数、4 个摘要 |
| 完整 Action 编码器 | 操作或一个带语义角色的动作组件 | 128 | 普通动作通常 1 至 3 个组件，多选随选择数增加 |
| Trace 的 Scene 位置 | 当前 Scene 的 4 个摘要按顺序拼接 | 512 | 每个非终局决策一个位置 |
| Trace 的 Action 位置 | 完整动作组件经独立编码器汇总 | 512 | 每个已完成动作一个位置 |
| 动作头临时查询 | 当前操作、源对象、目标或多选阶段的查询 | 256 | 随解码阶段变化，不增加 Trace 位置 |

类别 embedding、数值 embedding、关系类型和动作角色都参与向量构造；它们各自不必占一个 Transformer 序列位置。游戏命令中的字符串 token 也不等于 Scene 或 Trace 位置。

普通场景的计算路径如下。水晶分支在第 5 节单列。

```mermaid
flowchart TD
    A[公开观察及合法动作引用] --> B[字段编码和地图静态去重]
    B --> C[普通属性按直接 owner 聚合]
    C --> D[对象位置加区块头和摘要]
    R[保留关系] -->|方向关系偏置| E[Scene 双向 Transformer]
    D --> E
    E --> F[4 个摘要拼接为一个 Trace Scene 位置]
    E --> G[可寻址对象表示]
    F --> H[Trace 历史上下文]
    H --> I[条件动作头]
    G --> I
    I --> J[完整动作组件编码]
    J --> K[一个 Trace Action 位置]
```

## 2. 当前运行配置

| 配置项 | 当前值 | 对 token 的影响 |
| --- | --- | --- |
| `dimension` / `heads` | 128 / 4 | Scene 每个位置 128 维，每头 32 维 |
| `field_dimension` | 0，派生为 128 | 字段编码器输出宽度；与 Scene 等宽时主投影为恒等映射 |
| `owner_slots` | 1 | 属性聚合向量加到主体，不新增属性摘要位置 |
| `summary_tokens` | 4 | Scene 固定 4 个可学习摘要位置 |
| `scene_layers` / `scene_loops` | 2 / 2 | 每个 Scene 执行 4 层，只有两层独立参数 |
| `scene_ffn_dimension` | 0，派生为 344 | 逐 token 的 SwiGLU 中间宽度 |
| `crystal_channels` | 4 | 水晶棋盘生成 4 个通道 token |
| `trace_backend` | `gdn2` | 当前历史主干使用 GDN-2 |
| Trace 宽度 | 512 | `dimension × summary_tokens` |
| `trace_layers` / `trace_loops` | 6 / 4 | 历史主干执行 24 层，六层独立参数 |
| `action_head_dimension` / `value_head_dimension` | 256 / 128 | 动作查询与价值头分别投影，不改变历史位置数 |

配置来源为 [scene-trace.yaml](../../configs/train/scene-trace.yaml)。其中 `summary_tokens` 后的注释仍写 Trace 宽度为 384，实际计算值为 512。旧架构文档中的 2 摘要、256 维 Trace 是起步配置，不能作为当前参数值。

## 3. 普通 Scene 的位置组成

| 位置类型 | 构成 | 数量 | 用途与输出 |
| --- | --- | --- | --- |
| 对象主体 | 类型专属字段投影，加可折叠属性聚合，再加所属根区块 embedding | 每个保留对象一个 | 参与对象交互；可寻址对象供动作评分和完整动作编码使用 |
| 独立附件 | Power、Intent、CardEffect，或必须独立保留的 attribute | 随输入变化 | 保留附件内容与实例引用，通过关系偏置表达直接归属 |
| 区块头 | 区块类型 embedding 加区块状态 embedding | 固定 15 个 | 表达区块的存在、空、不适用、未知和无静态更新 |
| Scene 摘要 | 每个摘要位置独立的可学习向量 | 固定 4 个 | 参与全部 Scene 层，输出按索引顺序拼接为 Trace 输入 |
| owner 属性摘要槽 | 聚合后的属性向量加属性槽 embedding | 当前为 0 | 仅 `owner_slots=2` 时，每个有折叠属性的 owner 增加一个位置 |
| padding | 为分桶计算补齐的无效位置 | 随执行分组变化 | 屏蔽为 key 的位置；不计有效 token |

15 个区块头分别为 `context`、`player`、`card`、`enemy`、`pet`、`orb`、`relic`、`potion`、`prompt`、`choice`、`bundle`、`reward_alternative`、`reward`、`terminal` 和 `map_node`。区块不适用时仍有对应头部，用状态 embedding 区分。`terminal` 区块头在普通非终局 Scene 中仍占位置；真实终局实体不进入策略的 Scene/Trace 编码。

状态集合为 `present`、`empty`、`not_applicable`、`unknown`、`no_update`。普通序列顺序是摘要、区块头、对象交互位置。实体及附件都带所属根区块的 embedding，附件没有另一个独立附件区块头。

普通 Scene 的完整 token 轴向上对齐到 32 的倍数。分组还受 Scene 数量、实体槽位和 attention 单元预算限制；超预算单场景保留完整输入，不额外做桶对齐。下文的 padding 数字只计算单场景对齐，没有模拟训练 microbatch 中多个 Scene 的共同补齐。

### 字段如何组成一个对象向量

每种实体有固定字段布局。当前默认每个类别字段或语义身份字段编码为 8 维，每个数值字段也编码为 8 维；拼接这些向量和适用的比例特征后，经该实体类型独立的线性层投影到 128 维。

卡牌、敌人、遗物等模型身份字段共用语义 identity embedding；其他类别字段使用各字段自己的词表。这个身份描述牌种、敌人种类等内容，不是当前场景实例的 `ref`。`ref` 用于定位实例和路由，不作为学习特征；同名卡牌保持独立实例。

数值编码同时使用可用性状态、数值桶和连续量级特征。常见离散值有专门桶，超出常见范围的值保留量级特征。原始整数或十进制系数、符号、尺度仍保存在输入数组里；学习到的 8 维表示不保证能还原原数值。玩家另带 HP 和能量比例，敌人、宠物另带 HP 比例；比例输入包含有效性信息。

### 属性聚合的边界

可折叠的 `attribute` 先经过字段编码和共享 `owner_fields` MLP，再按直接 owner 求和。当前 `owner_slots=1` 把这个和加到 owner 的主表示上。属性名、来源和数值参与各属性向量的编码，求和会压缩这组属性的表示。

以下属性保留独立位置：完整合法动作集合引用的属性、参与非 `attribute_of` 关系的属性，以及自己还拥有子属性的属性。布局只读取公开观察与完整合法引用，不读取示范答案。已经折叠的属性及其归属边退出全局 attention。

Power、Intent、CardEffect 不走这条折叠规则。当前样本里 `attribute_of` 的剩余边数为零，这是抽样结果；代码仍支持必须独立保留的属性。

### 附件独立寻址复核

同一批 200 条轨迹的 78,498 个普通 Scene 中，四类附件都没有被完整合法动作集合直接引用，也没有参与归属树之外的关系。水晶的 45 个 Scene 使用专用布局，单独核对，没有纳入普通附件的可合并计数。

| 附件类型 | 原始出现次数 | 当前独立位置数 | 合法动作直接引用 | 非归属跨边端点 | 自身拥有子附件 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `attribute` | 5,481,300 | 0 | 0 | 0 | 0 |
| `power` | 276,614 | 276,614 | 0 | 0 | 62,263 |
| `card_effect` | 144,181 | 144,181 | 0 | 0 | 0 |
| `intent` | 105,537 | 105,537 | 0 | 0 | 0 |

跨边统计排除了类型匹配的 `attribute_of/effect_of/intent_of` 归属树边，包括附件作为子节点和父节点的两端。未发现 owner 缺失、多 owner、归属类型错误、悬空目标或环，最大归属链深度为 2。

有子附件的 Power 出现在 35,723 个普通 Scene 中。它们需要先把子属性聚合进 Power，再把完整 Power 表示聚合进所属对象；这不要求 Power 保留全局 attention 位置。原始树只合并叶子的保守计数会保留这些 Power，两阶段聚合则没有因动作引用或跨边而必须保留的附件。当前样本可进一步减少 526,332 个有效位置。

| 候选布局 | 平均长度 | P50 | P95 | P99 | 最大 | 有效长度平方和比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 当前布局 | 78.09 | 75 | 123 | 145 | 205 | 1.0000 |
| 两阶段聚合附件，保留区块头 | 71.39 | 69 | 107 | 125 | 162 | 0.8186 |
| 两阶段聚合附件，并将区块状态融入 context | 56.40 | 54 | 92 | 110 | 147 | 0.5331 |

候选长度保持水晶分支不变；最后一项移除普通 Scene 的 15 个区块头，保留 4 个摘要。数字是有效布局的计数结果，没有模拟混合分桶或测量运行速度。聚合是否保留足够的学习信息仍需验证。

游戏端的选择接口进一步限定了候选类型。当前 sts2-cli 的适配基准为 v0.111.0、build 24724944；在其支持的动作路径中，这四类附件没有直接选择或执行通道。

| 原生路径 | 实际对象类型与处理 |
| --- | --- |
| 普通卡牌选择 | `GetSelectedCards(IEnumerable<CardModel>, ...)` 保存卡牌列表，执行时按索引返回其中的 `CardModel` |
| 卡牌奖励 | 从 `CardCreationResult.Card` 生成卡牌候选；其他奖励选择使用独立 `CardRewardAlternative` |
| 卡包选择 | 候选是 `IReadOnlyList<IReadOnlyList<CardModel>>`，选中卡包包含卡牌对象 |
| 战斗与药水目标 | 对外合法目标从存活敌人生成，执行端将其解析为 `Creature` |

普通多选由 [HeadlessCardSelector](../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.CardSelector.cs) 实现；候选序列化见 [AutoSpireObservation](../../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs)，战斗执行见 [CombatActions](../../vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.CombatActions.cs)。Python 的 [ActionStructure](../../src/game/action_structure.py) 虽然接受通用引用字符串，生产端传入的候选仍受这些原生类型限制。

观察适配器也只为这四类附件生成对应归属边，Power 另可拥有子属性；当前没有把它们接入其他跨对象关系的生成路径。原生接口约束与样本结果一致：针对当前支持的游戏路径，新设计可以将附件视为对象内部结构，无需保留专门的附件动作指针或通用独立寻址分支。输入边界仍可校验引用类型，遇到不符合支持范围的输入时报错。

此结论覆盖当前适配器支持的玩法及其目标版本。未反编译全部游戏 DLL，也没有把结论扩大到未适配的交互或其他游戏版本。

## 4. 实体类型和字段清单

字段名与当前 `LAYOUTS` 一致。`kind` 在不同实体中表示该类型自己的类别或模型身份。普通路径中除 `attribute` 的条件折叠、终局过滤和地图更新裁剪外，下面的记录各有独立位置；水晶棋盘的 choice/attribute 走专用分支。

| 类型 | 类别字段 | 数值字段 | 功能和保留规则 |
| --- | --- | --- | --- |
| `context` | `phase`、`boss`、`room_type` | `ascension`、`act`、`floor`、`round` | 场景阶段、房间及进度；地图节点也接收 Act 特征 |
| `player` | `kind` | `hp`、`max_hp`、`block`、`gold`、`energy`、`max_energy`、`stars`、`orb_slots`、`player_turn` | 玩家资源和回合状态；附加 HP、能量比例 |
| `card` | `kind`、`zone`、`card_type`、`rarity`、`target_type`、`cost_kind`、`star_cost_kind`、`exhaust_on_next_play`、`retain_this_turn`、`sly_this_turn` | `cost`、`star_cost`、`upgrade`、`position` | 每张卡的独立实例；zone 区分所在区域，手牌位置单独编码 |
| `enemy` | `kind` | `hp`、`max_hp`、`block`、`position` | 敌人实例；附加 HP 比例 |
| `pet` | `kind` | `hp`、`max_hp`、`block` | 宠物实例；附加 HP 比例 |
| `orb` | `kind` | `position`、`passive`、`evoke` | 球体种类、顺序及被动和激发数值 |
| `relic` | `kind`、`status` | `counter`、`stack_count` | 遗物状态、计数和层数 |
| `potion` | `kind`、`target_type`、`usage` | `position` | 药水使用条件、目标类型及位置 |
| `power` | `kind`、`stack_type`、`power_type` | `amount` | 独立效果；effect_of 指向玩家、敌人或宠物 |
| `intent` | `kind` | `damage`、`hits` | 独立意图；intent_of 指向具体敌人 |
| `card_effect` | `kind`、`effect_type` | `amount` | 独立卡牌附魔或负面效果；effect_of 指向卡牌 |
| `attribute` | `kind`、`source` | `amount` | 名称、来源和数量；满足条件时聚合到直接 owner |
| `map_node` | `kind` | `row`、`col`、`visited`、`current` | 地图节点及访问状态；额外加 Act 投影 |
| `choice` | `kind`、`action`、`context` | `enabled`、`price` | 商店、事件或休息选项；含可用状态和价格 |
| `reward` | `kind`、`model_id` | `amount`、`enabled` | 奖励种类、模型身份、数量与可用状态 |
| `prompt` | `kind`、`source` | `min_select`、`max_select`、`cancelable` | 选择约束记录，包含来源、数量限制和取消条件 |
| `bundle` | 无 | `size` | 卡包实例，member_of 连接卡包成员 |
| `reward_alternative` | `kind`、`after_selected` | 无 | 奖励替代选择及选择后的行为 |
| `terminal` | `kind` | 无 | 原始终局记录；策略跳过其 Scene/Trace 编码 |

## 5. 地图和水晶分支

地图首次可见或静态拓扑、已知静态信息变化时，全图进入当前 Scene。后续场景保留当前节点与合法目的节点；`visited/current` 变化不触发全图重发。地图节点使用 `kind/row/col/visited/current` 字段，并额外接收当前 context 的 Act 数值 embedding 投影。节点之间的 `map_edge` 仍使用关系 bias。静态去重后的信息由 Trace 历史承接，地图没有独立历史位置。

水晶棋盘当前固定为 11×11。Small 记录提供每格公开字段，Big 记录提供工具选择和坐标映射。格子及其属性先按 owner 聚合，加归一化坐标投影，再经过两层 3×3 卷积。每个输出通道的整张棋盘展平为 121 维，经共享线性层投影到 128 维，并加该通道的独立身份向量。

这些通道与 context、player、potion 及实际合法的其他目标资源进入共享 Scene Transformer。资源按 owner 聚合，并带区块 embedding。此入口添加 4 个 Scene 摘要，不添加 15 个普通区块头，不构造关系 bias，也不做普通 Scene 的 32 对齐。动作端通过 tool/x/y 选择棋盘位置；通道 token 本身不是可点击格子。

抽样中的 45 个水晶 Scene，实际总长度为 10 的有 12 个、11 的有 9 个、12 的有 24 个。均值 11.27；P50、P95 和最大值均为 12。前面讨论中“水晶全部为 12”的说法不准确，分位数不能代表所有样本。

## 6. 当前关系表达

关系以 `(source, type, target)` 存在于输入中。字段聚合后，仍保留的边映射到交互位置。关系 embedding 经线性投影，为每种关系得到两组各 4 个 head 的标量，分别作用于 source 读取 target 和 target 读取 source。多条关系对同一分数的贡献相加。当前普通 attention bias 张量形状为 `[B, 4, N, N]`，包含关系加值和 padding 屏蔽；它在同一 Scene 栈的层与循环间复用。

| 关系 | 样本边数 | 占比 | 当前用途 |
| --- | ---: | ---: | --- |
| `owned_by` | 3,726,525 | 85.3723% | card、relic、potion、orb、pet 指向 player |
| `effect_of` | 420,795 | 9.6401% | Power 指向玩家、敌人或宠物；CardEffect 指向卡牌 |
| `intent_of` | 105,537 | 2.4178% | 意图指向敌人 |
| `candidate_for` | 41,157 | 0.9429% | 候选卡、替代奖励或卡包指向选择约束记录 |
| `map_edge` | 32,378 | 0.7418% | 地图节点之间的拓扑连接 |
| `choice_in` | 32,015 | 0.7334% | choice、reward 指向 context |
| `offered_by` | 6,583 | 0.1508% | offer 卡指向提供它的 choice 或 reward |
| `member_of` | 36 | 0.0008% | 卡牌属于某个卡包 |
| `attribute_of` | 0 | 0% | 属性指向直接 owner；本样本在聚合后全部移出全局交互 |

总计 4,365,026 条边。样本中没有重复的同类型有向边，也没有同一有向对象对具有多个关系类型的情况；实现仍支持累加，不能把这些样本特征改成协议限制。

### owned_by 到底提供什么

当前 `ObservationAdapter` 给所有 card 都添加 `owned_by(player)`，不按 zone 区分。`zone=offer` 的卡也有这条边，因此它不表示卡牌已经进入玩家牌组。relic、pet、orb、potion 同样固定连接 player。当前普通场景要求一个 player 根，因而这些边可由实体类型和 player 根确定。

“关系可推导”与“删除后模型行为不变”是两件事。现有 bias 可以直接提高或降低对象与玩家之间的注意力分数；删除它会改变结构提示和训练过程。判断是否保留，应区分额外观察信息与模型是否需要这条显式连接。`offered_by` 则指向具体提供者，不能用 `owned_by` 替代。

## 7. 实际数量分布

样本从 2,957 条成功预处理轨迹中，以 seed `20261024` 按轨迹无放回随机抽取 200 条。共读取 78,667 条记录，其中 124 条为终局，78,543 条进入 Scene 统计；全部读取已有 derived 缓存，失败数为零。场景百分比按决策点计数，较长轨迹自然贡献更多 Scene。

| 规模口径 | 平均 | P50 | P90 | P95 | P99 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 地图静态去重前实体数 | 187.47 | 179 | 265 | 295 | 348 | 1,947 |
| 地图静态去重后实体数 | 129.93 | 120 | 211 | 240 | 292 | 1,898 |
| 聚合后交互位置数 | 59.10 | 56 | 93 | 104 | 126 | 186 |
| 加区块头和摘要后的有效长度 | 78.09 | 75 | 112 | 123 | 145 | 205 |
| 单场景对齐后的长度 | 93.55 | 96 | 128 | 128 | 160 | 224 |

原始实体和交互位置的总体统计都包含水晶分支，但两者的对应方式不同。水晶的大量 choice/attribute 原始记录转成少量卷积通道，不能把这部分减少全部归因于普通属性折叠。

按实际有效 attention 位置累加，共有 6,133,775 个 token 出现次数。同一对象在多个决策中重复出现会分别计数。

| 位置类别 | 总数 | 占有效 attention 位置 |
| --- | ---: | ---: |
| 普通对象与独立附件 | 4,641,806 | 75.6762% |
| 普通区块头 | 1,177,470 | 19.1965% |
| 普通摘要 | 313,992 | 5.1191% |
| 水晶通道 | 180 | 0.0029% |
| 水晶公共资源 | 147 | 0.0024% |
| 水晶摘要 | 180 | 0.0029% |

普通路径共有 10,123,106 个地图去重后的原始实体，5,481,300 个 attribute 全部折叠，剩余 4,641,806 个成为对象交互位置。下面的 P50、P95 和最大值均以全部 78,498 个普通 Scene 为分母，包含该类型缺席时的零值。占比只在普通对象交互位置中计算，不包含区块头和摘要。

| 类型 | 原始总数 | 保留位置总数 | 保留占比 | 出现 Scene 数 | 每 Scene P50 / P95 / 最大 |
| --- | ---: | ---: | ---: | ---: | --- |
| `card` | 3,016,347 | 3,016,347 | 64.9822% | 78,498 | 37 / 67 / 114 |
| `relic` | 586,857 | 586,857 | 12.6429% | 78,498 | 6 / 18 / 26 |
| `power` | 276,614 | 276,614 | 5.9592% | 56,590 | 3 / 10 / 22 |
| `card_effect` | 144,181 | 144,181 | 3.1061% | 32,675 | 0 / 10 / 60 |
| `map_node` | 105,755 | 105,755 | 2.2783% | 78,498 | 1 / 2 / 74 |
| `intent` | 105,537 | 105,537 | 2.2736% | 60,011 | 1 / 4 / 6 |
| `potion` | 88,402 | 88,402 | 1.9045% | 56,090 | 1 / 3 / 4 |
| `enemy` | 86,266 | 86,266 | 1.8585% | 60,112 | 1 / 3 / 6 |
| `context` | 78,498 | 78,498 | 1.6911% | 78,498 | 1 / 1 / 1 |
| `player` | 78,498 | 78,498 | 1.6911% | 78,498 | 1 / 1 / 1 |
| `orb` | 22,425 | 22,425 | 0.4831% | 10,462 | 0 / 2 / 9 |
| `choice` | 18,865 | 18,865 | 0.4064% | 3,084 | 0 / 0 / 15 |
| `reward` | 13,150 | 13,150 | 0.2833% | 6,569 | 0 / 2 / 8 |
| `pet` | 12,494 | 12,494 | 0.2692% | 11,922 | 0 / 1 / 2 |
| `prompt` | 6,109 | 6,109 | 0.1316% | 6,109 | 0 / 1 / 1 |
| `reward_alternative` | 1,796 | 1,796 | 0.0387% | 1,796 | 0 / 0 / 1 |
| `bundle` | 12 | 12 | 0.0003% | 6 | 0 / 0 / 2 |
| `terminal` | 0 | 0 | 0.0000% | 0 | 0 / 0 / 0 |
| `attribute` | 5,481,300 | 0 | 0.0000% | 0 | 0 / 0 / 0 |

卡牌与遗物合计占普通对象位置的 77.63%。这只反映出现频率，不能据此判断对策略的贡献。固定区块头占全部有效 attention 位置约 19.20%，其成本值得在下一轮布局设计中单独检查。

水晶分支的资源位置为 context 45、player 45、potion 57，共 147 个。45 个棋盘各有 121 个格子，这些格子进入卷积字段输入；整张棋盘的 4 个卷积通道才进入 attention。原始水晶观察里的 1,177 个 card、450 个 relic、42 个 card_effect 和 45 个 map_node 在该样本的专用分支中没有成为独立 attention 位置。

### 按场景类型观察有效长度

| 场景类型 | Scene 数 | P50 | P95 | P99 | 最大 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `combat_play` | 56,812 | 82 | 126 | 148 | 204 |
| `reward_screen` | 8,314 | 50 | 72 | 81 | 94 |
| `card_select` | 4,307 | 82 | 129 | 152 | 205 |
| `map_select` | 4,179 | 51 | 77 | 113 | 132 |
| `card_reward` | 1,796 | 51 | 73 | 82 | 97 |
| `event_choice` | 1,189 | 57 | 104 | 114 | 128 |
| `shop` | 1,036 | 72 | 95 | 104 | 113 |
| `rest_site` | 859 | 52 | 76 | 83 | 95 |
| `crystal` | 45 | 12 | 12 | 12 | 12 |
| `bundle_select` | 6 | 44 | 44 | 44 | 44 |

样本中 96.68% 的 Scene 有效长度不超过 128。最长的 1% Scene 贡献有效长度平方和的 3.70%。这批输入没有出现由少量超长 Scene 支配平方项的情况；样本最大值不代表整个语料的上限。

### 关系改成 token 的规模对照

| 假设布局 | P50 | P95 | P99 | 最大 | token 总量比 | 有效长度平方和比 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 当前布局 | 75 | 123 | 145 | 205 | 1.000 | 1.000 |
| 每条保留关系新增一个 token | 127 | 223 | 267 | 402 | 1.712 | 3.023 |
| 归属随对象表示，仅其余关系新增 token | 76 | 125 | 153 | 224 | 1.018 | 1.038 |

第二个候选只在计数时排除了 `owned_by/effect_of/intent_of/attribute_of`；它还没有对应的模型实现。每条现有有向边计一个 token，源和目标角色表达方向，没有额外复制反向边。规模比例没有计入新结构编码的成本，也没有衡量耗时或学习质量。

## 8. 完整动作和 Trace

动作符号表共 19 项：`buy_card`、`buy_potion`、`buy_relic`、`choose_option`、`discard_potion`、`end_turn`、`finish`、`leave_room`、`leave_rewards`、`take_reward`、`skip_reward`、`play_card`、`remove_card`、`select_bundle`、`select_card_reward`、`select_cards`、`select_map_node`、`select_reward_alternative`、`use_potion`。每个决策只评分当前合法集合；这些符号不是每个 Scene 都添加的 19 个位置。

| 动作组件 | 内容来源 | 编码方式 |
| --- | --- | --- |
| `operation` | 操作符 embedding | 每个完整动作一个 |
| `source` | 当前 Scene 的对象输出，经动作头对象投影 | 普通动作的源对象 |
| `target` | 当前 Scene 的对象输出，经动作头对象投影 | 需要目标的普通动作 |
| `selected` | 当前 Scene 中各被选对象的输出 | 多选按提交顺序逐个保留 |
| `tool` | 水晶 Small/Big 两种工具 embedding | 水晶动作专用 |
| `x`、`y` | 坐标的缩放值、`log1p` 和是否为零三个特征 | 共享数值映射，使用不同角色 |

动作组件先投影到 128 维，叠加角色 embedding、正弦顺序位置和动作组件长度编码。两层、4-head 双向 Transformer 处理这些组件，归一化后按有效位置求均值，再投影为一个 512 维 Action 历史向量。这里没有额外的可学习 Action 摘要 token。

多选命令末尾的 `finish` 表示提交，它参与动作语法和停止评分，不作为完整 Action 编码器的独立组件。角色表还包含 `stop`，用于动作头的停止语义。动作头的查询、合法候选及前缀更新都发生在当前决策内部，不新增 Trace 位置。

Trace 按 Scene、完整 Action 交替排列。每个 Scene 的 4 个 128 维摘要直接拼成一个 512 维位置，完整 Action 也汇总成一个 512 维位置。等待动作时，历史可以暂时以 Scene 结束。真实终局只提供监督标签，不增加 Scene、Action 或 Trace token。动作内部的多次选择只有在引擎返回新观察时，才产生下一个 Scene。

价值头读取 Scene 和完整 Action 的 Trace 输出，分别预测四个胜率 logit。这四个数是预测输出，不增加任何输入位置。

## 9. 下一轮设计需要回答的问题

1. `owned_by` 是否仍需要显式结构提示。当前输入中的这部分关系可由类型推导；需要比较删除后的学习表现，不能只按边数判断收益。
2. Power、Intent、CardEffect 是否继续独立。它们携带对象状态和具体归属，任何合并或 owner 标识方案都要保持两个同种实例的区别。
3. 15 个区块头是否全部保留。当前普通 Scene 无论适用区块多少都支付这 15 个位置；区块状态也具有空、不适用、未知、无更新的区别。
4. Scene 摘要数与 Trace 宽度是否解耦。目前调整摘要数量或 Scene 宽度会同时改变历史主干宽度。
5. 新的实例绑定如何处理重排和引用重命名。`ref` 当前只做路由；若引入结构标识，需要明确其生命周期、对动作指针的影响和跨调用稳定性。

现有类型、关系、可寻址性与隐藏信息边界都属于输入契约。新的布局可以改变学习表示，但需要继续保留完整合法动作、源和目标角色、公开数值状态以及对象实例区分。上面的样本没有测量 Action 组件长度分布、跨轨迹 microbatch padding 或各类 token 的学习贡献；这些不能从频数表推断。

## 10. 来源和复核

字段与布局来自当前工作区源码；样本长度、关系与类型计数保存在 [统计证据](../validation/evidence/token-inventory-2026-10-24/inventory.json)。证据记录数据索引指纹、词表指纹、随机种子、所选轨迹和相关源码摘要。工作区存在未提交改动，单独的 Git HEAD 不能完整标识本次实现。

| 内容 | 主要入口 |
| --- | --- |
| 实体字段和字段向量 | [tensors.py](../../src/encoding/tensors.py)、[numbers.py](../../src/game/numbers.py) |
| 区块和附属记录 | [scene_input.py](../../src/encoding/scene_input.py) |
| 属性折叠和引用保留 | [owner_layout.py](../../src/encoding/owner_layout.py) |
| Scene token 排布与关系 bias | [scene_encoder.py](../../src/encoding/scene_encoder.py) |
| 关系的原始生成 | [observation.py](../../src/game/observation.py) |
| 地图更新和裁剪 | [map_input.py](../../src/encoding/map_input.py) |
| 水晶通道、公共资源和坐标动作 | [crystal.py](../../src/policy/crystal.py) |
| 完整动作内部编码 | [complete_action.py](../../src/policy/complete_action.py) |
| Scene/Action 历史组装 | [scene_trace.py](../../src/policy/scene_trace.py) |

相关决策为 [ADR 0006](../adr/0006-unified-scene-transformer.md)、[ADR 0007](../adr/0007-concatenated-scene-trace.md)、[ADR 0008](../adr/0008-complete-action-policy.md) 和 [ADR 0010](../adr/0010-model-input-compute.md)。统计复核包括各类型计数求和、Scene 长度逐值对照、关系数求和和分位数检查；本轮没有运行训练或修改模型。
