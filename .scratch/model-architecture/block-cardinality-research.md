# 场景区块记录数量调查

2026-10-17。只调查当前 observation adapter、原生导出器和 protocol fixtures；没有修改实现或 ADR。场景类型→模板→区块→记录→字段；记录数不等于 token 数，也不预设每记录一个向量。

## 方法与限制

递归读取 tests/fixtures/protocol/*.json 中 autospire observations，调用当前 ObservationAdapter(game_build=24724944, ascension=0)。70 条编码成功；combat-actions.json 的 before/after 两条旧观察因 extension 字段不完整失败。计数以 adapter 构造实体为依据。attribute、power、intent、card_effect 按讨论归入所属记录，不单列区块。map_node 单独列，不能把其重复导出误认为必须每步输入。

当前是覆盖功能的少量 fixture，不是训练轨迹分布；同一 fixture 前后帧相关，存在比例不是游戏频率。本次没有获得覆盖晚局/特殊机制的完整训练观察分布，不用 replay 指令数推断对象容量。卡牌 deck 与战斗副本分别计数，不按牌种去重。

表格单元为 **最小/中位/最大 · 出现样例数/该 phase 样例数**，0 表示样例未出现，不代表该 phase 禁止此区块。中位使用标准偶数取均值，故与旧报告用上中位数略有差异。

## 常驻记录与持有物

context、player 在全部 phase 中均恰好 1；这是当前单玩家 adapter 构造规则，不是 fixture 猜测。

| phase | n | card | relic | potion |
|---|---|---|---|---|
| combat_play | 15 | 20/22/26 · 15/15 | 1/1/2 · 15/15 | 0 |
| map_select | 9 | 10/10/13 · 9/9 | 2/2/3 · 9/9 | 0/1/3 · 5/9 |
| card_select | 7 | 10/10/20 · 7/7 | 1/3/3 · 7/7 | 0/1/1 · 4/7 |
| card_reward | 6 | 13/13/14 · 6/6 | 2/2/2 · 6/6 | 1/1/1 · 6/6 |
| bundle_select | 3 | 16/16/16 · 3/3 | 2/2/3 · 3/3 | 0/3/3 · 2/3 |
| shop | 10 | 16/17/17 · 10/10 | 2/2.5/3 · 10/10 | 0/1/1 · 7/10 |
| event_choice | 2 | 10/10/10 · 2/2 | 1/2/3 · 2/2 | 0/0.5/1 · 1/2 |
| rest_site | 1 | 10/10/10 · 1/1 | 2/2/2 · 1/1 | 0 |
| reward_screen | 16 | 10/10/13 · 16/16 | 1/1/2 · 16/16 | 1/3/3 · 16/16 |
| game_over | 1 | 10/10/10 · 1/1 | 1/1/1 · 1/1 | 0 |

## 战斗附加记录与地图

| phase | n | enemy | pet | orb | map_node |
|---|---|---|---|---|---|
| combat_play | 15 | 1/1/3 · 15/15 | 0/0/1 · 2/15 | 0/0/1 · 2/15 | 0/0/64 · 2/15 |
| map_select | 9 | 0 | 0 | 0 | 64/64/67 · 9/9 |
| card_select | 7 | 0/0/1 · 1/7 | 0 | 0 | 53/64/64 · 7/7 |
| card_reward | 6 | 0 | 0 | 0 | 67/67/67 · 6/6 |
| bundle_select | 3 | 0 | 0 | 0 | 64/67/67 · 3/3 |
| shop | 10 | 0 | 0 | 0 | 64/64/64 · 10/10 |
| event_choice | 2 | 0 | 0 | 0 | 64/64/64 · 2/2 |
| rest_site | 1 | 0 | 0 | 0 | 64/64/64 · 1/1 |
| reward_screen | 16 | 0 | 0 | 0 | 67/67/67 · 16/16 |
| game_over | 1 | 0 | 0 | 0 | 62/62/62 · 1/1 |

## 决策与选择记录

| phase | n | choice | prompt | bundle | reward | reward_alternative | terminal |
|---|---|---|---|---|---|---|---|
| combat_play | 15 | 0 | 0 | 0 | 0 | 0 | 0 |
| map_select | 9 | 0 | 0 | 0 | 0 | 0 | 0 |
| card_select | 7 | 0 | 1/1/1 · 7/7 | 0 | 0 | 0 | 0 |
| card_reward | 6 | 0 | 1/1/1 · 6/6 | 0 | 0 | 1/2/2 · 6/6 | 0 |
| bundle_select | 3 | 0 | 1/1/1 · 3/3 | 2/2/2 · 3/3 | 0 | 0 | 0 |
| shop | 10 | 12/13/15 · 10/10 | 0 | 0 | 0 | 0 | 0 |
| event_choice | 2 | 2/2.5/3 · 2/2 | 0 | 0 | 0 | 0 | 0 |
| rest_site | 1 | 2/2/2 · 1/1 | 0 | 0 | 0 | 0 | 0 |
| reward_screen | 16 | 0 | 0 | 0 | 0/2/3 · 15/16 | 0 | 0 |
| game_over | 1 | 0 | 0 | 0 | 0 | 0 | 1/1/1 · 1/1 |

## 卡牌区按 zone 分解

zone 是记录字段；是否据此再拆卡牌子区块属于设计决定。draw 的数组顺序不是抽牌顺序。所有有效样例的 exhaust/play 均为 0，但 schema 和原生明确支持这两种 zone。

| phase | n | deck | hand | draw | discard | exhaust | play | offer |
|---|---|---|---|---|---|---|---|---|
| combat_play | 15 | 10/11/13 · 15/15 | 4/5/7 · 15/15 | 1/6/6 · 15/15 | 0/1/7 · 8/15 | 0 | 0 | 0 |
| map_select | 9 | 10/10/13 · 9/9 | 0 | 0 | 0 | 0 | 0 | 0 |
| card_select | 7 | 10/10/11 · 7/7 | 0/0/5 · 1/7 | 0/0/5 · 1/7 | 0 | 0 | 0 | 0 |
| card_reward | 6 | 10/10/11 · 6/6 | 0 | 0 | 0 | 0 | 0 | 3/3/3 · 6/6 |
| bundle_select | 3 | 10/10/10 · 3/3 | 0 | 0 | 0 | 0 | 0 | 6/6/6 · 3/3 |
| shop | 10 | 10/11/11 · 10/10 | 0 | 0 | 0 | 0 | 0 | 6/6/7 · 10/10 |
| event_choice | 2 | 10/10/10 · 2/2 | 0 | 0 | 0 | 0 | 0 | 0 |
| rest_site | 1 | 10/10/10 · 1/1 | 0 | 0 | 0 | 0 | 0 | 0 |
| reward_screen | 16 | 10/10/13 · 16/16 | 0 | 0 | 0 | 0 | 0 | 0 |
| game_over | 1 | 10/10/10 · 1/1 | 0 | 0 | 0 | 0 | 0 | 0 |

## 哪些约束可以成立

- 当前 adapter 固定 context=1、player=1（observation.py:128）。game_over 固定 terminal=1，其余 phase 不构造 terminal（:191）。card_select/card_reward/bundle_select 各构造 prompt=1，其余为 0（:201–276）。这些是当前 adapter 的数量契约。
- 卡牌总数是各 zone 导出记录之和。原生始终导出永久 deck；有 PlayerCombatState 时另导出 hand/draw/discard/exhaust/play（AutoSpireObservation.cs:138–148）。这些是不同实例记录，不能因牌种相同相消。offer 来自商店/选择等新增候选，不能总是假设 3。
- card_select/card_reward/bundle_select 可以发生在战斗内部，原生保留可见战斗状态（AutoSpireObservation.cs:130–136）。因此 card_reward、bundle_select fixture 中 enemy=0 不能推出模板永不需要敌人、宠物、球或战斗牌堆。场景模板要允许战斗上下文附加部分。
- 原生敌人列表枚举所有存活敌人；宠物、球、遗物等枚举当前集合，没有发现导出侧固定总上限（AutoSpireObservation.cs:150–195）。不把样例 enemy≤3、pet≤1、orb≤1、relic≤3 当上限。
- 药水仅导出非空槽位，记录数不等于槽位总数；usage/position 是每瓶字段（:158–163）。HasOpenPotionSlots 用于合法性，但观察导出侧未定义固定容量，不可依据样例最大3硬编码3。
- orb_slots 为当前 OrbQueue.Capacity（:560）；它是运行时容量字段，不是全游戏常量。pet/orb=0 也可能由角色、机制与阶段决定，不仅由 phase 决定。
- 商店 choice 包含购买卡牌/遗物/药水及服务等，而已持有 relic/potion 区不包含待售商品。商店候选卡额外存在 offer card，并与 choice 关联；不能把两者计数合并。ObservationChoices 通过 inventory 各列表.Count 枚举，未在导出层固定数量（AutoSpireNoncombat.cs:165–194）。
- 事件/休息 choice 分别枚举 CurrentOptions/Options（AutoSpireNoncombat.cs:124,149）。奖励枚举 _pendingRewards（AutoSpireRewards.cs:151）。这些是动态集合，fixture 2–3 等不提供可靠极限。
- reward_screen 的奖励区可以为空（有效 fixture 有1/16为空）；不要把非空作为此场景成立的必要条件。
- bundle_select 样例全是2 bundle、每个合计3张即6 offer；原生逐 bundles.Count 与 bundle 内卡枚举（AutoSpireObservation.cs:210 起），没有发现全局必须2×3的保证。
- card_select 的可选卡通常直接引用既有 card 记录；prompt 中 candidates 关系不意味着需要再复制一套卡记录。min/max_select 是选择数量约束，不是候选区容量。
- map 的53–67是样例节点数，combat中13/15没有map只是fixture覆盖情况。地图节点总数、当前可达节点数和当前地点是不同的数量。

## 可据此做的决定

可确定“固定类型与字段布局、可变记录数量”，并明确0记录如何表达。暂不能按 fixture 最大值确定固定对象槽位容量。若要固定容量，需要游戏机制上界或新真实轨迹的分布与溢出处理。当前可证明的固定单记录部分仅 context/player，以及对应 phase 的 prompt/terminal。属性、意图等归属列表的内部容量仍需要单独设计，不能因本表未计数就认为它们成本为零。

完整逐样例统计与失败原因见 block-cardinality-data.json。
