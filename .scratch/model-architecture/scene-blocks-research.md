# 场景模板区块调查

2026-10-17。只调查当前代码；不选择 token 形态，不修改实现或 ADR。采用用户确认层级：场景类型 → 模板 → 区块 → 记录 → 字段。旧 ADR 的摘要/EMA 路线正在重新讨论，不能把它当作本报告必须保留的条件。

## 核心结论

当前 10 个 decision 是交互阶段，不完全等同于房间类型。尤其 card_select/card_reward/bundle_select 可以嵌套在战斗中，不能用这三个名字替换并丢掉战斗对象。推荐以 decision 选主模板，再按真实观察附加战斗上下文。room_type 继续作为上下文字段；不要把每种事件、卡牌来源都展开成新的场景类型。

所有模板都有上下文 1 条、玩家 1 条，并保留持有的卡牌/遗物/药水。卡牌、遗物、药水允许集合为空；“必有区块”并不等于必有记录。其他区块按观察实际存在条件出现，不根据样例数量推游戏上限。

## 10 × 区块矩阵

符号：必=模板有该区块（集合可为空）；1=恰一条；可=由状态/观察决定；—=当前 adapter 不为该 phase 构造该类专属对象。卡牌区同时容纳持有与展示卡牌，以 zone 与关系分清角色。

| decision | 上下文 | 玩家 | 卡牌 | 持有遗物 | 持有药水 | 战斗附加组* | 选项 choice | 选择约束 prompt | 礼包 bundle | 奖励替代项 | 奖励条目 | 终局 |
|---|---:|---:|---|---|---|---|---|---|---|---|---|---|
| combat_play | 1 | 1 | 必 | 必 | 必 | 可，正常战斗启用 | — | — | — | — | — | — |
| map_select | 1 | 1 | 必 | 必 | 必 | 可* | — | — | — | — | — | — |
| card_select | 1 | 1 | 必 | 必 | 必 | 可，支持战斗内 | — | 1 | — | — | — | — |
| card_reward | 1 | 1 | 必 | 必 | 必 | 可，支持战斗内 | — | 1 | — | 必 | — | — |
| bundle_select | 1 | 1 | 必 | 必 | 必 | 可，支持战斗内 | — | 1 | 必 | — | — | — |
| shop | 1 | 1 | 必 | 必 | 必 | 可* | 必 | — | — | — | — | — |
| event_choice | 1 | 1 | 必 | 必 | 必 | 可* | 必 | — | — | — | — | — |
| rest_site | 1 | 1 | 必 | 必 | 必 | 可* | 必 | — | — | — | — | — |
| reward_screen | 1 | 1 | 必 | 必 | 必 | 可* | — | — | — | — | 必 | — |
| game_over | 1 | 1 | 必 | 必 | 必 | — | — | — | — | — | — | 1 |

*战斗附加组不是单一实体类型：敌人区、宠物区、球区，以及玩家/卡牌的战斗字段。Native 的 enemy 来自仍进行中的战斗；pets/orbs/战斗牌堆来自 PlayerCombatState 是否非空（game_over 显式设空）。Python adapter 对这些列表不按 phase 拒绝。因此非战斗行不能从 schema 严格证明“永远为零”；这是生命周期条件，而不是承诺非战斗会有敌人。稳妥模板应按实际观察保留，接入时验证 phase 与战斗状态一致性。正常战斗的敌人也不凭 phase 断言至少 1（观察过渡/特殊机制需证据）。

map_select 另有“当前可选地图节点引用集合”，由 legal_actions 提供；不是 choice 实体。完整地图块见后文。

## 区块记录语义和数量表达

- 上下文：1。phase、room_type、act、floor、boss、ascension；round 仅已认定战斗时可用。动态地图位置/访问状态应在新模板显式安排，当前 adapter 仍放在 map_node 字段。
- 玩家：1。角色、生命/格挡/金币，以及适用时的能量、星数、球槽、回合；玩家 powers 属记录内部附属信息。
- 卡牌：0..N，当前观察所有 card 记录。N = deck + hand + draw + discard + exhaust + play + 新增 offer；其中 selection 候选可能已经在前述区而不新增。不要对相同 kind 去重。deck 与战斗实例不能按牌名合并。
- 持有遗物：0..R，玩家 Relics 中每个实例一条，含 counter/status/stack_count/stats。
- 持有药水：0..P，非空药水实例一条，保留 slot index。数量不是总槽数，空槽需另有容量字段或合法性事实。
- 敌人：0..E，存活且实际可见敌人实例，每条包含其 intents/powers；不要把每个 intent 误当敌人。
- 宠物：0..T，存活宠物实例；球：0..O，保留队列位置。
- 选项 choice：0..C。shop 商品/服务/离开；event_choice 当前事件选项（包括 disabled）；rest_site 当前休息操作（包括 disabled）和允许时的离开。
- 选择约束 prompt：card_select/card_reward/bundle_select 恰 1。包含 source、min/max/cancelable 与候选引用关系；不是用户所谓“场景输入模板”，建议叫“选择约束记录”，避免 prompt 双义。
- 礼包 bundle：0..B，实际 _pendingBundles 每包一条，成员是卡牌引用。观察代码未给统一全游戏上限。
- 奖励替代项：0..A，card_reward 提供的 Skip 等替代操作；不是卡牌，after_selected 有意义。
- 奖励条目：0..W，当前 _pendingRewards；kind 属 gold/potion/relic/card/special_card/card_removal。不是一个条目对应一张牌：card 常表示打开后续选牌，special_card 才有具体实例引用。
- 终局：1，victory/defeat。

本报告不给 N/R/P/E 等猜测上限。集合构造由运行时列表驱动；容量需要游戏约束与更多数据佐证，fixture 极值只可做样例范围。

## 卡牌区是否分子区

建议逻辑上一个卡牌区，记录固定保留 zone；展示时可按 zone 分子区，二者信息等价前提是显式保留 zone，且不制造重复记录。七个合法 zone 为 deck/hand/draw/discard/exhaust/play/offer。hand 保留可见 position，draw 不编码抽牌顺序。候选身份由 candidate_for 关系表示，不靠 zone=offer 推断：card_select 候选可能来自 hand/deck/discard 等已有实例。不同场景下相同 card schema 可以复用；商店报价不能塞入所有 card 都必有的费用字段（费用是使用成本，price 是购买价格）。

## 商品、奖励和卡牌关系

商店卡牌有 card 记录 + choice 记录，两者不是内容重复：card 保存牌的机制；choice 保存价格、enabled、buy_card 与展示上下文，choice.card 引用牌。商店遗物/药水当前只导出 choice(kind/action/price/stats)，并未加入持有 relic/potion 列表。不能把商店商品当已持有物品，也不能凭编码器给它补造未导出的完整物品字段。

礼包只保存成员引用；卡牌内容仅在卡牌区一份。card_reward 的 prompt 候选引用卡牌，alternatives 独立记录。reward_screen 的 special_card 用 offered_by 关联具体 card；普通 card 奖励还没有候选牌，必须等实际 card_reward 观察，不能提前编码未来候选。

注意现有 adapter 给所有 card（包括 offer）都加 owned_by player。新模板不应据此声称 offer 已归玩家所有，应以 zone 和 offered_by/candidate_for/member_of 解释实际角色。这是旧关系语义过宽的事实，值得在 schema 设计中纠正，尚未修改实现。

“离开商店”是 choice；“离开奖励界面”是零参数 legal action，不是 reward 记录；“结束回合”也不是对象。不能为了统一计数虚构每个动作都对应一个对象。

## 地图

当前 Native 每个 observation 都导出 ObservationMap，adapter 也每次建立 map_node。已确认的新设计将静态地图块在 Act 首次可见时独立输入，仅可见拓扑/已知节点信息变化时更新。场景模板应保留当前位置/楼层/访问状态；map_select 另外保留当前合法节点引用供寻址。它们不能被误计作每个场景都要再次输入全部地图节点。此为设计与旧实现的明确差异，而非当前代码已经实现。

## 证据入口

- src/autospire/game/observation.py:109：10 phases；:121 战斗检测；:128 context/player；:159 reward；:194 terminal；:201 bundle；:223 card_reward；:254 card_select；:277 map；:318 choice；:346 持有物；:410 card zones；:495 enemy。
- vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs:130：战斗中嵌套选择仍保留战斗观察；:138 deck；:140 pcs 与各牌堆；:150 活敌人；:175 pets；:185 relics；:192 orbs；:199–263 选择候选；:267 map legal candidates；:545–571 权威 v2 输出。
- vendor/sts2-cli/src/Sts2Headless/AutoSpireNoncombat.cs:96–211：event/rest/shop choice 构造；卡牌 offer 加入和 price/ownership 分离。
- vendor/sts2-cli/src/Sts2Headless/AutoSpireRewards.cs:147–190：奖励六种类型、special_card 引用和 leave_rewards。
