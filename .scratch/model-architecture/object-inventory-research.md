# 对象类型与字段事实调查

日期：2026-10-17。范围：当前 Python observation/action adapter、vendored 原生观察生成器及 protocol fixtures；不改实现，不将 fixture 上限视为游戏上限。用户已重新打开字段式场景表示设计，因此 ADR 0001 的 K 个学习摘要／EMA 不是本调查必须维护的约束。

## 结论

当前编码已有确定性的字段结构，不需要从原始 JSON 自然语言 tokenize 起步。19 种可构造实体类型中，attribute、power、card_effect、intent 主要是归属信息展开；其余 15 类是独立对象或上下文（含地图）。将归属内容收回对象、地图独立后，当前 70 个有效样例的战斗场景为 24–30 个对象位置，中位 27；并非数万位置的单场景。但约千个决策乘约几十位置仍可能形成数万长度轨迹，不能由单场景缩短直接推出整局稠密注意力可训练。

## 事实入口与版本

- `src/autospire/game/observation.py:77`：adapter 接受 observation-v1/v2、固定 game build 24724944；`wire.py:24` v2 使用 `autospire.state` 权威快照，顶层 CLI 展示不覆盖它。
- `src/autospire/game/observation.py:109`：10 个 phase：combat_play、map_select、card_select、card_reward、bundle_select、shop、event_choice、rest_site、game_over、reward_screen。不是只有战斗。
- `src/autospire/replay_next/ir.py:91`：当前 IR 接口要求 v5；IR 是回放指令协议，不能当作所有可观察字段的 schema。本报告没有验证用户正在发布的路径清理／restore 连续性实现。
- `vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs:545`：当前原生生成 observation-v2；该文件还同时构造 replay evidence，但 evidence 不是模型输入。

## 对象字段清单

表中“类别”均是固定语义字段中的字符串值，不代表完整对象应进入一个巨大的联合词表。“数值”应保留 known/unknown/not-applicable 状态。静态指实例短期内较稳定，不保证永不变化。

| 类型 | 类别字段 | 数值／布尔字段 | 可变集合及关系 | 动作可指向 |
|---|---|---|---|---|
| context | phase, boss, room_type | ascension, act, floor, round | 场景元信息 | 否 |
| player | kind（角色） | hp,max_hp,block,gold,energy,max_energy,stars,orb_slots,player_turn | powers；拥有卡牌/遗物/药水/球/宠物 | 当前动作空间不直接指向 |
| card | kind,zone,card_type,rarity,target_type,cost_kind,star_cost_kind；exhaust_on_next_play,retain_this_turn,sly_this_turn | cost,star_cost,upgrade,position（仅手牌） | instance stats、preview stats、keywords、enchantment、affliction；owned_by/offered_by/member_of/candidate_for | 出牌、卡牌选择、卡牌奖励 |
| enemy | kind | hp,max_hp,block,position | powers、intents | 出牌／药水目标 |
| pet | kind | hp,max_hp,block | powers，owned_by | 当前无直接指向 |
| orb | kind | position,passive,evoke | owned_by，队列顺序有语义 | 当前无直接指向 |
| potion | kind,target_type,usage | position | owned_by | 使用／丢弃 |
| relic | kind,status | counter,stack_count | instance stats，owned_by | 已持有遗物不直接指向；商店通过 choice |
| choice | kind,action,context | enabled,price | visible stats，choice_in，offered_by 关联卡牌 | 商店、事件、休息选择 |
| prompt | kind,source | min_select,max_select,cancelable | candidate_for | 否，约束其他对象选择 |
| bundle | 无 | size | member_of 卡牌，candidate_for | select_bundle |
| reward_alternative | kind,after_selected | 无 | candidate_for | select_reward_alternative |
| reward | kind,model_id | amount,enabled | choice_in；special_card 关联卡牌 | take_reward/skip_reward |
| map_node | kind | row,col,visited,current | children/map_edge | travel |
| terminal | kind（victory/defeat） | 无 | 结束标记 | 否 |
| attribute | kind,source | amount（支持 Decimal） | attribute_of | 否 |
| power | kind,stack_type,power_type | amount | effect_of，instance stats | 否 |
| card_effect | kind,effect_type | amount | effect_of | 否 |
| intent | kind | damage,hits | intent_of | 否 |

这里列出 **19 类 schema 可构造类型**；70 个 fixture 覆盖其中 18 类，未覆盖 card_effect。不能将实测类型数误作 schema 总数。独立对象/上下文 15 类（含地图），归属展开 4 类。

字段代码依据：context/player `observation.py:128`；reward/terminal `:159`；prompt/bundle/reward_alternative `:201`；map `:277`；attribute `:297`；choice `:318`；relic/power/pet/orb/potion `:346`；card/card_effect `:410`；enemy/intent `:495`。

实例稳定字段通常包括 kind、card_type、rarity、角色与地图坐标，但模型不能默认这些字段永远不变（变形/替换对象、升级、状态、药水槽变化）。cost、stats、preview、状态、HP、zone、位置均是动态观察。静态字典去重需要依据字段语义，不可仅因样例中没变化而冻结。

## 可变字段不是几个固定伤害／格挡数值

原生卡牌、遗物和 power 的 `DynamicVars` 被导出为 key-value，见 `AutoSpireObservation.cs:105,170,189`。现有样例 instance key 已包括：appliername、block、calculatedblock、calculateddamage、calculationbase、calculationextra、cards、damage、damagedecrease、energy、extradamage、heal、hploss、lightning、power、repeat、rooms、stars、strengthpower、summon、vulnerablepower、weakpower。该集合来自 fixture，不是全游戏闭集。

instance、preview、visible、keyword 不能混成一个同名字段：instance DynamicVar 是 BaseValue；preview 来自当前手牌展示，可能反映不同计算语义。一个 card 可同时有 instance:damage 与 preview:damage。关键词是可变集合；powers/intents 可为多项；附魔与负面效果各是可空子结构。字段式对象 token 可以固定主字段，但这些集合还需要定长容量、稀疏字段向量或对象内部聚合的具体方案，不能声称当前已经完全定长。

## 引用与跨步身份

- `AutoSpireObservation.cs:20–26` 使用 ConditionalWeakTable<object, ObservationIdentity> 给运行时对象分配随机 GUID。同一个运行时 card 从 hand 移到 discard 可以保持 ref；`tests/game/test_observation.py:13` 有对应 fixture 测试。
- 这不保证 save/reload、重新执行、对象重建后 ref 不变。不能把原生 GUID 当可预测词表 ID，也不能把排序名次当永久实例槽位。
- 相同 card kind 的不同实例可有不同费用，测试 `test_observation.py:42` 已覆盖；不能按 kind 合并卡牌实例。
- `observation.py:523` 明确 opaque ref 排序仅 canonicalization，不是学习位置。
- map ref 是 `map:Act:row:col`，原生 `AutoSpireObservation.cs:55`；map 与对象 GUID 的身份性质不同。
- enemy position 是存活敌人枚举下标，原生 `:151`；并非持久 slot。原生还导出 enemy slot，但 Python 未编码它。手牌位置随移动变化；potion/orb 的位置是槽／队列语义，不等于实例身份。
- 战斗观察同时包含永久 deck 与战斗各牌堆（`:138–148`）。不能仅因为 kind 一样把 deck 卡和战斗副本去重；当前 adapter 没有暴露其谱系关系。

动作引用完整依据是 `actions.py:73` 起的来源映射、合法命令校验及 CardSelection 前缀规则；并不允许所有实体任意作为 action 参数。choice、reward、bundle 与 card 是不同动作角色，即使展示内容相关也不宜直接合并。

## 隐藏信息边界与覆盖缺口

1. 抽牌堆导出前按 opaque ref 排序，index 为空（原生 `:143`）；新的槽位分配不能恢复引擎内部抽牌顺序。输入数组逆序／添加 secret_rng 不改变 observation 的现有测试，不能据此认为任意原生字段都安全。
2. 仅可见 power 导出（原生 `:166` 的 IsVisible）。原生 replay evidence 包含 opening_draw_order 等诊断证据（`:525`），绝不直接 tokenize 整份 response/evidence。
3. `revision` 每个快照随机生成，只是命令有效性关联，不是场景语义或预测标签。
4. raw card.can_play 和 enemy.slot 已导出但 adapter 未编码；前者通过 legal_actions 提供约束，是否也作为模型字段待定，后者可能有可见布局意义，需明确。
5. 现有 reward/choice/prompt 保留的是类型 ID、数值和来源，未尝试直接编码任意显示文案。若游戏机制只存在于文本且未反映字段/catalog，不能宣称已覆盖完整可见信息。
6. availability 在数值层明确三态（`wire.py:13`、`observation.py:48`）；分类字段多用具体值或字面 unknown，没有统一完整的存在／未知协议。新字段 schema 应显式规定缺失、null、0、false、空集合各自含义。
7. 没有全游戏候选容量证明、完整属性词表统计、对象跨 restore 身份契约或 card_effect fixture 覆盖，因此不能根据下面数字定死每类型槽位上限。

## 当前 fixture 规模重算

读取 tests/fixtures/protocol/*.json，递归找 autospire observation，调用当前 adapter：70 条可编码，combat-actions.json 的 before/after 两条旧 fixture 因扩展字段不完整失败。粗算“对象位置”=实体总数减 attribute/power/card_effect/intent/map_node；这里是假定归属字段折入对象、地图另置的**位置计数**，不是完整 tokenizer 实现，也未把集合内部成本算为零。

| phase | 样例数 | 对象位置 min / 中位 / max |
|---|---:|---:|
| combat_play | 15 | 24 / 27 / 30 |
| card_select | 7 | 15 / 17 / 25 |
| card_reward | 6 | 20 / 21 / 22 |
| bundle_select | 3 | 24 / 26 / 26 |
| shop | 10 | 34 / 35 / 38 |
| map_select | 9 | 14 / 16 / 20 |
| event_choice | 2 | 16 / 18 / 18 |
| rest_site | 1 | 16 / 16 / 16 |
| reward_screen | 16 | 16 / 18 / 22 |
| game_over | 1 | 14 / 14 / 14 |

combat-extended.json/before 原 60 实体 = 20 card + 30 attribute + 3 enemy + 3 intent + 2 relic + player + context；折归属后 27 位置。
map.json/before 原 91 = 64 map_node + 13 attribute + 10 card + 2 relic + player + context；地图独立、折归属后 14 位置。

单类型 fixture 最大值：card 26、enemy 3、pet 1、orb 1、potion 3、relic 3、choice 15、bundle 2、reward 3、reward_alternative 2、map_node 67、attribute 41。缺乏大量晚局／特殊机制样本，不能作为容量设计。

## 对下一轮设计的建议（非已确认决策）

- 以类型化对象记录为确定性中间层：type、局部引用、固定核心字段、归属可变子结构、显式关系。把实体 ID 的寻址用途与可学习字段分开。
- 第一轮枚举应覆盖所有 10 个 phase 与 19 类构造类型，不把 card-only 定长表示推广到所有动作模式。
- 抽牌堆是无序集合，orb/hand 的可见位置有序，bundle/card membership 是关系；“统一按顺序拼接”不能替代这些语义。
- 重新采集连续真实轨迹、跨 reload、晚局极值和特殊机制，然后确定字段词表、对象数量分布与容量。固定槽位是否划算必须按新数据验证。
