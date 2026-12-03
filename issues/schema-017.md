---
id: schema-017
title: 首版单人 RL 策略需要读取哪些观察
status: done
category: enhancement
depends_on: []
---

本文引用的旧 Node 源码和用例可按[历史提交与文件回查方法](../reports/rebuild-evidence.md#node-诊断与历史用例)查阅。

从一次稳定决策出发，策略要知道自己拥有什么、对手将做什么、现在能选什么。下表是首版训练观察的有限清单，也是覆盖判断的分母。适用于 build 24724944、无运行 modifiers 的单人常规局、A0–A10。实例键只用于把当步候选和动作对上。 [总规格](../specs/sts2-cli-bridge-20261118.md)

| 编号 | 适用时点与策略用途 | 要求能读取的值 |
|---|---|---|
| 1 | 每个可行动决策，判断当前阶段和资源 | 场景类型、角色、难度、幕序号、幕内楼层、当前／最大 HP、金币。 |
| 2 | 每个可行动决策，判断持有物及补给价值 | 遗物定义，药水定义、占用槽位及槽数上限。永久牌组按卡定义和升级次数计数。 |
| 3 | 有当前战斗状态（含待选牌），判断本回合资源 | 玩家回合数、格挡、能量、手牌逐张的当步引用、定义、升级次数和公开费用（含 X）。抽／弃／消耗堆各自的张数。 |
| 4 | 比较目标、来袭伤害和角色资源 | 玩家和敌方能力的定义及公开计数。在场敌人的当步引用、定义、公开 HP／最大 HP、格挡、意图种类，可见攻击的单段伤害与段数。适用时的星数、手牌星费、充能球槽数和按槽排列的球种、召唤物种类和公开 HP。 |
| 5 | 地图，比较当步去向与后续路线 | 当前位置（起点允许空）、公开节点坐标、种类和连边，以及动作域给出的当步可达坐标。问号节点只读问号。 |
| 6 | 商店、事件、休息，区分选项 | 商店条目种类、在售商品定义、当步展示的标价及可用性。事件定义、当前选项标识及可用性。休息选项种类及可用性。可用候选都能与当步动作关联。 |
| 7 | 宝箱、奖励、选卡、选包，决定取舍 | 宝箱阶段及已揭示遗物定义。奖励行种类、金额或物品定义（按种类适用）。候选卡定义、升级次数及当步引用，包与卡的归属。替代选择种类。选牌的数量上下限、顺序与取消权按本步合法域读取。 |
| 8 | 晶球，选择工具与位置 | 剩余次数、各格坐标、揭示状态、可辨认的物品种类，以及可提交的工具与坐标组合。揭开后仍不可辨认的格保持未知。 |

终局是监督边界。一个训练步还需要当步合法完整动作、已提交动作和同次执行的后继，确认的原生胜利／死亡才提供胜败标签。终局、后继及执行故障均由轨迹读口提供。 [动作与转移](schema-013.md)

## 当前读口

CLI 列的键相对于普通决策帧的 `autospire`。schema 列相对于 `history.policyInputSource().observation`，同次返回的 `actions` 提供可执行范围。读归档时先解析共享的牌组和地图块。下表依据工作树中的 v4 发布器和 JS 投影，历史帧用于检查分支。 [CLI 发布器](../vendor/sts2-cli/src/Sts2Headless/AutoSpireObservation.cs) · 观察投影（`src/schema/cli-observation.mjs`） · 策略读口（`src/schema/cli-history.mjs`） · 共享块读回（`src/schema/shared-assets.mjs`）

| 编号 | CLI 来源 | schema 读口与判断 |
|---|---|---|
| 1 | `state.decision`、`character`、`state.context.{ascension,act,floor}`、`state.player.{hp,max_hp,gold}` | 可读。取 `scene.type` 和 `player` 的对应字段。幕内楼层可在换幕时归零。 |
| 2 | `relics[].kind`、`potions[].{kind,slot}`、`state.player.max_potion_count`、`cards[zone=deck]` 的 `kind,upgrade` | 可读。取 `player.relics`、`potions[].position` 与定义、`max_potion_count`。对 `deck` 的 `groups` 按定义和升级数求和。同种牌可能因附魔等公开差异分在两组。 |
| 3 | `player_turn`、`state.player.block`、`state.energy`、手牌行的 `ref,kind,upgrade,cost_kind,cost`、各堆牌行及独立发出的计数 | 可读。取 `player.block` 与 `player.combat` 中的 `player_turn,energy,hand,pile_counts`。当前生产者可读手牌 X 费用及经能力声明确认的支付值，含 0。稳定出牌及可 Peek 的活战斗选牌窗口可取三堆张数。原版调用审计确认，常规单人局中的牌组、卡奖和整包选择页在活战斗之外打开。以夹具在活战斗内打开的阻挡页仍保留手牌和能量，三堆计数保持未提供。 牌堆读回（`tests/schema/cli-observation.mjs`） · [原版可达性](../specs/scene-action-schema-20261117/native-audit/selectors/README.md#战斗中阻挡牌堆查阅的原版可达性) |
| 4 | `effects` 按 `owner` 关联。`enemies` 的引用、定义、血条、格挡与 `intents`。`stars`、手牌星费、`orb_slots,orbs,pets` | 按公开条件可读。取 `player.powers`、`scene.battle.enemies` 及 `player.combat` 的角色资源。能力的 `amount` 是公开徽标数，敌人和召唤物 HP 随血条遮蔽，攻击意图返回公开的单段伤害与段数，球按 `position` 排序。 能力（`tests/schema/power-values.mjs`） · 意图（`tests/schema/intent-readout.mjs`） |
| 5 | `map[]` 的坐标、当前标记、种类及 `children`。`legal_actions` 的地图目的地 | 可读。取 `scene.map.current`、`layout.nodes` 和当步 `travel` 目的地。未出发的起点允许空，有连边和允许旅行分别判断。 |
| 6 | `choices` 与店铺货位。`event_page/choices` 的事件和按钮键。休息选项与 `legal_actions` | 可读。商店、休息取 `scene.entries`。事件取 `scene.event`、`scene.options` 的标识、实例键与可用性。同键按钮按当步实例区分。已用删牌服务无标价，已售空货位没有可买商品。 绑定实现（`src/schema/cli-actions.mjs`） |
| 7 | `state.treasure_stage`、`rewards`、`prompt.candidates/alternatives`、候选牌行、选择约束及 `legal_actions` | 可读。依场景取 `stage/relics`、`entries`、`cards/alternatives`、`selection` 或 `bundles`。通过当步引用解析牌面或选包。普通卡奖先只看到奖励种类，进入选卡才有卡定义。当步动作域决定是否有跳过、取消或有序多选。 |
| 8 | `state.crystal_context`、`state.crystal_cells` 的坐标、遮蔽与物品种类，`legal_actions` 的工具与格位 | 次数、格位、隐藏状态与合法组合可读。取 `scene.divinations_remaining,cells` 和 `divine` 动作。物品种类按实际揭示来源读取。无资源缓存时可识别有完全揭示证据的物品。某些已揭开格无法判空，返回未知。有原生遮罩证据时可读已知空格。 [晶球发布](../vendor/sts2-cli/src/Sts2Headless/AutoSpireCrystalSphere.cs) · 观察与动作（`src/schema/cli-actions.mjs`） |

普通协议的三个连续战斗决策已从存档读回，快照与原投影一致，动作可按各自决策重新解码。已有牌堆窗口、敌方意图、能力计数和职业资源样本覆盖上表中的战斗条件。非战斗侧复用了有钱与锁定两种商店事件、售后商店及晶球的普通帧，核对可用项如何绑定当步动作。 战斗存取（`tests/schema/shared-assets.mjs`） · 牌堆窗口（`tests/schema/cli-observation.mjs`） · 动作绑定（`tests/schema/cli-actions.mjs`）

## 验收

- [x] 八组字段均按上述发布条件核对到策略读口和存取。保存的普通帧和原生检查覆盖同定义的不同动作引用、零张牌堆、受限查阅、A10 双 Boss、可选择和锁定的商店选项，以及已知空格和部分揭示。 观察检查（`tests/schema/cli-observation.mjs`） · 动作绑定（`tests/schema/cli-actions.mjs`） · 共享块读回（`tests/schema/shared-assets.mjs`）
- [x] 固定原版 DLL 的选择入口和奖励展示时序核对了第 3 行的适用边界。此前的 The Hunt 对照验证额外卡奖等到战斗结束才可打开。在当前引擎运行 `Observation.Checks draw_selection`，Peek 和受控阻挡对照通过，已有实帧经过动作绑定和冷存取仍能区分 0 与未提供。第 8 行允许无缓存时已揭开格的内容为未知。 [原版证据](../specs/scene-action-schema-20261117/native-audit/selectors/README.md#战斗中阻挡牌堆查阅的原版可达性) · [原生 Peek 检查](../vendor/sts2-cli/tests/Observation.Checks/NativeCombatObservationChecks.cs) · 晶球读回（`tests/schema/cli-observation.mjs`）

## 首版之外

- 首版按定义识别卡牌，按选项标识和实例引用区分事件按钮。同标识按钮仍可能有不同收益。动态道具说明、逐目标预览和实际变牌结果能提供独立事实。扩展训练依赖时，记录能据此改变选择的局面或消费该事实的训练目标。
- 晶球遮罩能证实某个已揭格为空，直接支持选择下一次占卜的落点，保留结构化空格与未知状态。原始图像、图鉴、地图展示历史与补录、终局徽章、Neow 开场对白、The Architect 终章对白、商店遗物风味与重复稀有度标签、潘多拉魔盒固定页脚均已退役。
- 训练进度取原生推进，过去观察和动作取已提交的因果历史。训练读取当前发布结构。 [此前的采集对照](schema-018.md) · [正式策略测量](schema-015.md)
