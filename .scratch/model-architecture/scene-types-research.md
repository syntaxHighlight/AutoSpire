# 场景类型与模板判别边界调查

日期：2026-10-17。仅调查当前仓库，不改变实现或 ADR。术语：场景类型 → 场景模板 → 区块 → 记录 → 字段。用户已重新打开输入编码方案；ADR 0001/0003 中摘要与历史压缩尚不是本报告必须延续的设计约束。

## 结论

当前 Python observation adapter 明确支持 **10 个 decision phase**，建议作为首版场景类型清单。它们是“当前交互模式”，不是房间种类。仅凭 phase 无法决定所有区块：card_select、card_reward、bundle_select 可以嵌套在战斗中，必须保留战斗可见上下文；event_choice 的水晶球小游戏也远大于普通事件选项。

模板建议由“phase 主模板 + 可见上下文扩展”组成。不要为了所有组合新增场景类型，也不要将现实房间类型 room_type 当 phase。场景名可以中文展示，内部保留原始 phase。

## 完整清单与边界

| 场景类型 | 协议 phase | 判别与含义 | 模板边界 |
|---|---|---|---|
| 战斗操作 | combat_play | 战斗进行中且处于可出牌阶段 | 出牌、结束回合、药水操作共享一个类型；敌方自动行动不单列 |
| 地图选择 | map_select | 当前 MapRoom 或无房间，等待选路 | 章节变化、不同地图节点类型只是字段；完整地图可按既有设计独立输入 |
| 卡牌选择 | card_select | 原生卡牌选择器存在 pending options | 升级、移除、变形、回合开始效果等共享类型，由 prompt source/约束区分；可在战斗中出现 |
| 卡牌奖励选择 | card_reward | 原生奖励卡牌选择器 pending，或奖励启动流程 | 不是 reward_screen；可有非卡牌替代项；事件来源不构成单独 phase；可保留战斗上下文 |
| 卡包选择 | bundle_select | pending bundles 未完成 | 选择卡包而非单张卡，卡包成员关系必要；可保留战斗上下文 |
| 商店 | shop | MerchantRoom，或 EventRoom 内存在 merchant inventory | 事件内商店仍用 shop；购买卡/遗物/药水、删牌、离开不是独立类型 |
| 事件选择 | event_choice | 普通 EventRoom，或水晶球小游戏等待点击 | 事件阶段、选项上下文不同不是新 phase；水晶球需要特殊结构内容，不能只套“少量文字选项”假设 |
| 休息点 | rest_site | RestSiteRoom 存在选项 | 休息、锻造等是选项；锻造进一步选择卡牌切到 card_select；选项用尽转地图 |
| 奖励列表 | reward_screen | 原生奖励集合 ready/pending | 列表含 gold/potion/relic/card/special_card/card_removal；取卡奖励可进一步进入 card_reward；不等同于普通卡牌选择 |
| 终局 | game_over | 已记录胜负、玩家死亡，或 RunManager game-over | victory 是字段而非再拆两个类型；它是观察终点，不要求动作输出 |

完整白名单：`src/autospire/game/observation.py:109–125`。主要路由：`vendor/sts2-cli/src/Sts2Headless/Simulation/RunSimulator.Decisions.cs:11–225`。

精确进入条件：bundle :31–63；card_reward :65–99；card_select :101–136；原生奖励/水晶球/等待操作 :138–147；map :158–162；combat :164–188；event 内 shop :191–197；rest :199–203；merchant :205–209。终局优先判断 :22–29 / :150–154。

## 为什么模板不能只看房间或 phase

原生 `AutoSpireObservation.cs:130–135` 在 card_select/card_reward/bundle_select 且战斗正在进行时，补入 hand/enemies/energy/max_energy/round。Python `observation.py:123–125` 则以这些选择 phase 加 `round` 存在判断战斗上下文。

因此建议输入头保留两个独立维度：

- 主类型：当前 decision phase。
- 上下文：room_type、是否战斗中、act/floor/round，以及选择来源与约束。

例如“战斗中卡牌选择”应是 card_select 主模板加敌人/战斗牌堆/战斗资源，而不是错误地删掉敌人区，也不需要建立名为 combat_card_select 的新协议类型。

当前原生并未在嵌套选择中重新投影被暂停的全部商店/事件父界面：ObservationChoices 按当前 phase 生成。不能假装有父商店完整库存字段；需要者应由历史保留或另行提议协议扩展。

## 不应凭房间名增加的类型

- 宝箱：`Presentation/RunSimulator.RoomState.cs:97–167` 是自动奖励流程，宝箱遗物当前自动选 index 0（:135–139），其他原生奖励或嵌套选择以已有 phase 暴露；没有 treasure decision。
- 精英/Boss/普通敌人：都是 combat_play，遭遇/房间特征由上下文表达。
- 敌方回合/动画/等待：`RunSimulator.Decisions.cs:186–188` 等待到可交互，不应作为额外模型动作场景。
- save/reload：执行控制指令，不是这里的观察 phase。
- unknown：原生确有 fallback（Decisions.cs:217–225），但 adapter 明确拒绝，不属于已支持第 11 类。遇到应报告协议覆盖缺口，不默默塞入通用模板。

## 水晶球：普通 fixture 未覆盖的规模边界

`AutoSpireCrystalSphere.cs:61–65` 仍声明 event_choice。:19 预建 242 个候选身份，:73–77 用 11 宽索引将每个格子与两种工具组合；实际输出 :90–140 遍历 GridSize.X × GridSize.Y，每格生成两个 choice，包括已揭开而 disabled 的格子。

因此当前结构的记录数量是 `2 × width × height`；11×11 时为 **242 条 choice**，不是此前普通 fixture 的最多 15 条。每条还有 grid_x/y、grid_width/height、divinations_remaining、hidden，以及只在揭开后提供的物品类别/稀有度等 visible stats（:95–122）。

可考虑在未来模板中将“格子记录”与“工具选择”分开，避免相同格子内容重复两次，但这是新的表示映射建议，不能把当前协议误报成 121 条格子。隐藏物品不能从 replay evidence 填入输入。

原生顶层 `minigame=crystal_sphere` 不在 v2 权威 state 字段中（AutoSpireObservation.cs:550–552）。可靠的当前模型入口是 choice.context=`EVENT.CRYSTAL_SPHERE:minigame`、choice.kind 与 visible stats。若需要显式场景子类型字段，应定义正式映射/协议字段，不能随意读取 CLI 展示字段。

## 版本与覆盖缺口

- v2 权威观察在 autospire.state；顶层展示不能覆盖它。依据 `src/autospire/game/wire.py:24–57`、`AutoSpireObservation.cs:545–571`。
- 普通事件由当前 options 构造，来源 context=event ID + description key；不同页面不是不同 phase。依据 `AutoSpireNoncombat.cs:120–145`。
- 商店已售空商品在权威 choices 中被移除；买不起商品保留 disabled。依据 `AutoSpireNoncombat.cs:162–194`。模板不能把顶层展示数组的数量当权威可见候选数。
- 终局 `victory` 字段由 `Presentation/RunSimulator.PlayerState.cs:23–31` 提供；当前观察故意不附带战斗对象状态（AutoSpireObservation.cs:139–150）。
- 这只是当前已实现协议范围，不证明游戏所有特殊事件/房间都已支持。unknown fallback、特殊选择器未导出、无 fixture 的机制均可能形成覆盖缺口。
- 当前普通 fixture 统计不足以给出每类区块最大容量。水晶球已经提供反例；应使用实际区块数分布和游戏约束，而不是把 fixture 最大值当固定槽位上限。
